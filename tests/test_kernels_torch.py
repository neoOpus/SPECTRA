"""Tests for the pure-Torch W4A16 kernels and their dense-weight cache.

tests/test_kernels.py covers the Triton kernels on CUDA; nothing exercised the
CPU fallback, so the LRU cache and its streaming path were unprotected. These
tests pin the policy down without depending on the host: the cache budget comes
from the SPECTRA_DENSE_CACHE_MB override or a patched free-RAM probe, never from
the machine's real memory.
"""

import os
import unittest
from unittest import mock

import torch

import spectra.kernels_torch as kt

RESERVE = kt._WORKING_RESERVE_BYTES
# A streamed weight is unpacked straight to fp16 (and a weight over the entry cap is
# cached that way), so it carries half-precision rounding a cached fp32 copy does not.
HALF_TOL = dict(rtol=1e-2, atol=1e-2)


def _quantize(rows: int, cols: int, zero: int = 0, scale: float = 1.0 / 16.0):
    """Pack random 4-bit codes the way compressor.py does: 32-wide groups, Marlin nibbles."""
    groups = cols // kt.GROUP_SIZE
    half = kt.GROUP_SIZE // 2
    codes = torch.randint(0, 16, (rows, groups, kt.GROUP_SIZE), dtype=torch.uint8)
    packed = (codes[..., :half] | (codes[..., half:] << 4)).contiguous()
    scales = torch.full((rows, groups), scale, dtype=torch.float16)
    zeros = torch.full((rows, groups), zero, dtype=torch.uint8)
    return packed, scales, zeros


def _dense_reference(packed: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor) -> torch.Tensor:
    """Independent unpack of the Marlin packing: low nibbles 0..15, high nibbles 16..31."""
    low = (packed & 0x0F).float()
    high = ((packed >> 4) & 0x0F).float()
    codes = torch.cat((low, high), dim=-1)
    return ((codes - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)).flatten(1)


def _compressor_shaped(rows: int, cols: int, outlier_cols, scale: float = 1.0):
    """Codes whose outlier columns dequantize to exactly zero, as the compressor leaves them.

    Scale 1 and zero point 0 make a code equal its dequantized value, so clearing a
    column's nibble zeroes that input feature and the exact value can be written back.
    """
    packed, _, zeros = _quantize(rows, cols)
    packed = packed.clone()
    scales = torch.full_like(_quantize(rows, cols)[1], scale)
    zeros = torch.zeros_like(zeros)
    half = kt.GROUP_SIZE // 2
    for col in outlier_cols:
        group, within = divmod(col, kt.GROUP_SIZE)
        packed[:, group, within % half] &= 0xF0 if within < half else 0x0F
    return packed, scales, zeros


class CacheCase(unittest.TestCase):
    """Resets the module-level cache between tests and pins the budget by override."""

    def setUp(self):
        self._env_backup = os.environ.pop("SPECTRA_DENSE_CACHE_MB", None)
        self._clear()

    def tearDown(self):
        os.environ.pop("SPECTRA_DENSE_CACHE_MB", None)
        self._clear()
        if self._env_backup is not None:
            os.environ["SPECTRA_DENSE_CACHE_MB"] = self._env_backup

    def _clear(self):
        kt._CACHE.clear()
        kt._MERGED.clear()
        kt._CONVERTED.clear()
        kt._CACHE_BYTES = 0
        kt._CACHE_LIMIT = None
        kt._CACHE_SOURCE = None
        kt._PACKED_BYTES = None
        kt._WORKING_SET_BYTES = None
        kt._HEAD_PACKED = None

    def use_cache_mb(self, mb):
        """Budget the cache at `mb` megabytes, as the env override does."""
        os.environ["SPECTRA_DENSE_CACHE_MB"] = str(mb)
        self._clear()

    def assert_cached_bytes(self, expected):
        held = sum(entry[2].numel() * entry[2].element_size() for entry in kt._CACHE.values())
        self.assertEqual(kt._CACHE_BYTES, held, "accounted bytes must match the cached tensors")
        self.assertEqual(kt._CACHE_BYTES, expected)


class TestDenseCache(CacheCase):
    def test_streamed_and_cached_agree_with_the_packing(self):
        rows, cols = 48, 128
        packed, scales, zeros = _quantize(rows, cols, zero=8)
        x = torch.randn(1, cols)

        self.use_cache_mb(8)
        cached = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros)
        self.assertEqual(len(kt._CACHE), 1, "a weight inside the budget must be cached")

        self.use_cache_mb(0.001)
        streamed = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros)
        self.assertEqual(len(kt._CACHE), 0, "the tiny budget must force the streamed path")

        expected = x @ _dense_reference(packed, scales, zeros).t()
        torch.testing.assert_close(streamed, cached, **HALF_TOL)
        torch.testing.assert_close(streamed, expected, **HALF_TOL)

    def test_streamed_blocks_are_unpacked_to_half_precision(self):
        # The streamed path keeps its blocks in fp16: the unpack writes half the bytes
        # and the GEMV that consumes the block reads half of them.
        rows, cols = 48, 128
        packed, scales, zeros = _quantize(rows, cols, zero=8)

        block = kt._dequant_rows(packed, scales, zeros, 0, 8)

        self.assertIs(block.dtype, torch.float16)
        self.assertEqual(tuple(block.shape), (8, cols))
        reference = _dense_reference(packed, scales, zeros)[:8]
        torch.testing.assert_close(block.float(), reference, **HALF_TOL)

    def test_parity_holds_for_batches_bias_and_hdsq_outliers(self):
        rows, cols = 40, 96
        packed, scales, zeros = _quantize(rows, cols, zero=6)
        outlier_idx = torch.tensor([1, 17, 90])
        outlier_w = torch.randn(rows, outlier_idx.numel())
        bias = torch.randn(rows)
        a = torch.randn(4, cols)
        kwargs = dict(outlier_idx=outlier_idx, outlier_w=outlier_w)

        self.use_cache_mb(8)
        cached = kt.batched_w4a16_gemm(a, packed, scales, zeros, **kwargs)
        self.assertEqual(len(kt._CACHE), 1)
        self.assertNotIn(id(packed), kt._MERGED,
                         "columns that were not zeroed must keep their 4-bit values")

        self.use_cache_mb(0.001)
        streamed = kt.batched_w4a16_gemm(a, packed, scales, zeros, **kwargs)
        self.assertEqual(len(kt._CACHE), 0)

        expected = a @ _dense_reference(packed, scales, zeros).t() + a[:, outlier_idx] @ outlier_w.t()
        torch.testing.assert_close(streamed, cached, **HALF_TOL)
        torch.testing.assert_close(streamed, expected, **HALF_TOL)

        # Bias travels through the single-token entry point only, as in engine.py.
        self.use_cache_mb(8)
        cached_gemv = kt.fused_w4a16_gemv_hdsq(a[:1], packed, scales, zeros, bias=bias, **kwargs)
        self.use_cache_mb(0.001)
        streamed_gemv = kt.fused_w4a16_gemv_hdsq(a[:1], packed, scales, zeros, bias=bias, **kwargs)
        torch.testing.assert_close(streamed_gemv, cached_gemv, **HALF_TOL)
        expected_gemv = (
            a[:1] @ _dense_reference(packed, scales, zeros).t()
            + a[:1, outlier_idx] @ outlier_w.t()
            + bias
        )
        torch.testing.assert_close(streamed_gemv, expected_gemv, **HALF_TOL)

    def test_a_weight_over_the_quarter_cap_is_streamed_while_the_set_does_not_fit(self):
        # 1 MiB budget: one entry may claim at most 256 KiB of fp32, half that in fp16,
        # and no single weight may take more than half the free budget. A 520-row head
        # needs 520 KiB as fp32 and 260 KiB as fp16, over the cap either way, and it is
        # past half the budget, so it is streamed: it would evict a layer that is needed
        # again on the very next token.
        for label, working_set in (("unknown", None), ("counted as zero", 0),
                                   ("above the budget", 2 * 1024 ** 2)):
            with self.subTest(working_set=label):
                self.use_cache_mb(1)
                if working_set is not None:
                    kt.set_dense_working_set(working_set)
                self.assertIsNone(kt._dense_weight(*_quantize(520, 256)))
                self.assert_cached_bytes(0)

    def test_a_weight_over_the_quarter_cap_is_cached_when_the_whole_set_fits(self):
        # Scaled-down version of the reported run: a 519 MiB vocabulary head against a
        # 517.5 MiB quarter cap in a 2070 MiB budget, where all 1884 MiB of fp32 weights
        # fit. A 300 KiB head and a 100 KiB layer inside a 1 MiB budget must both cache.
        self.use_cache_mb(1)
        head = _quantize(300, 256)  # 300 KiB dense, past the 256 KiB quarter cap
        layer = _quantize(100, 256)  # 100 KiB dense
        kt.set_dense_working_set((300 + 100) * 256 * 4)

        self.assertIsNotNone(kt._dense_weight(*head), "a fitting whole set must cache the head")
        self.assertIsNotNone(kt._dense_weight(*layer))
        self.assert_cached_bytes((300 + 100) * 256 * 4)

    def test_a_set_that_exactly_fills_the_budget_still_caches_the_head(self):
        self.use_cache_mb(1)
        kt.set_dense_working_set(1024 ** 2)
        self.assertIsNotNone(kt._dense_weight(*_quantize(300, 256)))
        self.assert_cached_bytes(300 * 256 * 4)

    def test_lru_drops_the_least_recently_used_weight(self):
        # Four 256 KiB entries fill a 1 MiB budget exactly, all at the entry cap.
        self.use_cache_mb(1)
        weights = [_quantize(256, 256) for _ in range(5)]
        dense = [kt._dense_weight(*w) for w in weights[:4]]
        self.assertTrue(all(d is not None for d in dense), "the first four weights must all be cached")
        self.assert_cached_bytes(4 * 256 * 1024)

        # A cache hit is a use: it must protect the entry from the next eviction.
        self.assertIs(kt._dense_weight(*weights[0]), dense[0])

        self.assertIsNotNone(kt._dense_weight(*weights[4]))
        keys = [id(w[0]) for w in weights]
        self.assertNotIn(keys[1], kt._CACHE, "the least recently used weight must be evicted")
        for index in (0, 2, 3, 4):
            self.assertIn(keys[index], kt._CACHE, f"weight {index} should have survived")
        self.assert_cached_bytes(4 * 256 * 1024)

    def _fill_with_layer_weights(self, mib, rows=400):
        """Cache enough layer-sized weights that no room is left for the next matrix."""
        for _ in range(mib):
            self.assertIsNotNone(kt._dense_weight(*_quantize(rows, 256)))

    def test_a_weight_that_only_fits_in_half_precision_is_cached_as_fp16(self):
        # 2 MiB budget, 512 KiB entry cap. An 800 KiB fp32 copy is over the cap and there
        # is no room left for it, but its 400 KiB fp16 copy is inside both. Streaming
        # would re-expand the packed weight every token; half precision keeps it resident.
        self.use_cache_mb(2)
        kt.set_dense_working_set(4 * 1024 ** 2)  # above the budget, so the cap applies
        self._fill_with_layer_weights(4)  # four 400 KiB layers: 1.6 MiB held

        dense = kt._dense_weight(*_quantize(800, 256))

        self.assertIsNotNone(dense)
        self.assertIs(dense.dtype, torch.float16)
        self.assert_cached_bytes(4 * (400 * 256 * 4) + (800 * 256 * 2))

    def test_a_half_precision_copy_projects_like_the_streamed_weight(self):
        rows, cols = 800, 256
        packed, scales, zeros = _quantize(rows, cols, zero=8)
        x = torch.randn(1, cols)

        self.use_cache_mb(2)
        kt.set_dense_working_set(4 * 1024 ** 2)
        self._fill_with_layer_weights(4)
        cached = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros)
        self.assertIs(kt._CACHE[id(packed)][2].dtype, torch.float16)

        self.use_cache_mb(0.001)  # too small even for the fp16 copy: stream the rows
        streamed = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros)
        self.assertEqual(len(kt._CACHE), 0)

        expected = x @ _dense_reference(packed, scales, zeros).t()
        torch.testing.assert_close(cached, expected, rtol=1e-2, atol=5e-3)
        torch.testing.assert_close(cached, streamed, rtol=1e-2, atol=5e-3)

    def test_a_weight_over_the_cap_is_cached_when_it_fits_the_free_budget(self):
        # The reported run, scaled down: a 519 MiB vocabulary head inside a 2070 MiB
        # budget whose footprint the loader never recorded, so the cap still applied and
        # the head streamed for ~650 ms a token. Here an empty 1 MiB cache and a 400 KiB
        # weight: over the 256 KiB cap, but it fits in what is free, evicting nothing.
        self.use_cache_mb(1)
        self.assertIsNone(kt._WORKING_SET_BYTES)

        dense = kt._dense_weight(*_quantize(400, 256))

        self.assertIsNotNone(dense, "a weight that fits the free budget must not stream")
        self.assertIs(dense.dtype, torch.float32)
        self.assert_cached_bytes(400 * 256 * 4)

    def test_a_cached_weight_is_not_downgraded_by_its_own_footprint(self):
        # 2 MiB budget, 1.2 MiB of layers, then an 800 KiB head: it fits in the free
        # budget, so it caches in fp32 (2 MiB held). On the next call its own 800 KiB
        # must not count as competition, or the copy is downgraded to fp16 for nothing.
        self.use_cache_mb(2)
        self.assertIsNone(kt._WORKING_SET_BYTES)
        self._fill_with_layer_weights(3)  # three 400 KiB layers: 1.2 MiB held
        weight = _quantize(800, 256)

        first = kt._dense_weight(*weight)
        second = kt._dense_weight(*weight)

        self.assertIs(first.dtype, torch.float32)
        self.assertIs(second, first, "the cached fp32 copy must be served again")
        self.assert_cached_bytes(3 * (400 * 256 * 4) + (800 * 256 * 4))

    def test_fp32_is_preferred_when_it_fits(self):
        # Same 400-row weight, four times the budget: no reason to give up fp32.
        self.use_cache_mb(4)
        kt.set_dense_working_set(400 * 256 * 4)

        dense = kt._dense_weight(*_quantize(400, 256))

        self.assertIs(dense.dtype, torch.float32)
        self.assert_cached_bytes(400 * 256 * 4)

    def test_a_budget_below_the_layer_set_keeps_only_the_head(self):
        # The measured cliff: 1 MiB budget, 1.5 MiB of layers and a 400 KiB head. Every
        # layer weight would be evicted before the next pass read it, so none is cached
        # and nothing is rebuilt twice; the head, read once per token, stays resident.
        self.use_cache_mb(1)
        layers = [_quantize(256, 256) for _ in range(6)]
        head = _quantize(400, 256)
        layer_bytes = 6 * 256 * 256 * 4
        head_bytes = 400 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes, head_packed=head[0])

        self.assertIsNone(kt._dense_weight(*layers[0]), "no layer weight may be kept")
        first_head = kt._dense_weight(*head)
        self.assertIs(first_head.dtype, torch.float32)
        self.assert_cached_bytes(head_bytes)
        self.assertEqual(len(kt._CACHE), 1, "the head must be the only entry")

        for _ in range(2):
            for layer in layers:
                self.assertIsNone(kt._dense_weight(*layer))
            self.assertIs(kt._dense_weight(*head), first_head, "the head must stay cached")
            self.assert_cached_bytes(head_bytes)

    def test_a_budget_that_holds_the_layer_set_still_caches_them(self):
        # Same weights, twice the budget: the layers fit, so nothing is streamed and the
        # old LRU behaviour is unchanged.
        self.use_cache_mb(2)
        layers = [_quantize(256, 256) for _ in range(6)]
        head = _quantize(400, 256)
        layer_bytes = 6 * 256 * 256 * 4
        head_bytes = 400 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes, head_packed=head[0])

        self.assertTrue(all(kt._dense_weight(*layer) is not None for layer in layers))
        self.assertIsNotNone(kt._dense_weight(*head))
        self.assert_cached_bytes(layer_bytes + head_bytes)

    def test_a_budget_that_fits_the_layers_but_not_the_head_keeps_the_head(self):
        # The zone just under the working set: the layers fit in 2 MiB on their own, but
        # not alongside the head, so keeping both evicts the head every step and rebuilds
        # it with the rest. Measured at 1.6 GiB: 2458 ms/token that way against 1410 with
        # the layers streamed, so the head -- the one weight every token reads -- stays.
        self.use_cache_mb(2)
        layers = [_quantize(256, 256) for _ in range(6)]
        head = _quantize(900, 256)
        layer_bytes = 6 * 256 * 256 * 4
        head_bytes = 900 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes, head_packed=head[0])
        self.assertLessEqual(layer_bytes, 2 * 1024 ** 2, "the layers alone must fit")
        self.assertGreater(layer_bytes + head_bytes, 2 * 1024 ** 2, "both must not")

        for layer in layers:
            self.assertIsNone(kt._dense_weight(*layer), "a layer that would evict the head streams")
        self.assertIsNotNone(kt._dense_weight(*head))
        self.assert_cached_bytes(head_bytes)

    def test_the_head_is_pinned_in_half_precision_when_fp32_does_not_fit(self):
        # Below the layer set, and the head alone is over the budget in fp32: half the
        # bytes keep it resident, which still beats re-expanding 151936 rows a token.
        self.use_cache_mb(1)
        head = _quantize(1200, 256)  # 1200 KiB fp32, 600 KiB fp16
        head_bytes = 1200 * 256 * 4
        kt.set_dense_working_set(head_bytes + 6 * 256 * 256 * 4,
                                 head_packed=head[0])

        dense = kt._dense_weight(*head)

        self.assertIs(dense.dtype, torch.float16)
        self.assert_cached_bytes(head_bytes // 2)

    def test_a_head_too_large_even_for_half_precision_is_streamed(self):
        self.use_cache_mb(1)
        head = _quantize(2400, 256)  # 2.4 MiB fp32, 1.2 MiB fp16, both over 1 MiB
        head_bytes = 2400 * 256 * 4
        kt.set_dense_working_set(head_bytes + 6 * 256 * 256 * 4,
                                 head_packed=head[0])

        self.assertIsNone(kt._dense_weight(*head))
        self.assert_cached_bytes(0)

    def test_a_later_policy_change_rebuilds_the_entry_at_the_new_dtype(self):
        # The loader fills in the working set after load; when that makes the whole set
        # fit, the entry must be rebuilt in fp32 rather than keep serving the half
        # precision copy that the per-entry cap asked for.
        self.use_cache_mb(2)
        weight = _quantize(800, 256)
        kt.set_dense_working_set(4 * 1024 ** 2)
        self._fill_with_layer_weights(4)  # no room left for the 800 KiB fp32 copy
        self.assertIs(kt._dense_weight(*weight).dtype, torch.float16)

        kt.set_dense_working_set(800 * 256 * 4)  # now the whole set fits
        rebuilt = kt._dense_weight(*weight)

        self.assertIs(rebuilt.dtype, torch.float32)
        self.assertNotIn(id(weight[0]), [key for key, entry in kt._CACHE.items()
                                         if entry[2].dtype is torch.float16],
                         "the fp16 copy must be replaced, not kept")
        # Holding the fp32 copy evicts one filler to stay inside the budget.
        self.assert_cached_bytes(3 * (400 * 256 * 4) + (800 * 256 * 4))

    def test_in_place_edit_invalidates_the_cached_copy(self):
        self.use_cache_mb(8)
        packed, scales, zeros = _quantize(32, 64)
        before = kt._dense_weight(packed, scales, zeros)

        packed[0, 0, 0] ^= 0x11  # the engine's offload buffers rewrite weights between layers
        after = kt._dense_weight(packed, scales, zeros)

        self.assertIsNot(before, after, "a rewritten weight must not serve the stale dense copy")
        torch.testing.assert_close(after, _dense_reference(packed, scales, zeros))
        self.assertEqual(len(kt._CACHE), 1)


    def test_zeroed_outlier_columns_ride_in_the_dense_copy(self):
        # The compressor zeroes the outlier columns before quantizing, so their exact
        # values can be written into the fp32 copy and one GEMV replaces the gather,
        # the second GEMV and the add. Only that shape of container may take it.
        rows, cols = 40, 96
        idx = torch.tensor([1, 17, 90])
        packed, scales, zeros = _compressor_shaped(rows, cols, idx.tolist())
        outlier_w = torch.randn(rows, idx.numel())
        x = torch.randn(1, cols)

        self.use_cache_mb(8)
        y = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros,
                                     outlier_idx=idx, outlier_w=outlier_w)

        self.assertIn(id(packed), kt._MERGED, "the merge must be taken for zeroed columns")
        expected = _dense_reference(packed, scales, zeros)
        expected[:, idx] = outlier_w
        torch.testing.assert_close(y, x @ expected.t(), **HALF_TOL)

    def test_zeroed_outlier_columns_ride_in_a_half_precision_copy_too(self):
        # The fp16 copy exists only to keep a weight resident when its fp32 copy does not
        # fit, and it rounds every entry of the matrix already. Folding 14 outlier columns
        # into it therefore adds no error class the copy did not have: fp16's 10-bit
        # mantissa holds bf16 outlier values (8-bit mantissa, far inside fp16's range) at
        # least as well as the 4-bit codes around them, and the gather, the second GEMV
        # and the add still go away.
        rows, cols = 800, 256
        idx = torch.tensor([1, 17, 90, 255])
        packed, scales, zeros = _compressor_shaped(rows, cols, idx.tolist())
        outlier_w = torch.randn(rows, idx.numel()) * 8.0  # the outliers are the large ones
        x = torch.randn(1, cols)

        self.use_cache_mb(2)
        kt.set_dense_working_set(4 * 1024 ** 2)  # above the budget, so the entry cap applies
        self._fill_with_layer_weights(4)  # no room left for this weight's fp32 copy
        y = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros,
                                     outlier_idx=idx, outlier_w=outlier_w)

        dense = kt._CACHE[id(packed)][2]
        self.assertIs(dense.dtype, torch.float16, "the weight must land in the half copy")
        self.assertIn(id(packed), kt._MERGED, "the half copy must take the merge too")
        self.assertTrue(torch.equal(dense[:, idx], outlier_w.half()),
                        "the folded columns must hold the rounded outliers exactly")

        # Served from the cache on the next token, and the slab must not be added on top.
        again = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros,
                                         outlier_idx=idx, outlier_w=outlier_w)
        self.assertIs(kt._CACHE[id(packed)][2], dense)
        self.assertTrue(torch.equal(again, y), "a merged copy must not be counted twice")

        # The additive path over that same half copy: the compressor left these columns
        # dequantizing to zero, so clearing them restores the pre-merge matrix, and the
        # outlier slab is projected in fp32 exactly as _project does for a streamed weight.
        unfolded = dense.clone()
        unfolded[:, idx] = 0
        additive = (x.half() @ unfolded.t()).float() + x[:, idx] @ outlier_w.t()
        # Folding rounds those columns, and CPU fp16 GEMM accumulates at ~1e-3 of the result
        # scale: 20 draws put the largest disagreement at 0.24, all under 1% of the biggest
        # weight here. A slab added twice, or not folded at all, moves the result by tens.
        atol = 1e-2 * dense.float().abs().max().item()
        torch.testing.assert_close(y, additive, rtol=1e-2, atol=atol)

        # And the arithmetic itself, against an exact unpack of the same codes.
        expected = _dense_reference(packed, scales, zeros)
        expected[:, idx] = outlier_w
        torch.testing.assert_close(y, x @ expected.t(), rtol=1e-2, atol=atol)


    def test_the_batched_path_converts_the_outlier_slab_once(self):
        # Prefill hands the buffers over as loaded, so without a cache every weight's
        # slab is cast per forward: 169 of them, ~31 MB of fp32 per prefill here. Count
        # the copies rather than timing them, since the slab is what gets re-cast.
        rows, cols = 40, 96
        packed, scales, zeros = _quantize(rows, cols, zero=6)
        idx = torch.tensor([1, 17, 90])
        slab = torch.randn(rows, idx.numel()).to(torch.bfloat16)
        a = torch.randn(4, cols)

        self.use_cache_mb(8)
        first = kt.batched_w4a16_gemm(a, packed, scales, zeros, outlier_idx=idx, outlier_w=slab)
        self.assertEqual(len(kt._CONVERTED), 1,
                         "the slab needs converting; the index is already int64")
        converted = kt._CONVERTED[id(slab)][2]
        self.assertIs(converted.dtype, torch.float32)

        second = kt.batched_w4a16_gemm(a, packed, scales, zeros, outlier_idx=idx, outlier_w=slab)
        self.assertIs(kt._CONVERTED[id(slab)][2], converted, "the next forward must not re-cast")
        torch.testing.assert_close(second, first)

        slab[0, 0] += 1.0  # the offload path rewrites these buffers between layers
        third = kt.batched_w4a16_gemm(a, packed, scales, zeros, outlier_idx=idx, outlier_w=slab)
        self.assertIsNot(kt._CONVERTED[id(slab)][2], converted, "a rewritten slab is re-cast")
        expected = a @ _dense_reference(packed, scales, zeros).t() + a[:, idx] @ slab.float().t()
        torch.testing.assert_close(third, expected, rtol=1e-5, atol=1e-5)


class TestCacheBudget(CacheCase):
    def test_budget_derives_from_free_ram_once(self):
        with mock.patch.object(kt, "_free_ram_bytes", return_value=9 * 1024 ** 3):
            self.assertEqual(kt.cache_limit_bytes(), 9 * 1024 ** 3 - RESERVE)
            self.assertIn("reserve", kt.cache_budget_note())
        with mock.patch.object(kt, "_free_ram_bytes", return_value=2 * 1024 ** 3):
            self.assertEqual(
                kt.cache_limit_bytes(), 9 * 1024 ** 3 - RESERVE, "the budget must not resize mid-run"
            )

    def test_the_packed_weights_are_charged_to_the_budget(self):
        # The container is streamed in after the probe, so its bytes are not part of the
        # RAM that was free when the budget was measured. Left out, a large model's
        # budget over-commits and the overflow goes to the pagefile.
        packed = 300 * 1024 ** 2
        with mock.patch.object(kt, "_free_ram_bytes", return_value=9 * 1024 ** 3):
            kt.set_packed_footprint(packed)
            self.assertEqual(kt.cache_limit_bytes(), 9 * 1024 ** 3 - RESERVE - packed)
            self.assertIn("packed", kt.cache_budget_note())
            with self.assertRaises(MemoryError) as caught:
                kt.require_dense_capacity(9 * 1024 ** 3 - RESERVE, "tight.trdc")
        self.assertIn("packed", str(caught.exception))

    def test_a_footprint_set_after_the_budget_is_fixed_changes_nothing(self):
        with mock.patch.object(kt, "_free_ram_bytes", return_value=9 * 1024 ** 3):
            self.assertEqual(kt.cache_limit_bytes(), 9 * 1024 ** 3 - RESERVE)
            kt.set_packed_footprint(1024 ** 3)
            self.assertEqual(kt.cache_limit_bytes(), 9 * 1024 ** 3 - RESERVE,
                             "one figure for the run: the loader sets it before the probe")

    def test_budget_never_goes_negative(self):
        with mock.patch.object(kt, "_free_ram_bytes", return_value=RESERVE // 4):
            self.assertEqual(kt.cache_limit_bytes(), 0)

    def test_override_win_the_ram_probe(self):
        for raw, expected in (("512", 512 * 1024 ** 2), ("0", 0), ("1.5", int(1.5 * 1024 ** 2))):
            with self.subTest(raw=raw):
                self.use_cache_mb(raw)
                with mock.patch.object(kt, "_free_ram_bytes", return_value=64 * 1024 ** 3):
                    self.assertEqual(kt.cache_limit_bytes(), expected)
                    self.assertIn("SPECTRA_DENSE_CACHE_MB", kt.cache_budget_note())

    def test_a_non_numeric_override_is_rejected(self):
        self.use_cache_mb("nonsense")
        with self.assertRaises(ValueError):
            kt.cache_limit_bytes()

    def test_load_is_refused_when_the_fp32_weights_cannot_fit(self):
        with mock.patch.object(kt, "_free_ram_bytes", return_value=9 * 1024 ** 3):
            kt.require_dense_capacity(7 * 1024 ** 3, "fits.trdc")  # 7 + 1 GiB reserve <= 9 GiB

            with self.assertRaises(MemoryError) as caught:
                kt.require_dense_capacity(9 * 1024 ** 3, "too-big.trdc")
            message = str(caught.exception)
            self.assertIn("too-big.trdc", message)
            self.assertIn("GiB", message)
            self.assertIn("SPECTRA_DENSE_CACHE_MB", message, "the message must name the override")

    def test_an_explicit_budget_overrides_the_refusal(self):
        self.use_cache_mb(512)
        with mock.patch.object(kt, "_free_ram_bytes", return_value=1024 ** 3):
            kt.require_dense_capacity(64 * 1024 ** 3, "streamed.trdc")


if __name__ == "__main__":
    unittest.main()
