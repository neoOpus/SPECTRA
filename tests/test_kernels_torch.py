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
# Two paths that unpack the same codes into the same half-precision blocks agree bit for
# bit -- zero difference over 1000 random packings -- so this tolerance guards a
# reordering, not rounding. Anything compared against a cached fp32 copy differs by half
# precision's rounding instead, and is judged against REFERENCE_TOL below.
SAME_PATH_TOL = dict(rtol=1e-5, atol=1e-5)
# Against the exact fp32 unpack the difference is half-precision accumulation: ~5e-3
# absolute where a row of the product lands near zero, 6.0e-4 of the output scale
# elsewhere, so rtol carries the scale and atol the near-zero rows. Over 1000 packings
# atol=3e-3 fails 76 elements and 4e-3 still fails one; 5e-3 tops out at 82% of the
# bound. Halving rtol there costs another three points and buys nothing.
REFERENCE_TOL = dict(rtol=1e-3, atol=5e-3)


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
        self.assertIs(kt._CACHE[id(packed)][2].dtype, torch.float32,
                      "a copy that fits is cached at the preferred dtype")

        self.use_cache_mb(0.001)
        streamed = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros)
        self.assertEqual(len(kt._CACHE), 0, "the tiny budget must force the streamed path")

        expected = x @ _dense_reference(packed, scales, zeros).t()
        # The streamed blocks are half precision, so the two disagree by that rounding.
        torch.testing.assert_close(streamed, cached, **REFERENCE_TOL)
        torch.testing.assert_close(streamed, expected, **REFERENCE_TOL)

    def test_the_streamed_path_unpacks_its_blocks_to_half_precision(self):
        # The streamed path keeps its blocks in fp16: the unpack writes half the bytes
        # and the GEMV that consumes the block reads half of them. _dequant_rows has no
        # default dtype, so this checks the dtype the production call site asks for.
        packed, scales, zeros = _quantize(24, 96, zero=8)
        with mock.patch.object(kt, "_dequant_rows", wraps=kt._dequant_rows) as spy:
            kt._streamed_project(torch.randn(1, 96), packed, scales, zeros)

        self.assertTrue(spy.called, "the streamed path must unpack at least one block")
        for call in spy.call_args_list:
            self.assertIs(call.kwargs["dtype"], torch.float16)

    def test_the_fp32_build_is_exact(self):
        # Every other comparison in this class allows half-precision slack; this pins the
        # unpack arithmetic itself, so a change in the build or in the reference has to
        # show up here instead of hiding inside a tolerance.
        for rows, cols, zero in ((64, 256, 5), (8, 32, 0)):
            with self.subTest(rows=rows, cols=cols):
                packed, scales, zeros = _quantize(rows, cols, zero=zero)
                dense, merged = kt._build_dense(packed, scales, zeros, torch.float32)
                self.assertFalse(merged, "no outliers were passed, so nothing merges")
                self.assertTrue(torch.equal(dense, _dense_reference(packed, scales, zeros)),
                                "the fp32 build must reproduce the exact unpack")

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
        # A batched GEMM and a block-wise stream disagree at a half ulp per output, and a
        # cached fp32 copy against half-precision blocks by the same rounding, so these
        # are judged against the reference tolerance.
        torch.testing.assert_close(streamed, cached, **REFERENCE_TOL)
        torch.testing.assert_close(streamed, expected, **REFERENCE_TOL)

        # Bias travels through the single-token entry point only, as in engine.py.
        self.use_cache_mb(8)
        cached_gemv = kt.fused_w4a16_gemv_hdsq(a[:1], packed, scales, zeros, bias=bias, **kwargs)
        self.use_cache_mb(0.001)
        streamed_gemv = kt.fused_w4a16_gemv_hdsq(a[:1], packed, scales, zeros, bias=bias, **kwargs)
        torch.testing.assert_close(streamed_gemv, cached_gemv, **REFERENCE_TOL)
        expected_gemv = (
            a[:1] @ _dense_reference(packed, scales, zeros).t()
            + a[:1, outlier_idx] @ outlier_w.t()
            + bias
        )
        torch.testing.assert_close(streamed_gemv, expected_gemv, **REFERENCE_TOL)

    def test_a_weight_over_the_quarter_cap_is_streamed_while_the_set_does_not_fit(self):
        # 1 MiB budget: one entry may claim at most 256 KiB of the cache and no single
        # weight more than half of what is free. A 1200-row weight is a 600 KiB half
        # copy, over both, so it is streamed: it would evict a layer that is needed again
        # on the very next token.
        for label, working_set in (("unknown", None), ("counted as zero", 0),
                                   ("above the budget", 2 * 1024 ** 2)):
            with self.subTest(working_set=label):
                self.use_cache_mb(1)
                if working_set is not None:
                    kt.set_dense_working_set(working_set)
                self.assertIsNone(kt._dense_weight(*_quantize(1200, 256)))
                self.assert_cached_bytes(0)

    def test_a_weight_over_the_quarter_cap_is_cached_when_the_whole_set_fits(self):
        # A head past the quarter cap is only streamed because caching it would evict a
        # layer that the next token needs. When the whole set fits nothing is evicted, so
        # a 600 KiB copy over the 256 KiB cap and a 200 KiB layer must both cache.
        self.use_cache_mb(1)
        head = _quantize(600, 256)  # 600 KiB, past the 256 KiB quarter cap
        layer = _quantize(200, 256)  # 200 KiB
        kt.set_dense_working_set((600 + 200) * 256 * 4)

        self.assertIsNotNone(kt._dense_weight(*head), "a fitting whole set must cache the head")
        self.assertIs(kt._CACHE[id(head[0])][2].dtype, torch.float32,
                      "a fitting set is cached at the preferred dtype")
        self.assertIsNotNone(kt._dense_weight(*layer))
        self.assert_cached_bytes((600 + 200) * 256 * 4)

    def test_a_set_that_exactly_fills_the_budget_still_caches_the_head(self):
        self.use_cache_mb(1)
        kt.set_dense_working_set(1024 ** 2)
        self.assertIsNotNone(kt._dense_weight(*_quantize(300, 256)))
        self.assert_cached_bytes(300 * 256 * 4)

    def test_lru_drops_the_least_recently_used_weight(self):
        # Four 256 KiB fp32 copies fill a 1 MiB budget exactly.
        self.use_cache_mb(1)
        weights = [_quantize(256, 256) for _ in range(5)]
        dense = [kt._dense_weight(*w) for w in weights[:4]]
        self.assertTrue(all(d is not None for d in dense), "the first four weights must all be cached")
        self.assert_cached_bytes(4 * 256 * 256 * 4)

        # A cache hit is a use: it must protect the entry from the next eviction.
        self.assertIs(kt._dense_weight(*weights[0]), dense[0])

        self.assertIsNotNone(kt._dense_weight(*weights[4]))
        keys = [id(w[0]) for w in weights]
        self.assertNotIn(keys[1], kt._CACHE, "the least recently used weight must be evicted")
        for index in (0, 2, 3, 4):
            self.assertIn(keys[index], kt._CACHE, f"weight {index} should have survived")
        self.assert_cached_bytes(4 * 256 * 256 * 4)

    def _fill_with_layer_weights(self, count, rows=400):
        """Cache `count` layer-sized weights (400 KiB of fp32 copy each)."""
        for _ in range(count):
            self.assertIsNotNone(kt._dense_weight(*_quantize(rows, 256)))

    def test_a_weight_inside_the_entry_cap_is_cached_in_half_precision(self):
        # 2 MiB budget, 512 KiB entry cap. Four layers hold 1.6 MiB in fp32, and an 800 KiB
        # fp32 copy is past the cap while its 400 KiB half copy is inside both the cap and
        # what is left, so it lands in half precision rather than streaming: streaming would
        # re-expand the packed weight on every token.
        self.use_cache_mb(2)
        kt.set_dense_working_set(4 * 1024 ** 2)  # above the budget, so the cap applies
        self._fill_with_layer_weights(4)  # four 400 KiB copies: 1.6 MiB held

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
        torch.testing.assert_close(cached, expected, **REFERENCE_TOL)
        torch.testing.assert_close(cached, streamed, **SAME_PATH_TOL)

    def test_a_weight_over_half_the_budget_streams_even_with_room_to_spare(self):
        # 1 MiB budget, empty cache, a 600 KiB weight: it would fit the room free, but a
        # copy over half the budget leaves too little for the weights the next token reads,
        # so the cap streams it in either dtype rather than letting one matrix take most
        # of the cache.
        self.use_cache_mb(1)
        self.assertIsNone(kt._WORKING_SET_BYTES)

        self.assertIsNone(kt._dense_weight(*_quantize(600, 256)))
        self.assert_cached_bytes(0)

    def test_a_weight_over_the_cap_is_cached_when_it_fits_the_free_budget(self):
        # The reported run, scaled down: a 519 MiB vocabulary head inside a 2070 MiB
        # budget whose footprint the loader never recorded, so the cap still applied and
        # the head streamed for ~650 ms a token. Here an empty 2 MiB cache and a 600 KiB
        # weight: over the 512 KiB cap, but it fits what is free, evicting nothing, so it
        # is kept at the preferred dtype rather than downgraded or streamed.
        self.use_cache_mb(2)
        self.assertIsNone(kt._WORKING_SET_BYTES)

        dense = kt._dense_weight(*_quantize(600, 256))

        self.assertIsNotNone(dense, "a weight that fits the free budget must not stream")
        self.assertIs(dense.dtype, torch.float32)
        self.assert_cached_bytes(600 * 256 * 4)

    def test_a_cached_weight_is_not_downgraded_by_its_own_footprint(self):
        # 2 MiB budget, 1.2 MiB of layers, then an 800 KiB weight: it fits in what is
        # left, so it caches. On the next call its own 800 KiB must not count as
        # competition, or the copy is evicted and rebuilt for nothing.
        self.use_cache_mb(2)
        self.assertIsNone(kt._WORKING_SET_BYTES)
        self._fill_with_layer_weights(3)  # three 400 KiB layers: 1.2 MiB held
        weight = _quantize(800, 256)

        first = kt._dense_weight(*weight)
        second = kt._dense_weight(*weight)

        self.assertIs(first.dtype, torch.float32)
        self.assertIs(second, first, "the cached copy must be served again")
        self.assert_cached_bytes(3 * (400 * 256 * 4) + (800 * 256 * 4))

    def test_a_copy_is_half_precision_only_when_the_preferred_one_does_not_fit(self):
        # The preferred copy is fp32 whenever the whole set fits: a CPU GEMV projects it
        # about a quarter faster than the half copy.
        self.use_cache_mb(4)
        kt.set_dense_working_set(400 * 256 * 4)

        dense = kt._dense_weight(*_quantize(400, 256))

        self.assertIs(dense.dtype, torch.float32)
        self.assert_cached_bytes(400 * 256 * 4)

        # When the preferred copy would have to evict what is already resident, half
        # precision is the fallback: 512 rows are 512 KiB in fp32 (past the 256 KiB entry
        # cap of a 1 MiB budget) but a 256 KiB half copy, which fits what is free.
        self.use_cache_mb(1)
        kt.set_dense_working_set(3 * 1024 ** 2)
        self._fill_with_layer_weights(3, rows=256)  # three 256 KiB copies: 768 KiB held

        dense = kt._dense_weight(*_quantize(512, 256))

        self.assertIs(dense.dtype, torch.float16)
        self.assert_cached_bytes(512 * 256 * 2 + 3 * 256 * 256 * 4)

    def test_a_budget_below_the_layer_set_keeps_only_the_head(self):
        # The measured cliff: 1 MiB budget, 2 MiB of layers and a 400 KiB head. Every
        # layer weight would be evicted before the next pass read it, so none is cached
        # and nothing is rebuilt twice; the head, read once per token, stays resident.
        self.use_cache_mb(1)
        layers = [_quantize(256, 256) for _ in range(8)]
        head = _quantize(400, 256)
        layer_bytes = 8 * 256 * 256 * 4
        head_bytes = 400 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes, head_packed=head[0])

        self.assertIsNone(kt._dense_weight(*layers[0]), "no layer weight may be kept")
        first_head = kt._dense_weight(*head)
        self.assertIs(first_head.dtype, torch.float32, "the head fits the budget as it is")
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
        layers = [_quantize(256, 256) for _ in range(8)]
        head = _quantize(900, 256)
        layer_bytes = 8 * 256 * 256 * 4
        head_bytes = 900 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes, head_packed=head[0])
        self.assertLessEqual(layer_bytes, 2 * 1024 ** 2, "the layers alone must fit")
        self.assertGreater(layer_bytes + head_bytes, 2 * 1024 ** 2, "both must not")

        for layer in layers:
            self.assertIsNone(kt._dense_weight(*layer), "a layer that would evict the head streams")
        self.assertIsNotNone(kt._dense_weight(*head))
        self.assert_cached_bytes(head_bytes)

    def test_the_head_stays_resident_when_only_it_fits_the_budget(self):
        # Below the layer set, the head is the one matrix every token reads: half a
        # megabyte of copy beats re-expanding 151936 rows a token.
        self.use_cache_mb(1)
        head = _quantize(1200, 256)  # 1.2 MiB in fp32, 600 KiB as the half fallback
        head_bytes = 1200 * 256 * 4
        kt.set_dense_working_set(head_bytes + 6 * 256 * 256 * 4,
                                 head_packed=head[0])

        dense = kt._dense_weight(*head)

        self.assertIs(dense.dtype, torch.float16, "over the budget, so half precision it is")
        self.assert_cached_bytes(1200 * 256 * 2)

    def test_a_head_too_large_for_the_budget_is_streamed(self):
        self.use_cache_mb(1)
        head = _quantize(2400, 256)  # 2.4 MiB in fp32 and 1.2 MiB as a half copy
        head_bytes = 2400 * 256 * 4
        kt.set_dense_working_set(head_bytes + 6 * 256 * 256 * 4,
                                 head_packed=head[0])

        self.assertIsNone(kt._dense_weight(*head))
        self.assert_cached_bytes(0)

    def test_a_tighter_budget_streams_the_layers_it_already_holds(self):
        # A second load in this process can re-describe the footprint; when that puts the
        # budget below the set, a layer entry from the wider policy must not keep its room,
        # or the head is evicted every step to make it.
        self.use_cache_mb(2)
        layers = [_quantize(256, 256) for _ in range(4)]
        head = _quantize(400, 256)
        layer_bytes = 4 * 256 * 256 * 4
        head_bytes = 400 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes, head_packed=head[0])
        self.assertTrue(all(kt._dense_weight(*layer) is not None for layer in layers))
        self.assertIsNotNone(kt._dense_weight(*head))

        kt.set_dense_working_set(3 * (layer_bytes + head_bytes), head_packed=head[0])

        self.assertIsNone(kt._dense_weight(*layers[0]), "the layer must stream now")
        self.assert_cached_bytes(3 * 256 * 256 * 4 + head_bytes)

    def test_in_place_edit_invalidates_the_cached_copy(self):
        self.use_cache_mb(8)
        packed, scales, zeros = _quantize(32, 64)
        before = kt._dense_weight(packed, scales, zeros)

        packed[0, 0, 0] ^= 0x11  # the engine's offload buffers rewrite weights between layers
        after = kt._dense_weight(packed, scales, zeros)

        self.assertIsNot(before, after, "a rewritten weight must not serve the stale dense copy")
        torch.testing.assert_close(after.float(), _dense_reference(packed, scales, zeros),
                                   **REFERENCE_TOL)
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
        # Everything is a multiple of 1/32 here and the sum runs to ~1e3, so half precision
        # accumulates at ~1e-3 of that scale: judge against the largest output instead of a
        # fixed atol, which a near-zero entry would otherwise trip.
        projected = x @ expected.t()
        torch.testing.assert_close(y, projected, rtol=1e-2,
                                   atol=1e-3 * projected.abs().max().item())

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

        def converted():
            """What the memo holds for this slab, keyed by buffer id and dtype."""
            return kt._CONVERTED[(id(slab), torch.float32)][2]

        self.use_cache_mb(8)
        first = kt.batched_w4a16_gemm(a, packed, scales, zeros, outlier_idx=idx, outlier_w=slab)
        self.assertEqual(len(kt._CONVERTED), 1,
                         "the slab needs converting; the index is already int64")
        copy = converted()
        self.assertIs(copy.dtype, torch.float32)

        second = kt.batched_w4a16_gemm(a, packed, scales, zeros, outlier_idx=idx, outlier_w=slab)
        self.assertIs(converted(), copy, "the next forward must not re-cast")
        torch.testing.assert_close(second, first)

        slab[0, 0] += 1.0  # the offload path rewrites these buffers between layers
        third = kt.batched_w4a16_gemm(a, packed, scales, zeros, outlier_idx=idx, outlier_w=slab)
        self.assertIsNot(converted(), copy, "a rewritten slab is re-cast")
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


class TestConversionMemoPerDtype(CacheCase):
    """A bias is wanted at two dtypes; one entry used to answer both, wrongly."""

    def test_fp32_and_fp16_entries_do_not_collide(self):
        slab = torch.randn(4, dtype=torch.bfloat16)
        as_fp32 = kt._converted(slab, torch.float32)
        as_fp16 = kt._converted(slab, torch.float16)
        self.assertEqual(as_fp32.dtype, torch.float32)
        self.assertEqual(as_fp16.dtype, torch.float16)
        self.assertIs(kt._converted(slab, torch.float32), as_fp32)


if __name__ == "__main__":
    unittest.main()
