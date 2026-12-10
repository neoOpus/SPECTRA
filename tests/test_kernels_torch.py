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
#
# Passing at this tolerance means agreement inside it, never bit-identity with fp32. The
# fp16 copy is the path these comparisons exist for -- it is the whole-set tier whenever
# the budget lands between half and all of the footprint, which is now the default below
# it -- and at model scale that copy is outside these bounds: one decode step of the 0.5B
# container with every weight in fp16 against the fp32 cached run differs by up to 0.219
# of logit, mean 0.038, on logits with a standard deviation of 3.15 -- 14 fp16 ulp at the
# largest logit, a median of 16 ulp per logit, 200 at worst above |logit| 1. Top-1 and
# top-5 are unchanged. The 128- and 256-wide rows here stay inside the bounds because their
# accumulation is shorter; do not read a green fp16 case as fp32 parity, and do not carry
# this tolerance to model outputs.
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
        self._pin_backup = os.environ.pop("SPECTRA_DENSE_PIN", None)
        self._clear()

    def tearDown(self):
        os.environ.pop("SPECTRA_DENSE_CACHE_MB", None)
        os.environ.pop("SPECTRA_DENSE_PIN", None)
        self._clear()
        if self._env_backup is not None:
            os.environ["SPECTRA_DENSE_CACHE_MB"] = self._env_backup
        if self._pin_backup is not None:
            os.environ["SPECTRA_DENSE_PIN"] = self._pin_backup

    def _clear(self):
        kt._CACHE.clear()
        kt._MERGED.clear()
        kt._CONVERTED.clear()
        kt._CACHE_BYTES = 0
        kt._CACHE_LIMIT = None
        kt._CACHE_SOURCE = None
        kt._PACKED_BYTES = None
        kt._HEAD_BYTES = 0
        kt._WORKING_SET_BYTES = None
        kt._PINNED = None
        kt._PLAN_SIZES = None
        kt._PLAN_KEY = None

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

    def test_a_fitting_set_caches_every_weight_however_large(self):
        # 800 KiB of weights in a 1 MiB budget: 600 KiB is most of the cache, and nothing
        # is evicted, so the size of one entry is not a reason to stream it.
        self.use_cache_mb(1)
        head = _quantize(600, 256)
        layer = _quantize(200, 256)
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

    def test_a_half_precision_copy_projects_like_the_streamed_weight(self):
        # The whole-set fp16 tier in miniature: the copy this keeps is half precision, and
        # it is compared within REFERENCE_TOL, so a pass says it agrees to 1e-3/5e-3 on
        # this 256-wide row -- not that it equals the fp32 projection.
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

    def test_a_weight_under_the_whole_budget_is_cached_without_a_footprint(self):
        # The reported run, scaled down: a 519 MiB vocabulary head inside a 2070 MiB
        # budget whose footprint the loader never recorded, so a cap streamed it for
        # ~650 ms a token. Here an empty 2 MiB cache and a 600 KiB weight: most of the
        # budget, but nothing is evicted to hold it, so it is kept as it is.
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

        # With no footprint recorded, a copy larger than the whole budget falls back to
        # half precision: 1200 rows are 1.2 MiB in fp32 but a 600 KiB half copy, inside
        # the 1 MiB budget. At twice that size even the half copy cannot fit.
        for rows, wanted in ((1200, torch.float16), (2400, None)):
            with self.subTest(rows=rows):
                self.use_cache_mb(1)
                dense = kt._dense_weight(*_quantize(rows, 256))
                if wanted is None:
                    self.assertIsNone(dense)
                    self.assert_cached_bytes(0)
                else:
                    self.assertIs(dense.dtype, wanted)
                    self.assert_cached_bytes(rows * 256 * 2)

    def test_the_half_precision_head_stays_within_one_ulp_of_the_fp32_logits(self):
        # Unit tolerances cannot judge this case: REFERENCE_TOL is atol 5e-3 on rows 128-256
        # wide, and a head-wide fp16 logit is rounded by up to one fp16 spacing -- 0.0625 at
        # the 0.5B container's |logit| of ~65, which is what its fp16 head measures against
        # the fp32 run. The tier is not given a wider accumulator for it: the rounding is the
        # fp16 GEMM's own output (mm on half inputs returns half), an fp32 output would need
        # an fp32 GEMM and twice the bytes this tier exists to halve, and the cached-versus-
        # streamed ulp below survives either way. So the delta is pinned here, in ulps of the
        # fp16 output, on a shape that reproduces the regime: 4096 x 896 with a head's
        # outlier columns puts the largest logit at 81, one fp16 ulp at 0.0625, and the two
        # fp16 paths 0.41 ulp and 0.70 ulp from fp32 and from each other.
        rows, cols = 4096, 896
        torch.manual_seed(7)
        packed, scales, zeros = _compressor_shaped(rows, cols, (3, 41, 500), scale=0.125)
        outlier_idx = torch.tensor([3, 41, 500])
        outlier_w = torch.randn(rows, 3)
        x = torch.randn(1, cols)
        set_bytes = rows * cols * 4

        def logits(cache_mb):
            self.use_cache_mb(cache_mb)
            kt.set_dense_working_set(set_bytes)
            return kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros,
                                            outlier_idx=outlier_idx, outlier_w=outlier_w)

        # A megabyte per stream block, so the streamed arm really splits the head up.
        with mock.patch.object(kt, "_STREAM_BLOCK_BYTES", 1024 ** 2):
            fp32 = logits(16)                  # the 14 MiB set whole, as fp32
            self.assertIs(kt._CACHE[id(packed)][2].dtype, torch.float32, "fp32 tier")
            half = logits(8)                   # the whole set as fp16
            self.assertIs(kt._CACHE[id(packed)][2].dtype, torch.float16, "half tier")
            streamed = logits(1)               # under half the set: fill and stream
            self.assertNotIn(id(packed), kt._CACHE, "the streamed arm keeps nothing")

        as_half = fp32.half()
        one_ulp = (torch.nextafter(as_half, torch.tensor(float("inf"))) - as_half).float()
        for name, arm in (("cached fp16", half), ("streamed fp16", streamed)):
            moved = (arm - fp32).abs().max().item()
            self.assertLessEqual(moved, one_ulp.max().item(),
                                 f"{name} moved more than one fp16 ulp from fp32")
            self.assertGreater(moved, REFERENCE_TOL["atol"],
                               f"{name} is inside REFERENCE_TOL, so nothing guards this case")
        self.assertLessEqual((streamed - half).abs().max().item(), one_ulp.max().item(),
                             "the two fp16 paths differ by rounding order, not by tier")
        self.assertEqual(half.argmax().item(), fp32.argmax().item(), "fp16 top-1 must match")
        self.assertEqual(streamed.argmax().item(), fp32.argmax().item(), "streamed top-1 too")

    def test_the_half_precision_head_adds_no_rounding_of_its_own_in_prefill(self):
        # Decode rounds the fp16 GEMM's output; prefill never runs a half tensor at all --
        # it casts the stored copy up and runs an fp32 GEMM -- so the fp32-versus-fp16
        # difference there is the weight rounding alone. That is the case the 0.5B container
        # shows on prefill logits (0.0625 at |logit| ~65, one fp16 spacing of the logits),
        # and nothing else pins it: the unit tolerances are row-width bound, and the decode
        # test above measures a different rounding. Reproducing the fp16 arm with an fp32
        # matmul over its own stored copy is exact here (0.000000 measured), so a policy
        # change that starts adding its own error -- an activation cast, a half GEMM, a
        # double-counted merge -- fails this rather than moving logits quietly.
        rows, cols = 4096, 896
        torch.manual_seed(7)
        packed, scales, zeros = _compressor_shaped(rows, cols, (3, 41, 500), scale=0.125)
        outlier_idx = torch.tensor([3, 41, 500])
        outlier_w = torch.randn(rows, 3)
        x = torch.randn(8, cols)                    # prefill sized: single=False
        set_bytes = rows * cols * 4

        def logits(cache_mb):
            self.use_cache_mb(cache_mb)
            kt.set_dense_working_set(set_bytes)
            out = kt.fused_w4a16_gemv_hdsq(x, packed, scales, zeros,
                                           outlier_idx=outlier_idx, outlier_w=outlier_w)
            return out, kt._CACHE[id(packed)][2]

        fp32, copy32 = logits(16)                   # the 14 MiB set whole, as fp32
        half, copy16 = logits(8)                    # the whole set as fp16
        self.assertIs(copy32.dtype, torch.float32, "fp32 tier")
        self.assertIs(copy16.dtype, torch.float16, "half tier")

        # Bit-exact, not tolerant: prefill adds nothing of its own to either copy.
        self.assertTrue(torch.equal(fp32, torch.nn.functional.linear(x, copy32)),
                        "the fp32 tier must be its own copy projected, to the bit")
        self.assertTrue(torch.equal(half, torch.nn.functional.linear(x, copy16.float())),
                        "prefill must project the fp16 copy as fp32, to the bit")

        as_half = fp32.half()
        one_ulp = (torch.nextafter(as_half, torch.tensor(float("inf"))) - as_half).float()
        moved = (half - fp32).abs().max().item()
        self.assertLessEqual(moved, one_ulp.max().item(),
                             "the fp16 head moved more than one fp16 ulp in prefill")
        self.assertLess(moved / fp32.abs().max().item(), 1e-3,
                        "weight rounding, not a change of accumulation")
        self.assertTrue(torch.equal(half.argmax(dim=1), fp32.argmax(dim=1)),
                        "every row's top-1 must survive the half store")


    def test_a_set_too_large_for_the_cache_fills_the_budget_from_the_front(self):
        # 1 MiB budget, 3.2 MiB of weights: neither dtype holds the set, so the budget goes
        # to the weights the pass reaches first and the rest streams, unbuilt. Measured at
        # 768 MiB: 370 ms a pass that way against 812 for keeping the head alone.
        self.use_cache_mb(1)
        layers = [_quantize(256, 256) for _ in range(8)]   # 128 KiB each at half
        head = _quantize(1200, 256)                        # 600 KiB at half
        kt.set_dense_working_set(8 * 256 * 256 * 4 + 1200 * 256 * 4)

        pinned = [kt._dense_weight(*layer) for layer in layers]
        self.assertTrue(all(d is not None and d.dtype is torch.float16 for d in pinned),
                        "the fill keeps the weights it has room for, at half precision")
        self.assertIsNone(kt._dense_weight(*head), "whatever does not fit streams")
        self.assert_cached_bytes(8 * 256 * 256 * 2)

        again = [kt._dense_weight(*layer) for layer in layers]
        self.assertTrue(all(a is d for a, d in zip(again, pinned)),
                        "the next pass must read the same copies, not rebuild them")

    def test_the_partial_tier_pins_the_head_then_a_layer_prefix(self):
        # A budget under half the set: the head is pinned first, because the pass reaches it
        # last and a first-come fill never has room left for it, then whole layers in pass
        # order while the budget lasts. 600 KiB of head plus three 128 KiB layers is 984 of
        # 1024; the five remaining layers stream. On the 0.5B container at 900 MiB the head
        # alone being left out cost 260 MiB of re-unpack a token and 218 MiB of idle budget.
        self.use_cache_mb(1)
        head = _quantize(1200, 256)                        # 1.2 MiB dense, 600 KiB at half
        layers = [_quantize(256, 256) for _ in range(8)]   # 256 KiB dense, 128 KiB at half
        sizes = [(id(head[0]), 1200 * 256 * 4)]
        sizes += [(id(layer[0]), 256 * 256 * 4) for layer in layers]
        kt.set_dense_working_set((1200 + 8 * 256) * 256 * 4, sizes)

        self.assertEqual(kt.pinned_keys(), {id(head[0]), id(layers[0][0]),
                                            id(layers[1][0]), id(layers[2][0])},
                         "the plan is the head and the first three layers, 984 KiB of 1024")

        pinned_head = kt._dense_weight(*head)
        self.assertIsNotNone(pinned_head, "the largest weight must be pinned, not streamed")
        self.assertIs(pinned_head.dtype, torch.float16)
        pinned_layers = [kt._dense_weight(*layer) for layer in layers]
        self.assertTrue(all(d is not None for d in pinned_layers[:3]))
        self.assertTrue(all(d is None for d in pinned_layers[3:]),
                        "what the budget cannot hold streams, unbuilt")
        self.assert_cached_bytes(984 * 1024)

        # Pinned means pinned: the next pass reads the same copies and evicts nothing, even
        # though a streamed layer is asked for in between.
        self.assertIs(kt._dense_weight(*layers[7]), None)
        self.assertIs(kt._dense_weight(*head), pinned_head)
        again = [kt._dense_weight(*layer) for layer in layers[:3]]
        self.assertTrue(all(a is b for a, b in zip(again, pinned_layers)),
                        "a fill must never drop or rebuild what it kept")
        self.assert_cached_bytes(984 * 1024)

    def test_the_partial_tier_spends_the_budget_on_as_many_weights_as_fit(self):
        # The shape the 900 MiB run uses on the 0.5B container: a set just over the budget at
        # half the bytes, so every weight but the last few is kept. Measured there at 900 MiB:
        # 163 of 169 weights resident, 899 MiB of the 900 MiB budget, 352 ms a token against
        # 1113 for keeping the head alone (4 interleaved rounds, 3.2x).
        self.use_cache_mb(1)
        head = _quantize(800, 256)                         # 800 KiB dense, 400 KiB at half
        layers = [_quantize(148, 256) for _ in range(9)]   # 148 KiB dense, 74 KiB at half
        sizes = [(id(head[0]), 800 * 256 * 4)]
        sizes += [(id(layer[0]), 148 * 256 * 4) for layer in layers]
        kt.set_dense_working_set((800 + 9 * 148) * 256 * 4, sizes)

        self.assertEqual(kt.pinned_keys(),
                         {id(head[0])} | {id(layer[0]) for layer in layers[:8]},
                         "the head and every layer the budget reaches, 992 KiB of 1024")

        spent = 800 * 256 * 2 + 8 * 148 * 256 * 2
        self.assertLess(1024 ** 2 - spent, 148 * 256 * 2,
                        "no weight's worth of the budget may be left idle")

        self.assertIs(kt._dense_weight(*head).dtype, torch.float16)
        kept = [kt._dense_weight(*layer) for layer in layers[:8]]
        self.assertTrue(all(d is not None and d.dtype is torch.float16 for d in kept))
        self.assertIsNone(kt._dense_weight(*layers[8]), "the one weight over the budget streams")
        self.assert_cached_bytes(spent)

        again = [kt._dense_weight(*layer) for layer in layers[:8]]
        self.assertTrue(all(a is b for a, b in zip(again, kept)),
                        "a pinned weight is never rebuilt or evicted")
        self.assert_cached_bytes(spent)

    def _lower_budget_without_clearing(self, mb):
        """Switch the budget as bench.py does, and leave everything else as it was.

        The budget is resolved once, so a switch has to drop it. The cache, the plan memo
        and the recorded sizes are left exactly as the larger budget left them: that is
        the state the stale plan was served in.
        """
        os.environ["SPECTRA_DENSE_CACHE_MB"] = str(mb)
        kt._CACHE_LIMIT = None
        kt._CACHE_SOURCE = None

    def test_a_lowered_budget_rebuilds_the_plan_before_it_serves_a_weight(self):
        # Fill at 2 MiB, then lower the override to 1 MiB with the cache and the plan memo
        # untouched, as a mid-session switch does. A pass then reads the same weights; the
        # plan has to be derived again against the budget now in force, and an entry it no
        # longer names must leave the cache instead of being served. The run this mirrors
        # kept 9 of 9 weights and 1662976 bytes against a 1 MiB budget (614400 over).
        self.use_cache_mb(2)
        head = _quantize(600, 256)                          # 600 KiB dense, 300 at half
        layers = [_quantize(256, 256) for _ in range(6)]    # 256 KiB dense, 128 at half
        sizes = [(id(head[0]), 600 * 256 * 4)]
        sizes += [(id(layer[0]), 256 * 256 * 4) for layer in layers]
        kt.set_dense_working_set((600 + 6 * 256) * 256 * 4, sizes)

        # 2 MiB holds the whole set at half: the head and all six layers, 1068 KiB.
        kept = [kt._dense_weight(*layer) for layer in layers]
        kept_head = kt._dense_weight(*head)
        self.assertTrue(all(d is not None and d.dtype is torch.float16 for d in kept),
                        "the six layers must be kept as half copies")
        self.assertIs(kept_head.dtype, torch.float16)
        self.assertEqual(kt._PINNED, {id(head[0])} | {id(layer[0]) for layer in layers})
        self.assert_cached_bytes((600 + 6 * 256) * 256 * 2)

        self._lower_budget_without_clearing(1)

        # The first weight of the next pass is the moment the plan is derived again.
        first = kt._dense_weight(*layers[0])
        self.assertIs(first, kept[0], "a weight the new plan keeps is served, not rebuilt")
        self.assertEqual(kt._PINNED, {id(head[0])} | {id(layer[0]) for layer in layers[:5]},
                         "the head and the first five layers: 940 KiB of the 1 MiB budget")
        self.assertEqual(set(kt._CACHE), kt._PINNED,
                         "the cache must hold exactly the plan derived for this budget")
        self.assert_cached_bytes((600 + 5 * 256) * 256 * 2)
        self.assertLessEqual(kt._CACHE_BYTES, kt.cache_limit_bytes(),
                             "the filled cache must fit the budget it was switched to")

        # Kept means kept: the same copies are read again, and the dropped weight streams
        # instead of being served from the copy the larger budget made.
        self.assertIs(kt._dense_weight(*head), kept_head)
        self.assertIsNone(kt._dense_weight(*layers[5]), "the plan drops it, so it streams")
        self.assert_cached_bytes((600 + 5 * 256) * 256 * 2)

    def test_a_lowered_budget_in_pass_order_drops_the_copy_the_pass_reaches_last(self):
        # The fill policy that derives no set from the sizes: the copies are kept in pass
        # order while there is room. A lower budget has to pay for the front of that order
        # and drop the tail, or the larger copies sit over the limit and the fill has no
        # room to spend. Nothing names them for removal, so this is the case the size plan
        # could not cover.
        self.use_cache_mb(2)
        os.environ["SPECTRA_DENSE_PIN"] = "pass"
        head = _quantize(600, 256)                          # 600 KiB dense, 300 at half
        layers = [_quantize(256, 256) for _ in range(6)]    # 256 KiB dense, 128 at half
        sizes = [(id(head[0]), 600 * 256 * 4)]
        sizes += [(id(layer[0]), 256 * 256 * 4) for layer in layers]
        kt.set_dense_working_set((600 + 6 * 256) * 256 * 4, sizes)

        # The pass reaches the layers first and the head last, and 2 MiB pays for all of
        # them: 768 KiB of layers and 300 KiB of head, 1068 KiB in pass order.
        kept = [kt._dense_weight(*layer) for layer in layers]
        self.assertTrue(all(d is not None and d.dtype is torch.float16 for d in kept))
        kept_head = kt._dense_weight(*head)
        self.assertIsNotNone(kept_head)
        self.assertIsNone(kt._PINNED, "the pass policy derives no set")
        self.assert_cached_bytes((600 + 6 * 256) * 256 * 2)

        self._lower_budget_without_clearing(1)

        first = kt._dense_weight(*layers[0])
        self.assertIs(first, kept[0], "the front of the pass order must be kept as it was")
        # 1 MiB pays for the six layers and then 256 KiB is left, which is not the head's
        # 300 KiB -- so the head is the copy a fill starting now would not reach.
        self.assertEqual(set(kt._CACHE), {id(layer[0]) for layer in layers})
        self.assert_cached_bytes(6 * 256 * 256 * 2)
        self.assertLessEqual(kt._CACHE_BYTES, kt.cache_limit_bytes(),
                             "the filled cache must fit the budget it was switched to")
        self.assertIsNone(kt._dense_weight(*head), "the tail of the pass order streams")
        self.assert_cached_bytes(6 * 256 * 256 * 2)

    def test_the_half_copy_that_fills_the_budget_to_the_byte_is_kept(self):
        # The boundary the plan and the fill must judge the same way: a copy whose bytes
        # take the budget to exactly the limit. The plan admits on <= and the fill refuses
        # only on >, so both keep it. The 941 MiB run on the 0.5B container is this shape:
        # 942.16 MiB of half copies against 941, so the last copy is what does not fit and
        # everything before it is kept, 940.62 MiB of the 941.
        self.use_cache_mb(1)
        head = _quantize(1024, 256)                        # 512 KiB at half
        layers = [_quantize(256, 256) for _ in range(5)]   # 128 KiB at half each
        sizes = [(id(head[0]), 1024 * 256 * 4)]
        sizes += [(id(layer[0]), 256 * 256 * 4) for layer in layers]
        kt.set_dense_working_set((1024 + 5 * 256) * 256 * 4, sizes)

        self.assertEqual(kt.pinned_keys(),
                         {id(head[0])} | {id(layer[0]) for layer in layers[:4]},
                         "512 KiB plus four 128 KiB copies is the whole 1 MiB budget")
        for weight in [head] + layers[:4]:
            self.assertIsNotNone(kt._dense_weight(*weight))
        self.assert_cached_bytes(1024 ** 2)
        self.assertIsNone(kt._dense_weight(*layers[4]),
                          "the copy that would go one weight over the budget streams")

    def test_a_weight_too_big_for_the_whole_budget_is_never_pinned(self):
        # The must-fit-at-all rule outranks the plan: a matrix whose half-precision copy is
        # larger than the entire budget cannot be kept, and the fill leaves it to stream
        # instead of evicting everything else to hold part of it.
        self.use_cache_mb(1)
        head = _quantize(300, 256)                         # 150 KiB at half, fits
        vast = _quantize(4096, 256)                        # 2 MiB at half: over the whole budget
        sizes = [(id(head[0]), 300 * 256 * 4), (id(vast[0]), 4096 * 256 * 4)]
        kt.set_dense_working_set((4096 + 300) * 256 * 4, sizes)

        self.assertEqual(kt.pinned_keys(), {id(head[0])}, "only the head fits")
        self.assertIsNotNone(kt._dense_weight(*head))
        self.assertIsNone(kt._dense_weight(*vast),
                          "a weight that cannot fit the budget on its own must stream")
        self.assert_cached_bytes(300 * 256 * 2)

    def test_a_budget_that_holds_the_layer_set_still_caches_them(self):
        # Same weights, twice the budget: the layers fit, so nothing is streamed and the
        # old LRU behaviour is unchanged.
        self.use_cache_mb(2)
        layers = [_quantize(256, 256) for _ in range(6)]
        head = _quantize(400, 256)
        layer_bytes = 6 * 256 * 256 * 4
        head_bytes = 400 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes)

        self.assertTrue(all(kt._dense_weight(*layer) is not None for layer in layers))
        self.assertIsNotNone(kt._dense_weight(*head))
        self.assert_cached_bytes(layer_bytes + head_bytes)

    def test_a_budget_under_the_set_keeps_all_of_it_at_half_precision(self):
        # The zone this policy exists for: 2.9 MiB of weights in a 2 MiB budget. The whole
        # set fits at half the bytes, so every weight stays resident in fp16 instead of
        # the head staying alone while every layer streams and is unpacked each token.
        self.use_cache_mb(2)
        layers = [_quantize(256, 256) for _ in range(8)]
        head = _quantize(900, 256)
        layer_bytes = 8 * 256 * 256 * 4
        head_bytes = 900 * 256 * 4
        kt.set_dense_working_set(layer_bytes + head_bytes)
        self.assertGreater(layer_bytes + head_bytes, 2 * 1024 ** 2,
                           "the whole set must not fit as it stands")
        self.assertLessEqual(layer_bytes + head_bytes, 4 * 1024 ** 2,
                            "but it must fit at half the bytes")

        for layer in layers:
            self.assertIs(kt._dense_weight(*layer).dtype, torch.float16,
                          "a set that only fits at half is kept whole")
        self.assertIs(kt._dense_weight(*head).dtype, torch.float16)
        self.assert_cached_bytes((layer_bytes + head_bytes) // 2)

    def test_a_budget_just_under_the_set_still_keeps_all_of_it(self):
        # The reported cliff: a budget one MiB under the footprint of the weights a pass
        # reads. Nothing may be left to stream when the whole set fits at half the bytes,
        # or the next pass finds its own weights evicted and re-expands every one.
        for extra_rows, label in ((64, "just over the budget"), (512, "half again")):
            with self.subTest(label):
                self.use_cache_mb(1)
                layers = [_quantize(100, 256) for _ in range(4)]  # 400 KiB together
                head = _quantize(700 + extra_rows, 256)
                total = (4 * 100 + 700 + extra_rows) * 256 * 4
                kt.set_dense_working_set(total)
                self.assertGreater(total, 1024 ** 2, "past the budget as it stands")
                self.assertLessEqual(total, 2 * 1024 ** 2, "inside it at half the bytes")

                for weight in layers + [head]:
                    self.assertIs(kt._dense_weight(*weight).dtype, torch.float16)
                self.assert_cached_bytes(total // 2)

    def test_the_first_weight_of_a_set_too_large_to_hold_takes_the_room(self):
        # The fill spends the budget in pass order: half a megabyte of copy here beats
        # re-expanding 1200 rows a token.
        self.use_cache_mb(1)
        head = _quantize(1200, 256)  # 1.2 MiB in fp32, 600 KiB as the half fallback
        head_bytes = 1200 * 256 * 4
        kt.set_dense_working_set(head_bytes + 6 * 256 * 256 * 4)

        dense = kt._dense_weight(*head)

        self.assertIs(dense.dtype, torch.float16, "over the budget, so half precision it is")
        self.assert_cached_bytes(1200 * 256 * 2)

    def test_a_weight_too_large_for_the_budget_streams(self):
        self.use_cache_mb(1)
        head = _quantize(2400, 256)  # 2.4 MiB in fp32 and 1.2 MiB as a half copy
        head_bytes = 2400 * 256 * 4
        kt.set_dense_working_set(head_bytes + 6 * 256 * 256 * 4)

        self.assertIsNone(kt._dense_weight(*head))
        self.assert_cached_bytes(0)

    def test_a_second_footprint_moves_a_cached_copy_to_the_dtype_now_wanted(self):
        # A second load in this process can re-describe the footprint. A copy built as fp32
        # under a set that fit must not be served once the set only fits at half the bytes.
        self.use_cache_mb(2)
        weight = _quantize(400, 256)
        kt.set_dense_working_set(400 * 256 * 4)
        before = kt._dense_weight(*weight)
        self.assertIs(before.dtype, torch.float32)

        kt.set_dense_working_set(3 * 1024 ** 2)

        after = kt._dense_weight(*weight)
        self.assertIsNot(after, before)
        self.assertIs(after.dtype, torch.float16)
        self.assert_cached_bytes(400 * 256 * 2)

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
        kt.set_dense_working_set(4 * 1024 ** 2)  # above the budget, so the set is kept at half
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
            # Refused only once even the half-precision footprint is over the budget.
            limit = 9 * 1024 ** 3 - RESERVE - packed
            with self.assertRaises(MemoryError) as caught:
                kt.require_dense_capacity(2 * limit + 2, "tight.trdc")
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

    def test_the_budget_is_floored_at_the_head_half_copy(self):
        # The probe is taken while the weights are still being streamed in, and the head
        # is the one weight every token reads: a host that is merely busy keeps it rather
        # than unpacking the largest matrix in the model on every token.
        with mock.patch.object(kt, "_free_ram_bytes", return_value=RESERVE + 64 * 1024 ** 2):
            self.assertEqual(kt.cache_limit_bytes(), 64 * 1024 ** 2)
            kt._CACHE_LIMIT = None
            kt.set_head_footprint(1024 * 1024 ** 2)
            self.assertEqual(kt.cache_limit_bytes(), 512 * 1024 ** 2,
                             "half of the head, not the probe result")

    def test_no_named_head_leaves_the_probe_alone(self):
        with mock.patch.object(kt, "_free_ram_bytes", return_value=RESERVE + 64 * 1024 ** 2):
            kt.set_head_footprint(0)
            self.assertEqual(kt.cache_limit_bytes(), 64 * 1024 ** 2)

    def test_the_override_is_not_floored(self):
        self.use_cache_mb(1)
        kt.set_head_footprint(1024 * 1024 ** 2)
        with mock.patch.object(kt, "_free_ram_bytes", return_value=64 * 1024 ** 3):
            self.assertEqual(kt.cache_limit_bytes(), 1024 ** 2)
            kt.require_dense_capacity(64 * 1024 ** 3, "streamed.trdc")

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

    def test_load_is_refused_only_when_the_weights_do_not_fit_at_half_either(self):
        # A budget under the whole set is a supported state -- every weight kept at half --
        # so the test is the half-precision footprint: 9 GiB of dense weights in an 8 GiB
        # budget is 4.5 GiB at half and loads, where the fp32 test refused it.
        with mock.patch.object(kt, "_free_ram_bytes", return_value=9 * 1024 ** 3):
            kt.require_dense_capacity(7 * 1024 ** 3, "fits.trdc")  # 7 + 1 GiB reserve <= 9 GiB
            kt.require_dense_capacity(9 * 1024 ** 3, "half-fits.trdc")

            with self.assertRaises(MemoryError) as caught:
                kt.require_dense_capacity(17 * 1024 ** 3, "too-big.trdc")
            message = str(caught.exception)
            self.assertIn("too-big.trdc", message)
            self.assertIn("half precision", message)
            self.assertIn("0.5 GiB", message, "8.5 GiB at half against the 8 GiB budget")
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
