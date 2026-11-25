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
        kt._CACHE_BYTES = 0
        kt._CACHE_LIMIT = None
        kt.set_dense_working_set(None)

    def use_cache_mb(self, mb):
        """Budget the cache at `mb` megabytes, as the env override does."""
        os.environ["SPECTRA_DENSE_CACHE_MB"] = str(mb)
        self._clear()

    def assert_cached_bytes(self, expected):
        held = sum(entry[2].numel() * 4 for entry in kt._CACHE.values())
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
        torch.testing.assert_close(streamed, cached)
        torch.testing.assert_close(streamed, expected, rtol=1e-5, atol=1e-5)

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

        self.use_cache_mb(0.001)
        streamed = kt.batched_w4a16_gemm(a, packed, scales, zeros, **kwargs)
        self.assertEqual(len(kt._CACHE), 0)

        expected = a @ _dense_reference(packed, scales, zeros).t() + a[:, outlier_idx] @ outlier_w.t()
        torch.testing.assert_close(streamed, cached)
        torch.testing.assert_close(streamed, expected, rtol=1e-5, atol=1e-5)

        # Bias travels through the single-token entry point only, as in engine.py.
        self.use_cache_mb(8)
        cached_gemv = kt.fused_w4a16_gemv_hdsq(a[:1], packed, scales, zeros, bias=bias, **kwargs)
        self.use_cache_mb(0.001)
        streamed_gemv = kt.fused_w4a16_gemv_hdsq(a[:1], packed, scales, zeros, bias=bias, **kwargs)
        torch.testing.assert_close(streamed_gemv, cached_gemv)
        expected_gemv = (
            a[:1] @ _dense_reference(packed, scales, zeros).t()
            + a[:1, outlier_idx] @ outlier_w.t()
            + bias
        )
        torch.testing.assert_close(streamed_gemv, expected_gemv, rtol=1e-5, atol=1e-5)

    def test_a_weight_larger_than_a_quarter_of_the_budget_is_streamed_when_the_set_is_unknown(self):
        # 1 MiB budget: one entry may claim at most 256 KiB of fp32.
        self.use_cache_mb(1)
        fits = _quantize(256, 256)  # exactly 256 KiB dense
        self.assertIsNotNone(kt._dense_weight(*fits), "an entry at the cap must still be cached")

        self._clear()
        too_big = _quantize(257, 256)  # one row over the cap
        self.assertIsNone(kt._dense_weight(*too_big), "an entry over the cap must be streamed")
        self.assertEqual(len(kt._CACHE), 0)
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

    def test_a_weight_over_the_cap_is_streamed_when_the_set_does_not_fit(self):
        # Even when the head is asked for first, a working set above the budget keeps the
        # cap: admitting it here would evict a layer it needs again on the next token.
        self.use_cache_mb(1)
        kt.set_dense_working_set(2 * 1024 ** 2)
        self.assertIsNone(kt._dense_weight(*_quantize(257, 256)))
        self.assert_cached_bytes(0)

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

    def test_in_place_edit_invalidates_the_cached_copy(self):
        self.use_cache_mb(8)
        packed, scales, zeros = _quantize(32, 64)
        before = kt._dense_weight(packed, scales, zeros)

        packed[0, 0, 0] ^= 0x11  # the engine's offload buffers rewrite weights between layers
        after = kt._dense_weight(packed, scales, zeros)

        self.assertIsNot(before, after, "a rewritten weight must not serve the stale dense copy")
        torch.testing.assert_close(after, _dense_reference(packed, scales, zeros))
        self.assertEqual(len(kt._CACHE), 1)


class TestCacheBudget(CacheCase):
    def test_budget_derives_from_free_ram_once(self):
        with mock.patch.object(kt, "_free_ram_bytes", return_value=9 * 1024 ** 3):
            self.assertEqual(kt.cache_limit_bytes(), 9 * 1024 ** 3 - RESERVE)
            self.assertIn("reserve", kt.cache_budget_note())
        with mock.patch.object(kt, "_free_ram_bytes", return_value=2 * 1024 ** 3):
            self.assertEqual(
                kt.cache_limit_bytes(), 9 * 1024 ** 3 - RESERVE, "the budget must not resize mid-run"
            )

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
