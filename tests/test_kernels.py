import ast
import inspect
import pathlib
import unittest

import torch

from spectra.compressor import SpectraCompressor

SPECTRA_SRC = pathlib.Path(__file__).resolve().parent.parent / "spectra"
KERNELS_SRC = SPECTRA_SRC / "kernels.py"
ENGINE_SRC = SPECTRA_SRC / "engine.py"
COMPRESSOR_SRC = SPECTRA_SRC / "compressor.py"
GPU_WRAPPERS = ("fused_w4a16_gemv_hdsq", "batched_w4a16_gemm")

try:
    from spectra.kernels import batched_w4a16_gemm, fused_w4a16_gemv_hdsq
except ImportError:  # triton ships only with the GPU path
    batched_w4a16_gemm = fused_w4a16_gemv_hdsq = None


class TestKernelSignature(unittest.TestCase):
    """Runs on any host: spectra.kernels needs triton, so the source is parsed instead."""

    @classmethod
    def setUpClass(cls):
        cls.source = KERNELS_SRC.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source)

    def test_wrappers_do_not_carry_marlin_layout(self):
        defs = {n.name: n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)}
        for name in GPU_WRAPPERS:
            node = defs[name]
            args = [a.arg for a in node.args.args + node.args.kwonlyargs]
            self.assertNotIn("marlin_layout", args, f"{name} still declares marlin_layout")
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            used |= {k.arg for k in ast.walk(node) if isinstance(k, ast.keyword) and k.arg}
            self.assertNotIn("marlin_layout", used, f"{name} still passes marlin_layout")

    def test_marlin_layout_is_not_a_kernel_knob(self):
        # Containers are marlin-packed (SpectraCompressor._quantize_chunk_group32), so the
        # kernels read that layout unconditionally; there is no second layout to select.
        self.assertNotIn("MARLIN_LAYOUT", self.source)


class TestLayoutIsSingleSourced(unittest.TestCase):
    """Containers are marlin-packed, so nothing may offer a second layout to select."""

    def test_engine_modules_do_not_take_a_layout_flag(self):
        from spectra import engine

        for cls in (engine.SpectraFusedLinear, engine.SpectraFusedEmbedding):
            for fn in (cls.__init__, cls.set_weights):
                names = list(inspect.signature(fn).parameters)
                self.assertNotIn("marlin_layout", names,
                                 f"{cls.__name__}.{fn.__name__} still declares marlin_layout")

    def test_the_engine_and_the_compressor_never_name_the_layout(self):
        for path in (ENGINE_SRC, COMPRESSOR_SRC):
            self.assertNotIn("marlin_layout", path.read_text(encoding="utf-8"),
                             f"{path.name} still names the layout as a choice")


class TestSpectraKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if fused_w4a16_gemv_hdsq is None:
            raise unittest.SkipTest("triton is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available for Triton kernel testing")

    def _prepare_quantized_weights(self, N=128, K=256, num_outliers=0):
        torch.manual_seed(42)
        w = torch.randn(N, K, dtype=torch.float16, device="cuda")
        outlier_idx = None
        outlier_w = None
        if num_outliers > 0:
            outlier_idx = torch.randperm(K, device="cuda")[:num_outliers]
            outlier_w = w[:, outlier_idx].clone()

        packed_w, scales, zeros = SpectraCompressor._compute_group32_quant(w, outlier_idx=outlier_idx)
        packed_w = packed_w.cuda()
        scales = scales.cuda()

        pz = zeros.cuda()
        z_c = torch.empty((N, pz.shape[1] * 2), dtype=torch.uint8, device="cuda")
        z_c[:, 0::2] = pz & 0x0F
        z_c[:, 1::2] = (pz >> 4) & 0x0F
        z_c = z_c[:, :K // 32]

        # Reference unpack in the layout the compressor writes: weights 0..15 of a group in
        # the low nibbles, 16..31 in the high nibbles.
        low = (packed_w & 0x0F).float()
        high = ((packed_w >> 4) & 0x0F).float()
        low_grp = low.reshape(N, K // 32, 16)
        high_grp = high.reshape(N, K // 32, 16)
        unpacked_q = torch.cat([low_grp, high_grp], dim=-1)
        w_deq = ((unpacked_q - z_c.unsqueeze(-1).float()) * scales.unsqueeze(-1).float()).reshape(N, K).to(torch.float16)

        if num_outliers > 0:
            w_deq[:, outlier_idx] = outlier_w

        return w_deq, packed_w, scales, z_c, outlier_idx, outlier_w

    def test_gemv_vs_ref(self):
        w_deq, packed_w, scales, z_c, _, _ = self._prepare_quantized_weights(N=128, K=256)
        x = torch.randn(1, 256, dtype=torch.float16, device="cuda")
        ref_out = torch.matmul(x, w_deq.t())
        kernel_out = fused_w4a16_gemv_hdsq(x, packed_w, scales, z_c)
        max_diff = torch.max(torch.abs(ref_out - kernel_out)).item()
        self.assertLessEqual(max_diff, 0.05)

    def test_batched_gemm_vs_ref(self):
        w_deq, packed_w, scales, z_c, _, _ = self._prepare_quantized_weights(N=128, K=256)
        for batch_size in (1, 2, 4, 8):
            x = torch.randn(batch_size, 256, dtype=torch.float16, device="cuda")
            ref_out = torch.matmul(x, w_deq.t())
            kernel_out = batched_w4a16_gemm(x, packed_w, scales, z_c)
            max_diff = torch.max(torch.abs(ref_out - kernel_out)).item()
            self.assertLessEqual(max_diff, 0.05, f"Diff too large for batch size {batch_size}")

    def test_batched_gemm_with_hdsq_outliers(self):
        w_deq, packed_w, scales, z_c, outlier_idx, outlier_w = self._prepare_quantized_weights(N=128, K=256, num_outliers=16)
        x = torch.randn(4, 256, dtype=torch.float16, device="cuda")
        ref_out = torch.matmul(x, w_deq.t())
        kernel_out = batched_w4a16_gemm(
            x, packed_w, scales, z_c,
            outlier_idx=outlier_idx, outlier_w=outlier_w,
        )
        max_diff = torch.max(torch.abs(ref_out - kernel_out)).item()
        self.assertLessEqual(max_diff, 0.05)

if __name__ == "__main__":
    unittest.main()
