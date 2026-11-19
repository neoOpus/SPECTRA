"""Pure-PyTorch stand-ins for the Triton kernels in spectra/kernels.py.

Triton ships no Windows wheels, so engine.py imports these instead. Every
container spectra/compressor.py writes is Marlin-packed and the loader always
unpacks the group zero points, so only that case is handled.

Expanding the nibbles costs ~8x the packed weight bytes, so the dense matrix is
built once per weight buffer and reused; that is what makes CPU decoding viable.
"""

from typing import Optional

import torch
import torch.nn.functional as F

GROUP_SIZE = 32
# A dense fp32 copy costs 8x the packed weights (a 1.5B model needs ~7 GB).
# Past this budget, drop the cache rather than exhaust host RAM.
_CACHE_LIMIT_BYTES = 8 * 1024 ** 3
# id(packed weight) -> (packed weight, versions, dense fp32 weight). Holding the
# packed tensor keeps its id from being recycled by a later allocation.
_CACHE = {}


def _dense_weight(packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor) -> torch.Tensor:
    # The version counters catch in-place overwrites, which the engine's
    # offload buffers do between layers.
    versions = (packed_w._version, scales._version, zeros._version)
    entry = _CACHE.get(id(packed_w))
    if entry is not None and entry[1] == versions:
        return entry[2]

    rows, groups = scales.shape
    packed = packed_w.reshape(rows, groups, GROUP_SIZE // 2)
    # Marlin layout: low nibbles hold weights 0..15 of a group, high hold 16..31
    codes = torch.empty((rows, groups, GROUP_SIZE), dtype=torch.float32)
    codes[..., :GROUP_SIZE // 2] = packed & 0x0F
    codes[..., GROUP_SIZE // 2:] = (packed >> 4) & 0x0F
    codes -= zeros.float().unsqueeze(-1)
    codes *= scales.float().unsqueeze(-1)
    weight = codes.reshape(rows, groups * GROUP_SIZE)

    if sum(e[2].numel() for e in _CACHE.values()) * 4 > _CACHE_LIMIT_BYTES:
        _CACHE.clear()
    _CACHE[id(packed_w)] = (packed_w, versions, weight)
    return weight


def _project(a: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
             outlier_idx: Optional[torch.Tensor], outlier_w: Optional[torch.Tensor],
             bias: Optional[torch.Tensor]) -> torch.Tensor:
    x = a.float()
    out = F.linear(x, _dense_weight(packed_w, scales, zeros))
    if outlier_idx is not None and outlier_w is not None:
        # HDSQ columns are stored exactly and zeroed in the 4-bit copy, so add them
        out += F.linear(x[:, outlier_idx.long()], outlier_w.float())
    if bias is not None:
        out += bias.float()
    return out


def fused_w4a16_gemv_hdsq(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    outlier_idx: Optional[torch.Tensor] = None,
    outlier_w: Optional[torch.Tensor] = None,
    marlin_layout: bool = False,  # accepted for kernel-signature parity; always Marlin
) -> torch.Tensor:
    """Single-token decode path. Applies bias itself, like the Triton kernel."""
    a = x.reshape(-1, x.shape[-1])
    out = _project(a, packed_w, scales, zeros, outlier_idx, outlier_w, bias)
    return out.to(x.dtype).reshape(x.shape[:-1] + (packed_w.shape[0],))


def batched_w4a16_gemm(
    a: torch.Tensor,
    packed_b: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    outlier_idx: Optional[torch.Tensor] = None,
    outlier_w: Optional[torch.Tensor] = None,
    marlin_layout: bool = False,  # accepted for kernel-signature parity; always Marlin
) -> torch.Tensor:
    """Batched/prefill path. Bias is added by the caller, as engine.py does."""
    flat = a.reshape(-1, a.shape[-1])
    out = _project(flat, packed_b, scales, zeros, outlier_idx, outlier_w, None)
    return out.to(a.dtype).reshape(a.shape[:-1] + (packed_b.shape[0],))
