"""Pure-PyTorch stand-ins for the Triton kernels in spectra/kernels.py.

Triton ships no Windows wheels, so engine.py imports these instead. Every
container spectra/compressor.py writes is Marlin-packed and the loader always
unpacks the group zero points, so only that case is handled.

Expanding the nibbles costs ~8x the packed weight bytes, so a dense matrix is
built once per weight buffer and reused; that is what makes CPU decoding viable.
A model's layer weights share an LRU over a byte budget, while the vocabulary
projection -- read once per token instead of once per layer, and the largest
single weight in the model -- gets its own slot, or is dequantized a row block at
a time when even that slot is too small for it.
"""

from collections import OrderedDict
from typing import Optional

import torch
import torch.nn.functional as F

GROUP_SIZE = 32
# A dense fp32 copy costs 8x the packed weights (a 1.5B model needs ~7 GB). The
# layer cache is an LRU over a byte budget rather than an all-or-nothing buffer:
# layer weights are re-read every token, so the working set that fits is kept and
# only the least recently used entries are dropped to make room.
_CACHE_LIMIT_BYTES = 8 * 1024 ** 3
# Second guard for a single layer weight that is simply too big to keep resident.
_CACHE_ENTRY_LIMIT_BYTES = 1 * 1024 ** 3
# A vocabulary projection is far wider than it is tall (151936 x 896 on a 0.5B,
# 152064 x 4096 on a 7B), so its shape identifies it without the engine having to
# say so. Structurally it is not reused across layers the way the rest of the
# model is, so it does not belong in the layer LRU where it would evict the whole
# working set; it gets one dedicated slot instead, and is streamed when even that
# slot cannot hold it (a 7B head is ~2.5 GB of fp32).
_VOCAB_MIN_ROWS = 32768
_HEAD_LIMIT_BYTES = 1536 * 1024 ** 2
# Row blocks are dequantized within about this many bytes, so the fp32 staging
# buffer stays small and cache-resident no matter how big the matrix is.
_BLOCK_BYTES = 16 * 1024 ** 2
# id(packed weight) -> (packed weight, versions, dense fp32 weight). Holding the
# packed tensor keeps its id from being recycled by a later allocation.
_CACHE: "OrderedDict[int, tuple]" = OrderedDict()
_CACHE_BYTES = 0
# The single vocabulary-projection slot: (packed weight, versions, dense fp32).
_HEAD: Optional[tuple] = None


def _block_rows(cols: int) -> int:
    return max(1, _BLOCK_BYTES // max(1, cols * 4))


def _is_vocab(rows: int, cols: int) -> bool:
    return rows >= _VOCAB_MIN_ROWS and rows > cols


def _drop(key: int) -> None:
    global _CACHE_BYTES
    entry = _CACHE.pop(key, None)
    if entry is not None:
        _CACHE_BYTES -= entry[2].numel() * 4


def _dequant_rows(packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                  start: int, end: int) -> torch.Tensor:
    """Unpack rows [start, end) to fp32 without materializing the other rows."""
    rows = end - start
    groups = scales.shape[1]
    packed = packed_w[start:end].reshape(rows, groups, GROUP_SIZE // 2)
    # Marlin layout: low nibbles hold weights 0..15 of a group, high hold 16..31
    codes = torch.empty((rows, groups, GROUP_SIZE), dtype=torch.float32)
    codes[..., :GROUP_SIZE // 2] = packed & 0x0F
    codes[..., GROUP_SIZE // 2:] = (packed >> 4) & 0x0F
    codes -= zeros[start:end].float().unsqueeze(-1)
    codes *= scales[start:end].float().unsqueeze(-1)
    return codes.reshape(rows, groups * GROUP_SIZE)


def _build_dense(packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor) -> torch.Tensor:
    """Dequantize the whole matrix, one row block at a time so peak stays near one copy."""
    rows, groups = scales.shape
    dense = torch.empty((rows, groups * GROUP_SIZE), dtype=torch.float32)
    step = _block_rows(groups * GROUP_SIZE)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        dense[start:end] = _dequant_rows(packed_w, scales, zeros, start, end)
    return dense


def _dense_weight(packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor) -> Optional[torch.Tensor]:
    """Dense fp32 copy of the weight, or None when it should be streamed instead."""
    global _CACHE_BYTES, _HEAD

    rows, groups = scales.shape
    cols = groups * GROUP_SIZE
    # The version counters catch in-place overwrites, which the engine's
    # offload buffers do between layers.
    versions = (packed_w._version, scales._version, zeros._version)

    if _is_vocab(rows, cols):
        if rows * cols * 4 > _HEAD_LIMIT_BYTES:
            return None
        if _HEAD is not None and _HEAD[0] is packed_w and _HEAD[1] == versions:
            return _HEAD[2]
        _HEAD = (packed_w, versions, _build_dense(packed_w, scales, zeros))
        return _HEAD[2]

    if rows * cols * 4 > _CACHE_ENTRY_LIMIT_BYTES:
        return None

    key = id(packed_w)
    entry = _CACHE.get(key)
    if entry is not None:
        if entry[1] == versions:
            _CACHE.move_to_end(key)
            return entry[2]
        _drop(key)

    dense = _build_dense(packed_w, scales, zeros)
    nbytes = dense.numel() * 4
    while _CACHE and _CACHE_BYTES + nbytes > _CACHE_LIMIT_BYTES:
        _drop(next(iter(_CACHE)))
    _CACHE[key] = (packed_w, versions, dense)
    _CACHE_BYTES += nbytes
    return dense


def _streamed_project(x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor,
                      zeros: torch.Tensor) -> torch.Tensor:
    """Dequantize one row block at a time and project it while it is still hot."""
    rows, groups = scales.shape
    out = torch.empty((x.shape[0], rows), dtype=torch.float32)
    step = _block_rows(groups * GROUP_SIZE)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        out[:, start:end] = F.linear(x, _dequant_rows(packed_w, scales, zeros, start, end))
    return out


def _project(a: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
             outlier_idx: Optional[torch.Tensor], outlier_w: Optional[torch.Tensor],
             bias: Optional[torch.Tensor]) -> torch.Tensor:
    x = a.float()
    dense = _dense_weight(packed_w, scales, zeros)
    out = _streamed_project(x, packed_w, scales, zeros) if dense is None else F.linear(x, dense)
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
