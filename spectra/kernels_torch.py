"""Pure-PyTorch stand-ins for the Triton kernels in spectra/kernels.py.

Triton ships no Windows wheels, so engine.py imports these instead. Every
container spectra/compressor.py writes is Marlin-packed and the loader always
unpacks the group zero points, so only that case is handled.

Expanding the nibbles costs ~8x the packed weight bytes, so a dense matrix is
built once per weight buffer and reused; that is what makes CPU decoding viable.
All weights share one LRU over a byte budget -- including the vocabulary
projection, which is read every token and so keeps itself at the front of the
queue -- and a weight too large to hold is dequantized a row block at a time.
"""

import os
from collections import OrderedDict
from typing import Optional

import psutil
import torch
import torch.nn.functional as F

GROUP_SIZE = 32
# A dense fp32 copy costs 8x the packed weights (a 1.5B model needs ~7 GB). The
# cache is an LRU over a byte budget rather than an all-or-nothing buffer: layer
# weights are re-read every token, so the working set that fits is kept and only
# the least recently used entries are dropped to make room.
#
# The budget follows the machine instead of a fixed 8 GiB, which was both too
# large for a host that could not spare it and too small for a bigger model: it
# is the RAM free when the first weight is dequantized, less a reserve for the
# activations, KV cache and staging copy that a weight expansion allocates.
# SPECTRA_DENSE_CACHE_MB overrides it, and a value of 0 caches nothing.
_WORKING_RESERVE_BYTES = 1024 ** 3
_CACHE_LIMIT: Optional[int] = None
# Row blocks are dequantized within about this many bytes, so the fp32 staging
# buffer stays small and cache-resident no matter how big the matrix is.
_BLOCK_BYTES = 16 * 1024 ** 2
# id(packed weight) -> (packed weight, versions, dense fp32 weight). Holding the
# packed tensor keeps its id from being recycled by a later allocation.
_CACHE: "OrderedDict[int, tuple]" = OrderedDict()
_CACHE_BYTES = 0
# fp32 bytes the model will ask for across one pass, deduplicated by weight buffer.
# engine.load fills it in; None means unknown, and then the quarter-of-budget cap
# below still applies to every individual weight.
_WORKING_SET_BYTES: Optional[int] = None


def set_dense_working_set(total_bytes: int) -> None:
    """Record the fp32 bytes one pass reads, so a weight that fits is not streamed.

    The loader is the only writer: after fusion it can see that a tied head and
    the embedding share one buffer, which no single weight reveals. It lives here
    rather than travelling through the kernel signatures, which mirror the Triton
    ones, and the policy it feeds is this module's cache anyway.
    """
    global _WORKING_SET_BYTES
    _WORKING_SET_BYTES = max(0, int(total_bytes))


def _free_ram_bytes() -> int:
    return psutil.virtual_memory().available


def _cache_override() -> Optional[int]:
    raw = os.environ.get("SPECTRA_DENSE_CACHE_MB", "").strip()
    if not raw:
        return None
    try:
        return max(0, int(float(raw) * 1024 ** 2))
    except ValueError:
        raise ValueError(f"SPECTRA_DENSE_CACHE_MB must be a number of megabytes, got {raw!r}")


def cache_limit_bytes() -> int:
    """Byte budget for dense fp32 copies, resolved once from the RAM free at first use."""
    global _CACHE_LIMIT
    if _CACHE_LIMIT is None:
        override = _cache_override()
        _CACHE_LIMIT = override if override is not None else max(0, _free_ram_bytes() - _WORKING_RESERVE_BYTES)
    return _CACHE_LIMIT


def cache_budget_note() -> str:
    """Where the budget came from, for the load log."""
    limit = cache_limit_bytes()
    if _cache_override() is not None:
        return f"{limit / 1024 ** 3:.1f} GiB (SPECTRA_DENSE_CACHE_MB)"
    return f"{limit / 1024 ** 3:.1f} GiB (free RAM less a {_WORKING_RESERVE_BYTES / 1024 ** 3:.1f} GiB reserve)"


def require_dense_capacity(dense_bytes: int, model_name: str) -> None:
    """Refuse a model whose fp32 copies cannot fit, before anything is allocated.

    Otherwise the cache fills, drops a layer it needs again on the very next token,
    and the process can die mid-decode. An explicit SPECTRA_DENSE_CACHE_MB counts as
    consent to spend that much RAM and stream the rest, so it skips this check.
    """
    if _cache_override() is not None:
        return
    free = _free_ram_bytes()
    if dense_bytes + _WORKING_RESERVE_BYTES <= free:
        return
    total = psutil.virtual_memory().total
    raise MemoryError(
        f"Refusing to load '{model_name}': the CPU kernels expand its 4-bit weights to "
        f"{dense_bytes / 1024 ** 3:.1f} GiB of fp32, which does not fit in the "
        f"{free / 1024 ** 3:.1f} GiB of RAM free ({total / 1024 ** 3:.1f} GiB installed, "
        f"{_WORKING_RESERVE_BYTES / 1024 ** 3:.1f} GiB of it kept for activations, the KV cache "
        f"and the weight-expansion staging copy). Free "
        f"{(dense_bytes + _WORKING_RESERVE_BYTES - free) / 1024 ** 3:.1f} GiB or load a smaller "
        f"model. To try anyway, set SPECTRA_DENSE_CACHE_MB to the megabytes you are willing to "
        f"spend; weights that do not fit are dequantized on every use."
    )


def _block_rows(cols: int) -> int:
    return max(1, _BLOCK_BYTES // max(1, cols * 4))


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
    global _CACHE_BYTES

    rows, groups = scales.shape
    limit = cache_limit_bytes()
    dense_bytes = rows * groups * GROUP_SIZE * 4
    # One weight may not claim more than a quarter of that budget: caching a matrix
    # that large would evict everything else on every pass, so it is streamed instead.
    # That only holds while the whole working set does not fit; when it does, nothing
    # is evicted and the cap would stream a matrix such as the vocabulary head for
    # no reason -- its read is most of a step.
    # A working set of 0 means the loader counted no weights, which is a failed
    # measurement rather than a model that reads nothing: keep the cap for that.
    fits = _WORKING_SET_BYTES is not None and 0 < _WORKING_SET_BYTES <= limit
    if dense_bytes > limit // 4 and not fits:
        return None

    # The version counters catch in-place overwrites, which the engine's
    # offload buffers do between layers.
    versions = (packed_w._version, scales._version, zeros._version)

    key = id(packed_w)
    entry = _CACHE.get(key)
    if entry is not None:
        if entry[1] == versions:
            _CACHE.move_to_end(key)
            return entry[2]
        _drop(key)

    dense = _build_dense(packed_w, scales, zeros)
    nbytes = dense_bytes
    while _CACHE and _CACHE_BYTES + nbytes > limit:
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
