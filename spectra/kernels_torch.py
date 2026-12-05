"""Pure-PyTorch stand-ins for the Triton kernels in spectra/kernels.py.

Triton ships no Windows wheels, so engine.py imports these instead. Every
container spectra/compressor.py writes is Marlin-packed and the loader always
unpacks the group zero points, so only that case is handled.

Expanding the nibbles costs ~4-8x the packed weight bytes, so a dense matrix is
built once per weight buffer and reused; that is what makes CPU decoding viable.
All weights share one cache over a byte budget, and a weight too large to hold is
dequantized a row block at a time.
A budget that lands inside the working set does not half-cache it: the pass is
sequential, so an evicting LRU would keep only the tail of the set and reuse
nothing. The set is kept whole at the preferred dtype when that fits, whole at
half precision when only that does (942 MiB against 1884, 169 of 169 weights
reused, 1.09-1.17x one pass), and otherwise filled from the weights the pass
reaches first until the budget is spent, the rest streamed and nothing evicted.
Keeping the head alone instead measured 812 ms against 370 for that fill, over the
same 169 projections at the same 768 MiB budget (0.40, 0.46 and 0.39 in three
interleaved rounds): the head is 28% of the bytes and the most expensive one to
stream, so pinning it first leaves the budget to rebuild the rest every token.
"""

import os
from collections import OrderedDict
from typing import Optional

import psutil
import torch
import torch.nn.functional as F

GROUP_SIZE = 32
# A dense copy costs 4x the packed weights (a 1.5B model needs ~3.5 GB). The
# cache is an LRU over a byte budget rather than an all-or-nothing buffer: layer
# weights are re-read every token, so the working set that fits is kept and only
# the least recently used entries are dropped to make room.
#
# The dense copy the cache prefers. It is not always the copy it keeps: half precision
# halves what the cache holds and the write that builds it, and on this CPU it is also
# slower to project -- over the 169-projection decode pass it takes 145 ms against 114 as
# fp32, in an alternating nine-round A/B where 8 of the 9 rounds were slower in fp16
# (1.27x), and the 151936 x 896 head 29 against 24 (1.18x) -- so it is the fallback for a
# weight whose fp32 copy cannot stay resident, not the store. _dense_weight picks per
# weight, and the loader budgets the working set in these bytes.
_DENSE_DTYPE = torch.float32

# The budget follows the machine instead of a fixed 8 GiB, which was both too
# large for a host that could not spare it and too small for a bigger model: it
# is the RAM free at load, less a reserve for the activations, KV cache and
# staging copy that a weight expansion allocates. It is resolved once, before the
# weights are read, so one figure drives both the load check and the cache and
# neither moves as the model's own residency grows.
# SPECTRA_DENSE_CACHE_MB overrides it, and a value of 0 caches nothing.
_WORKING_RESERVE_BYTES = 1024 ** 3
# The packed weights are streamed into memory after that probe is taken, so they are not
# part of the RAM that was free when it ran. Charged to the reserve, they keep the budget
# from promising memory the pagefile would have to cover; engine.load fills this in from
# the container index, before the budget is first resolved.
_PACKED_BYTES: Optional[int] = None
_CACHE_LIMIT: Optional[int] = None
# Which of those two produced _CACHE_LIMIT, for the log line and the load check.
_CACHE_SOURCE: Optional[str] = None
# Row blocks are dequantized within about this many bytes, so the staging
# buffer stays small and cache-resident no matter how big the matrix is.
_BLOCK_BYTES = 16 * 1024 ** 2
# A streamed matrix uses far larger blocks. Every block costs its own GEMV dispatch
# on top of the unpack, and that dead time is large next to a few hundred megabytes of
# unpack: 16 MiB blocks put 17 dispatches in a vocabulary-head pass, 128 MiB puts 3.
# Measured over that head, the pass drops from 385 to 265 ms median (269 to 206 ms at
# its best), while 256 MiB and one whole-matrix block land inside the same noise band
# for twice the staging. The block stays bounded so a matrix bigger than RAM is never
# materialized in one piece.
_STREAM_BLOCK_BYTES = 128 * 1024 ** 2
# id(packed weight) -> (packed weight, versions, dense weight). Holding the
# packed tensor keeps its id from being recycled by a later allocation.
_CACHE: "OrderedDict[int, tuple]" = OrderedDict()
_CACHE_BYTES = 0
# Entries whose cached copy already carries the HDSQ outlier columns, so a projection
# needs neither the gather nor the second GEMV.
_MERGED: set = set()
# id(buffer) -> (buffer, (data_ptr, version), converted copy), for the int64 outlier index,
# the fp32 outlier slab and the fp32 bias. Both paths hand their buffers over as loaded, so
# without this a prefill re-casts every one of 169 slabs, ~31 MB of fp32 per forward here.
# Holding the buffer keeps its id from being recycled, and an entry is rebuilt when the data,
# the pointer or the version changes (the offload path rewrites the buffers between layers).
# A prefill plus a decode settles at 241 entries on this model -- 169 slabs and 72 biases --
# which leaves the bound room for another path's buffers without evicting these.
_CONVERTED_MAX = 512
_CONVERTED: "OrderedDict[int, tuple]" = OrderedDict()
# Dense-weight bytes the model will ask for across one pass, deduplicated by buffer.
# engine.load fills it in; None means unknown, and then the LRU and the whole-budget
# test in _dense_weight are all that decide.
_WORKING_SET_BYTES: Optional[int] = None
# ids of the weights a fill keeps, decided once from the whole set: the head, then a prefix
# of the layer weights that fits beside it. None means the loader handed over no sizes, and
# then the pass order decides and a weight stays as long as there is room for it.
_PINNED: Optional[set] = None


def dense_element_bytes() -> int:
    """Bytes per element the loader budgets: the preferred dtype, not the half fallback."""
    return _DENSE_DTYPE.itemsize


def set_dense_working_set(total_bytes: int, sizes: Optional[list] = None,
                          head_key: Optional[int] = None) -> None:
    """Record the dense bytes one pass reads, so a weight that fits is not streamed.

    The loader is the only writer: after fusion it can see that a tied head and
    the embedding share one buffer, which no single weight reveals. It lives here
    rather than travelling through the kernel signatures, which mirror the Triton
    ones, and the policy it feeds is this module's cache anyway.

    `sizes` optionally carries (id(packed weight), dense bytes) in pass order and, with
    `head_key`, fixes what a fill keeps: the head first, because the pass reaches it last
    and a first-come fill therefore never has room for it, then a prefix of the layer
    weights sized to what the budget has left, and nothing else. Without sizes the fill
    stays first-come and a weight is kept while there is room for it.
    """
    global _WORKING_SET_BYTES, _PINNED
    _WORKING_SET_BYTES = max(0, int(total_bytes))
    if sizes is None:
        _PINNED = None
        return
    limit = cache_limit_bytes()
    pinned, held = set(), 0
    if head_key is not None:
        # A weight that cannot fit the budget on its own is never pinned, head or not.
        head_half = next((max(0, int(size)) // 2 for key, size in sizes if key == head_key), 0)
        if head_half <= limit:
            pinned.add(head_key)
            held = head_half
    for key, dense_bytes in sizes:
        if key in pinned:
            continue
        half = max(0, int(dense_bytes)) // 2
        if half <= limit and held + half <= limit:
            pinned.add(key)
            held += half
    _PINNED = pinned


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


def set_packed_footprint(total_bytes: int) -> None:
    """Record the packed weights that will be resident, so the budget charges them.

    Call before the budget is first resolved: it is one figure for the whole run, and a
    figure that moved as the model loaded would be the very churn it exists to avoid.
    """
    global _PACKED_BYTES
    if _CACHE_LIMIT is None:
        _PACKED_BYTES = max(0, int(total_bytes))


def reserved_bytes() -> int:
    """What the budget holds back: activations, KV cache, staging, packed weights."""
    return _WORKING_RESERVE_BYTES + (_PACKED_BYTES or 0)


def cache_limit_bytes() -> int:
    """Byte budget for the dense copies, resolved once from the RAM free at load."""
    global _CACHE_LIMIT, _CACHE_SOURCE
    if _CACHE_LIMIT is None:
        override = _cache_override()
        if override is not None:
            _CACHE_LIMIT, _CACHE_SOURCE = override, "override"
        else:
            _CACHE_LIMIT = max(0, _free_ram_bytes() - reserved_bytes())
            _CACHE_SOURCE = "ram"
    return _CACHE_LIMIT


def cache_budget_note() -> str:
    """Where the budget came from, for the load log."""
    limit = cache_limit_bytes()
    if _CACHE_SOURCE == "override":
        return f"{limit / 1024 ** 3:.1f} GiB (SPECTRA_DENSE_CACHE_MB)"
    if _PACKED_BYTES:
        return (f"{limit / 1024 ** 3:.1f} GiB (free RAM less a "
                f"{_WORKING_RESERVE_BYTES / 1024 ** 3:.1f} GiB reserve and "
                f"{_PACKED_BYTES / 1024 ** 3:.2f} GiB of packed weights)")
    return f"{limit / 1024 ** 3:.1f} GiB (free RAM less a {_WORKING_RESERVE_BYTES / 1024 ** 3:.1f} GiB reserve)"


def require_dense_capacity(dense_bytes: int, model_name: str) -> None:
    """Refuse a model whose dense copies cannot fit, before anything is allocated.

    Otherwise the cache fills, drops a layer it needs again on the very next token,
    and the process can die mid-decode. The budget is the same RAM probe less the
    same reserve, so this compares against it instead of probing a second time. An
    explicit SPECTRA_DENSE_CACHE_MB counts as consent to spend that much RAM and
    stream the rest, so it skips this check.
    """
    limit = cache_limit_bytes()
    if _CACHE_SOURCE == "override" or dense_bytes <= limit:
        return
    total = psutil.virtual_memory().total
    reserve = (f"{_WORKING_RESERVE_BYTES / 1024 ** 3:.1f} GiB kept for activations, the KV "
               f"cache and the weight-expansion staging copy")
    if _PACKED_BYTES:
        reserve += (f" and {_PACKED_BYTES / 1024 ** 3:.2f} GiB of packed weights, which were "
                    f"still on disk when it was measured")
    raise MemoryError(
        f"Refusing to load '{model_name}': the CPU kernels expand its 4-bit weights to "
        f"{dense_bytes / 1024 ** 3:.1f} GiB of dense weights, and the dense cache budget is "
        f"{limit / 1024 ** 3:.1f} GiB (the RAM free at load less {reserve}; "
        f"{total / 1024 ** 3:.1f} GiB installed). "
        f"Free {(dense_bytes - limit) / 1024 ** 3:.1f} GiB or load a smaller "
        f"model. To try anyway, set SPECTRA_DENSE_CACHE_MB to the megabytes you are willing to "
        f"spend; weights that do not fit are dequantized on every use."
    )


def _block_rows(cols: int, elem_size: int = 4, total_bytes: int = _BLOCK_BYTES) -> int:
    return max(1, total_bytes // max(1, cols * elem_size))


def _converted(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`tensor` at `dtype`, converted once per buffer rather than once per call.

    Holding the source tensor keeps its id from being recycled, and the data pointer
    catches an in-place rebind that leaves the version counter alone, exactly as the
    dense cache's signature does. The dtype is part of the key: a bias is wanted at the
    activation's dtype by the decode path and at fp32 by the streamed one, and one
    entry cannot answer both.
    """
    if tensor.dtype is dtype:
        return tensor
    key = (id(tensor), dtype)
    signature = (tensor.data_ptr(), tensor._version)
    entry = _CONVERTED.get(key)
    if entry is not None and entry[0] is tensor and entry[1] == signature:
        _CONVERTED.move_to_end(key)
        return entry[2]
    converted = tensor.to(dtype)
    _CONVERTED[key] = (tensor, signature, converted)
    _CONVERTED.move_to_end(key)
    while len(_CONVERTED) > _CONVERTED_MAX:
        _CONVERTED.popitem(last=False)
    return converted


def _outlier_inputs(outlier_idx: Optional[torch.Tensor],
                    outlier_w: Optional[torch.Tensor]) -> tuple:
    """The int64 index and fp32 slab every path's arithmetic wants."""
    if outlier_idx is None or outlier_w is None:
        return None, None
    return _converted(outlier_idx, torch.int64), _converted(outlier_w, torch.float32)


def _drop(key: int) -> None:
    global _CACHE_BYTES
    _MERGED.discard(key)
    entry = _CACHE.pop(key, None)
    if entry is not None:
        _CACHE_BYTES -= entry[2].numel() * entry[2].element_size()


def _dequant_rows(packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                  start: int, end: int, dtype: torch.dtype) -> torch.Tensor:
    """Unpack rows [start, end) to `dtype` without materializing the other rows.

    The block is written once, straight from the nibbles: no staging copy and no
    full-size temporaries beyond the half-size byte arrays the nibbles come from. The
    high nibble needs no mask, since `uint8 >> 4` is already 0..15. The streamed path
    asks for half precision, which halves both this write and the read after it.
    """
    rows = end - start
    groups = scales.shape[1]
    half = GROUP_SIZE // 2
    # Marlin layout: low nibbles hold weights 0..15 of a group, high hold 16..31
    packed = packed_w[start:end].reshape(rows, groups, half)
    codes = torch.empty((rows, groups, GROUP_SIZE), dtype=dtype)
    codes[..., :half] = packed & 0x0F
    codes[..., half:] = packed >> 4
    codes.sub_(zeros[start:end].to(dtype).unsqueeze(-1))
    codes.mul_(scales[start:end].to(dtype).unsqueeze(-1))
    return codes.reshape(rows, groups * GROUP_SIZE)


def _build_dense(packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                 dtype: torch.dtype = torch.float32,
                 outlier_idx: Optional[torch.Tensor] = None,
                 outlier_w: Optional[torch.Tensor] = None) -> tuple:
    """Dequantize the whole matrix, one row block at a time so peak stays near one copy.

    Returns the copy and whether it carries the HDSQ columns. The compressor zeroes
    those columns before quantizing, so dequantizing gives exact zeros there and
    writing the stored values back makes one GEMV equal to the GEMV plus the separate
    outlier projection -- saving the gather, the second GEMV and the add every decode
    step. A container that did not zero them (another quantizer's) keeps the values
    and the caller adds the outliers separately, so the merge is only taken when it
    cannot change the result. The half-precision copy takes it too: fp16 rounds every
    entry of that copy anyway, so 14 columns at a 10-bit mantissa add no error class
    next to a base that came from 4-bit codes -- and the outliers themselves are stored
    bf16, which fp16 holds exactly except for the handful whose exponent fp16 lacks
    (weight magnitudes sit far inside fp16's range).
    """
    rows, groups = scales.shape
    dense = torch.empty((rows, groups * GROUP_SIZE), dtype=dtype)
    step = _block_rows(groups * GROUP_SIZE, dense.element_size())
    # Converted once for the whole matrix rather than once per block: the conversion is
    # the same work either way, but a 33-block head otherwise pays 33 dispatches and 33
    # allocations for it.
    scales, zeros = scales.to(dtype), zeros.to(dtype)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        dense[start:end] = _dequant_rows(packed_w, scales, zeros, start, end, dtype)
    if outlier_idx is None or outlier_w is None:
        return dense, False
    idx = outlier_idx.long()
    if dense[:, idx].any():
        return dense, False
    dense[:, idx] = outlier_w.to(dense.dtype)
    return dense, True


def _dense_weight(packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                  outlier_idx: Optional[torch.Tensor] = None,
                  outlier_w: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """Dense copy of the weight: the preferred dtype, fp16 when only that fits, else None.

    None means the copy would not fit the budget. A budget under the whole set keeps the
    weights in half precision, and one under half the set keeps whatever fits from the
    front of the pass and streams the rest. Passing the outliers folds them into the
    cached copy and records it in _MERGED, so the caller skips the separate projection.
    """
    global _CACHE_BYTES

    rows, groups = scales.shape
    limit = cache_limit_bytes()
    # The copy the cache prefers and the half-precision one it falls back to. The loader
    # budgets the working set in the preferred bytes; the half copy is what holds a set that
    # does not fit in those.
    dense_bytes = rows * groups * GROUP_SIZE * _DENSE_DTYPE.itemsize
    half_bytes = rows * groups * GROUP_SIZE * 2
    key = id(packed_w)
    entry = _CACHE.get(key)

    # A budget that lands inside the footprint is the worst case, not a partial win: a
    # sequential pass leaves an evicting LRU holding the tail of the set, so the next pass
    # starts on the weights it has just evicted -- no reuse at all, with every weight
    # rebuilt or unpacked again on every token. The budget therefore resolves to one of
    # three states and never to somewhere in between: the whole set at the preferred
    # dtype, the whole set at half precision, or a fill from the front of the pass with
    # the rest streamed.
    known = _WORKING_SET_BYTES is not None
    fits = known and _WORKING_SET_BYTES <= limit
    fits_half = known and not fits and _WORKING_SET_BYTES <= 2 * limit
    fill = known and not fits and not fits_half
    dtype = _DENSE_DTYPE
    if known and not fits:
        # Half the bytes keep every weight resident, which is what makes this state worth
        # having, and pack twice the weights into the budget a fill has to spend. The half
        # GEMV is the slower one -- 145 ms against 114 over the 169 projections in an
        # alternating nine-round A/B, 8 rounds of 9 slower in fp16 (1.27x), and 29 against
        # 24 for the head -- and that is the price of holding a set fp32 cannot. Measured
        # on the 1884 MiB set at 1364 and 1300 MiB: 942 MiB in fp16, 169 of 169 weights
        # resident, one pass 154 and 142 ms against 131 fully resident (1.09-1.17x), where
        # the rule this replaces streamed 168 weights and took 678 ms (5.2x).
        #
        # The tier is not bit-identical to the fp32 copy and must not be read as such: one
        # decode step of the 0.5B container with every weight at this dtype moves the
        # logits by up to 0.594 against the fp32 cached run (mean 0.126, logits sd 2.82),
        # top-1 unchanged and top-5 reordered. Anything comparing across this dtype
        # compares within a tolerance -- rtol 1e-3, atol 5e-3 in tests/test_kernels_torch
        # at row widths up to 256 -- and never for equality.
        dtype = torch.float16
    # Whatever is kept has to fit at all: the half copy when the preferred one is larger
    # than the whole budget, and nothing when even that is. With no recorded footprint this
    # is the whole rule and the LRU handles the rest -- a cap on top of it only streamed
    # matrices the budget could hold, which is the regression that started this work.
    if half_bytes > limit:
        return None
    if dense_bytes > limit:
        dtype = torch.float16

    nbytes = half_bytes if dtype is torch.float16 else dense_bytes

    # The version counters catch in-place overwrites, which the engine's
    # offload buffers do between layers.
    versions = (packed_w._version, scales._version, zeros._version)

    # Answered before the fill's room check, which would otherwise find the budget full
    # with this very weight's own copy and stream it again.
    if entry is not None:
        if entry[1] == versions and entry[2].dtype is dtype:
            _CACHE.move_to_end(key)
            return entry[2]
        # A policy change (the loader filling in the working set) can move a weight
        # between the fp32 and half copies; rebuild at the dtype now wanted.
        _drop(key)

    if fill:
        # Spend the budget on the weights the plan keeps and stream the rest: those are read
        # again on the next token, where an evicting LRU would have rebuilt them for nothing.
        # Checked before the unpack, so a streamed weight costs no build. Without a plan the
        # pass order decides and a weight stays while the budget still has room for it.
        keep = _PINNED
        if keep is not None:
            if key not in keep:
                return None
        elif _CACHE_BYTES + nbytes > limit:
            return None

    dense, merged = _build_dense(packed_w, scales, zeros, dtype, outlier_idx, outlier_w)
    # A fill never evicts: its weights are pinned for the run, and the plan fits by
    # construction. Every other state holds the whole set, so this only fires when the
    # recorded footprint is out of date.
    while not fill and _CACHE and _CACHE_BYTES + nbytes > limit:
        _drop(next(iter(_CACHE)))
    _CACHE[key] = (packed_w, versions, dense)
    _CACHE_BYTES += nbytes
    if merged:
        _MERGED.add(key)
    return dense


def _streamed_project(x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor,
                      zeros: torch.Tensor) -> torch.Tensor:
    """Dequantize one row block at a time and project it while it is still hot.

    The blocks are half precision: the unpack writes half the bytes and the GEMV reads
    half of them, and only the activation is cast, once, instead of every block being
    cast back up. Each block's GEMV comes back fp16 and is widened into the fp32 output.
    """
    rows, groups = scales.shape
    out = torch.empty((x.shape[0], rows), dtype=torch.float32)
    step = _block_rows(groups * GROUP_SIZE, 2, _STREAM_BLOCK_BYTES)
    dtype = torch.float16
    # Converted once for the pass rather than once per block: 17 blocks otherwise pay 17
    # dispatches and 17 allocations for the same conversion.
    scales, zeros = scales.to(dtype), zeros.to(dtype)
    half_x = x.to(dtype)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        block = _dequant_rows(packed_w, scales, zeros, start, end, dtype=dtype)
        out[:, start:end] = F.linear(half_x, block).float()
    return out


def _project(a: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
             outlier_idx: Optional[torch.Tensor], outlier_w: Optional[torch.Tensor],
             bias: Optional[torch.Tensor]) -> torch.Tensor:
    # One conversion for both consumers below: the merge writes these values into the
    # dense copy and the unmerged path projects them. A buffer already in the wanted
    # dtype comes straight back, so passing the module's buffers as loaded is free.
    if outlier_idx is not None and outlier_w is not None:
        outlier_idx, outlier_w = _outlier_inputs(outlier_idx, outlier_w)
    dense = _dense_weight(packed_w, scales, zeros, outlier_idx, outlier_w)
    single = a.shape[0] == 1
    if dense is not None and single and id(packed_w) in _MERGED:
        # Decode with the outliers already folded into the copy: cast the activation
        # straight to the stored dtype, and let one addmm apply the GEMM and the bias
        # together. The fp32 activation, the second cast and the separate bias add are
        # three dispatches per projection, and there are 169 projections a token.
        weight = dense
        x = a.to(dense.dtype)
        if bias is None:
            return torch.mm(x, dense.t()).float()
        return torch.addmm(_converted(bias, dense.dtype), x, dense.t()).float()
    x = a.float()
    if dense is None:
        out = _streamed_project(x, packed_w, scales, zeros)
    else:
        # A batched GEMM on a CPU without an fp16 kernel runs at a fraction of the fp32
        # rate (a 4864x896 layer takes 49 ms at 64 rows, 8.8 ms as fp32), so prefill casts
        # that one copy up for the call. Over a 64-token prefill of the 0.5B model that is
        # 1595 ms against 1222 all-fp32, where the half GEMM path took 4337. Single-token
        # decode keeps the copy's own dtype: a half copy projects slower (145 ms for the
        # 169 projections against 114 as fp32, 1.27x), which is the price of keeping a set
        # resident that the fp32 budget cannot hold.
        weight = dense if single else dense.float()
        out = F.linear(x.to(weight.dtype), weight).float()
    if bias is not None:
        # One copy per buffer, like the outliers: an fp32 bias is added as it stands, a
        # bf16 one is converted once instead of allocating a cast on every token.
        out += _converted(bias, torch.float32)
    if outlier_idx is not None and outlier_w is not None and id(packed_w) not in _MERGED:
        # A merged copy already holds these columns; a streamed block does not, so add
        # their contribution separately.
        out += F.linear(x[:, outlier_idx], outlier_w)
    return out


def fused_w4a16_gemv_hdsq(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    outlier_idx: Optional[torch.Tensor] = None,
    outlier_w: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-token decode path. Applies bias itself, like the Triton kernel."""
    a = x if x.dim() == 2 else x.reshape(-1, x.shape[-1])
    out = _project(a, packed_w, scales, zeros, outlier_idx, outlier_w, bias)
    return out.to(x.dtype).reshape(x.shape[:-1] + (packed_w.shape[0],))


def batched_w4a16_gemm(
    a: torch.Tensor,
    packed_b: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    outlier_idx: Optional[torch.Tensor] = None,
    outlier_w: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched/prefill path. Bias is added by the caller, as engine.py does."""
    flat = a.reshape(-1, a.shape[-1])
    out = _project(flat, packed_b, scales, zeros, outlier_idx, outlier_w, None)
    return out.to(a.dtype).reshape(a.shape[:-1] + (packed_b.shape[0],))
