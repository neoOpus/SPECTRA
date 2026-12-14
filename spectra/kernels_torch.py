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
reused, and no fixed ratio for its pass -- see the note in _dense_weight), and
otherwise filled from the weights the pass reaches first until the budget is
spent, the rest streamed and nothing evicted.
Keeping the head alone instead measured 812 ms against 370 for that fill, over the
same 169 projections at the same 768 MiB budget (0.40, 0.46 and 0.39 in three
interleaved rounds): the head is 28% of the bytes and the most expensive one to
stream, so pinning it first leaves the budget to rebuild the rest every token.
"""

import os
import time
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
# The output head's dense bytes, from the container index and before the budget is
# first resolved: the budget is floored at half of it, so the weight every token
# reads can be kept at half even on a host with no room for the whole set at the
# preferred dtype. Zero means the loader named no head, and then the free-RAM probe
# decides alone.
_HEAD_BYTES = 0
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
# The set a fill keeps. It is rebuilt whenever the budget or the policy differs from the
# one it was made for, so a budget switched after load cannot leave a fill running against
# the load-time figure. None means the fill is first-come -- no sizes recorded, or the
# `pass` policy.
_PLAN_SIZES: Optional[list] = None
_PLAN_KEY: Optional[tuple] = None
_PINNED: Optional[set] = None
# `size` plans the kept set from the recorded sizes, `pass` fills in pass order while
# there is room. SPECTRA_DENSE_PIN selects it so the two policies can be alternated on
# one host rather than compared across sessions.
_PIN_MODE = "size"
_PIN_MODES = ("size", "pass")


def dense_element_bytes() -> int:
    """Bytes per element the loader budgets: the preferred dtype, not the half fallback."""
    return _DENSE_DTYPE.itemsize


def set_dense_working_set(total_bytes: int, sizes: Optional[list] = None) -> None:
    """Record the dense bytes one pass reads, so a weight that fits is not streamed.

    The loader is the only writer: after fusion it can see that a tied head and
    the embedding share one buffer, which no single weight reveals. It lives here
    rather than travelling through the kernel signatures, which mirror the Triton
    ones, and the policy it feeds is this module's cache anyway.

    `sizes` optionally carries (id(packed weight), dense bytes) with the head first, and
    names the set a fill is planned from: the head, because a head with its own tensor runs
    last and a first-come fill never has room for it, then the weights in the order given,
    sized to what the budget has left. Only the sizes are kept: the plan is derived from
    them against the budget in force, so a budget that changes after load -- bench.py's
    cache_mb switch does -- rebuilds it instead of filling against the load-time figure.
    Without sizes the fill stays first-come and a weight is kept while there is room.
    """
    global _WORKING_SET_BYTES, _PLAN_SIZES, _PLAN_KEY
    _WORKING_SET_BYTES = max(0, int(total_bytes))
    _PLAN_SIZES = None if sizes is None else [(int(key), int(size)) for key, size in sizes]
    # New sizes supersede any plan, so the memo goes; the first weight to ask derives it
    # against the budget in force then. The policy is read here so a bad SPECTRA_DENSE_PIN
    # fails the load, not the first decode step.
    _PLAN_KEY = None
    pin_mode()


def pin_mode() -> str:
    """Which fill policy to apply: `size` plans the kept set, `pass` fills in pass order.

    SPECTRA_DENSE_PIN selects it, so both policies can be measured on one host in one
    session (`--ab pin=size --ab pin=pass`) instead of across two.
    """
    raw = os.environ.get("SPECTRA_DENSE_PIN", "").strip().lower()
    if not raw:
        return _PIN_MODE
    if raw not in _PIN_MODES:
        raise ValueError(f"SPECTRA_DENSE_PIN must be one of {', '.join(_PIN_MODES)}, "
                         f"got {raw!r}")
    return raw


def _trim(limit: int, keep: Optional[set] = None) -> None:
    """Drop copies until the cache fits `limit` and holds nothing outside `keep`.

    Called once, when a plan is derived: that is the only moment either rule can fire, and
    the fill branch never evicts, so a copy the smaller budget cannot pay for would
    otherwise sit in the cache, counted, for the rest of the run. `keep` is the set the
    plan names; the pass policy names nothing, so only the budget applies to it, and its
    entries sit in pass order -- the last one is what a fill starting now would not reach.
    """
    if keep is not None:
        for stale in [k for k in _CACHE if k not in keep]:
            _drop(stale)
    while _CACHE and _CACHE_BYTES > limit:
        _drop(next(reversed(_CACHE)))


def pinned_keys() -> Optional[set]:
    """The set a fill keeps under the budget in force, derived from the recorded sizes.

    None means the fill is first-come: no sizes were recorded, or the policy is `pass`.
    A plan that differs from the last one trims the cache to itself (_trim), because the
    fill never evicts a pinned weight: a copy kept for a larger budget would be served and
    spend the budget twice. Memoised on the budget and the policy, its only two inputs.
    """
    global _PINNED, _PLAN_KEY
    if _PLAN_SIZES is None:
        _PINNED, _PLAN_KEY = None, None
        return None
    limit, mode = cache_limit_bytes(), pin_mode()
    plan_key = (limit, mode)
    if _PLAN_KEY == plan_key:
        return _PINNED
    if mode == "pass":
        # The pass policy derives no set: a fill keeps what it reaches first, so the budget
        # is the whole of its plan and the tail is what a fill starting now would not reach.
        _PINNED = None
        _trim(limit)
    else:
        pinned, held = set(), 0
        # Walked in the order the caller gave, head first, every weight as a half copy: one
        # whose half copy cannot fit the budget on its own is skipped, head or not, because
        # the must-fit rule outranks the plan. The loader passes one entry per buffer.
        for weight_key, dense_bytes in _PLAN_SIZES:
            half = dense_bytes // 2
            if held + half <= limit:
                pinned.add(weight_key)
                held += half
        _PINNED = pinned
        _trim(limit, pinned)
    _PLAN_KEY = plan_key
    return _PINNED


def drop_copies() -> None:
    """Drop every cached copy, and the plan derived against the budget in force.

    bench.py's A/B switch calls this between arms. The plan goes with the copies because a
    fill never evicts: a set derived for another arm's budget would keep weights this arm
    cannot pay for, and the next arm derives its own against the budget it resolves.
    """
    global _CACHE_BYTES, _PINNED, _PLAN_KEY
    _CACHE.clear()
    _CACHE_BYTES = 0
    _MERGED.clear()
    _PINNED, _PLAN_KEY = None, None


# The probe picks the tier, so it is not one read. Another process can hold a few
# hundred MiB for as long as a file copy takes, and a read that catches it resolves a
# smaller budget -- and so a different tier -- on that run alone. Five spaced reads
# reduced to the median ignore a spike in either direction. The step then keeps the last
# digits of jitter from moving the budget across a boundary that sits a few MiB away:
# 941 and 942 MiB are one tier here, 942 and 943 are two.
_FREE_RAM_READS = 5
_FREE_RAM_INTERVAL = 0.03
_FREE_RAM_STEP = 64 * 1024 ** 2


def _free_ram_bytes(reads: int = _FREE_RAM_READS,
                    interval: float = _FREE_RAM_INTERVAL) -> int:
    """Free RAM at load: the median of spaced reads, rounded down to the step.

    Rounded down, so the figure never promises bytes that were not free. The budget
    that spends it is resolved once, before the weights are read.
    """
    values = []
    for index in range(max(1, reads)):
        if index:
            time.sleep(interval)
        values.append(psutil.virtual_memory().available)
    values.sort()
    return values[len(values) // 2] // _FREE_RAM_STEP * _FREE_RAM_STEP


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


def set_head_footprint(total_bytes: int) -> None:
    """Record the output head's dense bytes, before the budget is first resolved.

    The budget is floored at half of it: the head is the one weight every token
    reads, and a budget too small for even its half copy leaves it unpacked on every
    use -- 227-318 ms against 25-33 ms cached for the 151936 x 896 head. Like the
    packed footprint, it is one figure for the whole run.
    """
    global _HEAD_BYTES
    if _CACHE_LIMIT is None:
        _HEAD_BYTES = max(0, int(total_bytes))


def reserved_bytes() -> int:
    """What the budget holds back: activations, KV cache, staging, packed weights."""
    return _WORKING_RESERVE_BYTES + (_PACKED_BYTES or 0)


def cache_limit_bytes() -> int:
    """Byte budget for the dense copies, resolved once from the RAM free at load.

    Floored at the head's half copy when the RAM probe leaves less than that: the
    probe is taken while the weights are still being streamed in, so a host that is
    merely busy should still keep the head rather than stream its largest matrix.
    SPECTRA_DENSE_CACHE_MB is used as given, floor included.
    """
    global _CACHE_LIMIT, _CACHE_SOURCE
    if _CACHE_LIMIT is None:
        override = _cache_override()
        if override is not None:
            _CACHE_LIMIT, _CACHE_SOURCE = override, "override"
        else:
            _CACHE_LIMIT = max(_HEAD_BYTES // 2, _free_ram_bytes() - reserved_bytes())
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


def _mib_note(nbytes: int) -> str:
    """A byte gap for the log: whole MiB, and never `0 MiB` for a real gap.

    1884 MiB against a 1884.27 MiB set is the case: the step is under a megabyte, and
    `0 MiB more` reads as a bug rather than as the boundary it is.
    """
    mib = nbytes / 1024 ** 2
    if 0 < mib < 1:
        return "under 1 MiB"
    return f"{mib:.0f} MiB"


def cache_tier_note() -> Optional[str]:
    """The tier the budget resolves to, and the cheapest way up from it.

    Named from the two figures the cache branches on -- the recorded working set and
    the resolved budget -- so the line cannot describe a tier the cache does not take.
    None means no working set was recorded, and then the LRU decides alone.
    """
    if _WORKING_SET_BYTES is None:
        return None
    limit = cache_limit_bytes()
    whole = _WORKING_SET_BYTES
    half = whole // 2
    if whole <= limit:
        return "fp32 whole set (every weight resident at fp32); this is the top tier"
    if half <= limit:
        return (f"fp16 whole set (every weight resident at half precision); next tier up "
                f"is the fp32 whole set, {_mib_note(whole - limit)} more budget")
    return (f"fp16 partial (a prefix at half precision, the rest unpacked every token); "
            f"next tier up is the fp16 whole set, {_mib_note(half - limit)} more budget")


def require_dense_capacity(dense_bytes: int, model_name: str) -> None:
    """Refuse a model whose dense copies cannot fit at all, before anything allocated.

    The test is the half-precision footprint, not the preferred one: a budget under
    the whole set is a supported state -- every weight kept at half -- and testing the
    fp32 figure refused models the tier exists to load. Otherwise the cache fills,
    drops a layer it needs again on the very next token, and the process can die
    mid-decode. The budget is the same RAM probe less the same reserve, floored at the
    head's half copy, so this compares against it instead of probing a second time. An
    explicit SPECTRA_DENSE_CACHE_MB counts as consent to spend that much RAM and
    stream the rest, so it skips this check.
    """
    limit = cache_limit_bytes()
    half_bytes = dense_bytes / 2
    if _CACHE_SOURCE == "override" or half_bytes <= limit:
        return
    total = psutil.virtual_memory().total
    reserve = (f"{_WORKING_RESERVE_BYTES / 1024 ** 3:.1f} GiB kept for activations, the KV "
               f"cache and the weight-expansion staging copy")
    if _PACKED_BYTES:
        reserve += (f" and {_PACKED_BYTES / 1024 ** 3:.2f} GiB of packed weights, which were "
                    f"still on disk when it was measured")
    raise MemoryError(
        f"Refusing to load '{model_name}': the CPU kernels expand its 4-bit weights to "
        f"{dense_bytes / 1024 ** 3:.1f} GiB of dense weights, {half_bytes / 1024 ** 3:.1f} "
        f"GiB of them even at half precision, and the dense cache budget is "
        f"{limit / 1024 ** 3:.1f} GiB (the RAM free at load less {reserve}; "
        f"{total / 1024 ** 3:.1f} GiB installed). "
        f"Free {(half_bytes - limit) / 1024 ** 3:.1f} GiB or load a smaller "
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

    None means the copy would not fit the budget. A budget under the whole set keeps half
    precision, and the plan keeps the head and then what the budget reaches, streaming
    the rest. Passing the outliers folds them into the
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
    # two states and never to somewhere in between: the whole set at the preferred dtype,
    # or, once the recorded set exceeds it, the plan that set is kept by -- the head, then
    # a prefix at half precision, the rest streamed. A set small enough to be held whole
    # at half is not a third state: the plan names every weight for it.
    # A recorded set larger than the budget is the fill state: keep what the plan names at
    # half precision, stream the rest. No recorded footprint means the whole-set rule and
    # the LRU, below.
    fill = _WORKING_SET_BYTES is not None and _WORKING_SET_BYTES > limit
    dtype = _DENSE_DTYPE
    if fill:
        # Half the bytes keep every weight resident, which is what makes this state worth
        # having, and pack twice the weights into the budget a fill has to spend: 942 MiB
        # instead of 1884 on this set, 169 of 169 weights resident at 1364 and 1300 MiB,
        # where the rule this replaces streamed 168 weights and took 678 ms (5.2x).
        #
        # Its one pass is not a fixed ratio, and the reference matters as much as the
        # number. The half GEMV on its own is slower -- an alternating nine-round A/B over
        # the 169 projections found 8 of 9 rounds slower in fp16 (145 ms against 114,
        # 1.27x; 29 against 24 for the head) -- but that measures a projection, not a pass.
        # A pass moves half the bytes and comes out level: two interleaved runs at 1364 MiB
        # against a 2000 MiB fp32 whole-set reference put it at 0.98x by minimum, and at
        # 1.01x, 1.01x and 1.06x on the quiet rounds (274-298 ms on both arms). The rounds
        # that read otherwise are 2-3x stalls on whichever arm follows a rebuild: one run
        # put two on the reference (0.26x, median 0.81x), the next put two on the fp16 arm
        # (3.12x, median 1.06x), so the ratio tracks the host, not the dtype. The 0.81x
        # this note used to quote was the median of the first of those runs and does not
        # reproduce; the 1.09-1.17x it recorded before that compared a 131 ms pass from
        # one session with 154 and 142 ms arms from another. What fp16 buys is 942 MiB of
        # resident weights against 1884.
        #
        # The tier is not bit-identical to the fp32 copy and must not be read as such: one
        # decode step of the 0.5B container with every weight at this dtype moves the
        # logits by up to 0.219 against the fp32 cached run (mean 0.038, logits sd 3.15).
        # At the largest logit that is 14 fp16 ulp; per logit the median move is 16 ulp,
        # and the worst above |logit| 1 is 200. The copies differ by at most half an fp16
        # ulp. Top-1 and top-5 are unchanged. Anything comparing across this dtype
        # compares within a tolerance -- rtol 1e-3, atol 5e-3 in tests/test_kernels_torch
        # at row widths up to 256 -- and never for equality. That tolerance is a
        # unit-scale one and does not reach head width, where an fp16 GEMM rounds its own
        # output: a head-wide logit moves by up to one fp16 spacing, 0.0625 at this
        # container's |logit| of ~65. No wider accumulator is spent on it -- an fp32
        # output needs an fp32 GEMM and twice the bytes this tier exists to halve, and the
        # cached-versus-streamed gap survives either. The end-to-end delta is pinned in
        # ulps of the output instead, by the head case in
        # test_the_half_precision_head_stays_within_one_ulp_of_the_fp32_logits.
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

    # A fill serves only what its plan pays for. The plan is derived here, before the hit
    # check, because a hit returns before any of the fill's checks run: a copy kept for a
    # larger budget would otherwise be served, and counted, for the rest of the run.
    plan = pinned_keys() if fill else None
    if plan is not None and key not in plan:
        return None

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

    # The plan decided membership above; this guards its total, checked before the unpack
    # so a weight that cannot be kept costs no build. Under the pass policy the plan names
    # nothing and this bound is the whole rule.
    if fill and _CACHE_BYTES + nbytes > limit:
        return None

    dense, merged = _build_dense(packed_w, scales, zeros, dtype, outlier_idx, outlier_w)
    # A fill evicts only what its plan does not name, which pinned_keys drops when the
    # plan changes; a weight the plan keeps is never evicted or rebuilt. Every other state
    # holds the whole set, so this only fires when the recorded footprint is out of date.
    while not fill and _CACHE and _CACHE_BYTES + nbytes > limit:
        _drop(next(iter(_CACHE)))
    _CACHE[key] = (packed_w, versions, dense)
    _CACHE_BYTES += nbytes
    if merged:
        _MERGED.add(key)
    return dense


# ---------------------------------------------------------------------------
# Optional prebuilt half copy, served from page cache
# ---------------------------------------------------------------------------

# id(packed_w) -> half-precision view into the mapped file, for the weights a budget
# cannot hold. Empty unless SPECTRA_FP16_MMAP asked for it at load.
_FP16_MMAP: Dict[int, torch.Tensor] = {}


def fp16_mmap_enabled() -> bool:
    """SPECTRA_FP16_MMAP=1 asks for the prebuilt half copy instead of block dequant."""
    return os.environ.get("SPECTRA_FP16_MMAP", "").strip().lower() not in ("", "0", "false", "no")


def fp16_mmap_path(container) -> str:
    """The blob sits beside its container, so a second load finds it."""
    return str(container) + ".fp16mmap"


def fp16_mmap_bytes(items) -> int:
    """Bytes the blob needs: every weight at half precision, outliers excluded."""
    total = 0
    for _, _, scales, _ in items:
        rows, groups = scales.shape
        total += rows * groups * GROUP_SIZE * 2
    return total


def build_fp16_mmap(path: str, items) -> Optional[str]:
    """Write every weight to one file at half precision, then map it back.

    `items` is (key, packed_w, scales, zeros) per weight. The file is written once and
    reused on a later load when its size already matches, so only the first load pays the
    unpack. Returns the path, or None when the file cannot be written or mapped.
    """
    total = fp16_mmap_bytes(items)
    if total <= 0:
        return None
    try:
        if not os.path.exists(path) or os.path.getsize(path) != total:
            with open(path, "wb") as f:
                for _, packed_w, scales, zeros in items:
                    rows = scales.shape[0]
                    block = _dequant_rows(packed_w, scales, zeros, 0, rows, dtype=torch.float16)
                    f.write(block.numpy().tobytes())
        mapped = torch.from_file(path, shared=True, size=total // 2, dtype=torch.float16)
    except Exception:
        return None
    offset = 0
    for key, _, scales, _ in items:
        rows, groups = scales.shape
        width = groups * GROUP_SIZE
        _FP16_MMAP[key] = mapped[offset:offset + rows * width].view(rows, width)
        offset += rows * width
    return path


def _streamed_project(x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor,
                      zeros: torch.Tensor) -> torch.Tensor:
    """Dequantize one row block at a time and project it while it is still hot.

    The blocks are half precision: the unpack writes half the bytes and the GEMV reads
    half of them, and only the activation is cast, once, instead of every block being
    cast back up. Each block's GEMV comes back fp16 and is widened into the fp32 output.
    """
    mapped = _FP16_MMAP.get(id(packed_w))
    if mapped is not None:
        # One GEMM over the whole matrix, its pages already in page cache: no unpack, no
        # block loop. This is the path SPECTRA_FP16_MMAP exists to serve.
        return F.linear(x.to(mapped.dtype), mapped).float()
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
