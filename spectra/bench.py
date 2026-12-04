"""Profile one real generation and report where a decode step goes.

    python -m spectra.bench --model models/qwen2.5-0.5b-instruct.trdc --tokens 24
    python -m spectra.bench --model ... --tokens 24 --profile
    python -m spectra.bench --model ... --tokens 20 --ops
    python -m spectra.bench --model ... --tokens 12 --repeat 3 --json ledger.json
    python -m spectra.bench --model ... --tokens 12 --interleave sampling --repeat 3

Timings wrap the engine's own call sites (model_forward_step, the weight
projection, sampling penalties, sample_token, tokenizer.decode), so no engine
code changes. Projections are timed inside forward, flagged as such, and
reported as forward's breakdown instead of being counted a second time.

--ops adds a torch.profiler pass over OP_WINDOW decode steps. Each module
forward is labelled with a record_function, so the profiler's own self-time
attribution answers embedding / q / k / v / o / attention / mlp / head /
argmax separately. Profiling roughly doubles the wall clock, so the unprofiled
ms/token is the number to quote and the profiled table only apportions that
step. Events outside every module scope are aten work no scope wrapped, not
Python time: a CPU profiler records operator events and never sees the
interpreter.

--repeat runs the generation N times and reports medians, because this host
drifts 12-40% between minutes. --interleave samples alternates the two sampler
implementations round by round so whole-machine drift hits both equally, and
reports the per-round ratio rather than two independent medians. --json appends
this run's numbers, the step attribution and the machine load at the time to a
ledger file, so a later run can be compared against the conditions it ran in.
"""

import argparse
import cProfile
import inspect
import json
import os
import pstats
import sys
import time
from collections import namedtuple
from statistics import median

import torch
import torch.nn.functional as F

try:
    import psutil
except ImportError:  # the ledger then records less, and says so
    psutil = None

import spectra.engine as E
import spectra.kernels_torch as kt
from spectra.orchestrator import Spectra

STATS = {}  # name -> [seconds, calls, timed inside forward]

# One measured generation: its last chunk, prefill time, wall time, and how much
# of the decode a profiler window covered (zero when none ran).
Run = namedtuple("Run", "last first_at wall window_s window_steps window_stats",
                 defaults=(None,))


def add(name, dt, inner=False):
    entry = STATS.setdefault(name, [0.0, 0, inner])
    entry[0] += dt
    entry[1] += 1


def install(engine):
    """Patch the engine's call sites; returns the callables that restore them."""
    undo = []

    original_forward = E.model_forward_step

    def forward(*a, **k):
        start = time.perf_counter()
        out = original_forward(*a, **k)
        add("forward", time.perf_counter() - start)
        return out

    E.model_forward_step = forward
    undo.append(lambda: setattr(E, "model_forward_step", original_forward))

    original_project = kt._project

    def project(a, packed_w, scales, zeros, outlier_idx, outlier_w, bias):
        start = time.perf_counter()
        out = original_project(a, packed_w, scales, zeros, outlier_idx, outlier_w, bias)
        add("projections", time.perf_counter() - start, inner=True)
        return out

    kt._project = project
    undo.append(lambda: setattr(kt, "_project", original_project))

    for name in ("apply_sampling_penalties", "sample_token"):
        target = getattr(engine, name)

        def timed(*a, _target=target, _name=name, **k):
            start = time.perf_counter()
            out = _target(*a, **k)
            add(_name, time.perf_counter() - start)
            return out

        setattr(engine, name, timed)
        undo.append(lambda _name=name: engine.__dict__.pop(_name, None))

    original_decode = engine.tokenizer.decode

    def decode(ids, **k):
        start = time.perf_counter()
        out = original_decode(ids, **k)
        add("detokenize", time.perf_counter() - start)
        return out

    engine.tokenizer.decode = decode
    undo.append(lambda: setattr(engine.tokenizer, "decode", original_decode))
    return undo


# ---------------------------------------------------------------------------
# torch.profiler mode: where a fully-cached decode step actually goes
# ---------------------------------------------------------------------------

OP_WINDOW = 16  # decode steps captured, after prefill and its first token

# Leaf module name -> op group. Every SpectraFusedLinear/SpectraFusedEmbedding
# keeps the HF module name, so this needs no engine change.
_LEAF_CATEGORY = {
    "embed_tokens": "embedding",
    "lm_head": "head",
    "q_proj": "q_proj",
    "k_proj": "k_proj",
    "v_proj": "v_proj",
    "o_proj": "o_proj",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "mlp",
    "input_layernorm": "norms",
    "post_attention_layernorm": "norms",
    "norm": "norms",  # the final RMSNorm, at model.norm
    "self_attn": "attention",
}
OP_GROUPS = ["embedding", "q_proj", "k_proj", "v_proj", "o_proj",
             "attention", "mlp", "norms", "head", "sample_token"]


def install_ops(engine):
    """Label each module forward with a record_function for the profiler."""
    stacks = {}
    handles = []
    for name, module in engine.model.named_modules():
        category = _LEAF_CATEGORY.get(name.rsplit(".", 1)[-1])
        if category is None:
            continue
        key = id(module)

        def pre_hook(mod, args, _category=category, _key=key):
            scope = torch.profiler.record_function(_category)
            scope.__enter__()
            stacks.setdefault(_key, []).append(scope)

        def post_hook(mod, args, out, _key=key):
            stacks[_key].pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(pre_hook))
        handles.append(module.register_forward_hook(post_hook))

    original_sample = engine.sample_token

    def sample(*a, **k):
        with torch.profiler.record_function("sample_token"):
            return original_sample(*a, **k)

    engine.sample_token = sample

    def undo():
        for handle in handles:
            handle.remove()
        setattr(engine, "sample_token", original_sample)

    return undo


def consume(engine, prompt, tokens, profiler=None, window=OP_WINDOW):
    """Run a generation; stats restart at the first chunk, so prefill is excluded.
    With a profiler, record only the `window` decode steps that follow it."""
    start = time.perf_counter()
    first_at = None
    window_start = None
    window_s = 0.0
    window_steps = 0
    window_stats = None
    last = {}
    for chunk in engine.generate_stream(prompt=prompt, max_new_tokens=tokens):
        if first_at is None:
            first_at = time.perf_counter() - start
            STATS.clear()
            if profiler is not None:
                profiler.start()
                window_start = time.perf_counter()
        elif profiler is not None and window_steps < window:
            window_steps += 1
            if window_steps == window:
                profiler.stop()
                window_s = time.perf_counter() - window_start
                # The component timers over exactly the steps the profiler captured,
                # so the two accounts describe the same window rather than one extra
                # token of it.
                window_stats = {name: list(entry) for name, entry in STATS.items()}
        last = chunk
    return Run(last, first_at, time.perf_counter() - start, window_s, window_steps,
               window_stats)


def median_stats(snapshots):
    """Per-component medians over repetitions, in STATS' own shape."""
    merged = {}
    for name in snapshots[0]:
        if all(name in snap for snap in snapshots):
            merged[name] = [median([snap[name][0] for snap in snapshots]),
                            median([snap[name][1] for snap in snapshots]),
                            snapshots[0][name][2]]
    return merged


def machine_load():
    """What the host was doing: the qualification a number needs to be comparable."""
    load = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "dense_cache_mb": os.environ.get("SPECTRA_DENSE_CACHE_MB", "default")}
    if hasattr(os, "getloadavg"):
        try:
            load["load_avg"] = [round(v, 2) for v in os.getloadavg()]
        except OSError:
            pass
    if psutil is not None:
        load["cpu_percent"] = psutil.cpu_percent(interval=0.2)
        memory = psutil.virtual_memory()
        load["ram_used_percent"] = memory.percent
        load["ram_available_mib"] = round(memory.available / 1024 ** 2)
    try:
        load["host"] = os.uname().nodename  # noqa: SIM112 (absent on Windows)
    except AttributeError:
        load["host"] = os.environ.get("COMPUTERNAME", "")
    return load


def load_line(load):
    """One-line machine state, so a repeated measurement carries its conditions."""
    parts = []
    if "cpu_percent" in load:
        parts.append(f"cpu {load['cpu_percent']:.0f}%")
    if "ram_available_mib" in load:
        parts.append(f"RAM {load['ram_available_mib'] / 1024:.1f} GiB free")
    if "load_avg" in load:
        parts.append(f"load {load['load_avg'][0]:.1f}")
    return ", ".join(parts) or "load unknown"


def report(steps, decode_s, sampling, stats=None):
    stats = stats if stats is not None else STATS
    per_token = decode_s / steps * 1000
    print(f"\n[bench] {steps} decode steps at {per_token:.1f} ms/token, sampling {sampling}")
    print(f"  {'component':<26} {'ms/token':>9} {'calls/token':>12} {'share':>7}")
    for name, (seconds, calls, inner) in sorted(stats.items(), key=lambda kv: -kv[1][0]):
        ms = seconds / steps * 1000
        note = "  (inside forward)" if inner else ""
        print(f"  {name:<26} {ms:>9.2f} {calls / steps:>12.1f} {ms / per_token * 100:>6.1f}%{note}")

    outer = sum(e[0] for e in stats.values() if not e[2]) / steps * 1000
    inner = sum(e[0] for e in stats.values() if e[2]) / steps * 1000
    forward = stats.get("forward", (0.0,))[0] / steps * 1000
    if forward:
        rest = forward - inner
        print(f"  {'forward excl. projections':<26} {rest:>9.2f} {'':>12} {rest / per_token * 100:>6.1f}%")
    idle = per_token - outer
    print(f"  {'unaccounted (loop, yield)':<26} {idle:>9.2f} {'':>12} {idle / per_token * 100:>6.1f}%")


def dispatch_cost():
    """Cost of one aten call from Python on this host, measured not assumed."""
    x = torch.ones(896, dtype=torch.float32)
    cases = {
        "view(1,-1)": lambda: x.view(1, -1),
        "to(float32)": lambda: x.to(torch.float32),
        "copy_(self)": lambda: x.copy_(x),
        "add_(0)": lambda: x.add_(0),
    }
    reps = 20000
    print("\n[ops] aten call cost from Python (unprofiled, one call each"
          ", nothing else):")
    for name, fn in cases.items():
        for _ in range(2000):
            fn()
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        print(f"  {name:<16} {(time.perf_counter() - start) / reps * 1e6:>6.2f} us/call")


def python_split(profiler, steps):
    """cProfile tottime per step, grouped by where the code lives.

    Taken from a pass with no torch.profiler attached: the op table records aten and
    nothing of the interpreter, so this is what fills in the Python side. Shares are
    the honest part of it -- cProfile inflates every call it sees.
    """
    buckets = {}
    for (filename, _line, _func), (_cc, _nc, tottime, _ct, _callers) in \
            pstats.Stats(profiler).stats.items():
        bucket = _source(filename)
        buckets[bucket] = buckets.get(bucket, 0.0) + tottime
    return {name: seconds / max(1, steps) * 1000 for name, seconds in buckets.items()}


def _source(filename: str) -> str:
    """Which layer of the stack a frame lives in.

    The checkout's own path contains the project name, so site-packages has to be
    peeled off before anything is matched against `spectra/`; otherwise every torch
    and transformers frame reads as engine code.
    """
    name = filename.replace("\\", "/").lower()
    if name in ("~", "<string>", ""):
        return "C calls (aten & co)"
    if "/site-packages/" in name:
        tail = name.split("/site-packages/", 1)[1]
        package = tail.split("/", 1)[0]
        if package == "tokenizers" or "tokenization_" in tail:
            return "tokenizer (transformers)"
        if package == "transformers":
            return "model python (transformers)"
        if package in ("torch", "torchgen"):
            return "torch python glue"
        return "site-packages/other"
    if name.endswith("/spectra/bench.py"):
        return "bench harness (its own timers)"
    if "/spectra/" in name:
        return "engine glue (spectra)"
    return "interpreter/other"


def report_ops(prof, steps, window_s, baseline_ms, window_stats=None, python_buckets=None):
    """Attribute every recorded event to its nearest op-group ancestor.

    Profiler scopes nest (a layer's mlp contains gate_proj), so an event's own
    self time is charged to the closest enclosing group. Events outside every
    group are aten work no module scope wrapped -- not Python time, which a CPU
    profiler never records.
    """
    names = set(OP_GROUPS)
    totals = {}
    unscoped = 0.0
    inside = {}  # (group, op) -> self seconds, already counted in totals
    for ev in prof.events():
        own = ev.self_cpu_time_total / 1e6
        if own <= 0:
            continue
        node, category = ev, None
        while node is not None:
            if node.name in names:
                category = node.name
                break
            node = node.cpu_parent
        if category is None:
            unscoped += own
        else:
            totals[category] = totals.get(category, 0.0) + own
            inside[(category, ev.name)] = inside.get((category, ev.name), 0.0) + own

    events = sum(ev.count for ev in prof.key_averages() if ev.key not in names)
    profiled_ms = window_s / steps * 1000
    inflation = profiled_ms / baseline_ms if baseline_ms else 0.0

    # Lead with the number to quote. The profiler doubles the wall clock, so its
    # table apportions a step it inflated; it does not measure model cost.
    print(f"\n[ops] unprofiled {baseline_ms:.1f} ms/token over {steps} steps "
          f"-- the number to quote")
    print(f"[ops] profiled   {profiled_ms:.1f} ms/step, {events / steps:.0f} recorded"
          f" events/step -- {inflation:.1f}x the unprofiled wall; shares are of that step")
    print(f"  {'group':<32} {'prof ms/step':>13} {'share':>8}")
    kernels = 0.0
    for name in OP_GROUPS:
        per = totals.get(name, 0.0) / steps * 1000
        if per <= 0:
            continue
        kernels += per
        print(f"  {name:<32} {per:>13.2f} {per / profiled_ms * 100:>7.1f}%")

    per = unscoped / steps * 1000
    print(f"  {'outside module scopes (aten)':<32} {per:>13.2f} {per / profiled_ms * 100:>7.1f}%")
    # The rows above are self times of recorded events; a CPU profiler records nothing for
    # the interpreter, so what is left of the wall clock gets its own row. That remainder
    # is not a measurement, and it is not model work.
    gap = max(0.0, profiled_ms - kernels - per)
    print(f"  {'unaccounted (nothing recorded)':<32} {gap:>13.2f} {gap / profiled_ms * 100:>7.1f}%")

    # candidates for the remainder, each measured on its own: subtracting them would count
    # the bookkeeping inside recorded spans twice.
    overhead = profiled_ms - baseline_ms
    print(f"\n[ops] where the unaccounted {gap:.1f} ms/step can come from"
          " -- rows overlap, they do not add up")
    print(f"  {'source':<30} {'ms/step':>9} {'of step':>8}  measured by")
    print(f"  {'profiler bookkeeping':<30} {overhead:>9.2f}"
          f" {overhead / profiled_ms * 100:>7.1f}%  same steps, no profiler; drift included")
    if window_stats:
        tokenizer_ms = window_stats.get("detokenize", (0.0,))[0] / steps * 1000
        print(f"  {'tokenizer.decode':<30} {tokenizer_ms:>9.2f}"
              f" {tokenizer_ms / profiled_ms * 100:>7.1f}%  perf_counter, this window")
    for name, ms in sorted((python_buckets or {}).items(), key=lambda kv: -kv[1]):
        print(f"  {name:<30} {ms:>9.2f}"
              f" {ms / profiled_ms * 100:>7.1f}%  cProfile tottime, no profiler")
    print("  what is left after these is the interpreter and the profiler itself,"
          " not model work")

    print("\n[ops] top ops by self time, inside their group"
          " -- already counted in the rows above, not extra")
    print(f"  {'group':<12} {'op':<32} {'ms':>8} {'of group':>9}")
    for (group, op), seconds in sorted(inside.items(), key=lambda kv: -kv[1])[:12]:
        per = seconds / steps * 1000
        group_per = totals[group] / steps * 1000
        print(f"  {group:<12} {op[:32]:<32} {per:>8.2f} {per / group_per * 100:>8.1f}%")


def _mib(mods, dense):
    """MiB the given modules' resident copies hold."""
    return sum(dense[id(m)].numel() * dense[id(m)].element_size() for m in mods) / 1024 ** 2


def projection_floor(engine, rounds=11):
    """Time the same GEMVs a decode step runs, with and without module glue.

    Profiler-free, so the numbers are comparable with the benchmark's own
    ms/token: the difference between the two rows is what SpectraFusedLinear's
    cache lookup, outlier add and dtype casts cost per call. Rounds are
    interleaved, reported as minimum and median, and the whole pass is timed in
    the same rotation so every row has a control beside it.
    """
    all_mods, dense = _floor_inputs(engine)
    if not all_mods:
        return
    # A streamed weight has no dense copy to time against, so it cannot join the
    # GEMV floor; F.linear would be handed None otherwise.
    mods = [m for m in all_mods if dense[id(m)] is not None]
    streamed = len(all_mods) - len(mods)
    if not mods:
        print(f"\n[ops] all {streamed} projections streamed at this budget; "
              "no cached GEMV floor to measure")
        return
    x = torch.zeros(1, max(m.in_features for m in mods), dtype=torch.float32)

    def gemv(m):
        # A weight cached in half precision fits the budget but needs a matching
        # activation dtype; the module does the same cast.
        copy = dense[id(m)]
        return F.linear(x[:, :m.in_features].to(copy.dtype), copy)

    def timed(fn):
        start = time.perf_counter()
        fn()
        return time.perf_counter() - start

    shapes = {}
    for m in mods:
        shapes.setdefault((m.in_features, m.out_features), []).append(m)
    groups = sorted(shapes.items(),
                    key=lambda kv: -sum(m.out_features * m.in_features for m in kv[1]))
    weight_mb = _mib(mods, dense)

    # Every variant is timed in the same rotation, the whole pass first, so host drift
    # lands on all of them and the pass is a control for each row: a shape read alone on
    # a cold page once reported 74 ms where it settles at 27. One warmup rotation fills
    # the thread pool and touches every page before anything is recorded; the reported
    # minimum says how clean a round can be, the median what an ordinary one costs.
    plan = [("F.linear on cached dense weights", lambda: [gemv(m) for m in mods],
             len(mods), weight_mb),
            ("SpectraFusedLinear.forward (glue)",
             lambda: [m.forward(x[:, :m.in_features]) for m in mods], len(mods), weight_mb)]
    plan += [(f"{shape[0]} x {shape[1]}", lambda g=group: [gemv(m) for m in g],
              len(group), _mib(group, dense)) for shape, group in groups]
    for _, fn, _, _ in plan:
        timed(fn)
    samples = [[] for _ in plan]
    for _ in range(rounds):
        for slot, (_, fn, _, _) in enumerate(plan):
            samples[slot].append(timed(fn))
    measured = [(min(values) * 1000, median(values) * 1000) for values in samples]
    (flat_min, flat_med), (glue_min, glue_med) = measured[0], measured[1]

    print(f"\n[ops] {len(all_mods)} projections per step ({rounds} interleaved rounds after "
          f"a warmup pass, unprofiled, {streamed} streamed, {weight_mb:.0f} MiB dense)")
    print(f"  {'variant':<34} {'calls':>5} {'MiB':>6} {'min ms':>8} {'med ms':>8} {'GiB/s':>7}")
    for slot in (0, 1):
        label, _, calls, mib = plan[slot]
        lo, mid = measured[slot]
        print(f"  {label:<34} {calls:>5} {mib:>6.0f} {lo:>8.1f} {mid:>8.1f} "
              f"{mib / 1024 / (mid / 1000):>7.1f}")
    print(f"  {'  glue per call':<34} {'':>5} {'':>6} "
          f"{(glue_min - flat_min) / len(mods) * 1000:>8.0f} "
          f"{(glue_med - flat_med) / len(mods) * 1000:>8.0f}  us")

    print(f"\n[ops] same GEMVs by shape, timed in the same rotation ({rounds} rounds, "
          f"whole pass {flat_med:.1f} ms median)")
    print(f"  {'in x out':<14} {'calls':>5} {'MiB':>6} {'min ms':>8} {'med ms':>8} {'GiB/s':>7}")
    for slot in sorted(range(2, len(plan)), key=lambda i: -measured[i][1]):
        label, _, calls, mib = plan[slot]
        lo, mid = measured[slot]
        print(f"  {label:<14} {calls:>5} {mib:>6.0f} {lo:>8.1f} {mid:>8.1f} "
              f"{mib / 1024 / (mid / 1000):>7.1f}")


# ---------------------------------------------------------------------------
# the floor under a decode step, and the weight traffic it moves
# ---------------------------------------------------------------------------

FLOOR_ROUNDS = 5


def _floor_inputs(engine):
    """Every projection, and the resident copy of each (None where it streams)."""
    mods = [m for m in engine.model.modules() if isinstance(m, E.SpectraFusedLinear)]
    dense = {id(m): kt._dense_weight(m.packed_weight, m.scales, m.zeros) for m in mods}
    return mods, dense


def weight_traffic(engine):
    """MiB a decode step reads: the resident copies plus whatever still streams."""
    mods, dense = _floor_inputs(engine)
    cached = streamed = 0
    for m in mods:
        copy = dense[id(m)]
        if copy is None:
            streamed += (m.packed_weight.numel() * m.packed_weight.element_size()
                         + m.scales.numel() * m.scales.element_size()
                         + m.zeros.numel() * m.zeros.element_size())
        else:
            cached += copy.numel() * copy.element_size()
    return cached / 1024 ** 2, streamed / 1024 ** 2


def cache_floor(engine, rounds=FLOOR_ROUNDS):
    """One pass of the same GEMVs over the resident copies, unprofiled.

    The floor a decode step cannot beat: identical matrices and bytes, no glue. Printed
    beside every decode number so a slow build can be told from a slow host, which is
    the distinction this benchmark kept failing to make.
    """
    mods, dense = _floor_inputs(engine)
    resident = [m for m in mods if dense[id(m)] is not None]
    if not resident:
        return None
    x = torch.zeros(1, max(m.in_features for m in resident), dtype=torch.float32)

    def timed():
        start = time.perf_counter()
        for m in resident:
            copy = dense[id(m)]
            F.linear(x[:, :m.in_features].to(copy.dtype), copy)
        return time.perf_counter() - start

    timed()  # fill the thread pool and touch every page before anything is recorded
    samples = [timed() for _ in range(rounds)]
    mib = _mib(resident, dense)
    return {"mib": mib, "min_ms": min(samples) * 1000,
            "ms": median(samples) * 1000, "rounds": len(samples)}


def report_floor(engine, ms_per_token):
    """Print achieved weight throughput and the floor under it, with the traffic measured."""
    cached, streamed = weight_traffic(engine)
    floor = cache_floor(engine)
    moved = cached + streamed
    print(f"\n[bench] weights per token: {cached:.0f} MiB resident + {streamed:.0f} MiB streamed"
          f" = {moved:.0f} MiB at {moved / 1024 / (ms_per_token / 1000):.1f} GiB/s")
    if floor is None:
        print("[bench] nothing resident at this budget, so there is no floor to compare against")
        return None
    print(f"[bench] floor, the same GEMVs with no glue: {floor['ms']:.1f} ms median, "
          f"{floor['min_ms']:.1f} ms min over {floor['rounds']} rounds "
          f"= {floor['mib'] / 1024 / (floor['ms'] / 1000):.1f} GiB/s; "
          f"{(ms_per_token - floor['ms']) / ms_per_token * 100:.0f}% of the step is above "
          f"it (glue, attention, sampling and any streamed weight)")
    return dict(floor, cached_mib=cached, streamed_mib=streamed)


# ---------------------------------------------------------------------------
# prefill mode: where the first token's time goes
# ---------------------------------------------------------------------------

PREFILL_LENGTHS = (32, 128, 512)
PREFILL_BATCH = (8, 128)  # rows x prompt tokens, the shape the chat scheduler sends


def _prompt_for(tokenizer, target: int) -> str:
    """Text that tokenizes to about `target` tokens; the real count is reported."""
    filler = "the cache stores recently used data in fast memory. "
    text = filler * (target // 7 + 2)
    ids = tokenizer(text).input_ids
    if len(ids) > target:
        text = tokenizer.decode(ids[:target])
    return text


def _group_self(prof):
    """Self CPU seconds by nearest enclosing op group, plus what no scope wrapped."""
    names = set(OP_GROUPS)
    totals, inside = {}, {}
    unscoped = 0.0
    for ev in prof.events():
        own = ev.self_cpu_time_total / 1e6
        if own <= 0:
            continue
        node, category = ev, None
        while node is not None:
            if node.name in names:
                category = node.name
                break
            node = node.cpu_parent
        if category is None:
            unscoped += own
        else:
            totals[category] = totals.get(category, 0.0) + own
            inside[(category, ev.name)] = inside.get((category, ev.name), 0.0) + own
    return totals, inside, unscoped


def _prefill_once(engine, ids, batch=1):
    """One prefill forward with a fresh cache, as generate_stream does it."""
    rows = torch.tensor([ids] * batch, dtype=torch.int64, device=engine.target_device)
    mask = torch.ones_like(rows)
    positions = torch.arange(len(ids), device=engine.target_device, dtype=torch.int64).repeat(batch, 1)
    cache = engine.get_optimal_cache(len(ids) + 8, batch_size=batch)
    with torch.no_grad():
        return engine._prefill_forward(
            rows, cache,
            cache_position=torch.arange(0, len(ids), device=engine.target_device, dtype=torch.int64),
            attention_mask=mask, position_ids=positions
        )


def prefill_report(engine, lengths=PREFILL_LENGTHS, batch=PREFILL_BATCH):
    """Time the stages before the first token, then let the profiler apportion them."""
    tok = engine.tokenizer
    print("\n[prefill] first-token path per prompt length (best of 2, unprofiled)")
    print(f"  {'tokens':>7} {'tokenize':>9} {'cache':>8} {'forward':>9} {'sample':>8} "
          f"{'total ms':>9} {'ms/token':>9}")
    slowest = None
    single_rows = []
    for target in lengths:
        prompt = _prompt_for(tok, target)
        ids = tok(prompt).input_ids
        _prefill_once(engine, ids)  # warm the dense cache before the first timing
        start = time.perf_counter()
        for _ in range(3):
            tok(prompt)
        tokenize = (time.perf_counter() - start) / 3
        start = time.perf_counter()
        for _ in range(3):
            engine.get_optimal_cache(len(ids) + 8, batch_size=1)
        cache = (time.perf_counter() - start) / 3
        times, logits = [], None
        for _ in range(2):
            start = time.perf_counter()
            _, _, logits = _prefill_once(engine, ids)
            times.append(time.perf_counter() - start)
        forward = min(times)
        # _prefill_forward returns the last position only: (batch, vocab).
        start = time.perf_counter()
        for _ in range(5):
            engine.sample_token(logits[:1], temperature=0.0, top_p=0.95, top_k=50)
        sample = (time.perf_counter() - start) / 5
        total = tokenize + cache + forward + sample
        single_rows.append({"tokens": len(ids), "tokenize_ms": round(tokenize * 1000, 2),
                     "cache_ms": round(cache * 1000, 2), "forward_ms": round(forward * 1000, 1),
                     "sample_ms": round(sample * 1000, 2), "total_ms": round(total * 1000, 1)})
        print(f"  {len(ids):>7} {tokenize * 1000:>9.0f} {cache * 1000:>8.1f} "
              f"{forward * 1000:>9.0f} {sample * 1000:>8.1f} {total * 1000:>9.0f} "
              f"{forward / len(ids) * 1000:>9.1f}", flush=True)
        if slowest is None or len(ids) > slowest[0]:
            slowest = (len(ids), ids)

    rows, prompt_tokens = batch
    ids = tok(_prompt_for(tok, prompt_tokens)).input_ids
    _prefill_once(engine, ids, rows)
    times = []
    for _ in range(2):
        start = time.perf_counter()
        _prefill_once(engine, ids, rows)
        times.append(time.perf_counter() - start)
    forward = min(times)
    print(f"\n[prefill] {rows} rows x {len(ids)} tokens: {forward * 1000:.0f} ms "
          f"({forward / rows * 1000:.0f} ms/row) -- the chat scheduler's batch shape")
    batched = {"rows": rows, "tokens": len(ids), "forward_ms": round(forward * 1000, 1),
               "ms_per_row": round(forward / rows * 1000, 1)}

    undo = install_ops(engine)
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
    try:
        prof.start()
        _prefill_once(engine, slowest[1])
        prof.stop()
    finally:
        undo()
    totals, inside, unscoped = _group_self(prof)
    profiled_ms = (sum(totals.values()) + unscoped) * 1000
    print(f"\n[prefill] profiled attribution, one {slowest[0]}-token prefill "
          f"({profiled_ms:.0f} ms under the profiler)")
    print(f"  {'group':<16} {'prof ms':>9} {'share':>7}")
    for name in OP_GROUPS:
        per = totals.get(name, 0.0) * 1000
        if per > 0:
            print(f"  {name:<16} {per:>9.1f} {per / profiled_ms * 100:>6.1f}%")
    print(f"  {'outside scopes':<16} {unscoped * 1000:>9.1f} {unscoped * 1000 / profiled_ms * 100:>6.1f}%")
    print(f"  {'top ops by self time':<16}")
    for (group, op), seconds in sorted(inside.items(), key=lambda kv: -kv[1])[:6]:
        print(f"  {group:<16} {op[:40]:<40} {seconds * 1000:>8.1f} ms")
    return {"single": single_rows, "batched": batched,
            "profiled_groups_ms": {name: round(value * 1000, 1)
                                   for name, value in totals.items()}}


# ---------------------------------------------------------------------------
# context mode: how one decode step grows with the KV cache
# ---------------------------------------------------------------------------

CONTEXT_LENGTHS = (32, 128, 512, 1024, 2048)


def _one_step(engine, past, position):
    """Exactly the engine's decode step: one token at `position` against `past`."""
    token = torch.tensor([[1]], dtype=torch.int64, device=engine.target_device)
    pos = torch.tensor([position], device=engine.target_device, dtype=torch.int64)
    with torch.no_grad():
        out = E.model_forward_step(engine.model, token, cache=past, cache_pos=pos)
    return getattr(out, "past_key_values", past)


def _step_at(engine, ids, reps=3):
    """Prefill `ids`, then time `reps` decode steps from that position on."""
    rows = torch.tensor([ids], dtype=torch.int64, device=engine.target_device)
    cache = engine.get_optimal_cache(len(ids) + 8, batch_size=1)
    with torch.no_grad():
        _, past, _ = engine._prefill_forward(
            rows, cache,
            cache_position=torch.arange(0, len(ids), device=engine.target_device,
                                        dtype=torch.int64),
            attention_mask=torch.ones_like(rows),
            position_ids=torch.arange(len(ids), device=engine.target_device,
                                      dtype=torch.int64).unsqueeze(0))
    times = []
    for index in range(reps):
        start = time.perf_counter()
        past = _one_step(engine, past, len(ids) + index)
        times.append(time.perf_counter() - start)
    return min(times) * 1000, median(times) * 1000, past, len(ids) + reps


def _cache_shape(engine):
    """The head geometry the synthetic attention has to match."""
    cfg = engine.config
    heads = int(getattr(cfg, "num_attention_heads", 14))
    kv_heads = int(getattr(cfg, "num_key_value_heads", heads) or heads)
    dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // heads)
    layers = int(getattr(cfg, "num_hidden_layers", 1))
    return heads, kv_heads, dim, layers


def _attention_synthetic(heads, kv_heads, dim, layers, n, reps=3):
    """SDPA with and without a mask, plus the cost of reading this step's KV bytes.

    All three cover the whole depth (one call per layer), so they are directly
    comparable with the step's measured attention time.
    """
    q = torch.randn(1, heads, 1, dim)
    k = torch.randn(1, kv_heads, n, dim)
    v = torch.randn(1, kv_heads, n, dim)
    mask = torch.zeros(1, 1, 1, n)

    def take(attn_mask):
        # GQA: 14 q heads against 2 kv heads, natively (no KV repeat to pay for).
        for _ in range(layers):
            torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=heads != kv_heads)

    def timed(fn):
        best = float("inf")
        for _ in range(reps):
            start = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - start)
        return best * 1000

    plain = timed(lambda: take(None))
    masked = timed(lambda: take(mask))
    mask_build = timed(lambda: torch.zeros(1, 1, 1, n))
    kv_read = timed(lambda: [k.sum() for _ in range(layers)] + [v.sum() for _ in range(layers)])
    return {"sdpa_ms": plain, "sdpa_masked_ms": masked, "mask_build_ms": mask_build,
            "kv_read_ms": kv_read, "kv_mib": 2 * kv_heads * n * dim * 4 * layers / 1024 ** 2}


def context_curve(engine, lengths=CONTEXT_LENGTHS, reps=5):
    """Per-step cost by position, attributed, with the attention work isolated."""
    tok = engine.tokenizer
    heads, kv_heads, dim, layers = _cache_shape(engine)
    print(f"\n[context] {layers} layers, {heads} q / {kv_heads} kv heads, head_dim {dim}")
    _, base_ms, _, _ = _step_at(engine, tok("hello").input_ids[:1] or [1], reps=3)
    print(f"[context] one step at a 1-token cache: {base_ms:.0f} ms (weights only)")
    print(f"  {'ctx':>6} {'min ms':>7} {'med ms':>7} {'over base':>10} {'mlp':>7} {'attn':>7} "
          f"{'qkvo':>7} {'norms':>6} {'head':>6} {'prof x':>7}")
    rows = []
    for target in lengths:
        ids = tok(_prompt_for(tok, target)).input_ids
        n = len(ids)
        min_ms, step_ms, past, position = _step_at(engine, ids, reps=reps)

        undo = install_ops(engine)
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
        try:
            prof.start()
            past = _one_step(engine, past, position)
            prof.stop()
        finally:
            undo()
        totals, inside, unscoped = _group_self(prof)
        attention_ops = sorted(((op, seconds) for (group, op), seconds in inside.items()
                                if group == "attention"), key=lambda kv: -kv[1])[:5]
        profiled_ms = (sum(totals.values()) + unscoped) * 1000
        share = {name: totals.get(name, 0.0) / (sum(totals.values()) + unscoped) * 100
                 for name in OP_GROUPS}
        qkvo = sum(share.get(name, 0.0) for name in ("q_proj", "k_proj", "v_proj", "o_proj"))

        synthetic = _attention_synthetic(heads, kv_heads, dim, layers, n)
        rows.append({"ctx": n, "min_ms": round(min_ms, 1), "step_ms": round(step_ms, 1),
                     "over_base_ms": round(step_ms - base_ms, 1),
                     "attention_ops_ms": {op: round(seconds * 1000, 1)
                                         for op, seconds in attention_ops},
                     "share_percent": {name: round(value, 1) for name, value in share.items()
                                       if value >= 0.05},
                     "profiled_total_ms": round(profiled_ms, 1),
                     "attention_synthetic": synthetic})
        print(f"  {n:>6} {min_ms:>7.0f} {step_ms:>7.0f} {step_ms - base_ms:>10.0f} "
              f"{share['mlp']:>7.1f} {share['attention']:>7.1f} {qkvo:>7.1f} "
              f"{share['norms']:>6.1f} {share['head']:>6.1f} {profiled_ms / step_ms:>7.1f}",
              flush=True)

    print("\n[context] attention inside that step: measured step minus the 1-token step,"
          " against SDPA and KV reads at the same shapes (whole depth)")
    print(f"  {'ctx':>6} {'attn (measured)':>16} {'sdpa':>8} {'sdpa+mask':>10} "
          f"{'mask build':>11} {'kv read':>8} {'kv MiB':>7}")
    for row in rows:
        n = row["ctx"]
        # Attention's share of the profiled step, applied to the unprofiled step.
        measured = row["share_percent"].get("attention", 0.0) / 100 * row["step_ms"]
        syn = row["attention_synthetic"]
        print(f"  {n:>6} {measured:>16.1f} {syn['sdpa_ms']:>8.1f} {syn['sdpa_masked_ms']:>10.1f} "
              f"{syn['mask_build_ms']:>11.2f} {syn['kv_read_ms']:>8.1f} {syn['kv_mib']:>7.1f}")

    print("\n[context] inside the profiled attention group (ms per step, profiled)")
    for row in rows:
        ops = " | ".join(f"{op} {ms:.1f}" for op, ms in row["attention_ops_ms"].items())
        print(f"  {row['ctx']:>6}  {ops}")
    return rows


# ---------------------------------------------------------------------------
# interleaved A/B and the JSON ledger
# ---------------------------------------------------------------------------

SAMPLING_CALLS = 10


def legacy_sample_token(logits, temperature=1.0, top_p=0.95, top_k=50):
    """The sampler as it was before 32516a0: sorted and softmaxed over the whole
    vocabulary. Kept as the A/B baseline; the engine does not use it."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = (logits / max(0.01, temperature)).clone()
    if 0 < top_k < scaled.shape[-1]:
        v, _ = torch.topk(scaled, min(top_k, scaled.shape[-1]), dim=-1)
        scaled = torch.where(scaled < v[..., [-1]],
                             torch.tensor(float("-inf"), device=scaled.device,
                                          dtype=scaled.dtype), scaled)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits[remove_mask] = float("-inf")
        scaled = sorted_logits.scatter(dim=-1, index=sorted_indices, src=sorted_logits)
    probs = torch.softmax(scaled, dim=-1)
    if torch.isnan(probs).any():
        return logits.argmax(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)


AB_KEYS = ("cache_mb", "dense")
AB_DTYPES = {"fp16": torch.float16, "fp32": torch.float32}


def parse_config(spec):
    """`cache_mb=960` and `dense=fp16`: the knobs that change what a step reads."""
    config = {}
    for part in spec.replace(",", " ").split():
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if key not in AB_KEYS:
            raise SystemExit(f"--ab: unknown key {key!r}; keys are {', '.join(AB_KEYS)}")
        if key == "dense" and value not in AB_DTYPES:
            raise SystemExit(f"--ab: dense must be one of {', '.join(AB_DTYPES)}")
        config[key] = value
    return config


def apply_config(config):
    """Switch configuration and drop everything that was built under the old one."""
    if "cache_mb" in config:
        os.environ["SPECTRA_DENSE_CACHE_MB"] = config["cache_mb"]
        kt._CACHE_LIMIT = None
        kt._CACHE_SOURCE = None
    if "dense" in config:
        kt._DENSE_DTYPE = AB_DTYPES[config["dense"]]
    kt._CACHE.clear()
    kt._CACHE_BYTES = 0
    kt._MERGED.clear()
    kt._CONVERTED.clear()


def config_ab(engine, specs, rounds, tokens, warmup, prompt):
    """Alternate two configurations round by round, inside one process.

    A switch rebuilds the resident copies, so each round costs a build per arm: that is
    the price of putting both configurations on one host in one session. The order
    reverses every round, so neither arm always gets the colder half of it, and the
    per-round ratio is the number to read -- a difference of two medians taken minutes
    apart is exactly what this benchmark could not separate from drift.
    """
    configs = [parse_config(spec) for spec in specs]
    labels = [" ".join(f"{k}={v}" for k, v in config.items()) or "default" for config in configs]
    if len(labels) != 2 or labels[0] == labels[1]:
        raise SystemExit("--ab needs two configurations that differ, e.g. "
                         "--ab cache_mb=1400 --ab cache_mb=1")
    samples = {label: [] for label in labels}
    moved = {}
    print(f"\n[ab] {len(configs)} configurations, {rounds} interleaved rounds of {tokens} tokens "
          f"(each switch rebuilds the copies)")
    for rnd in range(rounds):
        order = list(zip(labels, configs))
        if rnd % 2:
            order.reverse()
        for label, config in order:
            apply_config(config)
            consume(engine, prompt, warmup)
            resident_mib, streamed_mib = weight_traffic(engine)
            moved[label] = resident_mib + streamed_mib
            run = consume(engine, prompt, tokens)
            step_count = max(1, run.last.get("generated_count", tokens) - 1)
            samples[label].append((run.wall - run.first_at) / step_count * 1000)

    print(f"  {'configuration':<24} {'ms/token':>9} {'min':>7} {'spread':>7} {'MiB':>6} {'GiB/s':>7}")
    for label in labels:
        values = samples[label]
        print(f"  {label:<24} {median(values):>9.1f} {min(values):>7.1f} "
              f"{max(values) - min(values):>7.1f} {moved[label]:>6.0f} "
              f"{moved[label] / 1024 / (median(values) / 1000):>7.1f}")

    ratios = [second / first for first, second in zip(samples[labels[0]], samples[labels[1]])]
    signal = abs(median(ratios) - 1) * 100
    spread = (max(ratios) - min(ratios)) * 100
    print(f"  {labels[1]} / {labels[0]} per round: "
          + " ".join(f"{ratio:.2f}x" for ratio in ratios)
          + f" -- median {median(ratios):.2f}x, rounds spread {spread:.1f}%")
    print(f"  the gap is {signal:.1f}% against a {spread:.1f}% round-to-round spread: "
          + ("readable" if signal > spread else "not separable from drift"))
    return samples


def sampling_ab(engine, rounds=3, prompt_tokens=128):
    """Alternate the two samplers round by round, on one real logits row.

    Whole-machine drift hits whichever variant runs first in a round; reversing
    the order each round cancels it, and the per-round ratio is the honest
    number, not the difference of two medians taken minutes apart.
    """
    ids = engine.tokenizer(_prompt_for(engine.tokenizer, prompt_tokens)).input_ids
    _, _, logits = _prefill_once(engine, ids)
    logits = logits[:1]
    variants = {"full-vocab (pre-32516a0)": legacy_sample_token,
                "top-k (current)": engine.sample_token}
    times = {name: [] for name in variants}
    print(f"\n[ab] sampler on {logits.shape[-1]} logits, {SAMPLING_CALLS} calls per round,"
          f" {max(1, rounds)} interleaved rounds")
    for index in range(max(1, rounds)):
        order = list(variants.items())
        if index % 2:
            order.reverse()  # swap which variant gets the colder half of the round
        for name, fn in order:
            for _ in range(2):  # warm the allocator, not timed
                fn(logits, temperature=0.6, top_p=0.95, top_k=50)
            start = time.perf_counter()
            for _ in range(SAMPLING_CALLS):
                fn(logits, temperature=0.6, top_p=0.95, top_k=50)
            times[name].append((time.perf_counter() - start) / SAMPLING_CALLS * 1000)

    print(f"  {'variant':<26} {'ms/call':>9}  rounds")
    for name, samples in times.items():
        print(f"  {name:<26} {median(samples):>9.2f}  {' '.join(f'{s:.1f}' for s in samples)}")
    ratios = [b / a for a, b in zip(times["full-vocab (pre-32516a0)"], times["top-k (current)"])]
    saved = median(times["full-vocab (pre-32516a0)"]) - median(times["top-k (current)"])
    print(f"  top-k / full-vocab per round: {' '.join(f'{r:.2f}x' for r in ratios)}"
          f" -- median {median(ratios):.2f}x, {saved:.1f} ms/call saved")
    return times


REGRESSION_PERCENT = 3.0


def compare_ledger(path, records):
    """Print this run beside the previous one, flagging anything past the threshold.

    The flag is a hint, not a verdict: this host drifts 8-45% between runs minutes
    apart, so only an interleaved --ab separates a change from the host.
    """
    try:
        with open(path, encoding="utf-8") as fp:
            loaded = json.load(fp)
    except (OSError, ValueError):
        return
    runs = loaded.get("runs") if isinstance(loaded, dict) else None
    if not (isinstance(runs, list) and runs):
        return
    previous = runs[-1]
    earlier = {(record.get("mode"), record.get("variant")): record
               for record in previous.get("records", []) if isinstance(record, dict)}
    print(f"\n[ledger] against the previous run ({previous.get('when', 'unknown')})")
    for record in records:
        was = earlier.get((record.get("mode"), record.get("variant")))
        if not was:
            continue
        for key in ("ms_per_token", "floor_ms", "first_token_ms"):
            if key in record and key in was and was[key]:
                change = (record[key] - was[key]) / was[key] * 100
                flag = "  REGRESSION" if change > REGRESSION_PERCENT else ""
                print(f"  {record['mode']:<10} {key:<15} {was[key]:>9.1f} -> {record[key]:>9.1f}"
                      f" ({change:+.1f}%){flag}")
    print(f"  slower by more than {REGRESSION_PERCENT:.0f}% is flagged as a regression")


def write_ledger(path, model, records):
    """Append one run's records to a JSON ledger, keeping the earlier runs."""
    ledger = {"schema": "spectra-bench/1", "runs": []}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fp:
                loaded = json.load(fp)
            if isinstance(loaded, dict) and isinstance(loaded.get("runs"), list):
                ledger = loaded
        except (OSError, ValueError):
            print(f"[ledger] {path} is unreadable, starting a new ledger")
    ledger["runs"].append({"when": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           "model": model,
                           "argv": sys.argv[1:],
                           "records": records})
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(ledger, fp, indent=2)
        fp.write("\n")
    print(f"\n[ledger] {len(records)} record(s) appended to {path}"
          f" ({len(ledger['runs'])} run(s) in the file)")


def scaling(tokenizer):
    """The per-token decode is O(n^2): what one prefix decode costs, and the total."""
    ids = list(range(100, 100 + 2048))
    print("\n[bench] detokenizer scaling (one call decoding a prefix of k ids)")
    print(f"  {'prefix k':>9} {'ms/call':>9} {'sum 1..k':>10}")
    for k in (8, 32, 128, 256, 512, 1024, 2048):
        reps = max(3, 2000 // k)
        start = time.perf_counter()
        for _ in range(reps):
            tokenizer.decode(ids[:k], skip_special_tokens=False)
        per_call = (time.perf_counter() - start) / reps
        print(f"  {k:>9} {per_call * 1e3:>9.4f} {per_call * (k + 1) / 2 * 1e3:>10.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".trdc container or model directory")
    ap.add_argument("--prompt", default="Explain what a CPU cache is in one sentence.")
    ap.add_argument("--tokens", type=int, default=24, help="tokens to generate while measuring")
    ap.add_argument("--warmup", type=int, default=4, help="discarded tokens to warm weight caches")
    ap.add_argument("--profile", action="store_true", help="also report cProfile tottime")
    ap.add_argument("--ops", action="store_true",
                    help="torch.profiler per-op table over 16 decode steps")
    ap.add_argument("--prefill", action="store_true",
                    help="report where the first token's time goes, by prompt length")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the generation N times and report medians")
    ap.add_argument("--interleave", choices=("none", "sampling"), default="none",
                    help="alternate two variants round by round so drift hits both")
    ap.add_argument("--ab", action="append", metavar="KEY=VALUE",
                    help="a configuration to alternate against the other one (give it twice), "
                         "keys: cache_mb=960, dense=fp16")
    ap.add_argument("--json", metavar="PATH",
                    help="append this run's numbers and machine load to a ledger file")
    ap.add_argument("--context", action="store_true",
                    help="measure one decode step by context position and split off attention")
    ap.add_argument("--context-lengths", default="",
                    help="comma-separated positions for --context, e.g. 512,1024,2048")
    args = ap.parse_args()
    if args.ops and args.tokens < OP_WINDOW + 2:  # prefill, its first token, then the window
        args.tokens = OP_WINDOW + 2

    engine = Spectra.serve(args.model)
    params = inspect.signature(engine.generate_stream).parameters
    sampling = {k: params[k].default for k in
                ("temperature", "top_p", "top_k", "repetition_penalty", "frequency_penalty")
                if k in params}

    load = machine_load()
    records = []
    undo = install(engine)
    ops_prof = None
    ops_undo = None
    runs, snapshots = [], []
    try:
        consume(engine, args.prompt, args.warmup)
        profiler = cProfile.Profile() if args.profile else None
        if profiler:
            profiler.enable()
        for _ in range(max(1, args.repeat)):
            runs.append(consume(engine, args.prompt, args.tokens))
            snapshots.append({name: list(entry) for name, entry in STATS.items()})
        if profiler:
            profiler.disable()

        # Report the unprofiled passes now, before the profiled one, so the quotable
        # ms/token is never read off a step the profiler inflated.
        measured = []
        for run in runs:
            steps_ = max(1, run.last.get("generated_count", args.tokens) - 1)
            measured.append((steps_, max(run.wall - run.first_at, 1e-6) / steps_ * 1000,
                             run.first_at * 1000))
        steps = measured[-1][0]
        per_token = [entry[1] for entry in measured]
        first_tokens = [entry[2] for entry in measured]
        baseline_ms = median(per_token)
        if len(runs) > 1:
            print(f"\n[bench] {len(runs)} repetitions, ms/token: "
                  + " ".join(f"{value:.1f}" for value in per_token)
                  + f" -- median {baseline_ms:.1f}, spread {max(per_token) - min(per_token):.1f}"
                  + f" | {load_line(load)}")
            print(f"[bench] prefill+first token median {median(first_tokens):.0f} ms "
                  f"({min(first_tokens):.0f}-{max(first_tokens):.0f})")
        else:
            print(f"\n[bench] prefill+first token {first_tokens[0]:.0f} ms")
        stats = median_stats(snapshots) if len(snapshots) > 1 else STATS
        report(steps, baseline_ms / 1000 * steps, sampling, stats)
        floor = report_floor(engine, baseline_ms)
        record = {
            "mode": "decode", "variant": "engine default",
            "repeats": len(runs), "steps": steps,
            "ms_per_token": round(baseline_ms, 2),
            "ms_per_token_each": [round(value, 2) for value in per_token],
            "first_token_ms": round(median(first_tokens), 1),
            "components_ms_per_token": {name: round(entry[0] / steps * 1000, 3)
                                        for name, entry in stats.items()},
            "load": load,
        }
        if floor is not None:
            moved = floor["cached_mib"] + floor["streamed_mib"]
            record.update({
                "floor_ms": round(floor["ms"], 1),
                "floor_min_ms": round(floor["min_ms"], 1),
                "weight_mib": round(moved, 1),
                "weight_gibs": round(moved / 1024 / (baseline_ms / 1000), 2),
            })
        records.append(record)

        ops_run = None
        py_buckets = None
        if args.ops:
            if profiler:  # --profile: the Python side the op table cannot record
                py_buckets = python_split(profiler, steps)
            ops_undo = install_ops(engine)
            ops_prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            )
            ops_run = consume(engine, args.prompt, args.tokens, ops_prof)
    finally:
        if ops_undo is not None:
            ops_undo()
        for restore in undo:
            restore()

    if ops_run is not None and ops_run.window_steps:
        report_ops(ops_prof, ops_run.window_steps, ops_run.window_s, baseline_ms,
                   window_stats=ops_run.window_stats, python_buckets=py_buckets)
        dispatch_cost()
        projection_floor(engine)
    if args.prefill:
        records.append({"mode": "prefill", "measurements": prefill_report(engine),
                        "load": machine_load()})
    if args.context:
        lengths = tuple(int(value) for value in args.context_lengths.split(",") if value.strip()) \
            or CONTEXT_LENGTHS
        records.append({"mode": "context", "rows": context_curve(engine, lengths=lengths),
                        "load": machine_load()})
    if args.interleave == "sampling":
        times = sampling_ab(engine, rounds=max(1, args.repeat))
        ab_load = machine_load()
        for name, samples in times.items():
            records.append({"mode": "sampling", "variant": name,
                            "ms_per_call": round(median(samples), 3),
                            "rounds_ms": [round(value, 3) for value in samples],
                            "load": ab_load})
    if args.ab:
        ab_times = config_ab(engine, args.ab, rounds=max(2, args.repeat), tokens=args.tokens,
                             warmup=args.warmup, prompt=args.prompt)
        for label, values in ab_times.items():
            records.append({"mode": "ab", "variant": label,
                            "ms_per_token": round(median(values), 2),
                            "rounds_ms": [round(value, 2) for value in values],
                            "load": machine_load()})
    scaling(engine.tokenizer)
    if args.json:
        compare_ledger(args.json, records)
        write_ledger(args.json, args.model, records)

    if profiler:
        print("\n[bench] cProfile top by tottime")
        pstats.Stats(profiler).sort_stats("tottime").print_stats(14)


if __name__ == "__main__":
    main()
