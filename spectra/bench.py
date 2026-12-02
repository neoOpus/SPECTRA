"""Profile one real generation and report where a decode step goes.

    python -m spectra.bench --model models/qwen2.5-0.5b-instruct.trdc --tokens 24
    python -m spectra.bench --model ... --tokens 24 --profile
    python -m spectra.bench --model ... --tokens 20 --ops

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
"""

import argparse
import cProfile
import inspect
import pstats
import time
from collections import namedtuple

import torch

import spectra.engine as E
import spectra.kernels_torch as kt
from spectra.orchestrator import Spectra

STATS = {}  # name -> [seconds, calls, timed inside forward]

# One measured generation: its last chunk, prefill time, wall time, and how much
# of the decode a profiler window covered (zero when none ran).
Run = namedtuple("Run", "last first_at wall window_s window_steps")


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
        last = chunk
    return Run(last, first_at, time.perf_counter() - start, window_s, window_steps)


def report(steps, decode_s, sampling):
    per_token = decode_s / steps * 1000
    print(f"\n[bench] {steps} decode steps at {per_token:.1f} ms/token, sampling {sampling}")
    print(f"  {'component':<26} {'ms/token':>9} {'calls/token':>12} {'share':>7}")
    for name, (seconds, calls, inner) in sorted(STATS.items(), key=lambda kv: -kv[1][0]):
        ms = seconds / steps * 1000
        note = "  (inside forward)" if inner else ""
        print(f"  {name:<26} {ms:>9.2f} {calls / steps:>12.1f} {ms / per_token * 100:>6.1f}%{note}")

    outer = sum(e[0] for e in STATS.values() if not e[2]) / steps * 1000
    inner = sum(e[0] for e in STATS.values() if e[2]) / steps * 1000
    forward = STATS.get("forward", (0.0,))[0] / steps * 1000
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


def report_ops(prof, steps, window_s, baseline_ms):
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
    print(f"[ops] profiled   {profiled_ms:.1f} ms/step, {events / steps:.0f} recorded "
          f"events/step -- {inflation:.1f}x the unprofiled wall (profiler overhead)")
    print(f"  {'group':<30} {'prof ms/step':>13} {'share':>8}")
    kernels = 0.0
    for name in OP_GROUPS:
        per = totals.get(name, 0.0) / steps * 1000
        if per <= 0:
            continue
        kernels += per
        print(f"  {name:<30} {per:>13.2f} {per / profiled_ms * 100:>7.1f}%")

    per = unscoped / steps * 1000
    print(f"  {'outside module scopes (aten)':<30} {per:>13.2f} {per / profiled_ms * 100:>7.1f}%")
    print(f"  {'groups subtotal':<30} {kernels:>13.2f} {kernels / profiled_ms * 100:>7.1f}%")
    print(f"  {'recorded total (profiled)':<30} {profiled_ms:>13.2f} {'100.0%':>8}")
    print(f"  shares are of a step the profiler made {inflation:.1f}x longer;"
          " 'outside module scopes' is aten, not Python")

    print("\n[ops] top ops by self time, inside their group"
          " -- already counted in the rows above, not extra")
    print(f"  {'group':<12} {'op':<32} {'ms':>8} {'of group':>9}")
    for (group, op), seconds in sorted(inside.items(), key=lambda kv: -kv[1])[:12]:
        per = seconds / steps * 1000
        group_per = totals[group] / steps * 1000
        print(f"  {group:<12} {op[:32]:<32} {per:>8.2f} {per / group_per * 100:>8.1f}%")


def projection_floor(engine):
    """Time the same GEMVs a decode step runs, with and without module glue.

    Profiler-free, so the numbers are comparable with the benchmark's own
    ms/token: the difference between the two rows is what SpectraFusedLinear's
    cache lookup, outlier add and dtype casts cost per call.
    """
    import torch.nn.functional as F

    all_mods = [m for m in engine.model.modules() if isinstance(m, E.SpectraFusedLinear)]
    if not all_mods:
        return
    widest = max(m.in_features for m in all_mods)
    x = torch.zeros(1, widest, dtype=torch.float32)
    dense = {id(m): kt._dense_weight(m.packed_weight, m.scales, m.zeros) for m in all_mods}
    streamed = sum(1 for d in dense.values() if d is None)
    # A streamed weight has no dense copy to time against, so it cannot join the
    # GEMV floor; F.linear would be handed None otherwise.
    mods = [m for m in all_mods if dense[id(m)] is not None]
    if not mods:
        print(f"\n[ops] all {streamed} projections streamed at this budget; "
              "no cached GEMV floor to measure")
        return

    def best_of(fn, passes=3):
        times = []
        for _ in range(passes):
            start = time.perf_counter()
            for m in mods:
                fn(m)
            times.append(time.perf_counter() - start)
        return min(times)

    straight = best_of(lambda m: F.linear(x[:, :m.in_features], dense[id(m)]))
    through = best_of(lambda m: m.forward(x[:, :m.in_features]))
    weight_mb = sum(d.numel() * 4 for d in dense.values() if d is not None) / 1024 ** 2
    print(f"\n[ops] {len(all_mods)} projections per step (best of 3, unprofiled, "
          f"{streamed} streamed, {weight_mb:.0f} MiB dense)")
    print(f"  {'F.linear on cached dense weights':<36} {straight * 1000:>8.1f} ms"
          f"  {weight_mb / 1024 / straight:>5.1f} GiB/s")
    print(f"  {'SpectraFusedLinear.forward (glue)':<36} {through * 1000:>8.1f} ms"
          f"  {(through - straight) / len(mods) * 1e6:>5.0f} us/call glue")

    shapes = {}
    for m in mods:
        shapes.setdefault((m.in_features, m.out_features), []).append(m)
    print("\n[ops] same GEMVs by shape (best of 3)")
    print(f"  {'in x out':<14} {'calls':>5} {'ms':>8} {'MiB read':>9} {'GiB/s':>7}")
    table = []
    for shape, group in shapes.items():
        times = []
        for _ in range(3):
            start = time.perf_counter()
            for m in group:
                F.linear(x[:, :m.in_features], dense[id(m)])
            times.append(time.perf_counter() - start)
        ms = min(times) * 1000
        mib = sum(dense[id(m)].numel() * 4 for m in group) / 1024 ** 2
        table.append((ms, shape, len(group), mib))
    for ms, shape, n, mib in sorted(table, reverse=True):
        print(f"  {shape[0]} x {shape[1]:<9} {n:>5} {ms:>8.1f} {mib:>9.0f} "
              f"{mib / 1024 / (ms / 1000):>7.1f}")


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
    args = ap.parse_args()
    if args.ops and args.tokens < OP_WINDOW + 2:  # prefill, its first token, then the window
        args.tokens = OP_WINDOW + 2

    engine = Spectra.serve(args.model)
    params = inspect.signature(engine.generate_stream).parameters
    sampling = {k: params[k].default for k in
                ("temperature", "top_p", "top_k", "repetition_penalty", "frequency_penalty")
                if k in params}

    undo = install(engine)
    ops_prof = None
    ops_undo = None
    try:
        consume(engine, args.prompt, args.warmup)
        profiler = cProfile.Profile() if args.profile else None
        if profiler:
            profiler.enable()
        run = consume(engine, args.prompt, args.tokens)
        if profiler:
            profiler.disable()

        # Report the unprofiled pass now, before the profiled one, so the quotable
        # ms/token is never read off a step the profiler inflated.
        steps = max(1, run.last.get("generated_count", args.tokens) - 1)
        baseline_ms = max(run.wall - run.first_at, 1e-6) / steps * 1000
        print(f"\n[bench] prefill+first token {run.first_at * 1000:.0f} ms")
        report(steps, max(run.wall - run.first_at, 1e-6), sampling)

        ops_run = None
        if args.ops:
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
        report_ops(ops_prof, ops_run.window_steps, ops_run.window_s, baseline_ms)
        dispatch_cost()
        projection_floor(engine)
    scaling(engine.tokenizer)

    if profiler:
        print("\n[bench] cProfile top by tottime")
        pstats.Stats(profiler).sort_stats("tottime").print_stats(14)


if __name__ == "__main__":
    main()
