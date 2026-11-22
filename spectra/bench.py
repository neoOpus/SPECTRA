"""Profile one real generation and report where a decode step goes.

    python -m spectra.bench --model models/qwen2.5-0.5b-instruct.trdc --tokens 24
    python -m spectra.bench --model ... --tokens 24 --profile

Timings wrap the engine's own call sites (model_forward_step, the weight
projection, sampling penalties, sample_token, tokenizer.decode), so no engine
code changes. Projections are timed inside forward, flagged as such, and
reported as forward's breakdown instead of being counted a second time.
"""

import argparse
import cProfile
import inspect
import pstats
import time

import spectra.engine as E
import spectra.kernels_torch as kt
from spectra.orchestrator import Spectra

STATS = {}  # name -> [seconds, calls, timed inside forward]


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
        name = "gemv_head" if packed_w.shape[0] >= kt._VOCAB_MIN_ROWS else "gemv_layers"
        add(name, time.perf_counter() - start, inner=True)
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


def consume(engine, prompt, tokens):
    """Run a generation; stats restart at the first chunk, so prefill is excluded."""
    start = time.perf_counter()
    first_at = None
    last = {}
    for chunk in engine.generate_stream(prompt=prompt, max_new_tokens=tokens):
        if first_at is None:
            first_at = time.perf_counter() - start
            STATS.clear()
        last = chunk
    return last, first_at, time.perf_counter() - start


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
    args = ap.parse_args()

    engine = Spectra.serve(args.model)
    params = inspect.signature(engine.generate_stream).parameters
    sampling = {k: params[k].default for k in
                ("temperature", "top_p", "top_k", "repetition_penalty", "frequency_penalty")
                if k in params}

    undo = install(engine)
    try:
        consume(engine, args.prompt, args.warmup)
        profiler = cProfile.Profile() if args.profile else None
        if profiler:
            profiler.enable()
        last, first_at, wall = consume(engine, args.prompt, args.tokens)
        if profiler:
            profiler.disable()
    finally:
        for restore in undo:
            restore()

    steps = max(1, last.get("generated_count", args.tokens) - 1)
    print(f"\n[bench] prefill+first token {first_at * 1000:.0f} ms")
    report(steps, max(wall - first_at, 1e-6), sampling)
    scaling(engine.tokenizer)

    if profiler:
        print("\n[bench] cProfile top by tottime")
        pstats.Stats(profiler).sort_stats("tottime").print_stats(14)


if __name__ == "__main__":
    main()
