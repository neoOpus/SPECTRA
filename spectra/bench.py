"""Profile one real CPU generation and report where each decode step goes.

Run from the repo root:

    python -m spectra.bench --model models/qwen2.5-0.5b-instruct.trdc --tokens 24
    python -m spectra.bench --model ... --tokens 24 --profile

Timings are taken by wrapping the engine's own call sites (model_forward_step,
apply_sampling_penalties, sample_token, tokenizer.decode and the weight
projection), so no engine code is modified. `--profile` additionally reports the
top functions by cProfile tottime for the profiled run.
"""

import argparse
import cProfile
import inspect
import pstats
import time

import torch

import spectra.engine as E
import spectra.kernels_torch as kt
from spectra.orchestrator import Spectra


class Timers:
    def __init__(self):
        self.stats = {}

    def add(self, name, dt, extra=0):
        s = self.stats.setdefault(name, [0.0, 0, 0])
        s[0] += dt
        s[1] += 1
        s[2] += extra

    def snapshot(self):
        return {k: list(v) for k, v in self.stats.items()}

    def since(self, snap):
        out = {}
        for k, v in self.stats.items():
            prev = snap.get(k, [0.0, 0, 0])
            out[k] = [v[0] - prev[0], v[1] - prev[1], v[2] - prev[2]]
        return out


def install_instrumentation(engine, timers):
    """Wrap the engine's call sites; returns undo()."""
    undo = []

    orig_forward = E.model_forward_step

    def forward(*a, **k):
        t0 = time.perf_counter()
        out = orig_forward(*a, **k)
        timers.add("forward", time.perf_counter() - t0)
        return out

    E.model_forward_step = forward
    undo.append(lambda: setattr(E, "model_forward_step", orig_forward))

    orig_project = kt._project

    def project(a, packed_w, scales, zeros, outlier_idx, outlier_w, bias):
        t0 = time.perf_counter()
        out = orig_project(a, packed_w, scales, zeros, outlier_idx, outlier_w, bias)
        name = "gemv_vocab_head" if scales.shape[0] >= kt._VOCAB_MIN_ROWS else "gemv_layers"
        timers.add(name, time.perf_counter() - t0)
        return out

    kt._project = project
    undo.append(lambda: setattr(kt, "_project", orig_project))

    for name in ("apply_sampling_penalties", "sample_token"):
        orig = getattr(engine, name)

        def wrapper(*a, _orig=orig, _name=name, **k):
            t0 = time.perf_counter()
            out = _orig(*a, **k)
            timers.add(_name, time.perf_counter() - t0)
            return out

        setattr(engine, name, wrapper)
        undo.append(lambda _n=name: engine.__dict__.pop(_n, None))

    orig_decode = engine.tokenizer.decode

    def decode(ids, **k):
        t0 = time.perf_counter()
        out = orig_decode(ids, **k)
        timers.add("detokenize", time.perf_counter() - t0, extra=len(ids))
        return out

    engine.tokenizer.decode = decode
    undo.append(lambda: setattr(engine.tokenizer, "decode", orig_decode))
    return undo


def consume(engine, prompt, tokens, timers=None):
    """Run a generation; returns the last chunk, the time to the first chunk, the total,
    and the timers snapshot taken at that first chunk (everything after it is decode)."""
    t0 = time.perf_counter()
    first_at = None
    first_stats = None
    last = {}
    for chunk in engine.generate_stream(prompt=prompt, max_new_tokens=tokens):
        if first_at is None:
            first_at = time.perf_counter() - t0
            if timers is not None:
                first_stats = timers.snapshot()
        last = chunk
    return last, first_at, time.perf_counter() - t0, first_stats


def print_table(stats, decode_steps, decode_wall):
    """Per-token attribution. The projection rows run inside forward, so they are
    shown as a breakdown of it and excluded from the accounted total."""
    per_token_wall = decode_wall / decode_steps * 1000
    inner = ("gemv_layers", "gemv_vocab_head")
    print(f"\n[bench] decode attribution: {per_token_wall:.1f} ms/token of wall time")
    print(f"  {'component':<28} {'ms/token':>9} {'calls/token':>12} {'share':>7}")
    accounted = 0.0
    proj_ms = 0.0
    for name, (sec, calls, _extra) in sorted(stats.items(), key=lambda kv: -kv[1][0]):
        ms = sec / decode_steps * 1000
        note = "  (inside forward)" if name in inner else ""
        print(f"  {name:<28} {ms:>9.2f} {calls / decode_steps:>12.1f} "
              f"{ms / per_token_wall * 100:>6.1f}%{note}")
        if name in inner:
            proj_ms += ms
        else:
            accounted += ms
        if name == "forward":
            forward_ms = ms
    if "forward" in stats:
        rest = forward_ms - proj_ms
        print(f"  {'  forward excl. projections':<28} {rest:>9.2f} {'':>12} "
              f"{rest / per_token_wall * 100:>6.1f}%  (attention, rope, norms, copies)")
    print(f"  {'unaccounted (loop, yield, io)':<28} {per_token_wall - accounted:>9.2f} "
          f"{'':>12} {(per_token_wall - accounted) / per_token_wall * 100:>6.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".trdc container or model directory")
    ap.add_argument("--prompt", default="Explain what a CPU cache is in one sentence.")
    ap.add_argument("--tokens", type=int, default=24, help="tokens to generate while profiling")
    ap.add_argument("--warmup", type=int, default=4, help="discarded tokens to warm caches first")
    ap.add_argument("--profile", action="store_true", help="also report cProfile tottime")
    args = ap.parse_args()

    engine = Spectra.serve(args.model)
    sig = inspect.signature(engine.generate_stream)
    sampling = {k: v.default for k, v in sig.parameters.items()
                if k in ("temperature", "top_p", "top_k", "repetition_penalty", "frequency_penalty")}
    print(f"[bench] sampling {sampling}")

    timers = Timers()
    undo = install_instrumentation(engine, timers)
    try:
        consume(engine, args.prompt, args.warmup)          # warm the weight caches
        timers.stats.clear()

        profiler = cProfile.Profile() if args.profile else None
        if profiler:
            profiler.enable()
        last, first_at, wall, first_stats = consume(engine, args.prompt, args.tokens, timers)
        if profiler:
            profiler.disable()

        # Everything the prefill step already paid for is excluded, so these are
        # per-decode-step numbers.
        stats = timers.since(first_stats)
    finally:
        for fn in undo:
            fn()

    generated = last.get("generated_count", args.tokens)
    decode_steps = max(1, generated - 1)
    decode_wall = wall - first_at
    print(f"\n[bench] prompt={len(args.prompt.split())} words | generated {generated} tokens")
    print(f"[bench] prefill+first token {first_at * 1000:.0f} ms | decode {decode_wall * 1000:.0f} ms "
          f"over {decode_steps} steps = {decode_wall / decode_steps * 1000:.1f} ms/token "
          f"({decode_steps / decode_wall:.2f} tok/s)")

    print_table(stats, decode_steps, decode_wall)

    det = stats.get("detokenize")
    if det:
        sec, calls, ids = det
        print(f"\n[bench] detokenize: {calls} calls, {ids} ids decoded total, {sec * 1000:.1f} ms "
              f"({sec / max(1, calls) * 1e3:.3f} ms/call, {ids / max(1, calls):.0f} ids/call average)")

    # Is the detokenize cost quadratic in generated length? Measure it directly.
    print("\n[bench] detokenizer scaling (one call decoding a prefix of k ids)")
    tokenizer = engine.tokenizer
    ids = list(range(100, 100 + 2048))
    print(f"  {'prefix k':>9} {'ms/call':>9} {'sum 1..k':>10}")
    for k in (8, 32, 128, 256, 512, 1024, 2048):
        reps = max(3, 2000 // k)
        t0 = time.perf_counter()
        for _ in range(reps):
            tokenizer.decode(ids[:k], skip_special_tokens=False)
        per_call = (time.perf_counter() - t0) / reps
        print(f"  {k:>9} {per_call * 1000:>9.4f} {per_call * (k + 1) / 2 * 1000:>9.1f}")

    if profiler:
        print("\n[bench] cProfile top by tottime")
        buf = pstats.Stats(profiler).sort_stats("tottime")
        buf.print_stats(14)


if __name__ == "__main__":
    main()
