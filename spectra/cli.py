import io
import sys
import socket
import argparse
import threading
import webbrowser
from pathlib import Path
from typing import List, Optional

from spectra.hardware import HardwareInspector
from spectra.compressor import SpectraCompressor
from spectra.orchestrator import Spectra

def _configure_stdio():
    """Keep model output printable on Windows, console or redirect.

    A piped stdout inherits the locale codec (cp1252), which cannot encode most model
    output, so a finished generation must not die on the print. UTF-8 is the right
    codec for a pipe, and for the console stream of PEP 528, whose bytes go through
    WriteConsoleW and render whatever the code page holds. A byte stream that reaches
    the console through the file API instead is decoded with the console code page,
    so it keeps that codec and only the error handler is relaxed -- forcing UTF-8
    there sends bytes the console reads at cp1252, which turns every non-ASCII
    character into mojibake. Where reconfigure refuses, the buffer is wrapped.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        # The one case where the console, not the stream, decides what the bytes mean.
        console_bytes = (encoding not in ("", "utf8", "utf8mb4")
                         and getattr(stream, "isatty", lambda: False)())
        try:
            if console_bytes:
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
            continue
        except (AttributeError, OSError, ValueError):
            pass
        if getattr(stream, "buffer", None) is None or not hasattr(stream, "detach"):
            continue
        try:
            # detach first: the replaced wrapper would otherwise close the buffer it now
            # shares with the new one as soon as it is collected.
            buffer = stream.detach()
            wrapped = io.TextIOWrapper(buffer, encoding="utf-8", errors="replace",
                                       line_buffering=True, write_through=True)
        except (AttributeError, OSError, ValueError):
            continue
        if stream is sys.stdout:
            sys.stdout = wrapped
        elif stream is sys.stderr:
            sys.stderr = wrapped

def _console_text(text: str) -> str:
    """Return text that the current stdout codec is guaranteed to accept.

    Byte-level token decoding can leave lone surrogates behind, and a
    redirected Windows console is cp1252, so a plain write still raises
    UnicodeEncodeError even after _configure_stdio(). Such characters are
    written as replacement characters instead of ending the run.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        text.encode(encoding)
        return text
    except UnicodeEncodeError:
        return text.encode(encoding, "replace").decode(encoding, "replace")

def _emit(text: str = "", end: str = "\n"):
    """Write user- or model-facing text to stdout without ever raising on it."""
    sys.stdout.write(_console_text(text) + end)
    sys.stdout.flush()

def find_available_port(default_port: int = 7860, max_tries: int = 20) -> int:
    for p in range(default_port, default_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', p)) != 0:
                return p
    return default_port

def launch_ui_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    model: Optional[str] = None,
    no_browser: bool = False,
    api_key: Optional[str] = None,
    trust_remote_code: bool = False,
    model_roots: Optional[List[str]] = None
):
    import os
    import uvicorn
    import spectra.server as server_mod
    from spectra.server import app, discover_models, api_engine_load, LoadModelRequest

    if model_roots:
        extra = os.pathsep.join(str(Path(p).expanduser()) for p in model_roots)
        existing = os.environ.get("SPECTRA_MODEL_ROOTS", "")
        os.environ["SPECTRA_MODEL_ROOTS"] = os.pathsep.join(x for x in (existing, extra) if x)
    if api_key:
        os.environ["SPECTRA_API_KEY"] = api_key
        server_mod.API_KEY = api_key
    if trust_remote_code:
        os.environ["SPECTRA_TRUST_REMOTE_CODE"] = "1"

    if host in ("0.0.0.0", "::") and not os.environ.get("SPECTRA_API_KEY"):
        print("\n" + "!" * 70)
        print("  [SECURITY NOTICE] Binding to 0.0.0.0 without SPECTRA_API_KEY set.")
        print("  All model management and inference endpoints are open to network access.")
        print("  For production or exposed deployments, configure --api-key or SPECTRA_API_KEY.")
        print("!" * 70 + "\n")

    chosen_port = find_available_port(port)

    # 1. Hardware probe
    profile = HardwareInspector.probe()

    # 2. Discover local models
    models_data = discover_models()
    comp_count = len(models_data.get("compressed_models", []))
    raw_count = len(models_data.get("raw_models", []))

    print("\n" + "=" * 70)
    print("  SPECTRA: Universal Model Compression & GPU Serving Engine")
    print("=" * 70)
    print(f"  Target Device : {profile.device_name} ({profile.total_vram_mb:.0f} MB VRAM)")
    print(f"  Web Dashboard : http://{host}:{chosen_port}")
    gguf_count = len(models_data.get("gguf_models", []))
    print(f"  Local Models  : {comp_count} ready-to-run compressed, {raw_count} raw checkpoints, {gguf_count} GGUF files (list only)")
    if os.environ.get("SPECTRA_API_KEY"):
        print("  Authentication: Active (API key required for /api/ endpoints)")
    print("=" * 70 + "\n")

    # If model specified, auto-load
    if model:
        m_path = Path(model).resolve()
        if m_path.is_dir() and (m_path / "model.trdc").exists():
            m_path = m_path / "model.trdc"
        print(f"[SPECTRA] Pre-loading model: {m_path.name}...")
        try:
            api_engine_load(LoadModelRequest(trdc_path=str(m_path), trust_remote_code=trust_remote_code))
            print(f"[SPECTRA] Model successfully mounted.")
        except Exception as e:
            print(f"[SPECTRA] Notice: Could not pre-load model: {e}")

    # Open the dashboard once the server has bound its port
    if not no_browser:
        opener = threading.Timer(1.2, webbrowser.open, args=(f"http://{host}:{chosen_port}",))
        opener.daemon = True
        opener.start()

    # Run FastAPI via Uvicorn
    uvicorn.run("spectra.server:app", host=host, port=chosen_port, log_level="info")

def main():
    _configure_stdio()
    parser = argparse.ArgumentParser(
        prog="spectra",
        description="SPECTRA: Model Compression & GPU Serving Engine"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: ui (default)
    parser_ui = subparsers.add_parser("ui", aliases=["serve", "web"], help="Launch localhost Web UI dashboard")
    parser_ui.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser_ui.add_argument("--port", type=int, default=7860, help="Port to listen on (default: 7860)")
    parser_ui.add_argument("--model", type=str, default=None, help="Auto-load model container or folder on launch")
    parser_ui.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser_ui.add_argument("--api-key", type=str, default=None, help="Optional API key for endpoint authentication")
    parser_ui.add_argument("--model-root", action="append", default=[], metavar="PATH", help="Extra folder to scan for models, e.g. your llama.cpp models (repeatable; persistent alternative: ~/.spectra/config.json)")
    parser_ui.add_argument("--trust-remote-code", action="store_true", help="Allow custom modeling code execution from model repos")

    # Command: status
    parser_status = subparsers.add_parser("status", help="Probe and display hardware telemetry card")

    # Command: compress
    parser_comp = subparsers.add_parser("compress", help="Compress a HuggingFace model into .trdc container")
    parser_comp.add_argument("--model", type=str, required=True, help="Path or HuggingFace ID of model")
    parser_comp.add_argument("--output", type=str, default=None, help="Output .trdc container path")
    parser_comp.add_argument("--group-size", type=int, default=32, choices=[32], help="Microscaling group size (SPECTRA requires 32)")
    parser_comp.add_argument("--outliers", type=float, default=0.01, help="Base outlier ratio (default: 0.01 = 1%%)")
    parser_comp.add_argument("--trust-remote-code", action="store_true", help="Allow custom modeling code execution from model repos")

    # Command: run
    parser_run = subparsers.add_parser("run", help="Serve a model and stream generated text")
    parser_run.add_argument("--model", type=str, required=True, help="Path to .trdc container or model directory")
    parser_run.add_argument("--prompt", type=str, default="Solve 3x + 15 = 42 step-by-step.", help="Input prompt")
    parser_run.add_argument("--max-tokens", type=int, default=1024, help="Max tokens to generate (default: 1024)")
    parser_run.add_argument("--batch-test", action="store_true", help="Also run batched throughput benchmark (B=2, B=4)")
    parser_run.add_argument("--trust-remote-code", action="store_true", help="Allow custom modeling code execution from model repos")

    # If no arguments provided, or if flags passed without a subcommand (e.g. spectra --port 7860)
    if len(sys.argv) == 1:
        launch_ui_server()
        return
    elif len(sys.argv) > 1 and sys.argv[1].startswith("-") and sys.argv[1] not in ["-h", "--help"]:
        sys.argv.insert(1, "ui")

    args = parser.parse_args()

    if args.command in ["ui", "serve", "web"]:
        launch_ui_server(
            host=args.host,
            port=args.port,
            model=args.model,
            no_browser=args.no_browser,
            api_key=getattr(args, "api_key", None),
            model_roots=getattr(args, "model_root", []) or None,
            trust_remote_code=getattr(args, "trust_remote_code", False)
        )

    elif args.command == "status":
        profile = HardwareInspector.probe()
        print(profile.summary_card())

    elif args.command == "compress":
        Spectra.compress(
            model_id_or_path=args.model,
            output_container=args.output,
            group_size=args.group_size,
            outlier_ratio=args.outliers,
            trust_remote_code=getattr(args, "trust_remote_code", False)
        )

    elif args.command == "run":
        engine = Spectra.serve(args.model, trust_remote_code=getattr(args, "trust_remote_code", False))

        _emit(f"\n[Prompt]: {args.prompt}")
        _emit("\n" + "=" * 80)
        _emit("SPECTRA GENERATED RESPONSE:")
        _emit("=" * 80)

        # Stream as tokens are produced: prefill and the first decode step take
        # seconds on CPU, and a silent terminal is indistinguishable from a hang.
        # The engine applies the chat template itself, so the prompt goes in raw.
        prompt_tokens = 0
        last = {}
        for chunk in engine.generate_stream(prompt=args.prompt, max_new_tokens=args.max_tokens):
            prompt_tokens = chunk.get("prompt_tokens", prompt_tokens)
            text = chunk.get("token")
            if text:
                _emit(text, end="")
            last = chunk

        # A first-token EOS returns before the stream's telemetry chunk, so the
        # last chunk received is the only reliable source for these numbers.
        _emit("\n" + "=" * 80)
        _emit(
            f"Prompt: {prompt_tokens} tokens | Generated: {last.get('generated_count', 0)} tokens | "
            f"Decode Speed: {last.get('final_decode_tok_per_sec', 0.0):.2f} tok/s "
            f"({last.get('step_latency_ms', 0.0):.2f} ms/tok) | "
            f"Peak VRAM: {last.get('peak_vram_mb', 0.0):.1f} MB [{engine.plan.mode}]"
        )

        if args.batch_test:
            print("\n[Running Batched Throughput Benchmark (B=2, B=4)]...")
            prompts_b2 = [args.prompt, "Explain the core concept of quantum superposition in one sentence."]
            b2 = engine.generate_batch(prompts_b2, max_new_tokens=32)
            print(f"B=2 Aggregate Throughput: {b2['aggregate_tok_per_sec']:.2f} tok/s | Latency: {b2['step_latency_ms']:.2f} ms")

            prompts_b4 = prompts_b2 + ["Solve for x: x^2 = 64.", "Describe why GPU register memory is faster than global VRAM."]
            b4 = engine.generate_batch(prompts_b4, max_new_tokens=32)
            print(f"B=4 Aggregate Throughput: {b4['aggregate_tok_per_sec']:.2f} tok/s | Latency: {b4['step_latency_ms']:.2f} ms")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
