"""Model search roots, configured instead of hardcoded.

Discovery still probes a built-in list of common locations, but anything else
comes from here:

    ~/.spectra/config.json    {"model_roots": ["D:/models", "C:/tools/llama.cpp/models"]}
    SPECTRA_MODEL_ROOTS       os.pathsep-separated paths, or --model-root PATH
    SPECTRA_CONFIG            optional alternative config file location

Roots are expanded and returned as-is; discovery drops the ones that do not
exist, so a stale entry only costs a stat call.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, List

CONFIG_ENV = "SPECTRA_CONFIG"
ROOTS_ENV = "SPECTRA_MODEL_ROOTS"


def config_path() -> Path:
    override = os.environ.get(CONFIG_ENV, "").strip()
    return Path(override).expanduser() if override else Path.home() / ".spectra" / "config.json"


def load_config() -> dict:
    """Read the config file; a missing or malformed file means defaults."""
    try:
        with open(config_path(), "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _expand(raw: Iterable[str]) -> List[Path]:
    roots: List[Path] = []
    for item in raw:
        text = str(item).strip()
        if not text:
            continue
        path = Path(text).expanduser()
        if path not in roots:
            roots.append(path)
    return roots


def configured_roots() -> List[Path]:
    """Roots from the config file plus SPECTRA_MODEL_ROOTS, deduplicated."""
    roots = load_config().get("model_roots", [])
    candidates = [r for r in roots if isinstance(r, str)] if isinstance(roots, list) else []
    candidates += [p for p in os.environ.get(ROOTS_ENV, "").split(os.pathsep) if p.strip()]
    return _expand(candidates)
