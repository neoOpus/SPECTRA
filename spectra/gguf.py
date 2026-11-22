"""Read-only inspection of GGUF files (llama.cpp containers).

SPECTRA has no GGUF import path: its kernels read the .trdc packed layout, while
GGUF stores llama.cpp tensor names and K-quant blocks (Q4_K, Q6_K, ...) that
would each need a dequantizer plus a llama.cpp -> HuggingFace name map. So this
module deliberately stops at the header and lists what a file is -- architecture,
context length, layer count, quantization -- without touching a single tensor.
"""

from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional

GGUF_MAGIC = b"GGUF"
_HEADER_KV_LIMIT = 48        # general.* and <arch>.* metadata are written first
_MAX_FILES = 200
_MAX_DEPTH = 3
_SKIP_DIRS = {"node_modules", "__pycache__", ".git", ".venv", "venv", "blobs"}

_FIXED_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_TYPE_STRING = 8
_TYPE_ARRAY = 9

# llama.cpp llama_ftype values; only the common ones are named.
QUANT_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "IQ3_XXS", 22: "IQ1_S", 23: "IQ4_NL", 24: "IQ3_S",
    25: "IQ2_S", 26: "IQ4_XS", 27: "IQ1_M",
}

_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(r"(?:^|[-_. ])((?:IQ|Q)\d[_A-Z0-9]*|BF16|F16|F32)(?=$|[-_. ])", re.IGNORECASE)


def _quant_from_name(name: str) -> str:
    """Fallback for files that omit general.file_type (some projecting/tool GGUFs do)."""
    match = _QUANT_RE.search(Path(name).stem)
    return match.group(1).upper() if match else "Unknown"


def _read_exact(fp, size: int) -> bytes:
    data = fp.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return data


def _read_u64(fp) -> int:
    return struct.unpack("<Q", _read_exact(fp, 8))[0]


def _skip_value(fp, vtype: int) -> None:
    """Advance past a metadata value without materialising it (token arrays are huge)."""
    if vtype in _FIXED_SIZES:
        fp.seek(_FIXED_SIZES[vtype], os.SEEK_CUR)
    elif vtype == _TYPE_STRING:
        fp.seek(_read_u64(fp), os.SEEK_CUR)
    elif vtype == _TYPE_ARRAY:
        element, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if element in _FIXED_SIZES:
            fp.seek(_FIXED_SIZES[element] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(fp, element)
    else:
        raise ValueError(f"unknown GGUF value type {vtype}")


def read_metadata(path: Path) -> Optional[Dict[str, object]]:
    """Header metadata of a GGUF file, or None when it is not a readable GGUF."""
    try:
        with open(path, "rb") as fp:
            if fp.read(4) != GGUF_MAGIC:
                return None
            version = struct.unpack("<I", _read_exact(fp, 4))[0]
            if version == 1:
                tensor_count, kv_count = struct.unpack("<II", _read_exact(fp, 8))
            elif version in (2, 3):
                tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fp, 16))
            else:
                return None

            meta: Dict[str, object] = {}
            for _ in range(min(kv_count, _HEADER_KV_LIMIT)):
                key = _read_exact(fp, _read_u64(fp)).decode("utf-8", "replace")
                vtype = struct.unpack("<I", _read_exact(fp, 4))[0]
                if vtype == _TYPE_STRING:
                    value: object = _read_exact(fp, _read_u64(fp)).decode("utf-8", "replace")
                elif vtype in _SCALAR_FMT:
                    value = struct.unpack(_SCALAR_FMT[vtype], _read_exact(fp, struct.calcsize(_SCALAR_FMT[vtype])))[0]
                else:
                    _skip_value(fp, vtype)
                    value = None
                meta[key] = value

            meta["_version"] = version
            meta["_tensor_count"] = tensor_count
            return meta
    except (OSError, ValueError, struct.error):
        return None


def _shard_size(path: Path) -> tuple:
    """(shard count, total bytes). A split model reports every present shard, not one sixth."""
    match = _SHARD_RE.match(path.name)
    try:
        if match:
            total = int(match.group("total"))
            siblings = [path.with_name(f"{match.group('stem')}-{i:05d}-of-{total:05d}.gguf")
                        for i in range(1, total + 1)]
            present = [p for p in siblings if p.exists()]
            if present:
                return len(present), sum(p.stat().st_size for p in present)
        return 1, path.stat().st_size
    except OSError:
        return 1, 0


def describe(path: Path) -> Optional[Dict[str, object]]:
    """Discovery entry data for one GGUF file, or None if it is not a valid GGUF."""
    path = Path(path)
    meta = read_metadata(path)
    if meta is None:
        return None
    arch = str(meta.get("general.architecture") or "")
    context = meta.get(f"{arch}.context_length") if arch else None
    layers = meta.get(f"{arch}.block_count") if arch else None
    ftype = meta.get("general.file_type")
    shards, size_bytes = _shard_size(path)
    quant = QUANT_NAMES.get(ftype) if isinstance(ftype, int) else None
    return {
        "name": str(meta.get("general.name") or path.stem),
        # Keep the path discovery found: HF cache snapshots are symlinks, and resolving
        # them would show an extensionless sha256 blob instead of the model file.
        "path": os.path.abspath(path),
        "resolved": str(path.resolve()),
        "size_bytes": size_bytes,
        "architecture": arch.upper() if arch else "Unknown",
        "context_length": int(context) if isinstance(context, (int, float)) else None,
        "block_count": int(layers) if isinstance(layers, (int, float)) else None,
        "quant": quant or _quant_from_name(path.name),
        "shards": shards,
        "version": meta.get("_version"),
    }


def find_files(root: Path, max_depth: int = _MAX_DEPTH, limit: int = _MAX_FILES) -> List[Path]:
    """GGUF files under root, first shard only, bounded in depth and count."""
    root = Path(root)
    if not root.is_dir():
        return []
    found: List[Path] = []
    stack = [(root, 0)]
    while stack and len(found) < limit:
        directory, depth = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if len(found) >= limit:
                break
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth < max_depth and entry.name.lower() not in _SKIP_DIRS and not entry.name.startswith("."):
                        stack.append((Path(entry.path), depth + 1))
                elif entry.name.lower().endswith(".gguf"):
                    match = _SHARD_RE.match(entry.name)
                    if match and match.group("idx") != "00001":
                        continue
                    found.append(Path(entry.path))
            except OSError:
                continue
    return found
