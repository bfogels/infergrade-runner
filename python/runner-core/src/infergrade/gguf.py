"""Small bounded GGUF metadata helpers shared by resolution and execution."""

import os
import re
import struct
from typing import Any, Optional


def _read_exact(handle, length: int) -> bytes:
    payload = handle.read(length)
    if len(payload) != length:
        raise ValueError("Unexpected end of GGUF metadata.")
    return payload


def _read_u32(handle) -> int:
    return struct.unpack("<I", _read_exact(handle, 4))[0]


def _read_u64(handle) -> int:
    return struct.unpack("<Q", _read_exact(handle, 8))[0]


def _read_string(handle) -> str:
    length = _read_u64(handle)
    if length > 1024 * 1024:
        raise ValueError("GGUF metadata string is unexpectedly large.")
    return _read_exact(handle, length).decode("utf-8", errors="replace")


def _skip_value(handle, value_type: int) -> None:
    fixed_width = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if value_type in fixed_width:
        _read_exact(handle, fixed_width[value_type])
        return
    if value_type == 8:
        _read_string(handle)
        return
    if value_type == 9:
        item_type = _read_u32(handle)
        count = _read_u64(handle)
        if count > 100000:
            raise ValueError("GGUF metadata array is unexpectedly large.")
        for _ in range(count):
            _skip_value(handle, item_type)
        return
    raise ValueError("Unsupported GGUF metadata value type: %s" % value_type)


def normalize_architecture(value: str) -> str:
    return str(value or "").strip().lower().replace("-", "").replace("_", "")


def read_gguf_architecture_stream(handle) -> Optional[str]:
    """Read bounded metadata from an already verified regular-file handle."""
    try:
        if _read_exact(handle, 4) != b"GGUF":
            return None
        _read_u32(handle)
        _read_u64(handle)
        metadata_count = _read_u64(handle)
        if metadata_count > 100000:
            return None
        for _ in range(metadata_count):
            key = _read_string(handle)
            value_type = _read_u32(handle)
            if key == "general.architecture" and value_type == 8:
                return normalize_architecture(_read_string(handle))
            _skip_value(handle, value_type)
    except (OSError, struct.error, UnicodeDecodeError, ValueError):
        return None
    return None


def read_gguf_architecture(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            return read_gguf_architecture_stream(handle)
    except OSError:
        return None


SAMPLING_PREFIX = "general.sampling."
_MOST_KEYS, _MOST_KEY_BYTES, _MOST_ITEMS = 10000, 1024, 4000000
_SAMPLING_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf_sampling(path: str) -> Optional[dict]:
    """The `general.sampling.*` keys of a GGUF file's header with their values as the file holds them, or None where it has none.

    Every key is read, since a setting can stand anywhere among them. Raises ValueError or OSError for a header that cannot be read to its end: such a file never
    counts as one that names no settings. A value that is no number is given as a text, which is no setting either."""
    size = os.path.getsize(path)
    found = {}
    with open(path, "rb") as handle:
        def skip(length: int) -> None:
            if handle.tell() + length > size:
                raise ValueError("Unexpected end of GGUF metadata.")
            handle.seek(length, os.SEEK_CUR)

        def number(kind: int) -> Any:
            layout = _SAMPLING_FORMATS[kind]
            return struct.unpack(layout, _read_exact(handle, struct.calcsize(layout)))[0]

        if _read_exact(handle, 4) != b"GGUF" or _read_u32(handle) not in (2, 3):
            raise ValueError("Not a GGUF file of a known version.")
        _read_u64(handle)
        count, seen = _read_u64(handle), set()
        if count > _MOST_KEYS:
            raise ValueError("GGUF metadata has too many keys.")
        for _ in range(count):
            length = _read_u64(handle)
            if length > _MOST_KEY_BYTES:
                raise ValueError("A GGUF metadata key is unexpectedly long.")
            raw = _read_exact(handle, length)
            if raw in seen:
                raise ValueError("A GGUF metadata key stands twice.")
            seen.add(raw)
            key, kind, value = raw.decode("utf-8", errors="replace"), _read_u32(handle), None
            if kind == 8:
                skip(_read_u64(handle))
                value = "a text"
            elif kind == 9:
                item, items = _read_u32(handle), _read_u64(handle)
                if items > _MOST_ITEMS or item != 8 and item not in _SAMPLING_FORMATS:
                    raise ValueError("A GGUF metadata array is unexpectedly large or of an unknown kind.")
                if item == 8:
                    for _item in range(items):
                        skip(_read_u64(handle))
                else:
                    skip(struct.calcsize(_SAMPLING_FORMATS[item]) * items)
                value = "a list"
            elif kind in _SAMPLING_FORMATS:
                value = number(kind)
            else:
                raise ValueError("Unsupported GGUF metadata value type: %s" % kind)
            if key.startswith(SAMPLING_PREFIX):
                found[key] = value
    return found or None


def infer_llama_cpp_architecture(request: Any) -> Optional[str]:
    hints = dict(getattr(request, "ontology_hints", {}) or {})
    explicit = (
        hints.get("architecture")
        or hints.get("model_architecture")
        or hints.get("gguf_architecture")
        or hints.get("llama_cpp_architecture")
    )
    if explicit:
        return normalize_architecture(str(explicit))
    artifact = getattr(request, "quant_artifact_resolved_path", None) or getattr(request, "quant_artifact", None)
    if artifact and os.path.isfile(artifact) and str(artifact).lower().endswith(".gguf"):
        architecture = read_gguf_architecture(artifact)
        if architecture:
            return architecture
    candidates = [
        getattr(request, "model", None),
        hints.get("family_name"),
        getattr(request, "quant_artifact_filename", None),
        getattr(request, "quant_artifact", None),
    ]
    for candidate in candidates:
        normalized = re.sub(r"[^a-z0-9]+", "", str(candidate or "").lower())
        for marker in ("dspark", "qwen35", "qwen3", "gemma4", "gemma3", "gemma2"):
            if marker in normalized:
                return marker
    return None
