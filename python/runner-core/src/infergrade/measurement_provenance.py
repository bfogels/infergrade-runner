"""Check for explicit contradictions in measurement provenance."""
from typing import Any

# Prompt-prefix reuse (cache_prompt, cached_tokens) does not reuse a reply.
_FLAGS = ("replay", "replayed", "simulated", "simulate", "simulation", "synthetic", "cached", "cache_hit", "response_cached")
_SOURCES = _FLAGS + ("estimated", "externally_reported")


def nonmeasurement(value: Any) -> bool:
    """Find conflicting labels, including those on a single request or attempt."""
    if isinstance(value, list):
        return any(map(nonmeasurement, value))
    if not isinstance(value, dict):
        return False
    return any((key in _FLAGS and item is not False)
               or (key in ("origin", "evidence_class") and item != "observed")
               or (key in ("source", "evidence_source", "evidence") and isinstance(item, str) and item.strip().lower() in _SOURCES)
               or nonmeasurement(item) for key, item in value.items())
