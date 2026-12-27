"""Check for explicit contradictions in measurement provenance."""
from typing import Any

# Prompt-prefix reuse (cache_prompt, cached_tokens) does not reuse a reply.
_FLAGS = ("replay", "replayed", "simulated", "simulate", "simulation", "synthetic",
          "cached", "cache_hit", "response_cached", "cached_response", "estimated", "externally_reported")


def nonmeasurement(value: Any) -> bool:
    """Find conflicting labels, including those on a single request or attempt."""
    if isinstance(value, list):
        return any(map(nonmeasurement, value))
    if not isinstance(value, dict):
        return False
    for key, item in value.items():
        name = key.strip().lower() if isinstance(key, str) else key
        if name in _FLAGS and item is not False:
            return True
        if name in ("origin", "evidence_class") and item != "observed":
            return True
        if name in ("source", "evidence_source", "evidence") and isinstance(item, str) and item.strip().lower() in _FLAGS:
            return True
        if nonmeasurement(item):
            return True
    return False
