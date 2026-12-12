"""Opt-in, line-delimited worker events read by the Rust Desktop listener."""

import json
import os
import re
from typing import Any, Callable, Optional

DESKTOP_EVENT_ENV = "INFERGRADE_DESKTOP_EVENTS"
DESKTOP_EVENT_PREFIX = "INFERGRADE_DESKTOP_EVENT "
_DESKTOP_EVENT_SENSITIVE_KEY_MARKERS = (
    "access_token",
    "api_token",
    "authorization",
    "bearer",
    "credential",
    "pair_code",
    "pairing_code",
    "password",
    "secret",
    "signed_url",
    "token",
)
_DESKTOP_EVENT_SECRET_PATTERNS = (
    (re.compile(r"\bqbhr_[^\s\"']+", re.IGNORECASE), "qbhr_[redacted]"),
    (re.compile(r"\bigrt_[^\s\"']+", re.IGNORECASE), "igrt_[redacted]"),
    (re.compile(r"\bigrp_[^\s\"']+", re.IGNORECASE), "igrp_[redacted]"),
    (re.compile(r"\bIGRP-[A-Za-z0-9-]+"), "IGRP-[redacted]"),
    (re.compile(r"\bBearer\s+[^\s\"']+", re.IGNORECASE), "Bearer [redacted]"),
    (re.compile(r"([?&](?:token|signature|signed|x-amz-signature|x-goog-signature)=)[^&\s\"']+", re.IGNORECASE), r"\1[redacted]"),
)


def _desktop_event_key_is_sensitive(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    if normalized.endswith("_present"):
        return False
    return any(marker in normalized for marker in _DESKTOP_EVENT_SENSITIVE_KEY_MARKERS)


def redact_desktop_event_text(value: str) -> str:
    """Remove credentials from both structured events and listener errors."""
    redacted = value
    for pattern, replacement in _DESKTOP_EVENT_SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _redact_desktop_event_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _desktop_event_key_is_sensitive(str(key)) else _redact_desktop_event_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_desktop_event_payload(item) for item in value]
    if isinstance(value, str):
        return redact_desktop_event_text(value)
    return value


def emit_desktop_event(emit_progress: Optional[Callable[[str], None]], event_type: str, **payload: Any) -> None:
    """Emit structured Desktop Runner progress only when the desktop app asked for it."""
    if not emit_progress or os.environ.get(DESKTOP_EVENT_ENV) != "1":
        return
    safe_payload = {"type": event_type}
    safe_payload.update(
        {
            key: _redact_desktop_event_payload(value)
            for key, value in payload.items()
            if value is not None
        }
    )
    emit_progress(DESKTOP_EVENT_PREFIX + json.dumps(safe_payload, sort_keys=True))
