"""Persist and resolve paired local runner configuration."""

import contextlib
import hmac
import json
import os
from typing import Any, Dict, Iterator, Optional

from infergrade.process_locks import file_lock
from infergrade.utils import ensure_dir, env_value


def runner_config_dir() -> str:
    """Return the directory that stores local runner pairing state."""
    override = env_value("INFERGRADE_CONFIG_DIR")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    xdg = env_value("XDG_CONFIG_HOME")
    if xdg:
        return os.path.abspath(os.path.join(os.path.expanduser(xdg), "infergrade"))
    return os.path.abspath(os.path.expanduser("~/.config/infergrade"))


def runner_profile_path() -> str:
    """Return the local profile path used by the paired runner flow."""
    return os.path.join(runner_config_dir(), "runner_profile.json")


def load_runner_profile() -> Optional[Dict[str, Any]]:
    """Load the paired runner profile when present."""
    path = runner_profile_path()
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class TokenIdentity:
    """Which token a request was sent with, for an error to carry. It tells one token from another and never shows it."""

    __slots__ = ("_token",)

    def __init__(self, token: Optional[str]):
        self._token = str(token or "").strip().encode("utf-8")

    def __repr__(self) -> str:
        return "TokenIdentity(hidden)" if self._token else "TokenIdentity(none)"

    def __bool__(self) -> bool:
        return bool(self._token)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TokenIdentity) and hmac.compare_digest(self._token, other._token)

    __hash__ = None


@contextlib.contextmanager
def _changing_profile() -> Iterator[None]:
    """One program at a time saves a pairing or removes a rejected one."""
    with file_lock(runner_profile_path() + ".lock"):
        yield


def save_runner_profile(profile: Dict[str, Any]) -> str:
    """Persist the paired runner profile to disk with user-only permissions."""
    path = runner_profile_path()
    config_dir = os.path.dirname(path)
    if not os.path.exists(config_dir):
        os.makedirs(config_dir, mode=0o700, exist_ok=True)
    else:
        ensure_dir(config_dir)
    with _changing_profile():
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(profile, handle, indent=2, sort_keys=True)
            handle.write("\n")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path


def clear_runner_profile() -> bool:
    """Delete the paired runner profile when present."""
    path = runner_profile_path()
    if not os.path.exists(path):
        return False
    os.unlink(path)
    return True


def clear_rejected_pairing(rejected: TokenIdentity) -> bool:
    """Delete the saved pairing if its token is, at this moment, the one with this identity.

    A profile with another token, without one, or that cannot be read is not the pairing that was rejected, and stays.
    """
    if not rejected or not os.path.exists(runner_profile_path()):
        return False
    with _changing_profile():
        try:
            saved = load_runner_profile()
        except (OSError, ValueError):
            return False
        if not isinstance(saved, dict) or TokenIdentity(saved.get("access_token")) != rejected:
            return False
        return clear_runner_profile()


def resolve_runner_api_url(api_url: Optional[str] = None) -> Optional[str]:
    """Resolve the API URL from the explicit value or the paired runner profile."""
    if api_url:
        return str(api_url).strip()
    profile = load_runner_profile() or {}
    return str(profile.get("api_url") or "").strip() or None


def resolve_runner_api_token(api_token: Optional[str] = None) -> Optional[str]:
    """Resolve the Hub token from the explicit value, the environment or the paired runner profile, as every request does.

    The desktop app hands its own token over in the environment, beside a profile that can hold the command line's.
    """
    given = str(api_token or env_value("INFERGRADE_HUB_TOKEN") or env_value("INFERGRADE_API_TOKEN") or "").strip()
    if given:
        return given
    profile = load_runner_profile() or {}
    return str(profile.get("access_token") or "").strip() or None


def runner_api_credential_source(api_token: Optional[str] = None) -> str:
    """Describe which credential generic transport would use without exposing it."""
    if str(api_token or "").strip():
        return "explicit"
    if env_value("INFERGRADE_HUB_TOKEN"):
        return "hub_environment"
    if env_value("INFERGRADE_API_TOKEN"):
        return "legacy_api_environment"
    profile = load_runner_profile() or {}
    if str(profile.get("access_token") or "").strip():
        return "paired_runner_profile"
    return "none"


def preferred_local_execution_mode() -> str:
    """Return the clearest default local execution mode for this machine."""
    return "local_native"


def resolve_runner_execution_mode(execution_mode: Optional[str] = None) -> str:
    """Resolve the execution mode from an explicit value, saved profile, or local hardware."""
    if execution_mode:
        return str(execution_mode).strip()
    profile = load_runner_profile() or {}
    if profile.get("preferred_execution_mode"):
        return str(profile["preferred_execution_mode"]).strip()
    return preferred_local_execution_mode()


def resolve_runner_id(runner_id: Optional[str] = None) -> Optional[str]:
    """Resolve the durable runner identifier from an explicit value or the paired profile."""
    if runner_id:
        return str(runner_id).strip()
    profile = load_runner_profile() or {}
    saved = str(profile.get("runner_id") or "").strip()
    return saved or None


def resolve_runner_label(label: Optional[str] = None) -> Optional[str]:
    """Resolve the saved human runner label."""
    if label:
        return str(label).strip()
    profile = load_runner_profile() or {}
    return str(profile.get("runner_label") or profile.get("label") or "").strip() or None


def resolve_runner_kind(kind: Optional[str] = None) -> Optional[str]:
    """Resolve the saved runner identity kind."""
    if kind:
        return str(kind).strip()
    profile = load_runner_profile() or {}
    return str(profile.get("runner_kind") or "").strip() or None
