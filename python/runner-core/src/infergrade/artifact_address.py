"""What may be shown, kept and sent of the address of a model file.

An http(s) address can carry a key: in its query, as a signed link does, or as a password. The address is for the
download alone. Everything else sees its scheme, host and path.
"""
import http.client
import re
from typing import Any
from urllib import parse


def is_web_address(address: Any) -> bool:
    return isinstance(address, str) and re.match(r"(?i)https?://", address.strip()) is not None


def _usable(address: str) -> bool:
    try:
        parts = parse.urlsplit(address)
        return bool(parts.hostname) and (parts.port or True) and not any(ord(mark) <= 32 or ord(mark) == 127 for mark in address)
    except ValueError:
        return False


def without_secrets(address: Any) -> Any:
    """A web address without user name, password, query and fragment. Any other reference stays as it is."""
    if not is_web_address(address):
        return address
    if not _usable(address):
        return "%s://withheld" % address.strip().split(":", 1)[0].lower()  # what part of it is a secret cannot be told
    parts = parse.urlsplit(address)
    return parse.urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def require_fetchable(address: str) -> None:
    """Refuse a web address that Runner cannot fetch from, or that has a password in it. The refusal does not repeat it."""
    if not is_web_address(address):
        return
    if not _usable(address):
        raise ValueError("The model file's address is none that a file can be fetched from.")
    if "@" in parse.urlsplit(address).netloc:
        raise ValueError("The model file's address has a user name or a password in it, and Runner fetches with neither. "
                         "Take it out, or fetch the file yourself and name its path.")


def download_address(request: Any) -> Any:
    """The whole address of a request's model file, for the download and for nothing else."""
    whole = getattr(request, "quant_artifact_address", None)
    return whole if whole and without_secrets(whole) == request.quant_artifact else request.quant_artifact


def error_text(error: Any) -> str:
    """What an error says, with every web address in it cut to what may be shown. It can quote one a server redirected to."""
    if isinstance(error, http.client.InvalidURL):
        return "The model file's address, or one that it leads to, is none that a file can be fetched from."
    return re.sub(r"(?i)https?://\S*", lambda found: without_secrets(found.group()), str(error))
