"""What may be shown, kept and sent of the address of a model file.

An address can carry a key: in its query, as a signed link does, or as a password. The address is for the download
alone. Everything else sees its scheme, host and path. This holds for every scheme (`https://`, `http://`, `hf://`,
`file://`, and any that Runner does not know). A local path without a scheme is no address and stays as it is.
"""
import http.client
import re
from typing import Any, Iterable, List, Optional
from urllib import parse

_ADDRESS = re.compile(r"(?i)\s*([a-z][a-z0-9+.-]*)://(.*)", re.S)
_IN_TEXT = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://\S+")
WITHHELD = "withheld"


def _parts(address: Any) -> Optional[tuple]:
    """(scheme, host with any user info, the rest up to the first ? or #, what stands behind it). None for a local path."""
    found = _ADDRESS.fullmatch(address) if isinstance(address, str) else None
    if not found:
        return None
    before = re.split(r"[?#]", found.group(2), maxsplit=1)[0]
    host, slash, path = before.partition("/")
    if found.group(1).lower() == "hf" and not host:  # `hf:///owner/repo/file` is read as `hf://owner/repo/file`
        host, slash, path = path.lstrip("/").partition("/")
    return found.group(1).lower(), host, slash + path, found.group(2)[len(before):]


def _usable(address: str) -> bool:
    scheme, host, path, _ = _parts(address)
    if any(ord(mark) < 32 or ord(mark) == 127 for mark in address):
        return False
    owner = host.rsplit("@", 1)[-1]
    if scheme == "file":
        return True
    if scheme == "hf":  # an owner, no server: it has no port
        return bool(owner) and ":" not in owner
    try:
        named = parse.urlsplit("//" + owner)
        return bool(named.hostname) and (named.port or True) and not (scheme in ("http", "https") and " " in address)
    except ValueError:
        return False


def is_plain(address: Any) -> bool:
    """Whether a reference to a model has no user info, no query and no fragment. `hf://owner/repo@revision/file` has none: only
    what stands before an @ in the first part, where the owner or the host is, is user info. A local path is always plain."""
    parts = _parts(address)
    return parts is None or not parts[3] and "@" not in parts[1] and _usable(address)


def shown_address(address: Any) -> Any:
    """An address without user name, password, query and fragment. A plain one, and a local path, stay as they are."""
    if is_plain(address):
        return address
    scheme, host, path, _ = _parts(address)
    if not _usable(address):
        return "%s://%s" % (scheme, WITHHELD)  # what part of it is a secret cannot be told
    return "%s://%s%s" % (scheme, host.rsplit("@", 1)[-1], path)


def secrets_in(address: Any) -> List[str]:
    """What an address holds beside scheme, host and path."""
    if is_plain(address):
        return []
    _, host, _, behind = _parts(address)
    return [found for found in (host.rpartition("@")[0], behind) if found]


def credentials_in(address: Any) -> List[str]:
    """What must not be in a message about this address: its secrets whole, and each value and password alone."""
    found = secrets_in(address)
    words = [word.split("=", 1)[-1] if secret[0] in "?#" else word for secret in found for word in re.split(r"[?#&]" if secret[0] in "?#" else ":", secret)]
    return found + words + [parse.unquote_plus(word) for word in words]


def require_fetchable(address: Any) -> None:
    """Refuse an address that Runner cannot fetch from. The refusal does not repeat it. A web address may have a query: signed links do."""
    parts = _parts(address)
    if is_plain(address):
        return
    if not _usable(address):
        raise ValueError("The model file's address is none that a file can be fetched from.")
    if "@" in parts[1]:
        raise ValueError("The model file's address has a user name or a password in it, and Runner fetches with neither. "
                         "Take it out, or fetch the file yourself and name its path.")
    if parts[0] not in ("http", "https"):
        raise ValueError("The model file's %s:// reference has a ? or a # in it. It takes neither: name the file by its path alone, "
                         "and its revision in the field for it." % parts[0])


def download_address(request: Any) -> Any:
    """The whole address of a request's model file, for the download and for nothing else."""
    whole = getattr(request, "quant_artifact_address", None)
    return whole if whole and shown_address(whole) == request.quant_artifact else request.quant_artifact


def error_text(error: Any) -> str:
    """What an error says, with every address in it cut to what may be shown. It can quote one a server redirected to."""
    if isinstance(error, http.client.InvalidURL):
        return "The model file's address, or one that it leads to, is none that a file can be fetched from."
    return _IN_TEXT.sub(lambda found: shown_address(found.group()) if re.search(r"[?#@]", found.group()) else found.group(), str(error))


def cleaned(value: Any, secrets: Iterable[str] = ()) -> Any:
    """A message, or a record of messages, without the address parts and without these credentials."""
    if isinstance(value, dict):
        return {key: cleaned(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [cleaned(item, secrets) for item in value]
    if not isinstance(value, str):
        return value
    said = error_text(value)
    for secret in sorted({secret for secret in secrets if isinstance(secret, str) and len(secret) >= 8}, key=len, reverse=True):
        said = said.replace(secret, "[%s]" % WITHHELD)
    return said


def clean_error(error: Optional[BaseException], secrets: Iterable[str]) -> None:
    """Take addresses and these credentials out of an error before it is raised onward. It stays the same error of the same type, with its codes, so whoever handles it does as before.
    What it was raised from is cleaned too, because a traceback shows that."""
    secrets, seen, waiting = list(secrets), set(), [error]
    while waiting:
        one = waiting.pop()
        if not isinstance(one, BaseException) or id(one) in seen:
            continue
        seen.add(id(one))
        args = (error_text(one),) if isinstance(one, http.client.InvalidURL) else tuple(cleaned(part, secrets) if isinstance(part, (str, dict, list, tuple)) else part for part in one.args)
        if args != one.args:
            one.args = args
        waiting += [part for part in one.args if isinstance(part, BaseException)]
        for name in ("strerror", "filename", "filename2", "reason", "msg", "url"):  # what an OSError, a URLError and an HTTPError print beside their args
            try:
                held = getattr(one, name, None)
                if isinstance(held, BaseException):
                    waiting.append(held)
                elif isinstance(held, str) and cleaned(held, secrets) != held:
                    setattr(one, name, cleaned(held, secrets))
            except (AttributeError, KeyError, TypeError):  # read only, or none on this error
                continue
        waiting += [one.__cause__, one.__context__]


def without_traces(value: Any, address: Any) -> Any:
    """The identity fields of a stored result without the secret of the address that they were made from. An earlier version also
    built names and ids from it, in lower case and with other separators."""
    traces = []
    for secret in secrets_in(address):
        traces.append(re.escape(secret) + "@?")
        words = re.findall(r"[A-Za-z0-9]+", secret)
        if sum(map(len, words)) >= 8:  # a shorter one would be found in names that have nothing of it
            traces.append(r"[^A-Za-z0-9/]*" + r"[^A-Za-z0-9]+".join(words) + r"(?![A-Za-z0-9])@?")
    if not traces:
        return value
    pattern = re.compile("|".join(traces), re.I)

    def walk(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: walk(inner) for key, inner in item.items()}
        if isinstance(item, list):
            return [walk(inner) for inner in item]
        return pattern.sub("", shown_address(item)) if isinstance(item, str) else item
    return walk(value)
