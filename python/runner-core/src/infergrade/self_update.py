"""`infergrade update`: replace this copy of Runner with the latest release, or go back to the one before.

It acts on two kinds of install that it can recognise from where its own files lie: the Linux install that `scripts/install.sh` makes, and
the Mac app. For anything else it changes nothing and says how that kind is updated. docs/updating.md says what each way verifies.

The new copy is made beside the old one and tried there. Only then do the names change, each in one step of the system's, so that a run that
is cut off at any moment leaves a copy that works. Nothing is removed or replaced that this run did not make itself or has not just recognised
as Runner's own; anything else in the way is a reason to refuse. The layout of the Linux install is install.sh's. install.sh runs before any Runner is
there and so shares no code with this file; tests/test_self_update.py compares the launcher that both write.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

from infergrade import __version__, minisign, place_file
from infergrade.process_locks import file_lock
from infergrade.tls import verified_https_context

UPDATED, UP_TO_DATE, REFUSED, FAILED, LOOK = 0, 3, 4, 5, 6  # 2 is argparse's, for a wrong command line

PROJECT = "https://github.com/bfogels/infergrade-runner"
RELEASES = PROJECT + "/releases"
MANIFEST = "infergrade-runner-desktop-latest.json"
SUMS = "SHA256SUMS"
MAC_ARCHIVE = "InferGrade.Runner.app.tar.gz"
STORAGE_HOSTS = ("release-assets.githubusercontent.com", "objects.githubusercontent.com")  # where GitHub keeps release files

SMALL, SMALL_SECONDS = 1 << 20, 60  # the most that a list or manifest may have and take
MOST_BYTES, MOST_SECONDS = 1 << 30, 3600  # the same for an archive. 0.4.2 has 80 MB for Linux and 100 MB for the Mac
MOST_UNPACKED, MOST_FILES = 8 << 30, 200_000

BUNDLE_ID = "com.infergrade.runner"
THE_APP = Path("/Applications/InferGrade Runner.app")
KEPT = "InferGrade Runner.previous"  # no `.app`, so that macOS does not offer it as an app
LOCK = ".infergrade-update.lock"  # stays for good, so that two runs always mean the same file
OWN = ".infergrade-update-"  # with random letters behind it: what one run makes for itself and removes again
EARLIER = "earlier"  # in a run's own folder: the kept app that is about to be replaced. While it is there, the folder is never removed
PREVIOUS = ".infergrade-previous"  # in a Linux release folder: the name of the folder that it replaced, and what was in that
# The desktop app's updater key, as in apps/desktop-runner/src-tauri/tauri.conf.json. It comes with the installed copy, not with a release
UPDATER_KEY = ("dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDhDQ0E5RjlBQUY1NjUyQjEKUldTeFVsYXZtcC9LalAxSkNuY2NGWUl2VnNZMk1lMmtoNXVuWTVMaDBt"
               "REF4TFBVc29XNm9yWFoK")
UNSIGNED = "--accept-checksum-only"
RELEASE_NAME = r"[0-9]+\.[0-9]+\.[0-9]+-[0-9a-f]{64}"
COMMANDS = ("infergrade-runner", "infergrade")  # `infergrade` last: an update cut off between them is finished by the next one
CORE = Path("runner/python/runner-core/src/infergrade")

MAC_APP, HEADLESS = "mac-app", "linux-headless"


class Refused(Exception):
    """Not done, because of how things are here. Nothing was changed."""


class Failed(Exception):
    """It was tried and did not work. The installed copy is as it was."""


class Unclear(Exception):
    """A step back did not work either. A person has to look."""


class Installed(NamedTuple):
    kind: str
    version: str
    what: str  # in words, with the place
    where: Path  # the app, or the release folder
    how: str = ""  # how a kind that this command does not update is updated


class Release(NamedTuple):
    version: str
    notes: str
    sums: Dict[str, str]


Say = Callable[[str], None]


def number(version: Any) -> Tuple[int, ...]:
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}", version):
        raise Failed("a version is not written as 1.2.3")
    return tuple(int(part) for part in version.split("."))


# How this copy was installed

def app_facts(app: Path) -> Tuple[str, str]:
    """The identifier and version that an app bundle gives itself."""
    try:
        with (app / "Contents/Info.plist").open("rb") as handle:
            facts = plistlib.load(handle)
        return str(facts["CFBundleIdentifier"]), str(facts["CFBundleShortVersionString"])
    except (OSError, ValueError, KeyError, TypeError, plistlib.InvalidFileException) as error:
        raise Failed("the app at %s cannot be read (%s)" % (app, type(error).__name__)) from error


def other_copy(system: str) -> str:
    """On a Mac the command line in PATH is often a checkout, and the app beside it is what the person means."""
    return " The app at %s is another copy: choose Check for updates in its settings." % THE_APP if system == "darwin" and THE_APP.is_dir() else ""


def detect(here: Optional[Path] = None, system: str = sys.platform) -> Installed:
    """The kind of install that holds this file. Told only from where the file lies and what lies around it."""
    package = (here or Path(__file__)).resolve().parent
    parents = package.parents
    resources = parents[2] if len(parents) > 2 else package
    if package.parts[-3:] == ("runner-core", "src", "infergrade"):
        app = resources.parent.parent
        if system == "darwin" and app.suffix == ".app" and resources.parts[-2:] == ("Contents", "Resources") \
                and (app / "Contents/MacOS/infergrade-sidecar").is_file():
            with contextlib.suppress(Failed):
                identifier, version = app_facts(app)
                if identifier == BUNDLE_ID:
                    return Installed(MAC_APP, version, "the Mac app at %s" % app, app)
        if (resources / "python-runtime/infergrade-python-runtime-receipt.json").is_file():
            if system == "win32":
                return Installed("windows-app", __version__, "the Windows app at %s" % resources, resources,
                                 "Open the app and choose Check for updates in its settings, or run the new installer from %s/latest." % RELEASES)
            if system.startswith("linux"):
                return Installed("linux-app", __version__, "a Linux desktop package at %s" % resources, resources,
                                 "An AppImage is updated in its own window, with Check for updates. For a .deb, install the new .deb from %s/latest." % RELEASES)
    if len(parents) > 5 and package == parents[4] / CORE:
        release = parents[4]
        named = re.fullmatch(r"([0-9]+\.[0-9]+\.[0-9]+)-[0-9a-f]{64}", release.name)
        if system.startswith("linux") and named and release.parent.name == "releases" and (release / "bin/infergrade").is_file():
            return Installed(HEADLESS, named.group(1), "the Linux install at %s" % release, release)
    if len(parents) > 3 and package.parts[-4:] == ("python", "runner-core", "src", "infergrade") and (parents[3] / ".git").exists():
        return Installed("checkout", __version__, "a source checkout at %s" % parents[3], parents[3],
                         "Update it with git: git -C %s pull. This also holds for `pip install -e` of that checkout.%s" % (shlex.quote(str(parents[3])), other_copy(system)))
    if package.parent.name in ("site-packages", "dist-packages"):
        return Installed("pip", __version__, "a Python package in %s" % package.parent, package,
                         "Install it again from where you got it, with the Python that has it: %s -m pip install --upgrade <source>.%s" % (shlex.quote(sys.executable), other_copy(system)))
    return Installed("unknown", __version__, "a copy at %s that this command does not recognise" % package, package,
                     "Install the new version the way this one was installed. The releases are at %s. A container is updated by pulling the new image." % RELEASES)


def command_folder(release: Path) -> Path:
    """The folder whose `infergrade` link leads to this release. install.sh does not write down which one it used."""
    looked = [os.environ.get("INFERGRADE_BIN_DIR") or "", str(Path.home() / ".local/bin"), *os.environ.get("PATH", "").split(os.pathsep)]
    found = []
    for name in filter(None, looked):
        link = Path(name).expanduser() / "infergrade"
        with contextlib.suppress(OSError, RuntimeError):
            if link.is_symlink() and link.resolve() == release / "bin/infergrade" and link.parent.resolve() not in found:
                found.append(link.parent.resolve())
    if len(found) != 1:
        raise Refused("%s command link leads to this release (looked in ~/.local/bin, INFERGRADE_BIN_DIR and PATH). Run the `infergrade` that is in use%s." % (
            ("More than one" if found else "No"), ", and keep one link" if found else ", or set INFERGRADE_BIN_DIR to the folder that has it"))
    link_to(found[0], "infergrade-runner", release.parent)
    return found[0]


def link_to(commands: Path, name: str, releases: Path) -> Path:
    """The release of this install that a command link leads to. Refused if it is anything else than such a link."""
    link = commands / name
    release = Path(os.readlink(str(link))).parent.parent if link.is_symlink() else link
    if not link.is_symlink() or not re.fullmatch(RELEASE_NAME, release.name) or release.parent.resolve() != releases \
            or Path(os.readlink(str(link))) != release / "bin" / name:
        raise Refused("%s is not a link into this install. Move it away and run install.sh again." % link)
    return release.parent.resolve() / release.name


# What runs from it

class Program(NamedTuple):
    pid: int
    names: Tuple[str, ...]  # how the system names the program: each way hides some
    words: Tuple[str, ...]


def programs() -> List[Program]:
    """All programs that this user can see."""
    found = {}  # type: Dict[int, Program]
    if sys.platform.startswith("linux"):
        for folder in Path("/proc").iterdir():
            if folder.name.isdigit():
                with contextlib.suppress(OSError):
                    words = tuple(os.fsdecode(word) for word in (folder / "cmdline").read_bytes().split(b"\0"))
                    path = ""
                    with contextlib.suppress(OSError):
                        path = os.readlink(str(folder / "exe"))
                    found[int(folder.name)] = Program(int(folder.name), (path, words[0]), words)
        return list(found.values())
    for column in ("comm=", "args="):
        listed = subprocess.run(["/bin/ps", "-axo", "pid=," + column], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=True,
                                env={"LC_ALL": "en_US.UTF-8"})
        for line in listed.stdout.decode("utf-8", "replace").splitlines():
            pid, _, text = line.strip().partition(" ")
            if pid.isdigit():
                before = found.get(int(pid), Program(int(pid), (), ()))
                found[int(pid)] = Program(int(pid), (*before.names, text.strip()), tuple(text.split()))
    return list(found.values())


def refuse_while_used(installed: Installed) -> None:
    """Refuse while a program of this copy runs, whatever it does. Nothing is stopped."""
    try:
        running = [one for one in programs() if one.pid != os.getpid()]
    except (OSError, subprocess.SubprocessError) as error:
        raise Refused("It could not be seen which programs run (%s), so this copy may be in use." % type(error).__name__) from error
    inside = str(installed.where) + os.sep
    used = [one for one in running if any(name.startswith(inside) for name in one.names)]
    if installed.kind == MAC_APP and any(name.startswith(inside + "Contents/MacOS/infergrade_desktop_runner") for one in used for name in one.names):
        raise Refused("InferGrade Runner is open. Stop listening if it listens, choose Quit InferGrade Runner in its menu, then run this again. "
                      "Closing its window can leave it running.")
    if used:
        one = used[0]
        worker = next((word for word in ("experimental-worker", "worker", "start") if word in one.words), None)
        raise Refused("%s from this copy (process %d). %s, then run this again. Nothing was stopped." % (
            "`infergrade %s` is running" % worker if worker else "A program is running", one.pid,
            "Stop it where it was started, for example with Ctrl-C" if worker else "Wait until it has ended"))


# The release

def allowed(url: str) -> bool:
    """Whether this address is one of the project's releases on GitHub, or GitHub's storage for release files."""
    try:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or parts.port not in (None, 443) or parts.username or parts.password:
            return False
    except ValueError:
        return False
    if parts.hostname == "github.com":
        return parts.path.startswith(urllib.parse.urlsplit(RELEASES).path + "/") and ".." not in urllib.parse.unquote(parts.path)
    return parts.hostname in STORAGE_HOSTS


class _OnlyThere(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        if not allowed(newurl):
            raise Failed("GitHub sent the download to another place, %s, which was not followed" % (urllib.parse.urlsplit(newurl).hostname or "without a name"))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, target: Any, most: int, seconds: float) -> str:
    """Write what is at this address to an open file and return its SHA-256. Never more than `most` bytes."""
    if not allowed(url):
        raise Failed("%s is not an address of a Runner release" % url)
    name, ends = url.rsplit("/", 1)[-1], time.monotonic() + seconds
    digest, there = hashlib.sha256(), 0
    request = urllib.request.Request(url, headers={"User-Agent": "infergrade-update", "Accept-Encoding": "identity"})
    try:
        opener = urllib.request.build_opener(_OnlyThere(), urllib.request.HTTPSHandler(context=verified_https_context(url)))
        with opener.open(request, timeout=30) as response:
            told = response.headers.get("Content-Length")
            if told is not None and (not told.isdigit() or int(told) > most):
                raise Failed("%s is larger than a release file may be" % name)
            while True:
                block = response.read1(1 << 20)
                if not block:
                    break
                there += len(block)
                if there > most:
                    raise Failed("%s is larger than a release file may be" % name)
                if time.monotonic() > ends:
                    raise Failed("%s took too long" % name)
                digest.update(block)
                target.write(block)
            if told is not None and there != int(told):
                raise Failed("%s broke off" % name)
    except urllib.error.HTTPError as error:
        raise Failed("GitHub answered %d for %s" % (error.code, name)) from error
    except (urllib.error.URLError, http.client.HTTPException, OSError, RuntimeError) as error:
        raise Failed("%s could not be fetched (%s)" % (name, getattr(error, "reason", None) or error or type(error).__name__)) from error
    return digest.hexdigest()


class _Memory:
    def __init__(self) -> None:
        self.data = b""

    def write(self, block: bytes) -> None:
        self.data += block


def latest() -> Release:
    """The latest published release: its version and notes from the manifest that the desktop app reads too, and its list of checksums."""
    manifest, listed = _Memory(), _Memory()
    digest = download("%s/latest/download/%s" % (RELEASES, MANIFEST), manifest, SMALL, SMALL_SECONDS)
    try:
        told = json.loads(manifest.data.decode("utf-8"))
        version, notes = told["version"], str(told.get("notes") or "")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise Failed("the latest release's manifest cannot be read") from error
    number(version)
    download("%s/download/v%s/%s" % (RELEASES, version, SUMS), listed, SMALL, SMALL_SECONDS)
    sums = {}
    for line in listed.data.decode("utf-8", "replace").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            sums[parts[1].lstrip("*")] = parts[0]
    if sums.get(MANIFEST) != digest:
        raise Failed("the manifest of release %s does not match its list of checksums" % version)
    notes = " ".join("".join(letter if letter.isprintable() else " " for letter in notes).split())
    return Release(version, notes if len(notes) <= 1000 else notes[:1000] + " ...", sums)


def archive_name(installed: Installed, version: str) -> str:
    return MAC_ARCHIVE if installed.kind == MAC_APP else "infergrade-runner-%s-linux-x86_64.tar.gz" % version


# Making the new copy

@contextlib.contextmanager
def alone(beside: Path) -> Iterator[None]:
    """One update at a time. The lock is a file of its own that no run ever removes."""
    try:
        with file_lock(beside / LOCK, blocking=False, busy_message="Another update is running."):
            yield
    except RuntimeError as error:  # the lock's own
        raise Refused(str(error)) from error


@contextlib.contextmanager
def staging(beside: Path, say: Say) -> Iterator[Path]:
    """A new folder that only this run has, on the same disk. It alone is removed at the end, and not while the only copy of something is in it."""
    for path in sorted(beside.glob(OWN + "*")):
        say("%s is from an update that was cut off, or somebody else's. It was left as it is. Remove it if you do not need it." % path)
    work = Path(tempfile.mkdtemp(prefix=OWN, dir=str(beside)))
    try:
        yield work
    finally:
        if not os.path.lexists(work / EARLIER):
            shutil.rmtree(str(work), ignore_errors=True)


def clean_environment() -> Dict[str, str]:
    """For the programs that are started here. Nothing that points a new copy at the files of the one that runs now."""
    kept = {name: os.environ[name] for name in ("HOME", "TMPDIR", "LANG", "LC_ALL") if name in os.environ}
    return {**kept, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "PYTHONDONTWRITEBYTECODE": "1"}


def run(command: Sequence[str]) -> Tuple[int, str]:
    """Exit code and everything that a program printed. The tests put their own answers here."""
    try:
        done = subprocess.run(list(command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300, env=clean_environment())
    except (OSError, subprocess.SubprocessError) as error:
        return 127, type(error).__name__
    return done.returncode, done.stdout.decode("utf-8", "replace")


def blake2b_of(path: Path) -> bytes:
    digest = hashlib.blake2b()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.digest()


def fetched(release: Release, name: str, work: Path, say: Say) -> Path:
    if name not in release.sums:
        raise Failed("release %s has no %s in its list of checksums" % (release.version, name))
    say("Fetching %s." % name)
    path = work / "archive.tar.gz"
    with path.open("xb") as handle:
        digest = download("%s/download/v%s/%s" % (RELEASES, release.version, name), handle, MOST_BYTES, MOST_SECONDS)
    if digest != release.sums[name]:
        raise Failed("%s does not match its checksum" % name)
    return path


def check_updater_signature(release: Release, name: str, archive: Path) -> None:
    """Signed with the key that the desktop app's own updater asks for. The key is in this copy, so a release cannot bring its own."""
    written = _Memory()
    download("%s/download/v%s/%s.sig" % (RELEASES, release.version, name), written, SMALL, SMALL_SECONDS)
    try:
        signature = minisign.read_signature(written.data.decode("ascii"))
    except ValueError as error:
        raise Failed("the updater signature of %s cannot be read" % name) from error
    if not minisign.valid(UPDATER_KEY, signature, blake2b_of(archive)):
        raise Failed("%s is not signed with the updater key that this copy knows" % name)
    versions = [part[len("version:"):] for part in signature.comment.split("\t") if part.startswith("version:")]
    if versions and versions != [release.version]:  # older signatures name none. The archive's own version is compared in any case
        raise Failed("the updater signature of %s is for another version" % name)


def unpack(archive: Path, folder: Path, links: bool) -> None:
    """Unpack a release archive. Nothing may lie or lead outside the folder. Links only where asked for, and only to a place inside."""
    folder.mkdir(mode=0o755)
    try:
        members, size = [], 0
        with tarfile.open(str(archive), "r:gz") as bundle:
            for member in bundle:
                path = PurePosixPath(member.name)
                fine = member.isfile() or member.isdir()
                if member.issym() and links and not member.linkname.startswith("/"):
                    leads = os.path.normpath(str(path.parent / member.linkname))
                    fine = leads.split("/")[0] == path.parts[0]
                if not fine or path.is_absolute() or ".." in path.parts:
                    raise Failed("the archive holds a path or link that a release does not have")
                member.mode = 0o755 if member.isdir() or member.mode & 0o100 else 0o644
                members.append(member)
                size += member.size
                if size > MOST_UNPACKED or len(members) > MOST_FILES:
                    raise Failed("the archive is larger than a release may be")
            if shutil.disk_usage(str(folder)).free < size:
                raise Failed("there is not enough room on the disk: the new copy needs %.1f GB" % (size / 1e9))
            safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}  # type: Dict[str, Any]
            bundle.extractall(str(folder), members, **safe)
    except (tarfile.TarError, EOFError, ValueError) as error:
        raise Failed("the archive cannot be unpacked (%s)" % type(error).__name__) from error


def says_version(command: Path, version: str) -> None:
    """The new copy has to start and give its version."""
    code, printed = run([str(command), "--version"])
    if code or printed.split()[-1:] != [version]:
        raise Failed("the copy of %s does not start here: %s" % (version, " ".join(printed.split())[-300:] or "exit code %d" % code))


STOPPING = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name))


def let_finish() -> None:
    """Called where the names change. From here to the end of the command, Ctrl-C and a closed terminal do nothing: `command` sets them back."""
    for one in STOPPING:
        with contextlib.suppress(ValueError):  # not the main thread, which gets no signals
            signal.signal(one, signal.SIG_IGN)


# The Mac app

def team_of(app: Path) -> str:
    code, printed = run(["/usr/bin/codesign", "--display", "--verbose=2", str(app)])
    found = re.findall(r"^TeamIdentifier=([A-Z0-9]{10})$", printed, re.MULTILINE)
    if code or len(found) != 1:
        raise Refused("The installed app is not signed by a developer team, so there is nothing to compare a new one with. Install a release by hand from %s/latest." % RELEASES)
    return found[0]


def check_signature(app: Path, team: str) -> None:
    """Sealed and unchanged, and signed with a certificate that Apple gave to this very team."""
    wanted = 'anchor apple generic and identifier "%s" and certificate leaf[subject.OU] = "%s"' % (BUNDLE_ID, team)
    code, _ = run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)])
    if code:
        raise Failed("the signature of the other copy is broken")
    code, _ = run(["/usr/bin/codesign", "--verify", "--strict", "-R=" + wanted, str(app)])
    if code or team_of(app) != team:
        raise Failed("the other copy is not signed by the team that signed the installed one (%s)" % team)


def check_notarized(app: Path) -> None:
    code, printed = run(["/usr/sbin/spctl", "--assess", "--type", "execute", "--verbose=4", str(app)])
    if code or not re.search(r"^source=Notarized Developer ID$", printed, re.MULTILINE):
        raise Failed("macOS does not accept the other copy as notarized")


def recognise_kept(kept: Path, team: str) -> None:
    """Whether a kept copy may be replaced: Runner's own, sealed, and so without a file that somebody added or changed."""
    try:
        if kept.is_symlink() or not kept.is_dir() or app_facts(kept)[0] != BUNDLE_ID:
            raise Failed("it is something else")
        check_signature(kept, team)
    except (Failed, Refused) as error:
        raise Refused("An update would replace %s, but that is not an unchanged InferGrade Runner of the same team. Move it away first." % kept) from error


def app_place(app: Path) -> None:
    """Whether this app is somewhere that it can be replaced. The folder around it is asked, not the app: macOS answers no for an app
    that it guards, also where it lets the names change. The swap itself finds out."""
    if "/AppTranslocation/" in str(app) or not os.access(str(app.parent), os.W_OK):
        raise Refused("You cannot change %s from here. Move the app to /Applications, or update it from its own window." % app)


def exchange_apps(app: Path) -> None:
    """The one step that counts: the app and the copy under the kept name swap names."""
    try:
        if not place_file.exchange(app.parent / KEPT, app):
            raise Failed("this disk cannot swap two folders in one step. Update the app from its own window")
    except PermissionError as error:
        raise Failed("macOS did not let this program change the app. Allow your terminal under System Settings > Privacy & Security > App Management, "
                     "or update the app from its own window") from error


def install_app(app: Path, new: Path, work: Path, team: str) -> None:
    """Put the new app under the kept name, then swap. An earlier kept copy is out of the way until that has worked, and is put back if not."""
    kept, earlier = app.parent / KEPT, work / EARLIER
    let_finish()
    if os.path.lexists(kept):
        rename_new(kept, earlier)
    try:
        if os.path.lexists(earlier):
            recognise_kept(earlier, team)  # here nobody else changes it any more
        rename_new(new, kept)
        exchange_apps(app)
    except BaseException:
        try:
            if not os.path.lexists(new):
                rename_new(kept, new)
            if os.path.lexists(earlier):
                rename_new(earlier, kept)
        except (OSError, Failed) as error:
            raise Unclear("The app at %s is as it was. The copy that was kept beside it could not be put back (%s). Look for it in %s." % (app, error, work)) from error
        raise
    if os.path.lexists(earlier):
        rename_new(earlier, work / "replaced")  # from here on it goes with this run's folder


def rename_new(source: Path, target: Path) -> None:
    """Give something a name that nothing has."""
    if not place_file.rename_exclusive(source, target):
        raise Failed("this disk cannot give a name without the risk of replacing something. Update the app from its own window")


def update_app(installed: Installed, release: Release, work: Path, say: Say) -> str:
    app = installed.where
    team = team_of(app)
    if os.path.lexists(app.parent / KEPT):
        recognise_kept(app.parent / KEPT, team)
    archive = fetched(release, MAC_ARCHIVE, work, say)
    say("Unpacking and checking it.")
    check_updater_signature(release, MAC_ARCHIVE, archive)
    unpack(archive, work / "new", links=True)
    found = list((work / "new").iterdir())
    if len(found) != 1 or found[0].suffix != ".app" or found[0].is_symlink():
        raise Failed("the archive is not one app")
    new = found[0]
    if app_facts(new) != (BUNDLE_ID, release.version):
        raise Failed("the app in the archive is not InferGrade Runner %s" % release.version)
    check_signature(new, team)
    check_notarized(new)
    says_version(new / "Contents/MacOS/infergrade-sidecar", release.version)
    refuse_while_used(installed)  # it may have been opened during the download
    install_app(app, new, work, team)
    return "The copy of before, %s, is kept as %s." % (installed.version, app.parent / KEPT)


def roll_back_app(installed: Installed, say: Say) -> str:
    app, kept = installed.where, installed.where.parent / KEPT
    if not os.path.lexists(kept):
        raise Refused("There is no earlier version to go back to: %s does not exist." % kept)
    _, version = app_facts(kept)
    say("Checking %s, which was kept." % version)
    check_signature(kept, team_of(app))
    check_notarized(kept)
    says_version(kept / "Contents/MacOS/infergrade-sidecar", version)
    refuse_while_used(installed)
    let_finish()
    exchange_apps(app)
    return "%s is installed again. %s is kept as %s.%s" % (
        version, installed.version, kept, no_command(app / "Contents/Resources/runner-core/src/infergrade", version, "Its window has Check for updates."))


def no_command(core: Path, version: str, instead: str) -> str:
    return "" if (core / Path(__file__).name).is_file() else " %s has no `infergrade update` yet. %s" % (version, instead)


# The Linux install

def launcher(release: Path) -> str:
    """The same words as install.sh's."""
    return "".join((
        "#!/bin/sh\n",
        "export INFERGRADE_RUNNER_ROOT=%s\n" % shlex.quote(str(release / "runner")),
        "export PYTHONPATH=%s\n" % shlex.quote(str(release / "runner/python/runner-core/src")),
        "export PATH=%s:\"$PATH\"\n" % shlex.quote(str(release / "bin")),
        "exec %s -m infergrade.cli \"$@\"\n" % shlex.quote(str(release / "venv/bin/python")),
    ))


def finish_release(folder: Path, last: Path) -> None:
    """What install.sh does in a release folder after unpacking, for the place that the folder gets at the end."""
    code, printed = run([getattr(sys, "_base_executable", None) or sys.executable, "-m", "venv", "--without-pip", str(folder / "venv")])
    if code:
        raise Failed("Python could not make the new copy's environment: %s" % " ".join(printed.split())[-300:])
    for path in [folder / "venv/pyvenv.cfg", *(folder / "venv/bin").glob("[Aa]ctivate*")]:  # they name their own place
        path.write_text(path.read_text(encoding="utf-8").replace(str(folder), str(last)), encoding="utf-8")
    (folder / "bin/infergrade").write_text(launcher(last), encoding="utf-8")
    (folder / "bin/infergrade").chmod(0o755)


def contents(folder: Path) -> Dict[str, str]:
    """Every file, folder and link of a release with what it holds. Without what Python caches, and without this command's own note."""
    found = {}
    for place, folders, files in os.walk(str(folder)):
        folders[:] = [name for name in folders if name != "__pycache__" or os.path.islink(os.path.join(place, name))]
        for name in folders + files:
            path = Path(place) / name
            inside = str(path.relative_to(folder))
            if inside == PREVIOUS:
                continue
            if path.is_symlink():
                found[inside] = "link " + os.readlink(str(path))
            elif path.is_dir():
                found[inside] = "folder"
            elif path.is_file():
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(block)
                found[inside] = "%s %s" % ("program" if path.stat().st_mode & 0o100 else "file", digest.hexdigest())
            else:
                found[inside] = "something else"
    return found


def in_one(found: Dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(found, sort_keys=True).encode("utf-8")).hexdigest()


def python_of(release: Path) -> Tuple[str, bool]:
    """The Python that a release's environment starts, and whether it is cut off from packages of the system."""
    with contextlib.suppress(OSError, UnicodeError):
        settings = (release / "venv/pyvenv.cfg").read_text(encoding="utf-8").replace(" ", "").lower().splitlines()
        return os.path.realpath(str(release / "venv/bin/python")), "include-system-site-packages=false" in settings
    return "", False


def check_reused(folder: Path, bundle: Path) -> None:
    """A release folder that is here already is used only if it holds what the finished new one would. `bundle` is that new one."""
    if folder.is_symlink() or not folder.is_dir():
        raise Refused("%s is not a release folder. Move it away first." % folder)
    here, wanted = contents(folder), contents(bundle)
    # install.sh makes the same environment with other names for the same Python. What counts is which Python it is, and that it has no packages
    odd = sorted(name for name in set(here) | set(wanted) if here.get(name) != wanted.get(name)
                 and not (name.startswith("venv/") and "/site-packages/" not in name))
    if not odd and python_of(folder) != python_of(bundle):
        odd = ["venv"]
    if odd:
        raise Refused("%s is here already and is not what the release holds (first difference: %s). Move it away first." % (folder, odd[0]))


def previous_of(release: Path) -> Optional[Tuple[str, str]]:
    """The note about the release that this one replaced: its folder's name and its contents then. None without a note."""
    note = release / PREVIOUS
    if not os.path.lexists(note):
        return None
    with contextlib.suppress(OSError, UnicodeError):
        if not note.is_symlink() and note.is_file() and note.stat().st_size < 1000:
            parts = note.read_text(encoding="utf-8").split("\n")
            if len(parts) == 3 and re.fullmatch(RELEASE_NAME, parts[0]) and re.fullmatch(r"[0-9a-f]{64}", parts[1]) and not parts[2]:
                return parts[0], parts[1]
    raise Refused("%s is not a note of this command's. Move it away first." % note)


def write_previous(release: Path, old: Path) -> None:
    """In place of an earlier note only, which was recognised just before."""
    previous_of(release)
    fresh = release / (PREVIOUS + "-" + secrets.token_hex(8))
    with fresh.open("x", encoding="utf-8") as handle:
        handle.write("%s\n%s\n" % (old.name, in_one(contents(old))))
    os.replace(str(fresh), str(release / PREVIOUS))


def tried(folder: Path, version: str) -> None:
    says_version(folder / "bin/infergrade", version)
    code, printed = run([str(folder / "bin/infergrade-runner"), "--help"])
    if code:
        raise Failed("the native program of %s does not start here: %s. The release's install.sh also installs system packages" % (version, " ".join(printed.split())[-300:]))


def switch_links(commands: Path, old: Path, new: Path) -> None:
    """Point both commands at another release. A link and its replacement swap names in one step each, and what came out is looked at:
    if it is not this install's link, it goes back. The old release stays whole, so either link always works."""
    made, swapped = [], []  # type: List[Path], List[Tuple[Path, Path]]

    def swap(one: Path, other: Path) -> None:
        if not place_file.exchange(one, other):
            raise Failed("this disk cannot swap two names in one step. Run install.sh of the new release instead")

    let_finish()
    whole = True
    try:
        for name in COMMANDS:
            fresh = commands / (OWN + secrets.token_hex(8))
            fresh.symlink_to(new / "bin" / name)  # fails if the name is taken
            made.append(fresh)
            swap(fresh, commands / name)
            swapped.append((fresh, commands / name))
            out = os.readlink(str(fresh)) if fresh.is_symlink() else ""
            leads = Path(out).parent.parent
            if Path(out).parts[-2:] != ("bin", name) or leads.parent.resolve() != old.parent or not re.fullmatch(RELEASE_NAME, leads.name) \
                    or (name == "infergrade" and leads.name != old.name):
                raise Refused("%s was changed meanwhile and is no link to this release any more." % (commands / name))
    except BaseException:
        try:
            for fresh, link in reversed(swapped):
                swap(fresh, link)
        except (OSError, Failed) as error:
            whole = False
            raise Unclear("The links in %s could not be put back (%s). What was there is under the names that begin with %s. The release of before is whole: %s." % (
                commands, error, OWN, old)) from error
        raise
    finally:
        if whole:  # then each holds the link made above, or the one that was just recognised
            for fresh in made:
                with contextlib.suppress(OSError):
                    fresh.unlink()


def place_release(bundle: Path, new: Path) -> None:
    """Give the finished folder its name. Never in the place of anything."""
    try:
        if not place_file.rename_exclusive(bundle, new):
            new.mkdir()  # fails if the name is taken. A rename then replaces only this empty folder, and fails if it is not empty any more
            os.rename(str(bundle), str(new))
    except FileExistsError as error:
        raise Refused("%s appeared meanwhile. Run this again." % new) from error


def update_headless(installed: Installed, release: Release, work: Path, say: Say) -> str:
    old, name = installed.where, archive_name(installed, release.version)
    commands = command_folder(old)
    archive = fetched(release, name, work, say)
    new, bundle = old.parent / ("%s-%s" % (release.version, release.sums[name])), work / "bundle"
    say("Unpacking and trying it.")
    unpack(archive, bundle, links=False)
    if not (bundle / CORE / "cli.py").is_file() or not (bundle / "bin/infergrade-runner").is_file() \
            or any(os.path.lexists(bundle / part) for part in ("venv", "bin/infergrade", PREVIOUS)):
        raise Failed("the archive is not a Linux release of Runner")
    finish_release(bundle, new)
    made = not os.path.lexists(new)
    if made:
        place_release(bundle, new)
    else:
        check_reused(new, bundle)
        say("Release %s is here already and holds the same files." % release.version)
    try:
        tried(new, release.version)
        write_previous(new, old)
        refuse_while_used(installed)
        switch_links(commands, old, new)
    except Unclear:
        raise
    except BaseException:
        if made:
            shutil.rmtree(str(new), ignore_errors=True)
        raise
    return "The release of before, %s, is still in %s." % (installed.version, old)


def roll_back_headless(installed: Installed, say: Say) -> str:
    old, commands = installed.where, command_folder(installed.where)
    note = previous_of(old)
    target = old.parent / note[0] if note else old
    if not note or not (target / "bin/infergrade").is_file():
        raise Refused("It is not known which release was used before this one: only an update by this command writes that down. The releases here are in %s." % old.parent)
    version = target.name.split("-")[0]
    say("Checking %s, which is still here." % version)
    if target.is_symlink() or in_one(contents(target)) != note[1]:
        raise Refused("%s is not as it was when it was replaced. Run install.sh of the version that you want." % target)
    tried(target, version)
    refuse_while_used(installed)
    switch_links(commands, old, target)
    return "%s is in use again. %s stays in %s.%s" % (
        version, installed.version, old, no_command(target / CORE, version, "To go forward again, run install.sh from %s/latest." % RELEASES))


# The command

def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.description = "Replace this copy of Runner with the latest release. Pairing, settings, runs and downloads stay as they are."
    parser.epilog = ("Exit codes: 0 updated (or gone back; with --check: there is an update that this command can install), 3 up to date already, 4 refused, "
                     "5 failed and nothing changed, 6 a person has to look.")
    parser.add_argument(UNSIGNED, dest="accept_checksum_only", action="store_true",
                        help="Linux install only: allow a release that carries no signature. Its checksum finds a damaged download, not a bad release.")
    one = parser.add_mutually_exclusive_group()
    one.add_argument("--check", action="store_true", help="Say what is installed, what is published and what an update would do. Changes nothing.")
    one.add_argument("--rollback", action="store_true", help="Go back to the version that the last update replaced.")
    one.add_argument("--repair", action="store_true", help="Mac app only: install the latest release again, also if this copy has that version.")


def writable(installed: Installed) -> None:
    if installed.kind == MAC_APP:
        app_place(installed.where)
    elif not all(os.access(str(folder), os.W_OK) for folder in (installed.where.parent, installed.where.parent.parent, command_folder(installed.where))):
        raise Refused("You may not change this install. Run this as the user who installed it.")


def signed_or_accepted(installed: Installed, accepted: bool) -> None:
    """Nothing of a release is started that is only compared with a checksum, unless the person says so."""
    if installed.kind == HEADLESS and not accepted:
        raise Refused("The Linux release is not signed. Only its checksum can be compared, and whoever could publish a bad release could publish its checksum too. "
                      "To accept that for this update, as install.sh does, add %s." % UNSIGNED)


def beside(installed: Installed) -> Path:
    return installed.where.parent if installed.kind == MAC_APP else installed.where.parent.parent


def still(installed: Installed) -> None:
    """Under the lock: another update may have ended since this one looked."""
    if installed.kind == MAC_APP and app_facts(installed.where) != (BUNDLE_ID, installed.version):
        raise Refused("The app was changed meanwhile. Run this again.")


def check(installed: Installed, accepted: bool, say: Say) -> int:
    say("Installed: InferGrade Runner %s, %s." % (installed.version, installed.what))
    release = latest()
    say("Latest release: %s." % release.version)
    here, there = number(installed.version), number(release.version)
    if installed.how:
        say("`infergrade update` does not update this kind of install. %s" % installed.how)
        code = REFUSED if there > here else UP_TO_DATE
    elif there <= here:
        say("There is nothing to update." if there == here else "This copy is newer than the latest release. An update never goes back by itself.")
        code = UP_TO_DATE
    else:
        say("`infergrade update` would fetch %s, compare it with the release's checksum, %s." % (
            archive_name(installed, release.version),
            "check its updater signature, that it is signed by the same team as this app and that Apple notarized it, start its command line once and then swap it with this app. "
            "This version would be kept as %s" % (installed.where.parent / KEPT) if installed.kind == MAC_APP else
            "unpack it beside this release, start it once and then point the command links at it. This release would stay where it is"))
        if release.notes:
            say("The release says: %s" % release.notes)
        code = UPDATED
        try:
            writable(installed)
            signed_or_accepted(installed, accepted)
            refuse_while_used(installed)
        except Refused as reason:
            say("Right now it would refuse: %s" % reason)
            code = REFUSED
    say("Nothing was changed.")
    return code


def update(installed: Installed, again: bool, accepted: bool, say: Say) -> int:
    if installed.how:
        raise Refused("This is %s. `infergrade update` does not update that kind of install. %s" % (installed.what, installed.how))
    if again and installed.kind != MAC_APP:
        raise Refused("--repair is for the Mac app. Here, move %s away and run install.sh from %s/latest." % (installed.where, RELEASES))
    say("Installed: InferGrade Runner %s, %s." % (installed.version, installed.what))
    release = latest()
    here, there = number(installed.version), number(release.version)
    if there < here:
        raise Refused("The latest release, %s, is older than this copy. An update never goes back by itself." % release.version)
    if there == here and not again:
        say("That is the latest release. Nothing was changed.")
        return UP_TO_DATE
    writable(installed)
    signed_or_accepted(installed, accepted)
    refuse_while_used(installed)
    say("Updating to %s." % release.version)
    if release.notes:
        say("The release says: %s" % release.notes)
    with alone(beside(installed)), staging(beside(installed), say) as work:
        still(installed)
        kept = (update_app if installed.kind == MAC_APP else update_headless)(installed, release, work, say)
    program = shlex.quote(str(installed.where / "Contents/MacOS/infergrade-sidecar")) if installed.kind == MAC_APP else "infergrade"
    say("Updated to %s. %s To go back: %s update --rollback" % (release.version, kept, program))
    say("Pairing, settings, runs and downloads were not touched.")
    return UPDATED


def roll_back(installed: Installed, say: Say) -> int:
    if installed.how:
        raise Refused("This is %s. `infergrade update` does not manage that kind of install. %s" % (installed.what, installed.how))
    writable(installed)
    refuse_while_used(installed)
    with alone(beside(installed)):
        still(installed)
        done = (roll_back_app if installed.kind == MAC_APP else roll_back_headless)(installed, say)
    say(done)
    say("Pairing, settings, runs and downloads were not touched.")
    return UPDATED


def command(args: argparse.Namespace, installed: Optional[Installed] = None) -> int:
    def say(line: str) -> None:
        with contextlib.suppress(OSError):  # nobody reads it any more. That is no reason to stop, or to say that it failed
            print(line, flush=True)

    def complain(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    signals = [(one, signal.getsignal(one)) for one in STOPPING]
    try:
        installed = installed or detect()
        if args.check:
            return check(installed, args.accept_checksum_only, say)
        return roll_back(installed, say) if args.rollback else update(installed, args.repair, args.accept_checksum_only, say)
    except Refused as reason:
        complain("Refused: %s\nNothing was changed." % reason)
        return REFUSED
    except Unclear as reason:
        complain("Please look: %s" % reason)
        return LOOK
    except KeyboardInterrupt:
        complain("Stopped. Nothing was changed.")
        return FAILED
    except (Failed, OSError) as reason:
        complain("Failed: %s.\nNothing was changed." % str(reason).rstrip("."))
        return FAILED
    finally:
        for one, handler in signals:
            with contextlib.suppress(ValueError, TypeError):
                signal.signal(one, handler)
