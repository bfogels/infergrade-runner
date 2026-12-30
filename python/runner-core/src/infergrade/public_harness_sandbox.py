"""Programs that a model wrote, tested where they can do little harm: LiveCodeBench in two passes.

The benchmark's own test runner executes the model's programs in the harness's process tree. So a run that says
`"model_code": "runs_in_a_sandbox"` never lets the harness see a program on the open machine:

1. **Collect.** A relay stands between the harness and the model server. It passes each request on unchanged, keeps the
   server's whole answer in the run's private folder, and hands the harness the same answer with a placeholder where
   the reply was. The harness then tests placeholders, which holds no code of the model's.
2. **Grade.** The unmodified harness runs again inside a sandbox, beside a server that can only repeat the kept
   answers. Now the benchmark's runner tests the real programs, and these grades are the run's grades.

The sandbox is macOS's own (`sandbox-exec`, with a profile written for the run). On Linux it is the kernel's own
means where the machine allows them (confine_linux.py), and otherwise a container built here from pinned parts. Each
gives the programs no network and one folder to write in. EvalScope still writes every prompt, takes the code out of
every reply and decides every grade. See runtime/public_harness/livecodebench.md.

Linux 5.13 to 5.18 (Landlock version 1) lets a confined process move nothing into another folder. There the harness is
started by a few lines of ours that copy one file where the kernel refuses to move it: the harness's settings, into the
pass's own settings folder (`_COPIES_INSTEAD`). Every other refusal stays the kernel's. The run's identity says so. No
file of the harness is changed, and no rule of the sandbox.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import hashlib
import http.server
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

from infergrade import confine_linux
from infergrade import public_harness as lane
from infergrade import public_harness_livecodebench as lcb
from infergrade.process_locks import file_lock

COLLECT, REPLIES, LOG, PLACE, HEARD = "collect", "replies.jsonl", "grading.log", "grading.json", "relay.json"
# What the harness gets instead of a reply while it runs on the open machine: a fenced block with nothing in it.
# The harness finds no code in it and its runner fails the item at once, without running anything.
PLACEHOLDER = "```python\n```"
MACOS, LINUX, DOCKER = "macos_sandbox_exec", "linux_confine", "docker"
INSTANCES = "one_per_problem"  # each problem's program is tested in a sandbox of its own, with its own start of the harness
PROBLEMS = "not_graded.json"  # in a pass's logs: the problems whose sandbox gave nothing that could be taken, and why
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
CHOICE = "INFERGRADE_LIVECODEBENCH_SANDBOX"  # "docker" uses the container where another sandbox would be used
# For a machine whose own sandbox is refused. Never an instruction to change the machine: Runner does not lower a
# system's protection and does not tell anyone to. The index run puts these words into its own messages.
OWN_WAY = "The container is the way on such a machine, or not to measure coding there"
PREPARE = "run `infergrade public-benchmark prepare --harness evalscope --livecodebench`"
_LABEL = "infergrade.livecodebench"
_CPUS, _MEMORY, _PROCESSES = 2, 4 * 2**30, 512  # the benchmark's own text names 4 GB
# The one folder a pass can write in holds the harness's logs and its cache of the panel's rows: some hundred megabytes.
_FOLDER_BYTES, _FOLDER_ENTRIES, _LOOK_SECONDS = 4 * 2**30, 200_000, 2.0
# macOS: how long Runner tries to end what a problem's program left running, for one round and in all.
_ROUNDS, _ROUND_SECONDS, _TEARDOWN_SECONDS = 10, 5.0, 20.0
_LOOKS = 10  # how many looks in a row have to find nothing
_INSIDE = Path("/opt/evalscope")  # the harness's environment in the container
_PORT = 8000  # in the container or in Linux's own sandbox, which have a network of their own with nothing on it
# What the harness's runner does for every program: a process of its own and a channel to it. A sandbox that
# forbids this would fail every program, and the harness would record each as a wrong answer.
_CANARY = ("import multiprocessing as m\n"
           "if __name__ == '__main__':\n"
           "    c = m.get_context('spawn'); manager = c.Manager(); found = manager.list()\n"
           "    p = c.Process(target=found.append, args=(1,)); p.start(); p.join(30)\n"
           "    raise SystemExit(0 if list(found) == [1] else 1)\n")
# What the harness does with its settings before it tests a program (EvalScope 1.16.0, config.py dump_yaml): it writes
# `task_config.yaml` in a temporary folder `.task-config-…` inside the `configs` folder of its working folder, and moves
# the file into `configs` with `os.replace`. A sandbox that refuses this fails every problem, after the model has answered
# all of them. These lines do exactly that, in the settings folder that they are given (the pass's own, which is not there
# yet), and leave nothing behind. With "copied" as a second word they run after `_COPIES_INSTEAD` and also check its limits:
# a move that is not of the settings must still be refused as the kernel refuses it, and a copy that fails halfway (the
# file may not grow past a limit that is set for that moment) must leave the settings that were there and the new ones as
# they were.
_SETTINGS, _TEMPORARY = "task_config.yaml", ".task-config-"
_MOVE_TRIED = r"""
import errno, os, shutil, sys, tempfile

configs, copied, name = sys.argv[1], sys.argv[2:] == ["copied"], %r
harness = os.path.dirname(configs)
target, made = os.path.join(configs, name), [folder for folder in (configs, harness) if not os.path.lexists(folder)]
os.makedirs(configs, exist_ok=True)


def read(path):
    with open(path) as handle:
        return handle.read()


def tried():
    with tempfile.TemporaryDirectory(prefix=%r, dir=configs) as temporary:
        with open(os.path.join(temporary, name), "w") as handle:
            handle.write("first")
        os.replace(os.path.join(temporary, name), target)
    if read(target) != "first" or os.listdir(configs) != [name]:
        return "the settings that were moved are not the ones that were written"
    if not copied:
        return None
    other = tempfile.mkdtemp(prefix="tried-", dir=os.path.dirname(harness))
    try:
        for folder in ("one", "two"):
            os.mkdir(os.path.join(other, folder))
        with open(os.path.join(other, "one", "summary.txt"), "w") as handle:
            handle.write("stays")
        try:
            os.replace(os.path.join(other, "one", "summary.txt"), os.path.join(other, "two", "summary.txt"))
            refused = None
        except OSError as error:
            refused = error.errno
        if refused != errno.EXDEV or read(os.path.join(other, "one", "summary.txt")) != "stays" or os.listdir(os.path.join(other, "two")):
            return "a move that is not of the harness's settings was not refused as the kernel refuses it"
    finally:
        shutil.rmtree(other, ignore_errors=True)
    import resource
    temporary = tempfile.mkdtemp(prefix=%r, dir=configs)
    try:
        with open(os.path.join(temporary, name), "w") as handle:
            handle.write("second" * 16384)
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (4096, hard))
        try:
            os.replace(os.path.join(temporary, name), target)
            failed = None
        except OSError as error:
            failed = error.errno
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        if (failed != errno.EFBIG or read(target) != "first" or read(os.path.join(temporary, name)) != "second" * 16384
                or sorted(os.listdir(configs)) != sorted([name, os.path.basename(temporary)])):
            return "a copy of the settings that failed halfway did not leave both files as they were"
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return None


try:
    problem = tried()
finally:
    if os.path.lexists(target):
        os.remove(target)
    for folder in made:
        os.rmdir(folder)
sys.exit(problem)
""" % (_SETTINGS, _TEMPORARY, _TEMPORARY)
# Linux's own sandbox on a kernel with Landlock version 1 (Linux 5.13 to 5.18, which is Ubuntu 22.04 as shipped). There the
# kernel lets a confined process move or link nothing into another folder, also not between two folders that it may write
# in (landlock(7): "In ABI v1, linking and moving of files between different directories is always forbidden"), and answers
# EXDEV, as for a move to another disk.
#
# These lines run in the harness's own Python before the harness, with the pass's settings folder as their first word. After
# them `os.rename` and `os.replace` still ask the kernel first, and act on one refusal only: EXDEV for the move of the
# harness's settings into that folder. Which move that is, is decided by all of this together:
#   - the settings folder is the one that the lane named on the command line, resolved once, before the harness runs. Nothing
#     that the harness or a program does later changes it, and it is not read from the environment or from a file;
#   - the target is the file `task_config.yaml` directly in that folder, with every link on the way resolved, and is a plain
#     file or not there;
#   - the source is a plain file `task_config.yaml` directly in a folder `.task-config-…` that lies directly in that folder,
#     with every link resolved: a link in the place of the file or of its folder is no match;
#   - the paths were given as names, not relative to an open folder.
# For that move the file is copied under another name in the settings folder, the copy gets the mode and times, is moved
# onto the target inside that folder, which that kernel allows, so the settings are there whole or not at all, and the
# original is removed. If anything fails before the copy is in place, the copy is removed and the error is raised: the
# settings that were there and the new ones are as they were. The copy is said on stderr, which is the pass's log.
# Every other EXDEV is raised as the kernel gave it, and nothing is copied or removed: also a move of another file, to another
# folder, or of the same name elsewhere. Nothing else is changed: no file of the harness, no rule of the sandbox. The programs
# are tested in processes that the harness starts afresh (`spawn`), and those do not have these lines. A program could not
# gain by them anyway: they copy nothing that it could not copy itself, inside the one folder that it may write in.
MOVES, MOVED, COPIED = "moves_between_folders", "moved_by_the_kernel", "copied_where_the_kernel_refuses"
_COPIES_INSTEAD = r"""
import errno, os, shutil, stat, sys, tempfile

_CONFIGS, _NAME, _FOLDER = os.path.realpath(sys.argv[1]), %r, %r


def _the_settings(src, dst, src_dir_fd, dst_dir_fd):
    # (the settings file to copy, where it belongs), or None for every move that is not the harness's settings into their folder.
    if src_dir_fd is not None or dst_dir_fd is not None:
        return None
    try:
        source, target = os.path.abspath(os.fsdecode(src)), os.path.abspath(os.fsdecode(dst))
        folder = os.path.realpath(os.path.dirname(source))
        if (os.path.basename(source) != _NAME or os.path.basename(target) != _NAME or os.path.realpath(os.path.dirname(target)) != _CONFIGS
                or os.path.dirname(folder) != _CONFIGS or not os.path.basename(folder).startswith(_FOLDER)):
            return None
        source, target = os.path.join(folder, _NAME), os.path.join(_CONFIGS, _NAME)
        if not stat.S_ISREG(os.lstat(source).st_mode) or (os.path.lexists(target) and not stat.S_ISREG(os.lstat(target).st_mode)):
            return None
        return source, target
    except (OSError, TypeError, ValueError):
        return None


def _copying(plain):
    def move(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        try:
            return plain(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        except OSError as refused:
            found = _the_settings(src, dst, src_dir_fd, dst_dir_fd) if refused.errno == errno.EXDEV else None
            if not found:
                raise
            source, target = found
            handle, copy = tempfile.mkstemp(prefix=".copied-", dir=_CONFIGS)
            try:
                with os.fdopen(handle, "wb") as written, os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), "rb") as original:
                    shutil.copyfileobj(original, written)
                shutil.copystat(source, copy)
                plain(copy, target)
            except BaseException:
                try:
                    os.unlink(copy)
                except OSError:
                    pass
                raise
            os.unlink(source)
            sys.stderr.write("infergrade: the kernel refused to move the harness's settings %%s into their folder (EXDEV), so they were copied there and the original removed\n" %% source)
    return move


os.rename, os.replace = _copying(os.rename), _copying(os.replace)
""" % (_SETTINGS, _TEMPORARY)
# And then the harness, as `python -m` runs it: the module named after the settings folder, as the main program, with the rest as its arguments.
_THEN_THE_HARNESS = "import runpy\ndel sys.argv[:2]\nrunpy.run_module(sys.argv[0], run_name='__main__', alter_sys=True)\n"
# Every installed file except compiled copies, which hold build times.
_CONTENTS = (
    "import hashlib,os\nfound=[]\n"
    "for top in ('/usr/local','/opt/evalscope','/opt/infergrade'):\n"
    "  for folder,_,names in os.walk(top):\n"
    "    for name in names:\n"
    "      path=os.path.join(folder,name)\n"
    "      if not name.endswith('.pyc'):\n"
    "        body=os.readlink(path).encode() if os.path.islink(path) else open(path,'rb').read()\n"
    "        found.append(path+' '+hashlib.sha256(body).hexdigest())\n"
    "print(hashlib.sha256('\\n'.join(sorted(found)).encode()).hexdigest())"
)
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# Pinned parts --------------------------------------------------------------------------

def _resources() -> Path:
    return lane._resources() / "livecodebench"


def load_pins() -> Dict[str, Any]:
    return lane._load(_resources() / "pins.json")


def definition_sha256() -> str:
    """Every file that decides what the sandbox is: the profile, the container's recipe, what runs inside, and the lock it installs."""
    files = {path.name: lane._sha256_file(path) for path in _resources().iterdir() if path.is_file()}
    return lane._digest({**files, "lock": lane.harness_pins(lane.load_pins(), "evalscope")["lock_sha256"]})


def kind() -> str:
    """Which sandbox this machine uses: macOS's own, Linux's own where the machine allows it, and otherwise a container."""
    if os.environ.get(CHOICE) == DOCKER:
        return DOCKER
    if os.environ.get(CHOICE):
        raise lane.HarnessError("%s can only be %s" % (CHOICE, DOCKER))
    if platform.system() == "Darwin":
        return MACOS
    return LINUX if confine_linux.available()[0] else DOCKER


def _own_way() -> str:
    """What to say beside a missing container on a Linux machine that refused its own sandbox."""
    if os.environ.get(CHOICE) or platform.system() != "Linux":
        return ""
    return ". This machine refused its own sandbox (%s). %s" % (confine_linux.available()[1], OWN_WAY)


def _copies() -> bool:
    """Whether Linux's own sandbox moves nothing between folders here, by the Landlock version that this kernel reports: version 1 does not."""
    return confine_linux.landlock_abi()[0] == 1


def _start_copying(command: List[str], configs: Path) -> List[str]:
    """The harness's own command line, started by `_COPIES_INSTEAD` for the settings folder `configs`. Only the form that the lane gives the harness is taken."""
    if command[1:3] != ["-I", "-m"] or len(command) < 4:
        raise lane.HarnessError("the harness is not started as a Python module, so it cannot be started where the kernel moves no file between folders")
    return [command[0], "-I", "-c", _COPIES_INSTEAD + _THEN_THE_HARNESS, str(configs), *command[3:]]


def _settings_folder(place: Mapping[str, Any]) -> Path:
    """Where the harness of a pass saves its settings, as seen from inside: `configs` in the working folder that `grade` gives it."""
    return place["work"] / "harness" / "configs"


def folder(cache: Path) -> Path:
    return cache / ("livecodebench-" + definition_sha256()[:12])


def image() -> str:
    return "infergrade-livecodebench:" + definition_sha256()[:12]


def _docker(*arguments: str, timeout: float = 120) -> str:
    try:
        done = subprocess.run(["docker", *arguments], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        raise lane.HarnessError("LiveCodeBench's sandbox needs Docker here, which did not answer (%s)" % type(error).__name__) from None
    if done.returncode:
        raise lane.HarnessError("docker %s failed: %s" % (arguments[0], done.stderr.strip()[-600:]))
    return done.stdout.strip()


def prepare(cache: Path, harness: Path) -> Optional[Path]:
    """Build the container here and check what is in it. macOS's own sandbox needs no preparation."""
    if kind() != DOCKER:
        print("nothing to build: this machine's own sandbox works (%s) and is the one a run uses. A container is only built where it does not, or with %s=%s" % (
            kind(), CHOICE, DOCKER), file=sys.stderr, flush=True)
        return None
    pins, home = load_pins(), folder(cache)
    lock = lane._resources() / lane.harness_pins(lane.load_pins(), "evalscope")["lock_file"]
    with file_lock(cache / "prepare.lock", blocking=False, busy_message="Another harness preparation is running."):
        _docker("version")
        home.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(home), prefix="build-") as context:
            for name in ("Dockerfile", "replay_and_grade.py"):
                shutil.copyfile(_resources() / name, Path(context) / name)
            locked = lock.read_text(encoding="utf-8")
            (Path(context) / "evalscope.lock.txt").write_text(locked, encoding="utf-8")
            (Path(context) / "build-tools.txt").write_text(lane._lock_entry(locked, "setuptools"), encoding="utf-8")
            _docker("build", "--quiet", "--build-arg", "BASE=" + pins["base_image"], "--tag", image(), context, timeout=3600)
        image_id, architecture = _docker("image", "inspect", "--format", "{{.Id}} {{.Architecture}}", image()).split()
        contents = _docker("run", "--rm", "--network", "none", "--read-only", "--pull", "never", image(), "python", "-I", "-c", _CONTENTS, timeout=600)
        if contents != pins["contents_sha256"].get(architecture):
            raise lane.HarnessError("the container built for %s does not hold the pinned files (found %s)" % (architecture, contents))
        lane.write_json_atomic(str(home / "ready.json"), {"image_id": image_id, "architecture": architecture, "contents_sha256": contents})
    return home


def verified(cache: Path, harness: Path) -> Dict[str, Any]:
    """Identity of the sandbox, for the run's identity. Refuses a machine that has none."""
    if kind() == MACOS:
        if not os.access(SANDBOX_EXEC, os.X_OK):
            raise lane.HarnessError("LiveCodeBench's sandbox needs %s, which this Mac does not have" % SANDBOX_EXEC)
        return {"sandbox": {"kind": MACOS, "instances": INSTANCES, "definition_sha256": definition_sha256(), "profile_sha256": lane._sha256_file(_resources() / "macos.sb")}}
    if kind() == LINUX:
        # Only there, so that a run on a kernel that moves files itself keeps its exact fields.
        return {"sandbox": {"kind": LINUX, "instances": INSTANCES, "definition_sha256": definition_sha256(), "confine_sha256": lane._sha256_file(Path(confine_linux.__file__)),
                            **({MOVES: COPIED} if _copies() else {})}}
    home = folder(cache)
    try:
        ready = lane._load(home / "ready.json")
    except (OSError, ValueError):
        raise lane.HarnessError("LiveCodeBench's sandbox is a container here, and it is not prepared; %s. That needs Docker%s" % (PREPARE, _own_way())) from None
    try:
        found = _docker("image", "inspect", "--format", "{{.Id}}", image())
    except lane.HarnessError as error:
        raise lane.HarnessError("LiveCodeBench's container is not available; start Docker or %s (%s)%s" % (PREPARE, error, _own_way())) from None
    if found != ready["image_id"]:
        raise lane.HarnessError("LiveCodeBench's container was replaced; %s" % PREPARE)
    offered = json.loads(_docker("info", "--format", "{{json .}}"))
    if (offered.get("NCPU") or 0) < _CPUS or (offered.get("MemTotal") or 0) < _MEMORY:
        raise lane.HarnessError("LiveCodeBench's container needs %d processors and 4 GB of memory, and Docker offers %s and %d MB" % (
            _CPUS, offered.get("NCPU"), (offered.get("MemTotal") or 0) // 2**20))
    return {"sandbox": {"kind": DOCKER, "instances": INSTANCES, "definition_sha256": definition_sha256(), "contents_sha256": ready["contents_sha256"], "architecture": ready["architecture"]}}


# Pass 1: the relay -----------------------------------------------------------------------

def _stand_in(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """What the harness gets in place of the server's answer: a placeholder as the reply, and the answer's length, ending and name.

    Built from named fields only. An answer can carry what the model wrote in more places than its message: token by
    token beside their probabilities, in an older `text` field, or in a server's own copy of the whole reply.
    """
    def word(value: Any, default: Any) -> Any:  # a short name that the server chose, never text of a reply
        return value if isinstance(value, str) and re.fullmatch(r"[\w.:/@+-]{1,200}", value) else default
    used = answer.get("usage") if isinstance(answer.get("usage"), dict) else {}
    counted = {name: used[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens") if type(used.get(name)) is int}
    choices = [{"index": place, "finish_reason": word(choice.get("finish_reason"), None), "message": {"role": "assistant", "content": PLACEHOLDER}}
               for place, choice in enumerate(answer["choices"])]
    return {"id": word(answer.get("id"), ""), "object": "chat.completion", "created": answer["created"] if type(answer.get("created")) is int else 0,
            "model": word(answer.get("model"), ""), "choices": choices, **({"usage": counted} if counted else {})}


def _is_answer(found: Any) -> bool:
    return isinstance(found, dict) and isinstance(found.get("choices"), list) and bool(found["choices"]) and all(
        isinstance(choice, dict) and isinstance(choice.get("message"), dict) for choice in found["choices"])


@contextlib.contextmanager
def _at_once(_connection: Any) -> Iterator[None]:
    yield None


@contextlib.contextmanager
def relay(upstream: str, kept: Path, silent_seconds: float, turn: Callable[[Any], Any] = _at_once) -> Iterator[str]:
    """A loopback address that the harness takes for the model server. Yields its base URL.

    Requests go on unchanged. A chat answer is appended to `kept` whole and returned with a placeholder as its reply.
    Anything else comes back as the server gave it. A streamed chat is refused, because its pieces could not be replaced.

    The harness continues an interrupted run only against the address it started with, so the port is kept beside
    the answers and used again.

    `turn` is for a server that several benchmarks share (public_harness_queue.py): a chat request goes on when it has its turn.
    """
    target = urllib.parse.urlsplit(upstream)
    root, written = "%s://%s" % (target.scheme, target.netloc), threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def reply(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            with contextlib.suppress(OSError):  # the harness may have given up on this request
                self.wfile.write(body)

        def passed_on(self, body: Optional[bytes]) -> None:
            if body is None or not self.path.split("?")[0].endswith("/chat/completions"):
                return self.pass_one(body, None)
            with turn(self.connection) as mine:
                self.pass_one(body, mine)

        def pass_one(self, body: Optional[bytes], mine: Any) -> None:
            chat = body is not None and self.path.split("?")[0].endswith("/chat/completions")
            asked = None
            if body is not None and not chat:  # another way to ask the model, whose answer would reach the harness as it is
                return self.reply(404, json.dumps({"error": {"message": "the relay passes on chat completions only"}}).encode())
            if chat:
                try:
                    asked = json.loads(body)
                    said = lcb.sent_digest(asked["messages"])
                except (ValueError, KeyError, TypeError):
                    asked = said = None
                if not isinstance(asked, dict) or said is None or asked.get("stream"):
                    return self.reply(400, json.dumps({"error": {"message": "the relay passes on whole chat requests only, not streamed or malformed ones"}}).encode())
            headers = {name: self.headers[name] for name in ("Content-Type", "Authorization") if self.headers.get(name)}
            started = time.monotonic()
            try:
                with _OPENER.open(urllib.request.Request(root + self.path, data=body, headers=headers, method=self.command), timeout=silent_seconds + 30) as answer:
                    code, kind, data = answer.status, answer.headers.get("Content-Type") or "application/json", answer.read()
            except urllib.error.HTTPError as error:
                with error:
                    return self.reply(error.code, error.read(), error.headers.get("Content-Type") or "application/json")
            except OSError as error:
                return self.reply(502, json.dumps({"error": {"message": "the model server did not answer the relay: %s" % type(error).__name__}}).encode())
            seconds = time.monotonic() - started
            if chat and code == 200:
                try:
                    found = json.loads(data)
                except ValueError:
                    found = None
                if not _is_answer(found):  # nothing the harness could read a reply from, and nothing to keep
                    return self.reply(502, json.dumps({"error": {"message": "the model server's answer is not a chat completion"}}).encode())
                with written, kept.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"sent_sha256": said, "seconds": round(seconds, 3), "response": found}, ensure_ascii=False) + "\n")
                if mine:
                    mine.answered(data)
                data = json.dumps(_stand_in(found)).encode()
            self.reply(code, data, kind)

        def do_POST(self) -> None:
            with contextlib.suppress(ConnectionError):  # the harness hung up while its question waited for its turn
                self.passed_on(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

        def do_GET(self) -> None:
            self.passed_on(None)

        def log_message(self, *_args: Any) -> None:
            pass

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 128  # the default of 5 resets connections when a run's questions arrive together

    kept.touch(mode=0o600)
    lane._trim_partial_line(kept)  # a Runner that was killed while it wrote left half a line, and the next answer would be lost in it
    place = kept.with_name(HEARD)
    port = lane._load(place)["port"] if place.is_file() else 0
    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError:
        raise lane.HarnessError("port %d, which this run must reuse, is taken; try again later" % port) from None
    lane.write_json_atomic(str(place), {"port": server.server_address[1]})
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d%s" % (server.server_address[1], target.path.rstrip("/"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def kept_answers(path: Path, recorded: Mapping[str, str] = {}) -> Dict[str, Dict[str, Any]]:
    """What the harness said -> the model server's answer to it that the harness recorded, by the answer's `id`.

    A question can be asked twice: after a silence the harness asks again while a server with several places still
    writes the first answer, and that one can arrive last. So "the last answer" is not always the recorded one.
    `recorded` says which `id` the harness saved for a question. Without one, the last answer it is.
    """
    answers: Dict[str, Dict[str, Any]] = {}
    for row in lane._jsonl(path):
        said = row.get("sent_sha256")
        if isinstance(said, str) and _is_answer(row.get("response")) and (not recorded.get(said) or row["response"].get("id") == recorded[said]):
            answers[said] = row
    return answers


def recorded_ids(first: Path, label: str, panel: Mapping[str, Any]) -> Dict[str, str]:
    """What the harness said -> the `id` of the answer that the first pass's log holds for it. The relay passes the server's `id` on."""
    found: Dict[str, str] = {}
    for path in lane._native_files(first, "predictions", label, panel["benchmark"]):
        for row in lane._jsonl(path):
            name, place = (row.get("model_output") or {}).get("id"), row.get("index")
            if isinstance(name, str) and name and type(place) is int and 0 <= place < len(panel["sent_sha256"]):
                found[panel["sent_sha256"][place]] = name
    return found


def _name(place: int) -> str:
    """The folder of one problem's sandbox and of its logs: its place in the panel."""
    return "%03d" % place


def kept_logs(private: Path, label: str, panel: Mapping[str, Any]) -> List[Path]:
    """The first pass's own logs, the kept answers, and each problem's logs from its own sandbox. A regrade checks that none of them changed."""
    second = [path for place in range(len(panel["item_ids"])) for path in lane.native_logs(private / "harness" / _name(place), label, lcb.part(panel, place))]
    return [*lane.native_logs(private / COLLECT, label, panel), private / REPLIES, *second]


# What a run says about its items ---------------------------------------------------------------

def _reply(answer: Mapping[str, Any]) -> Dict[str, Any]:
    message, used = answer["choices"][0]["message"], answer.get("usage") if isinstance(answer.get("usage"), dict) else {}
    text = message.get("content") if isinstance(message.get("content"), str) else ""
    thinking = next((message[name] for name in ("reasoning_content", "reasoning") if isinstance(message.get(name), str) and message[name]), "")  # as the harness reads it
    ending = answer["choices"][0].get("finish_reason")
    return {"text": text, "thinking": thinking, "ending": {"length": "max_tokens"}.get(ending, ending),
            "input_tokens": used.get("prompt_tokens"), "output_tokens": used.get("completion_tokens")}


def collected(first: List[Mapping[str, Any]], panel: Mapping[str, Any], answers: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The first pass's items, with what the model really replied and no grade.

    The harness saw placeholders, so its grades and its notes on them mean nothing. Length, time and ending are the
    harness's own record of the server's answer, and must be what the kept answer says.
    """
    items = []
    for index, before in enumerate(first):
        item = {name: value for name, value in before.items() if name not in ("code_found", "program_ended", "grader_failed")}
        if "output_tokens" in item:
            answer = answers.get(panel["sent_sha256"][index])
            if answer is None:
                raise lane.HarnessError("the harness has a reply to item %s that the relay never kept" % item["item_id"])
            reply = _reply(answer["response"])
            # An ending that the harness does not know is no finished reply anyway, and the lane never counts it.
            if (item["output_tokens"], item["input_tokens"]) != (reply["output_tokens"], reply["input_tokens"]) or (
                    item["finish_reason"] in lane._ANSWERED and item["finish_reason"] != reply["ending"]):
                raise lane.HarnessError("the kept reply to item %s is not the one the harness recorded" % item["item_id"])
            item.update(status="ungraded", scores=None, empty_answer=not reply["text"].strip(), reasoning_characters=len(reply["thinking"]),
                        inline_think_tag="<think>" in reply["text"] or "</think>" in reply["text"], reply_sha256=hashlib.sha256(reply["text"].encode()).hexdigest())
        items.append(item)
    return items


def graded(asked: List[Mapping[str, Any]], second: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The second pass's grades for the first pass's replies. Time is the first pass's: the second only repeats."""
    items = []
    for before, after in zip(asked, second):
        if "output_tokens" not in before or "output_tokens" not in after:
            items.append(dict(before))
            continue
        same = ("reply_sha256", "output_tokens", "input_tokens", "finish_reason", "empty_answer")
        if any(before[name] != after[name] for name in same):
            raise lane.HarnessError("the grading pass did not see the kept reply to item %s" % before["item_id"])
        items.append({**after, "seconds": before["seconds"]})
    return items


def items(private: Path, label: str, panel: Mapping[str, Any], rows: List[Mapping[str, Any]], token_cap: int, second: Optional[Path] = None) -> List[Dict[str, Any]]:
    """One outcome per scheduled item, from both passes. Without a finished second pass nothing has a grade."""
    asked = collected(lane.ingest(private / COLLECT, label, panel, rows, token_cap), panel, kept_answers(private / REPLIES, recorded_ids(private / COLLECT, label, panel)))
    second = second or private / "harness"
    if not second.is_dir():
        return asked
    # Each problem was graded by a start of the harness that knew no other problem, so each has logs of its own.
    after = [lane.ingest(second / _name(place), label, lcb.part(panel, place), rows[place:place + 1], token_cap)[0] for place in range(len(panel["item_ids"]))]
    try:
        problems = lane._load(second / PROBLEMS) if (second / PROBLEMS).is_file() else {}
    except (OSError, ValueError):
        raise lane.HarnessError("the grading pass's note on problems without a grade cannot be read") from None
    return [{**lcb.without_the_untested(item), **({"sandbox_problem": problems[_name(place)]} if _name(place) in problems else {})} for place, item in enumerate(graded(asked, after))]


# Pass 2: the sandbox ----------------------------------------------------------------------

def _run_id(private: Path) -> str:
    return hashlib.sha256(str(private.resolve()).encode()).hexdigest()[:16]


def _remove_containers(run_id: str) -> None:
    """Only those of this run folder. `docker run --rm` removes its own, unless Runner was killed."""
    try:
        found = _docker("ps", "-aq", "--filter", "label=%s=%s" % (_LABEL, run_id)).split()
        if found:
            _docker("rm", "-f", "-v", *found)
    except lane.HarnessError as error:
        print("warning: a LiveCodeBench container may still be running; see `docker ps --filter label=%s` (%s)" % (_LABEL, error), file=sys.stderr, flush=True)


def _noted(private: Path) -> List[str]:
    """The folders of grading passes that this run folder still has to remove."""
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
        found = lane._load(private / PLACE)["scratch"]
        return [place for place in ([found] if isinstance(found, str) else found) if isinstance(place, str)]
    return []


def _remove(place: Path) -> None:
    """Remove a pass's folder. A program can take away the permissions of what it wrote; they are ours to give back first. No link is followed."""
    todo = [str(place)]
    while todo:
        with contextlib.suppress(OSError):
            here = todo.pop()
            os.chmod(here, 0o700, follow_symlinks=False)
            with os.scandir(here) as found:
                todo.extend(entry.path for entry in found if entry.is_dir(follow_symlinks=False))
    shutil.rmtree(str(place), ignore_errors=True)


def clean(private: Path, chosen: Optional[str] = None) -> List[str]:
    """Remove what earlier grading passes of this run folder left behind, also one that was killed. Returns what could not be removed.

    A folder that will not go stays on record, so that the next pass or regrade tries again and nobody has to find it.
    """
    record, left = private / PLACE, []
    if (chosen or kind()) == DOCKER:  # first, so that nothing writes in the folder any more
        _remove_containers(_run_id(private))
    for noted in _noted(private):
        place = Path(noted)
        # Only a folder that this code made: its name says so, and it sits where such folders are made.
        if place.name.startswith("ig-lcb-") and place.parent in (Path("/private/tmp"), private.resolve()):
            if place.is_dir() and not place.is_symlink():
                _remove(place)
            if os.path.lexists(str(place)):
                left.append(noted)
    if left:
        lane.write_json_atomic(str(record), {"scratch": left})
        print("warning: a LiveCodeBench pass's folder could not be removed and will be tried again: %s" % ", ".join(left), file=sys.stderr, flush=True)
    else:
        with contextlib.suppress(OSError):
            record.unlink()
    return left


def profile(work: Path, port: int, readable: List[Path]) -> str:
    """macOS's sandbox rules for one grading pass: one folder to write in, one loopback port, and nothing to read but the system's folders and what the harness is made of."""
    quoted = [str(path) for path in (work, *readable)]
    if any('"' in path or "\\" in path or "\n" in path for path in quoted):
        raise lane.HarnessError("a folder name with quotes or backslashes cannot be written into the sandbox's rules")
    reads = "".join('(allow file-read* (subpath "%s"))\n' % path for path in quoted[1:])
    return (_resources() / "macos.sb").read_text(encoding="utf-8").replace("@WORK@", quoted[0]).replace("@PORT@", str(port)).replace(";; @READABLE@\n", reads)


def _real_folders(path: Path) -> List[Path]:
    """Every folder that holds a link on the way from `path` to what it names, and last the real path itself.

    A sandbox that shows only named folders has to be given each of them, or the way breaks in the middle: uv, for one,
    reaches its Pythons through a folder that is itself a link to the real one.
    """
    todo, holders = Path(os.path.abspath(path)), []
    for _ in range(64):
        at = Path(todo.parts[0])
        for place, part in enumerate(todo.parts[1:], 1):
            step = at / part
            if step.is_symlink():
                holders.append(at)
                todo = Path(os.path.normpath(os.path.join(str(at), os.readlink(str(step))))).joinpath(*todo.parts[place + 1:])
                break
            at = step
        else:
            return [*holders, at]
    raise lane.HarnessError("the harness's Python is behind a ring of links")


def interpreter_folders(home: Path) -> List[Path]:
    """Every folder the harness's Python needs to start, besides the harness itself: where its links lead through and where it is installed."""
    way = _real_folders(home / "venv/bin/python")
    found = [*way[:-1], way[-1].parents[1]]
    with contextlib.suppress(OSError, StopIteration):  # the environment also names its Python's folder in words
        named = next(line.split("=", 1)[1].strip() for line in (home / "venv/pyvenv.cfg").read_text(encoding="utf-8").splitlines() if line.split("=")[0].strip() == "home")
        way = _real_folders(Path(named))
        found += [*way[:-1], way[-1].parent]
    # Never the home folder or anything above it: a link that sits there is no reason to show all of it to the programs.
    return list(dict.fromkeys(folder for folder in found if not Path.home().resolve().is_relative_to(folder)))


def _readable(home: Path, scratch: Path, links: bool = False) -> List[Path]:
    """What the harness is made of, and the pass's own files. With `links`, also every folder that a link to its Python leads through."""
    python = Path(os.path.realpath(home / "venv/bin/python"))
    return list(dict.fromkeys([home.resolve(), (home / "venv").resolve(), python.parents[1], *(interpreter_folders(home) if links else []), _resources().resolve(), scratch]))


def _confined(chosen: str, home: Path, private: Path, scratch: Path, work: Path, where: Optional[str] = None) -> Dict[str, Any]:
    """How to start something in the sandbox: the words that come before a command, its surroundings, and the paths as seen from inside."""
    if chosen == MACOS:
        port = lane._free_port()
        (scratch / "rules.sb").write_text(profile(work, port, _readable(home, scratch)), encoding="utf-8")
        return {"kind": chosen, "before": [SANDBOX_EXEC, "-f", str(scratch / "rules.sb")], "env": lane.harness_env(home, work / "home", {"TMPDIR": str(work / "tmp")}),
                "cwd": work / "cwd", "home": home, "dataset": scratch / "dataset", "work": work, "replies": scratch / "replies.json",
                "launcher": _resources() / "replay_and_grade.py", "port": port}
    if chosen == LINUX:
        # Everything the harness is made of that is no system folder. Inside, the folders are where they are outside, the
        # network is the sandbox's own loopback, and /tmp is its own and short enough for the runner's socket files.
        python = Path(os.path.realpath(home / "venv/bin/python"))
        # Only the folders that it is given exist inside, so it needs each one that a link leads through. System folders are there already.
        readable = [folder for folder in _readable(home, scratch, links=True) if folder.parts[1] not in confine_linux.SYSTEM_FOLDERS]
        before = confine_linux.command_prefix(write=[work], read=readable, level="full", max_processes=_PROCESSES, tmpfs_mb=1024, python=str(python))
        return {"kind": chosen, "before": before, "env": lane.harness_env(home, work / "home", {"TMPDIR": "/tmp"}), "cwd": work / "cwd", "home": home, "dataset": scratch / "dataset",
                "work": work, "replies": scratch / "replies.json", "launcher": _resources() / "replay_and_grade.py", "port": _PORT, "copies": _copies()}
    # A Docker configuration without the user's registry logins.
    (scratch / "docker").mkdir(exist_ok=True)
    (scratch / "docker/config.json").write_text(json.dumps({}))
    where = where or os.environ.get("DOCKER_HOST") or _docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")  # asked once for a pass
    user = (os.getuid(), os.getgid()) if os.getuid() else (65534, 65534)
    if not os.getuid():  # root's files would be out of reach for the unprivileged user in the container
        for path in (scratch / "replies.json", scratch / "dataset", *(scratch / "dataset").rglob("*")):
            path.chmod(0o755 if path.is_dir() else 0o644)
        for path in (work, *work.iterdir()):
            path.chmod(0o777)
    inside = {"HOME": "/work/home", "TMPDIR": "/tmp", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
              "DO_NOT_TRACK": "1", "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"}
    before = ["docker", "run", "--rm", "--label", "%s=%s" % (_LABEL, _run_id(private)), "--pull", "never", "--network", "none", "--read-only",
              "--user", "%d:%d" % user, "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", str(_PROCESSES),
              "--memory", str(_MEMORY), "--memory-swap", str(_MEMORY), "--cpus", str(_CPUS), "--tmpfs", "/tmp:rw,exec,nosuid,size=1g",
              "--volume", "%s:/work" % work, "--volume", "%s:/data:ro" % (scratch / "dataset"), "--volume", "%s:/replies.json:ro" % (scratch / "replies.json"),
              "--workdir", "/work/cwd", *[word for name, value in inside.items() for word in ("--env", "%s=%s" % (name, value))], image()]
    return {"kind": chosen, "before": before, "env": lane._base_env({"HOME": str(work / "home"), "DOCKER_CONFIG": str(scratch / "docker"), "DOCKER_HOST": where}),
            "cwd": scratch, "home": _INSIDE, "dataset": Path("/data"), "work": Path("/work"), "replies": Path("/replies.json"),
            "launcher": Path("/opt/infergrade/replay_and_grade.py"), "port": _PORT}


def _under_rules(work: Path) -> Callable[[int], bool]:
    """macOS: the question whether the process with some PID runs under the rules of the pass whose writable folder is `work`.

    The system says of any process whether it is in a sandbox and what that sandbox allows. The rules of a pass are the
    only ones that allow writing in this one folder and refuse it in the folder above.
    """
    try:
        allowed = ctypes.CDLL("/usr/lib/libsandbox.1.dylib").sandbox_check
    except (OSError, AttributeError) as error:
        raise lane.HarnessError("cannot tell whether programs of a pass are still running (%s)" % type(error).__name__) from None
    allowed.restype, allowed.argtypes = ctypes.c_int, [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]

    def asked(*given: Any) -> int:
        answer = allowed(*given)
        if answer not in (0, 1):
            raise lane.HarnessError("cannot tell whether programs of a pass are still running (sandbox_check)")
        return int(answer)
    path, quiet = 1, 0x40000000  # SANDBOX_FILTER_PATH, SANDBOX_CHECK_NO_REPORT
    inside, above = (ctypes.c_char_p(str(place).encode()) for place in (work, work.parent))
    return lambda pid: (pid != os.getpid() and asked(pid, None, 0) == 1 and asked(pid, b"file-write-data", path | quiet, inside) == 0
                        and asked(pid, b"file-write-data", path | quiet, above) == 1)


def programs_left(work: Path) -> List[int]:
    """macOS: the processes that still run under the rules of the pass whose writable folder is `work`. Only looks.

    The harness's process group is ended with the pass, but a program can start a process in a session of its own, and
    that one stays. It cannot leave the sandbox, though. So this finds them whatever they did to their names, groups or
    environment.
    """
    owned = _under_rules(work)
    try:
        # Asked here and not of `ps`, and each process is looked at right away, in the system's own order, which begins with the
        # newest. A program whose processes each live for some milliseconds and start the next was never seen by way of `ps`.
        room = 1 << 17  # more than there can be PIDs
        listed = (ctypes.c_int * room)()
        count = ctypes.CDLL("/usr/lib/libproc.dylib").proc_listallpids(listed, ctypes.sizeof(listed))
        if not 0 < count < room:
            raise OSError("proc_listallpids")
    except (OSError, AttributeError) as error:
        raise lane.HarnessError("cannot tell whether programs of a pass are still running (%s)" % type(error).__name__) from None
    return sorted({listed[place] for place in range(count) if owned(listed[place])})


def _anything_left(work: Path) -> List[int]:
    """What is left, where nothing counts only if several looks in a row found nothing: one look can miss a process that started while it listed them."""
    for _ in range(_LOOKS):
        left = programs_left(work)
        if left:
            return left
        time.sleep(0.005)
    return []


def _outlived(work: Path, seconds: float = 5.0) -> List[int]:
    """What is still running a few seconds after a pass ended. Processes on their way out get that long. One that was seen counts until it has ended."""
    until = time.monotonic() + seconds
    held: Dict[int, Optional[_Process]] = {}
    while True:
        found = _anything_left(work)
        _keep(held, found)
        _drop_the_gone(held)
        left = sorted({*found, *held})
        if not left or time.monotonic() > until:
            return left
        time.sleep(0.25)


class _ProcessInfo(ctypes.Structure):
    """macOS's `struct proc_bsdinfo` (<sys/proc_info.h>, 136 bytes), and after it `struct proc_uniqidentifierinfo` (56 bytes, in XNU's source and not in the SDK)."""
    _fields_ = [*((name, ctypes.c_uint32) for name in ("flags", "status", "xstatus", "pid", "ppid", "uid", "gid", "ruid", "rgid", "svuid", "svgid", "reserved")),
                ("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32),
                *((name, ctypes.c_uint32) for name in ("nfiles", "pgid", "pjobc", "tdev", "tpgid")), ("nice", ctypes.c_int32),
                ("start_tvsec", ctypes.c_uint64), ("start_tvusec", ctypes.c_uint64),
                ("uuid", ctypes.c_uint8 * 16), ("unique", ctypes.c_uint64), ("parent_unique", ctypes.c_uint64), ("version", ctypes.c_uint32), ("parent_version", ctypes.c_uint32),
                ("reserved_2", ctypes.c_uint64), ("reserved_3", ctypes.c_uint64)]


class _Process(NamedTuple):
    """One process, and no other that has its PID later. `version` is the kernel's count beside the PID, new with every process and every program that one
    starts to run in its place. `unique` is the kernel's number for the process, never given twice while the system runs."""
    pid: int
    version: int
    unique: int
    start: Tuple[int, int]


def _libproc() -> Any:
    return ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def _identity(pid: int) -> Optional[_Process]:
    """macOS: which process has this PID now. None if there is none, and one that has ended and was not collected by its parent yet runs nothing and is none
    either. OSError if the system does not say, and then it is not signalled."""
    try:
        ask = _libproc().proc_pidinfo
    except AttributeError:
        raise OSError("this system has no proc_pidinfo") from None
    ask.restype, ask.argtypes = ctypes.c_int, [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    found = _ProcessInfo()
    ctypes.set_errno(0)
    size = ask(pid, 18, 0, ctypes.byref(found), ctypes.sizeof(found))  # PROC_PIDT_BSDINFOWITHUNIQID
    if size <= 0 and ctypes.get_errno() == errno.ESRCH:
        return None
    if size != ctypes.sizeof(found) or found.pid != pid or not (found.version and found.unique and found.start_tvsec):
        raise OSError("the system does not say which process %d is" % pid)
    return _Process(pid, found.version, found.unique, (found.start_tvsec, found.start_tvusec))


def _signal_exactly(process: _Process) -> int:
    """macOS: SIGKILL to this process and no other. 0 if it was sent, ESRCH if no process has this PID with this version, or another error number.

    There is no look first and signal then: the kernel finds the process by PID and version in the call that signals it, so a
    PID that went to another process is refused there, however late that happened. It reads only these two fields of the token.
    OSError where the system has no such call.
    """
    try:
        send = _libproc().proc_signal_with_audittoken
    except AttributeError:
        raise OSError("this system has no proc_signal_with_audittoken") from None
    send.restype, send.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_int]
    token = (ctypes.c_uint32 * 8)(0, 0, 0, 0, 0, process.pid, 0, process.version)  # audit_token_t: the sixth is the PID, the last its version
    return int(send(ctypes.byref(token), int(signal.SIGKILL)))


def _signals_are_exact() -> bool:
    """Whether this Mac's kernel really refuses a wrong version and takes the right one, tried on a process of Runner's own.

    The call is in Apple's headers without documentation, so it is not relied on before it was seen to do this here. The process ends by itself in any case.
    """
    try:
        mine = subprocess.Popen(["/bin/sleep", "3"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    try:
        found = _identity(mine.pid)
        if found is None or _signal_exactly(found._replace(version=found.version ^ 1)) != errno.ESRCH:
            return False
        time.sleep(0.05)
        return mine.poll() is None and _signal_exactly(found) == 0 and mine.wait(2) == -signal.SIGKILL
    except (OSError, subprocess.TimeoutExpired):
        return False
    finally:
        mine.wait()


def _end_exactly(process: _Process, owned: Callable[[int], bool]) -> bool:
    """End this one process if it is under the problem's rules. False if it was not signalled.

    Why this can reach no other process. `process` was identified before this. Then the system is asked whether its PID is under
    the problem's rules. Then the kernel signals the PID only if it still has the version from before. If it has, the same
    process held the PID throughout, so the answer was about it. If not, nothing is signalled. Never a group, and there is no
    other way in which a leftover is signalled.
    """
    return process.pid > 1 and owned(process.pid) and _signal_exactly(process) == 0


def _keep(held: Dict[int, Optional[_Process]], pids: Iterable[int]) -> None:
    """Note which process each of these PIDs is, until it is known to be gone. None: the system did not say which."""
    for pid in pids:
        try:
            now = _identity(pid)
        except OSError:
            held.setdefault(pid, None)
        else:
            held.pop(pid, None)  # what was noted before has ended, or is this one
            if now is not None:
                held[pid] = now


def _drop_the_gone(held: Dict[int, Optional[_Process]]) -> None:
    """Forget a process only when the system says that it has ended: nothing has its PID, or a process with another number of its own has it."""
    for pid, process in list(held.items()):
        try:
            now = _identity(pid)
        except OSError:
            continue
        if now is None or (process is not None and now.unique != process.unique):
            del held[pid]


def _end_leftovers(work: Path, found: List[int]) -> Tuple[List[int], List[int]]:
    """macOS: end what a problem's program left running, and what that started meanwhile. (every PID seen, those that may still run).

    Every process that was found is kept until the system says that it has ended. That a look finds nothing under the
    problem's rules is no word on it: a look that fails is answered like one at a process that is not under them. One that is
    no longer found is not signalled again, only waited for.
    """
    owned, until = _under_rules(work), time.monotonic() + _TEARDOWN_SECONDS
    seen: List[int] = []
    held: Dict[int, Optional[_Process]] = {}
    for _ in range(_ROUNDS):
        seen += [pid for pid in found if pid not in seen]
        try:
            _keep(held, found)
            for pid in found:
                process = held.get(pid)
                if process is not None:
                    with contextlib.suppress(OSError):  # not signalled, so it stays among those that may still run
                        _end_exactly(process, owned)
            wait = min(until, time.monotonic() + _ROUND_SECONDS)
            _drop_the_gone(held)
            while held and time.monotonic() < wait:
                time.sleep(0.05)
                _drop_the_gone(held)
            found = _anything_left(work)
        except lane.HarnessError:  # nobody can say any more what runs
            return seen, seen
        if not (found or held) or time.monotonic() >= until:
            break
    seen += [pid for pid in found if pid not in seen]
    return seen, [pid for pid in seen if pid in found or pid in held]


def _clear(private: Path, work: Path, name: str) -> bool:
    """macOS: look for what the program of problem `name` left running when its sandbox had ended, and end it. True if there was anything.

    lane.CleanupUnconfirmed, with the PIDs, if some of it may still run or nobody can tell.
    """
    left: List[int] = []
    why = None
    try:
        left = _outlived(work)
        if not left:
            return False
        seen, alive = _end_leftovers(work, left)
    except lane.HarnessError as error:
        seen, alive, why = left, left, str(error)
    if alive:
        said = ("LiveCodeBench stopped here and has no score, because the program of problem %s left %d process(es) running that Runner could not end for certain, "
                "and they are yours to check and end: PID %s" % (name, len(alive), ", ".join(map(str, alive))))
    elif why:
        said = "LiveCodeBench stopped here and has no score, because Runner %s after the program of problem %s was tested" % (why, name)
    else:
        said = ("%d process(es) that the program of problem %s started outlived its test: PID %s. None of them runs any more: Runner ended what had not ended by itself. "
                "Nothing was read from that problem's folder, so it has no grade." % (len(seen), name, ", ".join(map(str, seen))))
        print(said, file=sys.stderr, flush=True)
    try:
        with (private / LOG).open("a", encoding="utf-8") as log:
            log.write(said + "\n")
    finally:  # a full disk does not take this stop's place
        if alive or why:
            raise lane.CleanupUnconfirmed(said, alive)
    return True


def _need_exact_signals() -> None:
    """macOS: refuse before any program starts if what one leaves running could not be ended safely."""
    if not _signals_are_exact():
        raise lane.HarnessError("this Mac does not let Runner end one exact process and no other (proc_signal_with_audittoken), so what a program leaves running could not be "
                                "ended, and no program that a model wrote is started")


def folder_problem(work: Path, most_bytes: int = _FOLDER_BYTES, most_entries: int = _FOLDER_ENTRIES) -> Optional[str]:
    """Whether the programs filled the one folder they can write in. Nothing in it is followed.

    None of the three sandboxes can give that folder a size of its own, so the lane looks at it while a pass runs.
    """
    size = entries = 0
    todo = [str(work)]
    while todo:
        try:
            with os.scandir(todo.pop()) as found:
                for entry in found:
                    entries += 1
                    with contextlib.suppress(OSError):
                        if entry.is_dir(follow_symlinks=False):
                            todo.append(entry.path)
                        else:
                            size += entry.stat(follow_symlinks=False).st_blocks * 512
                    if size > most_bytes or entries > most_entries:
                        return "sandbox_folder_over_limit"
        except OSError:
            continue  # gone while it was looked at
    return None


def _pass_folder(chosen: str, private: Path) -> Path:
    """A new folder for one pass. Each sandbox of the pass gets a folder of its own in it. `clean` removes it."""
    # macOS limits the path of the socket that the runner's processes talk over to 104 bytes, so the folder's name is short.
    scratch = Path(tempfile.mkdtemp(prefix="ig-lcb-", dir="/private/tmp" if chosen == MACOS else str(private.resolve()))).resolve()
    lane.write_json_atomic(str(private / PLACE), {"scratch": [*_noted(private), str(scratch)]})
    return scratch


def _instance(scratch: Path, name: str) -> Path:
    """The folder of one sandbox: what it may read, and `work`, the one folder it may write in."""
    folder = scratch / name
    for part in (".", "dataset", "work", "work/home", "work/tmp", "work/cwd"):
        (folder / part).mkdir(mode=0o700)
    (folder / "replies.json").write_text("{}", encoding="utf-8")
    return folder


def _write_parts(home: Path, panel: Mapping[str, Any], folders: Mapping[int, Path]) -> None:
    """Each problem's row alone, where its own start of the harness reads it. The whole panel is checked against its pin on the way."""
    key, source = lane._ROW_ID[panel["benchmark"]], home / "scorers" / panel["benchmark"] / panel["dataset"]["file"]
    targets = {}
    for place, folder in folders.items():
        target = folder / "dataset" / lcb.data_file()
        target.parent.mkdir(exist_ok=True, mode=0o700)
        (folder / "dataset/README.md").write_text(lcb.card(), encoding="utf-8")
        targets[str(place)] = str(target)
    done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", lcb.PARTS, str(source), key, json.dumps(panel["item_ids"]), json.dumps(targets)],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    found = done.stdout.split()
    if done.returncode or len(found) != 2 or not found[0].isdigit():
        raise lane.HarnessError("the panel's data could not be read")
    if int(found[0]) != panel["dataset"]["rows"] or found[1] != panel["rows_sha256"]:
        raise lane.HarnessError("the panel's rows differ from the pinned rows")


def _started(place: Mapping[str, Any], command: List[str]) -> List[str]:
    """Every word that starts a command the way a pass starts the harness: in the sandbox, by the pass's launcher, beside the server that repeats."""
    return [*place["before"], str(place["home"] / "venv/bin/python"), "-I", str(place["launcher"]), str(place["replies"]), str(place["port"]), "--", *command]


def _try(place: Mapping[str, Any]) -> None:
    """Start the harness's own Python in the sandbox the way the benchmark's runner starts a program, and then the way a pass starts the
    harness, to save settings exactly as the harness does: the same file name, from a temporary folder of the same name, into the pass's
    own settings folder, by the same call. Where files are copied (`_COPIES_INSTEAD`), also that nothing but that move is copied and that a
    copy which fails leaves both files as they were. Refuses a sandbox in which any of it fails."""
    python = str(place["home"] / "venv/bin/python")

    def inside(words: List[str]) -> Any:
        try:
            return subprocess.run(words, env=place["env"], cwd=str(place["cwd"]), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as error:
            raise lane.HarnessError("the sandbox could not be started (%s)" % type(error).__name__) from None
    able = inside([*place["before"], python, "-I", "-c", _CANARY])
    if able.returncode:
        raise lane.HarnessError("the sandbox does not let the harness run programs, so nothing can be graded in it: %s" % (able.stderr.strip() or able.stdout.strip())[-400:])
    copies = bool(place.get("copies"))
    moved = inside(_started(place, [python, "-I", "-c", (_COPIES_INSTEAD if copies else "") + _MOVE_TRIED, str(_settings_folder(place)), "copied" if copies else "moved"]))
    if moved.returncode:
        # Never an instruction to change the machine. On Linux the container is the other way, and the words name it.
        other = "" if place.get("kind") != LINUX else " This kernel reports Landlock version %d. %s: %s, then set %s=%s" % (
            confine_linux.landlock_abi()[0], OWN_WAY, PREPARE, CHOICE, DOCKER)
        raise lane.HarnessError("the sandbox does not let the harness save its settings the way it does before it tests a program, by moving the file into the folder "
                                "above it, so nothing can be graded in it: %s.%s" % ((moved.stderr.strip() or moved.stdout.strip())[-400:], other))


def ready(home: Path, private: Path) -> Optional[Dict[str, Any]]:
    """Try the sandbox before the first question of a LiveCodeBench run is asked, so that a machine on which no program could be tested costs
    that benchmark no model time. A run of several benchmarks comes here when it comes to LiveCodeBench, after the benchmarks before it.

    The harness's own Python is started inside as in a pass, and saves settings there as the harness does. On macOS a process is also
    started under a pass's rules and looked for, because a pass's grades are only read when that search can be trusted. Before all
    that, Runner has to be able to end what a program leaves running.

    What comes back is for the run's record of this attempt, and only Linux's own sandbox has something to say: the Landlock
    version that the kernel reported, and whether files are moved between folders by the kernel or copied.
    """
    chosen = kind()
    if chosen == MACOS:
        _need_exact_signals()
    clean(private, chosen)
    scratch = _pass_folder(chosen, private)
    try:
        folder = _instance(scratch, "try")
        work = folder / "work"
        place = _confined(chosen, home, private, folder, work)
        _try(place)
        if chosen == MACOS:
            waits = subprocess.Popen([*place["before"], "/bin/sleep", "30"], env=place["env"], cwd=str(place["cwd"]), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                until = time.monotonic() + 10
                while programs_left(work) != [waits.pid]:
                    if time.monotonic() > until or waits.poll() is not None:
                        raise lane.HarnessError("this Mac does not say which processes are under a sandbox's rules, so a pass's leftovers could not be found")
                    time.sleep(0.1)
            finally:
                waits.kill()  # the one process started here, by its own handle
                waits.wait()
        return {"kind": LINUX, "landlock_abi": confine_linux.landlock_abi()[0], MOVES: COPIED if place["copies"] else MOVED} if chosen == LINUX else None
    finally:
        clean(private, chosen)


class _NotPlain(Exception):
    """Something in a pass's folder is not the plain file or folder that the harness writes there."""


def _plain(top: Path, parts: List[str], most: int) -> bytes:
    """One file below `top`, read without following a link anywhere on the way. `top` itself is checked too.

    The folder was writable for the programs. So every step is opened relative to the step before and refused if it
    is a link, and the file must be a regular one with one name and no more than `most` bytes: a link to a private
    file would otherwise be copied into the run, and a link to an endless device would be read without end.
    """
    opened = []
    try:
        try:
            opened.append(os.open(str(top), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
            for part in parts[:-1]:
                opened.append(os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=opened[-1]))
            opened.append(os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=opened[-1]))
        except OSError as error:
            raise _NotPlain("%s: %s" % ("/".join(parts), type(error).__name__)) from None
        found = os.fstat(opened[-1])
        if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1 or found.st_size > most:
            raise _NotPlain("%s is no plain file of a sensible size" % "/".join(parts))
        with os.fdopen(opened.pop(), "rb") as handle:
            data = handle.read(most + 1)
        if len(data) > most:
            raise _NotPlain("%s grew while it was read" % "/".join(parts))
        return data
    finally:
        for descriptor in opened:
            os.close(descriptor)


def take(source: Path, target: Path, label: str, most: int) -> Optional[str]:
    """Bring the two logs that the lane reads out of a finished pass's folder, and nothing else. A reason if they are not there as plain files.

    This runs outside the sandbox on a folder that the programs could write in. Nothing in it is followed, listed or trusted.
    """
    wanted = [[kind, label, lcb.log_name()] for kind in ("predictions", "reviews")]
    try:
        logs = [_plain(source, parts, most) for parts in wanted]
    except _NotPlain as error:
        print("the grading pass's logs cannot be taken: %s" % error, file=sys.stderr, flush=True)
        return "grading_left_no_plain_logs"
    for parts, data in zip(wanted, logs):
        place = target.joinpath(*parts)
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(data)
    return None


def _most(private: Path) -> int:
    """The largest log a pass can honestly leave: each reply is in a log a few times, beside the questions."""
    return 64 * 2**20 + 8 * (private / REPLIES).stat().st_size


def _test_one(chosen: str, private: Path, place: Mapping[str, Any], command: List[str], work: Path, target: Path, label: str, name: str,
              watch: Callable[[Any], Optional[str]]) -> Any:
    """One problem's program in a sandbox of its own. (why the whole pass has to stop, why this problem has no grade): at most one of the two.

    lane.CleanupUnconfirmed if something that the program started may still run (macOS): then no other program is tested.
    """
    full: List[str] = []
    look = chosen == MACOS and work.is_dir()
    left = False
    try:
        with lane.leashed(_started(place, command), place["env"], private / LOG, place["cwd"]) as process:
            ended = threading.Event()

            def guard() -> None:
                while not ended.wait(_LOOK_SECONDS):
                    if folder_problem(work):
                        full.append("sandbox_folder_over_limit")
                        with contextlib.suppress(OSError):
                            process.stdin.close()  # the leash ends this sandbox
                        return
            looking = threading.Thread(target=guard, daemon=True)
            looking.start()
            try:
                reason = watch(process)
            finally:
                ended.set()
                looking.join()
        # Nothing is read from a sandbox's folder while a process that was started in it may still be alive. A container is
        # removed with all of them, and Linux's own sandbox ends them with its first process. On macOS they are looked for and ended,
        # also when the pass has to stop.
        if chosen == DOCKER:
            _remove_containers(_run_id(private))
        if look:
            left = _clear(private, work, name)
    except lane.CleanupUnconfirmed:
        raise
    except BaseException:  # Ctrl-C or an error, wherever it came, also in the middle of `_clear`: what the program left is ended before Runner goes on or exits
        if look:
            try:
                _clear(private, work, name)  # what it cannot confirm takes the place of the Ctrl-C or the error: the caller has to stop for more than that
            except lane.CleanupUnconfirmed:
                raise
            except BaseException as error:
                raise lane.CleanupUnconfirmed("LiveCodeBench stopped here and has no score, because Runner was stopped again (%s) before it knew whether the program of "
                                              "problem %s left anything running" % (type(error).__name__, name)) from None
        raise
    if reason:
        return reason, None
    if left:
        return None, "program_left_a_process_running"
    if full:
        return None, full[0]
    if process.returncode:
        return None, "grading_failed"
    return None, take(work / "harness", target, label, _most(private))


def grade(home: Path, private: Path, panel: Mapping[str, Any], label: str, request: Mapping[str, Any], target: Path,
          watch: Callable[[Any], Optional[str]]) -> Optional[str]:
    """The second pass: for each problem, the harness and a repeating server in a sandbox of that problem's own. None if it finished and `target` holds its logs.

    The harness is started once for each problem, with a dataset of that one row and the one kept answer. So a program
    finds nothing of another problem: not its tests, not its program, not its grade. The logs of a problem are taken out
    when its sandbox has ended and before the next one starts, into a folder named for the problem's place.

    `watch` waits for a process and returns why the pass had to stop, if it had to. A pass that did not finish leaves no
    logs. A problem whose sandbox gave nothing that could be taken has no grade, and `target` says why in a note; if that
    is so for every problem, it was not one program's doing and the pass has failed. If something that a program started may
    still run, no further problem is tested and lane.CleanupUnconfirmed names its PID. On a Mac where that could not be ended
    safely, no program is started at all.
    """
    chosen = kind()
    if chosen == MACOS:
        _need_exact_signals()
    request = {name: value for name, value in request.items() if name != "concurrency"}  # how many were asked at once is no matter here: one problem, one sandbox
    clean(private, chosen)
    shutil.rmtree(str(target), ignore_errors=True)
    answers = kept_answers(private / REPLIES, recorded_ids(private / COLLECT, label, panel))
    places = [place for place, said in enumerate(panel["sent_sha256"]) if said in answers]
    scratch = _pass_folder(chosen, private)
    problems: Dict[str, str] = {}
    try:
        folders = {place: _instance(scratch, _name(place)) for place in places}
        _write_parts(home, panel, folders)
        where = None
        for count, place in enumerate(places):
            folder, said, name = folders[place], panel["sent_sha256"][place], _name(place)
            work = folder / "work"
            (folder / "replies.json").write_text(json.dumps({said: answers[said]["response"]}, ensure_ascii=False), encoding="utf-8")
            inside = _confined(chosen, home, private, folder, work, where)
            where = inside["env"].get("DOCKER_HOST")
            if not count:
                _try(inside)
            command = lane.harness_command(inside["home"], request, lcb.part(panel, place), "http://127.0.0.1:%d/v1" % inside["port"], inside["dataset"], inside["work"] / "harness")
            if inside.get("copies"):  # Linux's own sandbox on a kernel that moves nothing between folders
                command = _start_copying(command, _settings_folder(inside))
            try:
                reason, problem = _test_one(chosen, private, inside, command, work, target / name, label, panel["item_ids"][place], watch)
            except lane.CleanupUnconfirmed:
                shutil.rmtree(str(target), ignore_errors=True)
                raise
            if reason:
                shutil.rmtree(str(target), ignore_errors=True)
                return reason
            if problem:
                problems[name] = problem
            _remove(folder)
        if problems and len(problems) == len(places):
            shutil.rmtree(str(target), ignore_errors=True)
            return problems[_name(places[0])] if len(set(problems.values())) == 1 else "grading_failed"
        target.mkdir(parents=True, exist_ok=True)
        if problems:
            lane.write_json_atomic(str(target / PROBLEMS), problems)
        return None
    finally:
        clean(private, chosen)


@contextlib.contextmanager
def _sigterm_unwinds() -> Iterator[None]:
    """Let SIGTERM end Runner by way of its own cleanup, where it would end it on the spot. A caller that takes the signal itself keeps it."""
    def stop(*_args: Any) -> None:
        raise SystemExit(128 + signal.SIGTERM)

    mine = threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    if mine:
        signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        if mine:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)


def regrade(home: Path, private: Path, scratch: Path, panel: Mapping[str, Any], label: str, identity: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The second pass again, on the kept answers. No model. What comes back is the grade of every item, or why its own sandbox gave none this time."""
    cap, rows = identity["limits"]["output_tokens_per_item"], lane.read_rows(home, panel)

    def watch(process: Any) -> Optional[str]:
        try:
            process.wait(lcb.regrade_seconds(panel))
        except subprocess.TimeoutExpired:
            return "out_of_time"
        return None

    # One at a time: a second regrade of this run would take the first one's sandbox for a forgotten one.
    with file_lock(private / "grading.lock", blocking=False, busy_message="This run is being regraded already."), _sigterm_unwinds():
        reason = grade(home, private, panel, label, lane._asked(identity), scratch / "harness", watch)
    if reason:
        raise lane.HarnessError("the harness could not regrade the kept replies (%s); see private/%s" % (reason, LOG))
    return [item["scores"] or ({lane.NOT_REGRADABLE: item["sandbox_problem"]} if item.get("sandbox_problem") else {})
            for item in items(private, label, panel, rows, cap, scratch / "harness")]
