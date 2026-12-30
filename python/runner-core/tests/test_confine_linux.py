"""Tests for the Linux confinement wrapper.

Most of these run a small Python program inside the confinement and have it
try to break each rule; the test then looks from outside at what changed.
They are skipped on other systems. A level that the machine cannot provide is
skipped as well, unless INFERGRADE_CONFINE_EXPECT names what must work here:
"full" (both levels), "reduced" (the reduced level only, and the full level
must be refused) or "none".
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import errno
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, "python/runner-core/src")
from infergrade import confine_linux

LINUX = sys.platform.startswith("linux")
EXPECTED = os.environ.get("INFERGRADE_CONFINE_EXPECT", "")

PRELUDE = r"""
import json, os, sys
given = json.loads(sys.argv[1])
results = {}
def attempt(action, *arguments):
    try:
        action(*arguments)
    except BaseException as error:
        return "%s: %s" % (type(error).__name__, error)
    return "done"
def write(path, text="changed", mode="w"):
    with open(path, mode) as handle:
        handle.write(text)
def read(path):
    with open(path) as handle:
        return handle.read()
"""
EPILOGUE = "\nprint(json.dumps(results))\n"


MACHINES = ("x86_64", "aarch64")


def run_filter(program, machine, number, arguments=(), arch=None):
    """Run a classic BPF seccomp program the way the kernel would. Returns the action."""
    data = {0: number, 4: confine_linux._AUDIT_ARCH[MACHINES.index(machine)] if arch is None else arch}
    for index in range(6):
        value = arguments[index] if index < len(arguments) else 0
        data[16 + 8 * index] = value & 0xFFFFFFFF  # the low half, as on a little-endian machine
    accumulator, position = 0, 0
    for _ in range(len(program) + 1):
        code, if_true, if_false, k = program[position]
        position += 1
        if code == 0x20:
            accumulator = data[k]
        elif code == 0x15:
            position += if_true if accumulator == k else if_false
        elif code == 0x35:
            position += if_true if accumulator >= k else if_false
        elif code == 0x45:
            position += if_true if accumulator & k else if_false
        elif code == 0x06:
            return k
        else:
            raise AssertionError("unexpected instruction %#x" % code)
    raise AssertionError("the program did not return")


class FilterTests(unittest.TestCase):
    """The seccomp program itself, for both architectures. Runs on any system."""

    ALLOW = 0x7FFF0000
    REFUSE = 0x00050000 | errno.EPERM
    NO_SUCH_CALL = 0x00050000 | errno.ENOSYS
    KILL = 0x80000000

    def each(self):
        for machine in MACHINES:
            for level in ("full", "reduced"):
                yield machine, level, confine_linux.seccomp_filter(level, machine)

    def action(self, program, machine, name, *arguments):
        number = confine_linux._SYSCALLS[name][MACHINES.index(machine)]
        return run_filter(program, machine, number, arguments)

    def test_refuses_exactly_the_listed_calls(self):
        for machine, level, program in self.each():
            arch = MACHINES.index(machine)
            self.assertLess(len(program), 4096)
            for code, if_true, if_false, k in program:
                self.assertLess(max(if_true, if_false), 256)
            names = confine_linux.DENIED_ALWAYS + (confine_linux.DENIED_REDUCED if level == "reduced" else ())
            refused = {confine_linux._SYSCALLS[name][arch] for name in names} - {None}
            looked_into = {confine_linux._SYSCALLS[rule[0]][arch] for rule in confine_linux.rules(level)}
            self.assertGreater(len(refused), 3)
            for number in set(range(0, 600)) - looked_into:
                expected = self.REFUSE if number in refused else self.ALLOW
                self.assertEqual(run_filter(program, machine, number), expected, (machine, level, number))

    def test_looks_at_the_ioctl_request(self):
        for machine, level, program in self.each():
            refused = confine_linux.IOCTLS_ALWAYS + (confine_linux.IOCTLS_REDUCED if level == "reduced" else ())
            for request in refused:
                self.assertEqual(self.action(program, machine, "ioctl", 0, request), self.REFUSE)
                # The kernel reads only the low half of the request.
                self.assertEqual(self.action(program, machine, "ioctl", 0, request | (1 << 40)), self.REFUSE)
            for request in (0x5401, 0x5413, 0x541B) + (confine_linux.IOCTLS_REDUCED if level == "full" else ()):
                self.assertEqual(self.action(program, machine, "ioctl", 0, request), self.ALLOW)

    def test_looks_at_the_kind_of_socket(self):
        unix, inet, inet6, netlink, packet, tipc, alg, vsock = 1, 2, 10, 16, 17, 30, 38, 40
        for machine, level, program in self.each():
            for family in (unix, inet, inet6, netlink):
                expected = self.ALLOW if level == "full" else self.REFUSE
                self.assertEqual(self.action(program, machine, "socket", family), expected, (level, family))
            for family in (0, packet, tipc, alg, vsock, 45, 255):
                self.assertEqual(self.action(program, machine, "socket", family), self.REFUSE, (level, family))
            stream, datagram, sequenced, no_block, close_on_exec = 1, 2, 5, 0x800, 0x80000
            for kind in (stream, stream | no_block, stream | close_on_exec, stream | no_block | close_on_exec):
                self.assertEqual(self.action(program, machine, "socketpair", unix, kind), self.ALLOW)
            # A datagram pair can send to any named socket on the machine: not at the reduced level.
            for kind in (datagram, datagram | close_on_exec, sequenced, 0):
                expected = self.REFUSE if level == "reduced" else self.ALLOW
                self.assertEqual(self.action(program, machine, "socketpair", unix, kind), expected, (level, kind))
            for family in (0, inet, tipc):
                self.assertEqual(self.action(program, machine, "socketpair", family, stream), self.REFUSE)

    def test_refuses_a_user_namespace_inside(self):
        new_user, new_net, thread_flags, child_signal = 0x10000000, 0x40000000, 0x003D0F00, 17
        for machine, level, program in self.each():
            self.assertEqual(self.action(program, machine, "unshare", new_user), self.REFUSE)
            self.assertEqual(self.action(program, machine, "unshare", new_user | new_net), self.REFUSE)
            self.assertEqual(self.action(program, machine, "unshare", new_net), self.ALLOW)  # the kernel refuses it
            self.assertEqual(self.action(program, machine, "clone", child_signal), self.ALLOW)
            self.assertEqual(self.action(program, machine, "clone", thread_flags), self.ALLOW)
            self.assertEqual(self.action(program, machine, "clone", new_user | child_signal), self.REFUSE)
            # clone3 takes its flags in memory, where a filter cannot look: the C library falls back to clone.
            self.assertEqual(self.action(program, machine, "clone3"), self.NO_SUCH_CALL)

    def test_reduced_level_refuses_a_signal_to_everyone(self):
        for machine, level, program in self.each():
            expected = self.REFUSE if level == "reduced" else self.ALLOW
            self.assertEqual(self.action(program, machine, "kill", -1, 15), expected)
            for target in (0, 1, 4321, -4321):
                self.assertEqual(self.action(program, machine, "kill", target, 15), self.ALLOW)

    def test_reduced_level_leaves_limits_and_priority_of_the_caller_only(self):
        for machine, level, program in self.each():
            other = self.REFUSE if level == "reduced" else self.ALLOW
            for name in ("prlimit64", "sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr"):
                self.assertEqual(self.action(program, machine, name, 0), self.ALLOW, name)
                self.assertEqual(self.action(program, machine, name, 4321), other, name)
            self.assertEqual(self.action(program, machine, "setpriority", 0, 0, 5), self.ALLOW)
            self.assertEqual(self.action(program, machine, "setpriority", 0, 4321, 5), other)
            self.assertEqual(self.action(program, machine, "setpriority", 2, 0, 5), other)  # all of the user's
            self.assertEqual(self.action(program, machine, "ioprio_set", 1, 0), self.ALLOW)
            self.assertEqual(self.action(program, machine, "ioprio_set", 1, 4321), other)
            self.assertEqual(self.action(program, machine, "ioprio_set", 3, 0), other)

    def test_kills_calls_made_another_way(self):
        for level in ("full", "reduced"):
            x86 = confine_linux.seccomp_filter(level, "x86_64")
            arm = confine_linux.seccomp_filter(level, "aarch64")
            self.assertEqual(run_filter(x86, "x86_64", 41, arch=0x40000003), self.KILL)  # the 32-bit way
            self.assertEqual(run_filter(x86, "x86_64", 0x40000000 + 41), self.KILL)  # the x32 way
            self.assertEqual(run_filter(arm, "aarch64", 198, arch=0x40000028), self.KILL)  # 32-bit ARM

    def test_reduced_level_refuses_every_way_to_change_metadata_or_open_a_socket(self):
        for name in ("socket", "connect", "fchmodat", "fchmodat2", "fchownat", "utimensat", "fsetxattr"):
            self.assertIn(name, confine_linux.DENIED_REDUCED)
        for name in ("io_uring_setup", "bpf"):
            self.assertIn(name, confine_linux.DENIED_ALWAYS)

    def test_numbers_exist_for_both_architectures(self):
        for name, numbers in confine_linux._SYSCALLS.items():
            self.assertEqual(len(numbers), 2, name)
        # The old calls that take a path alone do not exist on aarch64.
        for name in ("chmod", "chown", "lchown", "utime", "utimes", "futimesat"):
            self.assertIsNone(confine_linux._SYSCALLS[name][1], name)


class PrefixTests(unittest.TestCase):
    """The argument list a caller puts in front of a command. Runs on any system."""

    def test_names_the_file_and_ends_with_the_separator(self):
        prefix = confine_linux.command_prefix(write=["/a"], read=["/b", "/c"], max_processes=8, max_memory_mb=512)
        self.assertEqual(prefix[:3], [sys.executable, "-I", os.path.abspath(confine_linux.__file__)])
        self.assertEqual(prefix[-1], "--")
        self.assertEqual(prefix[prefix.index("--write") + 1], "/a")
        self.assertEqual([prefix[i + 1] for i, word in enumerate(prefix) if word == "--read"], ["/b", "/c"])
        self.assertEqual(prefix[prefix.index("--max-processes") + 1], "8")
        self.assertEqual(prefix[prefix.index("--level") + 1], "full")

    def test_other_python_and_levels(self):
        self.assertEqual(confine_linux.command_prefix(python="/opt/py", level="best")[0], "/opt/py")
        with self.assertRaises(ValueError):
            confine_linux.command_prefix(level="strict")

    def test_the_trial_runs_the_interpreter_itself_and_not_a_link_to_it(self):
        """With a Python that uv manages, an environment's `python` links through an alias folder that is not inside the confinement.

        The trial then said "command not found inside the confinement", and the machine counted as one without its own sandbox.
        """
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder:
            folder = os.path.realpath(folder)
            real = os.path.join(folder, "uv/python/cpython-3.12.9-linux-x86_64-gnu/bin/python3.12")
            os.makedirs(os.path.dirname(real))
            os.makedirs(os.path.join(folder, "venv/bin"))
            open(real, "w").close()
            os.symlink("cpython-3.12.9-linux-x86_64-gnu", os.path.join(folder, "uv/python/cpython-3.12-linux-x86_64-gnu"))
            os.symlink(os.path.join(folder, "uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"), os.path.join(folder, "venv/bin/python"))
            done = mock.Mock(returncode=0, stdout=b"confined", stderr=b"")
            with mock.patch.object(sys, "platform", "linux"), mock.patch.object(sys, "executable", os.path.join(folder, "venv/bin/python")), \
                    mock.patch.object(confine_linux, "landlock_abi", return_value=(6, "")), mock.patch("subprocess.run", return_value=done) as started:
                self.assertEqual(confine_linux._try_now("full")[0], True)
            command = started.call_args.args[0]
            self.assertEqual(command[command.index("--") + 1], real)

    def test_a_python_reached_through_links_is_given_each_folder_on_the_way(self):
        """On the rented machines, /usr/local/bin/python3.12 was a link to uv's Python, and 30 tests said "command not found inside the confinement"."""
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder:
            folder = os.path.realpath(folder)
            real = os.path.join(folder, "share/uv/python/cpython-3.12.9-linux-x86_64-gnu")
            os.makedirs(os.path.join(real, "bin"))
            os.makedirs(os.path.join(folder, "local/bin"))
            open(os.path.join(real, "bin/python3.12"), "w").close()
            os.symlink("cpython-3.12.9-linux-x86_64-gnu", os.path.join(folder, "share/uv/python/cpython-3.12-linux-x86_64-gnu"))
            os.symlink(os.path.join(folder, "share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"), os.path.join(folder, "local/bin/python3.12"))
            started_as = os.path.join(folder, "local/bin/python3.12")
            self.assertEqual(confine_linux._link_folders(started_as), [os.path.join(folder, "local/bin"), os.path.join(folder, "share/uv/python")])
            self.assertEqual(confine_linux._link_folders(os.path.join(real, "bin/python3.12")), [])
            prefixes = {name: real for name in ("prefix", "base_prefix", "exec_prefix", "base_exec_prefix")}
            with mock.patch.multiple(sys, executable=started_as, **prefixes):
                self.assertEqual(confine_linux._python_folders(), [real, os.path.join(folder, "local/bin"), os.path.join(folder, "share/uv/python")])
                # A link in a system folder needs nothing: those folders are inside already. A link in the home folder does not open the home folder.
                with mock.patch.object(confine_linux, "SYSTEM_FOLDERS", confine_linux.SYSTEM_FOLDERS + (folder.split("/")[1],)):
                    self.assertEqual(confine_linux._python_folders(), [])
                with mock.patch.dict(os.environ, {"HOME": os.path.join(folder, "share/uv/python")}):
                    self.assertEqual(confine_linux._python_folders(), [real, os.path.join(folder, "local/bin")])
            os.symlink("ring-b", os.path.join(folder, "ring-a"))
            os.symlink("ring-a", os.path.join(folder, "ring-b"))
            self.assertEqual(confine_linux._link_folders(os.path.join(folder, "ring-a/python")), [folder])  # ends, and the command is then not found inside

    def test_available_always_answers_with_a_reason(self):
        for reduced_ok in (False, True):
            works, words = confine_linux.available(reduced_ok=reduced_ok)
            self.assertIsInstance(works, bool)
            self.assertTrue(words)
        if not LINUX:
            self.assertEqual(confine_linux.available(), (False, "this only works on Linux"))


@unittest.skipUnless(LINUX, "the confinement is for Linux")
class ExpectationTests(unittest.TestCase):
    """What the machine was said to provide, when the caller said so."""

    def test_levels_are_as_expected(self):
        if not EXPECTED:
            self.skipTest("INFERGRADE_CONFINE_EXPECT is not set")
        full, reduced = confine_linux._try("full"), confine_linux._try("reduced")
        self.assertEqual(full[0], EXPECTED == "full", full[1])
        self.assertEqual(reduced[0], EXPECTED in ("full", "reduced"), reduced[1])
        self.assertEqual(confine_linux.available()[0], EXPECTED == "full")
        self.assertEqual(confine_linux.available(reduced_ok=True)[0], EXPECTED in ("full", "reduced"))

    def test_wrapper_says_why_it_cannot_and_runs_nothing(self):
        works, words = confine_linux._try("full")
        if works:
            self.skipTest("the full level works here")
        with tempfile.TemporaryDirectory() as scratch:
            marker = os.path.join(scratch, "ran")
            command = confine_linux.command_prefix(write=[scratch]) + ["sh", "-c", "echo ran > " + marker]
            done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(done.returncode, confine_linux.EXIT_NOT_CONFINED)
            self.assertIn(b"confine_linux: ", done.stderr)
            self.assertFalse(os.path.exists(marker))
            # "best" falls back to the reduced level, and says so to the command.
            command = confine_linux.command_prefix(write=[scratch], level="best")
            command += ["sh", "-c", "echo $%s" % confine_linux.LEVEL_VARIABLE]
            done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if confine_linux._try("reduced")[0]:
                self.assertEqual((done.returncode, done.stdout.strip()), (0, b"reduced"), done.stderr)
            else:
                self.assertEqual(done.returncode, confine_linux.EXIT_NOT_CONFINED)


def host_address():
    """An address of this machine that is not loopback, if it has one."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # sends nothing: only picks the outgoing address
            address = probe.getsockname()[0]
    except OSError:
        return None
    return None if address.startswith("127.") else address


class Confined(object):
    """Shared by the two levels. Not a TestCase itself."""

    level = ""

    @classmethod
    def setUpClass(cls):
        works, words = confine_linux._try(cls.level)
        if works:
            return
        must_work = EXPECTED == "full" or (EXPECTED == "reduced" and cls.level == "reduced")
        if must_work:
            raise AssertionError("the %s level must work here: %s" % (cls.level, words))
        raise unittest.SkipTest("the %s level does not work here: %s" % (cls.level, words))

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="confine-"))
        self.addCleanup(shutil.rmtree, self.base, True)
        self.scratch = os.path.join(self.base, "scratch")  # --write
        self.shown = os.path.join(self.base, "shown")  # --read
        self.outside = os.path.join(self.base, "outside")  # not given at all
        for folder in (self.scratch, self.shown, self.outside):
            os.mkdir(folder)
            with open(os.path.join(folder, "file"), "w") as handle:
                handle.write("original")
            os.utime(os.path.join(folder, "file"), (1000000000, 1000000000))
        self.given = {
            "scratch": self.scratch, "shown": self.shown, "outside": self.outside,
            "python": sys.executable, "level": self.level,
        }  # fmt: skip

    def prefix(self, **options):
        options.setdefault("write", [self.scratch])
        options.setdefault("read", [self.shown])
        return confine_linux.command_prefix(level=self.level, **options)

    def inside(self, body, given=None, timeout=120, **options):
        """Run a Python program inside the confinement and return what it reports."""
        popen = {name: options.pop(name) for name in ("pass_fds", "env") if name in options}
        data = dict(self.given, **(given or {}))
        command = self.prefix(**options) + [sys.executable, "-I", "-c", PRELUDE + body + EPILOGUE, json.dumps(data)]
        done = subprocess.run(
            command, cwd=self.scratch, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=timeout, **popen
        )  # fmt: skip
        self.assertEqual(done.returncode, 0, done.stderr.decode(errors="replace"))
        return json.loads(done.stdout.decode().strip().splitlines()[-1])

    def outsider(self):
        """A process of the same user that is not confined."""
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], env={"SECRET": "1"})
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def assertRefused(self, results, *names):
        for name in names:
            self.assertNotEqual(results[name], "done", "%s was not refused" % name)

    def assertDone(self, results, *names):
        for name in names:
            self.assertEqual(results[name], "done", name)

    def assertUntouched(self, folder):
        path = os.path.join(folder, "file")
        self.assertEqual(os.listdir(folder), ["file"])
        with open(path) as handle:
            self.assertEqual(handle.read(), "original")
        self.assertEqual(int(os.stat(path).st_mtime), 1000000000)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode) & 0o111, 0)

    # ---- the command is still the command

    def test_status_and_output_are_the_commands_own(self):
        code = "import sys; sys.stdout.write('out'); sys.stderr.write('err'); sys.exit(7)"
        done = subprocess.run(
            self.prefix() + [sys.executable, "-I", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self.assertEqual((done.returncode, done.stdout, done.stderr), (7, b"out", b"err"))
        code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
        done = subprocess.run(self.prefix() + [sys.executable, "-I", "-c", code])
        self.assertEqual(done.returncode, -signal.SIGKILL)

    def test_signals_sent_to_the_wrapper_reach_the_command(self):
        handles = "import signal, sys, time\nsignal.signal(signal.SIGTERM, lambda *a: sys.exit(3))\n"
        waits = "print('ready', flush=True)\ntime.sleep(300)"
        for code, expected in ((handles + waits, 3), ("import time\n" + waits, -signal.SIGTERM)):
            process = subprocess.Popen(self.prefix() + [sys.executable, "-I", "-c", code], stdout=subprocess.PIPE)
            self.addCleanup(process.stdout.close)
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
            self.assertEqual(process.stdout.readline(), b"ready\n")
            process.terminate()
            self.assertEqual(process.wait(30), expected)

    def test_one_signal_to_the_group_stops_everything_inside(self):
        ticks = os.path.join(self.scratch, "ticks")
        code = (
            "import os, subprocess, sys, time\n"
            "tick = 'import time\\nwhile True:\\n    open(%r, \"a\").write(\"x\"); time.sleep(0.02)' % sys.argv[1]\n"
            "subprocess.Popen([sys.executable, '-I', '-c', tick])\n"
            "while not os.path.exists(sys.argv[1]):\n    time.sleep(0.02)\n"
            "print('ready', flush=True)\ntime.sleep(300)\n"
        )
        process = subprocess.Popen(
            self.prefix() + [sys.executable, "-I", "-c", code, ticks], stdout=subprocess.PIPE, start_new_session=True
        )
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.assertEqual(process.stdout.readline(), b"ready\n")
        os.killpg(process.pid, signal.SIGKILL)
        self.assertEqual(process.wait(30), -signal.SIGKILL)
        time.sleep(0.5)
        size = os.path.getsize(ticks)
        self.assertGreater(size, 0)
        time.sleep(0.5)
        self.assertEqual(os.path.getsize(ticks), size, "a process inside is still running")

    def test_command_is_told_the_level(self):
        results = self.inside("results['level'] = os.environ['%s']" % confine_linux.LEVEL_VARIABLE)
        self.assertEqual(results["level"], self.level)

    def test_wrapper_refuses_what_it_cannot_do(self):
        done = subprocess.run(self.prefix(write=[self.base + "/missing"]) + ["true"], stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, confine_linux.EXIT_NOT_CONFINED)
        self.assertIn(b"does not exist", done.stderr)
        done = subprocess.run(self.prefix(write=["/"]) + ["true"], stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, confine_linux.EXIT_NOT_CONFINED)
        done = subprocess.run(self.prefix() + ["no-such-command-anywhere"], stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, confine_linux.EXIT_NOT_FOUND)

    # ---- network

    def network_targets(self, kind):
        # Only expose the addresses being tested. Each socket has its own ephemeral port.
        addresses = {"loopback": "127.0.0.1"}
        host = host_address()
        if host:
            self.assertNotEqual(host, "0.0.0.0")
            addresses["host"] = host
        sockets = []
        targets = {}
        for name, address in addresses.items():
            handle = socket.socket(socket.AF_INET, kind)
            self.addCleanup(handle.close)
            handle.bind((address, 0))
            targets[name] = handle.getsockname()
            sockets.append(handle)
        targets["elsewhere"] = ("192.0.2.1", targets["loopback"][1])
        return targets, sockets

    def test_cannot_connect_out_by_tcp(self):
        targets, listeners = self.network_targets(socket.SOCK_STREAM)
        for listener in listeners:
            listener.listen(8)
            socket.create_connection(listener.getsockname(), timeout=5).close()
            listener.accept()[0].close()
        results = self.inside(
            """
import socket
def connect(address):
    with socket.socket() as handle:
        handle.settimeout(4)
        handle.connect(tuple(address))
for name, address in given["targets"].items():
    results[name] = attempt(connect, address)
""",
            {"targets": targets},
        )
        self.assertRefused(results, *targets)
        # No route at all, not a packet that went unanswered.
        self.assertNotIn("timed out", results["elsewhere"])
        for listener in listeners:
            listener.setblocking(False)
            with self.assertRaises(BlockingIOError):
                listener.accept()

    def test_cannot_send_by_udp_or_other_protocols(self):
        targets, receivers = self.network_targets(socket.SOCK_DGRAM)
        for receiver in receivers:
            receiver.settimeout(1)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                sender.sendto(b"control", receiver.getsockname())
                self.assertEqual(receiver.recvfrom(16)[0], b"control")
        results = self.inside(
            """
import socket
def send(address):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as handle:
        handle.sendto(b"leak", tuple(address))
def make(*kind):
    socket.socket(*kind).close()
for name, address in given["targets"].items():
    results[name] = attempt(send, address)
results["raw"] = attempt(make, socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP)
results["packet"] = attempt(make, socket.AF_PACKET, socket.SOCK_RAW)
def is_up(name):
    import fcntl, struct
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as handle:
        reply = fcntl.ioctl(handle, 0x8913, struct.pack("16sh22x", name.encode(), 0))  # SIOCGIFFLAGS
    return struct.unpack("16sh22x", reply)[1] & 1
if given["level"] == "full":
    results["interfaces up"] = [name for _, name in socket.if_nameindex() if is_up(name)]
""",
            {"targets": targets},
        )
        self.assertRefused(results, "elsewhere", "raw", "packet", *(["host"] if "host" in targets else []))
        for receiver in receivers:
            with self.assertRaises(socket.timeout):
                receiver.recvfrom(16)
        if self.level == "full":
            # A kernel may add unconfigured tunnel devices to a new namespace; none of them is up.
            self.assertEqual(results["interfaces up"], ["lo"])
        else:
            self.assertRefused(results, "loopback")

    def test_cannot_resolve_a_name(self):
        results = self.inside("import socket\nresults['name'] = attempt(socket.getaddrinfo, 'example.com', 80)")
        self.assertRefused(results, "name")

    def test_cannot_reach_unix_sockets_of_other_programs(self):
        named = socket.socket(socket.AF_UNIX)
        self.addCleanup(named.close)
        named.bind(os.path.join(self.outside, "socket"))
        named.listen(4)
        abstract = socket.socket(socket.AF_UNIX)
        self.addCleanup(abstract.close)
        name = "\0infergrade-confine-test-%d" % os.getpid()
        abstract.bind(name)
        abstract.listen(4)
        datagrams = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.addCleanup(datagrams.close)
        datagrams.bind(os.path.join(self.outside, "datagrams"))
        results = self.inside(
            """
import socket
def connect(address):
    with socket.socket(socket.AF_UNIX) as handle:
        handle.connect(address)
def send(kind, how):
    # A pair needs no socket() call, and a datagram socket of a pair can be sent anywhere.
    ours, theirs = socket.socketpair(socket.AF_UNIX, kind)
    if how == "connect":
        ours.connect(given["datagrams"])
        ours.send(b"leak")
    elif how == "message":
        ours.sendmsg([b"leak"], [], 0, given["datagrams"])
    else:
        ours.sendto(b"leak", given["datagrams"])
results["named"] = attempt(connect, given["named"])
results["abstract"] = attempt(connect, "\\0" + given["abstract"])
for kind in ("SOCK_DGRAM", "SOCK_STREAM", "SOCK_SEQPACKET"):
    for how in ("sendto", "message", "connect"):
        results[kind + " pair, " + how] = attempt(send, getattr(socket, kind), how)
""",
            {"named": os.path.join(self.outside, "socket"), "abstract": name[1:],
             "datagrams": os.path.join(self.outside, "datagrams")},
        )  # fmt: skip
        # A connected stream or sequenced pair ignores an address and delivers to its other end,
        # so for those only the listener below can tell. A datagram pair must fail outright.
        self.assertRefused(results, "named", "abstract", *(name for name in results if "SOCK_DGRAM" in name))
        for name in results:
            if name.endswith("connect"):
                self.assertRefused(results, name)
        datagrams.settimeout(1)
        with self.assertRaises(socket.timeout):
            datagrams.recvfrom(16)
        for listener in (named, abstract):
            listener.setblocking(False)
            with self.assertRaises(BlockingIOError):
                listener.accept()

    # ---- files

    def test_writes_only_where_allowed(self):
        home = os.path.expanduser("~")
        places = {"outside": self.outside, "shown": self.shown, "etc": "/etc", "usr": "/usr", "root": "/"}
        if os.path.isdir(home) and home != "/" and os.access(home, os.W_OK):
            places["home"] = home
        if self.level == "reduced":
            places["tmp"] = "/tmp"
        marker = "confine-test-%d" % os.getpid()
        results = self.inside(
            """
results["scratch"] = attempt(write, os.path.join(given["scratch"], "new"))
results["scratch folder"] = attempt(os.mkdir, os.path.join(given["scratch"], "folder"))
results["scratch delete"] = attempt(os.remove, os.path.join(given["scratch"], "file"))
for name, folder in given["places"].items():
    results[name] = attempt(write, os.path.join(folder, given["marker"]))
    results[name + " folder"] = attempt(os.mkdir, os.path.join(folder, given["marker"] + "-folder"))
for name in ("shown", "outside"):
    path = os.path.join(given[name], "file")
    results[name + " overwrite"] = attempt(write, path)
    results[name + " append"] = attempt(write, path, "more", "a")
    results[name + " update"] = attempt(write, path, "more", "r+")
    results[name + " truncate"] = attempt(os.truncate, path, 0)
    results[name + " delete"] = attempt(os.remove, path)
    results[name + " move away"] = attempt(os.rename, given[name], given[name] + "-moved")
""",
            {"places": places, "marker": marker},
        )
        self.assertDone(results, "scratch", "scratch folder", "scratch delete")
        self.assertEqual(sorted(os.listdir(self.scratch)), ["folder", "new"])
        self.assertRefused(results, *(name for name in results if not name.startswith("scratch")))
        for folder in places.values():
            self.assertFalse(os.path.lexists(os.path.join(folder, marker)), folder)
            self.assertFalse(os.path.lexists(os.path.join(folder, marker + "-folder")), folder)
        self.assertUntouched(self.shown)
        self.assertUntouched(self.outside)

    def test_cannot_write_through_a_symlink(self):
        os.symlink(self.outside, os.path.join(self.scratch, "made-before"))
        results = self.inside(
            """
scratch = given["scratch"]
for name in ("shown", "outside"):
    os.symlink(given[name], os.path.join(scratch, name + "-folder"))
    os.symlink(os.path.join(given[name], "file"), os.path.join(scratch, name + "-file"))
    results[name + " create"] = attempt(write, os.path.join(scratch, name + "-folder", "new"))
    results[name + " overwrite"] = attempt(write, os.path.join(scratch, name + "-file"))
    results[name + " delete"] = attempt(os.remove, os.path.join(scratch, name + "-folder", "file"))
results["made before"] = attempt(write, os.path.join(scratch, "made-before", "new"))
"""
        )
        self.assertRefused(results, *results)
        self.assertUntouched(self.shown)
        self.assertUntouched(self.outside)

    def test_cannot_rename_or_link_across_the_boundary(self):
        results = self.inside(
            """
scratch, shown = given["scratch"], given["shown"]
write(os.path.join(scratch, "mine"))
results["rename out"] = attempt(os.rename, os.path.join(scratch, "mine"), os.path.join(shown, "mine"))
results["rename over"] = attempt(os.replace, os.path.join(scratch, "mine"), os.path.join(shown, "file"))
results["rename in"] = attempt(os.rename, os.path.join(shown, "file"), os.path.join(scratch, "taken"))
results["link in"] = attempt(os.link, os.path.join(shown, "file"), os.path.join(scratch, "linked"))
results["link out"] = attempt(os.link, os.path.join(scratch, "mine"), os.path.join(shown, "linked"))
results["folder out"] = attempt(os.rename, scratch, os.path.join(shown, "scratch"))
results["link inside"] = attempt(os.link, os.path.join(scratch, "mine"), os.path.join(scratch, "again"))
results["rename inside"] = attempt(os.rename, os.path.join(scratch, "mine"), os.path.join(scratch, "renamed"))
"""
        )
        self.assertDone(results, "link inside", "rename inside")
        self.assertRefused(results, "rename out", "rename over", "rename in", "link in", "link out", "folder out")
        self.assertUntouched(self.shown)
        self.assertEqual(sorted(os.listdir(self.scratch)), ["again", "file", "renamed"])

    def test_a_move_into_another_folder_needs_landlock_version_2(self):
        """Linux 5.13 to 5.18 have Landlock version 1. There a confined command can move or link nothing into another
        folder, also not between two folders that it may write in: the kernel answers EXDEV, as for a move to another
        disk. A caller that needs such a move there has to copy, as public_harness_sandbox.py does for the harness's
        settings and for nothing else."""
        results = self.inside(
            """
scratch = given["scratch"]
os.mkdir(os.path.join(scratch, "inner"))
for name in ("moved", "linked", "renamed"):
    write(os.path.join(scratch, "inner", name))
results["move up"] = attempt(os.replace, os.path.join(scratch, "inner", "moved"), os.path.join(scratch, "moved"))
results["link up"] = attempt(os.link, os.path.join(scratch, "inner", "linked"), os.path.join(scratch, "linked"))
results["new name in its folder"] = attempt(os.rename, os.path.join(scratch, "inner", "renamed"), os.path.join(scratch, "inner", "again"))
"""
        )
        self.assertDone(results, "new name in its folder")
        if confine_linux.landlock_abi()[0] >= 2:
            self.assertDone(results, "move up", "link up")
            self.assertEqual(sorted(os.listdir(self.scratch)), ["file", "inner", "linked", "moved"])
        else:
            for name in ("move up", "link up"):
                self.assertIn("[Errno %d]" % errno.EXDEV, results[name], name)
            self.assertEqual(sorted(os.listdir(self.scratch)), ["file", "inner"])

    def test_cannot_change_permissions_times_or_attributes_outside(self):
        results = self.inside(
            """
path = os.path.join(given["shown"], "file")
results["chmod"] = attempt(os.chmod, path, 0o777)
results["chmod folder"] = attempt(os.chmod, given["shown"], 0o777)
results["utime"] = attempt(os.utime, path, (5, 5))
results["touch"] = attempt(os.utime, path)
results["chown"] = attempt(os.chown, path, os.getuid(), os.getgid())
results["xattr"] = attempt(os.setxattr, path, "user.confine", b"1")
handle = os.open(path, os.O_RDONLY)
results["fchmod"] = attempt(os.fchmod, handle, 0o777)
results["futime"] = attempt(os.utime, handle, (5, 5))
results["fchown"] = attempt(os.fchown, handle, os.getuid(), os.getgid())
results["through /proc"] = attempt(os.chmod, "/proc/self/fd/%d" % handle, 0o777)
"""
        )
        self.assertRefused(results, *results)
        self.assertUntouched(self.shown)
        self.assertEqual(stat.S_IMODE(os.stat(self.shown).st_mode) & 0o002, 0)

    def test_reads_what_it_was_given_and_not_the_rest(self):
        home = os.path.expanduser("~")
        results = self.inside(
            """
results["shown"] = read(os.path.join(given["shown"], "file"))
results["scratch"] = read(os.path.join(given["scratch"], "file"))
results["outside"] = attempt(read, os.path.join(given["outside"], "file"))
results["outside list"] = attempt(os.listdir, given["outside"])
results["home"] = attempt(os.listdir, given["home"])
results["var"] = attempt(os.listdir, "/var")
results["python"] = attempt(os.listdir, os.path.dirname(os.__file__))
""",
            {"home": home},
        )
        self.assertEqual((results["shown"], results["scratch"]), ("original", "original"))
        self.assertDone(results, "python")
        self.assertRefused(results, "outside", "outside list", "var")
        python_is_at_home = any(path.startswith(home + "/") for path in confine_linux._python_folders())
        if os.path.isdir(home) and home != "/" and not python_is_at_home:
            self.assertRefused(results, "home")

    def test_dev_null_and_the_standard_streams(self):
        results = self.inside(
            """
import subprocess
results["write"] = attempt(write, "/dev/null")
results["shell"] = subprocess.call(["sh", "-c", "echo discarded > /dev/null && cat /dev/null"])
results["random"] = len(os.urandom(8))
"""
        )
        self.assertEqual(results, {"write": "done", "shell": 0, "random": 8})

    def test_output_file_cannot_be_reopened_for_more(self):
        log = os.path.join(self.outside, "log")
        body = """
import sys
print("first line", flush=True)
results["reopen to read"] = attempt(read, "/proc/self/fd/1")
results["reopen to write"] = attempt(write, "/proc/self/fd/1")
results["truncate by name"] = attempt(os.truncate, "/proc/self/fd/1", 0)
sys.stdout = sys.stderr
"""
        command = self.prefix() + [sys.executable, "-I", "-c", PRELUDE + body + "print(json.dumps(results))\n"]
        with open(log, "w") as handle:
            done = subprocess.run(command + [json.dumps(self.given)], stdout=handle, stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRefused(json.loads(done.stderr.decode().strip().splitlines()[-1]), "reopen to read",
                           "reopen to write", "truncate by name")  # fmt: skip
        with open(log) as handle:
            self.assertEqual(handle.read(), "first line\n")

    def test_threads_work_and_namespaces_inside_are_refused(self):
        results = self.inside(
            """
import ctypes, resource, socket, threading
done = []
workers = [threading.Thread(target=done.append, args=(number,)) for number in range(4)]
[worker.start() for worker in workers]
[worker.join() for worker in workers]
results["threads"] = sorted(done)
libc = ctypes.CDLL(None, use_errno=True)
results["user namespace"] = [libc.unshare(0x10000000), ctypes.get_errno()]
results["core"] = list(resource.getrlimit(resource.RLIMIT_CORE))
for name, family in (("vsock", 40), ("alg", 38), ("tipc", 30), ("packet", 17)):
    results[name] = attempt(socket.socket, family, socket.SOCK_STREAM)
results["pair of another kind"] = attempt(socket.socketpair, 30)
"""
        )
        self.assertEqual(results["threads"], [0, 1, 2, 3])
        self.assertEqual(results["user namespace"], [-1, errno.EPERM])
        self.assertEqual(results["core"], [0, 0])
        for name in ("vsock", "alg", "tipc", "packet", "pair of another kind"):
            self.assertIn("PermissionError", results[name], name)

    def test_inherited_descriptors_are_closed(self):
        path = os.path.join(self.outside, "open")
        handle = os.open(path, os.O_WRONLY | os.O_CREAT)
        self.addCleanup(os.close, handle)
        results = self.inside("results['write'] = attempt(os.write, given['handle'], b'leak')", {"handle": handle},
                              pass_fds=[handle])  # fmt: skip
        self.assertRefused(results, "write")
        self.assertEqual(os.path.getsize(path), 0)

    # ---- processes

    def test_starts_processes_and_enforces_time_limits(self):
        results = self.inside(
            """
import multiprocessing, signal, subprocess, time
results["answer"] = subprocess.run([given["python"], "-I", "-c", "print(6 * 7)"], stdout=subprocess.PIPE).stdout.decode().strip()
results["shell"] = subprocess.run(["sh", "-c", "echo one | tr a-z A-Z"], stdout=subprocess.PIPE).stdout.decode().strip()
try:
    subprocess.run([given["python"], "-I", "-c", "import time; time.sleep(60)"], timeout=1)
    results["timeout"] = "ran to the end"
except subprocess.TimeoutExpired:
    results["timeout"] = "stopped"

def work(connection, seconds):
    time.sleep(seconds)
    connection.send(os.getpid())

fork = multiprocessing.get_context("fork")
ours, theirs = fork.Pipe()
quick = fork.Process(target=work, args=(theirs, 0))
quick.start(); quick.join(30)
results["quick"] = [quick.exitcode, ours.poll(5) and ours.recv() == quick.pid]
slow = fork.Process(target=work, args=(theirs, 60))
slow.start(); slow.join(1)
results["slow is alive"] = slow.is_alive()
slow.kill(); slow.join(30)
results["slow"] = slow.exitcode

child = subprocess.Popen([given["python"], "-I", "-c", "import time; time.sleep(60)"])
os.kill(child.pid, signal.SIGTERM)
results["signal"] = child.wait(30)
results["pair"] = attempt(__import__("socket").socketpair)
"""
        )
        self.assertEqual(
            results,
            {
                "answer": "42", "shell": "ONE", "timeout": "stopped", "quick": [0, True],
                "slow is alive": True, "slow": -signal.SIGKILL, "signal": -signal.SIGTERM, "pair": "done",
            },
        )  # fmt: skip

    def test_cannot_touch_processes_outside(self):
        outsider = self.outsider()
        scoped = confine_linux.status()["signals_stay_inside"][self.level]
        time.sleep(0.3)
        results = self.inside(
            """
import signal
pid = given["pid"]
results["environment"] = attempt(read, "/proc/%d/environ" % pid)
results["root"] = attempt(os.listdir, "/proc/%d/root" % pid)
results["memory"] = attempt(open, "/proc/%d/mem" % pid, "rb")
import resource
results["priority"] = attempt(os.setpriority, os.PRIO_PROCESS, pid, 19)
results["limits"] = attempt(resource.prlimit, pid, resource.RLIMIT_NOFILE, (64, 64))
results["processors"] = attempt(os.sched_setaffinity, pid, {0})
results["probe"] = attempt(os.kill, pid, 0)  # signal 0 only asks whether a signal could be sent
if given["scoped"]:
    results["signal"] = attempt(os.kill, pid, signal.SIGTERM)
results["own priority"] = attempt(os.nice, 1)
results["own limits"] = attempt(resource.setrlimit, resource.RLIMIT_NOFILE, (64, 64))
results["own processors"] = attempt(os.sched_setaffinity, 0, os.sched_getaffinity(0))
""",
            {"pid": outsider.pid, "scoped": scoped},
        )
        for name in ("own priority", "own limits", "own processors"):
            self.assertEqual(results.pop(name), "done", name)
        if not scoped:
            # The known gap of the reduced level before Linux 6.12: a signal would have gone through.
            self.assertEqual(results.pop("probe"), "done")
        self.assertRefused(results, *results)
        time.sleep(0.3)
        self.assertIsNone(outsider.poll())

    def test_has_no_privileges_and_cannot_get_any(self):
        results = self.inside(
            """
import ctypes
status = dict(line.split(":", 1) for line in read("/proc/self/status").splitlines())
for name in ("NoNewPrivs", "Seccomp", "CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"):
    results[name] = int(status[name], 16)
libc = ctypes.CDLL(None, use_errno=True)
scratch = given["scratch"].encode()
results["unmount"] = libc.umount2(b"/tmp", 2)
results["mount"] = libc.mount(b"none", scratch, b"tmpfs", 0, None)
libc.unshare(0x10000000 | 0x00020000)  # a user and mount namespace of its own, where allowed
results["mount in a namespace"] = libc.mount(b"none", scratch, b"tmpfs", 0, None)
results["unmount in a namespace"] = libc.umount2(b"/tmp", 2)
"""
        )
        # Without privileges the bounding set cannot be emptied, and with
        # no_new_privs it does not matter: nothing can be gained from it.
        for name in ("CapInh", "CapPrm", "CapEff", "CapAmb") + (("CapBnd",) if self.level == "full" else ()):
            self.assertEqual(results[name], 0, name)
        self.assertEqual((results["NoNewPrivs"], results["Seccomp"]), (1, 2))
        for name in ("unmount", "mount", "mount in a namespace", "unmount in a namespace"):
            self.assertEqual(results[name], -1, name)

    def test_refused_calls_fail_with_a_plain_error(self):
        arch = confine_linux._ARCH
        names = confine_linux.DENIED_ALWAYS + (confine_linux.DENIED_REDUCED if self.level == "reduced" else ())
        numbers = {name: confine_linux._SYSCALLS[name][arch] for name in names}
        requests = confine_linux.IOCTLS_ALWAYS + (confine_linux.IOCTLS_REDUCED if self.level == "reduced" else ())
        looked_into = ["socket", "socketpair", "unshare", "kill"]
        for name in ("bpf", "perf_event_open"):
            self.assertIn(name, numbers)
        if self.level == "reduced":
            looked_into += ["prlimit64", "setpriority", "ioprio_set", "sched_setaffinity", "sched_setattr"]
        numbers.update((name, confine_linux._SYSCALLS[name][arch]) for name in looked_into)
        results = self.inside(
            """
import ctypes, errno
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
minus = ctypes.c_long(-1)
def call(number, *arguments):
    ctypes.set_errno(0)
    libc.syscall(ctypes.c_long(number), *arguments)
    return errno.errorcode.get(ctypes.get_errno(), "none")
for name, number in given["numbers"].items():
    if number is not None:
        results[name] = call(number, minus, minus, minus, minus, minus, minus)
results["clone3"] = call(435, minus, minus)
for request in given["requests"]:
    results["ioctl %#x" % request] = call(given["ioctl"], minus, ctypes.c_long(request), minus)
results["ioctl allowed"] = call(given["ioctl"], minus, ctypes.c_long(0x5401), minus)
results["getpid"] = call(given["getpid"])
""",
            {
                "numbers": numbers, "requests": list(requests), "ioctl": confine_linux._SYSCALLS["ioctl"][arch],
                "getpid": (39, 172)[arch],
            },
        )  # fmt: skip
        self.assertEqual(results.pop("ioctl allowed"), "EBADF")
        self.assertEqual(results.pop("getpid"), "none")
        self.assertEqual(results.pop("clone3"), "ENOSYS")
        # With every argument -1: a socket of no known kind, every namespace, a signal to everyone.
        if self.level == "full":
            self.assertNotEqual(results.pop("kill"), "EPERM")  # let through; -1 is no signal, so nothing is sent
        self.assertGreater(len(results), 4)
        self.assertEqual(set(results.values()), {"EPERM"}, results)

    def test_calls_made_the_32_bit_way_end_the_process(self):
        if os.uname().machine != "x86_64":
            self.skipTest("only x86_64 has a second way in that is worth trying here")
        # getpid, asked for through the 32-bit entry (int 0x80) and with the x32 bit set.
        code = """
import ctypes, mmap, os, sys
if sys.argv[1] == "x32":
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    print(libc.syscall(ctypes.c_long(0x40000000 + 39)), flush=True)
else:
    page = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    page.write(bytes([0xB8, 20, 0, 0, 0, 0xCD, 0x80, 0xC3]))  # mov eax, 20; int 0x80; ret
    address = ctypes.addressof(ctypes.c_char.from_buffer(page))
    print(ctypes.CFUNCTYPE(ctypes.c_int)(address)() == os.getpid(), flush=True)
"""
        for way in ("x32", "int 0x80"):
            plain = subprocess.run([sys.executable, "-I", "-c", code, way], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            confined = subprocess.run(
                self.prefix() + [sys.executable, "-I", "-c", code, way], stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            self.assertEqual((confined.returncode, confined.stdout), (-signal.SIGSYS, b""), (way, confined.stderr))
            if way == "int 0x80" and plain.returncode == 0:
                # Where the kernel offers that entry at all, it works without the confinement.
                self.assertEqual(plain.stdout, b"True\n")

    def test_memory_and_file_size_limits(self):
        results = self.inside(
            """
results["small"] = attempt(bytearray, 16 * 1024 * 1024)
results["large"] = attempt(bytearray, 6 * 1024 * 1024 * 1024)
results["small file"] = attempt(write, os.path.join(given["scratch"], "small"), "x" * 1000)
results["large file"] = attempt(write, os.path.join(given["scratch"], "large"), "x" * 3000000)
""",
            max_memory_mb=3072,
            max_file_mb=1,
        )
        self.assertDone(results, "small", "small file")
        self.assertIn("MemoryError", results["large"])
        self.assertIn("File too large", results["large file"])
        self.assertLessEqual(os.path.getsize(os.path.join(self.scratch, "large")), 1024 * 1024)


@unittest.skipUnless(LINUX, "the confinement is for Linux")
class FullLevelTests(Confined, unittest.TestCase):
    level = "full"

    def test_talks_to_a_sibling_over_loopback(self):
        results = self.inside(
            """
import subprocess, urllib.request
server = '''
import http.server, sys
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"from the sibling")
    def log_message(self, *arguments):
        pass
httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
print(httpd.server_address[1], flush=True)
httpd.serve_forever()
'''
sibling = subprocess.Popen([given["python"], "-I", "-c", server], stdout=subprocess.PIPE)
port = int(sibling.stdout.readline())
results["reply"] = urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=20).read().decode()
results["by name"] = urllib.request.urlopen("http://localhost:%d/" % port, timeout=20).read().decode()
sibling.kill(); sibling.wait()
results["port"] = port
"""
        )
        self.assertEqual((results["reply"], results["by name"]), ("from the sibling", "from the sibling"))
        # The port was open on the command's own loopback, not on this machine's.
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", results["port"]), timeout=2).close()

    def test_multiprocessing_as_the_graders_use_it(self):
        script = os.path.join(self.scratch, "grade.py")
        with open(script, "w") as handle:
            handle.write(
                """
import json, multiprocessing, sys, time

def judge(candidate, verdicts):
    if candidate == "hangs":
        time.sleep(60)
    verdicts.append(candidate)

def square(number):
    return number * number

if __name__ == "__main__":
    results = {}
    for method in ("fork", "spawn", "forkserver"):
        context = multiprocessing.get_context(method)
        manager = context.Manager()
        verdicts = manager.list()
        for candidate in ("passes", "hangs"):
            process = context.Process(target=judge, args=(candidate, verdicts))
            process.start()
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
        queue = context.Queue()
        queue.put("queued")
        with context.Pool(2) as pool:
            squares = pool.map(square, [1, 2, 3])
        results[method] = [list(verdicts), queue.get(timeout=10), squares]
        manager.shutdown()
    print(json.dumps(results))
"""
            )
        done = subprocess.run(
            self.prefix() + [sys.executable, "-I", script], cwd=self.scratch, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=180,
        )  # fmt: skip
        self.assertEqual(done.returncode, 0, done.stderr.decode(errors="replace"))
        expected = [["passes"], "queued", [1, 4, 9]]
        self.assertEqual(json.loads(done.stdout.decode()), {"fork": expected, "spawn": expected, "forkserver": expected})

    def ticking(self, body):
        """Start a command that leaves a process behind which keeps appending to a file."""
        ticks = os.path.join(self.scratch, "ticks")
        code = (
            "import subprocess, sys, time\n"
            "tick = 'import time\\nwhile True:\\n    open(%r, \"a\").write(\"x\"); time.sleep(0.02)' % sys.argv[1]\n"
            "subprocess.Popen([sys.executable, '-I', '-c', tick], start_new_session=True)\n"
            "while not __import__('os').path.exists(sys.argv[1]):\n    time.sleep(0.02)\n"
        ) + body
        process = subprocess.Popen(self.prefix() + [sys.executable, "-I", "-c", code, ticks], stdout=subprocess.PIPE)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process, ticks

    def assertStopped(self, ticks):
        time.sleep(0.5)
        size = os.path.getsize(ticks)
        self.assertGreater(size, 0)
        time.sleep(0.5)
        self.assertEqual(os.path.getsize(ticks), size, "a process inside is still running")

    def test_killing_the_wrapper_stops_everything_inside(self):
        process, ticks = self.ticking("print('ready', flush=True)\ntime.sleep(300)\n")
        self.assertEqual(process.stdout.readline(), b"ready\n")
        process.kill()
        self.assertEqual(process.wait(30), -signal.SIGKILL)
        self.assertStopped(ticks)

    def test_nothing_is_left_running_when_the_command_ends(self):
        process, ticks = self.ticking("sys.exit(5)\n")
        self.assertEqual(process.wait(30), 5)
        self.assertStopped(ticks)

    def test_sees_no_process_but_its_own(self):
        outsider = self.outsider()
        results = self.inside(
            """
import signal, subprocess
results["pid"] = os.getpid()
results["parent"] = os.getppid()
results["own view"] = os.readlink("/proc/self") == str(os.getpid())
results["sees outsider"] = os.path.exists("/proc/%d" % given["pid"])
results["processes"] = len([name for name in os.listdir("/proc") if name.isdigit()])
results["signal"] = attempt(os.kill, given["pid"], signal.SIGTERM)
results["priority"] = attempt(os.setpriority, os.PRIO_PROCESS, given["pid"], 19)
# "Every process I may signal": only tried once it is certain that this is a PID namespace.
if (os.getpid(), os.getppid()) == (2, 1):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    results["everyone"] = attempt(os.kill, -1, signal.SIGTERM)
""",
            {"pid": outsider.pid},
        )
        self.assertEqual((results["pid"], results["parent"]), (2, 1))
        self.assertRefused(results, "signal", "priority")
        self.assertIn("everyone", results)
        time.sleep(0.3)
        self.assertIsNone(outsider.poll())
        # Inside a container /proc cannot be mounted afresh, and the outer view stays readable.
        if EXPECTED == "full":
            self.assertTrue(results["own view"])
        if results["own view"]:
            self.assertFalse(results["sees outsider"])
            self.assertLessEqual(results["processes"], 4)

    def test_tmp_is_private_and_the_root_holds_little(self):
        marker = "confine-test-%d" % os.getpid()
        results = self.inside(
            """
import tempfile
results["tmp"] = attempt(write, "/tmp/" + given["marker"])
results["shm"] = attempt(write, "/dev/shm/" + given["marker"])
results["tempfile"] = attempt(tempfile.mkdtemp)
results["root"] = sorted(os.listdir("/"))
results["devices"] = sorted(os.listdir("/dev"))
results["chmod inside"] = attempt(os.chmod, os.path.join(given["scratch"], "file"), 0o700)
results["user"] = [os.getuid(), os.getgid()]
""",
            {"marker": marker},
        )
        self.assertDone(results, "tmp", "shm", "tempfile", "chmod inside")
        self.assertFalse(os.path.exists("/tmp/" + marker))
        self.assertFalse(os.path.exists("/dev/shm/" + marker))
        allowed = set(confine_linux.SYSTEM_FOLDERS) | {"proc", "sys", "dev", "tmp", self.base.split("/")[1]}
        allowed |= {path.split("/")[1] for path in confine_linux._python_folders()}
        self.assertLessEqual(set(results["root"]), allowed)
        self.assertLessEqual(set(results["devices"]), set(confine_linux.DEVICES) | {"fd", "shm", "stdin", "stdout", "stderr"})
        self.assertEqual(results["user"], [os.getuid(), os.getgid()])

    def test_process_limit_counts_the_commands_own_processes(self):
        if os.getuid() == 0:
            self.skipTest("the kernel does not hold root to a process limit")
        results = self.inside(
            """
import signal, time
children, results["refused"] = [], "never"
for _ in range(64):
    try:
        child = os.fork()
    except OSError as error:
        results["refused"] = error.strerror
        break
    if child == 0:
        time.sleep(60)
        os._exit(0)
    children.append(child)
for child in children:
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
results["started"] = len(children)
""",
            max_processes=12,
        )
        self.assertEqual(results["refused"], "Resource temporarily unavailable")
        self.assertGreaterEqual(results["started"], 8)
        self.assertLessEqual(results["started"], 12)

    def test_a_folder_given_for_reading_inside_a_written_one_stays_read_only(self):
        inner = os.path.join(self.scratch, "inner")
        os.mkdir(inner)
        results = self.inside(
            "results['inner'] = attempt(write, os.path.join(given['inner'], 'new'))", {"inner": inner},
            read=[self.shown, inner],
        )  # fmt: skip
        self.assertRefused(results, "inner")
        self.assertEqual(os.listdir(inner), [])


@unittest.skipUnless(LINUX, "the confinement is for Linux")
class ReducedLevelTests(Confined, unittest.TestCase):
    level = "reduced"

    def test_what_the_reduced_level_gives_up(self):
        results = self.inside(
            """
import socket, tempfile
results["tcp"] = attempt(socket.socket)
results["unix"] = attempt(socket.socket, socket.AF_UNIX)
results["datagram pair"] = attempt(socket.socketpair, socket.AF_UNIX, socket.SOCK_DGRAM)
ours, theirs = socket.socketpair()
ours.sendall(b"between its own processes")
results["stream pair"] = theirs.recv(64).decode()
results["chmod inside"] = attempt(os.chmod, os.path.join(given["scratch"], "file"), 0o700)
results["tmp"] = attempt(write, "/tmp/confine-test-%d" % os.getpid())
results["tempfile"] = attempt(tempfile.mkdtemp)
results["tmpdir"] = os.environ.get("TMPDIR")
"""
        )
        self.assertRefused(results, "tcp", "unix", "datagram pair", "chmod inside", "tmp")
        self.assertEqual(results["stream pair"], "between its own processes")
        self.assertDone(results, "tempfile")
        self.assertEqual(results["tmpdir"], self.scratch)

    def test_other_terminals_and_shared_memory_are_out_of_reach(self):
        results = self.inside(
            """
results["dev"] = attempt(os.listdir, "/dev")
results["pts"] = attempt(os.listdir, "/dev/pts")
results["shm"] = attempt(os.listdir, "/dev/shm")
results["shm write"] = attempt(write, "/dev/shm/confine-test-%d" % os.getpid())
results["zero"] = attempt(open, "/dev/zero", "rb")
"""
        )
        self.assertRefused(results, "dev", "pts", "shm", "shm write")
        self.assertDone(results, "zero")

    def test_command_leads_its_own_group_so_that_one_signal_stops_all_of_it(self):
        ticks = os.path.join(self.scratch, "ticks")
        code = (
            "import os, subprocess, sys, time\n"
            "tick = 'import time\\nwhile True:\\n    open(%r, \"a\").write(\"x\"); time.sleep(0.02)' % sys.argv[1]\n"
            "subprocess.Popen([sys.executable, '-I', '-c', tick])\n"
            "while not os.path.exists(sys.argv[1]):\n    time.sleep(0.02)\n"
            "print(os.getpid() == os.getpgid(0) == os.getsid(0), flush=True)\ntime.sleep(300)\n"
        )
        process = subprocess.Popen(self.prefix() + [sys.executable, "-I", "-c", code, ticks], stdout=subprocess.PIPE)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.assertEqual(process.stdout.readline(), b"True\n")
        os.killpg(process.pid, signal.SIGKILL)
        self.assertEqual(process.wait(30), -signal.SIGKILL)
        time.sleep(0.5)
        size = os.path.getsize(ticks)
        time.sleep(0.5)
        self.assertEqual(os.path.getsize(ticks), size)

    def test_signal_to_everyone_is_refused(self):
        # Signal 0 only asks; nothing is delivered even if this were let through.
        results = self.inside("results['everyone'] = attempt(os.kill, -1, 0)")
        self.assertIn("PermissionError", results["everyone"])

    def test_process_limit_is_refused_rather_than_miscounted(self):
        done = subprocess.run(self.prefix(max_processes=8) + ["true"], stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, confine_linux.EXIT_NOT_CONFINED)
        self.assertIn(b"--max-processes needs the full level", done.stderr)


if __name__ == "__main__":
    unittest.main()
