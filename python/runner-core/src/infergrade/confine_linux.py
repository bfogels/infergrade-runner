"""Confine a command on Linux with only the kernel and the standard library.

Experimental. LiveCodeBench's programs are tested with it on Linux. What a sandbox does
not do, and which systems allow it, is in ``docs/sandbox.md``.

The module is a wrapper that goes in front of a command line::

    python3 -I /path/to/confine_linux.py --write /path/scratch -- python3 grade.py

It confines itself and then runs the command, so the exit status, stdout and
stderr are the command's own. ``command_prefix`` returns that argument list;
``available`` says whether it works on this machine, by running it once in a
child process.

Two levels, never mixed without the caller asking:

``full``
    A user namespace with new network, mount, IPC and PID namespaces, plus
    Landlock and a small seccomp filter. The command gets its own loopback
    interface and nothing else of the network, sees only system folders, the
    Python installation and the folders it was given, sees no process but its
    own, and can write only to the ``--write`` folders, a private ``/tmp`` and
    ``/dev/shm``, and ``/dev/null``. A PID namespace needs a first process
    that stays, so here the wrapper does not ``exec`` the command itself: it
    waits for it, passes signals on and ends the way the command ended.

``reduced``
    For machines that refuse unprivileged user namespaces. Landlock for the
    files and a seccomp filter that refuses every ``socket`` call, every
    change of file metadata and System V IPC. There is no TCP at all, not even
    on 127.0.0.1, and no named UNIX sockets, so it only suits a command that
    reads, computes and writes. Pairs of connected stream sockets still work.
    ``available()`` does not count it unless the caller says a reduced level
    is acceptable.

Nothing here needs root, a setuid helper, Docker or a third-party package.
The file must stay runnable by path under ``python -I`` on its own: it imports
only the standard library and nothing else from this package.
"""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import struct
import sys

# Kept short on purpose: this file starts once for every confined command.

__all__ = ["LEVELS", "available", "command_prefix", "main", "run", "status"]

LEVELS = ("full", "reduced", "best")

# Exit statuses of the wrapper itself, chosen like those of env(1) and docker run.
EXIT_NOT_CONFINED = 125
EXIT_CANNOT_EXEC = 126
EXIT_NOT_FOUND = 127

# What the command is told about itself.
LEVEL_VARIABLE = "INFERGRADE_CONFINE"

# The top-level folders a confined command may read without being given them.
SYSTEM_FOLDERS = ("bin", "sbin", "lib", "lib32", "lib64", "libx32", "usr", "etc", "opt", "nix", "gnu")
# The device files that exist inside the full level.
DEVICES = ("null", "zero", "full", "random", "urandom", "tty")
# Folders the temporary root of the full level may be built on. Any existing
# folder that is not a system folder will do: it is only a mount point.
_ROOT_BASES = ("/tmp", "/var/tmp", "/mnt", "/media", "/srv", "/home", "/root", "/run", "/var")


class ConfineError(Exception):
    """The confinement could not be applied. Nothing was run."""


# --------------------------------------------------------------------------
# Numbers from the kernel's headers, read from linux-libc-dev for both
# architectures and from the kernel's own system call tables.

_MACHINE = os.uname().machine if hasattr(os, "uname") else ""
_ARCH = {"x86_64": 0, "aarch64": 1}.get(_MACHINE) if struct.calcsize("P") == 8 else None
_AUDIT_ARCH = (0xC000003E, 0xC00000B7)  # AUDIT_ARCH_X86_64, AUDIT_ARCH_AARCH64
_X32_SYSCALL_BIT = 0x40000000

# name: (x86_64, aarch64). None where the architecture has no such call.
_SYSCALLS = {
    "landlock_create_ruleset": (444, 444),
    "landlock_add_rule": (445, 445),
    "landlock_restrict_self": (446, 446),
    "mount_setattr": (442, 442),
    "pivot_root": (155, 41),
    "capset": (126, 91),
    # Looked into by the seccomp filter: see rules() below.
    "ioctl": (16, 29),
    "socket": (41, 198),
    "socketpair": (53, 199),
    "clone": (56, 220),
    "clone3": (435, 435),
    "unshare": (272, 97),
    "kill": (62, 129),
    "prlimit64": (302, 261),
    "setpriority": (141, 140),
    "ioprio_set": (251, 30),
    "sched_setaffinity": (203, 122),
    "sched_setscheduler": (144, 119),
    "sched_setparam": (142, 118),
    "sched_setattr": (314, 274),
    # Refused at both levels. The kernel's key store is shared with the user's session;
    # io_uring can open sockets without the socket call that the filter looks at.
    "add_key": (248, 217),
    "request_key": (249, 218),
    "keyctl": (250, 219),
    "io_uring_setup": (425, 425),
    # Refused at both levels: not needed by a grader, and a large part of the kernel to attack.
    "bpf": (321, 280),
    "userfaultfd": (323, 282),
    "perf_event_open": (298, 241),
    # Refused at the reduced level.
    "connect": (42, 203),
    "chmod": (90, None),
    "fchmod": (91, 52),
    "fchmodat": (268, 53),
    "fchmodat2": (452, 452),
    "chown": (92, None),
    "fchown": (93, 55),
    "lchown": (94, None),
    "fchownat": (260, 54),
    "utime": (132, None),
    "utimes": (235, None),
    "futimesat": (261, None),
    "utimensat": (280, 88),
    "setxattr": (188, 5),
    "lsetxattr": (189, 6),
    "fsetxattr": (190, 7),
    "removexattr": (197, 14),
    "lremovexattr": (198, 15),
    "fremovexattr": (199, 16),
    "setxattrat": (463, 463),
    "removexattrat": (466, 466),
    "file_setattr": (469, 469),
    "shmget": (29, 194),
    "shmat": (30, 196),
    "shmctl": (31, 195),
    "semget": (64, 190),
    "semop": (65, 193),
    "semctl": (66, 191),
    "semtimedop": (220, 192),
    "msgget": (68, 186),
    "msgsnd": (69, 189),
    "msgrcv": (70, 188),
    "msgctl": (71, 187),
    "mq_open": (240, 180),
    "mq_unlink": (241, 181),
}
DENIED_ALWAYS = ("add_key", "request_key", "keyctl", "io_uring_setup", "bpf", "userfaultfd", "perf_event_open")
DENIED_REDUCED = (
    "socket", "connect",
    "chmod", "fchmod", "fchmodat", "fchmodat2", "chown", "fchown", "lchown", "fchownat",
    "utime", "utimes", "futimesat", "utimensat",
    "setxattr", "lsetxattr", "fsetxattr", "removexattr", "lremovexattr", "fremovexattr",
    "setxattrat", "removexattrat", "file_setattr",
    "shmget", "shmat", "shmctl", "semget", "semop", "semctl", "semtimedop",
    "msgget", "msgsnd", "msgrcv", "msgctl", "mq_open", "mq_unlink",
)  # fmt: skip
# ioctl requests. TIOCSTI and TIOCLINUX type into the terminal the command
# inherited; the other two change file flags through a read-only descriptor.
IOCTLS_ALWAYS = (0x5412, 0x541C)  # TIOCSTI, TIOCLINUX
IOCTLS_REDUCED = (0x40086602, 0x401C5820)  # FS_IOC_SETFLAGS, FS_IOC_FSSETXATTR
# The kinds of socket the full level leaves: UNIX, IPv4, IPv6 and netlink (which the C
# library uses to list interfaces). The rest either ignore the network namespace, as
# AF_VSOCK does when it talks to the machine's hypervisor, or are not needed.
SOCKET_FAMILIES = (1, 2, 10, 16)
_AF_UNIX = 1
# A stream socket, alone or with the two flags that socketpair accepts beside the type.
_STREAM_TYPES = (1, 1 | 0x800, 1 | 0x80000, 1 | 0x800 | 0x80000)
_EVERYONE = 0xFFFFFFFF  # kill(-1, ...): every process the caller may signal


def rules(level):
    """What the seccomp filter looks at inside a call: (name, argument, test, values, errno)."""
    listed = [
        # Tell the C library there is no clone3, so that it uses clone, whose flags can be seen.
        ("clone3", None, "always", (), errno.ENOSYS),
        # No user namespace inside: it would hand the command privileges over a namespace
        # of its own, and with them much more of the kernel to attack.
        ("clone", 0, "any bit of", (_CLONE_NEWUSER,), errno.EPERM),
        ("unshare", 0, "any bit of", (_CLONE_NEWUSER,), errno.EPERM),
        ("socketpair", 0, "other than", (_AF_UNIX,), errno.EPERM),
        ("ioctl", 1, "one of", IOCTLS_ALWAYS + (IOCTLS_REDUCED if level == "reduced" else ()), errno.EPERM),
    ]
    if level == "full":
        listed.append(("socket", 0, "other than", SOCKET_FAMILIES, errno.EPERM))
    else:
        # A pair of datagram sockets is not tied to its other end: either one can send to
        # the named socket of any service on the machine. A pair of stream sockets cannot.
        listed.append(("socketpair", 1, "other than", _STREAM_TYPES, errno.EPERM))
        # Only where Landlock is too old does this reach anyone outside; refused all the same.
        listed.append(("kill", 0, "one of", (_EVERYONE,), errno.EPERM))
        # Limits, priority and CPUs of the calling process only (process 0), never of
        # another process by number: the kernel lets one user do that to all its processes.
        for name in ("prlimit64", "sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr"):
            listed.append((name, 0, "other than", (0,), errno.EPERM))
        listed += [
            ("setpriority", 0, "other than", (0,), errno.EPERM),  # PRIO_PROCESS
            ("setpriority", 1, "other than", (0,), errno.EPERM),
            ("ioprio_set", 0, "other than", (1,), errno.EPERM),  # IOPRIO_WHO_PROCESS
            ("ioprio_set", 1, "other than", (0,), errno.EPERM),
        ]
    return listed

_CLONE_NEWNS = 0x00020000
_CLONE_NEWIPC = 0x08000000
_CLONE_NEWUSER = 0x10000000
_CLONE_NEWPID = 0x20000000
_CLONE_NEWNET = 0x40000000

_PR_SET_PDEATHSIG = 1
_PR_SET_DUMPABLE = 4
_PR_SET_SECCOMP = 22
_PR_CAPBSET_DROP = 24
_PR_SET_NO_NEW_PRIVS = 38
_PR_CAP_AMBIENT = 47
_PR_CAP_AMBIENT_CLEAR_ALL = 4
_SECCOMP_MODE_FILTER = 2
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_LINUX_CAPABILITY_VERSION_3 = 0x20080522

_MS_NOSUID = 2
_MS_NODEV = 4
_MS_NOEXEC = 8
_MS_BIND = 4096
_MS_REC = 16384
_MS_PRIVATE = 1 << 18
_MNT_DETACH = 2
_MOUNT_ATTR_RDONLY = 1
_AT_FDCWD = -100
_AT_RECURSIVE = 0x8000
_SIOCGIFFLAGS = 0x8913
_SIOCSIFFLAGS = 0x8914
_IFF_UP = 1

_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_MAKE_CHAR = 1 << 6
_FS_MAKE_BLOCK = 1 << 11
_FS_FIRST_VERSION = (1 << 13) - 1  # the thirteen rights of Landlock ABI 1
_FS_REFER = 1 << 13  # ABI 2: link or rename into another folder
_FS_TRUNCATE = 1 << 14  # ABI 3
_FS_IOCTL_DEV = 1 << 15  # ABI 5
_FS_OF_A_FILE = _FS_EXECUTE | _FS_WRITE_FILE | _FS_READ_FILE | _FS_TRUNCATE | _FS_IOCTL_DEV
_FS_READ = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_NET_TCP = (1 << 0) | (1 << 1)  # ABI 4: bind and connect
_SCOPES = (1 << 0) | (1 << 1)  # ABI 6: abstract UNIX sockets and signals


_loaded = {}


def _libc():
    if "libc" in _loaded:
        return _loaded["libc"]
    libc = _loaded["libc"] = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.mount.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_char_p)
    libc.umount2.argtypes = (ctypes.c_char_p, ctypes.c_int)
    libc.unshare.argtypes = (ctypes.c_int,)
    libc.prctl.argtypes = (ctypes.c_int,) + (ctypes.c_ulong,) * 4
    return libc


def _checked(result):
    if result == -1:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))
    return result


def _number(name):
    return _SYSCALLS[name][_ARCH]


def _syscall(name, *arguments):
    converted = [ctypes.c_long(value) if isinstance(value, int) else value for value in arguments]
    return _checked(_libc().syscall(ctypes.c_long(_number(name)), *converted))


def _prctl(option, *arguments):
    padded = tuple(arguments) + (0,) * (4 - len(arguments))
    return _checked(_libc().prctl(option, *padded))


def _read_text(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


# --------------------------------------------------------------------------
# Landlock: which files may be read and written.


def landlock_abi():
    """The Landlock version this kernel offers, or 0 and why not."""
    if _ARCH is None:
        return 0, "only 64-bit x86_64 and aarch64 are supported, not %s" % _MACHINE
    try:
        return _syscall("landlock_create_ruleset", None, 0, _LANDLOCK_CREATE_RULESET_VERSION), ""
    except OSError as error:
        if error.errno == errno.ENOSYS:
            return 0, "this kernel has no Landlock (it needs Linux 5.13 or later, built with it)"
        if error.errno == errno.EOPNOTSUPP:
            return 0, "Landlock is built into this kernel but is not among the active security modules (lsm=)"
        return 0, "the Landlock system call was refused: %s" % error.strerror


def _landlock(level, abi, read, write):
    handled = _FS_FIRST_VERSION
    if abi >= 2:
        handled |= _FS_REFER
    if abi >= 3:
        handled |= _FS_TRUNCATE
    if abi >= 5:
        handled |= _FS_IOCTL_DEV
    # No TCP rule is ever added, so at the reduced level every bind and
    # connect is refused. The full level has its own network instead.
    network = _NET_TCP if (abi >= 4 and level == "reduced") else 0
    scopes = _SCOPES if abi >= 6 else 0
    size = 24 if abi >= 6 else 16 if abi >= 4 else 8
    attributes = ctypes.create_string_buffer(struct.pack("QQQ", handled, network, scopes)[:size], size)
    ruleset = _syscall("landlock_create_ruleset", attributes, size, 0)

    def allow(path, access):
        try:
            descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            return
        try:
            access &= handled
            if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
                access &= _FS_OF_A_FILE
            if access:
                rule = ctypes.create_string_buffer(struct.pack("=Qi", access, descriptor), 12)
                _syscall("landlock_add_rule", ruleset, _LANDLOCK_RULE_PATH_BENEATH, rule, 0)
        finally:
            os.close(descriptor)

    everything = handled & ~(_FS_MAKE_CHAR | _FS_MAKE_BLOCK)
    if level == "full":
        # What can be seen was decided by the mounts; this decides what can be changed.
        allow("/", _FS_READ)
        allow("/tmp", everything)
        allow("/dev/shm", everything)
    else:
        for name in SYSTEM_FOLDERS + ("proc", "sys"):
            allow("/" + name, _FS_READ)
        for name in DEVICES:  # not the whole of /dev: it holds the user's other terminals
            allow("/dev/" + name, _FS_READ_FILE)
        for path in read:
            allow(path, _FS_READ)
    for path in write:
        allow(path, everything)
    allow("/dev/null", _FS_READ_FILE | _FS_WRITE_FILE | _FS_TRUNCATE)
    try:
        _syscall("landlock_restrict_self", ruleset, 0)
    finally:
        os.close(ruleset)


# --------------------------------------------------------------------------
# seccomp: a short list of refused calls, written directly as classic BPF.


def seccomp_filter(level, machine=None):
    """The filter for a level as (code, jump if true, jump if false, k) tuples."""
    machine = machine or _MACHINE
    arch = ("x86_64", "aarch64").index(machine)
    load, equal, at_least, any_bit, give = 0x20, 0x15, 0x35, 0x45, 0x06
    program = [
        (load, 0, 0, 4),  # seccomp_data.arch
        (equal, 1, 0, _AUDIT_ARCH[arch]),
        # A call made the 32-bit way has other numbers; nothing here needs one.
        (give, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        (load, 0, 0, 0),  # seccomp_data.nr
    ]
    if machine == "x86_64":
        program += [(at_least, 0, 1, _X32_SYSCALL_BIT), (give, 0, 0, _SECCOMP_RET_KILL_PROCESS)]
    for name in DENIED_ALWAYS + (DENIED_REDUCED if level == "reduced" else ()):
        if _SYSCALLS[name][arch] is not None:
            program += [(equal, 0, 1, _SYSCALLS[name][arch]), (give, 0, 0, _SECCOMP_RET_ERRNO | errno.EPERM)]
    for name, argument, test, values, number in rules(level):
        refuse = (give, 0, 0, _SECCOMP_RET_ERRNO | number)
        count = len(values)
        if test == "always":
            body = [refuse]
        else:
            # The low half of the argument: the kernel reads these as 32-bit values.
            body = [(load, 0, 0, 16 + 8 * argument)]
            if test == "one of":
                body += [(equal, count - 1 - index, int(index == count - 1), value) for index, value in enumerate(values)]
            elif test == "other than":
                body += [(equal, count - index, 0, value) for index, value in enumerate(values)]
            else:
                body += [(any_bit, 0, 1, values[0])]
            body += [refuse, (load, 0, 0, 0)]  # and the call number again, for the rules that follow
        program += [(equal, 0, len(body), _SYSCALLS[name][arch])] + body
    return program + [(give, 0, 0, _SECCOMP_RET_ALLOW)]


def _seccomp(level):
    program = seccomp_filter(level)
    packed = b"".join(struct.pack("HBBI", *instruction) for instruction in program)
    instructions = ctypes.create_string_buffer(packed, len(packed))

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    holder = Program(len(program), ctypes.addressof(instructions))
    _prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(holder))


# --------------------------------------------------------------------------
# Namespaces: its own network, and a root folder holding only what it may see.


def _namespace_hint():
    """What the system's own settings say about a refusal, for the message."""
    if _read_text("/proc/sys/kernel/apparmor_restrict_unprivileged_userns") == "1":
        return "AppArmor on this system restricts user namespaces to programs that have a profile, the default on Ubuntu 23.10 and later"
    if _read_text("/proc/sys/kernel/unprivileged_userns_clone") == "0":
        return "unprivileged user namespaces are switched off (kernel.unprivileged_userns_clone=0)"
    if _read_text("/proc/sys/user/max_user_namespaces") == "0":
        return "user namespaces are switched off (user.max_user_namespaces=0)"
    return "inside a container this is usually the container's own seccomp or AppArmor profile"


def _step(what, action, *arguments):
    try:
        return action(*arguments)
    except OSError as error:
        raise ConfineError(
            "user namespaces are refused here: could not %s (%s). %s"
            % (what, error.strerror or error, _namespace_hint())
        )


def _write_once(path, text):
    descriptor = os.open(path, os.O_WRONLY)
    try:
        os.write(descriptor, text.encode())
    finally:
        os.close(descriptor)


def _enter_namespaces():
    user, group = os.geteuid(), os.getegid()
    flags = _CLONE_NEWUSER | _CLONE_NEWNS | _CLONE_NEWNET | _CLONE_NEWIPC | _CLONE_NEWPID
    _step("create the namespaces", lambda: _checked(_libc().unshare(flags)))
    if os.path.exists("/proc/self/setgroups"):
        _step("write setgroups", _write_once, "/proc/self/setgroups", "deny")
    # The same numbers inside as outside, so files keep their owner.
    _step("map the user", _write_once, "/proc/self/uid_map", "%d %d 1" % (user, user))
    _step("map the group", _write_once, "/proc/self/gid_map", "%d %d 1" % (group, group))
    _step("bring up the loopback interface", _loopback_up)


def _loopback_up():
    import fcntl

    handle = _checked(_libc().socket(2, 2, 0))  # AF_INET, SOCK_DGRAM: only to name the interface
    try:
        request = struct.pack("16sh22x", b"lo", 0)
        flags = struct.unpack("16sh22x", fcntl.ioctl(handle, _SIOCGIFFLAGS, request))[1]
        fcntl.ioctl(handle, _SIOCSIFFLAGS, struct.pack("16sh22x", b"lo", flags | _IFF_UP))
    finally:
        os.close(handle)


def _mount(source, target, kind, flags, data=None):
    encode = lambda value: None if value is None else os.fsencode(value)  # noqa: E731
    _checked(_libc().mount(encode(source), encode(target), encode(kind), flags, encode(data)))


def _read_only(target, recursive=True):
    attributes = ctypes.create_string_buffer(struct.pack("QQQQ", _MOUNT_ATTR_RDONLY, 0, 0, 0), 32)
    flags = _AT_RECURSIVE if recursive else 0
    _syscall("mount_setattr", _AT_FDCWD, ctypes.c_char_p(os.fsencode(target)), flags, attributes, 32)


def _bind(source, target, writable):
    _mount(source, target, None, _MS_BIND | _MS_REC)
    if not writable:
        _read_only(target)


def _build_root(read, write, tmpfs_megabytes):
    """Replace the root folder by one that holds only what the command may see."""
    # Hold the given paths open first: the new root may be built over them.
    given = []
    for path in sorted(set(read) | set(write), key=len):
        descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
        is_folder = stat.S_ISDIR(os.fstat(descriptor).st_mode)
        given.append((path, descriptor, is_folder, path in write))
    root = next((base for base in _ROOT_BASES if os.path.isdir(base) and not os.path.islink(base)), None)
    if root is None:
        raise OSError(errno.ENOENT, "no folder to build the new root on")
    size = "size=%dm" % tmpfs_megabytes

    _mount(None, "/", None, _MS_REC | _MS_PRIVATE)  # nothing done here reaches the real mounts
    _mount("tmpfs", root, "tmpfs", _MS_NOSUID | _MS_NODEV, "mode=0755,size=4m")
    for name in SYSTEM_FOLDERS:
        path = "/" + name
        if os.path.islink(path):
            os.symlink(os.readlink(path), root + path)
        elif os.path.isdir(path):
            os.mkdir(root + path)
            _bind(path, root + path, writable=False)
    for name in ("proc", "sys"):
        if os.path.isdir("/" + name):
            os.mkdir(root + "/" + name)
            _bind("/" + name, root + "/" + name, writable=False)
    os.mkdir(root + "/dev")
    _mount("tmpfs", root + "/dev", "tmpfs", _MS_NOSUID, "mode=0755,size=1m")
    for name in DEVICES:
        if os.path.exists("/dev/" + name):
            os.close(os.open(root + "/dev/" + name, os.O_WRONLY | os.O_CREAT, 0o644))
            _mount("/dev/" + name, root + "/dev/" + name, None, _MS_BIND)
    os.symlink("/proc/self/fd", root + "/dev/fd")
    for number, name in enumerate(("stdin", "stdout", "stderr")):
        os.symlink("/proc/self/fd/%d" % number, root + "/dev/" + name)
    for path in ("/tmp", "/dev/shm"):
        os.mkdir(root + path)
        _mount("tmpfs", root + path, "tmpfs", _MS_NOSUID | _MS_NODEV, "mode=1777," + size)
    _read_only(root + "/dev", recursive=False)
    for path, descriptor, is_folder, writable in given:
        target = root + path
        if is_folder:
            os.makedirs(target, exist_ok=True)
        elif not os.path.lexists(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.close(os.open(target, os.O_WRONLY | os.O_CREAT, 0o644))
        _bind("/proc/self/fd/%d" % descriptor, target, writable)
        os.close(descriptor)
    _read_only(root, recursive=False)

    os.chdir(root)
    _syscall("pivot_root", ctypes.c_char_p(b"."), ctypes.c_char_p(b"."))
    _checked(_libc().umount2(b".", _MNT_DETACH))  # the old root, now stacked on the new one
    os.chdir("/")


# --------------------------------------------------------------------------
# The rest: privileges, inherited descriptors, limits.


def _drop_capabilities():
    for capability in range(64):
        try:
            _prctl(_PR_CAPBSET_DROP, capability)
        except OSError:
            pass  # not held, or past the last one the kernel knows
    try:
        _prctl(_PR_CAP_AMBIENT, _PR_CAP_AMBIENT_CLEAR_ALL)
    except OSError:
        pass
    header = ctypes.create_string_buffer(struct.pack("Ii", _LINUX_CAPABILITY_VERSION_3, 0), 8)
    nothing = ctypes.create_string_buffer(24)
    _syscall("capset", header, nothing)


def _close_inherited_descriptors(keep=()):
    try:
        numbers = [int(name) for name in os.listdir("/proc/self/fd")]
    except OSError:
        numbers = range(3, 4096)
    for number in numbers:
        if number > 2 and number not in keep:
            try:
                os.close(number)
            except OSError:
                pass


def _limits(options, helpers=0):
    import resource

    megabyte = 1024 * 1024
    # No core files: a crash must not write the command's memory anywhere.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if options.max_processes is not None:
        # The processes of this wrapper that stay are counted by the kernel too.
        resource.setrlimit(resource.RLIMIT_NPROC, (options.max_processes + helpers,) * 2)
    if options.max_memory_mb is not None:
        resource.setrlimit(resource.RLIMIT_AS, (options.max_memory_mb * megabyte,) * 2)
    if options.max_file_mb is not None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (options.max_file_mb * megabyte,) * 2)


def _link_folders(path):
    """Every folder that holds a symbolic link on the way from ``path`` to the file it names.

    Inside, only the folders that were given exist. A program that is reached through links needs each folder that
    one of them sits in: /usr/local/bin/python3.12 can be a link to a Python that uv installed, and uv itself reaches
    that Python through a folder that is a link to the real one.
    """
    folders, todo = [], os.path.abspath(path)
    for _ in range(64):
        at, parts = "/", todo.split("/")[1:]
        for place, part in enumerate(parts):
            step = os.path.join(at, part)
            if os.path.islink(step):
                if at not in folders:
                    folders.append(at)
                todo = os.path.normpath(os.path.join(at, os.readlink(step), *parts[place + 1:]))
                break
            at = step
        else:
            break
    return folders


def _python_folders():
    """Where this interpreter lives, when that is outside the system folders, and each folder that a link to it leads through.

    Never the home folder or a folder above it: a link that sits there is no reason to show all of it to the command.
    """
    folders, home = [], os.path.realpath(os.path.expanduser("~"))
    for path in [os.path.realpath(path) for path in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)] + _link_folders(sys.executable):
        if path.count("/") >= 2 and path.split("/")[1] not in SYSTEM_FOLDERS and path not in folders and not (home + "/").startswith(path + "/"):
            folders.append(path)
    return folders


def _given_paths(paths, what):
    resolved = []
    for path in paths:
        real = os.path.realpath(path)
        if not os.path.exists(real):
            raise ConfineError("the %s path does not exist: %s" % (what, path))
        if real == "/" or real.split("/")[1] in ("proc", "sys", "dev"):
            raise ConfineError("the %s path cannot be %s" % (what, real))
        if real not in resolved:
            resolved.append(real)
    return resolved


def _full_is_possible():
    """Try the namespaces in a child, so that this process is still untouched."""
    child = os.fork()
    if child == 0:
        try:
            _enter_namespaces()
            _mount(None, "/", None, _MS_REC | _MS_PRIVATE)
        except BaseException:
            os._exit(1)
        os._exit(0)
    return os.waitpid(child, 0)[1] == 0


def _apply(level, abi, read, write, options, keep=(), helpers=0):
    """Everything that needs no namespace, in the order the kernel asks for."""
    _prctl(_PR_SET_NO_NEW_PRIVS, 1)
    _drop_capabilities()
    _close_inherited_descriptors(keep)
    _landlock(level, abi, read, write)
    _seccomp(level)
    _limits(options, helpers)
    os.environ[LEVEL_VARIABLE] = level


def _execute(command):
    """Become the command. Comes back only when that failed, with the status to end with."""
    try:
        os.execvp(command[0], command)
    except FileNotFoundError:
        sys.stderr.write("confine_linux: command not found inside the confinement: %s\n" % command[0])
        return EXIT_NOT_FOUND
    except OSError as error:
        sys.stderr.write("confine_linux: cannot run %s: %s\n" % (command[0], error.strerror))
        return EXIT_CANNOT_EXEC


def _own_session():
    # Its own session and process group: a signal sent to "the whole group"
    # from inside stays inside, and the terminal is no longer its to type into.
    try:
        os.setsid()
    except OSError:
        pass  # already leads a group of its own


def _signal_quietly(process, number):
    try:
        os.kill(process, number)
    except OSError:
        pass


# The signals a caller may send to the wrapper that are passed on to the command.
_PASSED_ON = ("SIGHUP", "SIGINT", "SIGQUIT", "SIGTERM", "SIGUSR1", "SIGUSR2")


def _run_full(abi, read, write, options, command):
    """Three processes: this one waits outside, the first inside reaps, the command runs."""
    import signal

    passed_on = [getattr(signal, name) for name in _PASSED_ON]
    start = os.getcwd()
    _enter_namespaces()
    try:
        _build_root(read, write, options.tmpfs_mb)
    except OSError as error:
        raise ConfineError("could not build the root folder of the full level: %s" % error)
    try:
        os.chdir(start)
    except OSError:
        pass  # the starting folder is not among those the command may see
    go_read, go_write = os.pipe()
    told_read, told_write = os.pipe()
    first = os.fork()  # process 1 of the new PID namespace
    if first == 0:
        status = EXIT_NOT_CONFINED
        try:
            os.close(go_write)
            os.close(told_read)
            # If the wrapper is killed, so is this process, and with it everything inside.
            _prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
            if os.read(go_read, 1) == b"1":
                os.close(go_read)
                status = _first_process(abi, read, write, options, command, passed_on, told_write)
        except (ConfineError, OSError) as error:
            sys.stderr.write("confine_linux: could not apply the full level: %s\n" % error)
        finally:
            os._exit(status)
    os.close(go_read)
    os.close(told_write)
    for number in passed_on:
        signal.signal(number, lambda received, frame: _signal_quietly(first, received))
    os.write(go_write, b"1")
    os.close(go_write)
    own = os.waitpid(first, 0)[1]
    told = os.read(told_read, 32)
    return _end_like(int(told) if told.isdigit() else own)


def _first_process(abi, read, write, options, command, passed_on, told_write):
    """Process 1 inside: confine, start the command, reap, report how it ended."""
    import signal

    _own_session()
    try:
        # A view of /proc that shows only the processes inside.
        _mount("proc", "/proc", "proc", _MS_NOSUID | _MS_NODEV | _MS_NOEXEC)
    except OSError:
        pass  # refused where /proc is partly covered, as inside a container: the outer view stays
    _apply("full", abi, read, write, options, keep=(told_write,), helpers=2)
    # The command must not look into this process: it holds the pipe that reports how it ended.
    _prctl(_PR_SET_DUMPABLE, 0)
    signal.pthread_sigmask(signal.SIG_BLOCK, passed_on)
    running = os.fork()
    if running == 0:
        status = EXIT_CANNOT_EXEC
        try:
            os.close(told_write)
            _own_session()
            signal.pthread_sigmask(signal.SIG_UNBLOCK, passed_on)
            status = _execute(command)  # a new program can be looked into again, by its own kind
        finally:
            os._exit(status)
    for number in passed_on:
        signal.signal(number, lambda received, frame: _signal_quietly(running, received))
    signal.pthread_sigmask(signal.SIG_UNBLOCK, passed_on)
    while True:
        finished, status = os.wait()  # also reaps what was orphaned inside
        if finished == running:
            break
    os.write(told_write, b"%d" % status)
    return 0  # when process 1 ends, the kernel kills whatever is left inside


def _end_like(status):
    """End this process the way the command ended: same exit status, or same signal."""
    if not os.WIFSIGNALED(status):
        return os.WEXITSTATUS(status)
    import resource
    import signal

    number = os.WTERMSIG(status)
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        signal.signal(number, signal.SIG_DFL)
    except (OSError, ValueError):
        pass
    _signal_quietly(os.getpid(), number)
    return 128 + number


def run(options, command):
    """Confine this process and run the command in it.

    Returns an exit status, or does not return because the command took this
    process over. Raises ConfineError when the confinement could not be
    applied; nothing was run then.
    """
    if not sys.platform.startswith("linux"):
        raise ConfineError("this only works on Linux")
    abi, why_not = landlock_abi()
    if not abi:
        raise ConfineError(why_not)
    write = _given_paths(options.write, "--write")
    read = _given_paths(list(options.read) + _python_folders(), "--read")
    level = options.level
    if level == "best":
        level = "full" if _full_is_possible() else "reduced"
    if level == "reduced" and options.max_processes is not None:
        raise ConfineError(
            "--max-processes needs the full level: without a user namespace the limit "
            "would count every process of this user, not those of the command"
        )
    try:
        if level == "full":
            return _run_full(abi, read, write, options, command)
        # Nothing but the --write folders is writable here, /tmp included.
        temporary = os.path.realpath(os.environ.get("TMPDIR") or "/tmp")
        if write and not any(temporary == path or temporary.startswith(path + "/") for path in write):
            os.environ["TMPDIR"] = write[0]
        _own_session()
        _apply(level, abi, read, write, options)
    except OSError as error:
        raise ConfineError("could not apply the %s level: %s" % (level, error))
    return _execute(command)


# --------------------------------------------------------------------------
# For callers.


def command_prefix(
    write=(),
    read=(),
    level="full",
    max_processes=None,
    max_memory_mb=None,
    max_file_mb=None,
    tmpfs_mb=None,
    python=None,
):
    """The argument list to put in front of a command to run it confined.

    ``write`` and ``read`` are folders or files the command may change or
    only read; it can always read the system folders and this Python.
    ``level`` is ``"full"``, ``"reduced"`` or ``"best"`` (full where the
    machine allows it, reduced otherwise). The limits are per process, except
    ``max_processes``, which counts every process of the confined command and
    needs the full level. The wrapper exits with 125 and a line on stderr when
    it cannot confine, and then nothing has been run.
    """
    if level not in LEVELS:
        raise ValueError("level must be one of %s" % ", ".join(LEVELS))
    prefix = [python or sys.executable, "-I", os.path.abspath(__file__), "--level", level]
    for path in write:
        prefix += ["--write", os.fspath(path)]
    for path in read:
        prefix += ["--read", os.fspath(path)]
    for name, value in (
        ("--max-processes", max_processes),
        ("--max-memory-mb", max_memory_mb),
        ("--max-file-mb", max_file_mb),
        ("--tmpfs-mb", tmpfs_mb),
    ):
        if value is not None:
            prefix += [name, str(int(value))]
    return prefix + ["--"]


_SELF_TEST = r"""
import os, socket, sys
level, scratch, outside = sys.argv[1:4]
problems = []
with open(os.path.join(scratch, "probe"), "w") as handle:
    handle.write("x")
try:
    open(os.path.join(outside, "probe"), "w").close()
    problems.append("a file could be created outside the write folder")
except OSError:
    pass
if level == "full":
    with socket.socket() as server, socket.socket() as client:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client.settimeout(5)
        client.connect(server.getsockname())
else:
    try:
        socket.socket().close()
        problems.append("a socket could be created")
    except OSError:
        pass
print("; ".join(problems) or "confined")
"""


def _try(level):
    """Run a small command at a level in a child process, once. (worked, in plain words)."""
    if level not in _tried:
        _tried[level] = _try_now(level)
    return _tried[level]


_tried = {}


def _try_now(level):
    import subprocess
    import tempfile

    if not sys.platform.startswith("linux"):
        return False, "this only works on Linux"
    try:
        with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryDirectory() as outside:
            command = command_prefix(write=[scratch], level=level)
            # The interpreter itself, not a link to it. An environment's `python` can lead through a folder that is not
            # inside: uv links through an alias of its Python's folder. This small test needs no environment.
            command += [os.path.realpath(sys.executable), "-I", "-c", _SELF_TEST, level, scratch, outside]
            done = subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60
            )
            leaked = os.path.exists(os.path.join(outside, "probe"))
    except (OSError, subprocess.SubprocessError) as error:
        return False, "the trial run failed: %s" % error
    said = done.stdout.decode(errors="replace").strip()
    errors = done.stderr.decode(errors="replace").strip()
    if done.returncode == EXIT_NOT_CONFINED:
        return False, errors.replace("confine_linux: ", "", 1) or "the wrapper refused"
    if done.returncode != 0 or said != "confined" or leaked:
        return False, "the trial run was not confined as intended: %s" % (said or errors or done.returncode)
    abi = landlock_abi()[0]
    if level == "full":
        return True, "full: user, network, mount, IPC and PID namespaces, Landlock (ABI %d) and seccomp" % abi
    return True, "reduced: Landlock (ABI %d) and seccomp, with no sockets at all" % abi


def available(reduced_ok=False):
    """Whether a command can be confined on this machine, and the reason.

    Tested by confining a small command in a child process, once per process.
    The answer is yes only when the full level works, unless ``reduced_ok``:
    then the reduced level, which has no TCP even on 127.0.0.1 and no named
    UNIX sockets, also counts.
    """
    worked, words = _try("full")
    if worked or not reduced_ok:
        return worked, words
    reduced, reduced_words = _try("reduced")
    if reduced:
        return True, "%s. The full level is not possible: %s" % (reduced_words, words)
    return False, "%s. The reduced level is not possible either: %s" % (words, reduced_words)


def status():
    """What this machine offers, as plain data for a log or a report."""
    abi, why_not = landlock_abi() if sys.platform.startswith("linux") else (0, "this only works on Linux")
    full, reduced = _try("full"), _try("reduced")
    settings = {}
    for name in (
        "kernel/unprivileged_userns_clone",
        "kernel/apparmor_restrict_unprivileged_userns",
        "user/max_user_namespaces",
    ):
        settings[name.replace("/", ".")] = _read_text("/proc/sys/" + name)
    return {
        "kernel": os.uname().release if hasattr(os, "uname") else None,
        "machine": _MACHINE,
        "landlock_abi": abi,
        "landlock_missing": why_not or None,
        "security_modules": _read_text("/sys/kernel/security/lsm"),
        "settings": settings,
        "full": {"works": full[0], "detail": full[1]},
        "reduced": {"works": reduced[0], "detail": reduced[1]},
        # Whether a signal can reach a process outside the confinement. The full level has
        # its own process numbers; the reduced level relies on Landlock ABI 6 (Linux 6.12).
        "signals_stay_inside": {"full": True, "reduced": abi >= 6},
    }


_USAGE = """usage: confine_linux [options] -- command [argument ...]

Run a command confined: no network beyond its own loopback, writes only where allowed.

  --write PATH         a folder (or file) the command may change; may be repeated
  --read PATH          a folder (or file) it may read besides the system folders; may be repeated
  --level LEVEL        full (the default), reduced, or best: full where possible, else reduced
  --max-processes N    processes the command may have at once (full level only)
  --max-memory-mb N    address space of each process
  --max-file-mb N      size of any one file written
  --tmpfs-mb N         size of the private /tmp and of /dev/shm (full level; default 256)
  --status             print what this machine offers, as JSON, and stop
"""


class Options(object):
    def __init__(self):
        self.write, self.read, self.level, self.status = [], [], "full", False
        self.max_processes = self.max_memory_mb = self.max_file_mb = None
        self.tmpfs_mb = 256


def parse(arguments):
    """The wrapper's own arguments, before the "--". Raises ValueError with what is wrong."""
    options, position = Options(), 0
    numbers = ("--max-processes", "--max-memory-mb", "--max-file-mb", "--tmpfs-mb")
    while position < len(arguments):
        name, equals, value = arguments[position].partition("=")
        position += 1
        if name == "--status" and not equals:
            options.status = True
            continue
        if name not in ("--write", "--read", "--level") + numbers:
            raise ValueError("unknown option %s" % name)
        if not equals:
            if position == len(arguments):
                raise ValueError("%s needs a value" % name)
            value = arguments[position]
            position += 1
        if name in ("--write", "--read"):
            getattr(options, name[2:]).append(value)
        elif name == "--level":
            if value not in LEVELS:
                raise ValueError("--level must be one of %s" % ", ".join(LEVELS))
            options.level = value
        else:
            if not value.isdigit() or int(value) < 1:
                raise ValueError("%s needs a whole number above zero" % name)
            setattr(options, name[2:].replace("-", "_"), int(value))
    return options


def main(arguments=None):
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    command = []
    if "--" in arguments:
        split = arguments.index("--")
        arguments, command = arguments[:split], arguments[split + 1:]
    if "--help" in arguments or "-h" in arguments:
        sys.stdout.write(_USAGE)
        return 0
    try:
        options = parse(arguments)
        if not options.status and not command:
            raise ValueError("no command given after --")
    except ValueError as error:
        sys.stderr.write("confine_linux: %s\n%s" % (error, _USAGE))
        return 2
    if options.status:
        import json

        print(json.dumps(status(), indent=2))
        return 0
    try:
        return run(options, command)
    except ConfineError as error:
        sys.stderr.write("confine_linux: %s\n" % error)
        return EXIT_NOT_CONFINED


if __name__ == "__main__":
    sys.exit(main())
