# Confining a command on Linux without Docker (experimental)

`python/runner-core/src/infergrade/confine_linux.py` runs a command so that it cannot reach the
network or change files outside the folders it is given. It is meant for grading code that a model
wrote. It uses only the Linux kernel and the Python standard library: no Docker, no root, nothing
to install.

**One thing uses it:** [LiveCodeBench](livecodebench.md) tests a model's programs at the full
level where `available()` says yes. That path has run the real harness inside a Linux container
only, not on a Linux machine itself. Docker stays the way to grade on a machine where
`available()` says no.

## Use

```python
from infergrade import confine_linux

works, why = confine_linux.available()        # tried once, in a child process
if works:
    prefix = confine_linux.command_prefix(
        write=[scratch],                       # folders the command may change
        read=[harness_folder, its_python],     # folders it may read, besides the system's
        max_processes=256, max_memory_mb=4096,
    )
    process = subprocess.Popen(prefix + ["python3", "grade.py"], cwd=scratch, env=clean_environment,
                               start_new_session=True)
    ...
    os.killpg(process.pid, signal.SIGKILL)     # full: stops everything inside. reduced: see below
```

The prefix is `[python, "-I", ".../confine_linux.py", "--level", ..., "--write", ..., "--"]`. The
file is run by its path, so it works from a source checkout and under `-I`.

- The exit status, stdout and stderr are the command's. A command killed by a signal ends the
  wrapper with the same signal.
- The wrapper's own failures: `125` with one line on stderr when it cannot confine (nothing was
  run), `127` command not found inside, `126` cannot be run, `2` wrong arguments.
- The command finds the level in the environment variable `INFERGRADE_CONFINE`.
- `python3 -I confine_linux.py --status` prints what the machine offers, as JSON.

What the caller must do itself:

- **Give every folder the command needs** that is not a system folder (`/usr`, `/bin`, `/lib*`,
  `/etc`, `/opt`, `/nix`, `/gnu`): the harness, its virtual environment and the real location
  of that environment's Python. The Python that runs the wrapper is added automatically. Paths
  are resolved first; a path reached through a symlink in a hidden folder will not exist inside.
- **Pass a clean environment.** Variables are handed on unchanged, tokens included. Point `HOME`
  at the scratch folder if the command wants one.
- **Treat what is left in the write folders as untrusted**: symlinks to anywhere, named pipes
  that block a reader, very large files.
- **Set a time limit** and kill as shown above. Nothing here limits CPU time.
- Decide once with `available()` and pass the level. `--level best` tries the namespaces in an
  extra child process on every start.

## Two levels

`available()` answers yes only for the **full** level. `available(reduced_ok=True)` also accepts
the **reduced** level, which is only good for a command that reads, computes and writes.

| | full | reduced |
|---|---|---|
| Needs | unprivileged user namespaces, Landlock (Linux 5.13) | Landlock (Linux 5.13) |
| Mechanisms | user, network, mount, IPC and PID namespaces; Landlock; seccomp | Landlock; seccomp |
| Network outside the machine | none: its own network with only loopback | none: no socket can be made |
| TCP on 127.0.0.1 between its own processes | yes, any port | **no** |
| UNIX sockets | its own, by name or abstract | **only connected stream pairs** (`socketpair()`) |
| Folders it sees | system folders, the given folders, a private `/tmp` and `/dev/shm`, six device files | everything is there; it can read system folders, `/proc`, `/sys`, six device files and the given folders |
| Writes | given `--write` folders, private `/tmp` and `/dev/shm` (in memory, 256 MB each), `/dev/null` | given `--write` folders, `/dev/null`. `TMPDIR` is set to the first one |
| `chmod`, `chown`, times, extended attributes | work inside the write folders only | **refused everywhere**, also inside the write folders |
| `multiprocessing` | `Process`, `Pipe`, `Queue`, `Pool`, `Manager`; fork, spawn and forkserver | `Process` and `Pipe` only (no semaphores, no `Manager`) |
| Other processes of the user | cannot be seen or signalled | visible in `/proc`; signals refused from Linux 6.12 (Landlock ABI 6), **not before**; their limits, priority and CPUs cannot be changed |
| What is left when it ends | nothing: the kernel kills what remains | whatever it started and did not stop. Killing the group stops it, **except a process that moved to a session of its own** |
| `--max-processes` | counts the command's own processes | refused (it would count all of the user's) |

At both levels: `no_new_privs`, no capabilities, descriptors above 2 closed, no core files, its
own session, `--max-memory-mb` (address space of each process) and `--max-file-mb` (any one file).

The seccomp filter is a short list of refusals, not a list of what is allowed. At both levels:
the kernel key store, `io_uring`, `bpf`, `userfaultfd`, `perf_event_open`, a user namespace
inside the confinement, `socketpair` of any kind but UNIX, typing into the terminal (`TIOCSTI`,
`TIOCLINUX`), and every call made the 32-bit way. Full level: sockets other than UNIX, IPv4, IPv6 and netlink (`AF_VSOCK` ignores the network
namespace and talks to the hypervisor). Reduced level: `socket`, `connect`, a `socketpair` that
is not a stream (a datagram pair can send to the named socket of any service on the machine: an
independent review found that, and a test now replays it), all changes of file metadata,
System V IPC, POSIX message queues, `kill(-1)`, and setting limits, priority or CPUs of any
process but the caller (so `resource.prlimit(os.getpid(), ...)` fails where `setrlimit` works).

In the full level the wrapper does not `exec` the command: a PID namespace needs a first process
that stays. The wrapper waits outside, passes on `HUP`, `INT`, `QUIT`, `TERM`, `USR1` and `USR2`,
and ends as the command ended. Killing the wrapper kills everything inside. That is two small
Python processes more for each confined command.

## What it does not stop

- **Reading.** System folders (`/etc/passwd`, host names, installed software), `/proc` and `/sys`
  (hardware, mounts; at the reduced level the command lines of all processes), the given folders,
  and the environment. It cannot send any of it anywhere.
- **A UNIX socket inside a given folder.** Folders are hidden, sockets are not filtered. Do not
  give a folder that holds the socket of a running service (Docker, a desktop session, an agent).
- **Using up the machine.** CPU time is unlimited. Memory is limited per process only, and only
  when asked. The private `/tmp` and `/dev/shm` use up to 256 MB of memory each (`--tmpfs-mb`).
  A write folder can be filled; `--max-file-mb` limits one file, not their number.
- **The reduced level and other processes of the user.** Before Linux 6.12 the command can
  signal them one by one (`pkill` would); `status()["signals_stay_inside"]` says which it is.
- **Advisory file locks** on files it can read, at either level.
- **What the caller hands in.** Standard input, output and error are the caller's. If output is a
  file, the command can overwrite or truncate it through the descriptor it holds (it cannot
  reopen it for more).
- **Kernel bugs.** Model-written code runs on the real kernel as the real user. A user namespace
  inside and several rarely needed interfaces are refused, the rest of the system calls are not.
- **A crash report.** Core files are off, but a system crash handler installed as a pipe may still
  be told of a crash.
- A `--read` path inside a `--write` folder stays read-only at the full level only.
- The process limit does not hold for root: the kernel exempts it.

## Where each level worked

Each row is the whole test module, `python/runner-core/tests/test_confine_linux.py`, passing with
the stated level required. Real hosts are GitHub's runners (workflow `Confine Linux`).

| Where | Kernel | Landlock | full | reduced |
|---|---|---|---|---|
| Ubuntu 22.04 host, x86_64, as shipped | 6.8.0-1077-azure | ABI 4 | works | works |
| Ubuntu 22.04 host, `kernel.unprivileged_userns_clone=0` | same | ABI 4 | refused | works |
| Ubuntu 24.04 host, x86_64, as shipped | 7.0.0-1020-azure | ABI 8 | **refused** | works |
| Ubuntu 24.04 host, aarch64, as shipped | 7.0.0-1020-azure | ABI 8 | **refused** | works |
| Ubuntu 24.04 hosts, x86_64 and aarch64, `kernel.apparmor_restrict_unprivileged_userns=0` | same | ABI 8 | works | works |
| Docker Desktop container (linuxkit, aarch64), as Docker starts it | 7.0.14-linuxkit | ABI 8 | refused | works |
| The same with `--security-opt seccomp=unconfined`, to learn only | same | ABI 8 | works, except its own `/proc` | works |

- **Ubuntu 23.10 and later refuse the full level as shipped.** AppArmor lets a program without a
  profile create a user namespace but gives it no privileges there: the namespaces are created and
  the next step, writing `/proc/self/setgroups`, is denied. The kernel log shows
  `profile="unprivileged_userns" ... capname="sys_admin"`. `available()` says so. On such a
  machine the answer is a container, or not to use this. This module does not work around the
  restriction and tells nobody to lift it. See the
  [note for developers](#note-for-developers-ubuntus-restriction-on-user-namespaces).
- Inside a container started by Docker with its usual profile the full level is refused, because
  that profile forbids creating user namespaces. Where a container allows them but covers parts
  of `/proc`, the kernel refuses a fresh `/proc`; the command then still cannot signal anything
  outside, but it can read the outer process list.
- A kernel may add unconfigured tunnel devices (`tunl0`, `sit0`) to a new network namespace. None
  is up; the tests check that.
- In the containers above the module also passed on Python 3.8 and 3.14 and on Alpine (musl).
  A start costs about 10 ms at the reduced level and about 20 ms at the full level on the hosts,
  measured against starting Python alone.

Not tried: Debian, Fedora, Arch, RHEL, NixOS, WSL 2; kernels 5.13 to 6.7 (Landlock ABI 1 to 3);
hosts with SELinux; the kernels that a desktop install of Ubuntu 24.04 has (6.8 to 6.17: GitHub's
24.04 image runs 7.0); a real LiveCodeBench or SciCode harness.

## How it works, in order

1. Check that the kernel has Landlock. Resolve the given paths.
2. Full level only: `unshare` into new user, mount, network, IPC and PID namespaces; map the
   user to the same number; bring up `lo`; build a root folder in memory that holds read-only
   views of the system folders and the given folders, writable views of the `--write` folders,
   a private `/tmp`, `/dev/shm` and six device files; `pivot_root` into it; start process 1 of
   the PID namespace and mount its own `/proc`.
3. `no_new_privs`; drop all capabilities; close inherited descriptors.
4. Landlock: read everywhere that is visible (full) or only in the listed places (reduced);
   write only where allowed; from ABI 6 also no signals and no abstract UNIX sockets outside.
5. The seccomp filter, written directly as classic BPF, for x86_64 or aarch64.
6. Limits, then the command.

A step that fails ends the wrapper with `125`. It never goes on with less than was asked for.

The system call numbers and constants were read from the kernel headers (`linux-libc-dev` for
aarch64 and its amd64 cross package) and from the kernel's system call tables, not written from
memory. The tests run the filter in a small interpreter for both architectures on any system, and
on Linux call every refused system call for real.

## Tests

```bash
PYTHONPATH=python/runner-core/src python3 -m unittest discover \
  -s python/runner-core/tests -p "test_confine_linux.py"
```

On macOS only the filter and argument tests run. On Linux a level the machine cannot provide is
skipped, unless `INFERGRADE_CONFINE_EXPECT` is `full` or `reduced`: then it must work, and with
`reduced` the full level must be refused. The workflow sets it for every host.

## Note for developers: Ubuntu's restriction on user namespaces

This is not an instruction for people who run benchmarks. It is here so that a developer who
meets the refusal knows what is behind it.

Ubuntu 23.10 and later let only programs with an AppArmor profile that says so use a user
namespace with privileges inside it. Ubuntu's reason is the kernel: a user namespace gives an
ordinary program access to kernel interfaces that are otherwise root's, and those have been part
of many privilege escalations. The switch is `kernel.apparmor_restrict_unprivileged_userns`.

- **Setting it to 0 lifts the restriction for every program on the machine,** not for this one:
  every process of every user can then create user namespaces with full privileges inside, which
  is exactly the kernel surface that Ubuntu closed. The rows of the table above that name the
  setting were made on throwaway test machines to learn what the module does there. Runner never
  sets it, no message of Runner's names it, and the guides do not recommend it.
- **The narrow way that Ubuntu intends is an AppArmor profile for one program,** by the path of
  its executable, that allows `userns`. Ubuntu ships such profiles, for bubblewrap for one. For
  this module it would take more than a file:
  - **A program of its own at a fixed path.** A profile is tied to an executable. This module is
    a Python file, so the executable is the Python that runs it: uv's, an environment's, the
    system's. A profile for that path would allow user namespaces to every script that this
    Python runs, which is not narrow. It needs a small launcher that does what this module does
    and nothing else, installed where the profile names it.
  - **A confining profile, not an unconfined one.** The short form in Ubuntu's own examples,
    `flags=(unconfined)` with `userns`, would make that launcher a way around the restriction for
    anyone who can start it, since its purpose is to run a command that it is given. Ubuntu's
    own notes call such profiles a trivial bypass. The profile would have to allow the
    namespaces, the mounts and the few capabilities that the launcher uses, and nothing else.
  - **Root, once, on each machine,** to put the profile in `/etc/apparmor.d/` and load it with
    `apparmor_parser`, which in practice means a package that installs both. And it has to be
    tested on each Ubuntu release, because how the restriction is applied has changed from one
    release to the next.

  None of this is built.
