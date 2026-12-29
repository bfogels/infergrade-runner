"""`infergrade update` against a release served on this machine and installs made in a temporary folder. No real app, release or signature is used."""
import argparse
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import plistlib
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import place_file, self_update as update

BEFORE = {}


def process_state():
    mask = os.umask(0)
    os.umask(mask)
    return {"signals": [signal.getsignal(one) for one in update.STOPPING], "folder": os.getcwd(), "mask": mask, "environment": dict(os.environ)}


def setUpModule():
    BEFORE.update(process_state())


def tearDownModule():
    """Later tests in the same process find everything as it was."""
    if process_state() != BEFORE:
        raise AssertionError("a test left the process changed")


REPO = Path(__file__).resolve().parents[3]
APP = "InferGrade Runner.app"
SIDECAR = "Contents/MacOS/infergrade-sidecar"


def packed(files, links=()):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name, (text, mode) in files.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(text), mode
            archive.addfile(member, io.BytesIO(text))
        for name, target in links:
            member = tarfile.TarInfo(name)
            member.type, member.linkname = tarfile.SYMTYPE, target
            archive.addfile(member)
    return data.getvalue()


def app_files(version):
    plist = plistlib.dumps({"CFBundleIdentifier": update.BUNDLE_ID, "CFBundleShortVersionString": version})
    return {APP + "/Contents/Info.plist": (plist, 0o644), APP + "/" + SIDECAR: (b"", 0o755),
            APP + "/Contents/Resources/runner-core/src/infergrade/self_update.py": (b"", 0o644)}


def linux_files(version, starts=True):
    core = "runner/python/runner-core/src/infergrade/"
    code = "import sys\nprint('infergrade %s')\nsys.exit(%d)\n" % (version, 0 if starts else 1)
    return {"bin/infergrade-runner": (b"#!/bin/sh\nexit 0\n", 0o755), core + "__init__.py": (b"", 0o644),
            core + "cli.py": (code.encode(), 0o644), core + "self_update.py": (b"", 0o644)}


def lay_out(folder, files):
    for name, (text, mode) in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text)
        path.chmod(mode)


def snapshot(folder):
    """Every file and link below, with its content."""
    return {str(path.relative_to(folder)): os.readlink(str(path)) if path.is_symlink() else path.read_bytes() if path.is_file() else None
            for path in sorted(folder.rglob("*"))}


class Site:
    """The project's releases as GitHub serves them: `latest` redirects, and any path can be made to answer something else."""

    def __init__(self, case):
        self.files, self.redirects, self.asked, self.headers = {}, {}, [], []
        site = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                site.asked.append(self.path)
                site.headers.append(dict(self.headers))
                if self.path in site.redirects:
                    self.send_response(302)
                    self.send_header("Location", site.redirects[self.path])
                    self.end_headers()
                    return
                found = site.files.get(self.path)
                self.send_response(200 if found is not None else 404)
                self.send_header("Content-Length", str(len(found or b"")))
                self.end_headers()
                self.wfile.write(found or b"")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        case.addCleanup(thread.join)
        case.addCleanup(self.server.server_close)
        case.addCleanup(self.server.shutdown)
        self.base = "http://127.0.0.1:%d/releases" % self.server.server_port

    def publish(self, version, archives, notes="Pair again after this update.", spoil=None):
        manifest = json.dumps({"version": version, "notes": notes, "platforms": {}}).encode()
        files = {**archives, update.MANIFEST: manifest}
        sums = "".join("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in files.items())
        if spoil:
            files[spoil] = files[spoil][:-1] + b"?"
        for name, data in {**files, update.SUMS: sums.encode()}.items():
            self.files["/releases/download/v%s/%s" % (version, name)] = data
        self.redirects["/releases/latest/download/" + update.MANIFEST] = "%s/download/v%s/%s" % (self.base, version, update.MANIFEST)


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for one in update.STOPPING:  # a test that calls a step by itself leaves them switched off
            self.addCleanup(signal.signal, one, signal.getsignal(one))
        self.site, self.running = Site(self), []
        for patch in (mock.patch.object(update, "programs", lambda: list(self.running)),
                      mock.patch.object(update, "RELEASES", self.site.base),
                      mock.patch.object(update, "allowed", lambda url: url.startswith(self.site.base + "/")),
                      mock.patch.dict(os.environ, {"HOME": str(self.root / "home"), "INFERGRADE_BIN_DIR": str(self.root / "commands")})):
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, **options):
        out, err = io.StringIO(), io.StringIO()
        args = argparse.Namespace(**{"check": False, "rollback": False, "accept_checksum_only": True, **options})
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = update.command(args, self.installed())
        self.said = out.getvalue() + err.getvalue()
        return code

    def strangers(self, folder):
        """Files, a folder with a file and a link that are somebody else's, at names that this command has used or could."""
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir(exist_ok=True)
        (elsewhere / "file").write_text("preserve")
        (folder / ".infergrade-update").mkdir(mode=0o700)
        (folder / ".infergrade-update/marker").write_text("preserve")
        (folder / ".infergrade-update/work").mkdir()
        (folder / ".infergrade-update/work/marker").write_text("preserve")
        (folder / ".infergrade-runner.update").write_text("preserve")
        (folder / ".infergrade.update").symlink_to(elsewhere / "file")
        (folder / ".infergrade-update-abc").write_text("preserve")
        return self.kept_strangers([folder / name for name in (".infergrade-update/marker", ".infergrade-update/work/marker", ".infergrade-runner.update",
                                                                ".infergrade.update", ".infergrade-update-abc")] + [elsewhere / "file"])

    def kept_strangers(self, paths):
        return {path: (path.is_symlink(), path.read_text() if path.exists() else None) for path in paths}

    def snapshot(self):
        """Without the lock, which stays for good."""
        found = snapshot(self.root)
        for name in [name for name in found if name.endswith(update.LOCK)]:
            self.assertEqual(found.pop(name), b"")
        return found

    def unchanged(self, code, *words, **options):
        """The command ends with this code, says these words, and every file is as it was."""
        before = self.snapshot()
        self.assertEqual(self.call(**options), code, self.said)
        for word in words:
            self.assertIn(word, self.said)
        self.assertRegex(self.said, "Nothing was changed|The installed version was not changed")
        self.assertEqual(self.snapshot(), before)


class MacTests(Case):
    """The Mac app is only told about."""

    def setUp(self):
        super().setUp()
        lay_out(self.root / "Applications", app_files("1.0.0"))

    def installed(self):
        return update.detect(self.root / "Applications" / APP / "Contents/Resources/runner-core/src/infergrade/self_update.py", "darwin")

    def test_check(self):
        for version, code in (("1.0.0", update.UP_TO_DATE), ("1.1.0", update.REFUSED)):
            self.site.publish(version, {})
            self.unchanged(code, "Installed: InferGrade Runner 1.0.0, the Mac app at", "Latest release: %s." % version, "choose Check for updates", check=True)

    def test_update_and_rollback_change_nothing_and_ask_nobody(self):
        self.site.publish("1.1.0", {})
        for options in ({}, {"rollback": True}):
            self.unchanged(update.REFUSED, "choose Check for updates in its settings", "install that version's .dmg", **options)
        self.assertEqual(self.site.asked, [])


class LinuxTests(Case):
    def setUp(self):
        super().setUp()
        self.releases, self.commands = self.root / "infergrade/releases", self.root / "commands"
        self.commands.mkdir()
        self.old = self.releases / ("1.0.0-" + "a" * 64)
        lay_out(self.old, linux_files("1.0.0"))
        update.finish_release(self.old, self.old)
        place = self.root / "one"
        (self.root / "other").mkdir()
        place.mkdir()
        if not place_file.exchange(place, self.root / "other"):
            self.skipTest("this disk cannot swap two names in one step")
        for name in update.COMMANDS:
            (self.commands / name).symlink_to(self.old / "bin" / name)

    def installed(self):
        return update.detect((self.commands / "infergrade").resolve().parent.parent / update.CORE / "self_update.py", "linux")

    def publish(self, version, starts=True, spoil=None, links=()):
        name = "infergrade-runner-%s-linux-x86_64.tar.gz" % version
        data = packed(linux_files(version, starts), links)
        self.site.publish(version, {name: data}, spoil=spoil and name)
        return self.releases / ("%s-%s" % (version, hashlib.sha256(data).hexdigest()))

    def runs(self):
        return subprocess.run([str(self.commands / "infergrade"), "x"], stdout=subprocess.PIPE).stdout.decode().split()[-1]

    def links(self):
        return {(self.commands / name).resolve().parent.parent for name in update.COMMANDS}

    def test_update_rollback_and_forward_again(self):
        new = self.publish("1.1.0")
        self.unchanged(update.UPDATED, "the Linux install at", "point the command links at it", check=True)
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((self.runs(), self.links()), ("1.1.0", {new}))
        self.assertTrue(self.old.is_dir())
        self.assertEqual(self.call(rollback=True), update.UPDATED, self.said)
        self.assertEqual((self.runs(), self.links()), ("1.0.0", {self.old}))
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertIn("holds the same files", self.said)
        self.assertEqual(self.runs(), "1.1.0")

    def left(self, code, *words, **options):
        """The command ends with this code. The links are as they were, and all that is new is the whole release, which the message names."""
        before = self.snapshot()
        self.assertEqual(self.call(**options), code, self.said)
        for word in words:
            self.assertIn(word, self.said)
        after = self.snapshot()
        self.assertEqual({name: after.get(name) for name in before}, before)
        folders = {name.split("/")[2] for name in set(after) - set(before)}
        self.assertEqual(len(folders), 1, folders)
        new = self.releases / folders.pop()
        self.assertTrue(all(str(self.root / name).startswith(str(new)) for name in set(after) - set(before)))
        self.assertIn("The new release stays in %s" % new, self.said)

    def test_up_to_date_and_older(self):
        self.publish("1.0.0")
        self.unchanged(update.UP_TO_DATE)
        self.unchanged(update.UP_TO_DATE, "There is nothing to update.", check=True)
        self.publish("0.9.0")
        self.unchanged(update.REFUSED, "older than this copy")

    def test_a_bad_download_or_a_release_that_does_not_start(self):
        self.publish("1.1.0", spoil=True)
        self.unchanged(update.FAILED, "does not match its checksum")
        self.publish("1.1.0", links=[("runner/out", "../../out")])
        self.unchanged(update.FAILED, "a path or link that a release does not have")
        self.publish("1.1.0", starts=False)
        self.left(update.FAILED, "does not start here")
        self.assertEqual(self.runs(), "1.0.0")

    def test_nothing_personal_is_sent(self):
        self.publish("1.1.0")
        self.call()
        for sent in self.site.headers:
            self.assertEqual(set(sent), {"Host", "User-Agent", "Accept-Encoding", "Connection"})
            self.assertEqual(sent["User-Agent"], "infergrade-update")

    def test_two_updates_at_once(self):
        self.publish("1.1.0")
        with update.alone(self.releases.parent):
            self.unchanged(update.REFUSED, "Another update is running.")

    def test_signals_are_held_only_for_the_swap(self):
        self.publish("1.1.0")
        before, seen, exchange = signal.getsignal(signal.SIGINT), [], place_file.exchange

        def look(*args):
            seen.append(signal.getsignal(signal.SIGINT))
            return exchange(*args)
        with mock.patch.object(place_file, "exchange", look):
            self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((seen, signal.getsignal(signal.SIGINT)), ([signal.SIG_IGN] * 2, before))

    def test_a_file_that_somebody_puts_into_this_runs_folder(self):
        """It stays, and so does one that took the place of a file of this run's. The rest is removed."""
        self.publish("1.1.0")
        unpack = update.unpack

        def add(archive, folder, own):
            unpack(archive, folder, own)
            (own.folder / "mine").write_text("preserve")
            archive.unlink()
            archive.write_text("preserve")
            raise update.Failed("no")
        with mock.patch.object(update, "unpack", add):
            self.assertEqual(self.call(), update.FAILED, self.said)
        left = next(self.releases.parent.glob(update.OWN + "*"))
        self.assertEqual(snapshot(left), {"mine": b"preserve", "archive.tar.gz": b"preserve"})
        self.assertIn(str(left), self.said)

    def test_a_manifest_that_is_not_the_releases(self):
        self.publish("1.1.0")
        self.site.files["/releases/download/v1.1.0/" + update.MANIFEST] += b" "
        self.unchanged(update.FAILED, "does not match its list of checksums")

    def test_what_is_not_this_commands_stays(self):
        """Somebody's files at every name that this command ever used. Update, a failing update and a rollback leave each as it is."""
        self.publish("1.1.0")
        places = (self.releases.parent, self.commands)
        theirs = {place: self.strangers(place) for place in places}
        with mock.patch.object(update, "tried", mock.Mock(side_effect=update.Failed("no"))):
            self.assertEqual(self.call(), update.FAILED, self.said)
        for options in ({}, {"rollback": True}):
            self.assertEqual(self.call(**options), update.UPDATED, self.said)
            for place in places:
                self.assertEqual(self.kept_strangers(theirs[place]), theirs[place])

    def test_worker_running(self):
        self.publish("1.1.0")
        self.running = [update.Program(9, ("/usr/bin/python3", str(self.old / "venv/bin/python")), ("start",))]
        self.unchanged(update.REFUSED, "`infergrade start` is running from this copy (process 9)")
        self.running = [update.Program(os.getpid(), (str(self.old / "venv/bin/python"),), ()), update.Program(5, ("/usr/bin/vim",), (str(self.old), "start"))]
        fetched = update.fetched

        def start(*args):
            self.running.append(update.Program(9, (str(self.old / "bin/infergrade-runner"),), ("x",)))
            return fetched(*args)
        with mock.patch.object(update, "fetched", start):
            self.left(update.REFUSED, "A program is running from this copy (process 9)")
        self.running.pop()
        self.assertEqual(self.call(), update.UPDATED, self.said)

    def test_programs_cannot_be_seen(self):
        self.publish("1.1.0")
        with mock.patch.object(update, "programs", mock.Mock(side_effect=PermissionError(1, "no"))):
            self.unchanged(update.REFUSED, "could not be seen")

    def test_nothing_unsigned_is_started_without_the_option(self):
        self.publish("1.1.0")
        with mock.patch.object(update, "run", mock.Mock(side_effect=AssertionError("nothing may start"))):
            self.unchanged(update.REFUSED, "The Linux release is not signed", "--accept-checksum-only", accept_checksum_only=False)
            self.unchanged(update.REFUSED, "Right now it would refuse: The Linux release is not signed", check=True, accept_checksum_only=False)
        self.assertFalse([path for path in self.site.asked if path.endswith(".tar.gz")])

    def test_a_reused_release_is_compared_with_the_archive(self):
        new = self.publish("1.1.0")
        self.call()
        self.call(rollback=True)
        packages = next((new / "venv/lib").glob("python*")) / "site-packages"
        for change, undo in ((lambda: (new / "runner/marker").write_text("x"), lambda: (new / "runner/marker").unlink()),
                             (lambda: (packages / "x.pth").write_text("x"), lambda: (packages / "x.pth").unlink()),
                             (lambda: (new / "bin/infergrade-runner").chmod(0o644), lambda: (new / "bin/infergrade-runner").chmod(0o755)),
                             (lambda: (new / "venv/bin/python").rename(new / "venv/bin/p"), lambda: (new / "venv/bin/p").rename(new / "venv/bin/python"))):
            change()
            self.unchanged(update.REFUSED, "is not what the release holds")
            undo()
        self.assertEqual(self.call(), update.UPDATED, self.said)

    def test_a_folder_that_install_sh_did_not_finish_or_somebody_elses(self):
        new = self.publish("1.1.0")
        lay_out(new, linux_files("1.1.0"))
        self.unchanged(update.REFUSED, "is here already and is not what the release holds")
        update.shutil.rmtree(str(new))
        new.symlink_to(self.old)
        self.unchanged(update.REFUSED, "is not a release folder")

    def test_a_release_that_was_changed_is_not_gone_back_to(self):
        self.publish("1.1.0")
        self.call()
        (self.old / "runner/marker").write_text("x")
        self.unchanged(update.REFUSED, "is not as it was", rollback=True)

    def test_a_strange_note(self):
        new = self.publish("1.1.0")
        self.call()
        self.assertEqual(update.previous_of(new)[0], self.old.name)
        (new / update.PREVIOUS).write_text("mine")
        self.unchanged(update.REFUSED, "is not a note of this command's", rollback=True)
        update.switch_links(self.commands, new, self.old)
        self.unchanged(update.REFUSED, "is not a note of this command's")

    def test_each_failing_step_of_the_link_swap(self):
        new = self.publish("1.1.0")
        self.strangers(self.commands)
        exchange = place_file.exchange
        self.assertEqual(self.call(), update.UPDATED, self.said)
        for options, start in (({"rollback": True}, new), ({}, self.old)):
            for step in (1, 2):
                count = [0]

                def fails(one, other, step=step, count=count):
                    count[0] += 1
                    if count[0] == step:
                        raise OSError(5, "the disk said no")
                    return exchange(one, other)
                with self.subTest(options, step=step), mock.patch.object(place_file, "exchange", fails):
                    self.unchanged(update.FAILED, "the disk said no", **options)
                self.assertEqual(self.links(), {start})
            self.assertEqual(self.call(**options), update.UPDATED, self.said)

    def test_a_command_replaced_after_its_swap(self):
        """Then the second swap fails. What somebody put there and the link of before both stay, and a person is told where they are."""
        self.publish("1.1.0")
        exchange, first = place_file.exchange, self.commands / update.COMMANDS[0]
        for kind in ("file", "link"):
            for late in (False, True):  # before the way back looks at the command, or in the last moment before it swaps
                with self.subTest(kind, late=late):
                    count = [0]

                    def replace():
                        first.unlink()
                        first.write_text("preserve") if kind == "file" else first.symlink_to("/preserve")

                    def swap(one, other):
                        count[0] += 1
                        if count[0] == 2:
                            if not late:
                                replace()
                            raise OSError(5, "the disk said no")
                        if count[0] == 3:
                            replace()
                        return exchange(one, other)
                    with mock.patch.object(place_file, "exchange", swap):
                        self.assertEqual(self.call(), update.LOOK, self.said)
                    everything = [path for path in self.commands.rglob("*") if path.is_symlink() or path.is_file()]
                    theirs = [path for path in everything if (os.readlink(str(path)) == "/preserve" if path.is_symlink() else path.read_text() == "preserve")]
                    before = [path for path in everything if path.is_symlink() and os.readlink(str(path)) == str(self.old / "bin" / first.name)]
                    self.assertEqual((len(theirs), len(before)), (1, 1), everything)
                    for path in theirs + before:
                        self.assertIn(str(path), self.said)
                    self.assertEqual(len(list(self.releases.iterdir())), 2)
                    self.assertEqual(self.runs(), "1.0.0")
                    for path in everything:
                        path.unlink()
                    for name in update.COMMANDS:
                        (self.commands / name).symlink_to(self.old / "bin" / name)

    def test_a_command_replaced_after_both_swaps(self):
        """Nothing failed, but one command is somebody else's now: no success is told, and it stays."""
        self.publish("1.1.0")
        exchange, count = place_file.exchange, [0]

        def swap(one, other):
            count[0] += 1
            done = exchange(one, other)
            if count[0] == 2:
                (self.commands / update.COMMANDS[0]).unlink()
                (self.commands / update.COMMANDS[0]).write_text("preserve")
            return done
        with mock.patch.object(place_file, "exchange", swap):
            self.assertEqual(self.call(), update.LOOK, self.said)
        self.assertEqual((self.commands / update.COMMANDS[0]).read_text(), "preserve")
        kept = next(self.commands.glob(update.OWN + "*")) / update.COMMANDS[0]
        self.assertEqual(os.readlink(str(kept)), str(self.old / "bin" / update.COMMANDS[0]))
        self.assertIn(str(kept), self.said)
        self.assertEqual(self.runs(), "1.0.0")

    def test_the_way_back_fails(self):
        """Forwards and in a rollback. Every link is still there, each release is whole, and this run's folders stay."""
        new = self.publish("1.1.0")
        exchange = place_file.exchange
        for options, start, end in (({}, self.old, new), ({"rollback": True}, new, self.old)):
            if options:
                self.assertEqual(self.call(), update.UPDATED, self.said)
            count = [0]

            def swap(one, other, count=count):
                count[0] += 1
                if count[0] > 1:
                    raise OSError(5, "the disk said no")
                return exchange(one, other)
            with self.subTest(options), mock.patch.object(place_file, "exchange", swap):
                self.assertEqual(self.call(**options), update.LOOK, self.said)
            folder = next(self.commands.glob(update.OWN + "*"))
            self.assertEqual(os.readlink(str(folder / "infergrade-runner")), str(start / "bin/infergrade-runner"))
            for path in (folder / "infergrade-runner", self.old, new):
                self.assertIn(str(path), self.said)
            self.assertEqual(self.runs(), start.name.split("-")[0])
            self.assertEqual((self.commands / "infergrade-runner").resolve().parent.parent, end)
            update.shutil.rmtree(str(folder))
            self.assertEqual(self.call(**options), update.UPDATED, self.said)
            self.assertEqual(self.links(), {end})
            if not options:
                self.assertEqual(self.call(rollback=True), update.UPDATED, self.said)

    def test_a_command_that_somebody_replaces_during_the_update(self):
        for name in update.COMMANDS:
            with self.subTest(name):
                new = self.publish("1.1.0")
                tried = update.tried

                def replace(*args, name=name):
                    tried(*args)
                    (self.commands / name).unlink()
                    (self.commands / name).write_text("mine")
                with mock.patch.object(update, "tried", replace):
                    self.assertEqual(self.call(), update.REFUSED, self.said)
                self.assertEqual((self.commands / name).read_text(), "mine")
                self.assertTrue(new.exists())
                self.assertFalse(list(self.commands.glob(update.OWN + "*")))
                (self.commands / name).unlink()
                (self.commands / name).symlink_to(self.old / "bin" / name)
                self.assertEqual(self.links(), {self.old})

    def test_killed_at_each_step(self):
        """Without any clean-up, forwards and back: both commands always start, and the next call finishes the job."""
        code = """if True:
            import os, sys
            from pathlib import Path
            from infergrade import place_file, self_update
            exchange, step, count = place_file.exchange, int(sys.argv[4]), 0
            def counted(*args):
                global count
                count += 1
                return os._exit(9) if count == step else exchange(*args)
            place_file.exchange = counted
            self_update.switch_links(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
        """
        new = self.publish("1.1.0")
        self.call()
        self.call(rollback=True)
        theirs = self.strangers(self.commands)
        source = str(Path(update.__file__).parents[1])
        for options, start, end in (({}, self.old, new), ({"rollback": True}, new, self.old)):
            for step in (1, 2):
                with self.subTest(options, step=step):
                    ended = subprocess.run([sys.executable, "-c", code, str(self.commands), str(start), str(end), str(step)], env={**os.environ, "PYTHONPATH": source})
                    self.assertEqual(ended.returncode, 9)
                    self.assertEqual(self.runs(), start.name.split("-")[0])
                    self.assertEqual(subprocess.run([str(self.commands / "infergrade-runner")]).returncode, 0)
                    self.assertEqual(self.kept_strangers(theirs), theirs)
            self.assertEqual(self.call(**options), update.UPDATED, self.said)
            self.assertEqual(self.links(), {end})
            self.assertEqual(self.kept_strangers(theirs), theirs)

    def test_killed_before_the_links(self):
        """The new release has its place and nothing leads to it yet."""
        new = self.publish("1.1.0")
        with mock.patch.object(update, "tried", mock.Mock(side_effect=update.Unclear("cut off"))):
            self.assertEqual(self.call(), update.LOOK)
        self.assertTrue(new.is_dir())
        self.assertEqual(self.runs(), "1.0.0")
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual(self.links(), {new})

    def test_links_that_are_not_this_installs(self):
        self.publish("1.1.0")
        (self.commands / "infergrade-runner").unlink()
        for make in (lambda path: path.write_text("mine"), lambda path: path.symlink_to("/bin/sh"), lambda path: path.symlink_to(self.old / "bin/infergrade")):
            make(self.commands / "infergrade-runner")
            self.unchanged(update.REFUSED, "is not a link into this install")
            (self.commands / "infergrade-runner").unlink()
        with mock.patch.dict(os.environ, {"INFERGRADE_BIN_DIR": str(self.root)}):
            installed = update.detect(self.old / update.CORE / "self_update.py", "linux")
            self.assertRaisesRegex(update.Refused, "No command link", update.command_folder, installed.where)

    def test_rollback_after_install_sh_alone(self):
        self.unchanged(update.REFUSED, "It is not known which release", rollback=True)

    def test_the_launcher_is_install_shs(self):
        script = (REPO / "scripts/install.sh").read_text(encoding="utf-8")
        code = next(part for part in re.findall(r"<<'PY'\n(.*?)\nPY\n", script, re.DOTALL) if "launcher =" in part)
        folder = self.root / "it's here"
        (folder / "bin").mkdir(parents=True)
        subprocess.run([sys.executable, "-", str(folder)], input=code.encode(), check=True)
        self.assertEqual((folder / "bin/infergrade").read_text(), update.launcher(folder))
        self.assertIn('release_root="$install_root/releases/$version-$digest"', script)
        self.assertIn("names = ('infergrade', 'infergrade-runner')", script)


class NetworkTests(Case):
    def installed(self):
        return update.Installed("linux-headless", "1.0.0", "a test", self.root)

    def test_no_network(self):
        self.site.server.shutdown()
        self.site.server.server_close()
        self.unchanged(update.FAILED, "could not be fetched")
        self.unchanged(update.FAILED, "could not be fetched", check=True)

    def test_a_redirect_to_another_host_is_not_followed(self):
        self.site.redirects["/releases/latest/download/" + update.MANIFEST] = self.site.base.replace("127.0.0.1", "localhost") + "/x"
        self.unchanged(update.FAILED, "another place, localhost")
        self.assertEqual(len(self.site.asked), 1)

    def test_too_large_or_too_slow(self):
        self.site.files["/releases/big"] = b"x" * 100
        for most, seconds, words in ((99, 60, "larger than"), (100, -1, "took too long")):
            with self.subTest(words), self.assertRaisesRegex(update.Failed, words):
                update.download(self.site.base + "/big", io.BytesIO(), most, seconds)


class AddressTests(unittest.TestCase):
    def test_only_the_releases_and_githubs_storage(self):
        for url in (update.RELEASES + "/latest/download/SHA256SUMS", "https://release-assets.githubusercontent.com/x?y=z"):
            self.assertTrue(update.allowed(url), url)
        for url in ("http://github.com/bfogels/infergrade-runner/releases/x", "https://github.com/other/infergrade-runner/releases/x",
                    "https://github.com/bfogels/infergrade-runner/releases/../../../other", "https://github.com/bfogels/infergrade-runner/releases/%2e%2e/x",
                    "https://github.com.example.com/bfogels/infergrade-runner/releases/x", "https://me@github.com/bfogels/infergrade-runner/releases/x",
                    "https://github.com:444/bfogels/infergrade-runner/releases/x", "https://example.com/x", "file:///etc/hosts", "https://github.com:x/"):
            self.assertFalse(update.allowed(url), url)


class KindTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def kind(self, place, system):
        path = self.root / place / "self_update.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return update.detect(path, system)

    def test_kinds_that_are_only_explained(self):
        bundled = "Runner/runner-core/src/infergrade"
        (self.root / "Runner/python-runtime").mkdir(parents=True)
        (self.root / "Runner/python-runtime/infergrade-python-runtime-receipt.json").touch()
        (self.root / "repo").mkdir()
        (self.root / "repo/.git").touch()  # a file, as in a worktree
        source = "python/runner-core/src/infergrade"
        for place, system, kind, words in ((bundled, "win32", "windows-app", "Check for updates"), (bundled, "linux", "linux-app", ".deb"),
                                           ("repo/" + source, "linux", "checkout", "git -C"), ("lib/site-packages/infergrade", "linux", "pip", "pip install"),
                                           ("unpacked/" + source, "linux", "unknown", "the way this one was installed"), ("app/src/infergrade", "linux", "unknown", "container"),
                                           ("releases/1.0.0-%s/runner/%s" % ("a" * 64, source), "linux", "unknown", "releases")):
            with self.subTest(place, system=system):
                found = self.kind(place, system)
                self.assertEqual(found.kind, kind)
                self.assertIn(words, found.how)
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors), mock.patch.object(update, "download", mock.Mock(side_effect=AssertionError("no network"))):
                    for options in ({}, {"rollback": True}):
                        args = argparse.Namespace(**{"check": False, "rollback": False, "accept_checksum_only": False, **options})
                        self.assertEqual(update.command(args, found), update.REFUSED)
                self.assertIn("The installed version was not changed.", errors.getvalue())

    def test_an_app_of_another_name_or_system(self):
        lay_out(self.root, app_files("1.0.0"))
        inside = APP + "/Contents/Resources/runner-core/src/infergrade"
        self.assertEqual(self.kind(inside, "darwin").kind, update.MAC_APP)
        self.assertEqual(self.kind(inside, "linux").kind, "unknown")
        (self.root / APP / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": "org.other", "CFBundleShortVersionString": "1.0.0"}))
        self.assertEqual(self.kind(inside, "darwin").kind, "unknown")

    def test_programs(self):
        """From a folder as Linux has it: the program's file, its words, and a program that shows neither."""
        for name in ("7", "8", "self"):
            (self.root / name).mkdir()
        (self.root / "7/cmdline").write_bytes(b"/x/venv/bin/python\0-m\0infergrade.cli\0start\0")
        (self.root / "7/exe").symlink_to("/usr/bin/python3")
        with mock.patch.object(update, "PROC", self.root):
            found = update.programs()
        self.assertEqual([(one.pid, one.names) for one in found], [(7, ("/usr/bin/python3", "/x/venv/bin/python"))])
        self.assertIn("start", found[0].words)


if __name__ == "__main__":
    unittest.main()
