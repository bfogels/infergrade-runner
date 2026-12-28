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

REPO = Path(__file__).resolve().parents[3]
TEAM, OTHER_TEAM = "AAAAAAAAAA", "BBBBBBBBBB"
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


def app_files(version, team=TEAM, starts=True, prefix=APP + "/"):
    """A stand-in app. The signature is a file that the stand-in for codesign reads."""
    plist = plistlib.dumps({"CFBundleIdentifier": update.BUNDLE_ID, "CFBundleShortVersionString": version})
    script = "#!/bin/sh\necho infergrade %s\n" % version if starts else "#!/bin/sh\necho broken; exit 1\n"
    return {prefix + "Contents/Info.plist": (plist, 0o644), prefix + "Contents/team": (team.encode(), 0o644),
            prefix + SIDECAR: (script.encode(), 0o755),
            prefix + "Contents/Resources/runner-core/src/infergrade/self_update.py": (b"", 0o644)}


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
        self.site, self.notarized, self.sealed, self.running = Site(self), True, True, []
        real_run = update.run

        def answer(command):
            """codesign and spctl as they would answer for the stand-in apps."""
            if command[0] == "/usr/bin/codesign":
                app = Path(command[-1])
                team = (app / "Contents/team").read_text()
                if "--display" in command:
                    return 0, "Identifier=x\nTeamIdentifier=%s\n" % team
                wanted = next((word for word in command if word.startswith("-R=")), None)
                return (0 if self.sealed and (wanted is None or '"%s"' % team in wanted) else 3), ""
            if command[0] == "/usr/sbin/spctl":
                self.assertTrue(command[-1].endswith(".app"))
                return (0, "x: accepted\nsource=Notarized Developer ID\n") if self.notarized else (3, "x: rejected\nsource=Unnotarized Developer ID\n")
            return real_run(command)

        for patch in (mock.patch.object(update, "run", answer), mock.patch.object(update, "programs", lambda: list(self.running)),
                      mock.patch.object(update, "RELEASES", self.site.base),
                      mock.patch.object(update, "allowed", lambda url: url.startswith(self.site.base + "/")),
                      mock.patch.dict(os.environ, {"HOME": str(self.root / "home"), "INFERGRADE_BIN_DIR": str(self.root / "commands")})):
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, **options):
        out, err = io.StringIO(), io.StringIO()
        args = argparse.Namespace(**{"check": False, "rollback": False, "repair": False, **options})
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = update.command(args, self.installed())
        self.said = out.getvalue() + err.getvalue()
        return code

    def unchanged(self, code, *words, **options):
        """The command ends with this code, says these words, and every file is as it was."""
        before = snapshot(self.root)
        self.assertEqual(self.call(**options), code, self.said)
        for word in words:
            self.assertIn(word, self.said)
        self.assertIn("Nothing was changed.", self.said)
        self.assertEqual(snapshot(self.root), before)


class MacTests(Case):
    def setUp(self):
        super().setUp()
        self.folder = self.root / "Applications"
        self.app, self.kept = self.folder / APP, self.folder / update.KEPT
        lay_out(self.folder, app_files("1.0.0"))
        (self.folder / "a").mkdir()
        (self.folder / "b").mkdir()
        if not place_file.exchange(self.folder / "a", self.folder / "b"):
            self.skipTest("this disk cannot swap two names in one step")
        (self.folder / "a").rmdir()
        (self.folder / "b").rmdir()

    def installed(self):
        return update.detect(self.app / "Contents/Resources/runner-core/src/infergrade/self_update.py", "darwin")

    def publish(self, version, spoil=None, links=(), **options):
        self.site.publish(version, {update.MAC_ARCHIVE: packed(app_files(version, **options), links)}, spoil=spoil and update.MAC_ARCHIVE)

    def version(self, app=None):
        return update.app_facts(app or self.app)[1]

    def test_up_to_date(self):
        self.publish("1.0.0")
        self.unchanged(update.UP_TO_DATE, "That is the latest release.")
        self.unchanged(update.UP_TO_DATE, "There is nothing to update.", check=True)

    def test_check_says_what_an_update_would_do(self):
        self.publish("1.1.0")
        self.unchanged(update.UPDATED, "Installed: InferGrade Runner 1.0.0, the Mac app", "Latest release: 1.1.0.", "Pair again after this update.", check=True)
        self.assertFalse([path for path in self.site.asked if path.endswith(".tar.gz")])
        self.running = [update.Program(7, (str(self.app / "Contents/MacOS/infergrade_desktop_runner"),), ())]
        self.unchanged(update.REFUSED, "Right now it would refuse: InferGrade Runner is open.", check=True)

    def test_update_rollback_and_forward_again(self):
        self.publish("1.1.0")
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((self.version(), self.version(self.kept)), ("1.1.0", "1.0.0"))
        self.assertLess(self.said.index("Pair again"), self.said.index("Fetching"))
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), sorted([APP, update.KEPT]))
        self.assertEqual(self.call(rollback=True), update.UPDATED, self.said)
        self.assertEqual((self.version(), self.version(self.kept)), ("1.0.0", "1.1.0"))
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((self.version(), self.version(self.kept)), ("1.1.0", "1.0.0"))
        self.publish("1.2.0")
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((self.version(), self.version(self.kept)), ("1.2.0", "1.1.0"))
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), sorted([APP, update.KEPT]))

    def test_nothing_personal_is_sent(self):
        self.publish("1.1.0")
        self.call()
        for sent in self.site.headers:
            self.assertEqual(set(sent), {"Host", "User-Agent", "Accept-Encoding", "Connection"})
            self.assertEqual(sent["User-Agent"], "infergrade-update")

    def test_what_is_refused_after_the_download(self):
        for words, options, state in (("does not match its checksum", {"spoil": True}, {}),
                                      ("not signed by the team", {"team": OTHER_TEAM}, {}),
                                      ("not accept the new app as notarized", {}, {"notarized": False}),
                                      ("signature of the other copy is broken", {}, {"sealed": False}),
                                      ("does not start here", {"starts": False}, {}),
                                      ("does not have", {"links": [(APP + "/Contents/out", "../../../out")]}, {})):
            with self.subTest(words), mock.patch.multiple(self, **state) if state else contextlib.nullcontext():
                self.publish("1.1.0", **options)
                self.unchanged(update.FAILED, words)

    def test_a_link_inside_the_app_is_kept(self):
        self.publish("1.1.0", links=[(APP + "/Contents/current", "MacOS")])
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual(os.readlink(str(self.app / "Contents/current")), "MacOS")

    def test_another_app_or_version_in_the_archive(self):
        self.site.publish("1.1.0", {update.MAC_ARCHIVE: packed(app_files("1.0.5"))})
        self.unchanged(update.FAILED, "is not InferGrade Runner 1.1.0")

    def test_an_older_release_is_never_installed(self):
        self.publish("0.9.0")
        self.unchanged(update.REFUSED, "older than this copy")
        self.unchanged(update.REFUSED, "older than this copy", repair=True)

    def test_repair_installs_the_same_version(self):
        self.publish("1.0.0")
        (self.app / "Contents/damaged").write_text("x")
        self.assertEqual(self.call(repair=True), update.UPDATED, self.said)
        self.assertFalse((self.app / "Contents/damaged").exists())
        self.assertTrue((self.kept / "Contents/damaged").exists())

    def test_running_app_or_worker(self):
        self.publish("1.1.0")
        inside = str(self.app / "Contents/Resources/python-runtime/bin/python3.12")
        for words, one in (("InferGrade Runner is open", update.Program(7, (str(self.app / "Contents/MacOS/infergrade_desktop_runner"),), ())),
                           ("`infergrade start` is running from this copy (process 8)", update.Program(8, ("python3.12", inside + " -m infergrade start"), ("start",))),
                           ("`infergrade experimental-worker` is running", update.Program(9, (inside,), ("experimental-worker",)))):
            with self.subTest(words):
                self.running = [one]
                self.unchanged(update.REFUSED, words)
                self.unchanged(update.REFUSED, words, rollback=True)
        self.running = [update.Program(os.getpid(), (inside,), ("update",)), update.Program(5, ("/usr/bin/vim " + inside,), ("start",))]
        self.assertEqual(self.call(), update.UPDATED, self.said)

    def test_opened_during_the_download(self):
        self.publish("1.1.0")
        fetched = update.fetched

        def open_it(*args):
            self.running = [update.Program(7, (str(self.app / "Contents/MacOS/infergrade_desktop_runner"),), ())]
            return fetched(*args)
        with mock.patch.object(update, "fetched", open_it):
            self.unchanged(update.REFUSED, "InferGrade Runner is open")

    def test_programs_cannot_be_seen(self):
        self.publish("1.1.0")
        with mock.patch.object(update, "programs", mock.Mock(side_effect=subprocess.TimeoutExpired("ps", 30))):
            self.unchanged(update.REFUSED, "could not be seen")

    def test_each_failing_step_of_the_swap_leaves_everything_as_it_was(self):
        self.publish("1.1.0")
        self.call()
        self.publish("1.2.0")
        rename, count = os.rename, [0]
        for step in (1, 2):  # an earlier kept copy goes away, the new one gets the kept name
            count[0] = 0

            def fails(source, target, step=step):
                count[0] += 1
                if count[0] == step:
                    raise OSError(5, "the disk said no")
                return rename(source, target)
            with self.subTest(step=step), mock.patch.object(update.os, "rename", fails):
                self.unchanged(update.FAILED, "the disk said no")
        with mock.patch.object(place_file, "exchange", mock.Mock(side_effect=PermissionError(1, "no"))):
            self.unchanged(update.FAILED, "App Management")
            self.unchanged(update.FAILED, "App Management", rollback=True)
        with mock.patch.object(place_file, "exchange", mock.Mock(return_value=False)):
            self.unchanged(update.FAILED, "cannot swap")
        self.assertEqual((self.version(), self.version(self.kept)), ("1.1.0", "1.0.0"))

    def test_killed_at_each_step(self):
        """The process ends without any clean-up: the app's name always holds a whole app, and the next update works."""
        self.publish("1.1.0")
        code = """if True:
            import os, sys
            from pathlib import Path
            from infergrade import place_file, self_update
            app, new, work, step, count = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), 0
            def counted(call):
                def step_of(*args):
                    global count
                    count += 1
                    return os._exit(9) if count == step else call(*args)
                return step_of
            self_update.os.rename, place_file.exchange = counted(os.rename), counted(place_file.exchange)
            self_update.install_app(app, new, work)
        """
        source = str(Path(update.__file__).parents[1])
        for step in (1, 2, 3):
            with self.subTest(step=step):
                work = self.folder / update.STAGE / "work"
                if not self.kept.exists():
                    lay_out(self.kept, app_files("0.9.0", prefix=""))
                update.shutil.rmtree(str(work), ignore_errors=True)
                lay_out(work, app_files("1.1.0"))
                ended = subprocess.run([sys.executable, "-c", code, str(self.app), str(work / APP), str(work), str(step)], env={**os.environ, "PYTHONPATH": source})
                self.assertEqual(ended.returncode, 9)
                self.assertEqual(self.version(), "1.0.0")
                self.assertEqual(subprocess.run([str(self.app / SIDECAR)], stdout=subprocess.PIPE).stdout, b"infergrade 1.0.0\n")
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((self.version(), self.version(self.kept)), ("1.1.0", "1.0.0"))
        self.assertFalse((self.folder / update.STAGE).exists())

    def test_rollback_without_or_with_a_wrong_kept_copy(self):
        self.unchanged(update.REFUSED, "no earlier version", rollback=True)
        lay_out(self.kept, app_files("0.9.0", team=OTHER_TEAM, prefix=""))
        self.unchanged(update.FAILED, "not signed by the team", rollback=True)

    def test_a_strange_file_under_the_kept_name(self):
        self.publish("1.1.0")
        self.kept.write_text("mine")
        self.unchanged(update.REFUSED, "Move it away first")

    def test_an_unsigned_installed_app(self):
        self.publish("1.1.0")
        (self.app / "Contents/team").write_text("not set")
        self.unchanged(update.REFUSED, "not signed by a developer team")

    def test_two_updates_at_once(self):
        self.publish("1.1.0")
        with update.staging(self.folder):
            self.assertEqual(self.call(), update.REFUSED)
            self.assertIn("Another update is running.", self.said)
        self.assertEqual(self.version(), "1.0.0")

    def test_signals_are_held_only_for_the_swap(self):
        self.publish("1.1.0")
        before, seen = signal.getsignal(signal.SIGINT), []
        exchange = place_file.exchange

        def look(*args):
            seen.append(signal.getsignal(signal.SIGINT))
            return exchange(*args)
        with mock.patch.object(place_file, "exchange", look):
            self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((seen, signal.getsignal(signal.SIGINT)), ([signal.SIG_IGN], before))


class LinuxTests(Case):
    def setUp(self):
        super().setUp()
        self.releases, self.commands = self.root / "infergrade/releases", self.root / "commands"
        self.commands.mkdir()
        self.old = self.releases / ("1.0.0-" + "a" * 64)
        lay_out(self.old, linux_files("1.0.0"))
        update.finish_release(self.old)
        for name in update.COMMANDS:
            (self.commands / name).symlink_to(self.old / "bin" / name)

    def installed(self):
        return update.detect((self.commands / "infergrade").resolve().parent.parent / update.CORE / "self_update.py", "linux")

    def publish(self, version, starts=True, spoil=None):
        name = "infergrade-runner-%s-linux-x86_64.tar.gz" % version
        data = packed(linux_files(version, starts))
        self.site.publish(version, {name: data}, spoil=spoil and name)
        return self.releases / ("%s-%s" % (version, hashlib.sha256(data).hexdigest()))

    def runs(self):
        return subprocess.run([str(self.commands / "infergrade"), "x"], stdout=subprocess.PIPE).stdout.decode().split()[-1]

    def links(self):
        return {(self.commands / name).resolve().parent.parent for name in update.COMMANDS}

    def test_update_rollback_and_forward_without_another_download(self):
        new = self.publish("1.1.0")
        self.unchanged(update.UPDATED, "the Linux install at", "point the command links at it", check=True)
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual((self.runs(), self.links()), ("1.1.0", {new}))
        self.assertTrue(self.old.is_dir())
        self.assertEqual(self.call(rollback=True), update.UPDATED, self.said)
        self.assertEqual((self.runs(), self.links()), ("1.0.0", {self.old}))
        self.site.asked.clear()
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual(self.runs(), "1.1.0")
        self.assertFalse([path for path in self.site.asked if path.endswith(".tar.gz")])

    def test_up_to_date_older_and_repair(self):
        self.publish("1.0.0")
        self.unchanged(update.UP_TO_DATE)
        self.unchanged(update.REFUSED, "--repair is for the Mac app", repair=True)
        self.publish("0.9.0")
        self.unchanged(update.REFUSED, "older than this copy")

    def test_a_bad_download_or_a_release_that_does_not_start(self):
        self.publish("1.1.0", spoil=True)
        self.unchanged(update.FAILED, "does not match its checksum")
        self.publish("1.1.0", starts=False)
        self.unchanged(update.FAILED, "does not start here")
        self.assertEqual(self.runs(), "1.0.0")

    def test_a_manifest_that_is_not_the_releases(self):
        self.publish("1.1.0")
        self.site.files["/releases/download/v1.1.0/" + update.MANIFEST] += b" "
        self.unchanged(update.FAILED, "does not match its list of checksums")

    def test_worker_running(self):
        self.publish("1.1.0")
        self.running = [update.Program(9, ("/usr/bin/python3", str(self.old / "venv/bin/python")), ("start",))]
        self.unchanged(update.REFUSED, "`infergrade start` is running")

    def test_each_failing_step_of_the_link_swap(self):
        self.publish("1.1.0")
        replace = os.replace
        for step in (1, 2):
            count = [0]

            def fails(source, target, step=step, count=count):
                count[0] += 1
                if count[0] == step:
                    raise OSError(5, "the disk said no")
                return replace(source, target)
            with self.subTest(step=step), mock.patch.object(update.os, "replace", fails):
                self.assertEqual(self.call(), update.FAILED, self.said)
            self.assertEqual((self.runs(), self.links()), ("1.0.0", {self.old}))

    def test_cut_off_between_the_links_is_finished_by_the_next_update(self):
        new = self.publish("1.1.0")
        self.call()
        (self.commands / "infergrade").unlink()
        (self.commands / "infergrade").symlink_to(self.old / "bin/infergrade")
        self.assertEqual(self.runs(), "1.0.0")
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual(self.links(), {new})

    def test_cut_off_before_the_release_folder_was_finished(self):
        new = self.publish("1.1.0")
        lay_out(new, linux_files("1.1.0"))
        self.assertEqual(self.call(), update.UPDATED, self.said)
        self.assertEqual(self.runs(), "1.1.0")

    def test_links_that_are_not_this_installs(self):
        self.publish("1.1.0")
        (self.commands / "infergrade-runner").unlink()
        (self.commands / "infergrade-runner").write_text("mine")
        self.unchanged(update.REFUSED, "is not a link into this install")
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
                    for options in ({}, {"rollback": True}, {"repair": True}):
                        args = argparse.Namespace(**{"check": False, "rollback": False, "repair": False, **options})
                        self.assertEqual(update.command(args, found), update.REFUSED)
                self.assertIn("Nothing was changed.", errors.getvalue())

    def test_an_app_of_another_name_or_system(self):
        lay_out(self.root, app_files("1.0.0"))
        inside = APP + "/Contents/Resources/runner-core/src/infergrade"
        self.assertEqual(self.kind(inside, "darwin").kind, update.MAC_APP)
        self.assertEqual(self.kind(inside, "linux").kind, "unknown")
        (self.root / APP / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": "org.other", "CFBundleShortVersionString": "1.0.0"}))
        self.assertEqual(self.kind(inside, "darwin").kind, "unknown")

    def test_programs_names_this_one(self):
        me = next(one for one in update.programs() if one.pid == os.getpid())
        self.assertTrue(any("python" in name.lower() for name in me.names), me)


if __name__ == "__main__":
    unittest.main()
