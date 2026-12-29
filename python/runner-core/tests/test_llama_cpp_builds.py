"""The table of llama.cpp builds that the capability index runs on, and the script that moves it. No network: GitHub is a stand-in."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import datetime
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import capability_index as index, capability_index_job as index_job, llama_cpp_builds as builds, packet_a_machine as machine, packet_a_verifier as packet, public_harness as lane  # noqa: E402

SPEC = importlib.util.spec_from_file_location("propose_llama_cpp_pin", ROOT / "scripts/propose_llama_cpp_pin.py")
pin = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pin)
TAG, COMMIT = "b99001", "c" * 40


def packed(*names):
    held = io.BytesIO()
    with tarfile.open(fileobj=held, mode="w:gz") as bundle:
        for name in names:
            member = tarfile.TarInfo(name)
            member.size = 1
            bundle.addfile(member, io.BytesIO(b"x"))
    return held.getvalue()


class GitHub:
    """One upstream release, and InferGrade's own Linux archives of it once `linux` is set."""

    def __init__(self, linux=False, digests=True):
        self.files = {}
        self.upstream = self.release(pin.UPSTREAM, TAG, ["llama-%s-bin-macos-arm64.tar.gz" % TAG], digests)
        ours = "managed-llama-cpp-%s-glibc228-20270101" % TAG
        self.ours = [self.release(pin.OURS, ours, ["llama-%s-bin-glibc228-%s-x64.tar.gz" % (TAG, kind) for kind in pin.LINUX], digests)] if linux else []
        self.files["https://github.com/%s/archive/%s.tar.gz" % (pin.UPSTREAM, COMMIT)] = b"source"

    def release(self, repository, tag, names, digests):
        assets = []
        for name in names:
            url = "https://github.com/%s/releases/download/%s/%s" % (repository, tag, name)
            self.files[url] = packed("llama/llama-server", "llama/" + name)
            assets.append({"name": name, "browser_download_url": url, "digest": "sha256:" + hashlib.sha256(self.files[url]).hexdigest() if digests else None})
        return {"tag_name": tag, "published_at": "2027-01-01T00:00:00Z", "assets": assets}

    def read(self, url):
        if url.endswith("/commits/" + TAG):
            return {"sha": COMMIT}
        return copy.deepcopy(self.upstream if url.endswith("/tags/" + TAG) else self.ours)

    def fetch(self, url, target):
        target.write_bytes(self.files[url])

    def entry(self):
        with tempfile.TemporaryDirectory() as folder:
            return pin.entry(TAG, Path(folder), self.read, self.fetch)


class Table(unittest.TestCase):
    def test_every_build_is_whole_and_one_is_current(self):
        table = builds.table()
        self.assertEqual(next(iter(table["builds"])), table["current"])  # the current one stands first
        for name, one in table["builds"].items():
            self.assertRegex(name, r"^b\d+$")
            self.assertRegex(one["source"]["commit"], r"^[0-9a-f]{40}$")
            self.assertRegex(one["source"]["sha256"], r"^[0-9a-f]{64}$")
            self.assertIn("metal", one["archives"])
            self.assertLessEqual(set(one["archives"]), set(builds.MACHINES))
            for archive in one["archives"].values():
                self.assertEqual(set(archive), {"url", "sha256", "size_bytes", "server_sha256", "beside_server_sha256"})
                for field in ("sha256", "server_sha256", "beside_server_sha256"):
                    self.assertRegex(archive[field], r"^[0-9a-f]{64}$")
                self.assertGreater(archive["size_bytes"], 0)
                self.assertRegex(archive["url"], r"^https://github\.com/(ggml-org/llama\.cpp|bfogels/infergrade-runner)/releases/download/[^/]*%s[^/]*/[^/]*%s[^/]*\.tar\.gz$" % (name, name))

    def test_the_digests_of_the_programs_tell_the_builds_apart_only_together(self):
        """llama-server is a small program that loads its libraries: b13368 and b13714 have the very same one."""
        archives = [one for build in builds.table()["builds"].values() for one in build["archives"].values()]
        self.assertEqual(len({(one["server_sha256"], one["beside_server_sha256"]) for one in archives}), len(archives))
        self.assertEqual(builds.archive("metal", "b13368")["server_sha256"], builds.archive("metal", "b13714")["server_sha256"])

    def test_a_run_takes_the_current_build_and_nothing_else_names_one(self):
        current = builds.current()
        self.assertEqual(index.RUNTIMES, {"metal": "llama-cpp-%s-macos-aarch64-metal" % current, "cuda": "llama-cpp-%s-glibc228-x86_64-cuda" % current,
                                          "cpu": "llama-cpp-%s-glibc228-x86_64-cpu" % current})
        self.assertEqual(index.runtime_pin("metal"), builds.table()["builds"][current]["archives"]["metal"])
        for name in ("capability_index", "capability_index_files", "ifbench_cell", "llama_cpp_builds"):  # outside a comment or a text that explains a name
            source = (ROOT / "python/runner-core/src/infergrade" / (name + ".py")).read_text(encoding="utf-8")
            self.assertEqual(re.findall(r"""["'](?:llama-cpp-)?b\d{4,}(?:-[^"' ]*)?["']""", source), [], name)

    def test_an_earlier_build_is_still_known_as_a_pinned_one(self):
        for name in builds.table()["builds"]:
            self.assertEqual({builds.pinned(words) for words in (builds.runtime_id("metal", name), builds.runtime_id("cuda", name), name + "-7b923e60a", name)}, {name})
        self.assertEqual(builds.pinned("llama-cpp-b13368-macos-aarch64-metal"), "b13368")
        for other in ("llama-cpp-b1-macos-aarch64-metal", "b133680", "custom server binary", None):
            self.assertIsNone(builds.pinned(other))
        self.assertEqual(builds.pinned(packet.RUNTIMES["cuda"]), packet.BUILD)  # the packets keep theirs while the index moves on
        self.assertEqual(set(packet.RUNTIMES), {kind for kind in ("cuda", "cpu") if builds.archive(kind, packet.BUILD)})

    def test_a_machine_that_the_build_has_no_archive_for_is_told_so(self):
        table = copy.deepcopy(builds.table())
        table["builds"][table["current"]]["archives"].pop("cuda", None)
        with mock.patch.object(builds, "table", return_value=table), self.assertRaisesRegex(index.IndexError_, "has no server for this kind of machine yet .*--server-binary"):
            index.runtime_pin("cuda")

    def test_a_worker_offers_the_index_where_the_current_build_has_a_server(self):
        """What the table says and no more: that a server is there to fetch. Whether it runs on a card is seen on a machine that has one."""
        def why(system, machine, card, table):
            with mock.patch.object(builds.platform, "system", return_value=system), mock.patch.object(builds.platform, "machine", return_value=machine), \
                    mock.patch.object(builds, "has_nvidia_card", return_value=card), mock.patch.object(builds, "table", return_value=table):
                self.assertEqual(index_job.offer_problem({}, index_job.Machine(model_fetch=True)), builds.lacks())
                return builds.lacks()
        now = builds.table()
        self.assertEqual({kind for kind in builds.MACHINES if builds.archive(kind)}, set(builds.MACHINES))
        for kind in ("cuda", "cpu"):
            self.assertRegex(builds.archive(kind)["url"], r"/managed-llama-cpp-%s-glibc228-\d{8}/llama-%s-bin-glibc228-%s-x64\.tar\.gz$" % (now["current"], now["current"], kind))
        for one in (("Darwin", "arm64", False), ("Linux", "x86_64", True), ("Linux", "x86_64", False)):
            self.assertIsNone(why(*one, now))
        for one in (("Linux", "aarch64", True), ("Darwin", "x86_64", False), ("Windows", "AMD64", True)):
            self.assertEqual(why(*one, now), "the capability index runs on Linux x86_64 and on Apple Silicon Macs")
        for missing, card, kind in (("cuda", True, "cuda"), ("cpu", False, "cpu")):  # only one of the two is there: each machine is told of its own
            table = copy.deepcopy(now)
            del table["builds"][table["current"]]["archives"][missing]
            self.assertIn("has no server for this kind of machine yet (%s)" % builds.MACHINES[kind], why("Linux", "x86_64", card, table))
            self.assertIsNone(why("Linux", "x86_64", not card, table))


class Programs(unittest.TestCase):
    def test_the_digests_are_those_that_a_report_names_after_unpacking(self):
        """An archive as the real ones are: a folder with the server, libraries behind one and two links, and files that are no libraries."""
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            with tarfile.open(work / "server.tar.gz", "w:gz") as bundle:
                for name, content in (("llama-b1/llama-server", b"server"), ("llama-b1/libggml.so.1.3.0", b"ggml"), ("llama-b1/libllama.0.dylib", b"llama"),
                                      ("llama-b1/default.metallib", b"metal"), ("llama-b1/LICENSE", b"text"), ("llama-b1/sub/libother.so", b"elsewhere")):
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    bundle.addfile(member, io.BytesIO(content))
                for name, target in (("llama-b1/libggml.so.1", "libggml.so.1.3.0"), ("llama-b1/libggml.so", "libggml.so.1"), ("llama-b1/libllama.dylib", "libllama.0.dylib")):
                    member = tarfile.TarInfo(name)
                    member.type, member.linkname = tarfile.SYMTYPE, target
                    bundle.addfile(member)
            server = machine.unpack_server(work / "server.tar.gz", work / "unpacked")
            self.assertEqual(builds.programs_in(work / "server.tar.gz"), {"server_sha256": lane._sha256_file(server), "beside_server_sha256": lane._libraries_digest(server)})


class Script(unittest.TestCase):
    def test_the_entry_is_computed_from_the_files(self):
        site = GitHub(linux=True)
        found = site.entry()
        self.assertEqual((set(found["archives"]), found["source"]), ({"metal", "cuda", "cpu"}, {"commit": COMMIT, "sha256": hashlib.sha256(b"source").hexdigest()}))
        for archive in found["archives"].values():
            data = site.files[archive["url"]]
            self.assertEqual((archive["sha256"], archive["size_bytes"]), (hashlib.sha256(data).hexdigest(), len(data)))
        self.assertEqual(set(GitHub().entry()["archives"]), {"metal"})  # before InferGrade's Linux builds are published

    def test_a_release_that_is_not_what_it_says_is_refused(self):
        changed, nothing, empty, unnamed = GitHub(), GitHub(digests=False), GitHub(), GitHub()
        url = changed.upstream["assets"][0]["browser_download_url"]
        changed.files[url] += b"x"
        empty.files[url] = packed("llama/readme")
        empty.upstream["assets"][0]["digest"] = "sha256:" + hashlib.sha256(empty.files[url]).hexdigest()
        unnamed.upstream["assets"] = []
        with self.assertRaisesRegex(ValueError, "no single llama-server"):
            empty.entry()
        for site, words in ((changed, "not the file whose digest"), (nothing, "no digest"), (unnamed, "Take another release")):
            with self.assertRaisesRegex(pin.PinError, words):
                site.entry()
        with self.assertRaisesRegex(pin.PinError, "name a build"):
            pin.entry("v1.2.0", Path("."), None, None)

    def test_moving_keeps_every_earlier_build_as_it_was(self):
        before = builds.table()
        first, whole = GitHub().entry(), GitHub(linux=True).entry()
        after = pin.moved(before, TAG, first)
        self.assertEqual((after["current"], list(after["builds"])), (TAG, [TAG, *before["builds"]]))
        self.assertEqual({name: after["builds"][name] for name in before["builds"]}, before["builds"])
        again = pin.moved(after, TAG, whole)  # the Linux archives are added later
        self.assertEqual((set(again["builds"][TAG]["archives"]), list(again["builds"])), ({"metal", "cuda", "cpu"}, list(after["builds"])))
        self.assertEqual(pin.moved(again, TAG, first), again)  # and stay
        other = copy.deepcopy(first)
        other["archives"]["metal"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(pin.PinError, "never changes"):
            pin.moved(after, TAG, other)

    def test_the_command_writes_the_table_or_leaves_it(self):
        site, real = GitHub(), pin.entry
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(pin, "entry", lambda tag, place: real(tag, place, site.read, site.fetch)), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as said, mock.patch("sys.stderr", new_callable=io.StringIO) as refused:
            table = Path(folder) / "table.json"
            table.write_bytes((ROOT / builds.TABLE).read_bytes())
            self.assertEqual(pin.main([TAG], table), 0)
            self.assertEqual(json.loads(table.read_text())["current"], TAG)
            self.assertIn("index_build=" + TAG, said.getvalue())
            written = table.read_bytes()
            site.files[site.upstream["assets"][0]["browser_download_url"]] += b"x"
            self.assertEqual((pin.main([TAG], table), table.read_bytes()), (1, written))
            self.assertIn("Nothing was changed", refused.getvalue())

    def test_the_checks_name_a_young_build(self):
        found, day = GitHub(linux=True).entry(), datetime.datetime(2027, 1, 2, tzinfo=datetime.timezone.utc)
        young, old = (" ".join(pin.checks(TAG, "b13368", found, day + datetime.timedelta(days=days))) for days in (0, 5))
        self.assertIn("1 day old: younger than", young)
        self.assertNotIn("younger", old)
        self.assertNotIn("index_build", old)  # nothing is left to build

    def test_the_linux_build_takes_its_source_from_the_table(self):
        """The lines of the shell script that choose the source, run by themselves."""
        script = ROOT / "scripts/build_linux_cuda_runtime.sh"
        chosen = re.search(r"^build_number=.*?^fi\n", script.read_text(encoding="utf-8"), re.M | re.S).group(0).replace("${BASH_SOURCE[0]}", str(script))
        for name, one in builds.table()["builds"].items():
            said = subprocess.run(["bash", "-c", "set -euo pipefail\n%s\necho $build_number $source_commit $source_sha256" % chosen],
                                  env={"PATH": "/usr/bin:/bin:" + str(Path(sys.executable).parent), "INFERGRADE_INDEX_BUILD": name}, capture_output=True, text=True, timeout=30)
            self.assertEqual(said.stdout.split(), [name[1:], one["source"]["commit"], one["source"]["sha256"]], said.stderr)


if __name__ == "__main__":
    unittest.main()
