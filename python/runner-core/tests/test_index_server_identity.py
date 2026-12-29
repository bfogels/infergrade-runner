"""Which llama-server made a run of the index, and what may go on with it. Two builds can have the very same llama-server and other libraries beside it.

No network, no model and no real server: two inert archives, the table of builds that names them, and the lane's stand-in of the index's tests.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import unittest
from unittest import mock

import test_capability_index as made

index, lane = made.index, made.lane
from infergrade import capability_index_batches as batches, capability_index_job as index_job, doctor, experimental_jobs, llama_cpp_builds as builds  # noqa: E402

OLD, NEW = "b90001", "b90002"


def packed(build):
    held = io.BytesIO()
    with tarfile.open(fileobj=held, mode="w:gz") as bundle:
        for name, content in (("llama-server", b"the same small program"), ("libllama.0.dylib", ("library of " + build).encode()), ("LICENSE", b"text")):
            member = tarfile.TarInfo("llama-%s/%s" % (build, name))
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
        link = tarfile.TarInfo("llama-%s/libllama.dylib" % build)
        link.type, link.linkname = tarfile.SYMTYPE, "libllama.0.dylib"
        bundle.addfile(link)
    return held.getvalue()


class TwoBuilds:
    """Both archives in the folder of a run's files, and a table that pins one of them."""

    def two_builds(self, files):
        files.mkdir(parents=True, exist_ok=True)
        self.files, self.table = files, {"current": NEW, "builds": {}}
        for build in (NEW, OLD):
            path = files / (builds.runtime_id("metal", build) + ".tar.gz")
            path.write_bytes(packed(build))
            self.table["builds"][build] = {"archives": {"metal": {"url": "https://example.com/" + path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                                                  "size_bytes": path.stat().st_size, **builds.programs_in(path)}}}
        for target, name, value in ((builds, "table", lambda: copy.deepcopy(self.table)), (index, "server_files", made.REAL_SERVER_FILES),
                                    (index, "fetch", mock.Mock(side_effect=AssertionError("a test fetches nothing")))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.pin(NEW)

    def pin(self, build):
        self.table["current"] = build
        patch = mock.patch.object(index, "RUNTIMES", {kind: builds.runtime_id(kind, build) for kind in builds.MACHINES})
        patch.start()
        self.addCleanup(patch.stop)

    def server(self, build):
        """A llama-server of this build that somebody unpacked by hand."""
        folder = self.root / ("by-hand-" + build)
        return index.packet.unpack_server(self.files / (builds.runtime_id("metal", build) + ".tar.gz"), folder)


class Reopened(TwoBuilds, made.CandidateFiveRunTests):
    def setUp(self):
        super().setUp()
        self.two_builds(self.root / "files")
        plain = lane.run

        def as_the_lane_records_it(request, folder, *given, **named):
            report = plain(request, folder, *given, **named)
            if self.records:
                binary = Path(request["server"]["binary"])
                report["identity"]["server"] = {**report["identity"].get("server", {}), "binary_sha256": lane._sha256_file(binary), "beside_binary_sha256": lane._libraries_digest(binary)}
                made.left_by_the_lane(folder, report, regrade=None)
            return report

        self.records = True
        patch = mock.patch.object(lane, "run", as_the_lane_records_it)
        patch.start()
        self.addCleanup(patch.stop)

    def made_with(self, build, *extra, output="run"):
        self.pin(build)
        code, said = self.run_tier("quick", *extra, output=output)
        self.assertEqual(code, 0, said)
        self.asked.clear()
        return self.root / output

    @staticmethod
    def all_of(folder):
        return {str(path): (path.read_bytes(), path.stat().st_mtime_ns) for path in sorted(folder.rglob("*")) if path.is_file()}

    def runtime_in(self, folder):
        return json.loads((folder / "index-report.json").read_text())["setup"]["runtime"]

    def refused(self, folder, *words, by=(), before_anything=True):
        kept, entries = self.all_of(folder), sorted(self.root.iterdir())
        with mock.patch.object(index, "prepare", side_effect=AssertionError("prepared")) if before_anything else mock.patch.object(index, "commit", index.commit):
            code, said = self.run_tier("quick", *by, output=folder.name)
        self.assertEqual((code, self.asked), (2, []), said)
        self.assertEqual((self.all_of(folder), sorted(self.root.iterdir())), (kept, entries))  # not one byte, and no new file
        for word in words:
            self.assertIn(word, said)

    def test_the_two_builds_have_the_same_program(self):
        one, other = (self.table["builds"][build]["archives"]["metal"] for build in (OLD, NEW))
        self.assertEqual(one["server_sha256"], other["server_sha256"])
        self.assertNotEqual(one["beside_server_sha256"], other["beside_server_sha256"])

    def test_a_finished_run_is_not_opened_again_under_another_build(self):
        for number, (first, second) in enumerate(((OLD, NEW), (NEW, OLD))):
            folder = self.made_with(first, output="run-%d" % number)
            self.pin(second)
            self.refused(folder, "It was made with the llama.cpp server %s" % builds.runtime_id("metal", first), "would use %s" % builds.runtime_id("metal", second), "--server-binary", "new --output")
            self.assertEqual(self.runtime_in(folder), builds.runtime_id("metal", first))
            # The same build goes on with it, asks nothing and says the same.
            self.pin(first)
            code, said = self.run_tier("quick", output=folder.name)
            self.assertEqual((code, self.asked, self.runtime_in(folder)), (0, [], builds.runtime_id("metal", first)), said)

    def test_nor_under_a_server_given_by_hand_and_the_other_way_round(self):
        other = self.server(NEW)
        (other.parent / "libllama.0.dylib").write_bytes(b"built at home")
        folder = self.made_with(NEW)
        self.refused(folder, builds.runtime_id("metal", NEW), "the one given by --server-binary", by=("--server-binary", other))
        custom = self.made_with(NEW, "--server-binary", other, output="custom")
        self.assertEqual(self.runtime_in(custom), batches.CUSTOM_SERVER)
        self.refused(custom, "a server given by --server-binary")
        self.assertEqual((self.run_tier("quick", "--server-binary", other, output="custom")[0], self.asked), (0, []))
        (other.parent / "libllama.0.dylib").write_bytes(b"built again..")  # the same program at the same path, with another library
        self.refused(custom, by=("--server-binary", other))

    def test_the_build_that_made_a_run_goes_on_with_it_by_hand_after_the_pin_moved(self):
        folder = self.made_with(OLD, "--components", "ifbench")
        self.pin(NEW)
        code, said = self.run_tier("quick", "--server-binary", self.server(OLD))
        self.assertEqual((code, "ifbench" in self.asked, len(self.asked), self.runtime_in(folder)), (0, False, 3, builds.runtime_id("metal", OLD)), said)

    def pair_of(self, build):
        held = self.table["builds"][build]["archives"]["metal"]
        return {"server_sha256": held["server_sha256"], "beside_binary_sha256": held["beside_server_sha256"]}

    def test_an_older_folder_that_goes_on_after_the_pin_moved_keeps_its_build_and_gets_no_field_it_did_not_have(self):
        folder = self.made_with(OLD, "--components", "ifbench")
        record = json.loads((folder / "index-run.json").read_text())
        gone = [name for name, usual in index.USUAL.items() if name in record["setup"] and record["setup"][name] == usual]
        for name in gone:
            del record["setup"][name]
        (folder / "index-run.json").write_text(json.dumps(record))
        self.assertIn("one_queue", gone)
        self.pin(NEW)
        code, said = self.run_tier("quick", "--server-binary", self.server(OLD))
        self.assertEqual((code, "ifbench" in [one[0] for one in self.asked], len(self.asked) > 1), (0, False, True), said)
        setup, held = json.loads((folder / "index-run.json").read_text())["setup"], self.table["builds"][OLD]["archives"]["metal"]
        self.assertEqual((setup["runtime"], setup["server_archive_sha256"], setup["server_expected"]["archive_sha256"], setup["beside_binary_sha256"]),
                         (builds.runtime_id("metal", OLD), held["sha256"], held["sha256"], held["beside_server_sha256"]))
        # What this call brought, the second model of a conversation, is written. A usual value that the folder never recorded is not.
        self.assertEqual(({name for name in gone if name in setup and setup[name] == index.USUAL[name]}, [one for one in setup["overrides"] if one["name"] == "server_binary"]), (set(), []))

    def test_a_report_has_both_digests_on_every_row_and_says_what_ran_by_them(self):
        folder = self.made_with(OLD, "--components", "ifbench")
        self.pin(NEW)
        code, said = self.run_tier("quick", "--server-binary", self.server(OLD))
        self.assertEqual((code, len(self.asked)), (0, 3), said)
        report = json.loads((folder / "index-report.json").read_text())
        rows, build = [row["server"] for row in report["components"]], report["setup"]["server_build"]
        self.assertEqual([{name: row[name] for name in self.pair_of(OLD)} for row in rows], [self.pair_of(OLD)] * 4)
        # The pin and the archive are those of the call that began the folder. The same server named by hand is no other setting.
        own = {"runtime": builds.runtime_id("metal", OLD), "archive_sha256": self.table["builds"][OLD]["archives"]["metal"]["sha256"], **self.pair_of(OLD)}
        self.assertEqual((build["expected"], {name: build["ran"][name] for name in own}, report["setup"]["runtime"]), (own, own, own["runtime"]))
        self.assertNotIn("server_binary", [one["name"] for one in report["setup"]["overrides"]])
        custom = self.made_with(NEW, "--server-binary", self.server(OLD), output="by-hand")  # and in a new folder it is one
        setup = json.loads((custom / "index-report.json").read_text())["setup"]
        self.assertEqual((setup["server_build"]["ran"]["runtime"], setup["server_build"]["ran"]["archive_sha256"], setup["server_build"]["expected"]["runtime"]),
                         (builds.runtime_id("metal", OLD), None, builds.runtime_id("metal", NEW)))
        self.assertIn("server_binary", [one["name"] for one in setup["overrides"]])

    def test_a_folder_that_index_v02_began_before_the_table_has_the_libraries_with_its_archive(self):
        """Begun, and stopped before the first answer: no benchmark's record says which server it was."""
        self.records = False
        folder = self.made_with(OLD)
        record = json.loads((folder / "index-run.json").read_text())
        del record["setup"]["beside_binary_sha256"]
        self.assertEqual(index.servers_of(folder, record["setup"])[0]["beside_binary_sha256"], self.pair_of(OLD)["beside_binary_sha256"])
        (folder / "index-run.json").write_text(json.dumps(record))
        self.pin(NEW)
        self.refused(folder, builds.runtime_id("metal", OLD))

    def test_a_server_of_ones_own_needs_no_pinned_archive_for_this_machine(self):
        with mock.patch.object(index, "accelerator", lambda: "cuda"), mock.patch.object(index.packet, "on_gpus", lambda cards, call: call()):
            code, said = self.run_tier("quick", "--slots", "1", "--server-binary", self.server(NEW), output="linux")
            self.assertEqual((code, len(self.asked)), (0, 4), said)
            expected = json.loads((self.root / "linux/index-report.json").read_text())["setup"]["server_build"]["expected"]
            self.assertEqual((expected["runtime"], expected["archive_sha256"]), (builds.runtime_id("cuda", NEW), None))
            code, said = self.run_tier("quick", "--slots", "1", output="linux-pinned")
            self.assertEqual((code, "no server for this kind of machine yet" in said, (self.root / "linux-pinned").exists()), (2, True, False), said)

    def test_a_folder_from_before_the_libraries_were_kept_is_held_to_its_benchmarks_records(self):
        folder = self.made_with(OLD)
        saved = folder / "index-run.json"
        record = json.loads(saved.read_text())
        self.assertEqual(record["setup"].pop("beside_binary_sha256"), self.table["builds"][OLD]["archives"]["metal"]["beside_server_sha256"])
        saved.write_text(json.dumps(record))
        self.pin(NEW)
        self.refused(folder, builds.runtime_id("metal", OLD))
        # As the fault left it: the build of the day over the benchmarks of another one. What asked is what counts, for reading and for going on.
        record["setup"]["runtime"] = builds.runtime_id("metal", NEW)
        saved.write_text(json.dumps(record))
        self.refused(folder, "It was made with the llama.cpp server %s" % builds.runtime_id("metal", OLD))
        self.assertEqual(index.read_run(folder)["setup"]["runtime"], builds.runtime_id("metal", OLD))
        self.pin(OLD)
        self.assertEqual((self.run_tier("quick")[0], self.asked, json.loads(saved.read_text())["setup"]["runtime"]), (0, [], builds.runtime_id("metal", OLD)))

    def test_without_any_digest_of_the_libraries_the_builds_names_decide(self):
        self.records = False
        folder = self.made_with(OLD)
        record = json.loads((folder / "index-run.json").read_text())
        del record["setup"]["beside_binary_sha256"]
        (folder / "index-run.json").write_text(json.dumps(record))
        self.pin(NEW)
        self.refused(folder, builds.runtime_id("metal", OLD))
        with mock.patch.object(index, "refuse_another_server"):  # and the look at what was fetched finds it as well
            self.refused(folder, "another setup (llama-server)", builds.runtime_id("metal", OLD), before_anything=False)

    def test_a_folder_of_two_servers_is_read_as_it_is_and_never_continued(self):
        folder = self.made_with(OLD, "--components", "ifbench")
        self.pin(NEW)
        with mock.patch.object(index, "refuse_another_server"), mock.patch.object(index, "another_server", return_value=None):  # as it could happen before
            self.assertEqual(self.run_tier("quick")[0], 0)
        self.asked.clear()
        told = index.read_run(folder)["setup"]["runtime"]
        self.assertEqual((told.count(OLD), told.count(NEW), "%s (IFBench)" % builds.runtime_id("metal", OLD) in told), (1, 1, True), told)
        for build in (OLD, NEW):
            self.pin(build)
            self.refused(folder, "It has benchmarks of 2 servers")

    def test_a_folder_of_a_server_given_by_hand_is_not_continued_once_only_the_libraries_beside_it_are_others(self):
        """The very same llama-server, other libraries, and benchmarks that the folder has not asked yet: nothing there could tell one benchmark from the other."""
        server = self.server(OLD)
        (server.parent / "libllama.0.dylib").write_bytes(b"built at home")  # with these it is no pinned build
        folder = self.made_with(NEW, "--server-binary", server, "--components", "gpqa_diamond", output="custom")
        program, before = lane._sha256_file(server), lane._libraries_digest(server)
        library = Path(server).resolve().parent / "libllama.0.dylib"
        library.write_bytes(library.read_bytes() + b", changed")
        self.assertEqual((lane._sha256_file(server) == program, lane._libraries_digest(server) == before), (True, False))
        for components in ("ifbench,livecodebench", "gpqa_diamond"):
            self.refused(folder, "It was made with a server given by --server-binary", by=("--server-binary", server, "--components", components))
        rest = self.made_with(NEW, "--server-binary", server, "--components", "ifbench,livecodebench", output="rest")  # and in another folder it is another setup, also for `pool`
        for order in ((folder, rest), (rest, folder)):
            code, said = self.said("pool", *order)
            self.assertEqual((code, "server build (libraries: " in said, "INDEX" in said), (2, True, False), said)

    def test_reading_a_run_names_the_build_that_made_it_whatever_is_pinned(self):
        old, new = self.made_with(OLD, output="old"), self.made_with(NEW, output="new")
        record = json.loads((old / "index-run.json").read_text())
        record["setup"]["runtime"] = builds.runtime_id("metal", NEW)  # by the fault
        (old / "index-run.json").write_text(json.dumps(record))
        for pinned in (OLD, NEW):
            self.pin(pinned)
            code, said = self.said("report", "--output", old)
            self.assertEqual((code, builds.runtime_id("metal", OLD) in said, NEW in said, self.runtime_in(old)), (0, True, False, builds.runtime_id("metal", OLD)), said)
            self.assertNotIn("beside_binary_sha256", json.loads((old / "index-report.json").read_text())["setup"])  # its readers know every field by name
            self.said("compare", old, new, "--json", self.root / "compare.json")
            note = next(one for one in json.loads((self.root / "compare.json").read_text())["notes"] if one["what"] == "server_build")
            self.assertEqual((note["values"], note["done"]), ([builds.runtime_id("metal", OLD), builds.runtime_id("metal", NEW)], "noted"))
            self.assertFalse([one for one in json.loads((self.root / "compare.json").read_text())["notes"] if one["what"] == "settings" and "server build" in one["differs_in"]])  # and not twice
            self.said("pool", old, new, "--json", self.root / "pool.json")
            found = json.loads((self.root / "pool.json").read_text())
            self.assertEqual([one["differs_in"] for one in found["separated"]], [["server build (%s and %s)" % (OLD, NEW)]] * 4)
            self.said("migrate", old, "--json", self.root / "migrate.json")
            told = json.dumps(json.loads((self.root / "migrate.json").read_text()), sort_keys=True)
            self.assertEqual('"now": "%s", "was": "%s", "what": "server build"' % (NEW, OLD) in told, pinned == NEW, told[:3000])

    def test_a_build_without_a_server_for_this_machine_ends_plan_and_run_before_anything(self):
        del self.table["builds"][NEW]["archives"]["metal"]
        entries = sorted(self.root.iterdir())
        with mock.patch.object(index, "prepare", side_effect=AssertionError("prepared")), mock.patch.object(index, "model_file", side_effect=AssertionError("fetched")):
            code, said = self.run_tier("quick")
            self.assertEqual((code, NEW in said, "no server for this kind of machine yet" in said), (2, True, True), said)
            code, said = self.said("plan", "--model", self.file, "--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", self.SOURCE, "--json", self.root / "plan.json")
            self.assertEqual((code, "no server for this kind of machine yet" in said), (2, True), said)
        self.assertEqual((sorted(self.root.iterdir()), self.asked), (entries, []))
        self.assertEqual(self.run_tier("quick", "--server-binary", self.server(OLD))[0], 0)  # one's own server needs no pin


for inherited in dir(made.CandidateFiveRunTests):
    if inherited.startswith("test_") and inherited not in vars(Reopened):
        setattr(Reopened, inherited, None)  # its own tests run where they are


class Unpacked(TwoBuilds, unittest.TestCase):
    def setUp(self):
        import tempfile
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)
        self.two_builds(self.root / "files")

    def again(self):
        return index.server_files(self.files, "metal", None, lambda line: None)

    def test_a_server_that_was_unpacked_before_is_held_to_the_table_every_time(self):
        found = self.again()
        server, folder = Path(found["server"]), self.files / builds.runtime_id("metal", NEW)
        marker, library = folder / ".infergrade-unpacked.json", server.parent / "libllama.0.dylib"
        self.assertEqual((found["server_sha256"], found["beside_binary_sha256"]), (lane._sha256_file(server), lane._libraries_digest(server)))
        self.assertEqual(self.again(), found)
        kept = {path: path.read_bytes() for path in (server, library, marker)}
        for changed in (library, server):
            looks = changed.stat()
            changed.write_bytes(bytes(reversed(kept[changed])))  # as long as before,
            os.utime(changed, ns=(looks.st_atime_ns, looks.st_mtime_ns))  # and as old
            note = {**json.loads(kept[marker]), "server_sha256": lane._sha256_file(server), "beside_binary_sha256": lane._libraries_digest(server)}
            for told in (kept[marker], json.dumps(note).encode()):  # a note that vouches for the changed file proves nothing
                marker.write_bytes(told)
                with self.assertRaisesRegex(index.IndexError_, "another or a damaged copy"):
                    self.again()
                with self.assertRaisesRegex(index.IndexError_, "another or a damaged copy"):  # and without the table's digests they are read from the archive
                    index.unpacked_server(folder.with_name(folder.name + ".tar.gz"), folder, self.table["builds"][NEW]["archives"]["metal"]["sha256"])
            self.assertEqual(changed.read_bytes(), bytes(reversed(kept[changed])))  # refused, and not repaired in place
            changed.write_bytes(kept[changed])
            marker.write_bytes(kept[marker])
            self.assertEqual(self.again(), found)
        for removed in (False, True):  # a library that the archive does not have, with the note and without it
            (server.parent / "libggml-extra.so").write_bytes(b"loaded by its name")
            if removed:
                marker.unlink()
            with self.assertRaisesRegex(index.IndexError_, "another or a damaged copy"):
                self.again()
            (server.parent / "libggml-extra.so").unlink()
        self.assertEqual(self.again(), found)

    def test_an_archive_that_is_not_what_the_table_says_is_not_taken(self):
        self.table["builds"][NEW]["archives"]["metal"]["beside_server_sha256"] = "0" * 64
        with self.assertRaisesRegex(index.IndexError_, "another or a damaged copy"):
            self.again()


class Offered(TwoBuilds, unittest.TestCase):
    """A worker, `doctor` and the machines that the pinned build has no server for."""

    def setUp(self):
        import tempfile
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)
        self.two_builds(self.root / "files")

    @staticmethod
    def on(system, machine, card=False):
        return (mock.patch.object(builds.platform, "system", return_value=system), mock.patch.object(builds.platform, "machine", return_value=machine),
                mock.patch.object(builds, "has_nvidia_card", return_value=card))

    def told(self, *where):
        fetching = index_job.Machine(model_fetch=True)
        one, two, three = self.on(*where)
        with one, two, three:
            types, _, why = experimental_jobs.offer_now({}, None, fetching)
            check = doctor._capability_index_server_check()
            self.assertEqual(index_job.offer_problem({}, fetching), why)
            return types, why, check["status"], check["message"]

    def test_an_index_that_cannot_fetch_its_server_is_not_offered_and_the_worker_says_why(self):
        self.assertEqual(self.told("Darwin", "arm64")[:3], ([index_job.JOB_TYPE], None, "ok"))
        for card, kind in ((True, "cuda"), (False, "cpu")):
            types, why, status, said = self.told("Linux", "x86_64", card)
            self.assertEqual((types, why, status), ([], "the pinned llama.cpp build, %s, has no server for this kind of machine yet (%s)" % (NEW, builds.MACHINES[kind]), "warning"))
            self.assertIn(why, said)
        # Each archive counts for its own kind of machine, and the earlier build's are no help.
        entry = self.table["builds"][NEW]["archives"]["metal"]
        self.table["builds"][OLD]["archives"].update(cuda=entry, cpu=entry)
        self.assertEqual(self.told("Linux", "x86_64", True)[0], [])
        self.table["builds"][NEW]["archives"]["cpu"] = entry
        self.assertEqual((self.told("Linux", "x86_64", True)[0], self.told("Linux", "x86_64", False)[0]), ([], [index_job.JOB_TYPE]))
        self.table["builds"][NEW]["archives"]["cuda"] = entry
        with mock.patch.object(builds.subprocess, "run", side_effect=AssertionError("asked for its cards")):  # where both are there it does not matter
            self.assertIsNone(index_job.offer_problem({}, index_job.Machine(model_fetch=True)) if sys.platform == "linux" else None)
        self.assertEqual(self.told("Linux", "x86_64", True)[0], [index_job.JOB_TYPE])

    def test_nor_where_the_index_does_not_run_at_all(self):
        for where in (("Windows", "AMD64"), ("Darwin", "x86_64"), ("Linux", "aarch64")):
            types, why, status, _ = self.told(*where)
            self.assertEqual((types, "runs on Linux x86_64 and on Apple Silicon Macs" in why, status), ([], True, "info"))


class BesideTheIndex(TwoBuilds, made.MadeUpRuns):
    """The scripts that keep a folder of their own and fetch the same server."""

    def test_their_folders_are_refused_under_another_server_before_anything_is_prepared(self):
        import reply_budget
        import setup_effects
        import speed_grid
        self.two_builds(self.root / "files")
        model = self.root / "m.gguf"
        model.write_bytes(b"gguf")
        sampler = ("--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", made.CandidateFiveRunTests.SOURCE)
        for script, name, words in ((speed_grid, speed_grid.RECORD, ("--model", model)), (reply_budget, reply_budget.RECORD, ("--model", model, *sampler, "--panels", "ifbench-30-v1")),
                                    (setup_effects, "effects-run.json", ("--reference", model, "--kv-cache", "q8_0"))):
            folder, held = self.root / script.__name__, self.table["builds"][OLD]["archives"]["metal"]
            folder.mkdir()
            (folder / name).write_text(json.dumps({"setup": {"runtime": builds.runtime_id("metal", OLD), "server_sha256": held["server_sha256"], "beside_binary_sha256": held["beside_server_sha256"]}}))
            before = (folder / name).read_bytes()
            said = io.StringIO()
            with mock.patch.object(index, "accelerator", lambda: "metal"), mock.patch.object(index, "prepare", side_effect=AssertionError("prepared")), \
                    mock.patch.object(index, "harness_python_problem", lambda *_: None), mock.patch("sys.stdout", said), mock.patch("sys.stderr", said):
                code = script.main(["run", *map(str, words), "--output", str(folder), "--files", str(self.files)])
            self.assertEqual((code, [path.name for path in folder.iterdir()], (folder / name).read_bytes()), (2, [name], before), said.getvalue())
            self.assertIn("It was made with the llama.cpp server %s, and this run would use %s" % (builds.runtime_id("metal", OLD), builds.runtime_id("metal", NEW)), said.getvalue())


if __name__ == "__main__":
    unittest.main()
