"""The record of the sampler defaults of the pinned llama.cpp builds, and a job that is asked with them: step S4 of the settings rule, under capability-index-v0.2.1.

What can go wrong: a build is pinned without a record, or a record is changed; a run takes the defaults of a build that nobody held to a running server; the settings of a file's header
and a server's defaults stand in for each other where the numbers are the same; or a job goes on, or is pooled, across two of them. No model or server runs here.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import re
import unittest
from unittest import mock

import test_capability_index_v021 as v021
from test_capability_index_job import EXAMPLES, FakeHub, JOB, OFFER, index, index_job
from test_capability_index_v021 import ANY_MODEL, FULL, HEADER, REASONING, V02, V021, a_gguf
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401
from infergrade import capability_index_batches as batches, capability_index_definition as definition, capability_index_file_settings as file_settings, experimental_jobs as jobs, llama_cpp_builds
from infergrade import llama_cpp_sampler_defaults as defaults, public_harness as lane, settings_rule

ROOT = Path(__file__).resolve().parents[3]
TABLE = json.loads((ROOT / defaults.FILE).read_text(encoding="utf-8"))
OWN = {"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
NAMED = {"step": "S4", "build": "b13714", "record_sha256": "d5c98cf91368271a2f073297ac9774900c1b55abc09f839ac344061805088f2f"}
NOT_CHECKED = "the sampler defaults of llama.cpp b13714 were not checked on its server for this kind of machine"
USABLE = "the model file's own header names usable settings, so it is not asked with the server's defaults"
ANOTHER = "the job names other sampler defaults than those of the llama.cpp build that this Runner has for this machine"


def changed(change):
    """The module's table with one thing changed, as if the file were so."""
    table = copy.deepcopy(TABLE)
    change(table["builds"])
    load = lane._load
    return mock.patch.object(lane, "_load", lambda path: copy.deepcopy(table) if Path(path).name == Path(defaults.FILE).name else load(path))


class TheRecord(unittest.TestCase):
    def test_every_pinned_build_has_one_and_no_other_build_has(self):
        """When this fails, a build was pinned without a record of its sampler defaults. Read them at its commit, hold them to its server with scripts/check_llama_cpp_sampler_defaults.py, and pin the digest."""
        pinned = llama_cpp_builds.table()["builds"]
        self.assertEqual((set(TABLE["builds"]), set(defaults.RECORDS)), (set(pinned), set(pinned)))
        for build, one in TABLE["builds"].items():
            with self.subTest(build):
                record = one["record"]
                self.assertEqual((record["format"], record["build"], record["commit"]), (defaults.FORMAT, build, pinned[build]["source"]["commit"]))
                self.assertEqual(lane._digest(record), defaults.RECORDS[build])
                self.assertEqual(record["settings"], OWN)
                self.assertEqual({name: type(value) for name, value in record["settings"].items()}, {name: int if name == "top_k" else float for name in OWN})
                self.assertEqual((record["source"]["file"], set(record["source"]["lines"])), ("common/common.h", set(OWN)))
                self.assertRegex(record["source"]["sha256"], r"^[0-9a-f]{64}$")

    def test_the_settings_are_exactly_those_that_a_sampler_can_name(self):
        self.assertEqual(defaults.SETTINGS, tuple(settings_rule.SAMPLER_RANGES))
        self.assertEqual(set(defaults.SETTINGS), set(lane.SAMPLER_RANGES))

    def test_what_the_server_showed_is_of_the_pinned_archive_and_the_lanes_own_order(self):
        for build, one in TABLE["builds"].items():
            self.assertEqual(set(one["checked"]), {"metal"}, "another archive was checked: say so in docs/capability-index.md")
            for kind, held in one["checked"].items():
                archive = llama_cpp_builds.archive(kind, build)
                self.assertEqual([held[name] for name in ("server_sha256", "beside_server_sha256")], [archive[name] for name in ("server_sha256", "beside_server_sha256")])
                self.assertTrue(held["build_info"].startswith("%s-%s" % (build, one["record"]["commit"][:7])))
                self.assertEqual(held["showed"], list(defaults.CHECKS))
                names = {"penalties": "penalties", "dry": "dry", "top_n_sigma": "top-n-sigma", "top_k": "top-k", "typ_p": "typical", "top_p": "top-p", "min_p": "min-p", "xtc": "xtc", "temperature": "temp-ext"}
                self.assertEqual([step.lstrip("?") for step in held["chain"].split(" -> ")[1:-1]], [names[step] for step in lane.SAMPLER_ORDER])

    def test_all_seven_are_sent_and_what_is_left_to_the_server_changes_nothing(self):
        request = {"protocol": "reference_v1", "sampler": {"settings": dict(OWN), "defaults": dict(NAMED)}, "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 1}}
        sent = lane.generation_config(request)
        named = {"temperature": sent["temperature"], **sent["extra_body"]}
        self.assertEqual({name: named[name] for name in OWN}, OWN)
        off = {"typical_p": 1.0, "top_n_sigma": -1.0, "dynatemp_range": 0.0, "min_keep": 0, "n_probs": 0, "adaptive_target": -1.0, "backend_sampling": False}  # each of them is switched off so
        unused = {"dynatemp_exponent", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "xtc_threshold", "mirostat_tau", "mirostat_eta", "adaptive_decay"}  # parts of what is sent as off, or is off
        self.assertEqual([named[name] for name in ("dry_multiplier", "xtc_probability", "mirostat")], [0.0, 0.0, 0])
        for one in TABLE["builds"].values():
            left = one["checked"]["metal"]["left_to_the_server"]
            self.assertEqual((set(left), {name: left[name] for name in off}), (set(off) | unused, off))
            self.assertFalse(set(left) & set(named))

    def test_a_changed_record_and_missing_evidence_give_no_defaults(self):
        self.assertEqual(defaults.of("metal"), {"settings": OWN, "named": NAMED, "source": "llama.cpp b13714 26d4e0308aaf6f47f3e44d93fd4086f0692ee86a: common/common.h, sha256 24a4cdba25ecea3903df9f948b7bf3bfea4fb8f7ca8fdb169d416d5fc17e7a4d"})
        reviewed, unchecked = "is not the one that was reviewed", "were not checked on its server"
        for words, change, why in (("another value", lambda one: one["b13714"]["record"]["settings"].update(min_p=0.1), reviewed), ("another line", lambda one: one["b13714"]["record"]["source"]["lines"].update(min_p=1), reviewed),
                                   ("another build's", lambda one: one.update(b13714=one["b13368"]), reviewed), ("no record", lambda one: one.pop("b13714"), "there is no reviewed record"),
                                   ("no check", lambda one: one["b13714"]["checked"].clear(), unchecked), ("the check of another server", lambda one: one["b13714"]["checked"]["metal"].update(beside_server_sha256="0" * 64), unchecked),
                                   ("the check of another record", lambda one: one["b13714"]["checked"]["metal"].update(record_sha256="0" * 64), unchecked), ("a check that shows less", lambda one: one["b13714"]["checked"]["metal"]["showed"].pop(), unchecked),
                                   ("another kind of check", lambda one: one["b13714"]["checked"]["metal"].update(check="sampler-defaults-check-0"), unchecked)):
            with self.subTest(words), changed(change):
                with self.assertRaisesRegex(defaults.NoDefaults, why):
                    defaults.of("metal")
                self.assertIsNone(defaults.offered("metal"))
        for kind in ("cuda", "cpu"):
            self.assertIsNone(defaults.offered(kind), "nobody has held the record to this archive's server")

    def test_the_program_that_checks_makes_a_copy_with_a_header_that_reads(self):
        spec = importlib.util.spec_from_file_location("check_defaults", ROOT / "scripts/check_llama_cpp_sampler_defaults.py")
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)
        import tempfile
        from infergrade import gguf
        with tempfile.TemporaryDirectory() as folder:
            plain, named = Path(folder) / "plain.gguf", Path(folder) / "named.gguf"
            plain.write_bytes(a_gguf({}))
            program.with_a_header(plain, named)
            self.assertEqual(gguf.read_gguf_sampling(str(named)), program.IN_A_HEADER)
            self.assertEqual((named.stat().st_size - plain.stat().st_size) % 32, 0)


class Ran(v021.Ran):
    """A job for a file whose header names nothing, on a machine with the pinned server."""

    def setUp(self):
        super().setUp()
        self.build = None  # of the server that is fetched: the current one
        self.programs = {}

        def server_files(files, kind, binary, say):
            archive = llama_cpp_builds.archive(kind, self.build)
            return {"server": "/s", "server_sha256": archive["server_sha256"], index.LIBRARIES: archive["beside_server_sha256"], "server_archive_sha256": archive["sha256"],
                    "runtime": llama_cpp_builds.runtime_id(kind, self.build), **self.programs}
        identity = lane._identity

        def by_this_server(*args, **more):  # the lane's record of a benchmark names the server that asked it, and the one here is a name alone
            made, archive = identity(*args, **more), llama_cpp_builds.archive("metal", self.build)
            made["server"].update(binary_sha256=archive["server_sha256"], beside_binary_sha256=archive["beside_server_sha256"])
            return made
        for target, name, value in ((index, "server_files", server_files), (lane, "_identity", by_this_server)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.holds({})

    def job_for(self, index_name=V021, named=None, settings=None, **more):
        return super().job_for(index_name, **{"sampler": {"settings": dict(settings or OWN), "defaults": dict(NAMED if named is None else named)}, **more})


class AJob(Ran):
    refused = v021.AJob.refused

    def test_it_names_the_build_and_its_record_and_no_page(self):
        self.assertEqual(jobs.validate_job(copy.deepcopy(self.job)), self.job)
        self.assertNotIn("source", self.job["sampler"])
        link = self.job["model"]["url"].replace("/resolve/", "/blob/")
        form, three = "sampler must have exactly settings and source, or settings and defaults", "sampler.defaults must have exactly step, build and record_sha256"
        for why, sampler in ((form, {"settings": OWN, "defaults": NAMED, "source": link}), (form, {"settings": OWN}), (three, {"settings": OWN, "defaults": {**NAMED, "source": link}}), (three, {"settings": OWN, "defaults": {"step": "S4", "build": "b13714"}}),
                             (three, {"settings": OWN, "defaults": None}), ("sampler.defaults.step must be S4", {"settings": OWN, "defaults": {**NAMED, "step": "S3"}}), ("must name a build of llama.cpp", {"settings": OWN, "defaults": {**NAMED, "build": "latest"}}),
                             ("must name a build of llama.cpp", {"settings": OWN, "defaults": {**NAMED, "record_sha256": "D5" * 32}}),
                             ("every one of the seven settings", {"settings": {"temperature": 0.8}, "defaults": NAMED}), ("sampler.settings.min_p must be between", {"settings": {**OWN, "min_p": 1.5}, "defaults": NAMED}),
                             ("quotes its sampler from the header of its own model file", {"settings": OWN, "source": link.replace(".gguf", "-2.gguf")})):
            with self.subTest(sampler):
                self.refused({**self.job, "sampler": sampler}, why)
        self.refused({name: value for name, value in self.job.items() if name != "index_sha256"}, "must name its version by index_sha256")
        self.refused({**{name: value for name, value in self.job.items() if name != "model"}, "setup": "small-q4"}, "must name its model file by its link")

    def test_no_other_index_takes_it(self):
        self.refused(self.job_for(V02), "sampler must have exactly settings and source")
        self.refused({**JOB, "sampler": self.job["sampler"]}, "sampler must have exactly settings and source")

    def test_the_shared_examples_have_both_ways(self):
        ours = [job for job in EXAMPLES["valid"] if job.get("index") == V021]
        self.assertEqual([set(job["sampler"]) for job in ours], [{"settings", "source"}, {"settings", "defaults"}])
        self.assertEqual((ours[1]["sampler"], OFFER["with_default_settings"]["options"]), ({"settings": OWN, "defaults": NAMED}, {"default_settings": {V021: NAMED}}))


class AnOffer(Ran):
    def offer(self, machine=ANY_MODEL):
        hub = FakeHub(dict(JOB, setup="nobody"))
        self.once(hub, machine=machine)
        return hub.offer["capability_index"]["options"]

    def test_it_names_the_step_the_build_and_the_record_where_they_were_checked(self):
        said = self.offer()
        self.assertEqual(said["default_settings"], {V021: NAMED})
        self.assertNotIn("default_settings", self.offer(index_job.Machine()))  # it fetches no model that a job names
        with mock.patch.object(definition, "frozen", lambda: (V02,)):
            self.assertNotIn("default_settings", self.offer())
        with changed(lambda one: one["b13714"]["checked"].clear()):
            without = self.offer()
        del said["default_settings"]
        self.assertEqual(json.dumps(without), json.dumps(said))  # and nothing else of the claim is another
        for kind in ("cuda", "cpu"):
            with mock.patch.object(index, "accelerator", lambda kind=kind: kind):
                self.assertNotIn("default_settings", self.offer(), kind)

    def test_the_shared_rows_hold(self):
        block = OFFER["with_default_settings"]
        for row in block["fits"]:
            self.assertEqual(jobs.validate_job(copy.deepcopy(row["job"])), row["job"], row["why"])
            self.assertEqual(row["job"]["sampler"]["defaults"], block["options"]["default_settings"][row["job"]["index"]])
        for row in block["does_not_fit"]:
            with self.subTest(row["why"]):
                self.assertEqual(jobs.validate_job(copy.deepcopy(row["job"])), row["job"])
                outcome, _ = self.done(row["job"], "failed")
                self.assertEqual((outcome["reason"], self.fetched), (ANOTHER, []))


class ARun(Ran):
    def test_it_is_asked_with_the_records_settings_and_says_which_record(self):
        _, report = self.done(self.job)
        setup = report["setup"]
        self.assertEqual(setup["settings_rule"], {"rule": "v1", "step": "S4", "outcome": "default", "origins": dict.fromkeys(OWN, "default"), "defaults": NAMED, "marks": ["default_settings", "template_default_thinking"]})
        self.assertEqual((setup["model"]["sampler"], {name: setup["model"]["sampler_sent"][name] for name in OWN}), ({"settings": OWN, "defaults": NAMED}, OWN))
        self.assertEqual(setup["overrides"], [{"name": "sampler", "value": {"settings": OWN, "defaults": NAMED}}])
        self.assertTrue(self.asked)
        for request in self.asked:
            self.assertEqual(request[2]["sampler"], {"settings": OWN, "defaults": NAMED})
        text = (self.folder / "index" / "index-report.txt").read_text(encoding="utf-8")
        self.assertIn("the defaults of llama.cpp b13714: InferGrade could not establish its maker's settings, and its header names no usable ones", text)
        self.assertNotIn("the model's card", text + "\n".join(map(str, self.said)))
        self.assertNotIn("own header names them,", text)
        _, report = self.done(self.job_for(reasoning=REASONING))
        self.assertEqual(report["setup"]["settings_rule"]["marks"], ["default_settings"])

    def test_the_lane_takes_the_form_and_holds_it(self):
        lane._check_sampler({"settings": dict(OWN), "defaults": dict(NAMED)})
        for wrong in ({"settings": OWN, "defaults": {**NAMED, "step": "S3"}}, {"settings": OWN, "defaults": NAMED, "source": "x"}, {"settings": {**OWN, "min_p": 2}, "defaults": NAMED}, {"settings": {"temperature": 0.8}, "defaults": NAMED}):
            with self.assertRaises(lane.HarnessError):
                lane._check_sampler(copy.deepcopy(wrong))

    def refused_here(self, job, why, fetched=False):
        outcome, _ = self.done(job, "failed")
        self.assertEqual((outcome["reason"], self.asked, bool(self.fetched), (self.folder / "index" / "index-run.json").exists()), (why, [], fetched, False))

    def test_a_changed_build_or_record_is_refused_before_anything_is_fetched(self):
        b13368 = {"step": "S4", "build": "b13368", "record_sha256": defaults.RECORDS["b13368"]}
        for named in (b13368, {**NAMED, "build": "b13368"}, {**NAMED, "record_sha256": "0" * 64}, {**NAMED, "build": "b99999"}):  # the numbers of both builds are the same, and that decides nothing
            self.refused_here(self.job_for(named=named), ANOTHER)
        self.refused_here(self.job_for(settings={**OWN, "min_p": 0.1}), "the job's sampler is not the one of the defaults that it names")

    def test_missing_evidence_is_refused_before_anything_is_fetched(self):
        with changed(lambda one: one["b13714"]["checked"].clear()):
            self.refused_here(self.job, NOT_CHECKED)
        with mock.patch.object(index, "accelerator", lambda: "cpu"):
            self.refused_here(self.job, NOT_CHECKED)

    def test_another_server_than_the_one_that_was_checked_asks_nothing(self):
        for programs in ({"server_sha256": "0" * 64}, {index.LIBRARIES: "0" * 64}, {index.LIBRARIES: None}):
            self.programs = programs
            self.refused_here(self.job, "the server is not the one whose sampler defaults the job names", fetched=True)
        self.programs, self.build = {}, "b13368"
        self.refused_here(self.job, "the server is not the one whose sampler defaults the job names", fetched=True)

    def test_a_header_with_usable_settings_or_one_that_is_wrong_is_not_asked_with_them(self):
        names, wrong = USABLE, "the model file's own header names a setting that cannot be used"
        for header, why in ((HEADER, names), ({"general.sampling.temp": 0.8}, names), ({"general.sampling.temp": 9.0}, wrong), ({"general.sampling.top_k": "forty"}, wrong), ({"general.sampling.min_p": 2.0}, wrong)):
            with self.subTest(header):
                self.holds(header)
                self.refused_here(self.job, why, fetched=True)
        self.holds({}, twice=True)
        self.refused_here(self.job, "the model file's own header cannot be read", fetched=True)

    def test_a_header_that_does_not_read_to_its_end_stops_before_the_first_question(self):
        """What such a file names is not known, so it is not known to name nothing. Cut in the header's own fields, in its first bytes and at its last one, and with a name twice."""
        for name, sampling in (("one that names nothing", {}), ("one that names some", HEADER)):
            whole = a_gguf(sampling)
            for content in (whole[:len(whole) // 2], whole[:20], whole[:-len(b"weights" * 10) - 1], a_gguf({"general.sampling.temp": 0.8}, twice=True)):
                with self.subTest(name, bytes=len(content)):
                    self.model.write_bytes(content)
                    self.refused_here(self.job_for(), "the model file's own header cannot be read", fetched=True)

    def test_a_valid_header_without_a_temperature_names_no_usable_settings_and_changes_none(self):
        """Rule v1 takes no sampler from it, so the file is asked with all seven of the record. What the header names is in no request and in no record."""
        for header in ({"general.sampling.top_k": 7}, {"general.sampling.top_k": 7, "general.sampling.top_p": 0.5, "general.sampling.min_p": 0.125, "general.sampling.penalty_repeat": 1.5}):
            with self.subTest(header):
                self.holds(header)
                _, report = self.done(self.job)
                self.assertEqual((report["setup"]["settings_rule"]["step"], report["setup"]["settings_rule"]["origins"], report["setup"]["settings_rule"]["defaults"]), ("S4", dict.fromkeys(OWN, "default"), NAMED))
                for request in self.asked:
                    self.assertEqual({name: value for name, value in lane.sampler({"protocol": "reference_v1", "sampler": request[2]["sampler"]}).items() if name in OWN}, OWN)

    def test_the_two_steps_never_stand_in_for_each_other_where_the_numbers_are_the_same(self):
        header = {"general.sampling.temp": 0.8, "general.sampling.top_p": 0.95, "general.sampling.top_k": 40, "general.sampling.min_p": 0.05, "general.sampling.penalty_repeat": 1.0}
        as_s3 = lambda: v021.Ran.job_for(self, sampler={"settings": dict(OWN), "source": self.job["model"]["url"].replace("/resolve/", "/blob/")})  # noqa: E731
        self.refused_here(as_s3(), "the model file's own header names no settings", fetched=True)  # a job for the header's settings, and a header that has none
        self.holds(header)
        _, report = self.done(as_s3())
        self.assertEqual((report["setup"]["settings_rule"]["step"], "defaults" in report["setup"]["settings_rule"]), ("S3", False))
        self.refused_here(self.job, USABLE, fetched=True)

    def test_a_listed_file_is_never_asked_with_them(self):
        one = index.MODELS["lfm3-1.7b"]
        with mock.patch.dict(index.MODELS, {"lfm3-1.7b": {**one, "sha256": self.job["model"]["sha256"]}}):
            outcome, _ = self.done(self.job, "failed")
        self.assertTrue(outcome["reason"].startswith("this Runner lists the job's model file with its maker's settings"))

    def test_what_is_recorded_leaves_the_machine_whatever_its_user_is_called(self):
        _, report = self.done(self.job)
        for name in ("default", "S4", "b13714", "v1", "settings", "step"):
            sent = index_job.without_local_folders(report, [], (name,))["setup"]
            self.assertEqual((sent["settings_rule"], sent["model"]["sampler"], sent["overrides"]), (report["setup"]["settings_rule"], report["setup"]["model"]["sampler"], report["setup"]["overrides"]), name)

    def test_a_folder_goes_on_with_its_own_defaults_alone(self):
        self.ends = lambda component: "interrupted" if component == "mmlu_pro" else "finished"
        self.done(self.job, "interrupted")
        record, self.ends = self.folder / "index" / "index-run.json", lambda component: "finished"
        held = record.read_text()
        for change in (lambda rule: rule["defaults"].update(build="b13368"), lambda rule: rule["defaults"].update(record_sha256="0" * 64), lambda rule: rule.update(step="S3"), lambda rule: rule["origins"].update(min_p="off"), lambda rule: rule.pop("defaults")):
            spoiled, count = json.loads(held), len(self.asked)
            change(spoiled["setup"]["settings_rule"])
            record.write_text(json.dumps(spoiled))
            outcome = self.once(FakeHub(self.job), machine=ANY_MODEL)
            self.assertEqual((outcome["status"], outcome["reason"], len(self.asked)), ("failed", "the folder of this job holds a run with another setup", count))
        record.write_text(held)
        with contextlib.suppress(FileNotFoundError):
            (self.folder / "failed.json").unlink()
        self.assertEqual(self.once(FakeHub(self.job), machine=ANY_MODEL)["status"], "completed")
        self.assertEqual([component for component, *_ in self.asked].count("gpqa_diamond"), 1)


class Grouping(Ran):
    """Where the settings of two runs are from is a part of what makes them one setup, also where every number is the same."""

    def test_another_origin_or_another_record_is_another_setup(self):
        self.done(self.job)
        one = json.loads((self.folder / "index" / "index-run.json").read_text())["setup"]
        self.assertTrue(batches.same_run_setup(one, copy.deepcopy(one)))
        for change in (lambda rule: rule["defaults"].update(build="b13368"), lambda rule: rule["defaults"].update(record_sha256="0" * 64), lambda rule: (rule.update(step="S3", outcome="file_header"), rule.pop("defaults")),
                       lambda rule: rule["origins"].update(min_p="file_header")):
            other = copy.deepcopy(one)
            change(other["settings_rule"])
            self.assertFalse(batches.same_run_setup(one, other))
            self.assertEqual(batches.run_wide_apart(*map(batches.recorded_setup, (one, other))), ["settings from"])
            self.assertEqual(batches.other_setup(one, other), ["settings from another place"])

    def test_runs_of_any_other_index_have_nothing_of_it(self):
        self.assertIsNone(batches.recorded_setup({"model": {"label": "x", "sampler": {"settings": {}}}, "protocol": "reference_v1"})["settings from"])

    def test_two_such_runs_are_not_pooled_across_a_record(self):
        places = []
        for number in (1, 2):
            self.done(self.job)
            places.append(self.work / ("run-%d" % number))
            (self.folder / "index").rename(places[-1])
        held = json.loads((places[1] / "index-run.json").read_text())
        held["setup"]["settings_rule"]["defaults"]["record_sha256"] = "0" * 64
        (places[1] / "index-run.json").write_text(json.dumps(held))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            index.main(["pool", *map(str, places)])
        self.assertIn("no two are of one setup", out.getvalue())
        self.assertRegex(out.getvalue(), re.compile("settings from"))


if __name__ == "__main__":
    unittest.main()
