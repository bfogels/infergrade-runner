"""capability-index-v0.2.1: v0.2 for model files where InferGrade could not establish the maker's sampler settings from the available records.

What can go wrong with it: v0.2 changes with it; it differs from v0.2 in more than the one rule that was decided; a file with its maker's settings, or one that Runner lists, is asked
under it; a run says settings that are not those of its file's header; or a run of it is taken for one of v0.2. No model, server or harness runs here.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
import struct
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import test_capability_index_job as worker  # its stand-in machine, worker and Hub
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401
from test_capability_index_job import FakeHub, JOB, index, index_job
from test_capability_index_v02 import differing
import make_capability_index_draft as script
from infergrade import capability_index_batches as batches, capability_index_definition as definition, capability_index_file_settings as file_settings, experimental_jobs as jobs, gguf, public_harness as lane, settings_rule

V02, V021 = "capability-index-v0.2", "capability-index-v0.2.1"
FILE = definition.FOLDER / (V021 + ".json")
SHA256 = "81a698e32ff3918ed5506683d40d66c60e3b7b9d08d464b2a7f0c45fab311bd6"
ANY_MODEL = index_job.Machine(model_fetch=True)
HEADER = {"general.sampling.temp": 0.7, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}
SETTINGS = {"temperature": 0.7, "top_p": 0.95, "top_k": 20}
FULL = {**SETTINGS, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
ORIGINS = {"temperature": "file_header", "top_p": "file_header", "top_k": "file_header", **dict.fromkeys(("min_p", "repeat_penalty", "presence_penalty", "frequency_penalty"), "off")}
PAGE = "https://huggingface.co/example-org/example-model/blob/%s/chat_template.jinja" % ("0123456789" * 4)
REASONING = {"asked": "xhigh", "levels": ["low", "high", "xhigh"], "source": PAGE}


def text(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def a_gguf(sampling, before=(), twice=False):
    """The front of a GGUF file as llama.cpp writes one: 32-bit floats, 32-bit whole numbers, and a long list of texts before the settings."""
    def value(one):
        return struct.pack("<I", 8) + text(one) if isinstance(one, str) else struct.pack("<If", 6, one) if isinstance(one, float) else struct.pack("<Ii", 5, one)
    words = ["token %d" % number for number in range(300)]
    keys = [text("general.architecture") + value("llama"), text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(words)) + b"".join(map(text, words)),
            text("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 200000) + b"\0" * 800000, *before, *(text(name) + value(one) for name, one in sampling.items())]
    keys += keys[-1:] if twice else []
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(keys)) + b"".join(keys) + b"weights" * 10


class TheFile(unittest.TestCase):
    def setUp(self):
        self.new, self.old = (json.loads((definition.FOLDER / (name + ".json")).read_text(encoding="utf-8")) for name in (V021, V02))

    def test_v0_2_is_the_file_that_it_was(self):
        for name, digest in ((V02, "0202b2b9dcad3517eebe702f6b8a3bbc1003e7fbc35a003216b3f90ddf96fed5"), (V021, SHA256)):
            path = definition.FOLDER / (name + ".json")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertEqual((path.parent / (path.name + ".sha256")).read_text(encoding="utf-8").split(), [digest, path.name])

    def test_it_is_v0_2_but_for_the_one_added_rule(self):
        self.assertEqual(differing(self.old, self.new), {"/index", "/name", "/what_it_answers", "/based_on", "/settings_without_a_maker"})
        self.assertEqual(self.new["based_on"], {"index": V02, "sha256": hashlib.sha256((definition.FOLDER / (V02 + ".json")).read_bytes()).hexdigest()})
        before = (definition.FOLDER / (V02 + ".json")).read_bytes()
        made = script.without_a_maker(json.loads(before), hashlib.sha256(before).hexdigest())
        self.assertEqual((json.dumps(made, indent=1, ensure_ascii=False) + "\n").encode("utf-8"), FILE.read_bytes())
        # And by its lines: nothing of v0.2 is in another order or written in another way.
        lines = [line for line in FILE.read_text(encoding="utf-8").split("\n")]
        gone = [line for line in before.decode("utf-8").split("\n") if line not in lines]
        self.assertEqual([line.split(":")[0].strip() for line in gone], ['"index"', '"name"', '"what_it_answers"'])

    def test_its_rule_has_the_names_of_the_settings_rule(self):
        said = self.new["settings_without_a_maker"]
        self.assertEqual(said["rule"], settings_rule.RULE)
        self.assertEqual({step: one["outcome"] for step, one in said["steps"].items()}, {step: settings_rule.SAMPLER[step] for step in ("S3", "S4")})
        self.assertEqual([one["mark"] for one in said["steps"].values()], ["file_settings", "default_settings"])
        self.assertLessEqual({one["mark"] for one in said["steps"].values()}, set(settings_rule.MARKS))
        self.assertEqual((settings_rule.INDEX_MAKERS, settings_rule.INDEX_OTHER), (V02, V021))

    def test_a_file_with_another_rule_is_refused(self):
        self.assertEqual(definition.problem_in(self.new, V021), "")
        for change in (lambda one: one["settings_without_a_maker"].update(rule="v2"), lambda one: one["settings_without_a_maker"]["steps"].pop("S4"), lambda one: one.pop("based_on"),
                       lambda one: one["settings_without_a_maker"]["steps"]["S3"].update(mark="reference"), lambda one: one["based_on"].update(sha256="0" * 63)):
            broken = copy.deepcopy(self.new)
            change(broken)
            self.assertIn("settings_without_a_maker", definition.problem_in(broken, V021))

    def test_v0_2_stays_the_index_and_this_one_stands_beside_it(self):
        self.assertEqual((definition.CURRENT, index.INDEX, definition.frozen()), (V02, V02, (V02, V021)))
        self.assertEqual([definition.without_a_maker(definition.load(name)) for name in definition.offered()], [name == V021 for name in definition.offered()])


class TheHeader(unittest.TestCase):
    def read(self, content):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.gguf"
            path.write_bytes(content)
            return gguf.read_gguf_sampling(str(path))

    def test_it_is_read_past_the_long_lists_of_a_tokenizer(self):
        found = self.read(a_gguf({**HEADER, "general.sampling.min_p": 0.05}))
        self.assertEqual({name: round(value, 3) for name, value in found.items()}, {**HEADER, "general.sampling.min_p": 0.05})
        self.assertIsNone(self.read(a_gguf({})))

    def test_a_front_that_does_not_read_is_never_one_that_says_nothing(self):
        whole = a_gguf(HEADER)
        for content in (b"", b"GGUF", b"not a model", whole[:400], whole[:len(whole) - 75], a_gguf(HEADER, twice=True), b"GGUF" + struct.pack("<IQQ", 9, 0, 0), b"GGUF" + struct.pack("<IQQ", 3, 0, 10**9)):
            with self.assertRaises(ValueError):
                self.read(content)


class Ran(worker.RealRunHere):
    def setUp(self):
        super().setUp()
        self.words, main = [], index.main
        self.holds(HEADER)

        def kept(words):
            self.words.append(list(words))
            return main(words)
        for target, name, value in ((index, "main", kept), (lane, "run", worker.with_the_lanes_record(lane.run)), (index, "model_file", self.a_file), (index_job, "_free_bytes", lambda folder: 10**12)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def a_file(self, model, files, say):
        self.fetched.append(model["label"])
        return str(self.model), model["sha256"]

    def holds(self, sampling, **more):
        """The model file from now on, and a job for it."""
        self.model.write_bytes(a_gguf(sampling, **more))
        self.job = self.job_for()

    def job_for(self, index_name=V021, **more):
        link = self.linked(content=self.model.read_bytes())
        return self.by_model(link, index_name, **{"index_sha256": definition.load(index_name)["sha256"], "sampler": {"settings": dict(FULL), "source": link["url"].replace("/resolve/", "/blob/")}, **more})

    def done(self, job, ends="completed", machine=ANY_MODEL):
        worker.shutil.rmtree(self.work / "state", ignore_errors=True)
        for held in (self.asked, self.words, self.fetched):
            held.clear()
        hub, sent = FakeHub(copy.deepcopy(job)), []
        act = hub.act
        hub.act = lambda action, claim, payload: (sent.append(payload) if action == "result" else None, act(action, claim, payload))[1]
        outcome = self.once(hub, machine=machine)
        self.assertEqual(outcome["status"], ends, (outcome, self.said[-5:]))
        return outcome, sent[0]["report"] if sent else None


class AJob(Ran):
    def refused(self, job, why):
        with self.assertRaises(jobs.JobError) as error:
            jobs.validate_job(copy.deepcopy(job))
        self.assertIn(why, str(error.exception))

    def test_it_names_the_version_the_file_and_the_files_own_header(self):
        self.assertEqual(jobs.validate_job(copy.deepcopy(self.job)), self.job)
        self.refused({name: value for name, value in self.job.items() if name != "index_sha256"}, "must name its version by index_sha256")
        self.refused({**{name: value for name, value in self.job.items() if name != "model"}, "setup": "small-q4"}, "must name its model file by its link")
        one = index.MODELS["lfm3-1.7b"]
        self.refused({**self.job, "model": {"builtin": "lfm3-1.7b", "sha256": one["sha256"]}, "sampler": one["sampler"]}, "must name its model file by its link")
        source = self.job["sampler"]["source"]
        for other in (source.rsplit("/", 1)[0] + "/generation_config.json", source.replace("example-org", "another-org"), source.replace("0123456789abcdef", "f123456789abcdef", 1), source.replace(".gguf", "-2.gguf")):
            self.refused({**self.job, "sampler": {**self.job["sampler"], "source": other}}, "quotes its sampler from the header of its own model file")

    def test_a_job_for_v0_2_is_held_to_none_of_it(self):
        self.assertEqual(jobs.validate_job(copy.deepcopy(self.job_for(V02))), self.job_for(V02))
        self.assertEqual(jobs.validate_job({**JOB, "index": V02}), {**JOB, "index": V02})

    def test_the_two_fields_that_change_or_name_how_it_is_asked_are_the_same_as_under_v0_2(self):
        for more in ({"reasoning": REASONING}, {"settings": {"reply_limit": 4096}, "slots": 2}, {"settings": {"reply_limit": 4096}, "slots": 2, "reasoning": REASONING}):
            for name in (V02, V021):
                job = self.job_for(name, **more)
                self.assertEqual(jobs.validate_job(copy.deepcopy(job)), job)
        for name in (V02, V021):
            self.refused(self.job_for(name, reasoning={**REASONING, "asked": "low"}), "the highest of reasoning.levels")


class AnOffer(Ran):
    def offer(self, machine):
        hub = FakeHub(dict(JOB, setup="nobody"))
        self.once(hub, machine=machine)
        return hub.offer["capability_index"]

    def test_it_is_offered_only_where_a_job_can_name_a_model(self):
        with mock.patch.object(definition, "frozen", lambda: (V02,)):  # what a worker said before there was v0.2.1
            before = {machine: json.dumps(self.offer(machine)) for machine in (index_job.Machine(), ANY_MODEL)}
        self.assertEqual(json.dumps(self.offer(index_job.Machine())), before[index_job.Machine()])
        said = self.offer(ANY_MODEL)
        self.assertEqual(said["definitions"][V021], {**said["definitions"][V02], "sha256": SHA256, "default": False})
        self.assertEqual(said["indexes"][V021], said["indexes"][V02])
        self.assertEqual(said["options"]["job_reasoning_asks"][V021], said["options"]["job_reasoning_asks"][V02])
        self.assertEqual(said["options"]["settings"][V021], {"reply_limit": said["options"]["settings"][V02]["reply_limit"]})  # thinking can be turned off for listed files alone, and none is asked here
        for place in (said["definitions"], said["indexes"], said["options"]["job_reasoning_asks"], said["options"]["settings"]):
            del place[V021]
        del said["options"]["default_settings"]  # of v0.2.1 alone
        self.assertEqual(json.dumps(said), before[ANY_MODEL])  # and of v0.2 to the last byte what it said

    def test_not_where_its_definition_is_not_there(self):
        load = lane._load

        def without(path):
            if Path(path).name == FILE.name:
                raise OSError("not there")
            return load(path)
        with mock.patch.object(lane, "_load", without):
            said = self.offer(ANY_MODEL)
        self.assertEqual((list(said["definitions"]), list(said["indexes"])), ([V02], [V02]))


class ARun(Ran):
    def test_a_file_is_asked_with_its_headers_settings_and_the_report_says_where_each_is_from(self):
        _, report = self.done(self.job)
        setup = report["setup"]
        self.assertEqual((setup["definition"], report["index"]["index"], report["index"]["definition_sha256"]), ({"index": V021, "sha256": SHA256}, V021, SHA256))
        self.assertEqual(setup["settings_rule"], {"rule": "v1", "step": "S3", "outcome": "file_header", "origins": ORIGINS, "marks": ["file_settings", "template_default_thinking"]})
        self.assertEqual(set(setup["settings_rule"]["origins"]), set(lane.SAMPLER_RANGES))
        self.assertEqual(setup["model"]["sampler"], self.job["sampler"])
        self.assertEqual({name: setup["model"]["sampler_sent"][name] for name in FULL}, FULL)
        self.assertEqual([one["name"] for one in setup["overrides"]], ["sampler"])  # as for every file that Runner does not list
        for request in self.asked:
            self.assertEqual(request[2]["sampler"]["settings"], FULL)
        for name in ("index-report.txt", "index-report.html"):
            text = (self.folder / "index" / name).read_text(encoding="utf-8").replace("&#x27;", "'").replace("&#39;", "'")
            self.assertIn("the file's own header names them, and InferGrade could not establish its maker's", text)
            self.assertIn("the sampler, quoted from the file's own header (", text)
            self.assertNotIn("quoted from the model's card", text)
        said = "\n".join(map(str, self.said))
        self.assertIn("The sampler is quoted from the file's own header. This run will not count as a reference run.", said)
        self.assertNotIn("the model's card", said)

    def test_with_a_level_it_has_the_one_mark(self):
        _, report = self.done(self.job_for(reasoning=REASONING))
        self.assertEqual((report["setup"]["settings_rule"]["marks"], report["setup"]["reasoning"]["level"]), (["file_settings"], "xhigh"))

    def test_with_one_changed_setting(self):
        _, report = self.done(self.job_for(settings={"reply_limit": 4096}, slots=2))
        self.assertEqual((set(report["setup"]["reply_limits"].values()), report["setup"]["settings_rule"]["step"]), ({4096}, "S3"))
        outcome, _ = self.done(self.job_for(settings={"thinking": "off"}, slots=2), "failed")
        self.assertEqual((outcome["reason"], self.fetched), ("this Runner does not know that thinking can be turned off for this model file", []))

    def test_a_setting_is_taken_for_the_headers_only_where_the_header_has_it(self):
        differs = "the model file's own header does not name the settings that the job quotes"
        for header, why in (({**HEADER, "general.sampling.top_k": 40}, differs), ({"general.sampling.temp": 0.7, "general.sampling.top_p": 0.95}, differs), ({**HEADER, "general.sampling.min_p": 0.05}, differs),
                            ({}, "the model file's own header names no settings"), ({"general.sampling.top_k": 20}, "the model file's own header names no settings"),
                            ({**HEADER, "general.sampling.temp": 9.0}, "the model file's own header names a setting that cannot be used")):
            with self.subTest(header):
                self.holds(header)
                outcome, _ = self.done(self.job, "failed")
                self.assertEqual((outcome["reason"], self.asked, (self.folder / "index" / "index-run.json").exists()), (why, [], False))
        self.holds(HEADER, twice=True)
        self.assertEqual(self.done(self.job, "failed")[0]["reason"], "the model file's own header cannot be read")

    def test_a_listed_file_is_never_asked_under_it(self):
        one = index.MODELS["lfm3-1.7b"]
        with mock.patch.dict(index.MODELS, {"lfm3-1.7b": {**one, "sha256": self.job["model"]["sha256"]}}):
            outcome, _ = self.done(self.job, "failed")
        self.assertEqual((outcome["reason"], self.fetched, self.words), ("this Runner lists the job's model file with its maker's settings, which are asked under %s and not under %s" % (V02, V021), [], []))

    def test_nobody_asks_under_it_by_hand(self):
        source = self.job["sampler"]["source"]
        for words in (["--model", str(self.model), "--sampler", "temperature=0.7,top_p=0.95,top_k=20", "--sampler-source", source], ["--model", "lfm3-1.7b"]):
            for command in ("plan", "run"):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    code = index.main([command, *words, "--index", V021, "--output", str(self.work / "by-hand")])
                self.assertEqual((code, "is asked as a Hub job names it" in out.getvalue()), (2, True), out.getvalue())
        self.assertEqual(self.asked, [])

    def test_a_job_goes_on_in_its_folder_and_a_report_can_be_made_again(self):
        self.ends = lambda component: "interrupted" if component == "mmlu_pro" else "finished"
        self.done(self.job, "interrupted")
        hub, self.ends = FakeHub(self.job), lambda component: "finished"
        self.assertEqual(self.once(hub, machine=ANY_MODEL)["status"], "completed")
        self.assertEqual([component for component, *_ in self.asked].count("gpqa_diamond"), 1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(index.main(["report", "--output", str(self.folder / "index")]), 0)
        again = json.loads((self.folder / "index" / "index-report.json").read_text())
        self.assertEqual((again["index"]["index"], again["setup"]["settings_rule"]["step"]), (V021, "S3"))

    def test_what_is_recorded_leaves_the_machine_whatever_its_user_is_called(self):
        _, report = self.done(self.job)
        for name in ("off", "file", "header", "template", "S3", "v1", "settings"):
            self.assertEqual(index_job.without_local_folders(report, [], (name,))["setup"]["settings_rule"], report["setup"]["settings_rule"], name)


class OnlyTheWorker(Ran):
    """That a job chose these settings is known from the worker that runs the job, and from nothing that a file or a command line can say."""

    def by_hand(self, command, model, *more, output="by-hand"):
        """(exit code, what was said) of a command that a person types."""
        out, self.servers = io.StringIO(), []
        place = self.work / output
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), mock.patch.object(index, "server_files", side_effect=lambda *_: self.servers.append(1)), mock.patch.object(index, "prepare", side_effect=lambda *_, **__: self.servers.append(1) or {}):
            code = index.main([command, "--model", str(model), "--index", V021, "--tier-name", "standard", "--output", str(place), *more])
        return code, out.getvalue()

    def refused(self, model, *more):
        self.fetched.clear()
        self.asked.clear()
        for command in ("plan", "run"):
            with self.subTest(command=command, more=more):
                code, said = self.by_hand(command, model, *more)
                self.assertEqual((code, "is asked as a Hub job names it" in said, self.fetched, self.servers, self.asked), (2, True, [], [], []), said)
                self.assertFalse((self.work / "by-hand").exists())

    def test_a_model_file_that_somebody_wrote_is_refused_whatever_it_says_of_itself(self):
        one, path = self.job["model"], self.work / "manual.json"
        plain = {"label": one["label"], "url": one["url"], "sha256": one["sha256"], "bytes": one["size_bytes"], "sampler": self.job["sampler"]}
        for more in ({}, {"settings_from": {"rule": "v1", "step": "S3"}}, {"settings_rule": {"rule": "v1", "step": "S3"}}, {"job": True, "asked_by_a_job": True}):
            path.write_text(json.dumps({**plain, **more}))
            self.refused(path)

    def test_the_workers_own_model_file_is_refused_by_hand(self):
        for job, flags in ((self.job, ()), (self.job_for(reasoning=REASONING), ("--thinking-levels", "low,high,xhigh", "--thinking-source", PAGE))):
            self.done(job)
            written, copy_ = self.folder / "index-model.json", self.work / "copied.json"
            copy_.write_bytes(written.read_bytes())
            held = (self.folder / "index" / "index-run.json").read_bytes()
            for path in (copy_, written):
                self.refused(path, *flags)
            # Nor in the folder of the job itself, where its run is.
            code, said = self.by_hand("run", written, *flags, output=str(self.folder / "index"))
            self.assertEqual((code, self.servers, (self.folder / "index" / "index-run.json").read_bytes()), (2, [], held), said)

    def test_the_scope_ends_with_the_job_however_that_ends(self):
        written = self.work / "manual.json"
        main = index.main
        for ending in (None, KeyboardInterrupt(), SystemExit(2), RuntimeError("a fault")):
            def ends(words, ending=ending):
                self.assertIsNotNone(index._JOB.get())
                code = main(words)
                if ending is not None:
                    raise ending
                return code
            self.ends = lambda component: "finished"
            with mock.patch.object(index, "main", ends):
                self.done(self.job, "completed" if ending is None else "interrupted" if isinstance(ending, KeyboardInterrupt) else "failed")
            self.assertIsNone(index._JOB.get())
            written.write_bytes((self.folder / "index-model.json").read_bytes())
            self.refused(written)

    def test_inside_it_only_the_jobs_own_model_and_sampler_are_taken(self):
        self.done(self.job)
        held = json.loads((self.folder / "index-model.json").read_text())
        path = self.work / "other.json"
        with index.working_by(V021), index.for_a_job(held):
            for change in ({"sha256": "0" * 64}, {"sampler": {**held["sampler"], "settings": {**held["sampler"]["settings"], "top_k": 40}}}, {"url": held["url"].replace("Example", "Other")}):
                path.write_text(json.dumps({**held, **change}))
                with self.assertRaisesRegex(index.IndexError_, "is asked as a Hub job names it"):
                    index.model_of(index.argparse.Namespace(model=str(path), sampler=None, sampler_source=None, label=None))
            path.write_text(json.dumps(held))
            self.assertEqual(index.model_of(index.argparse.Namespace(model=str(path), sampler=None, sampler_source=None, label=None))["sha256"], held["sha256"])

    def test_a_job_for_v0_2_opens_no_scope(self):
        seen, main = [], index.main
        with mock.patch.object(index, "main", lambda words: seen.append(index._JOB.get()) or main(words)):
            self.done(self.job_for(V02))
        self.assertEqual(seen, [None])


class AModelInSeveralFiles(unittest.TestCase):
    def test_its_first_file_has_the_header_and_is_what_the_sampler_is_quoted_from(self):
        url = "https://huggingface.co/example-org/example-model-GGUF/resolve/%s/Q8/Example-0000%%d-of-00002.gguf" % ("a1" * 20)
        source = (url % 1).replace("/resolve/", "/blob/")
        model = {"label": "example", "split_manifest": {"parts": [{"url": url % 1, "sha256": "1" * 64, "size_bytes": 5}, {"url": url % 2, "sha256": "2" * 64, "size_bytes": 5}]},
                 "sampler": {"settings": dict(FULL), "source": source}}
        self.assertTrue(file_settings.cited_from_itself(model, model["sampler"]))
        self.assertFalse(file_settings.cited_from_itself(model, {**model["sampler"], "source": source.replace("00001-of", "00002-of")}))
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.gguf"
            first.write_bytes(a_gguf(HEADER))
            self.assertEqual(file_settings.of_run(model, first, "1" * 64, {**lane.NEUTRAL, **FULL}), {"rule": "v1", "step": "S3", "outcome": "file_header", "origins": ORIGINS, "marks": ["file_settings"]})
            with self.assertRaisesRegex(file_settings.NotItsSettings, "does not name the settings"):  # what is sent is looked at too, not only what is quoted
                file_settings.of_run(model, first, "1" * 64, {**lane.NEUTRAL, **FULL, "top_k": 0})


class Apart(Ran):
    """One file, tier, batch and sampler, asked under each of the two versions."""

    def setUp(self):
        super().setUp()
        self.places = []
        for name in (V02, V021):
            self.done(self.job_for(name))
            place = self.work / ("under-%s" % name.rsplit("-", 1)[1])
            (self.folder / "index").rename(place)
            self.places.append(place)
        self.setups = [json.loads((place / "index-run.json").read_text())["setup"] for place in self.places]

    def told(self, command, *more):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = index.main([command, *map(str, self.places), "--json", str(self.work / "said.json"), *more])
        return code, out.getvalue(), json.loads((self.work / "said.json").read_text()) if (self.work / "said.json").is_file() else None

    def test_a_run_of_v0_2_has_nothing_new(self):
        self.assertNotIn("settings_rule", self.setups[0])
        self.assertNotIn("settings_from", json.dumps(self.setups))

    def test_they_are_two_setups_that_differ_in_the_definition(self):
        self.assertEqual(self.setups[0]["model"]["sampler"], self.setups[1]["model"]["sampler"])
        self.assertFalse(batches.same_run_setup(*self.setups))
        self.assertEqual(batches.run_wide_apart(*map(batches.recorded_setup, self.setups)), ["definition", "settings from"])

    def test_they_are_never_pooled(self):
        for name in (V02, V021):
            code, said, found = self.told("pool", "--index", name)
            self.assertNotEqual(code, 0, said)
            self.assertIn("no two are of one setup", said)
            self.assertLess(len(found["pooled_runs"]), 2, said)
            self.assertEqual([[words.split(" (")[0] for words in one["differs_in"]] for one in found["separated"]], [["definition", "settings from"]] * 4)

    def test_they_are_never_set_against_each_other(self):
        code, said, found = self.told("compare")
        self.assertEqual(code, 0, said)
        self.assertEqual(found["components_used"], [])
        self.assertIn("one was asked under v0.2 and the other under v0.2.1", said)
        self.assertEqual({note["done"] for note in found["notes"] if note["what"] == "settings_rule"}, {"left_out"})

    def test_a_run_of_the_one_is_worth_nothing_under_the_other(self):
        for place, to in zip(self.places, (V021, V02)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = index.main(["migrate", str(place), "--to", to])
            self.assertEqual((code, "is worth nothing under" in out.getvalue()), (2, True), out.getvalue())


if __name__ == "__main__":
    unittest.main()
