"""A capability-index job that says how the reference run asks its file to think: `reasoning`, for a model file that Runner does not list.

The index run is the real one under the released index, with the lane, the downloads and the machine replaced as in
test_capability_index_job.py. No model, no Hub and no network.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest import mock

import test_capability_index_job as worker  # its stand-in machine, worker and Hub
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401
from test_capability_index_job import EXAMPLES, OFFER, FakeHub, JOB, index, index_job
from infergrade import capability_index_definition as definition, experimental_jobs as jobs, settings_rule
from infergrade import public_harness as lane

CURRENT = definition.V02
VERSION = definition.load(CURRENT)["sha256"]
ONCE = ("gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench")  # what the first tier asks
ANY_MODEL = index_job.Machine(model_fetch=True)
PAGE = "https://huggingface.co/example-org/example-model/blob/%s/chat_template.jinja" % ("0123456789" * 4)
LEVEL = {"asked": "xhigh", "levels": ["low", "high", "xhigh"], "source": PAGE}
SWITCH = {"asked": "on", "levels": [], "source": PAGE}
WITH_LEVELS, WITH_A_SWITCH = "spark-x2.6-4b", "lfm3-1.7b"
CHANGED, ANOTHER = "the run was not asked to reason as the job says", "the folder of this job holds a run with another setup"
BOTH_FILES, SPOILED = ("run.json", "report.json"), 9  # of a benchmark's folder, and how many ways `spoiled` has
NO_RECORD = "the folder of this job holds answers without the record of how they were asked"


def of_the_list(name):
    """What Runner's own entry of a file says, as a job would."""
    held = index.asked_to_think(index.load_model(name), None)["thinking"]
    return {"asked": held["level"], "levels": held["levels"], "source": held["source"]}


def by_name(name, **more):
    one = index.MODELS[name]
    return {**{key: value for key, value in JOB.items() if key != "setup"}, "index": CURRENT, "index_sha256": VERSION, "model": {"builtin": name, "sha256": one["sha256"]}, "sampler": one["sampler"], **more}


class Reasoning(worker.RealRunHere):
    def setUp(self):
        super().setUp()
        self.job = self.by_model(self.linked(), CURRENT, index_sha256=VERSION)  # a file that Runner does not list
        self.words, self.requests, main, asks = [], [], index.main, lane.run

        def kept(words):
            self.words.append(list(words))
            return main(words)

        self.without_a_record = asks  # the stand-in that the digests of `ORDINARY` were taken with
        with_a_record = worker.with_the_lanes_record(asks)

        def remembered(request, folder, cache, **more):
            report = with_a_record(request, folder, cache, **more)
            self.requests.append(self.asked[-1])
            return report
        for target, name, value in ((index, "main", kept), (lane, "run", remembered), (index, "model_file", lambda model, files, say: (str(self.model), model["sha256"])),
                                    (index_job, "_free_bytes", lambda folder: 10**12)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def done(self, job, ends="completed", machine=ANY_MODEL):
        """(how the job ended, the report that was sent)"""
        hub, sent = FakeHub(copy.deepcopy(job)), []
        act = hub.act
        hub.act = lambda action, claim, payload: (sent.append(payload) if action == "result" else None, act(action, claim, payload))[1]
        outcome = self.once(hub, machine=machine)
        self.assertEqual(outcome["status"], ends, (outcome, self.said[-3:]))
        return outcome, sent[0]["report"] if sent else None

    def begun(self, job):
        """This job's folder after its second benchmark was interrupted."""
        self.ends = lambda component: "interrupted" if component == "mmlu_pro" else "finished"
        self.done(job, "interrupted")
        self.ends = lambda component: "finished"
        self.asked.clear()

    def again(self):
        worker.shutil.rmtree(self.work / "state", ignore_errors=True)
        self.asked.clear()
        self.words.clear()
        self.fetched.clear()
        self.requests.clear()

    def refused(self, job, why):
        with self.assertRaises(jobs.JobError) as error:
            jobs.validate_job(copy.deepcopy(job))
        self.assertIn(why, str(error.exception))

    def refused_here(self, job, why, machine=ANY_MODEL):
        self.again()
        outcome, _ = self.done(job, "failed", machine)
        self.assertEqual((outcome["reason"], self.words, self.fetched, self.asked), (why, [], [], []))

    def offer(self, machine=ANY_MODEL):
        hub = FakeHub(dict(JOB, setup="nobody"))
        self.once(hub, machine=machine)
        return hub.offer["capability_index"]["options"]

    # 1. The offer -----------------------------------------------------------------------------------

    def test_a_claim_says_that_it_takes_the_instruction_and_in_which_words(self):
        said = self.offer()
        self.assertIs(said["job_reasoning"], True)  # the Hub counts an option only where it is exactly true
        self.assertEqual(said["job_reasoning_asks"], {name: {"switch": ["on"], "levels": ["minimal", "low", "medium", "high", "xhigh", "max"]} for name in (CURRENT, definition.V021)})
        self.assertEqual(index_job.LEVELS, settings_rule.LEVELS)

    def test_a_worker_that_cannot_honour_it_says_nothing_of_it(self):
        self.assertFalse({"job_reasoning", "job_reasoning_asks"} & set(self.offer(index_job.Machine())))  # it fetches no model that a job names
        silent = {key: value for key, value in index.DEFINITION.items() if key != "reasoning"}
        with mock.patch.object(index_job, "_definition", return_value=silent):  # no index here says how a model is asked to think
            self.assertFalse({"job_reasoning", "job_reasoning_asks"} & set(self.offer()))

    def test_a_draft_that_says_nothing_of_thinking_is_not_in_the_claims_words(self):
        self.assertEqual(list(self.offer(ANY_MODEL._replace(drafts=tuple(definition.DRAFTS)))["job_reasoning_asks"]), [CURRENT, definition.V021])

    # 2. The job -------------------------------------------------------------------------------------

    def test_a_job_carries_a_level_or_the_switch_with_the_page_that_says_so(self):
        for good in (LEVEL, SWITCH, {**LEVEL, "asked": "max", "levels": list(settings_rule.LEVELS)}):
            job = dict(self.job, reasoning=good)
            self.assertEqual(jobs.validate_job(copy.deepcopy(job)), job)
        self.assertTrue(jobs.asked_for(dict(self.job, reasoning=LEVEL)).startswith(": capability-index, tier Standard, reasoning xhigh, model "), jobs.asked_for(dict(self.job, reasoning=LEVEL)))

    def test_everything_else_in_it_is_refused_with_its_reason(self):
        fields, both, known = "reasoning must have exactly asked, levels and source", "either on, for the switch, or a level, and never both", "allows only: minimal, low, medium, high, xhigh, max"
        page, highest = "reasoning.source must be a Hugging Face file link at a fixed revision", "reasoning.asked must be the highest of reasoning.levels"
        for wrong, why in (({}, fields), ({"asked": "on"}, fields), ({**LEVEL, "enable_thinking": True}, fields), ({**LEVEL, "worker_must_send": "reasoning_effort"}, fields), ({**LEVEL, "asked": True}, fields),
                           ({**LEVEL, "levels": "low,xhigh"}, fields), ({**LEVEL, "levels": None}, fields), ({**LEVEL, "source": None}, fields), ({**LEVEL, "asked": "on"}, both),
                           ({**LEVEL, "asked": "off"}, "reasoning.asked must be on or one of"), ({**SWITCH, "asked": "off"}, "reasoning.asked must be on or one of"),
                           ({**SWITCH, "asked": "template_default"}, "reasoning.asked must be on or one of"), ({**SWITCH, "asked": "highest"}, "reasoning.asked must be on or one of"),
                           ({**LEVEL, "asked": "high"}, highest), ({**LEVEL, "asked": "max"}, highest), ({**SWITCH, "asked": "high"}, highest),
                           ({**LEVEL, "levels": ["low", "turbo", "xhigh"]}, known), ({**LEVEL, "levels": ["high", "low", "xhigh"]}, known), ({**LEVEL, "levels": ["low", "low", "xhigh"]}, known),
                           ({**LEVEL, "levels": [["low"], "xhigh"]}, known), ({**LEVEL, "levels": [1, "xhigh"]}, known),
                           ({**LEVEL, "source": PAGE.replace("0123456789" * 4, "main")}, page), ({**LEVEL, "source": "https://example.org/card"}, page), ({**LEVEL, "source": PAGE + "x" * 300}, page),
                           (None, "job.reasoning has the wrong kind of value"), ("xhigh", "job.reasoning has the wrong kind of value"), ([LEVEL], "job.reasoning has the wrong kind of value")):
            with self.subTest(wrong):
                self.refused(dict(self.job, reasoning=wrong), why)
        self.refused(dict(self.job, reasoning_effort="xhigh"), "job does not have exactly the allowed fields")

    def test_it_is_bound_to_one_file_and_one_version_of_an_index_that_says_how_to_ask(self):
        self.refused({key: value for key, value in dict(self.job, reasoning=LEVEL).items() if key != "index_sha256"}, "must name the version of its index by index_sha256")
        by_digest = "a job with reasoning must name its model file by its SHA-256"
        self.refused(dict(JOB, index=CURRENT, index_sha256=VERSION, reasoning=LEVEL), by_digest)  # a setup of this machine
        self.refused(by_name(WITH_LEVELS, model={"builtin": WITH_LEVELS}, reasoning=of_the_list(WITH_LEVELS)), by_digest)
        for name in (definition.LAST_CANDIDATE, *definition.DRAFTS):
            self.refused(dict(self.job, index=name, tier=index_job.known_tiers(name)[0], reasoning=LEVEL), "does not say how a model is asked to think")
        self.refused_here(dict(self.job, index_sha256="0" * 64, reasoning=LEVEL), "this Runner's %s is another version than the job names" % CURRENT)

    def test_what_this_worker_did_not_offer_is_refused_before_anything_is_fetched(self):
        with self.assertRaisesRegex(lane.HarnessError, "so it fetches no model that a job names"):  # whatever a Hub hands to such a worker
            index_job.run(dict(self.job, reasoning=LEVEL), self.folder, self.setups, self.said.append, index_job.Machine())
        self.refused_here(dict(self.job, reasoning={**LEVEL, "levels": ["xhigh"]}), "the job names one level of reasoning alone, and no server can show that its model took it")

    def test_for_a_listed_file_the_list_wins(self):
        another = "this Runner lists the job's model file, and not with the reasoning that the job names"
        for name in (WITH_LEVELS, WITH_A_SWITCH):
            own, one = of_the_list(name), index.MODELS[name]
            linked = {"label": "some-name", "url": self.linked()["url"], "sha256": one["sha256"], "size_bytes": one["bytes"]}
            for wrong in ({**own, "source": PAGE}, SWITCH if own["levels"] else LEVEL, *([{**own, "levels": ["medium", "high"]}] if own["levels"] else [])):
                for model in (by_name(name)["model"], linked):  # by its name, and by another place and name of the very same file
                    with self.subTest(name=name, wrong=wrong, model=model):
                        self.refused_here(by_name(name, model=model, reasoning=wrong), another)
            self.again()
            _, said = self.done(by_name(name, reasoning=own))
            requests, words = [request for _, _, request in self.asked], self.words[-1]
            self.again()
            _, plain = self.done(by_name(name))
            self.assertEqual(([request for _, _, request in self.asked], self.words[-1]), (requests, words))  # the same run as without it
            self.assertEqual({key: value for key, value in said.items() if key != "written"}, {key: value for key, value in plain.items() if key != "written"})
            self.again()

    def test_a_listed_file_without_a_way_to_select_takes_no_instruction(self):
        source = index.MODELS[WITH_A_SWITCH]["reasoning"]["source"]
        plain = {key: value for key, value in index.MODELS[WITH_A_SWITCH].items() if key != "reasoning"}
        for entry in ({}, {"reasoning": {"switch": False, "levels": [], "source": source}}):
            with mock.patch.dict(index.MODELS, {WITH_A_SWITCH: {**plain, **entry}}):
                self.refused_here(by_name(WITH_A_SWITCH, reasoning={**SWITCH, "source": source}), "this Runner lists the job's model file, and not with the reasoning that the job names")

    def test_every_entry_of_the_list_that_selects_something_can_be_said_by_a_job(self):
        for name, one in index.MODELS.items():
            if (one.get("reasoning") or {}).get("switch"):
                job = by_name(name, reasoning=of_the_list(name))
                self.assertEqual(jobs.validate_job(copy.deepcopy(job)), job, name)
                index_job._reasoning_here(job, index, one)

    def test_a_job_that_carries_no_instruction_is_given_none(self):
        """Runner cannot know that one is missing: its report says that nothing was declared, and never a level or the switch."""
        _, report = self.done(self.job)
        said = report["setup"]["reasoning"]
        self.assertEqual((said["level"], said["levels"], said["source"], said["server"]), (index.TEMPLATES_OWN, None, None, []))
        self.assertFalse([word for word in self.words[-1] if word.startswith("--thinking")])
        self.assertFalse([request for _, _, request in self.asked if {lane.EFFORT, lane.LEVELS} & set(request["server"])])

    # 3. The run -------------------------------------------------------------------------------------

    def test_every_request_is_made_with_the_instruction(self):
        for said, words, server in ((LEVEL, "low,high,xhigh", {"reasoning_effort": "xhigh", "reasoning_levels": ["low", "high", "xhigh"]}), (SWITCH, "on", {})):
            for tier, asked in (("quick", ONCE), ("standard", (*ONCE, "tau2_retail"))):
                with self.subTest(said=said["asked"], tier=tier), mock.patch.object(index, "memory_gb", lambda: 64.0):  # with room for the second model of a conversation
                    self.again()
                    self.done(dict(self.job, tier=tier, reasoning=said))
                    self.assertEqual(self.words[-1][-6:], ["--thinking-levels", words, "--thinking-source", PAGE, "--index", CURRENT])
                    self.assertEqual({name for name, _, _ in self.asked}, set(asked))
                    for name, _, request in self.asked:
                        self.assertEqual({key: value for key, value in request["server"].items() if key in (lane.EFFORT, lane.LEVELS)}, server, name)
                        self.assertEqual(lane.generation_config(request)["extra_body"]["chat_template_kwargs"], {"enable_thinking": True}, name)
                        command = lane.server_command(request, 1)
                        self.assertEqual(command[command.index("--reasoning-effort"):][:2] if "--reasoning-effort" in command else [], ["--reasoning-effort", "xhigh"] if server else [], name)

    def test_it_is_the_run_that_a_person_gets_by_hand_with_the_same_levels(self):
        self.done(dict(self.job, slots=4, reasoning=LEVEL))
        by_the_job = [request for _, _, request in self.asked]
        self.asked.clear()
        words = [word for word in self.words[-1]]
        words[words.index("--output") + 1] = str(self.work / "by-hand")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(index.main(words), 0)
        self.assertEqual([request for _, _, request in self.asked], by_the_job)

    # 4. The report and what the run is --------------------------------------------------------------

    def test_the_report_says_the_instruction_and_its_page_where_it_says_them_for_any_file(self):
        for said, words in ((LEVEL, ["--reasoning-effort", "xhigh"]), (SWITCH, [])):
            self.again()
            _, report = self.done(dict(self.job, reasoning=said))
            self.assertEqual(report["setup"]["reasoning"], {"asked": "highest", "level": said["asked"], "levels": said["levels"], "source": PAGE, "server": words, "sent": {"enable_thinking": True}})
            self.assertEqual([one for one in report["setup"]["overrides"] if one["name"] != "sampler"], [{"name": "thinking_levels", "value": {"levels": said["levels"], "source": PAGE}}])
            self.assertEqual((report["setup"]["model"]["sha256"], report["setup"]["definition"]), (self.job["model"]["sha256"], {"index": CURRENT, "sha256": VERSION}))

    def test_a_stopped_run_goes_on_with_the_same_instruction(self):
        for said in (LEVEL, SWITCH):
            self.again()
            job = dict(self.job, reasoning=said)
            self.begun(job)
            _, report = self.done(job)
            self.assertEqual([name for name, _, _ in self.asked], [name for name in index.RUN_ORDER if name in ONCE and name != "gpqa_diamond"])
            self.assertEqual({request["server"].get(lane.EFFORT) for _, _, request in self.asked}, {"xhigh" if said["levels"] else None})
            self.assertEqual(report["setup"]["reasoning"]["level"], said["asked"])

    def test_no_run_goes_on_in_the_folder_of_a_run_with_another_instruction(self):
        ways = {"none": self.job, "level": dict(self.job, reasoning=LEVEL), "switch": dict(self.job, reasoning=SWITCH), "other levels": dict(self.job, reasoning={**LEVEL, "levels": ["low", "xhigh"]}),
                "another page": dict(self.job, reasoning={**LEVEL, "source": PAGE.replace("chat_template.jinja", "README.md")})}
        for first, job in ways.items():
            self.again()
            self.begun(job)
            for second, other in ways.items():
                if second != first:
                    with self.subTest(first=first, second=second):
                        self.assertEqual(self.done(other, "failed")[0]["reason"], "the Hub changed a job this Runner already started")
                        (self.folder / "failed.json").unlink()
                        with self.assertRaisesRegex(lane.HarnessError, "holds a run with another setup"):  # past the worker, which already refuses a job that changed
                            index_job.run(other, self.folder, self.setups, self.said.append, ANY_MODEL)
                        self.assertEqual(self.asked, [])

    def test_a_folder_whose_record_was_changed_is_not_gone_on_with(self):
        job = dict(self.job, reasoning=LEVEL)

        def setup(change):
            path = self.folder / "index" / "index-run.json"
            held = json.loads(path.read_text())
            change(held["setup"])
            path.write_text(json.dumps(held))

        def request(change):  # in both of the lane's files, which then agree with one another and not with the job
            self.rewritten(change, files=BOTH_FILES)
        for where, change in ((setup, lambda one: one["reasoning"].update(levels=["low", "xhigh"])), (setup, lambda one: one.update(overrides=[])), (setup, lambda one: one["model"].update(sha256="0" * 64)),
                              (setup, lambda one: one.pop("definition")), (setup, lambda one: one.pop("reasoning")),
                              (request, lambda one: one["server"].update(reasoning_effort="low")), (request, lambda one: one["server"].pop("reasoning_effort")),
                              (request, lambda one: one["server"].update(reasoning_levels=["low", "xhigh"])), (request, lambda one: one["generation"]["extra_body"].update(chat_template_kwargs={"enable_thinking": False}))):
            self.again()
            self.begun(job)
            where(change)
            count = len(self.words)
            self.assertEqual((self.done(job, "failed")[0]["reason"], self.asked, len(self.words)), (ANOTHER, [], count))

    def test_a_reclaim_says_the_same_and_a_runner_that_now_lists_the_file_otherwise_runs_nothing(self):
        job = dict(self.job, reasoning=LEVEL)
        self.begun(job)
        hub = FakeHub(job)
        hub.status, hub.claim_id = "claimed", "0" * 32
        (self.work / "state" / "claim.json").write_text(json.dumps({"claim_id": hub.claim_id, "devices": None}))  # as a worker that was killed leaves it
        listed = {"now-listed": {**index.MODELS[WITH_LEVELS], "sha256": job["model"]["sha256"], "bytes": job["model"]["size_bytes"]}}
        with mock.patch.dict(index.MODELS, listed):
            outcome = self.once(hub, machine=ANY_MODEL)
        self.assertIs(hub.offer["capability_index"]["options"]["job_reasoning"], True)
        self.assertEqual((outcome["status"], outcome["reason"], self.asked), ("failed", "this Runner lists the job's model file, and not with the reasoning that the job names", []))

    def not_sent(self, job, change=None):
        """The report as the worker reads it, changed. The folder of the run is as the run left it."""
        load = lane._load

        def read(path):
            found = load(path)
            if change and str(path).endswith("index-report.json"):
                change(found)
            return found
        with mock.patch.object(lane, "_load", side_effect=read):
            outcome, report = self.done(job, "failed")
        self.assertEqual((outcome["reason"], report), (CHANGED, None))

    def test_a_report_that_does_not_show_exactly_the_jobs_instruction_is_not_sent(self):
        def low_everywhere(one):  # a report that agrees with itself
            one["setup"]["reasoning"].update(level="high", levels=["low", "high"], server=["--reasoning-effort", "high"])
            next(given for given in one["setup"]["overrides"] if given["name"] == "thinking_levels")["value"]["levels"] = ["low", "high"]
        for change in (low_everywhere, lambda one: one["setup"]["reasoning"].update(level="low"), lambda one: one["setup"]["reasoning"].update(source=PAGE + ".old"), lambda one: one["setup"].pop("reasoning"),
                       lambda one: one["setup"].update(overrides=[]), lambda one: one["setup"]["sampler" if "sampler" in one["setup"] else "model"].update(sha256="0" * 64),
                       lambda one: one["setup"]["definition"].update(sha256="0" * 64), lambda one: one["components"].pop(), lambda one: one["components"][0].update(model_sha256="0" * 64)):
            self.again()
            self.not_sent(dict(self.job, reasoning=LEVEL), change)

    def test_a_run_that_was_made_without_the_instruction_is_not_sent(self):
        """The report and the saved setup agree with one another there. What is expected comes from the job."""
        whole = index_job.arguments

        def without(*given):
            words, model = whole(*given)
            place = words.index("--thinking-levels")
            return words[:place] + words[place + 4:], model

        def lower(*given):
            words, model = whole(*given)
            return ["low,high" if word == "low,high,xhigh" else word for word in words], model
        for said, otherwise in ((LEVEL, without), (SWITCH, without), (LEVEL, lower)):
            self.again()
            with mock.patch.object(index_job, "arguments", otherwise):
                self.not_sent(dict(self.job, reasoning=said))

    def test_a_partial_run_and_one_with_a_benchmark_that_cannot_run_here_are_sent(self):
        self.ends = lambda component: "wall_time" if component == "ifbench" else "finished"
        _, report = self.done(dict(self.job, reasoning=LEVEL))
        self.assertEqual(report["index"]["components_missing"], ["ifbench"])
        self.again()
        self.ends, self.no_sandbox = lambda component: "finished", "there is none on this machine"
        _, report = self.done(dict(self.job, reasoning=LEVEL))
        self.assertEqual(list(report["setup"]["left_out"]), ["livecodebench"])

    # What was answered has its own record of how it was asked ----------------------------------------

    def record(self, name="gpqa_diamond"):
        return self.folder / "index" / "runs" / name / "run.json"

    def rewritten(self, change, name="gpqa_diamond", files=("run.json",)):
        """A record changed, or the lane's report beside it, or both, each with the digest that its identity then has."""
        for path in map(self.record(name).with_name, files):
            held = json.loads(path.read_text())
            change(held["identity"])
            path.write_text(json.dumps({**held, "identity_sha256": lane._digest(held["identity"])}))

    def identity_of(self, name):
        """The identity that the lane would write for another benchmark of this very job."""
        panel = index.TIERS["quick"][name]
        request = next(request for asked, _, request in self.requests if asked == name) if any(asked == name for asked, _, _ in self.requests) else {**self.requests[0][2], "panel": panel}
        return lane._identity(request, lane.load_panel(panel), {}, 1)

    def spoiled(self):
        """(what is wrong with the record of a benchmark that was answered, what makes it so)"""
        def incomplete(identity):
            held = json.loads(self.record().read_text())
            self.record().write_text(json.dumps({**held, "state": "incomplete", "identity": identity, "identity_sha256": lane._digest(identity), "attempts": [{"asked": True}]}))
        return (("it is gone", lambda: self.record().unlink()),
                ("its folder has the record of another panel", lambda: self.rewritten(lambda identity: (identity.clear(), identity.update(self.identity_of("mmlu_pro"))))),
                ("it is of another model file", lambda: self.rewritten(lambda identity: identity["model"].update(sha256="0" * 64))),
                ("it is the whole incomplete record of another panel", lambda: incomplete(self.identity_of("mmlu_pro"))),
                ("it and the lane's report are of another panel", lambda: self.rewritten(lambda identity: identity.update(panel_id=index.TIERS["quick"]["mmlu_pro"]), files=BOTH_FILES)),
                ("it and the lane's report are of another model file", lambda: self.rewritten(lambda identity: identity["model"].update(sha256="0" * 64), files=BOTH_FILES)),
                ("it names no model file", lambda: self.rewritten(lambda identity: identity["model"].pop("sha256"), files=BOTH_FILES)),
                ("its identity is null", lambda: self.without_an_object("run.json")),
                ("it cannot be read", lambda: self.record().write_text("{")))

    def without_an_object(self, file, *value):
        """A file whose identity is null or this value, or with `KeyError` has none."""
        path = self.record().with_name(file)
        held = json.loads(path.read_text())
        held["identity"] = value[0] if value else None
        if value == (KeyError,):
            del held["identity"]
        path.write_text(json.dumps(held))

    def disagreeing(self, levels):
        """(how the lane's report says that it was asked, or that it does not say it, what makes it so). The run's record and the job still agree."""
        def switch(value):
            return lambda: self.rewritten(lambda identity: identity["generation"]["extra_body"]["chat_template_kwargs"].update(enable_thinking=value), files=("report.json",))
        return (("without thinking", switch(False)), ("one for true", switch(1)),
                *([("at another level", lambda: self.rewritten(lambda identity: identity["server"].update(reasoning_effort="low"), files=("report.json",)))] if levels else []),
                ("another panel", lambda: self.rewritten(lambda identity: identity.update(panel_id="another-panel"), files=("report.json",))),
                ("another model file", lambda: self.rewritten(lambda identity: identity["model"].update(sha256="0" * 64), files=("report.json",))),
                ("null", lambda: self.without_an_object("report.json")), ("no identity", lambda: self.without_an_object("report.json", KeyError)), ("a list", lambda: self.without_an_object("report.json", [])))

    def spoiled_at_the_return(self, job, spoil):
        """How a job ends whose folder is spoiled as the worker reads the index report, after everything was asked: (the reason, what was sent, how often)"""
        load, ran = lane._load, []

        def read(path):
            if str(path).endswith("index-report.json") and not ran:
                ran.append(spoil())
            return load(path)
        with mock.patch.object(lane, "_load", side_effect=read):
            outcome, report = self.done(job, "failed")
        return outcome["reason"], report, len(ran)

    def stopped_with_everything_left(self, job, reason, before):
        """The job ends with this reason: nothing is asked, nothing sent, and the answers stay as they were."""
        answers = (self.folder / "index" / "runs" / "gpqa_diamond" / "report.json").read_bytes()
        count = len(self.words)
        outcome, report = self.done(job, "failed")
        self.assertEqual((outcome["reason"], report, self.asked, len(self.words)), (reason, None, [], count), before)
        self.assertEqual((self.folder / "index" / "runs" / "gpqa_diamond" / "report.json").read_bytes(), answers)

    def test_a_stopped_run_whose_answers_have_no_record_of_their_own_is_not_gone_on_with(self):
        for said in (LEVEL, SWITCH):
            job = dict(self.job, reasoning=said)
            for wrong in range(SPOILED):
                self.again()
                self.begun(job)
                words, spoil = self.spoiled()[wrong]
                with self.subTest(words, said=said["asked"]):
                    spoil()
                    self.stopped_with_everything_left(job, NO_RECORD, words)

    def test_a_report_of_another_panel_or_model_beside_a_right_record_is_not_gone_on_with(self):
        job = dict(self.job, reasoning=LEVEL)
        for words, change in (("another panel", lambda identity: identity.update(panel_id="another-panel")), ("another model file", lambda identity: identity["model"].update(sha256="0" * 64))):
            with self.subTest(words):
                self.again()
                self.begun(job)
                place = self.record().with_name("report.json")
                held = json.loads(place.read_text())
                change(held["identity"])
                place.write_text(json.dumps(held))
                self.stopped_with_everything_left(job, NO_RECORD, words)

    def test_a_lane_report_that_was_asked_otherwise_than_its_record_is_neither_gone_on_with_nor_sent(self):
        """The lane writes one identity into both files of a benchmark, so a report that says another, or none, is of another run."""
        for said in (LEVEL, SWITCH):
            job = dict(self.job, reasoning=said)
            for wrong in range(len(self.disagreeing(said["levels"]))):
                words, spoil = self.disagreeing(said["levels"])[wrong]
                with self.subTest(words, said=said["asked"], when="before it goes on"):
                    self.again()
                    self.begun(job)
                    spoil()
                    self.stopped_with_everything_left(job, NO_RECORD, words)
                with self.subTest(words, said=said["asked"], when="before it is sent"):
                    self.again()
                    self.assertEqual(self.spoiled_at_the_return(job, spoil), (NO_RECORD, None, 1))
            with self.subTest("as the lane leaves them", said=said["asked"]):
                self.again()
                self.begun(job)
                both = [json.loads(self.record(name).with_name(file).read_text())["identity"] for name in ("gpqa_diamond", "mmlu_pro") for file in BOTH_FILES]
                self.assertEqual((both[0], both[2]), (both[1], both[3]))  # the second is of a benchmark that was cut off
                self.assertEqual({row["state"] for row in self.done(job)[1]["components"]}, {"complete"})

    def test_a_record_or_a_setup_with_one_in_the_place_of_true_is_not_gone_on_with(self):
        job = dict(self.job, reasoning=SWITCH)

        def in_the_record(value):
            self.rewritten(lambda identity: identity["generation"]["extra_body"]["chat_template_kwargs"].update(enable_thinking=value), files=BOTH_FILES)

        def in_the_setup(value):
            saved = self.folder / "index" / "index-run.json"
            held = json.loads(saved.read_text())
            held["setup"]["reasoning"]["sent"]["enable_thinking"] = value
            saved.write_text(json.dumps(held))
        for spoil in (in_the_record, in_the_setup):
            for value in (1, 1.0, "true"):
                with self.subTest(spoil.__name__, value=value):
                    self.again()
                    self.begun(job)
                    spoil(value)
                    self.stopped_with_everything_left(job, ANOTHER, value)

    def test_a_later_batch_is_held_to_the_panels_that_it_asks(self):
        for batch, asked in ((5, ["ifbench", "livecodebench"]), (7, ["ifbench"])):
            self.again()
            _, report = self.done(dict(self.job, batch=batch, reasoning=LEVEL))
            self.assertEqual([row["component"] for row in report["components"]], asked)

    def test_answers_without_the_runs_own_setup_are_not_gone_on_with(self):
        job = dict(self.job, reasoning=LEVEL)
        self.begun(job)
        (self.folder / "index" / "index-run.json").unlink()
        self.stopped_with_everything_left(job, ANOTHER, "the run's setup is gone")

    def test_a_report_whose_records_went_while_it_was_made_is_not_sent(self):
        """As the worker reads the report, after everything was asked."""
        for words, spoil in (*self.spoiled(), ("every one is gone", lambda: [self.record(name).unlink() for name in ONCE])):
            self.again()
            with self.subTest(words):
                self.assertEqual(self.spoiled_at_the_return(dict(self.job, reasoning=LEVEL), spoil), (NO_RECORD, None, 1))

    def test_an_index_report_with_null_in_the_place_of_an_object_is_not_sent(self):
        for words, change in (("its setup", lambda one: one.update(setup=None)), ("how it was asked to think", lambda one: one["setup"].update(reasoning=None)), ("a row", lambda one: one["components"].__setitem__(0, None))):
            with self.subTest(words):
                self.again()
                self.not_sent(dict(self.job, reasoning=LEVEL), change)

    def test_an_answered_row_names_the_model_file_itself_and_true_is_true(self):
        def split(one):
            one["components"][0]["model_split_manifest_sha256"] = one["components"][0].pop("model_sha256")
        for words, change in (("no digest", lambda one: one["components"][0].pop("model_sha256")), ("null", lambda one: one["components"][0].update(model_sha256=None)), ("a file's digest as a split set's", split),
                              ("both kinds", lambda one: one["components"][0].update(model_split_manifest_sha256="0" * 64)), ("another panel", lambda one: one["components"][0].update(panel="another-panel")),
                              ("sent 1", lambda one: one["setup"]["reasoning"]["sent"].update(enable_thinking=1)), ("sent a word", lambda one: one["setup"]["reasoning"]["sent"].update(enable_thinking="true"))):
            self.again()
            with self.subTest(words):
                self.not_sent(dict(self.job, reasoning=LEVEL), change)

    def test_a_benchmark_that_was_never_asked_needs_no_record(self):
        job = dict(self.job, reasoning=LEVEL)
        self.begun(job)
        self.assertEqual([name for name in ONCE if self.record(name).exists()], ["gpqa_diamond", "mmlu_pro"])
        _, report = self.done(job)  # two have a record, the second of a benchmark that was cut off, and two have none
        self.assertEqual({row["component"]: row["state"] for row in report["components"]}, dict.fromkeys(ONCE, "complete"))
        for left in ({}, {".lock": ""}, {"private/server.log": "the model could not be loaded"}):
            self.again()
            self.begun(job)
            for name, text in left.items():
                path = self.record("ifbench").parent / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            self.assertTrue(index_job._recorded(job, index, job["model"], self.folder / "index"), left)
        self.assertFalse(index_job._recorded(job, index, job["model"], self.folder / "index", ["ifbench"]))  # unless the report has answers of it

    def test_a_split_file_has_to_be_the_one_of_every_record_and_row(self):
        split = next(one["model"] for one in EXAMPLES["valid"] if "split_manifest" in one.get("model", {}))
        job, manifest = dict(self.job, model=split, reasoning=LEVEL), index_job.split_model.without_links(split["split_manifest"])
        self.done(dict(self.job, reasoning=LEVEL))
        folder = self.folder / "index"
        report, saved = (json.loads((folder / name).read_text()) for name in ("index-report.json", "index-run.json"))
        self.assertFalse(index_job._recorded(job, index, split, folder))  # the records are of one file
        for name in ONCE:
            for path in (self.record(name), self.record(name).with_name("report.json")):
                held = json.loads(path.read_text())
                held["identity"]["model"] = {"label": split["label"], "split_manifest": manifest}
                path.write_text(json.dumps(held))
        self.assertTrue(index_job._recorded(job, index, split, folder, ONCE))
        for one in (report["setup"], saved["setup"]):
            del one["model"]["sha256"]
            one["model"]["split_manifest"] = manifest
        self.assertFalse(index_job._reports_what_was_saved(index, report, saved["setup"]))  # its rows name one file
        for row in report["components"]:
            del row["model_sha256"]
        self.assertFalse(index_job._reports_what_was_saved(index, report, saved["setup"]))  # and now none
        for row in report["components"]:
            row["model_split_manifest_sha256"] = manifest["sha256"]
        self.assertTrue(index_job._reports_what_was_saved(index, report, saved["setup"]))
        self.rewritten(lambda identity: identity["model"]["split_manifest"].update(sha256="0" * 64))
        self.assertFalse(index_job._recorded(job, index, split, folder))

    def test_a_split_file_is_bound_by_its_manifest(self):
        split = next(one["model"] for one in EXAMPLES["valid"] if "split_manifest" in one.get("model", {}))
        job = dict(self.job, model=split, reasoning=LEVEL)
        jobs.validate_job(copy.deepcopy(job))
        index_job._reasoning_here(job, index, {"label": split["label"], "split_manifest": split["split_manifest"]})
        self.assertIn("--thinking-levels", index_job.arguments(job, {"model": dict(split)}, self.folder, None)[0])

    # A job as it was --------------------------------------------------------------------------------

    def test_a_job_without_an_instruction_has_the_command_the_requests_and_the_report_that_it_had(self):
        """The digests were taken at 03f651a9, before a job could have reasoning."""
        for name, job in (("setup", dict(JOB, index=CURRENT)), ("unlisted", self.job), ("listed", by_name(WITH_LEVELS, tier="standard", slots=4))):
            with self.subTest(name):
                self.again()
                with mock.patch.object(lane, "run", self.without_a_record):
                    _, report = self.done(job)
                del report["written"], report["version"]  # the time, and the format's name, which goes up by itself
                plainly = [json.dumps(one, sort_keys=True).replace(str(self.work), "WORK") for one in (self.words[-1], [request for _, _, request in self.asked], report)]
                self.assertEqual([hashlib.sha256(one.encode()).hexdigest()[:16] for one in plainly], ORDINARY[name])

    # The examples for both sides --------------------------------------------------------------------

    def test_the_shared_rows_with_reasoning_hold(self):
        rows = OFFER["with_reasoning"]
        said = self.offer()
        said["job_reasoning_asks"].pop(definition.V021)  # said in the same words, and no job of these rows is for it
        self.assertEqual({name: said[name] for name in rows["options"]}, rows["options"])
        self.assertEqual(rows["index_sha256"], VERSION)
        for row in rows["fits"]:
            with self.subTest(row["why"]):
                self.again()
                self.assertEqual(jobs.validate_job(copy.deepcopy(row["job"])), row["job"])
                self.done(row["job"])
        for row in rows["does_not_fit"]:
            with self.subTest(row["why"]):
                self.again()
                self.assertEqual(jobs.validate_job(copy.deepcopy(row["job"])), row["job"])
                self.done(row["job"], "failed")
                self.assertEqual((self.words, self.fetched), ([], []))
        self.assertEqual(len([one for one in EXAMPLES["valid"] if "reasoning" in one and "settings" not in one]), 2)


ORDINARY = {"setup": ["4f8a524d0f61d639", "95907e50c20ca81d", "432b9600c658cc32"], "unlisted": ["4f8a524d0f61d639", "0d0d2e1faa50abdb", "1a0390d26a0c7f21"],
            "listed": ["7200e25d810792a5", "b59520919647241c", "1c031a8769765230"]}  # (the command, the requests, the report) of each

if __name__ == "__main__":
    unittest.main()
