"""A capability-index job that changes exactly one setting: thinking off, or one reply limit for every benchmark.

The index run is the real one under the released index, with the lane, the downloads and the machine replaced as in
test_capability_index_job.py. No model, no Hub and no network.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
import unittest
from unittest import mock

import test_capability_index_job as worker  # its stand-in machine, worker and Hub
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401
from test_capability_index_job import FakeHub, JOB, index, index_job
from infergrade import capability_index_definition as definition, experimental_jobs as jobs
from infergrade import public_harness as lane

CURRENT = definition.V02
ONCE = ("gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench")  # what the first tier asks, each with one reply limit of 32,768
WITH_A_SAMPLER_FOR_OFF, WITHOUT_ONE, NO_OFF, ONE_PROMPT = "minicpm5-15b-a2.5b", "lfm3-1.7b", "minico-m2.1-1.7b", "flint-1.1"
ANY_MODEL = index_job.Machine(model_fetch=True)


def by_name(name, **more):
    """An ordinary job for a model that Runner lists, as the Hub writes one."""
    one = index.MODELS[name]
    return {**{key: value for key, value in JOB.items() if key != "setup"}, "index": CURRENT, "model": {"builtin": name, "sha256": one["sha256"]}, "sampler": one["sampler"], **more}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Settings(worker.RealRunHere):
    def setUp(self):
        super().setUp()
        self.job = dict(JOB, index=CURRENT)
        self.words, main, asks = [], index.main, lane.run

        def kept(words):
            self.words.append(list(words))
            return main(words)

        def with_a_server(request, folder, cache, **more):  # the stand-in that the digests of `ORDINARY` were taken with
            report = asks(request, folder, cache, **more)
            record = json.loads((folder / "run.json").read_text())
            record["attempts"][0]["server"] = {"context_tokens_per_slot": request["server"]["context_tokens"]}  # as llama-server says it of itself
            (folder / "run.json").write_text(json.dumps(record))
            return report
        self.without_a_record = with_a_server
        for target, name, value in ((index, "main", kept), (lane, "run", worker.with_the_lanes_record(asks)), (index, "model_file", lambda model, files, say: (str(self.model), model["sha256"])),
                                    (index_job, "_free_bytes", lambda folder: 10**12)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def done(self, job, ends="completed"):
        """(how the job ended, the report that was sent)"""
        hub, sent = FakeHub(copy.deepcopy(job)), []
        act = hub.act
        hub.act = lambda action, claim, payload: (sent.append(payload) if action == "result" else None, act(action, claim, payload))[1]
        outcome = self.once(hub, machine=ANY_MODEL)
        self.assertEqual(outcome["status"], ends, (outcome, self.said[-3:]))
        return outcome, sent[0]["report"] if sent else None

    def refused(self, job, why):
        with self.assertRaises(jobs.JobError) as error:
            jobs.validate_job(copy.deepcopy(job))
        self.assertIn(why, str(error.exception))

    def begun(self, job):
        """This job's folder after its second benchmark was interrupted."""
        self.ends = lambda component: "interrupted" if component == "mmlu_pro" else "finished"
        self.done(job, "interrupted")
        self.ends = lambda component: "finished"
        self.asked.clear()

    def run_in_the_folder(self, job):
        """The index run of another job in the folder of this one, past the worker, which already refuses a job that changed."""
        return index_job.run(job, self.folder, self.setups, self.said.append, ANY_MODEL)

    # 1. One closed object, one change ---------------------------------------------------------------

    def test_settings_hold_exactly_one_known_change_and_everything_else_is_refused_with_its_reason(self):
        job = by_name(WITHOUT_ONE, slots=4)
        for good in ({"thinking": "off"}, {"reply_limit": 16384}, {"reply_limit": 64}, {"reply_limit": 65536}):
            self.assertEqual(jobs.validate_job(dict(job, settings=good)), dict(job, settings=good))
        one = "settings must have exactly one of: reply_limit, thinking"
        for wrong, why in (({}, one), ({"thinking": "off", "reply_limit": 16384}, one), ({"kv_cache": "q8_0"}, one), ({"thinking": "off", "context": 8192}, one),
                           ({"thinking": "low"}, "settings.thinking can only be off"), ({"thinking": "highest"}, "settings.thinking can only be off"), ({"thinking": False}, "settings.thinking can only be off"),
                           *(({"reply_limit": limit}, "settings.reply_limit must be a whole number of tokens from 64 to 65536") for limit in (63, 65537, 0, -1, "16384", 16384.0, True, None, {"ifbench": 16384})),
                           (None, "job.settings has the wrong kind of value"), ([], "job.settings has the wrong kind of value"), ("off", "job.settings has the wrong kind of value")):
            with self.subTest(wrong):
                self.refused(dict(job, settings=wrong), why)
        self.refused(dict(job, thinking="off"), "job does not have exactly the allowed fields")
        self.refused(dict(job, settings={"thinking": "off"}, limits={"component_wall_seconds": 3600}), "a job with settings keeps the index's own limit of 43200 seconds for a benchmark")

    def test_a_change_that_an_index_has_no_reference_for_is_refused(self):
        for name in (definition.LAST_CANDIDATE, *definition.DRAFTS):
            tier = index_job.known_tiers(name)[0]
            with self.subTest(name):
                self.refused(by_name(WITHOUT_ONE, index=name, tier=tier, slots=4, settings={"reply_limit": 16384}), "does not ask every question once with one reply limit")
                self.refused(by_name(WITHOUT_ONE, index=name, tier=tier, slots=4, settings={"thinking": "off"}), "does not say how a model is asked to think")

    def test_a_job_that_quotes_another_sampler_than_the_listed_one_would_change_two_things(self):
        another = {**index.MODELS[WITHOUT_ONE]["sampler"], "settings": {"temperature": 0.7}}
        linked = {key: index.MODELS[WITHOUT_ONE][key] for key in ("label", "url", "sha256")}
        job = by_name(WITHOUT_ONE, slots=4, sampler=another, model={**linked, "size_bytes": index.MODELS[WITHOUT_ONE]["bytes"]}, settings={"reply_limit": 16384})
        outcome, _ = self.done(job, "failed")
        self.assertEqual((outcome["reason"], self.words), ("the job's sampler is not the one that this Runner lists for its model file, so the job would change more than one setting", []))

    # 2. An ordinary job is what it was --------------------------------------------------------------

    def test_an_ordinary_job_has_the_command_the_requests_and_the_report_that_it_had(self):
        """The digests were taken at 03f651a9, before a job could have settings."""
        for name, job, more in (("setup", self.job, []), ("slots", dict(self.job, batch=2, slots=3), ["--batch", "2", "--slots", "3"]),
                                ("listed", by_name(WITH_A_SAMPLER_FOR_OFF, tier="standard", slots=4), ["--slots", "4"])):
            with self.subTest(name):
                self.asked.clear()
                with mock.patch.object(lane, "run", self.without_a_record):
                    _, report = self.done(job)
                self.assertEqual(self.words[-1], ["run", "--model", str(self.folder / "index-model.json"), "--tier-name", "complete" if name == "listed" else "standard", "--hours", "12.0", "--unattended",
                                                  "--output", str(self.folder / "index"), "--files", str(self.work / "state" / index_job.FILES), *more, "--index", CURRENT])
                del report["written"], report["version"]  # the time, and the format's name, which goes up by itself
                plainly = [json.dumps(one, sort_keys=True).replace(str(self.work), "WORK") for one in ([request for _, _, request in self.asked], report)]
                self.assertEqual([hashlib.sha256(one.encode()).hexdigest()[:16] for one in plainly], ORDINARY[name])
                self.assertEqual([one["name"] for one in report["setup"]["overrides"]], [] if name == "listed" else ["sampler"])  # of a file that Runner does not list, as before
            worker.shutil.rmtree(self.work / "state")

    # 3. What a claim says ---------------------------------------------------------------------------

    def offer(self, **more):
        hub = FakeHub(dict(JOB, setup="nobody"))
        self.once(hub, machine=ANY_MODEL._replace(**more))
        return hub.offer["capability_index"]

    def test_a_claim_says_which_change_goes_with_which_index_tier_and_model_file(self):
        said = self.offer(drafts=tuple(definition.DRAFTS))["options"]["settings"]
        self.assertEqual(said.pop(definition.V021), {"reply_limit": said[CURRENT]["reply_limit"]})  # thinking can be turned off for listed files alone, and that index asks none
        self.assertEqual(list(said), [CURRENT])  # no draft has both one reply limit and a way of asking to think
        self.assertEqual(said[CURRENT]["reply_limit"], {"quick": {"at_least": 64, "at_most": 65536, "not": [32768]}})  # the longer tier has two limits of its own
        off = said[CURRENT]["thinking"]["off"]
        self.assertEqual(off, sorted(set(off)))
        for name, one in index.MODELS.items():
            try:
                index.asked_to_think(index.load_model(name), "off")
                can = True
            except index.IndexError_:
                can = False
            self.assertEqual(one["sha256"] in off, can, name)
        for name, can in ((WITH_A_SAMPLER_FOR_OFF, True), (WITHOUT_ONE, True), (NO_OFF, False), (ONE_PROMPT, False)):
            self.assertEqual(index.MODELS[name]["sha256"] in off, can, name)

    def test_a_listed_file_that_never_thinks_or_always_does_or_says_nothing_has_no_off(self):
        source = index.MODELS[WITHOUT_ONE]["reasoning"]["source"]
        fixed = {"mode": "thinks", "render_sha256": "0" * 64, "template_sha256": "0" * 64, "source": source}
        plain = {key: value for key, value in index.MODELS[WITHOUT_ONE].items() if key != "reasoning"}
        made = {"never": {**plain, "sha256": "a" * 64, "reasoning": {"switch": False, "levels": [], "source": source}},
                "always": {**plain, "sha256": "b" * 64, "reasoning": {"switch": False, "levels": [], "source": source, "fixed": fixed}},
                "unsaid": {**plain, "sha256": "c" * 64}, "switch": {**plain, "sha256": "d" * 64, "reasoning": {"switch": True, "levels": [], "source": source}}}
        with mock.patch.object(index, "MODELS", made):
            self.assertEqual(self.offer()["options"]["settings"][CURRENT]["thinking"], {"off": ["d" * 64]})

    def test_a_job_that_this_machine_did_not_offer_is_refused_before_anything_is_started(self):
        unknown = self.linked()
        for job in (by_name(NO_OFF, slots=4, settings={"thinking": "off"}), by_name(ONE_PROMPT, slots=4, settings={"thinking": "off"}),
                    by_name(WITHOUT_ONE, model=unknown, slots=4, settings={"thinking": "off"})):
            with self.subTest(job["model"]):
                outcome, _ = self.done(job, "failed")
                self.assertEqual((outcome["reason"], self.words, self.fetched), ("this Runner does not know that thinking can be turned off for this model file", [], []))
                worker.shutil.rmtree(self.work / "state")
        exact = "a job that turns thinking off must name its model file by model.sha256"  # or nobody could hold it to the claim
        self.refused(dict(self.job, slots=4, settings={"thinking": "off"}), exact)
        self.refused(by_name(WITHOUT_ONE, model={"builtin": WITHOUT_ONE}, slots=4, settings={"thinking": "off"}), exact)

    def test_a_reclaim_says_the_same_and_a_runner_that_lost_the_change_runs_nothing(self):
        job = by_name(WITHOUT_ONE, slots=4, settings={"thinking": "off"})
        self.begun(job)
        hub = FakeHub(job)
        hub.status, hub.claim_id = "claimed", "0" * 32
        pending = self.work / "state" / "claim.json"
        pending.write_text(json.dumps({"claim_id": hub.claim_id, "devices": None}))  # as a worker that was killed leaves it
        with mock.patch.dict(index.MODELS, {WITHOUT_ONE: {**index.MODELS[WITHOUT_ONE], "reasoning": {**index.MODELS[WITHOUT_ONE]["reasoning"], "switch": False}}}):
            outcome = self.once(hub, machine=ANY_MODEL)
        self.assertNotIn(job["model"]["sha256"], hub.offer["capability_index"]["options"]["settings"][CURRENT]["thinking"]["off"])
        self.assertEqual((outcome["status"], self.asked), ("failed", []))

    # 4. One reply limit for every benchmark ---------------------------------------------------------

    def test_one_number_becomes_the_limit_of_every_benchmark_that_the_tier_or_the_batch_asks(self):
        for more, asked in (({}, ONCE), ({"batch": 2}, ONCE)):
            with self.subTest(more):
                job = by_name(WITHOUT_ONE, slots=4, settings={"reply_limit": 16384}, **more)
                words = index_job.arguments(job, {"model": {}}, self.folder, None)[0]
                given = [words[place + 1] for place, word in enumerate(words) if word == "--reply-limit"]
                self.assertEqual(sorted(given), sorted("%s=16384" % name for name in asked))
                self.asked.clear()
                _, report = self.done(job)
                self.assertEqual({name: request["limits"]["output_tokens_per_item"] for name, _, request in self.asked}, dict.fromkeys(asked, 16384))
                self.assertEqual(report["setup"]["reply_limits"], dict.fromkeys(asked, 16384))
                self.assertEqual(report["setup"]["overrides"], [{"name": "reply_limit", "value": dict.fromkeys(asked, 16384)}])
                self.assertEqual({row["reply_limit"] for row in report["components"]}, {16384})
                self.assertEqual(set(report["setup"]["context_tokens"].values()), {40960})  # a smaller limit keeps the context
                worker.shutil.rmtree(self.work / "state")

    MIXED = "the benchmarks of this job do not all have the same reply limit in capability-index-v0.2, so one number for all would be more than one change"

    def test_a_tier_whose_benchmarks_have_different_limits_is_not_offered_and_its_job_is_refused(self):
        self.assertNotIn("standard", self.offer()["options"]["settings"][CURRENT]["reply_limit"])
        job = by_name(WITHOUT_ONE, tier="standard", slots=4)
        for limit in (4096, 8192, 16384, 32768, 65536):
            self.refused(dict(job, settings={"reply_limit": limit}), self.MIXED)
        jobs.validate_job(dict(job, settings={"thinking": "off"}))  # one change in every tier

    def test_whether_a_tier_takes_one_limit_is_read_from_the_definition_and_for_a_batch_from_what_it_asks(self):
        found, own = definition.load(CURRENT), {"at_least": 64, "at_most": 65536, "not": [32768]}
        self.assertEqual([index_job.limits_of_a_job(found, tier) for tier in ("quick", "standard")], [own, None])
        alike = copy.deepcopy(found)
        alike["components"]["tau2_retail"]["reply_limit_tokens"] = 32768
        self.assertEqual(index_job.limits_of_a_job(alike, "standard"), {**own, "at_most": 40960})  # its context stays 49,152 and needs room for the question
        mixed = copy.deepcopy(found)
        mixed["components"]["ifbench"]["reply_limit_tokens"] = 8192
        job = by_name(WITHOUT_ONE, slots=4, settings={"reply_limit": 16384})
        self.assertIsNone(index_job.limits_of_a_job(mixed, "quick"))
        self.assertEqual(index_job.settings_problem(job, mixed), self.MIXED)
        self.assertEqual(index_job.settings_problem(dict(job, batch=2), mixed), self.MIXED)
        panels = {name: panel for name, panel in index.batches.asked(index.TIERS, 2, None, found["batches"])[0].items() if name != "ifbench"}
        with mock.patch.object(index_job.batches, "asked", return_value=(panels, {"ifbench": "it has no such batch"})):
            self.assertIsNone(index_job.settings_problem(dict(job, batch=2), mixed))

    def test_a_limit_that_is_the_indexs_own_is_no_change(self):
        self.refused(by_name(WITHOUT_ONE, slots=4, settings={"reply_limit": 32768}), "settings.reply_limit is the limit that the index has itself, so it would change nothing")
        self.assertEqual(index_job.PROMPT_ROOM, index.PROMPT_ROOM)

    def test_a_larger_limit_changes_the_context_too_and_the_report_shows_both(self):
        _, report = self.done(by_name(WITHOUT_ONE, slots=4, settings={"reply_limit": 65536}))
        self.assertEqual(report["setup"]["overrides"], [{"name": "reply_limit", "value": dict.fromkeys(ONCE, 65536)}])
        self.assertEqual(report["setup"]["context_tokens"], dict.fromkeys(ONCE, 73728))
        self.assertEqual({row["server"]["context_tokens"] for row in report["components"]}, {73728})
        self.assertIn("73,728 tokens for each place", (self.folder / "index" / "index-report.txt").read_text())

    def test_a_benchmark_that_kept_the_indexs_own_limit_ends_the_job_without_a_report(self):
        whole = index_job.arguments

        def one_short(*given):
            words, model = whole(*given)
            place = words.index("--reply-limit")
            return words[:place] + words[place + 2:], model
        with mock.patch.object(index_job, "arguments", one_short):
            outcome, report = self.done(by_name(WITHOUT_ONE, slots=4, settings={"reply_limit": 16384}), "failed")
        self.assertEqual((outcome["reason"], report), ("the run was not asked with the setting that the job names", None))

    def test_a_limit_that_is_named_twice_for_one_benchmark_is_refused(self):
        for second in ("ifbench=8192", "ifbench=16384"):
            out = io.StringIO()
            with contextlib.redirect_stderr(out), contextlib.redirect_stdout(out):
                self.assertEqual(index.main(["plan", "--model", WITHOUT_ONE, "--reply-limit", "ifbench=16384", "--reply-limit", second]), 2)
            self.assertIn("--reply-limit names ifbench twice", out.getvalue())

    # Thinking off, and the sampler that comes with it -----------------------------------------------

    def test_thinking_off_is_asked_and_the_report_names_it_and_the_sampler_that_came_with_it(self):
        for name, follows in ((WITH_A_SAMPLER_FOR_OFF, True), (WITHOUT_ONE, False)):
            with self.subTest(name):
                self.asked.clear()
                one = index.MODELS[name]
                _, report = self.done(by_name(name, slots=4, settings={"thinking": "off"}))
                setup = report["setup"]
                self.assertEqual(self.words[-1][-5:], ["4", "--thinking", "off", "--index", CURRENT])
                self.assertEqual({request["thinking"] for _, _, request in self.asked}, {"off"})
                self.assertEqual((setup["reasoning"]["asked"], setup["reasoning"]["level"]), ("off", "off"))
                (given,) = setup["overrides"]
                self.assertEqual((given["name"], given["value"]), ("thinking", "off"))
                self.assertEqual(given.get("follows"), [{"name": "sampler", "value": {"settings": one["reasoning"]["off_settings"], "source": one["reasoning"]["source"]}, "instead_of": one["sampler"]}] if follows else None)
                self.assertEqual({digest(request["sampler"]["settings"]) for _, _, request in self.asked}, {digest(one["reasoning"]["off_settings"] if follows else one["sampler"]["settings"])})
                self.assertEqual(setup["reply_limits"], dict.fromkeys(setup["panels"], 32768))
                worker.shutil.rmtree(self.work / "state")

    # 5. The change holds from the request to the report ---------------------------------------------

    def test_a_job_that_was_stopped_goes_on_with_the_setting_that_it_began_with(self):
        for settings, limit, thinking in (({"reply_limit": 16384}, 16384, None), ({"thinking": "off"}, 32768, "off")):
            with self.subTest(settings):
                job = by_name(WITHOUT_ONE, slots=4, settings=settings)
                self.begun(job)
                _, report = self.done(job)
                self.assertEqual([name for name, _, _ in self.asked], [name for name in index.RUN_ORDER if name in ONCE and name != "gpqa_diamond"])
                self.assertEqual({(request["limits"]["output_tokens_per_item"], request.get("thinking")) for _, _, request in self.asked}, {(limit, thinking)})
                self.assertEqual([one["name"] for one in report["setup"]["overrides"]], list(settings))
                worker.shutil.rmtree(self.work / "state")

    def test_no_run_goes_on_in_the_folder_of_a_run_with_another_setting(self):
        plain = by_name(WITH_A_SAMPLER_FOR_OFF, slots=4)
        ways = {"reference": plain, "off": dict(plain, settings={"thinking": "off"}), "short": dict(plain, settings={"reply_limit": 16384}), "shorter": dict(plain, settings={"reply_limit": 4096})}
        for first, job in ways.items():
            self.begun(job)
            for second, other in ways.items():
                if second != first:
                    with self.subTest(first=first, second=second):
                        self.assertEqual(self.done(other, "failed")[0]["reason"], "the Hub changed a job this Runner already started")
                        (self.folder / "failed.json").unlink()
                        with self.assertRaisesRegex(lane.HarnessError, "holds a run with another setup"):
                            self.run_in_the_folder(other)
                        self.assertEqual(self.asked, [])
            worker.shutil.rmtree(self.work / "state")

    def test_a_folder_in_which_one_benchmark_has_another_limit_is_not_gone_on_with(self):
        job = by_name(WITHOUT_ONE, slots=4, settings={"reply_limit": 16384})
        for change in (lambda setup: setup["reply_limits"].update(livecodebench=32768), lambda setup: setup["reply_limits"].pop("livecodebench")):
            self.begun(job)
            record = self.folder / "index" / "index-run.json"
            held = json.loads(record.read_text())
            change(held["setup"])
            record.write_text(json.dumps(held))
            count = len(self.words)
            self.assertEqual(self.done(job, "failed")[0]["reason"], "the folder of this job holds a run with another setup")
            self.assertEqual((self.asked, len(self.words)), ([], count))
            worker.shutil.rmtree(self.work / "state")
        self.begun(job)  # and by the lane's own record of a benchmark that was asked
        for name in ("run.json", "report.json"):  # and the lane's report beside it, which has the same identity
            record = self.folder / "index" / "runs" / "gpqa_diamond" / name
            held = json.loads(record.read_text())
            held["identity"]["limits"]["output_tokens_per_item"] = 32768
            record.write_text(json.dumps(held))
        self.assertEqual(self.done(job, "failed")[0]["reason"], "the folder of this job holds a run with another setup")

    @staticmethod
    def changed(change):
        """The report as the worker reads it, changed. The folder of the run is as the run left it."""
        load = lane._load

        def read(path):
            found = load(path)
            if str(path).endswith("index-report.json"):
                change(found)
            return found
        return mock.patch.object(lane, "_load", side_effect=read)

    def not_sent(self, change, **more):
        with self.changed(change):
            outcome, report = self.done(by_name(WITH_A_SAMPLER_FOR_OFF, **{"slots": 4, "settings": {"reply_limit": 16384}, **more}), "failed")
        self.assertEqual((outcome["reason"], report), ("the run was not asked with the setting that the job names", None))

    def test_an_untouched_report_is_sent_with_one_row_for_each_benchmark_and_the_setup_that_the_run_saved(self):
        _, report = self.done(by_name(WITH_A_SAMPLER_FOR_OFF, slots=4, settings={"reply_limit": 16384}))
        saved = json.loads((self.folder / "index" / "index-run.json").read_text())["setup"]
        self.assertEqual(([row["component"] for row in report["components"]], report["index"]["complete"]), (list(ONCE), True))
        for name in ("panels", "left_out", "reply_limits", "reasoning", "slots", "overrides", "model"):
            self.assertEqual(report["setup"][name], saved[name], name)

    def test_a_report_without_the_row_of_a_benchmark_is_not_sent(self):
        self.not_sent(lambda one: one["components"].pop(ONCE.index("livecodebench")))

    def test_a_report_with_a_second_row_in_the_place_of_another_benchmarks_is_not_sent(self):
        self.not_sent(lambda one: one["components"].__setitem__(ONCE.index("livecodebench"), copy.deepcopy(one["components"][0])))

    def test_a_report_from_which_a_benchmark_is_gone_everywhere_is_not_sent(self):
        def gone(one):
            one["components"] = [row for row in one["components"] if row["component"] != "livecodebench"]
            for held in (one["setup"]["panels"], one["setup"]["reply_limits"], one["setup"]["overrides"][0]["value"]):
                del held["livecodebench"]
        self.not_sent(gone)

        def and_said_to_be_left_out(one):
            gone(one)
            one["setup"]["left_out"]["livecodebench"] = "Docker is not running here"
        worker.shutil.rmtree(self.work / "state")
        self.not_sent(and_said_to_be_left_out)  # the run's own record says that it was asked

    def test_a_report_of_another_model_file_is_not_sent(self):
        other = index.MODELS[WITHOUT_ONE]["sha256"]
        self.not_sent(lambda one: one["setup"]["model"].update(sha256=other))
        worker.shutil.rmtree(self.work / "state")
        self.not_sent(lambda one: one["components"][1].update(model_sha256=other))

    def test_a_report_with_another_way_of_reasoning_is_not_sent(self):
        self.not_sent(lambda one: one["setup"]["reasoning"].update(asked="low", level="low"))
        worker.shutil.rmtree(self.work / "state")
        self.not_sent(lambda one: one["setup"]["reasoning"].update(asked="low", level="low"), settings={"thinking": "off"})

    def test_a_folder_of_another_file_or_another_way_of_reasoning_is_not_gone_on_with(self):
        job = by_name(WITH_A_SAMPLER_FOR_OFF, slots=4, settings={"reply_limit": 16384})
        for change in (lambda setup: setup["model"].update(sha256=index.MODELS[WITHOUT_ONE]["sha256"]), lambda setup: setup["reasoning"].update(asked="low", level="low"),
                       lambda setup: [held.pop("livecodebench") for held in (setup["panels"], setup["reply_limits"], setup["overrides"][0]["value"])]):
            self.begun(job)
            record = self.folder / "index" / "index-run.json"
            held = json.loads(record.read_text())
            change(held["setup"])
            record.write_text(json.dumps(held))
            count = len(self.words)
            self.assertEqual((self.done(job, "failed")[0]["reason"], self.asked, len(self.words)), ("the folder of this job holds a run with another setup", [], count))
            worker.shutil.rmtree(self.work / "state")

    def test_a_partial_run_is_sent_as_one_and_not_as_a_whole_one(self):
        job = by_name(WITH_A_SAMPLER_FOR_OFF, slots=4, settings={"reply_limit": 16384})
        self.ends = lambda component: "wall_time" if component == "ifbench" else "finished"
        _, report = self.done(job)
        row = next(one for one in report["components"] if one["component"] == "ifbench")
        self.assertEqual((row["state"], row["score"], report["index"]["complete"], report["index"]["components_missing"]), ("incomplete", None, False, ["ifbench"]))
        worker.shutil.rmtree(self.work / "state")
        self.not_sent(lambda one: one["index"].update(complete=True))
        self.ends = lambda component: "finished"
        worker.shutil.rmtree(self.work / "state")
        self.no_sandbox = "there is none on this machine"
        _, report = self.done(job)  # a benchmark that this machine cannot ask has no row, and the setup says why
        self.assertEqual(([row["component"] for row in report["components"]], list(report["setup"]["left_out"]), report["index"]["estimated"]), (list(ONCE[:3]), ["livecodebench"], True))

    def test_a_later_batch_is_held_to_the_benchmarks_that_it_asks(self):
        for batch, asked in ((5, ["ifbench", "livecodebench"]), (7, ["ifbench"])):
            for settings in ({"reply_limit": 16384}, {"thinking": "off"}):
                with self.subTest(batch=batch, settings=settings):
                    _, report = self.done(by_name(WITH_A_SAMPLER_FOR_OFF, slots=4, batch=batch, settings=settings))
                    self.assertEqual(([row["component"] for row in report["components"]], list(report["setup"]["panels"]), report["setup"]["batch"]), (asked, asked, batch))
                    worker.shutil.rmtree(self.work / "state")

    def test_a_file_that_runner_does_not_list_is_held_to_its_own_digest_and_way_of_reasoning(self):
        _, report = self.done(dict(self.job, slots=4, settings={"reply_limit": 16384}))
        self.assertEqual((report["setup"]["reasoning"]["level"], report["setup"]["model"]["sha256"]), (index.TEMPLATES_OWN, self.setups["small-q4"]["model"]["sha256"]))

    def test_a_report_that_does_not_show_the_change_is_not_sent(self):
        for settings, change in (({"thinking": "off"}, lambda one: one["setup"].update(overrides=[])), ({"thinking": "off"}, lambda one: one["setup"]["overrides"][0].pop("follows")),
                                 ({"thinking": "off"}, lambda one: one["setup"]["reasoning"].update(asked="highest", level="on")), ({"reply_limit": 16384}, lambda one: one["setup"]["overrides"][0]["value"].pop("ifbench")),
                                 ({"reply_limit": 16384}, lambda one: one["components"][0].update(reply_limit=32768)), ({"reply_limit": 16384}, lambda one: one["setup"].update(slots=3)),
                                 ({"reply_limit": 16384}, lambda one: one["setup"]["overrides"].append({"name": "hours", "value": 3}))):
            with self.subTest(settings), self.changed(change):
                outcome, report = self.done(by_name(WITH_A_SAMPLER_FOR_OFF, slots=4, settings=settings), "failed")
                self.assertEqual((outcome["reason"], report), ("the run was not asked with the setting that the job names", None))
            worker.shutil.rmtree(self.work / "state")

    def test_a_changed_run_is_never_one_setup_with_a_reference_run(self):
        setups = {}
        for name, more in (("reference", {}), ("off", {"settings": {"thinking": "off"}}), ("short", {"settings": {"reply_limit": 16384}})):
            self.asked.clear()
            self.done(by_name(WITHOUT_ONE, slots=4, **more))
            setups[name] = json.loads((self.folder / "index" / "index-run.json").read_text())["setup"]
            setups[name]["asks"] = digest([{key: request.get(key) for key in ("limits", "thinking", "sampler")} for _, _, request in self.asked])  # what the lane makes its identity of
            worker.shutil.rmtree(self.work / "state")
        self.assertEqual(len({one["asks"] for one in setups.values()}), 3)
        for one in setups:
            for other in setups:
                self.assertEqual(index.batches.same_run_setup(setups[one], setups[other]), one == other, (one, other))

    # 6. How many at once ----------------------------------------------------------------------------

    def test_a_job_with_settings_says_how_many_at_once_and_the_report_says_how_many_there_were(self):
        for settings in ({"thinking": "off"}, {"reply_limit": 16384}):
            self.refused(by_name(WITHOUT_ONE, settings=settings), "a job with settings must say in slots how many questions are asked at once")
        for slots in (1, 3):
            self.asked.clear()
            _, report = self.done(by_name(WITHOUT_ONE, slots=slots, settings={"reply_limit": 16384}))
            self.assertEqual((report["setup"]["slots"], report["setup"]["slots_given"], report["setup"]["at_once"]), (slots, True, None))
            self.assertEqual({row["component"]: index.batches.at_once_of(row) for row in report["components"]}, {name: [request.get("concurrency", 1)] for name, _, request in self.asked})
            self.assertEqual({request.get("concurrency", 1) for _, _, request in self.asked}, {slots})
            worker.shutil.rmtree(self.work / "state")

    def test_the_line_for_a_job_names_its_change(self):
        self.assertEqual(jobs.asked_for(by_name(WITHOUT_ONE, slots=4, settings={"thinking": "off"})), ": capability-index, tier Standard, thinking off, model lfm3-1.7b")
        self.assertEqual(jobs.asked_for(by_name(WITHOUT_ONE, slots=4, settings={"reply_limit": 16384})), ": capability-index, tier Standard, reply limit 16384, model lfm3-1.7b")
        self.assertEqual(jobs.asked_for(by_name(WITHOUT_ONE, slots=4)), ": capability-index, tier Standard, model lfm3-1.7b")


ORDINARY = {"setup": ["95907e50c20ca81d", "721d3c4bd888d3c0"], "slots": ["01bf6801571edb61", "3d98bcdb5bbea3b2"], "listed": ["c9bb26f593371f71", "841bdadb0bb6b75a"]}  # (the requests, the report) of each

if __name__ == "__main__":
    unittest.main()
