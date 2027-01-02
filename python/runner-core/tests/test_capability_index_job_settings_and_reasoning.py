"""A capability-index job that changes one setting, held to the record of each benchmark, and one that has both `settings` and `reasoning`.

The same stand-in machine as in test_capability_index_job_reasoning.py. No model, no Hub and no network.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import json
import unittest
from unittest import mock

import test_capability_index_job_reasoning as reasoning
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401
from test_capability_index_job import EXAMPLES, OFFER, index, index_job
from test_capability_index_job_reasoning import ANOTHER, ANY_MODEL, BOTH_FILES, CURRENT, LEVEL, NO_RECORD, ONCE, PAGE, SPOILED, SWITCH, VERSION, WITH_A_SWITCH, WITH_LEVELS, by_name, of_the_list
from infergrade import capability_index_definition as definition, experimental_jobs as jobs
from infergrade import public_harness as lane

OFF, SHORT = {"thinking": "off"}, {"reply_limit": 16384}
NOT_SET, UNKNOWN_OFF = "the run was not asked with the setting that the job names", "this Runner does not know that thinking can be turned off for this model file"
WITH_A_SAMPLER_FOR_OFF, NO_OFF = "minicpm5-15b-a2.5b", "minico-m2.1-1.7b"


class SameMachine(reasoning.Reasoning):
    locals().update({name: None for name in dir(reasoning.Reasoning) if name.startswith("test_")})  # its machine and its helpers, and none of its tests a second time


class RecordsOfAChangedSetting(SameMachine):
    """What holds for a job with `reasoning` holds for one with `settings` alone: whatever was answered has its own record."""

    def jobs(self):
        return [by_name(WITH_LEVELS, slots=4, settings=settings) for settings in (OFF, SHORT)]

    def test_answers_without_a_record_of_their_own_are_not_gone_on_with(self):
        for job in self.jobs():
            for wrong in range(SPOILED):
                self.again()
                self.begun(job)
                words, spoil = self.spoiled()[wrong]
                with self.subTest(words, settings=job["settings"]):
                    spoil()
                    self.stopped_with_everything_left(job, NO_RECORD, words)

    def disagreeing_with(self, job):
        """`disagreeing`, for the way that this job is asked: one without thinking sends false, and no level."""
        if job["settings"] != OFF:
            return self.disagreeing(True)

        def switch(value):
            return lambda: self.rewritten(lambda identity: identity["generation"]["extra_body"]["chat_template_kwargs"].update(enable_thinking=value), files=("report.json",))
        return (("with thinking", switch(True)), ("zero for false", switch(0)), ("without its mark for off", lambda: self.rewritten(lambda identity: identity.pop("thinking"), files=("report.json",))),
                *(one for one in self.disagreeing(True) if one[0] not in ("without thinking", "one for true")))

    def test_a_lane_report_that_was_asked_otherwise_than_its_record_is_neither_gone_on_with_nor_sent(self):
        for job in (*self.jobs(), dict(self.job, slots=4, reasoning=LEVEL, settings=SHORT)):
            for wrong in range(len(self.disagreeing_with(job))):
                words, spoil = self.disagreeing_with(job)[wrong]
                with self.subTest(words, settings=job["settings"], both="reasoning" in job, when="before it goes on"):
                    self.again()
                    self.begun(job)
                    spoil()
                    self.stopped_with_everything_left(job, NO_RECORD, words)
                with self.subTest(words, settings=job["settings"], both="reasoning" in job, when="before it is sent"):
                    self.again()
                    self.assertEqual(self.spoiled_at_the_return(job, spoil), (NO_RECORD, None, 1))
            with self.subTest("as the lane leaves them", settings=job["settings"], both="reasoning" in job):
                self.again()
                self.begun(job)  # one was finished, one was cut off, and two were never asked
                self.assertEqual([name for name in ONCE if self.record(name).exists()], ["gpqa_diamond", "mmlu_pro"])
                self.assertEqual({row["state"] for row in self.done(job)[1]["components"]}, {"complete"})

    def test_a_partial_run_is_sent(self):
        for job in self.jobs():
            self.again()
            self.ends = lambda component: "wall_time" if component == "ifbench" else "finished"
            self.assertEqual(self.done(job)[1]["index"]["components_missing"], ["ifbench"])

    def test_an_index_report_with_null_in_the_place_of_an_object_is_not_sent(self):
        for name in ("setup", "index"):
            with self.subTest(name):
                self.again()
                self.not_sent(self.jobs()[1], lambda one: one.update({name: None}), NOT_SET)  # noqa: B023

    def test_a_report_whose_records_went_while_it_was_made_is_not_sent(self):
        for job in self.jobs():
            for words, spoil in (*self.spoiled(), ("every one is gone", lambda: [self.record(name).unlink() for name in ONCE])):
                self.again()
                with self.subTest(words, settings=job["settings"]):
                    self.assertEqual(self.spoiled_at_the_return(job, spoil), (NO_RECORD, None, 1))

    def test_a_request_that_was_made_otherwise_is_not_gone_on_with(self):
        for job, name, value in ((self.jobs()[1], "one for true", 1), (self.jobs()[1], "off", False), (self.jobs()[0], "zero for false", 0), (self.jobs()[0], "on", True)):
            with self.subTest(name):
                self.again()
                self.begun(job)
                self.rewritten(lambda identity: identity["generation"]["extra_body"]["chat_template_kwargs"].update(enable_thinking=value), files=BOTH_FILES)  # noqa: B023
                self.stopped_with_everything_left(job, ANOTHER, name)

    def test_answers_without_the_runs_own_setup_are_not_gone_on_with(self):
        for job in self.jobs():
            with self.subTest(job["settings"]):
                self.again()
                self.begun(job)
                (self.folder / "index" / "index-run.json").unlink()
                self.stopped_with_everything_left(job, ANOTHER, "the run's setup is gone")

    def test_an_answered_row_names_the_model_file_itself_and_true_is_true(self):
        for words, change in (("no digest", lambda one: one["components"][0].pop("model_sha256")), ("both kinds", lambda one: one["components"][0].update(model_split_manifest_sha256="0" * 64)),
                              ("sent 1", lambda one: one["setup"]["reasoning"]["sent"].update(enable_thinking=1))):
            self.again()
            with self.subTest(words):
                self.not_sent(self.jobs()[1], change, NOT_SET)

    def not_sent(self, job, change, reason):
        load = lane._load

        def read(path):
            found = load(path)
            if str(path).endswith("index-report.json"):
                change(found)
            return found
        with mock.patch.object(lane, "_load", side_effect=read):
            outcome, report = self.done(job, "failed")
        self.assertEqual((outcome["reason"], report), (reason, None))


class Both(SameMachine):
    """`reasoning` is the reference, and `settings` the one change to it."""
    not_sent = RecordsOfAChangedSetting.not_sent

    def given(self, report):
        return {one["name"]: one["value"] for one in report["setup"]["overrides"]}

    def test_a_listed_file_is_asked_without_thinking_and_the_report_still_has_its_reference(self):
        for name in (WITH_A_SWITCH, WITH_LEVELS, WITH_A_SAMPLER_FOR_OFF):
            with self.subTest(name):
                own, one = of_the_list(name), index.MODELS[name]
                self.again()
                _, report = self.done(by_name(name, slots=4, reasoning=own, settings=OFF))
                asked, words = [request for _, _, request in self.asked], self.words[-1]
                self.assertEqual([word for word in words if word.startswith("--thinking")], ["--thinking"])
                self.assertEqual(report["setup"]["reasoning"], {"asked": "off", "level": "off", "levels": own["levels"], "source": own["source"], "server": [], "sent": {"enable_thinking": False}})
                self.assertEqual(self.given(report), {"thinking": "off"})
                self.assertEqual({request["thinking"] for request in asked}, {"off"})
                self.assertEqual(report["setup"]["model"]["sampler"]["settings"], one["reasoning"].get("off_settings") or one["sampler"]["settings"])
                self.again()
                self.done(by_name(name, slots=4, settings=OFF))
                self.assertEqual(([request for _, _, request in self.asked], self.words[-1]), (asked, words))  # the same run as without `reasoning`

    def test_thinking_is_not_turned_off_for_a_file_of_which_this_runner_does_not_know_that_it_can(self):
        for said in (SWITCH, LEVEL):  # no claim names such a file, and nobody says which sampler its maker wants without thinking
            self.refused_here(dict(self.job, slots=4, reasoning=said, settings=OFF), UNKNOWN_OFF)
        self.refused_here(by_name(NO_OFF, slots=4, reasoning=of_the_list(NO_OFF), settings=OFF), UNKNOWN_OFF)

    def test_a_reply_limit_goes_with_the_reference_way_of_asking(self):
        for name, job, by_hand in (("unlisted, a level", dict(self.job, reasoning=LEVEL), {"reply_limit", "thinking_levels", "sampler"}), ("unlisted, the switch", dict(self.job, reasoning=SWITCH), {"reply_limit", "thinking_levels", "sampler"}),
                                   ("listed", by_name(WITH_LEVELS, reasoning=of_the_list(WITH_LEVELS)), {"reply_limit"})):
            with self.subTest(name):
                self.again()
                said, job = job["reasoning"], dict(job, slots=4, settings=SHORT)
                _, report = self.done(job)
                self.assertEqual((report["setup"]["reasoning"]["asked"], report["setup"]["reasoning"]["level"]), ("highest", said["asked"]))
                self.assertEqual((set(self.given(report)), self.given(report)["reply_limit"]), (by_hand, dict.fromkeys(ONCE, 16384)))
                self.assertEqual({(request["limits"]["output_tokens_per_item"], request["server"].get(lane.EFFORT)) for _, _, request in self.asked}, {(16384, said["asked"] if said["levels"] else None)})

    def test_what_either_field_refuses_is_refused_beside_the_other(self):
        for job, why in ((dict(self.job, slots=4, reasoning={**SWITCH, "asked": "off"}, settings=OFF), "reasoning.asked must be on or one of"), (dict(self.job, slots=4, reasoning=LEVEL, settings={**OFF, **SHORT}), "settings must have exactly one of"),
                         (dict(self.job, slots=4, reasoning=LEVEL, settings={"thinking": "low"}), "settings.thinking can only be off"), (dict(self.job, reasoning=LEVEL, settings=SHORT), "must say in slots"),
                         (dict(self.job, slots=4, tier="standard", reasoning=LEVEL, settings=SHORT), "do not all have the same reply limit"),
                         ({key: value for key, value in dict(self.job, slots=4, reasoning=LEVEL, settings=SHORT).items() if key != "index_sha256"}, "must name the version of its index")):
            with self.subTest(why):
                self.refused(job, why)
        for settings in (OFF, SHORT):
            self.refused_here(by_name(WITH_LEVELS, slots=4, reasoning={**of_the_list(WITH_LEVELS), "source": PAGE}, settings=settings), "this Runner lists the job's model file, and not with the reasoning that the job names")
        self.refused_here(by_name(WITH_LEVELS, slots=4, reasoning=of_the_list(WITH_LEVELS), sampler=self.job["sampler"], model={**self.linked(), "sha256": index.MODELS[WITH_LEVELS]["sha256"], "size_bytes": index.MODELS[WITH_LEVELS]["bytes"]},
                                  settings=SHORT), "the job's sampler is not the one that this Runner lists for its model file, so the job would change more than one setting")

    def ways(self):
        """Every way that a job of one unlisted file, and one of one listed file, can be asked."""
        own = by_name(WITH_LEVELS, slots=4, reasoning=of_the_list(WITH_LEVELS))
        free = dict(self.job, slots=4)
        return ({"plain": own, "off": dict(own, settings=OFF), "short": dict(own, settings=SHORT), "shorter": dict(own, settings={"reply_limit": 4096})},
                {"nothing": free, "a level": dict(free, reasoning=LEVEL), "short": dict(free, settings=SHORT), "a level, short": dict(free, reasoning=LEVEL, settings=SHORT),
                 "the switch, short": dict(free, reasoning=SWITCH, settings=SHORT), "other levels, short": dict(free, reasoning={**LEVEL, "levels": ["low", "xhigh"]}, settings=SHORT)})

    def test_a_stopped_run_goes_on_with_both_and_in_no_folder_of_another_run(self):
        for ways in self.ways():
            for first, job in ways.items():
                for second, other in ways.items():
                    with self.subTest(first=first, second=second):
                        self.again()
                        self.begun(job)
                        if first == second:
                            _, report = self.done(job)
                            self.assertEqual(([name for name, _, _ in self.asked], report["index"]["complete"]), ([name for name in index.RUN_ORDER if name in ONCE and name != "gpqa_diamond"], True))
                            continue
                        with self.assertRaisesRegex(lane.HarnessError, "holds a run with another setup"):
                            index_job.run(other, self.folder, self.setups, self.said.append, ANY_MODEL)
                        self.assertEqual(self.asked, [])

    def test_a_report_that_lacks_either_is_not_sent(self):
        def without(name):
            return lambda one: one["setup"].update(overrides=[given for given in one["setup"]["overrides"] if given["name"] != name])
        level, off = dict(self.job, slots=4, reasoning=LEVEL, settings=SHORT), by_name(WITH_LEVELS, slots=4, reasoning=of_the_list(WITH_LEVELS), settings=OFF)
        for words, job, change in (("the limit", level, without("reply_limit")), ("the levels", level, without("thinking_levels")), ("the level", level, lambda one: one["setup"]["reasoning"].update(level="high")),
                                   ("the limit of a row", level, lambda one: one["components"][0].update(reply_limit=32768)), ("off", off, without("thinking")),
                                   ("the reference's levels", off, lambda one: one["setup"]["reasoning"].update(levels=None)), ("its page", off, lambda one: one["setup"]["reasoning"].update(source=PAGE))):
            with self.subTest(words):
                self.again()
                self.not_sent(job, change, NOT_SET)

    def test_a_run_that_was_made_without_one_of_them_is_not_sent(self):
        whole = index_job.arguments
        for option, length in (("--reply-limit", 2), ("--thinking-levels", 4)):
            def without(*given):
                words, model = whole(*given)
                place = words.index(option)  # noqa: B023
                return words[:place] + words[place + length:], model  # noqa: B023
            with self.subTest(option):
                self.again()
                with mock.patch.object(index_job, "arguments", without):
                    self.not_sent(dict(self.job, slots=4, reasoning=LEVEL, settings=SHORT), lambda one: None, NOT_SET)

    def test_a_job_with_both_is_held_to_the_records_too(self):
        job = dict(self.job, slots=4, reasoning=LEVEL, settings=SHORT)
        for wrong in range(SPOILED):
            self.again()
            self.begun(job)
            words, spoil = self.spoiled()[wrong]
            with self.subTest(words):
                spoil()
                self.stopped_with_everything_left(job, NO_RECORD, words)

    def test_the_line_for_a_job_and_the_claim_name_both(self):
        self.assertIn(", reply limit 16384, reasoning xhigh, ", jobs.asked_for(dict(self.job, slots=4, reasoning=LEVEL, settings=SHORT)))
        said = self.offer()
        self.assertEqual((said["job_reasoning"], list(said["job_reasoning_asks"]), list(said["settings"])), (True, [CURRENT, definition.V021], [CURRENT, definition.V021]))

    # The examples for both sides --------------------------------------------------------------------

    @staticmethod
    def claimed(options, job):
        """The rule by which a Hub matches the two fields with a claim's `options`. What is missing there, or has another form, offers nothing."""
        def of(value, name, kind=dict):
            found = value.get(name) if isinstance(value, dict) else None
            return found if isinstance(found, kind) else kind()
        listed = {one["sha256"]: one for one in options["builtin_models"].values()}.get(job["model"]["sha256"])
        if "reasoning" in job:
            said, asks = job["reasoning"], of(of(options, "job_reasoning_asks"), job["index"])
            if options.get("job_reasoning") is not True:
                return False
            if said["asked"] == "on":
                if "on" not in of(asks, "switch", list):
                    return False
            elif not said["levels"] or not all(level in of(asks, "levels", list) for level in said["levels"]) or not listed and len(said["levels"]) == 1:  # one level alone shows nothing
                return False
        if "settings" in job:
            settings, can = job["settings"], of(of(options, "settings"), job["index"])
            if listed and listed["sampler"]["settings"] != job["sampler"]["settings"]:
                return False
            if "thinking" in settings:
                return job["model"]["sha256"] in of(of(can, "thinking"), "off", list)
            limit = of(of(can, "reply_limit"), job["tier"])
            return bool(limit) and limit["at_least"] <= settings["reply_limit"] <= limit["at_most"] and settings["reply_limit"] not in limit["not"]
        return True

    def test_the_shared_rows_of_claims_that_say_other_things_of_reasoning_hold(self):
        rows, models = OFFER["with_other_reasoning"], OFFER["claim"]["capability_index"]["options"]["builtin_models"]
        self.assertEqual((rows["index"], rows["index_sha256"]), (CURRENT, VERSION))
        for row in (*rows["fits"], *rows["does_not_fit"]):
            with self.subTest(row["why"]):
                self.assertEqual(jobs.validate_job(copy.deepcopy(row["job"])), row["job"])  # the job is well formed: only the claim decides
                self.assertIs(self.claimed({"builtin_models": models, **row["options"]}, row["job"]), row in rows["fits"])
                self.assertTrue(self.claimed({"builtin_models": models, **OFFER["with_reasoning"]["options"]}, row["job"]))

    def test_the_shared_rows_with_reasoning_hold_by_the_same_rule(self):
        rows, models = OFFER["with_reasoning"], OFFER["claim"]["capability_index"]["options"]["builtin_models"]
        for row in (*rows["fits"], *rows["does_not_fit"]):
            with self.subTest(row["why"]):
                fits = row["job"]["index_sha256"] == rows["index_sha256"] and self.claimed({"builtin_models": models, **rows["options"]}, row["job"])  # the version is matched with the claim's `definitions`
                self.assertIs(fits, row in rows["fits"])

    def test_what_a_claim_offers_is_what_a_job_can_say_here(self):
        """This worker holds a job to the rule that its claim is made of, and never reads the claim back. So the two have to have the same words."""
        asks = self.offer()["job_reasoning_asks"][CURRENT]

        def taken(said):
            with contextlib.suppress(jobs.JobError):
                return bool(jobs.validate_job(dict(self.job, reasoning=said)))
            return False
        words = ("on", "off", "highest", "none", "default", "template_default", "turbo", *index_job.LEVELS)
        self.assertEqual([word for word in words if taken({**SWITCH, "asked": word})], asks["switch"])
        self.assertEqual([word for word in words if taken({"asked": word, "levels": [word], "source": PAGE})], asks["levels"])

    def test_the_shared_rows_with_settings_hold(self):
        rows, models = OFFER["with_settings"], OFFER["claim"]["capability_index"]["options"]["builtin_models"]
        made = {name: {"label": one["label"], "file": name + ".gguf", "bytes": one["size_bytes"], "sha256": one["sha256"], "cards": "0", "sampler": one["sampler"], "url": EXAMPLES["valid"][-1]["model"]["url"],
                       "reasoning": {"switch": True, "levels": ["low", "high"], "source": PAGE.replace("0123456789" * 4, "0123456789abcdef0123456789abcdef01234567")}} for name, one in models.items()}
        customer = index.CUSTOMER["model"]  # the longer tier needs it, and nobody says here that it can be asked without thinking
        made[customer] = {key: value for key, value in index.MODELS[customer].items() if key != "reasoning"}
        with mock.patch.object(index, "MODELS", made):
            said = self.offer()
            for name in rows["options"]:
                said[name].pop(definition.V021, None) if isinstance(said[name], dict) else None  # no job of these rows is for it
            self.assertEqual({name: said[name] for name in rows["options"]}, rows["options"])
            self.assertEqual((rows["index"], rows["index_sha256"]), (CURRENT, VERSION))
            options = {"builtin_models": models, **rows["options"]}
            for row in (*rows["fits"], *rows["does_not_fit"]):
                fits = row in rows["fits"]
                with self.subTest(row["why"]):
                    self.again()
                    self.assertEqual(jobs.validate_job(copy.deepcopy(row["job"])), row["job"])
                    self.assertEqual(self.claimed(options, row["job"]), fits)
                    self.done(row["job"], "completed" if fits else "failed")
                    self.assertEqual(bool(self.words), fits)
            for row in rows["does_not_fit_without"]:
                with self.subTest(row["why"]):
                    self.assertTrue(self.claimed(options, row["job"]))
                    self.assertFalse(self.claimed({name: value for name, value in options.items() if name != row["option"]}, row["job"]))

    def test_the_shared_jobs_have_each_field_alone_and_both(self):
        ours = [one for one in EXAMPLES["valid"] if {"settings", "reasoning"} & set(one)]
        self.assertEqual({tuple(sorted({"settings", "reasoning"} & set(one))) for one in ours}, {("settings",), ("reasoning",), ("reasoning", "settings")})
        self.assertEqual({tuple(one["settings"]) for one in ours if "settings" in one}, {("thinking",), ("reply_limit",)})


if __name__ == "__main__":
    unittest.main()
