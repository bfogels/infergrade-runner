"""Where llama-server samples, on the graphics card or on the processor, with a stand-in server and a stand-in harness.

No real model, harness, card or network is used. The log lines in LogTests are copied from real logs of llama-server b13368 on an RTX 4090.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import json
import os
import shutil
import signal
import threading
import time
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_card_sampling as card
from infergrade import public_harness_escalate as escalate
import test_public_harness_escalate as made

SAMPLER = {"settings": {"temperature": 1.0, "top_p": 0.95}, "source": "https://huggingface.co/a/b/blob/%s/README.md" % ("0" * 40)}
ON_CARD = "logits -> ?penalties -> ?dry -> ?top-n-sigma -> ?top-k -> ?typical -> +top-p -> ?min-p -> ?xtc -> ?temp-ext -> +dist"
ON_PROCESSOR = ON_CARD.replace("+", "")
SET = "0.01.851.482 I llama_context: setting backend sampler for seq_id %d (n = 10)\n"
CHAIN = "0.02.051.962 I slot launch_slot_: id  0 | task -1 | sampler chain: %s \n"


class LogTests(unittest.TestCase):
    def test_the_two_real_chains_are_one_sampler_in_two_places(self):
        self.assertEqual((card.plain(ON_CARD), card.plain(ON_PROCESSOR)), (ON_PROCESSOR, ON_PROCESSOR))
        log = "".join(SET % number for number in range(16)) + (CHAIN % ON_CARD) * 3
        self.assertEqual(card.read(log.encode()), {"places_set": 16, "on_card": 3, "partly": 0, "on_processor": 0})
        self.assertEqual(card.read((CHAIN % ON_PROCESSOR).encode()), {"places_set": 0, "on_card": 0, "partly": 0, "on_processor": 1})
        # The card ran the first samplers, and the processor drew the token.
        self.assertEqual(card.read((CHAIN % "logits -> +top-k -> ?typical -> min-p -> dist").encode())["partly"], 1)

    def test_a_sampler_that_the_card_cannot_run_is_marked_and_is_the_same_sampler(self):
        # llama.cpp b13368, src/llama-sampler.cpp: "+name" runs on the card, "-name" needs an operation that the card lacks. The samplers after
        # that one are not tried there and have no mark. No real log with a "-" is at hand: these chains are written after the source.
        request = {"protocol": "reference_v1", "sampler": SAMPLER}
        settings = [{name: float(value) for name, value in lane.sampler(request).items()}]

        def problem(chain):
            return lane.evidence_problem(request, {"lengths": [], "samplers": settings, "sampler_chains": [chain]}, [])
        last, first = ON_CARD.replace("+dist", "-dist"), ON_CARD.replace("+top-p", "-top-p").replace("+dist", "dist")
        for chain, place, ran in ((last, "partly", card.BOTH), (first, "on_processor", card.PROCESSOR)):
            self.assertEqual((card.plain(chain), problem(chain)), (ON_PROCESSOR, None))
            counts = {name: count for name, count in card.read((CHAIN % chain).encode()).items() if name != "places_set"}
            self.assertEqual(counts, {**{"on_card": 0, "partly": 0, "on_processor": 0}, place: 1})
            made_of = card.section([{card.FIELD: {"option_given": True, **counts}}])
            self.assertEqual((made_of["ran_on"], made_of["because"]), (ran, card.NOT_USED))
        # Only the mark goes: a hyphen inside a name stays, and a chain that lacks an active sampler is still another one.
        self.assertEqual(card.plain("logits -> -top-p -> -temp-ext -> dist"), "logits -> top-p -> temp-ext -> dist")
        self.assertEqual(problem(last.replace("+top-p", "?top-p")), "server_used_another_sampler")

    def test_the_check_before_a_score_takes_a_chain_on_the_card_as_the_same_chain_and_no_other(self):
        request = {"protocol": "reference_v1", "sampler": SAMPLER}
        settings = [{name: float(value) for name, value in lane.sampler(request).items()}]

        def problem(*chains, asked=request):
            return lane.evidence_problem(asked, {"lengths": [], "samplers": settings if asked is request else [lane.sampler(asked)], "sampler_chains": list(chains)}, [])
        self.assertEqual([problem(ON_CARD), problem(ON_PROCESSOR), problem(ON_CARD, ON_PROCESSOR)], [None] * 3)
        for other in (ON_CARD.replace("+top-p", "?top-p"), ON_CARD.replace("+dist", "+greedy"), ON_CARD.replace(" -> +dist", "")):
            self.assertEqual(problem(other), "server_used_another_sampler", other)
        greedy = {"protocol": "paired_v1"}
        self.assertEqual((problem("logits -> +temp-ext -> +greedy", asked=greedy), problem(ON_CARD, asked=greedy)), (None, "server_did_not_sample_greedily"))

    def test_a_report_says_in_one_phrase_where_its_rows_were_sampled(self):
        def row(name, ran, why):
            return {"name": name, "sampling": {"ran_on": ran, "because": why}}
        self.assertEqual(card.in_words([row("A", "card", card.ASKED), row("B", "card", card.ASKED)]), "on the graphics card")
        self.assertEqual(card.in_words([row("A", "processor", card.NOT_ASKED), {"name": "never asked"}]), "on the processor (not asked for the card)")
        self.assertEqual(card.in_words([row("A", "card", card.ASKED), row("B", "processor", card.UNKNOWN_OPTION)]),
                         "on the graphics card for A; on the processor for B (asked for the card, which this llama-server cannot do)")
        self.assertIsNone(card.in_words([{"name": "never asked"}]))


class CardLane(made.Lane):
    def request(self, on_card=True, slots=1, ceiling=None, **behavior):
        request = made.make_request(self.work, **({"needs": made.NEEDS} if ceiling else {}), **behavior)
        request.update(protocol="reference_v1", sampler=copy.deepcopy(SAMPLER), seed=1)
        if on_card:
            request["server"][card.FIELD] = True
        if slots > 1:
            request["concurrency"] = slots
        if ceiling:
            request["escalation"] = {"ceiling_tokens": ceiling}
        return request

    def assert_nothing_left_running(self):
        self.assertNotIn(str(self.work), lane._output("ps", "-axo", "command"))


class RunTests(CardLane):
    def test_the_option_is_the_last_word_of_the_command_and_only_where_it_was_asked_for(self):
        asked, plain = lane.validate_request(self.request()), lane.validate_request(self.request(on_card=False))
        self.assertEqual(lane.server_command(asked, 1, 4), lane.server_command(plain, 1, 4) + ["--backend-sampling"])
        self.assertEqual(card.without(asked), plain)
        for value, words in ((False, "true or left out"), ("yes", "must be bool")):
            with self.assertRaisesRegex(lane.HarnessError, words):
                lane.validate_request({**asked, "server": {**asked["server"], card.FIELD: value}})
        self.assertEqual(lane.generation_config(asked), lane.generation_config(plain), "what is sent with a question does not change")

    def test_a_run_on_the_card_has_its_score_and_says_where_it_sampled(self):
        report = self.run_lane(self.request(slots=2))
        self.assertEqual((report["state"], report["sampling"]), ("complete", {"asked": True, "ran_on": "card", "because": "asked", "requests": {"on_card": 4, "partly": 0, "on_processor": 0}}))
        self.assertEqual(report["attempts"][0][card.FIELD], {"option_given": True, "places_set": 2, "on_card": 4, "partly": 0, "on_processor": 0})
        self.assertIn("--backend-sampling", report["requested_server"]["arguments"])
        self.assertTrue(report["identity"]["server"][card.FIELD])
        self.assertTrue(self.rescore()["harness_regrade_identical"])
        self.assert_nothing_left_running()

    def test_a_regrade_finds_a_report_that_says_another_place_than_its_log(self):
        self.run_lane(self.request())
        good = {name: (self.out / name).read_text() for name in ("report.json", "run.json")}
        self.assertTrue(self.rescore()["harness_regrade_identical"])
        report = json.loads(good["report.json"])
        (self.out / "report.json").write_text(json.dumps({**report, "sampling": {**report["sampling"], "ran_on": "processor"}}))
        with self.assertRaisesRegex(lane.RescoreError, "of its sampling what its attempts say"):
            self.rescore()
        for name in good:  # every file changed to fit but the log
            changed = json.loads(good[name])
            changed["attempts"][0][card.FIELD].update(on_card=3, on_processor=1)
            if name == "report.json":
                changed["sampling"] = card.section(changed["attempts"])
            (self.out / name).write_text(json.dumps(changed))
        with self.assertRaisesRegex(lane.RescoreError, "of its sampling what server.log says"):
            self.rescore()

    def test_a_server_that_does_not_start_with_the_option_is_started_without_it_and_the_score_stands(self):
        for how, why in (("unknown", card.UNKNOWN_OPTION), ("crash", card.DID_NOT_START)):
            with self.subTest(how):
                report = self.run_lane(self.request(card_sampling=how, logs_cache=True))
                self.assertEqual((report["state"], len(report["attempts"]), report["sampling"]["ran_on"], report["sampling"]["because"]), ("complete", 1, "processor", why))
                self.assertEqual(report["attempts"][0][card.FIELD], {"option_given": False, "left_off_because": why, "places_set": 0, "on_card": 0, "partly": 0, "on_processor": 4})
                # What the first start wrote is kept apart, so everything that reads server.log reads one server.
                self.assertTrue((self.out / "private" / card.LEFT_LOG).read_text())
                self.assertEqual((self.out / "private/server.log").read_text().count("model loaded"), 1)
                self.assertTrue(self.rescore()["harness_regrade_identical"])
                shutil.rmtree(self.out)

    def test_a_server_that_starts_neither_way_is_refused_as_before(self):
        with self.assertRaisesRegex(lane.HarnessError, "^" + escalate.NO_ROOM):
            self.run_lane(self.request(crash=True))
        self.assertEqual(lane._load(self.out / "run.json")["attempts"][0][card.FIELD]["left_off_because"], card.DID_NOT_START)
        self.assert_nothing_left_running()

    def test_a_server_that_samples_on_the_processor_all_the_same_keeps_its_score_and_the_report_says_so(self):
        report = self.run_lane(self.request(card_sampling="ignored"))
        self.assertEqual((report["state"], report["sampling"]["ran_on"], report["sampling"]["because"]), ("complete", "processor", card.NOT_USED))

    def test_after_a_breakdown_with_the_option_a_continued_run_goes_on_without_it(self):
        request = self.request(card_sampling="dies")
        first = self.run_lane(request)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"] in ("server_exited", "harness_failed"), first["sampling"]["ran_on"]), ("incomplete", True, "card"))
        second = self.run_lane(request, resume=True)
        self.assertEqual((second["attempts"][1][card.FIELD]["option_given"], second["attempts"][1][card.FIELD]["left_off_because"], second["sampling"]["because"]), (False, card.ENDED, card.ENDED))
        self.assertEqual(second["attempts"][1][card.FIELD]["on_card"], 0)

    def test_a_run_that_was_only_stopped_goes_on_on_the_card(self):
        request = self.request(delay=0.4)
        threading.Thread(target=lambda: (time.sleep(2.0), os.kill(os.getpid(), signal.SIGINT)), daemon=True).start()
        first = self.run_lane(request)
        self.assertEqual(first["attempts"][0]["outcome"], "interrupted")
        second = self.run_lane(request, resume=True)
        self.assertEqual((second["state"], second["sampling"]["ran_on"], second["attempts"][1][card.FIELD]["option_given"]), ("complete", "card", True))
        self.assertTrue(self.rescore()["harness_regrade_identical"])

    def test_a_folder_begun_the_other_way_is_not_continued_by_the_lane(self):
        """As with the number at once: one folder of the lane holds one request. The index run reads what a folder began with and asks for the same."""
        plain = self.request(on_card=False)
        (self.home / "venv/bin/fail").write_text("")
        self.assertEqual(self.run_lane(plain)["state"], "incomplete")
        with self.assertRaisesRegex(lane.HarnessError, "used a different .*server"):
            self.run_lane({**plain, "server": {**plain["server"], card.FIELD: True}}, resume=True)

    def test_a_run_that_did_not_ask_keeps_its_exact_fields(self):
        report = self.run_lane(self.request(on_card=False))
        self.assertEqual((report["state"], card.SECTION in report, card.FIELD in report["attempts"][0], card.FIELD in report["identity"]["server"]), ("complete", False, False, False))

    def test_every_limit_of_an_escalating_run_samples_there_and_the_report_adds_them_up(self):
        report = self.run_lane(self.request(ceiling=1024, slots=2))
        self.assertEqual((report["state"], report["sampling"]["ran_on"]), ("complete", "card"))
        self.assertEqual(report["sampling"]["requests"]["on_card"], sum(rung["asked"] for rung in report["escalation"]["rungs"]))
        self.assertTrue(all(self.rung(limit)["identity"]["server"][card.FIELD] for limit in (256, 512, 1024)))
        self.assertEqual(self.rescore()["escalation"], {"rungs_regraded": [256, 512, 1024]})
        # One that says another place than its rungs do is found.
        (self.out / "report.json").write_text(json.dumps({**report, "sampling": {**report["sampling"], "ran_on": "processor"}}))
        with self.assertRaisesRegex(lane.RescoreError, "folders of its rungs"):
            self.rescore()

    def test_an_escalating_run_on_a_build_without_the_option_keeps_its_score(self):
        report = self.run_lane(self.request(ceiling=1024, slots=2, card_sampling="unknown"))
        self.assertEqual((report["state"], report["sampling"]["ran_on"], report["sampling"]["because"]), ("complete", "processor", card.UNKNOWN_OPTION))

    def test_the_look_at_the_memory_starts_the_server_without_the_option(self):
        with mock.patch.object(lane, "leashed", side_effect=RuntimeError("seen")) as begun, mock.patch.object(escalate, "mac_memory", return_value=None), self.assertRaisesRegex(RuntimeError, "seen"):
            escalate.memory_of(lane.validate_request(self.request()), self.work / "cache", lambda line: None)
        self.assertNotIn("--backend-sampling", begun.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
