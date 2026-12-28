"""Quality runs on the managed vLLM container, with stand-ins for Docker, nvidia-smi, the server and the harness.

No card, image or model is involved, so nothing here is evidence about CUDA or about vLLM itself. The tests at
the end use the real, pinned EvalScope and Inspect and are opt-in like those in test_public_harness_real.
"""
import contextlib
import copy
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from infergrade import agent_tasks, experimental_jobs, managed_vllm as vllm
from infergrade import public_harness as lane, public_harness_compare, public_harness_documents as documents, public_harness_load, public_harness_vllm as on_vllm
import test_managed_vllm as machine
import test_public_harness as plain

SERVER = {"mode": vllm.MODE, "cards": [0], "format": "bfloat16", "context_tokens": 4096, "max_sessions": 2, "memory_share": 0.9, "prefix_caching": False}


def make_request(folder, server=None, panel="ifbench-30-v1", cap=64, **behavior):
    return {"request_version": lane.REQUEST_VERSION, "panel": panel, "protocol": "paired_v1", "model": machine.make_model(folder, **behavior),
            "server": {**SERVER, **(server or {})},
            "limits": {"output_tokens_per_item": cap, "total_output_tokens": 100000, "wall_seconds": 120, "request_timeout_seconds": 30}}


class Lane(machine.Host):
    """A machine with stand-ins for Docker and the cards, and a prepared stand-in harness."""

    def setUp(self):
        super().setUp()
        self.out, self.cache, home = self.work / "out", self.work / "cache", self.work / "home"
        python = home / "venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(plain.FAKE_HARNESS % sys.executable)
        python.chmod(0o755)
        self.python = python
        rows = [{"key": str(n), "prompt": "question %d" % n} for n in range(6)]
        (home / "scorers/ifbench").mkdir(parents=True)
        (home / "scorers/ifbench/data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        panel = {"panel_id": "ifbench-30-v1", "benchmark": "ifbench", "harness": "evalscope", "dataset": {"file": "data.jsonl", "rows": 6}, "item_ids": ["1", "2", "3", "5"],
                 "rows_sha256": hashlib.sha256("".join(lane._canonical_row(rows[n]) for n in (1, 2, 3, 5)).encode()).hexdigest()}
        for name, value in (("harness_home", home), ("load_panel", panel), ("readiness_problem", None), ("competing_benchmark", False), ("verify_prepared", {"package": "evalscope"})):
            patch = mock.patch.object(lane, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_lane(self, request, name="out", **options):
        """The report, and proof that nothing stays behind."""
        self.out = self.work / name
        report = lane.run(request, self.out, self.cache, poll_seconds=0.05, **options)
        self.assertEqual(self.left(), [])
        return report

    def refused(self, request, message, name="out"):
        self.out = self.work / name
        with self.assertRaisesRegex(lane.HarnessError, message) as caught:
            lane.run(request, self.out, self.cache, poll_seconds=0.05)
        self.assertEqual(self.left(), [])
        self.assertNotIn(str(self.work), str(caught.exception))
        self.assertFalse(list(self.out.glob("private/harness/predictions/*/*")), "a question was asked")
        return caught.exception

    def saved(self, field):
        """What the harness kept of the server's replies, in the order of its file."""
        return [row["model_output"][field] for path in self.out.glob("private/harness/predictions/*/*.jsonl") for row in map(json.loads, path.read_text().splitlines())]

    def logged_ids(self):
        return re.findall(r"Received request (chatcmpl-[^:]+):", (self.out / "private/server.log").read_text())

    def attempt(self):
        return json.loads((self.out / "run.json").read_text())["attempts"][0]

    def regrade(self, name="out"):
        """`rescore`. Only the harness's second pass and the authors' scorer are replaced."""
        items = lane._load(self.work / name / "report.json")["items"]
        with mock.patch.object(lane, "_regrade_evalscope", return_value=[item["scores"] for item in items]) as graded, \
                mock.patch.object(lane, "_authors_grades", return_value={metric: [item["scores"][metric] for item in items] for metric in lane.METRICS["ifbench"]}):
            try:
                return lane.rescore(self.work / name, self.cache)["harness_regrade_identical"]
            except lane.HarnessError:
                self.assertFalse(graded.called, "graded before it was refused")
                raise


class RequestTests(Lane):
    def test_only_the_lane_that_can_start_it_takes_the_container(self):
        request = make_request(self.work / "model")
        lane.validate_request(request, vllm=True)
        self.assertEqual(lane._VLLM, vllm.MODE)
        with self.assertRaisesRegex(lane.HarnessError, "managed or attach"):
            lane.validate_request(request)  # what the agent tasks and the Hub's worker call
        setups = self.work / "setups.json"
        setups.write_text(json.dumps({"setups": {"one": {"model": request["model"], "server": request["server"]}}}))
        with self.assertRaisesRegex(lane.HarnessError, "managed or attach"):
            experimental_jobs.load_setups(setups)
        tasks = {"request_version": agent_tasks.REQUEST_VERSION, "tasks": next(iter(agent_tasks.load_tasks()["selections"])) if "selections" in agent_tasks.load_tasks() else "",
                 "trials": 1, "protocol": "paired_v1", "model": request["model"], "server": request["server"], "limits": {}}
        with self.assertRaises(lane.HarnessError):
            agent_tasks.validate_request(tasks)

    def test_there_is_no_place_for_a_command_mount_or_image(self):
        good = make_request(self.work / "model")
        for field, value in (("extra_args", "--trust-remote-code"), ("image", "other"), ("binary", "/bin/sh"), ("url", "http://127.0.0.1:1/v1"), ("mounts", ["/:/host"]), ("env", {}), ("command", ["sh"])):
            request = copy.deepcopy(good)
            request["server"][field] = value
            with self.subTest(field), self.assertRaisesRegex(lane.HarnessError, "unknown fields"):
                lane.validate_request(request, vllm=True)

    def test_a_pair_of_server_and_questions_that_cannot_work_is_refused_before_anything_starts(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        good = make_request(self.work / "model")
        cold = {**quoted, "settings": {"temperature": 0.005}}
        for change, message in (({"protocol": "default_v1", "sampler": quoted}, "paired_v1 and reference_v1 protocols only"), ({"protocol": "reference_v1", "sampler": cold}, "raises a temperature"),
                                ({"protocol": "reference_v1", "sampler": {**quoted, "settings": {"temperature": 0.6, "top_p": 0.0}}}, "no top_p of 0"), ({"server": {**good["server"], "prefix_caching": True}}, "prefix_caching must be the same"),
                                ({"server": {**good["server"], "context_tokens": 2111}}, "at least 2048 plus")):
            with self.subTest(message):
                self.refused({**good, **change}, message)
        self.assertFalse((self.state / "calls.jsonl").exists(), "Docker was asked")
        many = {"benchmark": "scicode"}
        self.assertIn("one reply per item", on_vllm.request_problem(good, many))
        self.assertIn("without a parser for tool calls", on_vllm.request_problem(good, {"benchmark": lane.bfcl.SINGLE_TURN, "harness": "inspect"}))
        self.assertFalse([word for word in vllm.serve_options(good) if "tool" in word], "or the refusal above would be out of date")
        self.assertIn("max_sessions", on_vllm.request_problem({**good, "concurrency": 3}, {"benchmark": documents.BENCHMARK, "harness": "evalscope"}))
        self.assertIsNone(on_vllm.request_problem({**good, "concurrency": 2, "prompt_cache": True, "server": {**good["server"], "prefix_caching": True}}, {"benchmark": documents.BENCHMARK, "harness": "evalscope"}))

    def test_documents_need_room_for_the_longest_one_and_a_free_place_each(self):
        panel = {"panel_id": "x", "benchmark": documents.BENCHMARK, "prompt_tokens": [9000]}
        request = make_request(self.work / "model")
        self.assertIn("at least 9064", documents.with_load(request, panel)[1])
        self.assertIsNone(documents.with_load({**request, "server": {**request["server"], "context_tokens": 9064}}, panel)[1])


class RunTests(Lane):
    def test_a_complete_run_shows_what_really_ran(self):
        request = make_request(self.work / "model")
        report = self.run_lane(request)
        self.assertEqual((report["state"], report["evidence_tier"], report["publishable"], report["engine"], report["server_removed"], report["server_failure"]),
                         ("complete", "managed_local_run", False, "vllm", True, None), report["attempts"])
        self.assertEqual((report["summary"]["scores"]["prompt_level_loose"]["passed"], report["summary"]["graded"]), (2, 4))  # the stand-in passes rows 0 and 3
        self.assertEqual(report["attempts"][0]["server_logged"], {"requests": 4, "output_tokens": 8, "preemptions": 0})
        self.assertEqual({key: value for key, value in report["accounting"].items() if key != "not_shown_by_the_server"},
                         {"replies": 4, "requests_logged": 4, "reply_tokens": 8, "tokens_counted": 8, "reply_ids_in_the_log": 4, "models_named": 1,
                          "reply_ids_sha256": lane._digest(sorted(self.saved("id")))})
        self.assertEqual((len(set(self.saved("id"))), sorted(self.saved("id"))), (4, sorted(self.logged_ids())))
        self.assertEqual(set(report["accounting"]["not_shown_by_the_server"]), set(vllm.NOT_IN_THE_LOG))
        self.assertIn("Received request tokenize-", (self.out / "private/server.log").read_text(), "Runner's own probes are in the log and are not mistaken for questions")
        point = report["operating_point"]
        self.assertEqual({name: (row["requested"], row["observed"], row["state"]) for name, row in point.items()}, {
            "model": ("/model", "/model", "confirmed"), "weight_format": ("bfloat16", "bfloat16", "confirmed"), "engine_build": ("0.35.0", "0.35.0", "confirmed"),
            "engine_image": (vllm.load_pin()["digest"],) * 2 + ("confirmed",), "chat_template_sha256": (None, hashlib.sha256(b"{{ messages }}").hexdigest(), "observed"),
            "cards": ([0], [0], "confirmed"), "context_tokens": (4096, 4096, "confirmed"), "kv_cache_precision": (None, None, "unknown"), "sessions": (2, 2, "confirmed"),
            "tokens_per_batch": (None, 2048, "observed"), "prefix_caching": (False, False, "confirmed")})
        self.assertEqual((point["kv_cache_precision"]["server_says"], point["model"]["weights_sha256_read_by_runner"]), ("auto", vllm.weights_sha256(request["model"])))
        identity = report["identity"]
        self.assertEqual((identity["server"], identity["model"]), ({**request["server"], "image_digest": vllm.load_pin()["digest"]}, {key: value for key, value in request["model"].items() if key != "folder"}))
        self.assertEqual(report["requested_server"]["arguments"], vllm.serve_options(request))
        for text in ((self.out / "report.json").read_text(), (self.out / "run.json").read_text()):
            for private in (str(self.work), "GPU-aaaa", "Blue", "question 1", "chatcmpl-", *(name.split("-")[1] for name in self.saved("id"))):
                self.assertNotIn(private, text)
        ran = [call for call in self.calls() if call[0] == "run"]
        self.assertEqual(len(ran), 1)
        self.assertIn("VLLM_LOG_STATS_INTERVAL=1", ran[0])

    CARD = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}}

    def reference(self, name="model", card=None, server=None, **behavior):
        """A request as the capability index makes them: thinking on, and the sampler that the model's card names."""
        return {**make_request(self.work / name, server, **behavior), "protocol": "reference_v1", "sampler": card or self.CARD, "seed": 7}

    def test_the_makers_sampler_with_thinking_on_is_asked_for_and_confirmed_by_the_log(self):
        report = self.run_lane(self.reference(server={"reasoning_parser": "qwen3"}, thinks="hidden"))
        self.assertEqual((report["state"], report["summary"]["graded"], report["thinking"]), ("complete", 4, {"requested": "on", "verdict": "thinking_observed"}), report["attempts"])
        said = (self.out / "private/server.log").read_text()
        logged = vllm._sampler(vllm.logged_requests(said)[0][1])
        self.assertEqual({name: logged[name] for name in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty", "max_tokens")},
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 7, "repetition_penalty": 1.0, "max_tokens": 64})
        self.assertIn("then top-k and top-p", report["settings_not_used_by_the_engine"]["samplers"])
        self.assertTrue(self.regrade())
        # The same log is no evidence for a request that asked for another sampler.
        self.assertIsNone(vllm.sampler_problem(on_vllm._sent(report["identity"]), said))
        for change in ({"generation": {"seed": 8}}, {"sampler": {**self.CARD, "settings": {"temperature": 0.6, "top_p": 0.95}}}, {"protocol": "paired_v1"}):
            self.assertEqual(vllm.sampler_problem(on_vllm._sent({**report["identity"], **change}), said), "server_used_another_sampler", change)

    def test_a_maker_who_names_temperature_0_gets_the_greedy_sampler_as_vllm_writes_it(self):
        request = self.reference(card={**self.CARD, "settings": {"temperature": 0, "top_p": 0.9, "top_k": 20}})
        del request["seed"]  # nothing is drawn, so the lane takes none
        report = self.run_lane(request)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("complete", "finished"))

    def test_a_server_that_draws_in_another_way_than_the_card_says_gets_no_score(self):
        for name, wrong in (("top_k", {"top_k": 0}), ("temperature", {"temperature": 1.0}), ("seed", {"seed": None}), ("penalty", {"repetition_penalty": 1.05})):
            with self.subTest(name):
                report = self.run_lane(self.reference("model-" + name, sampler=wrong), "out-" + name)
                self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, "server_used_another_sampler"))

    def test_two_sampled_runs_are_not_compared_as_two_setups_of_one_model(self):
        first, second = (self.run_lane(self.reference("model-" + name), "out-" + name) for name in ("one", "two"))
        with self.assertRaisesRegex(lane.HarnessError, "compared under paired_v1 only"):
            public_harness_compare.compare([first], [second], 0.05, vllm=True)

    def test_the_ids_of_programs_come_from_the_pass_that_asked(self):
        panel = {"benchmark": lane.lcb.BENCHMARK, "harness": "evalscope"}
        for place, name in ((lane.sandbox.COLLECT, "chatcmpl-asked"), ("harness/000", "chatcmpl-graded")):
            path = self.work / "private" / place / "predictions/m/live_code_bench_v6.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"index": 0, "model_output": {"id": name, "model": "m"}}) + "\n")
        self.assertEqual(on_vllm.origins(self.work / "private/harness", "m", panel), [("chatcmpl-asked", "m")])

    def test_the_relay_of_livecodebench_passes_on_what_ties_a_reply_to_the_servers_log(self):
        """The lane's own relay between a harness and the stand-in server. The harness gets placeholders, and still the server's IDs."""
        request, private = self.reference(), self.work / "private"
        predictions = private / lane.sandbox.COLLECT / "predictions/stand-in/live_code_bench_v6.jsonl"
        predictions.parent.mkdir(parents=True)
        sent = {name: value for name, value in lane.generation_config(request).items() if name not in ("extra_body", "timeout")}
        with self.server(lane.validate_request(request, vllm=True)) as (server, _seen):
            before = vllm.metrics(server.base[:-3])
            with lane.sandbox.relay(server.base, private / lane.sandbox.REPLIES, 30) as base, predictions.open("w") as kept:
                for number in range(3):
                    answer = lane._http_json(base + "/chat/completions", {"model": "stand-in", "messages": [{"role": "user", "content": "program %d" % number}],
                                                                         **sent, **lane.generation_config(request)["extra_body"]})
                    self.assertNotIn("Blue", json.dumps(answer))
                    kept.write(json.dumps({"index": number, "model_output": {"id": answer["id"], "model": answer["model"]}}) + "\n")
            after, said = vllm.metrics(server.base[:-3]), (self.work / "server.log").read_text()
        saved = on_vllm.origins(private / "harness", "stand-in", {"benchmark": lane.lcb.BENCHMARK, "harness": "evalscope"})
        items = [{"model_reply": True, "output_tokens": 2}] * 3
        self.assertIsNone(on_vllm.evidence_problem(request, said, before, after, items, saved))
        self.assertEqual(on_vllm.evidence_problem(request, said, before, after, items, [("chatcmpl-x", "stand-in"), *saved[1:]]), "replies_are_not_from_this_server")

    def test_unknown_stays_unknown_whatever_was_requested(self):
        request = make_request(self.work / "model")
        seen = {"settings": {name: {"requested": "asked", "effective": None, "source": "x"} for name in ("model", "format", "engine_version", "image", "context_tokens", "max_sessions", "prefix_caching")},
                "chat_template_sha256": None, "placement": [], "kv_cache_dtype": None, "tokens_per_batch": None}
        rows = on_vllm.operating_point(request, seen)
        self.assertEqual({name: (row["observed"], row["state"]) for name, row in rows.items()}, dict.fromkeys(rows, (None, "unknown")))
        self.assertEqual((rows["cards"]["requested"], rows["sessions"]["requested"]), ([0], "asked"), "what was asked for is still shown")
        seen["settings"]["context_tokens"]["effective"], seen["kv_cache_dtype"], seen["placement"] = "other", "fp8", [{"card": 1}]
        rows = on_vllm.operating_point(request, seen)
        self.assertEqual([rows[name]["state"] for name in ("context_tokens", "kv_cache_precision", "cards")], ["differs", "observed", "differs"])

    def test_a_silent_substitution_or_an_ignored_setting_is_refused_before_the_first_question(self):
        for number, (name, behavior) in enumerate((("model", {"config": {"model": "'/other'"}}), ("engine_version", {"version": "0.34.0"}), ("format", {"config": {"quantization": "fp8"}}),
                                                   ("context_tokens", {"listed_context": 2048}), ("max_sessions", {"arguments": {"max_num_seqs": 256}}), ("prefix_caching", {"config": {"enable_prefix_caching": "True"}}),
                                                   ("the model's chat template", {"template": None}))):
            with self.subTest(name):
                error = self.refused(make_request(self.work / ("model-%d" % number), **behavior), name, "out-%d" % number)
                self.assertEqual(error.code, "setting_not_as_requested")
                attempt = self.attempt()
                self.assertTrue(attempt["outcome"].startswith("refused: ") and attempt["server_removed"], attempt)
                self.assertNotIn("asked", attempt)
        self.world(running_image="sha256:" + "0" * 64)
        self.refused(make_request(self.work / "model-image"), "image is sha256:0000", "out-image")
        self.world(really_on=["GPU-bbbb"])
        self.refused(make_request(self.work / "model-card"), "cards_not_shown", "out-card")

    def test_model_files_that_are_not_the_requested_ones_are_refused(self):
        request = make_request(self.work / "model")
        weights = next(path for path in Path(request["model"]["folder"]).glob("*.safetensors"))
        weights.write_bytes(weights.read_bytes()[:-1] + b"?")
        with self.assertRaises(lane.HarnessError):
            lane.run(request, self.out, self.cache)
        self.assertNotIn("run", [call[0] for call in self.calls()])
        self.assertFalse((self.out / "report.json").exists())

    def test_failures_at_load_have_names_and_leave_nothing(self):
        for name, code in (("fail_out_of_memory.txt", "out_of_memory_at_load"), ("fail_context_does_not_fit.txt", "context_does_not_fit"), ("fail_unsupported_option.txt", "unsupported_option")):
            with self.subTest(code):
                self.assertEqual(self.refused(make_request(self.work / name, fails=name), code, "out-" + code).code, code)
                self.assertIn(code, self.attempt()["outcome"])
                self.assertEqual((self.attempt()["server_logged"], self.attempt()["server_removed"]), ({"requests": 0, "output_tokens": None, "preemptions": None}, True))

    def test_what_breaks_during_the_run_never_scores(self):
        for name, behavior, outcome, failure in (
                ("memory", {"dies_after": 2}, "server_exited", "out_of_memory_while_running"), ("engine", {"engine_dies_after": 2}, "server_exited", "container_died"),
                ("cut", {"cuts_replies": True}, "harness_failed", None),
                ("changed", {"later": {"gpu_memory_utilization": "0.5"}}, "server_changed_during_the_run", None), ("restarted", {"starts_again_at": 3}, "server_changed_during_the_run", None),
                ("sampler", {"sampler": {"repetition_penalty": 1.1}}, "server_used_another_sampler", None), ("shortened", {"sampler": {"max_tokens": 12}}, "context_too_small", None),
                ("silent", {"silent": True}, "server_log_does_not_account_for_every_reply", None), ("uncounted", {"uncounted": True}, "server_log_does_not_account_for_every_reply", None)):
            with self.subTest(name):
                report = self.run_lane(make_request(self.work / ("model-" + name), **behavior), "out-" + name)
                self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"], report["server_failure"], report["server_removed"]), ("incomplete", None, outcome, failure, True))

    def test_any_other_sampler_setting_withholds_the_score(self):
        for name, behavior in (("stop_token_ids", {"sampler": {"stop_token_ids": [137, 234]}}), ("thinking", {"sampler": {"thinking_token_budget": 1}}), ("bad_words", {"sampler": {"bad_words": ["A", "B"]}}),
                               ("n", {"sampler": {"n": 2}}), ("structure", {"sampler": {"structured_outputs": "StructuredOutputsParams(json='{}')"}}), ("extra", {"sampler": {"extra_args": {"a": 1}}}),
                               ("unknown", {"sampler": {"new_field": None}}), ("missing", {"sampler_without": "extra_args"})):
            with self.subTest(name):
                report = self.run_lane(make_request(self.work / ("model-" + name), **behavior), "out-" + name)
                self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, "server_used_another_sampler"))

    def test_work_that_no_reply_explains_withholds_the_score_and_stays_visible(self):
        chat = "Received request chatcmpl-foreign: params: SamplingParams(%s), lora_request: None."
        for name, behavior, requests, tokens in (("tokens", {"also_generates": 12}, 4, 20), ("one token", {"also_generates": 1}, 4, 9), ("requests", {"also_logs": [chat] * 4}, 8, 8), ("both", {"also_logs": [chat] * 4, "also_generates": 12}, 8, 20),
                                                 ("one request", {"also_logs": [chat]}, 5, 8), ("another kind", {"also_logs": [chat.replace("chatcmpl", "cmpl")]}, 5, 8)):
            # The early check already sees a request of another kind, and may stop the run before the last reply. Here the final check has to find it by itself.
            with self.subTest(name), mock.patch.object(on_vllm, "early_problem", return_value=None):
                report = self.run_lane(make_request(self.work / ("model-" + name), **behavior), "out-" + name)
                self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, "server_logged_more_than_this_run"))
                found = report["accounting"]
                self.assertEqual((found["replies"], found["requests_logged"], found["reply_tokens"], found["tokens_counted"], report["summary"]["graded"]), (4, requests, 8, tokens, 4), "the diagnosis is kept")

    def test_a_request_of_another_kind_stops_the_run_after_the_first_replies(self):
        foreign = "Received request cmpl-foreign: params: SamplingParams(%s), lora_request: None."
        report = self.run_lane(make_request(self.work / "model", also_logs=[foreign], delay=0.3))
        self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, "server_logged_more_than_this_run"))
        self.assertGreater(report["summary"]["missing"], 0)
        self.assertGreater(report["accounting"]["requests_logged"], report["accounting"]["replies"], "the diagnosis is kept")

    def test_replies_that_are_not_shown_to_be_from_this_server_get_no_score(self):
        for name, behavior, outcome, known, models in (
                ("foreign", {"reply_ids": "foreign"}, "replies_are_not_from_this_server", 0, 1), ("all the same", {"reply_ids": "same"}, "replies_are_not_from_this_server", 0, 1),
                ("logged twice", {"logs_one_id": True}, "replies_are_not_from_this_server", 0, 1), ("same on both sides", {"reply_ids": "same", "logs_one_id": True}, "replies_are_not_from_this_server", 1, 1),
                ("other model", {"names_model": "other-model"}, "replies_name_another_model", 4, 1),
                ("no ID", {"reply_ids": "none"}, "replies_do_not_say_where_they_came_from", 0, 1), ("no model", {"names_model": None}, "replies_do_not_say_where_they_came_from", 4, 0)):
            with self.subTest(name):
                report = self.run_lane(make_request(self.work / ("model-" + name), **behavior), "out-" + name)
                self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, outcome))
                found = report["accounting"]
                self.assertEqual((found["replies"], found["requests_logged"], found["reply_tokens"], found["tokens_counted"]), (4, 4, 8, 8), "the totals alone show nothing")
                self.assertEqual((found["reply_ids_in_the_log"], found["models_named"], report["summary"]["graded"]), (known, models, 4), "the diagnosis is kept")

    def test_a_harness_that_is_not_known_to_save_the_id_is_refused(self):
        with mock.patch.dict(on_vllm.REPLY_ID):
            del on_vllm.REPLY_ID["evalscope"]
            self.refused(make_request(self.work / "model"), "saves the server's ID of each reply, and evalscope is not known to")
        self.assertFalse((self.state / "calls.jsonl").exists(), "Docker was asked something")

    def test_the_order_of_the_saved_replies_does_not_matter(self):
        harness = self.python.read_text()
        backwards = harness.replace('if Path(sys.argv[0]).with_name("fail").exists()', 'files[0].write_text("".join(reversed(files[0].read_text().splitlines(True))))\nif Path(sys.argv[0]).with_name("fail").exists()')
        self.assertNotEqual(harness, backwards)
        self.python.write_text(backwards)
        report = self.run_lane(make_request(self.work / "model"))
        self.assertEqual(self.saved("id"), self.logged_ids()[::-1])
        self.assertEqual((report["state"], report["summary"]["graded"], report["accounting"]["reply_ids_in_the_log"]), ("complete", 4, 4), report["attempts"])

    def test_saved_and_logged_ids_must_be_the_same_ones_and_each_once(self):
        def problem(logged, saved):
            text = "".join("Received request %s: params: SamplingParams(%s), lora_request: None.\n" % (name, machine.EvidenceTests.GOOD) for name in logged)
            return on_vllm.binding_problem({"model": {"label": "m"}}, text, saved)

        a, b, c = "chatcmpl-a", "chatcmpl-b", "chatcmpl-c"
        self.assertIsNone(problem([a, b, c], [(c, "m"), (a, "m"), (b, "m")]))
        for logged, saved in (([a, a, b], [a, b, b]), ([a, b], [a]), ([a], [a, b]), ([a, b], [a, c]), ([a, b, b], [a, b]), ([a, b], [a, b, b]), ([], [a]), ([a], ["a"])):
            with self.subTest(logged=logged, saved=saved):
                self.assertEqual(problem(logged, [(name, "m") for name in saved]), "replies_are_not_from_this_server")
        self.assertEqual(problem([a, b], [(a, "m"), (b, "M")]), "replies_name_another_model")
        for nothing in ([], [(None, "m")], [("", "m")], [(a, None)], [(a, "")], [(1, "m")], [(a, ["m"])]):
            with self.subTest(nothing):
                self.assertEqual(problem([a], nothing), "replies_do_not_say_where_they_came_from")

    def test_a_reply_without_a_proper_end_is_not_an_answer(self):
        for finish in (None, "abort"):
            with self.subTest(finish):
                report = self.run_lane(make_request(self.work / ("model-%s" % finish), finish=finish), "out-%s" % finish)
                self.assertEqual((report["state"], report["summary"]["graded"], report["summary"]["ungraded"], report["summary"]["scores"]), ("incomplete", 0, 4, None))

    def test_a_wrong_sampler_stops_the_run_after_the_first_replies(self):
        report = self.run_lane(make_request(self.work / "model", sampler={"temperature": 0.7}, delay=0.3))
        self.assertEqual(report["attempts"][0]["outcome"], "server_used_another_sampler")
        self.assertGreater(report["summary"]["missing"], 0)

    def test_the_early_look_ignores_a_line_that_is_still_being_written(self):
        line, request = "Received request chatcmpl-1: params: SamplingParams(%s), lora_request: None.\n" % machine.EvidenceTests.GOOD, {"limits": {"output_tokens_per_item": 64}}
        for end in range(len(line)):
            self.assertIsNone(on_vllm.early_problem(request, line + line[:end]))
        self.assertEqual(on_vllm.early_problem(request, line + line.replace("n=1", "n=2")), "server_used_another_sampler")
        self.assertEqual(on_vllm.early_problem(request, line[:50]), "server_log_does_not_account_for_every_reply")

    def test_replies_that_vllm_did_not_count_in_full_are_not_accounted_for(self):
        line = "Received request chatcmpl-1: params: SamplingParams(%s), lora_request: None.\n" % machine.EvidenceTests.GOOD
        state = 'vllm:generation_tokens_total{engine="0"} %d\n'
        request, items = {"limits": {"output_tokens_per_item": 64}}, [{"model_reply": True, "output_tokens": 5}, {"model_reply": False, "output_tokens": 9}, {"status": "missing"}]
        request, saved = {**request, "model": {"label": "m"}}, [("chatcmpl-1", "m")]
        self.assertIsNone(on_vllm.evidence_problem(request, line, state % 10, state % 15, items, saved))
        self.assertEqual(on_vllm.evidence_problem(request, line, state % 10, state % 14, items, saved), "server_log_does_not_account_for_every_reply")
        self.assertEqual(on_vllm.evidence_problem(request, line, state % 10, state % 16, items, saved), "server_logged_more_than_this_run")
        self.assertEqual(on_vllm.evidence_problem(request, line * 2, state % 10, state % 15, items, saved), "server_logged_more_than_this_run")
        self.assertEqual(on_vllm.evidence_problem(request, "", state % 10, state % 15, items, saved), "server_log_does_not_account_for_every_reply")
        self.assertEqual(on_vllm.evidence_problem(request, line, state % 10, "", items, saved), "server_log_does_not_account_for_every_reply")


class RegradeTests(Lane):
    """`rescore` before anything is graded. Only the harness's second pass and the authors' scorer are replaced."""

    def saved_as(self, report, record):
        lane.write_json_atomic(str(self.out / "report.json"), report)
        lane.write_json_atomic(str(self.out / "run.json"), record)

    def test_a_report_must_hold_the_settings_of_its_own_run(self):
        self.run_lane(make_request(self.work / "model"))
        self.assertTrue(self.regrade())
        (self.out / "rescore.json").unlink()
        honest, record = (lane._load(self.out / name) for name in ("report.json", "run.json"))

        def case(change, digest=True, together=True):
            """The changed report. The digest is made to fit, and run.json too, unless said otherwise."""
            report, saved = copy.deepcopy(honest), copy.deepcopy(record)
            change(report)
            if digest:
                report["identity_sha256"] = lane._digest(report["identity"])
            if together:
                saved.update(identity=report["identity"], identity_sha256=report["identity_sha256"])
            return report, saved

        def server(**values):
            return lambda report: report["identity"]["server"].update(values)

        def attached(report):
            report["identity"].update(port=None)
            report["identity"]["server"].update(mode="attach")
            report.update(evidence_tier="community_observation", requested_server=None)

        for name, (report, saved), message in (
                ("digest", case(lambda report: report.update(identity_sha256="0" * 64), digest=False), "digest of the settings"),
                ("settings without their digest", case(server(max_sessions=8), digest=False), "digest of the settings"),
                ("run.json was left as it was", case(server(max_sessions=8), together=False), "run.json holds other settings"),
                ("run.json has another digest", (honest, {**record, "identity_sha256": "0" * 64}), "run.json holds other settings"),
                ("run.json has other settings", (honest, {**record, "identity": {**record["identity"], "port": 1}}), "run.json holds other settings"),
                ("another start time", case(lambda report: report["attempts"][0].update(started_unix=1)), "run.json holds other attempts"),
                ("no start time", case(lambda report: report["attempts"][0].pop("started_unix")), "run.json holds other attempts"),
                ("no number", case(lambda report: report["attempts"][0].pop("number")), "run.json holds other attempts"),
                ("an unknown kind of evidence", case(lambda report: report.update(evidence_tier="other")), "whether Runner started the server"),
                ("one attempt less", case(lambda report: report.update(attempts=[])), "run.json holds other attempts"),
                ("said to be attached", case(server(mode="attach")), "whether Runner started the server"),
                ("said to be attached everywhere", case(attached), "whether Runner started the server"),  # but it left a server log
                ("no server that is known", case(server(mode="other")), "whether Runner started the server"),
                ("said to be llama.cpp", case(server(mode="managed")), "which engine ran"),
                ("no engine", case(lambda report: report.pop("engine")), "which engine ran"),
                ("another session limit", case(server(max_sessions=8)), "did not confirm the settings"),
                ("reuse that was not asked for", case(server(prefix_caching=True)), "must be the same as prompt_cache"),
                ("no room", case(server(context_tokens=512)), "server.context_tokens must be at least")):
            with self.subTest(name):
                self.saved_as(report, saved)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.regrade()
                self.assertFalse((self.out / "rescore.json").exists())

        DROP = object()
        # Both files agree, and still nobody can have started this run then, or reached a server there.
        for path, values, message in ((("attempts", 0, "started_unix"), (DROP, None, 0, -1, True, 1.0, "1"), "when it started"), (("identity", "port"), (None, 0, -1, 65536, True, 8000.0, "8000"), "server")):
            for value in values:
                with self.subTest(path[-1], value=value):
                    report, saved = copy.deepcopy(honest), copy.deepcopy(record)
                    for document in (report, saved):
                        place = document
                        for key in path[:-1]:
                            place = place[key]
                        if value is DROP:
                            place.pop(path[-1])
                        else:
                            place[path[-1]] = value
                        document["identity_sha256"] = lane._digest(document["identity"])
                    self.saved_as(report, saved)
                    with self.assertRaisesRegex(lane.HarnessError, "not what this run left behind.*" + message):
                        self.regrade()

        # What the server said, what was started and what became of it. Each change is made in the report and in run.json, as far as
        # that holds it, unless only one is named.
        def edit(path, value, only=None):
            report, saved = copy.deepcopy(honest), copy.deepcopy(record)
            for name, document in (("report", report), ("run.json", saved)):
                if only in (None, name) and (name == "report" or path[0] == "attempts"):
                    *way, last = path
                    for key in way:
                        document = document[key]
                    if value is DROP:
                        del document[last]
                    else:
                        document[last] = value(document[last]) if callable(value) else value
            return report, saved

        def option(name, value):
            return lambda options: [value if before == name else one for before, one in zip([None, *options], options)]

        attempt = ("attempts", 0)
        limit = ("settings", "max_sessions")
        for path, value, message in (
                *(((*attempt, state, *limit, key), value, "another server" if state == "server" else "did not confirm") for state in ("server", "server_after") for key in ("effective", "requested") for value in (1, None)),
                (("reported_server", *limit, "effective"), 1, "on another server"), (("reported_server",), None, "on another server"),
                ((*attempt, "server_after"), DROP, "does not hold 'server_after'"), (("cards",), DROP, "does not hold 'cards'"), (("cards",), None, "does not show the server"),
                (("operating_point", "sessions", "observed"), 1, "operating_point"), (("operating_point", "model", "weights_sha256_read_by_runner"), "0" * 64, "operating_point"),
                (("requested_server", "image"), "other", "requested_server"), (("requested_server", "arguments"), option("--max-model-len", "2048"), "requested_server"),
                (("requested_server", "arguments"), lambda options: [*options, "--max-num-seqs", "2"], "requested_server"),
                (("requested_server", "arguments"), lambda options: ["--enable-prefix-caching" if one == "--disable-prefix-caching" else one for one in options], "requested_server"),
                (("engine_image", "digest"), "other", "engine_image"), (("server_removed",), False, "server_removed"), (("server_failure",), "server_failed", "server_failure"),
                (("accounting",), None, "accounting"), (("accounting", "requests_logged"), 5, "accounting"), (("cards",), [], "names other cards"), (("cards", 0, "card"), 1, "names other cards"),
                ((*attempt, "outcome"), "replies_are_not_from_this_server", "did not finish"), ((*attempt, "outcome"), "cancelled", "did not finish"),
                ((*attempt, "number"), True, "one attempt"), ((*attempt, "number"), 3, "one attempt"), ((*attempt, "items_already_answered"), False, "one attempt"), ((*attempt, "items_already_answered"), 1, "one attempt"),
                ((*attempt, "asked"), False, "one attempt"), ((*attempt, "server_removed"), False, "one attempt"), ((*attempt, "server_logged", "output_tokens"), 1, "accounting"), ((*attempt, "server_logged", "requests"), 5, "accounting")):
            with self.subTest(path=path, value=value):
                self.saved_as(*edit(path, value))
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.regrade()
                for only in ("report", "run.json") if path[0] == "attempts" else ():
                    self.saved_as(*edit(path, value, only))
                    with self.assertRaisesRegex(lane.HarnessError, "run.json holds other attempts"):
                        self.regrade()
        self.saved_as(honest, {**record, "state": "incomplete"})
        with self.assertRaisesRegex(lane.HarnessError, "was completed"):
            self.regrade()

        for name, change in NOT_THAT_SERVER.items():
            with self.subTest(name):
                report, saved = copy.deepcopy(honest), copy.deepcopy(record)
                change(report)
                change(saved)
                self.saved_as(report, saved)
                with self.assertRaisesRegex(lane.HarnessError, "not what this run left behind"):
                    self.regrade()

        # Here everything that was asked for, and everything that the server was said to answer, is raised together. Only its log is left.
        report, saved = case(server(max_sessions=8))
        for document in (report, saved):
            for state in (document["attempts"][0]["server"], document["attempts"][0]["server_after"]):
                state["settings"]["max_sessions"].update(requested=8, effective=8)
                state["slots"] = 8
        report["reported_server"] = report["attempts"][0]["server"]
        report["requested_server"]["arguments"] = option("--max-num-seqs", "8")(report["requested_server"]["arguments"])
        report["operating_point"] = on_vllm.operating_point(report["identity"], report["reported_server"])
        self.saved_as(report, saved)
        with self.assertRaisesRegex(lane.HarnessError, "log names another session limit"):
            self.regrade()

        # The log itself: a request more, another sampler, another reply.
        self.saved_as(honest, record)
        log = self.out / "private/server.log"
        text = log.read_text()
        first = next(line for line in text.splitlines(True) if "Received request chatcmpl-" in line)
        for name, changed, message in (("one more", text + first, "accounted for|not from this server|replies_are_not"), ("one less", text.replace(first, "", 1), "accounting"),
                                       ("a warmer sampler", text.replace("temperature=0.0", "temperature=0.7", 1), "another_sampler"), ("another reply", text.replace(first, first.replace("chatcmpl-", "chatcmpl-x"), 1), "accounting")):
            with self.subTest(name):
                self.assertNotEqual(changed, text)
                log.write_text(changed)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.regrade()
        log.write_text(text)
        self.saved_as(honest, record)
        (self.out / "run.json").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "run.json holds other settings"):
            self.regrade()
        self.saved_as(honest, record)
        self.assertTrue(self.regrade())

    def test_the_check_reaches_the_other_servers_and_still_takes_their_honest_runs(self):
        own = plain.make_request(self.work)
        port = lane._free_port()
        with lane.leashed(lane.server_command(own, port), lane._base_env({}), self.work / "own.log", self.work):
            lane.run({**own, "model": {"label": "stand-in"}, "server": {"mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "fake"}},
                     self.work / "attached", self.cache, poll_seconds=0.05)
        lane.run(own, self.work / "managed", self.cache, poll_seconds=0.05)
        for name, other in (("attached", "managed"), ("managed", "attach")):
            with self.subTest(name):
                self.assertTrue(self.regrade(name))
                report, record = (lane._load(self.work / name / file) for file in ("report.json", "run.json"))
                report["identity"]["server"]["mode"] = other
                report["identity_sha256"] = lane._digest(report["identity"])
                lane.write_json_atomic(str(self.work / name / "report.json"), report)
                with self.assertRaisesRegex(lane.HarnessError, "run.json holds other settings"):
                    self.regrade(name)
                lane.write_json_atomic(str(self.work / name / "run.json"), {**record, "identity": report["identity"], "identity_sha256": report["identity_sha256"]})
                with self.assertRaisesRegex(lane.HarnessError, "whether Runner started the server"):
                    self.regrade(name)


def both(*path, value=None, drop=False):
    """A change in the server's state before the questions, after them and in the report, so that the three still agree."""
    def change(document):
        for state in (document["attempts"][0]["server"], document["attempts"][0]["server_after"], document.get("reported_server")):
            node = state
            for key in path[:-1] if state else ():
                node = node[key]
            if state and drop:
                del node[path[-1]]
            elif state:
                assert node[path[-1]] != value
                node[path[-1]] = value
    return change


def at_the_end(name, value):
    return lambda document: document["attempts"][0]["server_after"].update({name: value})


# WD-250. Each of these contradicts the request, the pinned container or the start, in a report whose digests all fit.
NOT_THAT_SERVER = {
    **{"%s other at the end" % name: at_the_end(name, value) for name, value in (
        ("chat_template_sha256", "9" * 64), ("build", "0.36.0"), ("context_tokens_per_slot", 8192), ("slots", 300), ("tokens_per_batch", 512), ("architecture", "Other"), ("engine", "llama.cpp"), ("compute_dtype", "float16"),
        ("kv_cache_dtype", "fp8"), ("weight_format", {"methods": ["awq"]}), ("served_model_sha256", "9" * 64), ("cards_reach_each_other", False), ("thinking_switch", False), ("kv_cache_tokens", 1), ("quantization_method", "fp8"),
        ("tokens_per_batch", None), ("chat_template_sha256", None), ("something", 1), ("placement", [{"card": 0, "name": "another card", "memory_mib": 21800}]))},
    **{"no %s" % name: both("settings", name, drop=True) for name in vllm.asked_for(SERVER)},
    "a setting more": lambda document: [state["settings"].update(other={"requested": 1, "effective": 1, "source": "x"}) for state in (document["attempts"][0]["server"], document["attempts"][0]["server_after"], document.get("reported_server")) if state],
    **{"%s changed everywhere" % name: (lambda document, name=name, value=value: [both("settings", name, side, value=value)(document) for side in ("requested", "effective")]) for name, value in (
        ("device", "cpu"), ("implementation", "transformers"), ("remote_code", True), ("reports_reuse", False), ("engine_version", "0.36.0"), ("image", "sha256:" + "a" * 64), ("model", "/other"), ("copies_and_stages", 2),
        ("sampler_defaults", "auto"), ("speculative_decoding", "x"), ("online_quantization", "x"), ("cards", 2), ("format", "float16"), ("context_tokens", 8192), ("max_sessions", 3), ("memory_share", 0.8), ("prefix_caching", True))},
    "engine changed everywhere": both("engine", value="llama.cpp"), "build unknown": both("build", value=None), "other build": both("build", value="0.36.0"), "other slots": both("slots", value=300),
    "other context": both("context_tokens_per_slot", value=8192), "weights in another method": both("quantization_method", value="awq"), "another number type": both("compute_dtype", value="float16")}

AWQ = {"format": "awq"}
AWQ_CONFIG = {"config": {"quantization": "auto_awq", "dtype": "torch.float16"}}


class CompareTests(Lane):
    """Two finished and regraded runs. The stand-in harness passes questions 0 and 3 of the four, whatever the server says."""

    def finished(self, name, server=None, tokenizer="{}", weights=b"weights", passes="i % 3 == 0", quantized=False, regraded=True, **behavior):
        request = make_request(self.work / ("model-" + name), server, **behavior)
        folder = Path(request["model"]["folder"])
        for file, content in (("tokenizer.json", tokenizer.encode()), ("model.safetensors", weights)):
            (folder / file).write_bytes(content)
            request["model"]["files"][file] = hashlib.sha256(content).hexdigest()
        if quantized:
            machine.with_config(request, quantization_config={"quant_method": "awq", "bits": 4})
        self.python.write_text((plain.FAKE_HARNESS % sys.executable).replace("i % 3 == 0", passes))
        report = self.run_lane(request, name)
        self.assertEqual(report["state"], "complete", report["attempts"])
        if regraded:
            self.assertTrue(self.regrade(name))
        return report

    def compare(self, *names, **options):
        return public_harness_compare.run(*(self.work / name for name in names), 0.05, 0.05, **options)

    def test_two_weight_formats_of_one_model(self):
        self.finished("full")
        self.finished("again")
        self.finished("awq", AWQ, tokenizer='{"a": 1}', weights=b"small", passes="i == 0", quantized=True, **AWQ_CONFIG)
        found = self.compare("full", "awq", repeat=self.work / "again")
        loose = found["metrics"]["prompt_level_loose"]
        self.assertEqual((loose["answers"], loose["difference"], loose["passed"], loose["verdict"]),
                         ({"both_right": 1, "both_wrong": 2, "gained": 0, "lost": 1}, -0.25, {"comparator": 2.0, "candidate": 1.0}, "unresolved"))
        self.assertEqual((found["same_model_file"], found["publishable"], found["weak_spots"]), (False, False, {"comparator": [], "candidate": []}))
        self.assertEqual((found["repeat"]["repeats"], found["repeat"]["metrics"]["prompt_level_loose"]["changed_share"]), ("comparator", 0.0))
        shown = found["vllm"]
        self.assertEqual(shown["weights"], {
            "comparator": {"format": "bfloat16", "described_by_the_model": None, "computes_in": "bfloat16", "kv_cache": "auto"},
            "candidate": {"format": "awq", "described_by_the_model": {"methods": ["awq"], "formats": [], "weight_types": ["int4"], "four_bit_floats": False}, "computes_in": "float16", "kv_cache": "auto"}})
        self.assertEqual((shown["model_files_that_differ"], shown["prompts_with_another_token_count"], shown["preemptions"]),
                         (["config.json", "model.safetensors", "tokenizer.json"], 0, {"comparator": 0, "candidate": 0}))
        self.assertEqual((shown["engine_image"]["digest"], shown["cards"][0]["driver_version"]), (vllm.load_pin()["digest"], "595.71.05"))
        self.assertEqual(shown["same_on_both"], {"build": "0.35.0", "chat_template_sha256": hashlib.sha256(b"{{ messages }}").hexdigest(), "context_tokens_per_slot": 4096, "slots": 2, "tokens_per_batch": 2048, "cards_reach_each_other": None})
        self.assertTrue(any("these files differ: config.json, tokenizer.json." in note for note in found["notes"]), found["notes"])
        self.assertNotIn(str(self.work), json.dumps(found))
        with self.assertRaisesRegex(lane.HarnessError, "not the same setup as either side"):  # other weights are no repeat
            self.finished("other", weights=b"other")
            self.compare("full", "awq", repeat=self.work / "other")

    def test_the_same_folder_twice_changes_nothing(self):
        for name in ("one", "two"):
            self.finished(name)
        found = self.compare("one", "two")
        self.assertEqual((found["same_model_file"], found["vllm"]["model_files_that_differ"], found["vllm"]["weights"]["comparator"]), (True, [], found["vllm"]["weights"]["candidate"]))
        self.assertFalse([note for note in found["notes"] if "model folders" in note or "these files" in note])
        self.finished("half", {"format": "float16"})  # one folder, computed in another number type
        found = self.compare("one", "half")
        self.assertEqual((found["same_model_file"], [side["computes_in"] for side in found["vllm"]["weights"].values()]), (True, ["bfloat16", "float16"]))
        self.assertTrue([note for note in found["notes"] if "model folders" in note])
        with self.assertRaisesRegex(lane.HarnessError, "cannot be compared with itself"):
            self.compare("one", "one")
        (self.work / "two/rescore.json").unlink()
        # A regrade that has not run is said beside the result. A caller that asks for a regraded run is refused as before.
        self.assertEqual([one["caveat"] for one in self.compare("one", "two")["caveats"]["candidate"]], ["regrade_missing"])
        with self.assertRaisesRegex(lane.HarnessError, "run `rescore` first"):
            public_harness_compare.load(self.work / "two", vllm=True)

    def test_one_folder_that_vllm_loaded_in_another_way_is_no_repeat(self):
        """WD-258. The files and every setting are the same, so a difference here would pass as the noise of a repeat."""
        self.finished("full")
        for name in ("awq", "again"):
            self.finished(name, AWQ, weights=b"small", quantized=True, **AWQ_CONFIG)
        found = self.compare("full", "awq", repeat=self.work / "again")
        self.assertEqual((found["repeat"]["repeats"], found["repeat"]["weak_spots"]), ("candidate", []))
        self.assertEqual(self.compare("awq", "again")["same_model_file"], True)
        for name, change, field in (("other-type", {"dtype": "torch.bfloat16"}, "compute_dtype"), ("other-method", {"quantization": "awq_marlin"}, "quantization_method"), ("other-cache", {"kv_cache_dtype": "fp8"}, "kv_cache_dtype")):
            self.world(logged=change)
            report = self.finished(name, AWQ, weights=b"small", quantized=True, **AWQ_CONFIG)
            self.assertEqual(report["identity"]["model"]["files"], lane._load(self.work / "awq/report.json")["identity"]["model"]["files"])
            with self.subTest(name):
                with self.assertRaisesRegex(lane.HarnessError, "not the same setup as either side.*candidate: .*different values for: " + field):
                    self.compare("full", "awq", repeat=self.work / name)
                for pair in (("awq", name), (name, "awq")):
                    with self.assertRaisesRegex(lane.HarnessError, "different values for: " + field):
                        self.compare(*pair)
                self.assertEqual(self.compare("full", name)["same_model_file"], False)  # another folder may be loaded in its own way
        self.world()
        report = lane._load(self.work / "awq/report.json")
        for field in ("architecture", "weight_format"):
            other = copy.deepcopy(report)
            other["reported_server"][field] = "other"
            self.assertEqual(on_vllm.unlike(report, other), [field])

    def test_servers_that_really_differed_are_refused(self):
        self.finished("full")
        for name, options, message in (("template", {"template": "{{ other }}"}, "chat_template_sha256"), ("sessions", {"server": {"max_sessions": 3}}, "differ in: server"),
                                       ("card", {"server": {"cards": [1]}}, "differ in: server"), ("memory", {"server": {"memory_share": 0.8}}, "differ in: server")):
            with self.subTest(name):
                self.finished(name, **options)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.compare("full", name)

    def test_nothing_but_the_folder_and_its_format_may_differ(self):
        one, two = self.finished("full", regraded=False), self.finished("awq", AWQ, weights=b"small", quantized=True, regraded=False, **AWQ_CONFIG)
        unfair = public_harness_compare.unfair
        self.assertIsNone(unfair(one, two))
        self.assertIsNone(unfair(one, copy.deepcopy(one), public_harness_compare._OTHER_DRAW))
        self.assertIn("model, server", unfair(one, two, public_harness_compare._OTHER_DRAW))

        def changed(*path, value):
            report = copy.deepcopy(two)
            node = report
            for key in path[:-1]:
                node = node[key]
            self.assertNotEqual(node[path[-1]], value)
            node[path[-1]] = value
            return report
        for path, value in ((("reported_server", "build"), "0.36.0"), (("reported_server", "chat_template_sha256"), "0" * 64), (("reported_server", "context_tokens_per_slot"), 8192), (("reported_server", "slots"), 4),
                            (("reported_server", "tokens_per_batch"), 512), (("reported_server", "cards_reach_each_other"), False), (("reported_server",), None), (("cards", 0, "driver_version"), "600.00"),
                            (("cards", 0, "name"), "NVIDIA GeForce RTX 3090"), (("identity", "server", "image_digest"), "sha256:" + "0" * 64), (("identity", "server", "context_tokens"), 8192),
                            (("identity", "server", "max_sessions"), 4), (("identity", "server", "memory_share"), 0.8), (("identity", "server", "cards"), [0, 1]), (("identity", "server", "prefix_caching"), True),
                            (("identity", "limits", "output_tokens_per_item"), 65), (("identity", "runner", "lane_sha256"), "0" * 64), (("identity", "harness"), {}), (("identity", "panel_id"), "other"),
                            (("evidence_tier",), "community_observation")):
            with self.subTest(path=path):
                self.assertIsNotNone(unfair(one, changed(*path, value=value)))
                self.assertIsNotNone(unfair(changed(*path, value=value), one))
        for bare in ({}, None):  # nothing proves that it was the same folder
            report = copy.deepcopy(one)
            report["identity"]["model"]["files"] = bare
            self.assertIn("same model file", unfair(report, copy.deepcopy(report), public_harness_compare._OTHER_DRAW))

    def test_another_engine_is_never_only_another_model(self):
        self.finished("full")
        own = self.work / "own"
        own.mkdir()
        lane.run(plain.make_request(own), self.work / "llama", self.cache, poll_seconds=0.05)
        self.assertTrue(self.regrade("llama"))
        for pair in (("full", "llama"), ("llama", "full")):
            with self.assertRaisesRegex(lane.HarnessError, "the engine differs too"):
                self.compare(*pair)

    def test_checks_that_do_not_know_vllm_keep_refusing_it(self):
        report = self.finished("full")
        for call in (lambda: public_harness_compare.load(self.work / "full"), lambda: public_harness_compare.load_with_parity(self.work / "full"),
                     lambda: public_harness_compare.check_curve(self.work / "full", self.work / "full2"), lambda: public_harness_compare.compare([report], [report], 0.05),
                     lambda: public_harness_load.run(self.work / "full", self.work / "full2", 0.05, 0.05)):
            with self.assertRaisesRegex(lane.HarnessError, "does not take runs on Runner's vLLM container yet"):
                call()

    def rewritten(self, name, *changes):
        """The same change in the report and in the record that `rescore` holds it against, as if a run had left both."""
        folder, documents = self.work / name, []
        for file in ("report.json", "run.json"):
            document = lane._load(folder / file)
            for change in changes:
                change(document)
            if document.get("operating_point"):
                document["operating_point"] = on_vllm.operating_point(document["identity"], document["reported_server"])
            documents.append(document)
        for file, document in zip(("report.json", "run.json"), documents):
            lane.write_json_atomic(str(folder / file), document)

    def test_a_run_from_before_the_number_type_was_recorded_is_regraded_and_not_compared(self):
        """WD-251. Such reports were complete when they were written. What nobody recorded is unknown, not wrong."""
        gone = both("compute_dtype", drop=True)
        self.finished("other", weights=b"other")
        self.finished("old")
        self.rewritten("old", gone)
        self.assertTrue(self.regrade("old"))
        for pair in (("old", "other"), ("other", "old")):
            with self.assertRaisesRegex(lane.HarnessError, "older Runner made this run and did not record which number type"):
                self.compare(*pair)
        kept = [(self.work / "old" / file).read_bytes() for file in ("report.json", "run.json")]
        half = {"only before": lambda document: document["attempts"][0]["server"].pop("compute_dtype"), "only after": lambda document: document["attempts"][0]["server_after"].pop("compute_dtype"),
                "not in the report": lambda document: document.get("reported_server", {}).pop("compute_dtype", None)}
        self.finished("half")
        whole = [(self.work / "half" / file).read_bytes() for file in ("report.json", "run.json")]
        for name, change in half.items():
            with self.subTest(name), self.assertRaisesRegex(lane.HarnessError, "not what this run left behind"):
                for file, content in zip(("report.json", "run.json"), whole):
                    (self.work / "half" / file).write_bytes(content)
                self.rewritten("half", change)
                self.regrade("half")
        for name in ("device changed everywhere", "engine changed everywhere", "no remote_code", "build other at the end"):  # being old excuses nothing else
            with self.subTest(name), self.assertRaisesRegex(lane.HarnessError, "not what this run left behind"):
                for file, content in zip(("report.json", "run.json"), kept):
                    (self.work / "old" / file).write_bytes(content)
                self.rewritten("old", NOT_THAT_SERVER[name])
                self.regrade("old")

    def test_what_came_from_the_log_is_held_against_the_log(self):
        """The same wrong value in every state, for a format whose number type the model chooses. Only the log can tell."""
        self.finished("awq", AWQ, quantized=True, **AWQ_CONFIG)
        whole = [(self.work / "awq" / file).read_bytes() for file in ("report.json", "run.json")]
        for name, value in (("compute_dtype", "bfloat16"), ("compute_dtype", None), ("kv_cache_dtype", "fp8"), ("tokens_per_batch", 512), ("architecture", "Other")):
            with self.subTest(name, value=value), self.assertRaisesRegex(lane.HarnessError, "log says something else about: " + name):
                for file, content in zip(("report.json", "run.json"), whole):
                    (self.work / "awq" / file).write_bytes(content)
                self.rewritten("awq", both(name, value=value))
                self.regrade("awq")

    def test_what_may_change_while_a_server_runs(self):
        """More memory in use, and a probe that failed at the end, are no other server."""
        self.finished("full")
        report = self.finished("other", weights=b"other")
        report["attempts"][0]["server_after"]["placement"][0]["memory_mib"] += 100
        report["attempts"][0]["server_after"]["thinking_switch"] = None
        self.assertIsNone(on_vllm.report_problem(report, lane.load_panel("ifbench-30-v1")))
        report["attempts"][0]["server_after"]["placement"][0]["memory_mib"] = 1
        self.assertIn("did not confirm", on_vllm.report_problem(report, lane.load_panel("ifbench-30-v1")))  # less than its weights

    def test_a_report_that_contradicts_itself_is_refused_although_its_regrade_fits(self):
        """Someone edits the report, and makes every digest fit. What the report itself holds still has to agree."""
        self.finished("full")
        self.finished("other", weights=b"other")
        folder = self.work / "other"
        honest, regrade = lane._load(folder / "report.json"), lane._load(folder / "rescore.json")
        DROP = object()
        attempt = ("attempts", 0)
        for path, value in (((*attempt, "server", "settings", "max_sessions", "effective"), 1), ((*attempt, "server_after", "settings", "format", "effective"), "float16"), ((*attempt, "server_after"), DROP),
                            ((*attempt, "server_removed"), False), ((*attempt, "outcome"), "cancelled"), ((*attempt, "server_logged", "requests"), 5), ((*attempt, "server_logged", "output_tokens"), 9), (("attempts",), []),
                            (("reported_server", "chat_template_sha256"), None), (("reported_server",), None), (("operating_point", "weight_format", "observed"), "awq"), (("engine_image", "digest"), "sha256:" + "0" * 64),
                            (("identity", "server", "image_digest"), "sha256:" + "0" * 64), (("identity", "server", "image_digest"), DROP), (("identity", "server", "format"), "float16"), (("identity", "server", "mode"), "managed"),
                            (("engine",), DROP), (("evidence_tier",), "community_observation"), (("identity", "model", "files"), {}), (("identity", "model", "label"), "another"), (("model_label",), "another"), (("cards",), []), (("cards", 0, "name"), "other"),
                            (("accounting",), None), (("accounting", "requests_logged"), 5), (("accounting", "reply_ids_in_the_log"), 3), (("accounting", "models_named"), 2), (("accounting", "reply_ids_sha256"), None),
                            (("accounting", "reply_ids_sha256"), "short"), (("server_removed",), None), (("requested_server", "arguments"), []), (("settings_not_used_by_the_engine",), {})):
            with self.subTest(path=path, value="dropped" if value is DROP else value):
                report = copy.deepcopy(honest)
                *way, last = path
                node = report
                for key in way:
                    node = node[key]
                if value is DROP:
                    del node[last]
                else:
                    self.assertNotEqual(node[last], value)
                    node[last] = value
                report["identity_sha256"] = lane._digest(report["identity"])
                lane.write_json_atomic(str(folder / "report.json"), report)
                lane.write_json_atomic(str(folder / "rescore.json"), {**regrade, "report_sha256": lane._digest(report), "identity_sha256": report["identity_sha256"]})
                with self.assertRaisesRegex(lane.HarnessError, "contradicts itself"):
                    self.compare("full", "other")
        for name, change in NOT_THAT_SERVER.items():
            with self.subTest(name):
                report = copy.deepcopy(honest)
                change(report)
                lane.write_json_atomic(str(folder / "report.json"), report)
                lane.write_json_atomic(str(folder / "rescore.json"), {**regrade, "report_sha256": lane._digest(report)})
                with self.assertRaisesRegex(lane.HarnessError, "contradicts itself"):
                    self.compare("full", "other")
        # Two places are changed together, so that they still agree with each other.
        for name, change, message in (
                ("a request more", lambda report: [part.update(**{key: 5}) for part, key in ((report["attempts"][0]["server_logged"], "requests"), (report["accounting"], "requests_logged"))], "not accounted for"),
                ("a token more", lambda report: [part.update(**{key: 9}) for part, key in ((report["attempts"][0]["server_logged"], "output_tokens"), (report["accounting"], "tokens_counted"))], "not accounted for"),
                ("no model file", lambda report: [report["identity"]["model"].update(files={}), report["operating_point"]["model"].update(weights_sha256_read_by_runner=vllm.weights_sha256({"files": {}}))], "which model")):
            with self.subTest(name):
                report = copy.deepcopy(honest)
                change(report)
                self.assertNotEqual(report, honest)
                report["identity_sha256"] = lane._digest(report["identity"])
                lane.write_json_atomic(str(folder / "report.json"), report)
                lane.write_json_atomic(str(folder / "rescore.json"), {**regrade, "report_sha256": lane._digest(report), "identity_sha256": report["identity_sha256"]})
                with self.assertRaisesRegex(lane.HarnessError, "contradicts itself: .*" + message):
                    self.compare("full", "other")
        lane.write_json_atomic(str(folder / "report.json"), honest)
        lane.write_json_atomic(str(folder / "rescore.json"), regrade)
        self.assertEqual(self.compare("full", "other")["items"], 4)


class StopTests(Lane):
    def press_when(self, ready):
        """Send this process one Ctrl-C as soon as `ready` holds."""
        done = threading.Event()

        def wait():
            while not done.wait(0.02):
                if ready():
                    return os.kill(os.getpid(), signal.SIGINT)
        thread = threading.Thread(target=wait, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(done.set)

    def test_ctrl_c_during_the_start_removes_the_container(self):
        self.press_when(lambda: any(name.startswith("container-") for name in self.left()))
        self.refused(make_request(self.work / "model", load_seconds=30), "interrupted while the server was starting")
        self.assertTrue(self.attempt()["server_removed"])

    def test_ctrl_c_during_the_run_keeps_the_replies_and_a_second_run_needs_a_new_folder(self):
        request = make_request(self.work / "model", delay=0.4)
        predictions = self.work / "out/private/harness/predictions/stand-in/ifbench_default.jsonl"
        self.press_when(lambda: predictions.is_file() and predictions.read_bytes().count(b"\n") >= 1)
        report = self.run_lane(request)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["scores"], report["server_removed"]), ("incomplete", "interrupted", None, True))
        self.assertTrue(report["summary"]["ungraded"] and report["summary"]["missing"], report["summary"])
        for resume in (True, False):
            with self.assertRaisesRegex(lane.HarnessError, "cannot be resumed; choose a new folder"):
                lane.run(request, self.out, self.cache, resume=resume)

    def test_a_killed_runner_takes_the_container_down(self):
        (self.work / "request.json").write_text(json.dumps(make_request(self.work / "model", load_seconds=30)))
        code = ("import json,sys\nfrom pathlib import Path\nfrom unittest import mock\nfrom infergrade import managed_vllm as v, public_harness as lane\n"
                "panel=json.loads(sys.argv[3]); home=Path(sys.argv[2])\n"
                "v.platform.system=lambda: 'Linux'; v.platform.machine=lambda: 'x86_64'\n"
                "for name,value in (('harness_home',home),('load_panel',panel),('readiness_problem',None),('competing_benchmark',False),('verify_prepared',{})): setattr(lane,name,lambda *a,_v=value,**k: _v)\n"
                "lane.run(json.load(open(sys.argv[1])),home.parent/'out',home.parent/'cache')\n")
        runner = subprocess.Popen([sys.executable, "-c", code, str(self.work / "request.json"), str(self.work / "home"), json.dumps(lane.load_panel("x"))],
                                  env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, stderr=subprocess.DEVNULL)
        try:
            self.wait(lambda: any(name.startswith("container-") for name in self.left()))
        finally:
            runner.kill()
            runner.wait()
        self.wait(lambda: self.left() == [])
        self.assertEqual(self.attempt()["outcome"], "running")
        self.assertGreater(self.attempt()["wall_seconds"], -1)

    def wait(self, wanted, seconds=20):
        deadline = time.monotonic() + seconds
        while not wanted():
            self.assertLess(time.monotonic(), deadline, self.left())
            time.sleep(0.1)

    def test_what_an_earlier_run_left_is_removed_and_nothing_else(self):
        self.cache.mkdir()
        owner = vllm.owner_of(self.cache)
        for name, value in (("ours", owner), ("mine", "another")):
            (self.state / ("container-" + name)).write_text(json.dumps({"labels": ["infergrade.vllm-lock=" + value], "pid": 2 ** 22 - 1, "cards": []}))
        report = lane.run(make_request(self.work / "model"), self.out, self.cache, poll_seconds=0.05)
        self.assertEqual((report["state"], self.left()), ("complete", ["container-mine"]))

    def test_a_container_that_cannot_be_removed_costs_the_score(self):
        def stay(line):
            if "items answered" in line:
                self.world(keeps_containers=True)
        with contextlib.redirect_stderr(io.StringIO()) as said:
            report = lane.run(make_request(self.work / "model", delay=0.1), self.out, self.cache, poll_seconds=0.02, say=stay)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["server_removed"], report["summary"]["scores"]), ("incomplete", "server_could_not_be_removed", False, None))
        self.assertIn("docker rm -f infergrade-vllm-", said.getvalue())
        self.world()
        self.assertTrue(vllm.clean_up(vllm.LOCK_LABEL, vllm.owner_of(self.cache)))


class Stranger(http.server.BaseHTTPRequestHandler):
    """A server that someone else runs. It says what the requested one would say, as far as it can."""

    def do_GET(self):
        body = json.dumps({"data": [{"id": "stand-in", "root": "/model", "max_model_len": 4096}]}).encode()
        self.server.asked.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class OtherServerTests(Lane):
    @contextlib.contextmanager
    def stranger(self, port=0):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Stranger)
        server.asked = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
            self.assertTrue(thread.is_alive())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_a_server_that_already_holds_the_port_is_never_asked(self):
        with self.stranger() as other, mock.patch.object(lane, "_free_port", return_value=other.server_address[1]):
            self.refused(make_request(self.work / "model"), "is taken")
            self.assertEqual(other.asked, [])
        self.assertNotIn("run", [call[0] for call in self.calls()])

    def test_a_server_that_takes_the_port_just_before_the_container_is_not_mistaken_for_it(self):
        self.world(run_fails="docker: Error response from daemon: driver failed programming external connectivity on endpoint x: Bind for 127.0.0.1:1 failed: port is already allocated", create_seconds=2)
        real, others = vllm.container, []

        @contextlib.contextmanager
        def raced(request, cards, port, *rest):
            with self.stranger(port) as other, real(request, cards, port, *rest) as server:
                others.append(other)
                yield server
        with mock.patch.object(vllm, "container", raced):
            error = self.refused(make_request(self.work / "model"), "cannot be used")
        self.assertIn("/v1/models", others[0].asked, "it did answer")
        self.assertNotIn("/v1/chat/completions", others[0].asked)
        self.assertEqual(error.code, "setting_not_as_requested")

    def test_an_attached_vllm_is_not_called_managed_and_is_left_running(self):
        model, port = machine.make_model(self.work / "model"), lane._free_port()
        log = (self.work / "attached.log").open("wb")
        self.addCleanup(log.close)
        server = subprocess.Popen([sys.executable, str(machine.HERE / "fake_vllm_server.py"), *vllm.serve_options({"model": model, "server": SERVER})], stdout=log, stderr=log,
                                  env={**os.environ, "FAKE_MODEL_DIR": model["folder"], "FAKE_HOST": "127.0.0.1", "FAKE_PORT": str(port)})
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)
        lane._wait_ready("http://127.0.0.1:%d/v1/models" % port, server, mock.Mock(reason=None), time.monotonic() + 20, lambda: None)
        request = {**make_request(self.work / "unused"), "model": {"label": "stand-in"}, "server": {"mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "stand-in"}}
        report = self.run_lane(request)
        self.assertEqual((report["state"], report["evidence_tier"], report["requested_server"]), ("complete", "community_observation", None))
        self.assertFalse({"operating_point", "engine", "server_removed"} & set(report))
        self.assertIsNone(server.poll())
        self.assertFalse((self.state / "calls.jsonl").exists(), "Docker was asked")


class LoadTests(unittest.TestCase):
    LINE = "(APIServer pid=7) INFO 12-09 09:14:00 [loggers.py:347] Engine 000: Avg prompt throughput: 3012.5 tokens/s, Avg generation throughput: 41.0 tokens/s, Running: %d reqs, Waiting: %d reqs, Finished: 1 reqs, GPU KV cache usage: 31.4%%\n"

    def test_the_load_is_read_from_vllms_own_count(self):
        def seen(*counts, full=4):
            return documents.running_at_once("".join(self.LINE % (count, 9) for count in counts).encode(), full)
        self.assertEqual(seen(1, 4, 4, 0, 2), {"most_at_once": 4, "share_of_time_at_full_load": 0.5})
        self.assertEqual(seen(2, 2), {"most_at_once": 2, "share_of_time_at_full_load": 0.0}, "waiting requests do not count")
        self.assertEqual(seen(), {"most_at_once": 0, "share_of_time_at_full_load": None}, "no line is no proof")


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealHarnessTests(machine.Host):
    """The real EvalScope with its real grading, against the stand-in server."""

    def setUp(self):
        super().setUp()
        self.cache = lane.default_cache()
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patch = mock.patch.object(lane, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

    def documents(self, name, load=4, cap=64, places=4, server=None, quantization_config=None, **behavior):
        if not (lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache) / "scorers/longbench_v2/data.json").is_file():
            self.skipTest("needs `prepare --data longbench_v2`")
        request = make_request(self.work / name, {"context_tokens": 49152, "max_sessions": places, **(server or {})}, "longbench-v2-docs-24-v1", cap, letters=True, characters_per_token=3, delay=0.3, **behavior)
        if quantization_config:
            machine.with_config(request, quantization_config=quantization_config)
        report = lane.run({**request, "concurrency": load}, self.work / ("out-" + name), self.cache, poll_seconds=0.1)
        self.assertEqual((self.left(), report["server_removed"]), ([], True))
        return report

    def test_an_ordinary_panel_from_launch_to_regrade(self):
        report = lane.run(make_request(self.work / "model"), self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"], report["attempts"][0]["server_logged"]["requests"]), ("complete", 30, 30), report["attempts"])
        again = lane.rescore(self.work / "out", self.cache)
        self.assertEqual((again["harness_regrade_identical"], again["authors_scorer_identical"]), (True, True))
        # The next run is the same model in another weight format. Its grading is real too.
        lane.run(machine.with_config(make_request(self.work / "awq", AWQ, **AWQ_CONFIG), quantization_config={"quant_method": "awq", "bits": 4}), self.work / "out-awq", self.cache, poll_seconds=0.1)
        lane.rescore(self.work / "out-awq", self.cache)
        found = public_harness_compare.run(self.work / "out", self.work / "out-awq", 0.05, 0.05)
        self.assertEqual((found["items"], found["vllm"]["prompts_with_another_token_count"], found["replies_that_differ"], [answer["difference"] for answer in found["metrics"].values()]), (30, 0, 0, [0.0, 0.0]))
        self.assertEqual(report["cards"], [{"card": 0, "name": "NVIDIA GeForce RTX 4090", "driver_version": "595.71.05"}])

    def test_both_harnesses_keep_the_ids_that_tie_a_reply_to_its_server(self):
        for panel, size in (("mmlu-pro-28-v1", 28), ("ifbench-30-v1", 30)):
            for ids, outcome, known in ((None, "finished", size), ("foreign", "replies_are_not_from_this_server", 0)):
                with self.subTest(panel=panel, ids=ids):
                    name = "%s-%s" % (panel, ids)
                    report = lane.run(make_request(self.work / name, panel=panel, letters=True, reply_ids=ids), self.work / ("out-" + name), self.cache, poll_seconds=0.1)
                    self.assertEqual((report["attempts"][0]["outcome"], report["accounting"]["reply_ids_in_the_log"], report["accounting"]["models_named"], report["summary"]["graded"]), (outcome, known, 1, size))
                    self.assertEqual((report["state"], report["summary"]["scores"] is None), ("incomplete" if ids else "complete", bool(ids)))
                    self.assertNotIn("chatcmpl-", (self.work / ("out-" + name) / "report.json").read_text())

    def test_two_weight_formats_on_documents_at_one_load(self):
        self.documents("full")
        request = {"server": AWQ, "quantization_config": {"quant_method": "awq", "bits": 4}, **AWQ_CONFIG}
        self.documents("awq", **request)
        for name in ("full", "awq"):
            lane.rescore(self.work / ("out-" + name), self.cache)
        found = public_harness_compare.run(self.work / "out-full", self.work / "out-awq", 0.05, 0.05)
        (answer,) = found["metrics"].values()
        self.assertEqual((found["items"], answer["difference"], answer["verdict"], found["vllm"]["prompts_with_another_token_count"], found["vllm"]["weights"]["candidate"]["format"]), (24, 0, "withheld", 0, "awq"))

    def test_documents_at_the_chosen_load(self):
        report = self.documents("model")
        self.assertEqual((report["state"], report["summary"]["graded"]), ("complete", 24), report["attempts"])
        load = report["load"]
        self.assertEqual((load["concurrency"], load["most_at_once"], load["prompt_cache"], load["reused_input_tokens"]), (4, 4, False, 0))
        again = lane.rescore(self.work / "out-model", self.cache)
        self.assertTrue(again["harness_regrade_identical"], again)
        self.assertTrue(0 < again["metrics"]["accuracy"]["run"] < 24 - load["answers_not_read"] < 24, "right, wrong and unreadable replies are all there")
        log = self.work / "out-model/private/server.log"
        saved = log.read_bytes()
        for shown, together, message in ((3, False, "does not say what its saved logs say"), (3, True, "no score: load_was_not_reached"), (9, True, "no score: server_did_more")):
            with self.subTest(shown=shown, together=together):
                log.write_bytes(saved.replace(b"Running: 4 reqs", b"Running: %d reqs" % shown))
                if together:  # the report was made to fit
                    seen = documents.running_at_once(log.read_bytes(), 4)
                    lane.write_json_atomic(str(self.work / "out-model/report.json"), {**report, "load": {**load, **seen}})
                with self.assertRaisesRegex(lane.HarnessError, message):
                    lane.rescore(self.work / "out-model", self.cache)
        # With the load left out or emptied there is nothing to check, so that must not pass either.
        unseen = {**load, "most_at_once": None, "share_of_time_at_full_load": None}
        for shown in (4, 9):
            log.write_bytes(saved.replace(b"Running: 4 reqs", b"Running: %d reqs" % shown))
            for name, kept in (("left out", {key: value for key, value in report.items() if key != "load"}), ("null", {**report, "load": None}),
                               ("not seen", {**report, "load": unseen}), ("said to be attached", {**report, "load": unseen, "evidence_tier": "community_observation"})):
                with self.subTest(shown=shown, load=name):
                    lane.write_json_atomic(str(self.work / "out-model/report.json"), kept)
                    with self.assertRaisesRegex(lane.HarnessError, "does not say what its saved logs say"):
                        lane.rescore(self.work / "out-model", self.cache)

    def test_a_higher_load_is_not_hidden_by_changing_what_was_asked_for(self):
        """With the real scorer: these were once graded without a word."""
        self.documents("model", places=8)
        out = self.work / "out-model"
        self.assertTrue(lane.rescore(out, self.cache)["harness_regrade_identical"])
        log = out / "private/server.log"
        log.write_bytes(log.read_bytes().replace(b"Running: 4 reqs", b"Running: 6 reqs"))
        honest, record = (lane._load(out / name) for name in ("report.json", "run.json"))
        for name, asked, limit, together, message in (("report only", 6, 8, False, "run.json holds other settings"), ("more than fit", 6, 4, True, "max_sessions must be at least concurrency"),
                                                      ("as it was", 4, 8, True, "no score: server_did_more_at_once_than_asked")):
            with self.subTest(name):
                report, saved = copy.deepcopy(honest), copy.deepcopy(record)
                report["identity"]["concurrency"], report["identity"]["server"]["max_sessions"] = asked, limit
                report["identity_sha256"] = lane._digest(report["identity"])
                report["load"].update(documents.running_at_once(log.read_bytes(), asked), concurrency=asked)
                if together:
                    saved.update(identity=report["identity"], identity_sha256=report["identity_sha256"])
                lane.write_json_atomic(str(out / "report.json"), report)
                lane.write_json_atomic(str(out / "run.json"), saved)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    lane.rescore(out, self.cache)

    def test_a_load_that_was_never_reached_gets_no_score(self):
        for name, behavior in (("queues", {"contexts_that_fit": 2}), ("mute", {"no_statistics": True})):
            with self.subTest(name):
                report = self.documents(name, **behavior)
                self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["graded"], report["summary"]["scores"], report["load"]["most_at_once"]),
                                 ("incomplete", "load_was_not_reached", 24, None, 2 if name == "queues" else 0))

    def test_a_log_that_shows_more_at_once_than_was_asked_gets_no_score(self):
        line = "INFO Avg generation throughput: 14.7 tokens/s, Running: %d reqs, Waiting: 0 reqs"
        for shown, places, outcome in ((9, 4, "server_did_more_at_once_than_asked"), (5, 8, "server_did_more_at_once_than_asked"), (4, 8, "finished")):
            with self.subTest(shown=shown, places=places):
                report = self.documents("shows-%d" % shown, places=places, no_statistics=True, also_logs=[line % shown])
                self.assertEqual((report["attempts"][0]["outcome"], report["summary"]["graded"], report["summary"]["scores"] is None, report["load"]["most_at_once"]),
                                 (outcome, 24, outcome != "finished", shown))


if __name__ == "__main__":
    unittest.main()
