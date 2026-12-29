import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infergrade import ifbench_cell as pilot

ROWS = [{"key": str(i), "prompt": "private-question-%s" % i, "instruction_id_list": ["rule"], "kwargs": [{"n": i}]}
        for i in range(300)]
FIXTURE_ANSWER = "private-answer"


def hardware(index):
    cards = ["0"]
    proof = {"mode": "managed", "pid": 123, "added_mb": {k: 12001 for k in cards},
             "server": {"build": "b13368-test", "gpu_layers_total": 30, "gpu_layers_offloaded": 30,
                        "slots": 1, "context_tokens_per_slot": 49152, "chat_template_sha256": "a" * 64,
                        "served_model_sha256": "b" * 64, "thinking_switch": True, "prompt_without_switch": "same_as_on"}}
    text = "offloaded 30/30 layers to GPU\n" + "".join("CUDA%s model buffer size = 12000 MiB\n" % k for k in cards)
    return proof, text


def exchange(req, row):
    generation = pilot.lane.generation_config(req)
    generation.pop("timeout")
    body = dict(model=req["model"]["label"], messages=[{"role": "user", "content": row["prompt"]}],
                **generation.pop("extra_body"), **generation)
    reply = {"usage": {"prompt_tokens": 5, "completion_tokens": 3},
             "choices": [{"message": {"content": FIXTURE_ANSWER, "reasoning_content": "hidden"}, "finish_reason": "stop"}]}
    return body, reply


def synthetic(folder, req, panel, rows, home, index, prior, expected, deadline, entry, end=300):
    from test_public_harness_saved_log import log_of
    proof, log = hardware(index)
    entry["proof"] = proof
    first = entry["reservation"]["carried"]
    entry["calls"] = end - first
    used = pilot.lane.sampler(req)
    used["temp"] = used.pop("temperature")
    log += log_of([3] * entry["calls"], chain="logits -> top-k -> top-p -> temp-ext -> dist", **used)
    (folder / "server.log").write_text(log)
    (folder / "harness.log").write_text("redact-local-path /home/private")
    (folder / "dataset").mkdir()
    pilot.lane._write_rows(folder / "dataset", rows)
    predictions, reviews = [], []
    for i, row in enumerate(rows[:end]):
        body, reply = exchange(req, row)
        if i >= first:
            (folder / "wire" / ("%03d.json" % i)).write_text(json.dumps({"body": body, "reply": reply, "template_tokens": 5}))
        message = {"role": "assistant", "content": [{"type": "reasoning", "reasoning": "hidden"},
                                                     {"type": "text", "text": FIXTURE_ANSWER}]}
        both = {"index": i, "messages": body["messages"] + [message]}
        output = {"usage": {"input_tokens": 5, "output_tokens": 3}, "time": 0.001,
                  "choices": [{"stop_reason": "stop", "message": message}]}
        predictions.append(dict(both, metadata=row, model_output=output))
        if end == 300:
            reviews.append(dict(both, sample_score={"sample_metadata": row,
                "score": {"status": "success", "value": {m: float(i % 2) for m in pilot.METRICS}}}))
    for kind, values in (("predictions", predictions), ("reviews", reviews)):
        path = folder / "harness" / kind / req["model"]["label"] / "ifbench_default.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(v) + "\n" for v in values))
    return "finished" if end == 300 else "interrupted"


@unittest.skipUnless(hasattr(pilot.os, "geteuid"), "POSIX private output required")
class Cell(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        definition = pilot.plans.plan(pilot.plans.IFBENCH)
        self.req = dict(definition["job"], model={"label": pilot.plans.SPARK},
                        server={"mode": "managed", "gpu_layers": 99},
                        sampler=definition["sampler"], seed=1)
        self.panel = dict(pilot.lane.load_panel("ifbench-30-v1"), item_ids=[r["key"] for r in ROWS])
        self.grades = [{m: float(i % 2) for m in pilot.METRICS} for i in range(300)]
        self.authors = {m: [g[m] for g in self.grades] for m in pilot.METRICS}

    def step(self, execute=synthetic):
        with patch.object(pilot.lane, "_regrade_evalscope", return_value=self.grades), \
             patch.object(pilot.lane, "_authors_grades", return_value=self.authors):
            return pilot._advance(self.root, self.req, {}, self.root, self.panel, ROWS, execute)

    def test_resume(self):
        first = self.step(lambda *args: synthetic(*args, end=5))
        self.assertEqual((first["answered"], first["strict_passed"]), (5, None))
        result = self.step()
        self.assertEqual(result["strict_passed"], 150)
        self.assertEqual(result["attempts"], 2)
        self.assertGreaterEqual(result["seconds_charged"], 2)
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(result, self.step(self.fail))

    def test_disagreement_persists(self):
        self.authors["prompt_level_strict"][0] = 1.0
        self.assertEqual(self.step()["state"], "refused")
        self.authors["prompt_level_strict"][0] = 0.0
        self.assertIsNone(self.step()["strict_passed"])
        self.assertEqual(pilot.read(self.root / "regrade.json")["state"], "disagreement")

    def test_prior_grade_is_immutable(self):
        def interrupted(*args):
            synthetic(*args)
            return "failed"

        def changed(*args):
            synthetic(*args)
            path, = (args[0] / "harness/reviews").rglob("*.jsonl")
            records = path.read_text().splitlines()
            row = json.loads(records[0])
            row["sample_score"]["score"]["value"]["prompt_level_strict"] = 1.0
            records[0] = json.dumps(row)
            path.write_text("\n".join(records))
            return "finished"

        self.assertEqual(self.step(interrupted)["state"], "incomplete")
        with self.assertRaisesRegex(pilot.Refused, "carried grade"):
            self.step(changed)

    def test_ambiguous_draw_cannot_repeat(self):
        def interrupted(folder, *args):
            (folder / "wire/000.json").write_text(json.dumps({"body": {"prompt": FIXTURE_ANSWER}}))
            return "deadline"

        for adapter in (interrupted, self.fail):
            with self.assertRaisesRegex(pilot.Refused, "wire history"):
                self.step(adapter)
        receipt = pilot.read(self.root / "attempts/try1/receipt.json")
        self.assertGreaterEqual(receipt["seconds"], 1)
        cost = pilot.interrupted_cost(self.root, self.req, {}, self.panel, ROWS)
        self.assertEqual(cost["seconds_charged"], receipt["seconds"])
        self.assertIsNone(cost["answered"])
        self.assertNotIn(FIXTURE_ANSWER, json.dumps(cost))
        (self.root / "attempts/try1/private/wire/000.json").write_text("{}")
        with self.assertRaises(pilot.Refused):
            pilot.interrupted_cost(self.root, self.req, {}, self.panel, ROWS)

    def test_protocol_drift(self):
        for change in ("sampler", "template", "pid"):
            self.root = self.root / change
            def drift(folder, *args):
                synthetic(folder, *args, end=1)
                if change == "sampler":
                    log = folder / "server.log"
                    log.write_text(log.read_text().replace("params:", "params: typ_p = 0.5,"))
                elif change == "template":
                    path = folder / "wire/000.json"
                    pilot.save(path, dict(pilot.read(path), template_tokens=4))
                else:
                    args[-1]["proof"]["added_mb"]["0"] = 0
                return "interrupted"

            with self.subTest(change=change), self.assertRaises(pilot.Refused):
                self.step(drift)

    def test_admission_remains_closed(self):
        with self.assertRaisesRegex(pilot.Refused, "pending"):
            pilot._admitted_executor()

    def test_regrade_noop_cannot_inherit_reviews(self):
        self.step()
        private = self.root / "attempts/try1/private"
        scratch = self.root / "scratch"
        scratch.mkdir()
        identity = dict(self.req, generation=pilot.lane.generation_config(self.req))
        with patch.object(pilot.lane, "read_rows", return_value=ROWS), \
             patch.object(pilot.lane, "_offline"), patch.object(pilot.lane, "_closed_base", return_value="unused"), \
             patch.object(pilot.lane, "harness_command", return_value=[]):
            grades = pilot.lane._regrade_evalscope(self.root, private, scratch, self.panel,
                                                   pilot.plans.SPARK, identity, fresh_reviews=True)
        self.assertFalse(any(grades))

    def test_shared_or_foreign_root_never_written(self):
        home = self.root
        for mode in (0o755, 0o710, 0o704):
            self.root = home / str(mode)
            self.root.mkdir()
            self.root.chmod(mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(pilot.Refused, "private"):
                self.step(lambda *args: synthetic(*args, end=1))
            self.assertEqual(list(self.root.iterdir()), [])
        self.root = home / "foreign"
        self.root.mkdir(mode=0o700)
        with patch.object(pilot.os, "geteuid", return_value=self.root.stat().st_uid + 1), \
                self.assertRaisesRegex(pilot.Refused, "private"):
            self.step(self.fail)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_deleted_disagreement_never_regrades(self):
        self.authors["prompt_level_strict"][0] = 1.0
        self.assertEqual(self.step()["state"], "refused")
        record = self.root / "regrade.json"
        record.unlink()
        self.authors["prompt_level_strict"][0] = 0.0
        result = self.step(self.fail)
        self.assertEqual(result["state"], "refused")
        self.assertIsNone(result["strict_passed"])
        self.assertFalse(record.exists())

    def test_interrupted_before_first_regrade_file(self):
        original = pilot.save
        record = self.root / "regrade.json"

        def crash(path, value):
            if path == record:
                raise OSError("simulated interruption")
            original(path, value)

        with patch.object(pilot, "save", side_effect=crash):
            self.assertEqual(self.step()["state"], "refused")
        self.assertFalse(record.exists())
        self.assertEqual(self.step(self.fail)["state"], "refused")
        self.assertFalse(record.exists())

    def test_completed_score_requires_original_verdict(self):
        self.assertEqual(self.step()["strict_passed"], 150)
        record = self.root / "regrade.json"
        pilot.save(record, dict(pilot.read(record), authors="changed"))
        self.assertEqual(self.step(self.fail)["state"], "refused")
        record.unlink()
        self.assertEqual(self.step(self.fail)["state"], "refused")
        self.assertFalse(record.exists())

    def patch(self, obj, key, **options):
        patcher = patch.object(obj, key, **options)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_execute_interrupted_on_first_delivery_without_opening_sockets(self):
        # Exercise actual booking, launch arguments, observation, relay, flush, exit and resume.
        from test_public_harness_saved_log import log_of
        import contextlib
        from unittest import mock
        proof, startup = hardware(0)
        req = self.req
        req["server"].update(binary="/inert/server", context_tokens=49152)
        req["model"]["path"] = "/inert/model"
        self.panel["panel_id"] = pilot.plans.IFBENCH
        body, reply = exchange(req, ROWS[0])
        folder = self.root / "attempts" / "try1/private"
        launched = []

        def launch(cmd, env, log, cwd):
            launched.append((cmd, env))
            log.write_text(startup if len(launched) == 1 else "harness")
            return contextlib.nullcontext(mock.Mock(poll=lambda: None))

        def deliver():
            used = pilot.lane.sampler(req)
            used["temp"] = used.pop("temperature")
            log = log_of([3], chain="logits -> top-p -> temp-ext -> dist", **used)
            (folder / "server.log").write_text(startup + log)
            self.assertEqual(gate.forward(json.dumps(body).encode()), answer.read.return_value)
            pred = folder / "harness/predictions" / req["model"]["label"] / "ifbench_default.jsonl"
            pred.parent.mkdir(parents=True)
            choice = {"message": {"content": [{"type": "reasoning", "reasoning": "hidden"},
                                              {"type": "text", "text": FIXTURE_ANSWER}]}, "stop_reason": "stop"}
            output = {"choices": [choice], "usage": {"input_tokens": 5, "output_tokens": 3}, "time": 0.001}
            pred.write_text(json.dumps({"index": 0, "messages": body["messages"], "metadata": ROWS[0],
                                        "model_output": output}) + "\n")
            stop.reason = "interrupted"

        stop = mock.Mock(reason=None)
        gate = mock.Mock(server_port=321, handle_request=deliver)
        self.patch(pilot, "Gate", return_value=contextlib.nullcontext(gate))
        self.patch(pilot.lane, "_Stop", return_value=contextlib.nullcontext(stop))
        self.patch(pilot.lane, "_free_port", return_value=123)
        self.patch(pilot.lane, "check_files")
        self.patch(pilot.lane, "competing_benchmark", return_value=False)
        self.patch(pilot, "cards", return_value={"0": "GPU-test"})
        self.patch(pilot, "gpu_memory", return_value=proof["added_mb"])
        self.patch(pilot, "owner", return_value=123)
        self.patch(pilot.lane, "_wait_ready")
        self.patch(pilot, "room")
        self.patch(pilot.lane, "leashed", side_effect=launch)
        self.patch(pilot.lane, "_http_json", side_effect=[
            {"build_info": "b13368-test", "total_slots": 1, "chat_template": "test",
             "default_generation_settings": {"n_ctx": 49152}},
            {"data": [{"id": pilot.plans.SPARK}]},
            {"prompt": "off"}, {"prompt": "on"}, {"prompt": "on"},
            {"prompt": "x"}, {"tokens": [0] * 5}])
        answer = self.patch(pilot.http.client, "HTTPConnection").return_value.getresponse.return_value
        answer.status = 200
        answer.read.return_value = json.dumps(reply).encode()
        row = self.step(pilot._managed_execute)
        marker = pilot.read(folder / "wire-progress.json")
        self.assertEqual(marker["saved_replies"], 1)
        self.assertFalse(marker["closed"] or marker["resume_authorized"])
        self.assertEqual(marker["chain_sha256"], pilot.digest([
            pilot.digest(pilot.read(folder / "start.json")), 0, pilot.sha(folder / "wire/000.json")]))
        self.assertEqual((row["answered"], row["state"]), (1, "incomplete"))
        self.assertEqual(launched[0][0], pilot.lane.server_command(req, 123))
        self.assertEqual(launched[0][1]["CUDA_VISIBLE_DEVICES"], "GPU-test")
        cmd = launched[1][0]
        self.assertEqual(json.loads(cmd[cmd.index("--generation-config") + 1]), pilot.lane.generation_config(req))
        self.assertNotIn("--use-cache", cmd)
        self.assertEqual(row["separate_reasoning"], 1)

    def test_foreign_or_extra_model_not_accepted(self):
        for labels in (["other"], [pilot.plans.SPARK, "other"]):
            with patch.object(pilot.lane, "_http_json", side_effect=[
                    {}, {"data": [{"id": label} for label in labels]}]):
                seen = pilot.lane.observe_server("unused", self.req, None)
            self.assertIsNone(seen["served_model_sha256"])
        _, reply = exchange(self.req, ROWS[0])
        with self.assertRaisesRegex(pilot.Refused, "response model"):
            pilot.response(dict(reply, model="other"))

    def test_duplicate_key_or_oversize_never_sent(self):
        body, _ = exchange(self.req, ROWS[0])
        raw = json.dumps(body).encode()
        (self.root / "wire").mkdir()
        with patch.object(pilot.http.client, "HTTPConnection") as client, \
                patch.object(pilot.lane, "_http_json", side_effect=[{"prompt": "x"}, {"tokens": [0] * 16385}]):
            for request in (b'{"seed":42,' + raw[1:], raw):
                with self.assertRaises(pilot.Refused):
                    pilot.forward(request, self.req, ROWS, 0, 123, self.root)
            client.assert_not_called()
            self.assertFalse(list((self.root / "wire").iterdir()))

    def test_offline_regrade_commands_on_saved_predictions(self):
        # Exercise both real command builders and readers. Only child outputs are simulated.
        self.panel["panel_id"] = pilot.plans.IFBENCH
        stages = []

        def offline(command, env, scratch, failure):
            if "--rerun-review" in command:
                stages.append("evalscope")
                saved = scratch / "harness"
                self.assertFalse((saved / "reviews").exists())
                pred, = (saved / "predictions").rglob("*.jsonl")
                reviews = saved / "reviews" / pilot.plans.SPARK / pred.name
                reviews.parent.mkdir(parents=True)
                with reviews.open("w") as stream:
                    for i, row in enumerate(pilot.lane._jsonl(pred)):
                        score = dict(status="success", value=self.grades[i])
                        metadata = dict(ROWS[i], kwargs=[]) if corrupt == "kwargs" else ROWS[i]
                        record = dict(index=i, messages=row["messages"],
                                      sample_score=dict(sample_metadata=metadata, score=score))
                        stream.write(json.dumps(record) + "\n")
            else:
                stages.append("authors")
                self.assertIn("run_eval.py", command[1])
                self.assertEqual(pilot.lane._jsonl(scratch / "replies.jsonl"),
                                 [dict(prompt=row["prompt"], response=FIXTURE_ANSWER) for row in ROWS])
                (scratch / "official").mkdir()
                for name in ("loose", "strict"):
                    path = scratch / "official" / f"replies-eval_results_{name}.jsonl"
                    path.write_text("".join(json.dumps(dict(
                        prompt=row["prompt"], response=FIXTURE_ANSWER, instruction_id_list=row["instruction_id_list"],
                        follow_instruction_list=[bool(i % 2)], follow_all_instructions=bool(i % 2)))
                        + "\n" for i, row in enumerate(ROWS)))

                    if corrupt == "malformed" and name == "strict":
                        path.write_bytes(b"bad JSON\n" + path.read_bytes())
                    elif corrupt == "duplicate" and name == "loose":
                        path.write_bytes(path.read_bytes().replace(b'{"prompt":', b'{"response":"other","prompt":', 1))
                    elif corrupt == "scalar" and name == "strict":
                        path.write_bytes(b"null\n" + path.read_bytes())

        with patch.object(pilot.lane, "_offline", side_effect=offline), \
                patch.object(pilot.lane, "read_rows", return_value=ROWS), \
                patch.object(pilot.lane, "_closed_base", return_value="http://127.0.0.1:9/v1"):
            for corrupt in ("clean", "kwargs", "malformed", "duplicate", "scalar"):
                with self.subTest(corrupt=corrupt):
                    stages.clear()
                    folder = self.root / corrupt
                    result = pilot._advance(folder, self.req, {}, self.root, self.panel, ROWS, synthetic)
                    self.assertEqual(stages, ["evalscope"] if corrupt == "kwargs" else ["evalscope", "authors"])
                    if corrupt == "clean":
                        self.assertEqual(result["strict_passed"], 150)
                    else:
                        self.assertEqual(result["state"], "refused")
                        self.assertIsNone(result["strict_passed"])
                        stages.clear()
                        self.assertEqual(pilot._advance(folder, self.req, {}, self.root, self.panel, ROWS,
                                                        self.fail)["state"], "refused")
                        self.assertFalse(stages)

    def test_retry_budget_after_49_replies(self):
        parent = self.root
        for elapsed in (14339, 14340, 14355):
            self.root = parent / str(elapsed)
            with patch.object(pilot.time, "monotonic", side_effect=[0, elapsed]):
                report = self.step(lambda *args: synthetic(*args, end=49))
            self.assertEqual((report["answered"], report["seconds_charged"]), (49, elapsed))
            if elapsed == 14339:
                with patch.object(pilot.time, "monotonic", side_effect=[0, 1]):
                    report = self.step(lambda *args: synthetic(*args, end=50))
                self.assertEqual((report["answered"], report["seconds_charged"]), (50, elapsed + 1))
            else:
                with self.assertRaisesRegex(pilot.Refused, "no retry"):
                    self.step(self.fail)
                self.assertFalse((self.root / "attempts/try2").exists())

    def test_b13368_layout_with_synthetic_reference_values(self):
        original = Path(__file__).with_name("llama_server_b13368_one_reply.txt").read_text()
        log = self.root / "server.log"

        def check(text):
            log.write_text(text)
            pilot._check_log(self.req, pilot.lane._server_evidence(log), text, 1)

        # Actual saved LFM3 greedy settings must not be accepted for Spark.
        with self.assertRaises(pilot.Refused):
            check(original)
        reference = original.replace("repeat_penalty = 1.100", "repeat_penalty = 1.000")
        reference = reference.replace("top_k = 50", "top_k = 0").replace("min_p = 0.050", "min_p = 0.000")
        reference = reference.replace("temp = 0.000", "temp = 1.000").replace("-> greedy", "-> dist")
        for name in ("penalties", "top-k", "min-p"):
            reference = reference.replace("-> " + name, "-> ?" + name)
        check(reference)
        for before, after in (("typical_p = 1.000", "typical_p = 0.500"),
                              ("?typical", "typical"), ("?dry", "?unknown"),
                              ("dry_base = 1.750", "dry_base = 1.750, typ_p = 0.5"),
                              ("adaptive_target = -1.000", "adaptive_target = 0.2"),
                              ("temp = 1.000", "temp = 2.000, temp = 1.000"),
                              ("truncated = 0", "truncated = 1")):
            with self.subTest(before=before), self.assertRaises(pilot.Refused):
                check(reference.replace(before, after))

    def test_authors_output_is_bound_to_answer_and_rules(self):
        output = dict(prompt=ROWS[0]["prompt"], instruction_id_list=["rule"], response=FIXTURE_ANSWER,
                      follow_instruction_list=[False], follow_all_instructions=False)
        pilot.lane._check_author_output(output, ROWS[0], FIXTURE_ANSWER)
        for change in (dict(response="other"), dict(instruction_id_list=["other"]),
                       dict(follow_instruction_list=[0]), dict(follow_instruction_list=[]),
                       dict(follow_all_instructions=0), dict(follow_all_instructions=True)):
            with self.subTest(change=change), self.assertRaises(pilot.lane.HarnessError):
                pilot.lane._check_author_output(dict(output, **change), ROWS[0], FIXTURE_ANSWER)

    def test_official_jsonl_is_strict_without_changing_interrupted_logs(self):
        path = self.root / "grades.jsonl"
        good = '{"response":"a\u2028b"}\r\n'.encode()
        path.write_bytes(good)
        self.assertEqual(pilot.lane._pilot_author_rows(path), [{"response": "a\u2028b"}])
        for invalid in (b"\n", b'{"a":1,"a":2}', b'{"v":{"x":0,"x":1}}', b'{"x":NaN}',
                        b'{"x":Infinity}', b'{"x":"\xff"}', b'[]', b'{"partial":'):
            path.write_bytes(good + invalid)
            with self.subTest(invalid=invalid), self.assertRaises(pilot.lane.HarnessError):
                pilot.lane._pilot_author_rows(path)
        self.assertEqual(pilot.lane._jsonl(path), [{"response": "a\u2028b"}])

    def test_component_cli_with_inert_adapter_then_inspect(self):
        import argparse
        import contextlib
        import io
        parser = argparse.ArgumentParser()
        pilot.lane.add_arguments(parser)
        args = ["component", "--panel", pilot.plans.IFBENCH, "--output", str(self.root),
                "--setups", "local", "--packet-a", "archive"]

        def invoke(extra, expected=0):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pilot.lane.command(parser.parse_args(args + extra)), expected)
            return json.loads(out.getvalue()) if out.getvalue() else None

        self.assertIsNone(invoke(["--advance"], 2))
        self.assertFalse(list(self.root.iterdir()))
        self.patch(pilot.plans, "bind_packet_a", return_value=(self.req, {}))
        self.patch(pilot.plans, "materialize_panel", return_value=(self.root, self.panel, ROWS))
        self.patch(pilot.lane, "verify_prepared")
        self.patch(pilot.lane, "check_files")
        self.grades[0]["prompt_level_loose"] = 1.0
        self.authors["prompt_level_loose"][0] = 1.0
        def adapter(*args):
            synthetic(*args)
            path, = (args[0] / "harness/reviews").rglob("*.jsonl")
            data = path.read_text().splitlines()
            row = json.loads(data[0])
            row["sample_score"]["score"]["value"] = self.grades[0]
            data[0] = json.dumps(row)
            path.write_text("\n".join(data))
            return "finished"
        self.patch(pilot, "_admitted_executor", return_value=adapter)
        scorer = self.patch(pilot.lane, "_regrade_evalscope", return_value=self.grades)
        self.patch(pilot.lane, "_authors_grades", return_value=self.authors)
        bundle = invoke(["--advance"])
        self.assertEqual(bundle["result"]["loose_passed"], 151)
        self.assertEqual(bundle["result"]["strict_passed"], 150)
        self.assertEqual(bundle, invoke([]))
        scorer.assert_called_once()
        self.assertNotIn(FIXTURE_ANSWER, json.dumps(bundle))
