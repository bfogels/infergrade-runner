"""Model-free. No prepared environment, listeners or model processes."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ifbench_pilot as pilot


def receipt(number, count, previous=None):
    return {"reservation": {"plan": "p", "cell": 0, "number": number, "previous": previous,
                            "carried": (number - 1) * 100, "spent": number - 1},
            "calls": count, "asked": count > 0, "logged": {"generations": count, "output_tokens": count * 3},
            "seconds": 1, "outcome": "interrupted"}


class Integrity(unittest.TestCase):
    def test_wd332(self):
        first = receipt(1, 100)
        records = [first, receipt(2, 200, pilot.digest(first))]
        validate = lambda a, b: pilot.validate_attempts(a, b, 0, "p")
        self.assertEqual(validate(records, records), (2, 300))
        for bad in (records[1:], records[:1], records[::-1], records + records):
            with self.assertRaises(pilot.Refused):
                validate(bad, records)
        for asked in (None, False, 1):
            bad = copy.deepcopy(records)
            if asked is None:
                bad[0].pop("asked")
            else:
                bad[0]["asked"] = asked
            with self.assertRaises(pilot.Refused):
                validate(bad, records)
            bad[1]["reservation"]["previous"] = pilot.digest(bad[0])
            with self.assertRaises(pilot.Refused):
                validate(bad, bad)
        with self.assertRaises(pilot.Refused):
            validate(records[1:], records[1:])

    def test_real_packet_reader_requires_separate_cuda_success_at_exact_pin(self):
        import test_server_packet_a as fixture
        for mode, commit in (("cuda", pilot.PREVIEW), ("cpu", pilot.PREVIEW), ("cuda", "c" * 40)):
            case = fixture.PacketTests()
            case.setUp()
            self.addCleanup(case.doCleanups)
            case.run_packet(fixture.good_results(mode), mode, commit=commit)
            path = case.out / "packet-a.tar.gz"
            if mode == "cuda" and commit == pilot.PREVIEW:
                self.assertEqual(pilot.prerequisite(path)["binary"], fixture.SERVER)
            else:
                with self.assertRaises((pilot.Refused, pilot.packet.PacketError)):
                    pilot.prerequisite(path)

    def test_cuda_every_load_including_first_or_last(self):
        for index in range(3):
            proof, log = hardware(index)
            pilot.check_cuda(index, proof, log)
            for text in (log.replace("CUDA0", "CPU"), log.replace("12000", "0"), log + log,
                         log.replace("30/30", "2/30"), log.replace("CUDA1", "CPU") if index == 1 else ""):
                with self.assertRaises(pilot.Refused):
                    pilot.check_cuda(index, proof, text)
            for patch in ({"mode": "attach"}, {"mode": "simulation"}, {"pid": 0}, {"added_mb": {"0": 1}},
                          {"server": dict(proof["server"], context_tokens_per_slot=8192)}):
                with self.assertRaises(pilot.Refused):
                    pilot.check_cuda(index, dict(proof, **patch), log)

    def test_deadline_interrupts_drip_even_without_socket_timeout(self):
        import time
        with self.assertRaises(pilot.Deadline):
            with pilot.until(time.monotonic() + 0.03):
                for _ in range(100):
                    time.sleep(0.005)

    def test_cumulative_bounds(self):
        for count, seconds in ((201, 1), (200, pilot.WALL), (100, False)):
            a = receipt(1, 100)
            b = dict(receipt(2, count, pilot.digest(a)), seconds=seconds)
            with self.assertRaises(pilot.Refused):
                pilot.validate_attempts([a, b], [a, b], 0, "p")

    def test_wire_policy_and_limits(self):
        req = pilot.request(0, RUNTIME, Path("binary"), Path("models"))
        body, reply = exchange(req, ROWS[0])
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        pilot.check_body(body, req, ROWS[0])
        for patch in ({"temperature": 0}, {"grammar": "x"}, {"stream": True}, {"seed": True},
                      {"messages": body["messages"] * 2}, {"max_tokens": 32767}, {"model": "fallback"},
                      {"chat_template_kwargs": {"enable_thinking": False}}, {"top_p": 1.0}):
            with self.assertRaises(pilot.Refused):
                pilot.check_body(dict(body, **patch), req, ROWS[0])
        for key, value in (("completion_tokens", 32769), ("prompt_tokens", 16385), ("completion_tokens", -1)):
            with self.assertRaises(pilot.Refused):
                pilot.response(dict(reply, usage=dict(reply["usage"], **{key: value})))
        with self.assertRaises(pilot.Refused):
            pilot.forward(b"{}", req, ROWS, 300, 0, None)


RUNTIME = {"binary": "b" * 64, "libraries": "a" * 64, "archive": "c" * 64, "commit": pilot.PREVIEW}
ROWS = [{"key": str(i), "prompt": "private-question-%s" % i, "instruction_id_list": ["rule"], "kwargs": [{"n": i}]}
        for i in range(300)]
SECRET = "private-answer"


def hardware(index):
    cards = pilot.pins.SETUPS[pilot.ORDER[index][0]]["gpus"].split(",")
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
             "choices": [{"message": {"content": SECRET, "reasoning_content": "hidden"}, "finish_reason": "stop"}]}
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
                                                     {"type": "text", "text": SECRET}]}
        both = {"index": i, "messages": body["messages"] + [message]}
        output = {"usage": {"input_tokens": 5, "output_tokens": 3}, "time": 0.25,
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


class Campaign(unittest.TestCase):
    def setUp(self):
        import argparse
        import hashlib
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.args = argparse.Namespace(command="run", packet=root / "packet", cache=root, models=root,
                                       binary=root / "binary", output=root / "out", destination=root / "safe.json")
        self.home = pilot.lane.harness_home(pilot.lane.harness_pins(pilot.lane.load_pins(), "evalscope"), root)
        self.data = self.home / "scorers/ifbench" / pilot.DATA
        self.data.parent.mkdir(parents=True)
        raw = "".join(map(pilot.lane._canonical_row, ROWS)).encode()
        self.data.write_bytes(raw)
        pins = pilot.lane.load_pins()
        pin = pins["scorers"]["ifbench"]["files"][pilot.DATA]
        pin.update(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        short = pilot.lane.load_panel("ifbench-30-v1")
        short["rows_sha256"] = hashlib.sha256("".join(pilot.lane._canonical_row(ROWS[int(k)])
                                                        for k in short["item_ids"]).encode()).hexdigest()
        for patch in (mock.patch.object(pilot, "DATA_SHA", pin["sha256"]),
                      mock.patch.object(pilot.sys, "platform", "linux"),
                      mock.patch.object(pilot.lane, "harness_home", return_value=self.home),
                      mock.patch.object(pilot.lane, "load_panel", return_value=short),
                      mock.patch.object(pilot.lane, "load_pins", return_value=pins),
                      mock.patch.object(pilot.lane, "verify_prepared", return_value={"name": "evalscope"}),
                      mock.patch.object(pilot.lane, "_libraries_digest", return_value=RUNTIME["libraries"]),
                      mock.patch.object(pilot, "prerequisite", return_value=RUNTIME)):
            patch.start()
            self.addCleanup(patch.stop)
        self.worker = self.patch(pilot, "execute", side_effect=synthetic)
        self.scorer = self.patch(pilot.lane, "_offline", side_effect=self.grade)
        self.patch(pilot.lane, "_closed_base", return_value="http://127.0.0.1:9/v1")
        self.cell = self.args.output / "cell0"

    def patch(self, module, name, **kwargs):
        patch = mock.patch.object(module, name, **kwargs)
        self.addCleanup(patch.stop)
        return patch.start()

    def grade(self, command, env, scratch, failure):
        # Only substitute the subprocess. Exercise integrated input selection and re-ingestion.
        if "--dataset-args" in command:
            self.assertIn("--rerun-review", command)
            self.assertEqual((scratch / "dataset/default_train.jsonl").read_bytes(), self.data.read_bytes())
        else:
            self.assertEqual((scratch / "input.jsonl").read_bytes(), self.data.read_bytes())
            self.assertEqual([r["response"] for r in pilot.lane._jsonl(scratch / "replies.jsonl")], [SECRET] * 300)
            out = scratch / "official"
            out.mkdir()
            for metric in ("strict", "loose"):
                values = [{"prompt": r["prompt"], "follow_all_instructions": bool(i % 2)} for i, r in enumerate(ROWS)]
                (out / ("replies-eval_results_%s.jsonl" % metric)).write_text("".join(map(pilot.lane._canonical_row, values)))

    def run_once(self, command="run"):
        self.args.command = command
        return pilot.campaign(self.args)["cells"]

    def test_partial_then_resume_and_export(self):
        self.worker.side_effect = lambda *args: synthetic(*args, end=100)
        partial = self.run_once()
        self.assertEqual([r["state"] for r in partial], ["incomplete", "not_started", "not_started"])
        self.assertEqual(partial[0]["unfinished"], 200)
        self.assertNotIn("summary", partial[0])
        self.scorer.assert_not_called()
        self.worker.side_effect = synthetic
        complete = self.run_once()
        self.assertEqual(complete[0]["attempts"], 2)
        self.assertEqual(complete[0]["summary"]["scores"]["prompt_level_strict"]["passed"], 150)
        self.assertEqual(complete[0]["thinking_observed"], "thinking_observed")
        self.assertEqual(self.run_once("export"), complete)
        self.assertEqual(self.worker.call_count, 2)
        self.assertEqual(self.scorer.call_count, 4)
        data = self.args.destination.read_text()
        for secret in (SECRET, "private-question", "hidden", str(self.root), "redact-local-path", "b13368-test"):
            self.assertNotIn(secret, data)
        archive = json.loads(data)
        self.assertEqual(archive["sha256"], pilot.digest(archive["report"]))

    def test_pinned_dataset_order_and_content(self):
        panel, actual = pilot.dataset(self.home)
        self.assertEqual(actual, ROWS)
        self.assertEqual(panel["item_ids"], [str(i) for i in range(300)])
        raw = self.data.read_bytes()
        for bad in (raw.replace(b"question", b"Question"), b"\n".join(reversed(raw.split(b"\n"))), raw[:-1]):
            self.data.write_bytes(bad)
            with self.assertRaises(pilot.Refused):
                self.run_once()
        self.worker.assert_not_called()

    def test_three_cells_in_order_fresh_repeat_no_new_calls_after_completion(self):
        for n in range(3):
            cells = self.run_once()
            self.assertEqual([r["state"] for r in cells], ["complete"] * (n + 1) + ["not_started"] * (2 - n))
        self.assertEqual(cells, self.run_once())
        requests = [call.args[1] for call in self.worker.call_args_list]
        self.assertEqual([(r["model"]["label"], r["seed"]) for r in requests],
                         [("spark-x2.6-4b-q4", 1), ("ornith-1.5-35b-a3b-q4", 1), ("spark-x2.6-4b-q4", 2)])
        self.assertTrue(all(call.args[6] is None for call in self.worker.call_args_list))
        self.assertEqual(cells[0]["summary"]["scores"], cells[2]["summary"]["scores"])

    def test_empty_ledger_and_phantom_completion(self):
        self.worker.side_effect = OSError("failed preflight")
        self.run_once()
        check = self.cell / "checkpoint.json"
        ledger = self.args.output / "ledger.json"
        for state in ({"attempts": [], "complete": True}, dict(pilot.read(check), complete=True)):
            pilot.save(check, state)
            pilot.save(ledger, [pilot.sha(check)])
            with self.assertRaises(pilot.Refused):
                self.run_once("verify")

    def test_retry_without_model_or_checkpoint_is_bounded(self):
        self.worker.side_effect = OSError("failed preflight")
        for i in range(3):
            row = self.run_once()[0]
            self.assertEqual((row["attempts"], row["answered"], row["state"]), (i + 1, 0, "incomplete"))
        with self.assertRaises(pilot.Refused):
            self.run_once()
        check = self.cell / "checkpoint.json"
        check.unlink()
        with self.assertRaises((pilot.Refused, OSError)):
            self.run_once()
        self.assertEqual(self.worker.call_count, 3)

    def test_kill_between_reservation_and_checkpoint(self):
        with mock.patch.object(pilot, "attempt", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_once()
        with self.assertRaises(pilot.Refused):
            self.run_once()
        self.worker.assert_not_called()

    def test_stale_checkpoint_does_not_refund_time_or_retry(self):
        self.worker.side_effect = lambda *args: synthetic(*args, end=1)
        self.run_once()
        check = self.cell / "checkpoint.json"
        stale = check.read_bytes()
        self.worker.side_effect = lambda *args: synthetic(*args, end=2)
        self.run_once()
        check.write_bytes(stale)
        with self.assertRaises(pilot.Refused):
            self.run_once()
        pilot.save(self.args.output / "ledger.json", [pilot.sha(check)])
        with self.assertRaises(pilot.Refused):
            self.run_once()
        self.assertEqual(self.worker.call_count, 2)

    def test_tampering_prevents_resume_including_resealed_changes(self):
        self.worker.side_effect = lambda *args: synthetic(*args, end=2)
        self.run_once()
        private = self.cell / "try1/private"
        log = private / "server.log"
        pred, = private.glob("harness/predictions/*/*.jsonl")
        data = private / "dataset/default_train.jsonl"
        wire = private / "wire/000.json"
        for path, left, right in ((log, "CUDA0", "CPU"), (log, "temp = 1", "temp = 0"),
                                  (log, "3 tokens", "4 tokens"), (pred, SECRET, "edited"),
                                  (pred, '"n": 0', '"n": 2'), (pred, '"index": 0', '"index": 1'),
                                  (data, "question", "another"), (wire, '"seed": 1', '"seed": 2'),
                                  (wire, "hidden", "changed"), (wire, "question", "prefix")):
            with self.subTest(change=left):
                raw = path.read_text()
                self.assertIn(left, raw)
                path.write_text(raw.replace(left, right))
                with self.assertRaises(pilot.Refused):
                    self.run_once()
                self.reseal(1)
                with self.assertRaises((pilot.Refused, pilot.lane.HarnessError)):
                    self.run_once()
                path.write_text(raw)
                self.reseal(1)
        self.assertEqual(self.worker.call_count, 1)

    def reseal(self, number):
        check = self.cell / "checkpoint.json"
        state = pilot.read(check)
        previous = None
        for i, record in enumerate(state["attempts"], 1):
            folder = self.cell / ("try%d" % i)
            if i == number:
                record["files"] = pilot.tree(folder / "private")
            record["reservation"]["previous"] = previous
            pilot.save(folder / "private/start.json", record["reservation"])
            record["files"] = pilot.tree(folder / "private")
            previous = pilot.digest(record)
            pilot.save(folder / "receipt.json", record)
        pilot.save(check, state)
        pilot.save(self.args.output / "ledger.json", [pilot.sha(check)])

    def test_wd332_first_cpu_then_cuda_or_inverse(self):
        for count in (100, 200):
            self.worker.side_effect = lambda *args: synthetic(*args, end=count)
            self.run_once()
        for i in (1, 2):
            log = self.cell / ("try%d/private/server.log" % i)
            original = log.read_bytes()
            log.write_bytes(original.replace(b"CUDA0", b"CPU"))
            self.reseal(i)
            with self.assertRaisesRegex(pilot.Refused, "CUDA weight"):
                self.run_once()
            log.write_bytes(original)
            self.reseal(i)
        self.assertEqual(self.worker.call_count, 2)

    def test_unaccounted_forward_stops_and_never_resamples(self):
        def lost(folder, *_args):
            (folder / "wire/000.json").write_text('{"body":{}}')
            raise pilot.Deadline()
        self.worker.side_effect = lost
        for _ in range(2):
            with self.assertRaisesRegex(pilot.Refused, "wire history"):
                self.run_once()
        self.assertEqual(self.worker.call_count, 1)

    def test_regrade_disagreement_does_not_advance(self):
        self.run_once()
        for key, mismatch in (("_authors_grades", {m: [1] * 300 for m in pilot.METRICS}),
                              ("_regrade_evalscope", [{m: 1 for m in pilot.METRICS}] * 300)):
            with mock.patch.object(pilot.lane, key, return_value=mismatch):
                for action in ("run", "export"):
                    with self.assertRaisesRegex(pilot.Refused, "regrade disagreement"):
                        self.run_once(action)
        self.assertEqual(self.worker.call_count, 1)
        self.assertFalse(self.args.destination.exists())

    def test_duplicate_regrade_cannot_replace_archive(self):
        self.run_once()
        self.run_once("export")
        original = self.args.destination.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_once("export")
        self.assertEqual(original, self.args.destination.read_bytes())

    def test_detached_request_body_cannot_bypass_setup(self):
        self.run_once()
        original = pilot.request
        for key, patch in (("server", {"mode": "attach"}), ("protocol", "paired_v1"),
                           ("model", {"label": "substitute"}), ("seed", 7)):
            def modified(*args):
                value = original(*args)
                value[key] = patch
                return value
            with mock.patch.object(pilot, "request", side_effect=[modified(0, RUNTIME, self.root, self.root),
                                                                 original(0, RUNTIME, self.root, self.root)]):
                with self.assertRaises((KeyError, pilot.Refused)):
                    self.run_once("verify")


class Transport(unittest.TestCase):
    def test_headroom_before_forward_and_exact_request_bytes(self):
        req = pilot.request(0, RUNTIME, Path("binary"), Path("models"))
        body, reply = exchange(req, ROWS[0])
        raw = json.dumps(body, indent=2).encode()
        with tempfile.TemporaryDirectory() as name, \
                mock.patch.object(pilot.lane, "_http_json") as call, \
                mock.patch.object(pilot.http.client, "HTTPConnection") as client:
            folder = Path(name)
            (folder / "wire").mkdir()
            call.side_effect = [{"prompt": "x"}, {"tokens": [0] * 16385}]
            with self.assertRaises(pilot.Refused):
                pilot.forward(raw, req, ROWS, 0, 123, folder)
            client.assert_not_called()
            call.side_effect = [{"prompt": "x"}, {"tokens": [0] * 5}]
            answer = client.return_value.getresponse.return_value
            answer.status = 200
            answer.read.return_value = json.dumps(reply).encode()
            self.assertEqual(pilot.forward(raw, req, ROWS, 0, 123, folder), answer.read.return_value)
            self.assertEqual(client.return_value.request.call_args.args[2], raw)
            with self.assertRaises(pilot.Refused):
                pilot.forward(raw, req, ROWS, 0, 123, folder)
            client.return_value.request.assert_called_once()

    def test_memory_is_attributed_to_exact_process(self):
        visible = {"0": "GPU-0", "1": "GPU-1"}
        with mock.patch.object(pilot.packet, "command_output", return_value="GPU-0,7,14000\nGPU-0,9,1\nGPU-1,7,12000"):
            self.assertEqual(pilot.gpu_memory(visible, 7), {"0": 14000, "1": 12000})
            with self.assertRaises(ValueError):
                pilot.gpu_memory(visible, 9)


if __name__ == "__main__":
    unittest.main()
