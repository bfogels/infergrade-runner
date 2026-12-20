"""Acceptance rules and the archive of server packet A. No download, GPU or model."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

from test_public_harness import FAKE_HARNESS, make_request

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("server_packet_a", ROOT / "scripts/server_packet_a.py")
packet = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", list(sys.path)):
    SPEC.loader.exec_module(packet)

GPU = {"name": "NVIDIA GeForce RTX 4090", "memory.free": "24000"}
COMMIT, SERVER = "c" * 40, "5" * 64
perf, lane, evidence = packet.perf, packet.lane, packet.evidence


def shared(fields, version, accelerator, context, slots, **values):
    layers = 25 if accelerator == "cuda" else None
    seen = {"build": "b13368-7b923e60", "chat_template_sha256": "t", "context_tokens_per_slot": context, "slots": slots, "thinking_switch": True,
            "gpu_layers_offloaded": layers, "gpu_layers_total": layers}
    return {**dict.fromkeys(fields), "report_version": version, "state": "complete", "evidence_tier": "managed_local_run", "reported_server": seen, **values}


def speed_result(name="gpu0", devices=None, added=None, accelerator="cuda", change=lambda report: None, **report):
    load, start = packet.check_load(accelerator, name), 10**18 + packet.STAGES.index(name) * 10**12
    reply = {"max_tokens": load["tokens"], "thinking": False}
    levels = []
    for level in load["levels"]:
        rows = [{"request": n, "outcome": "answered", "first_answer_ms": 50.0 + n, "first_token_ms": 50.0 + n, "total_ms": 400.0, "tokens": load["tokens"],
                 "finish_reason": "length", "started_ns": start + n * 10**9, "ended_ns": start + n * 10**9 + 4 * 10**8} for n in range(load["requests"])]
        levels.append({"concurrency": level, "requests": rows, "summary": perf.summarize(rows, 2000, False, 40.0)})
    made = shared(packet.SPEED_FIELDS, perf.REPORT_VERSION, accelerator, 4096, max(load["levels"]), client_errors=[], engine="llama.cpp",
                  hardware={"system": "Linux", "architecture": "x86_64", "cpus": 32, "chip": "x", "gpus": ["NVIDIA GeForce RTX 4090, 595.71.05"] * 2 if accelerator == "cuda" else [],
                            "visible_gpus": {"gpu1": "1", "split": "0,1"}.get(name, "0") if accelerator == "cuda" else None}, sampler_confirmed_by_server_log=True,
                  workload_sha256=lane.load_panel("ifbench-30-v1")["rows_sha256"], wall_seconds=90.0, levels=levels,
                  client={"lock_sha256": lane.load_pins()["harnesses"]["aiperf"]["lock_sha256"]}, runner={"performance_sha256": lane._sha256_file(Path(perf.__file__))},
                  request={"workload": "short-chat-30-v1", "load": {"concurrency": load["levels"], "requests_per_level": load["requests"]}, "first_answer_target_ms": 2000,
                           "reply": reply, "limits": {"wall_seconds": load["wall"], "request_timeout_seconds": 60},
                           "model": {"label": packet.MODEL["label"], "sha256": packet.MODEL["sha256"]}, "slots": max(load["levels"]),
                           "body": perf.request_body({"reply": reply}), "server": packet._asked_server(accelerator, SERVER, 4096)})
    default = {"gpu1": ({"CUDA0": 900.0}, {"0": 5, "1": 1500}), "split": ({"CUDA0": 450.0, "CUDA1": 450.0}, {"0": 900, "1": 900})}.get(
        name, ({"CUDA0": 900.0}, {"0": 1500, "1": 5}))
    made.update(report)
    change(made)
    return {"report": made, "devices": default[0] if devices is None else devices, "gpu_memory_added_mb": default[1] if added is None else added}


def panel_result(accelerator="cuda", regrade=None, change=lambda report: None, **report):
    pinned, limits, metrics = lane.load_panel("ifbench-30-v1"), packet.panel_limits(accelerator), lane.METRICS["ifbench"]
    identity = {"request_version": lane.REQUEST_VERSION, "protocol": "paired_v1", "sampler": None, "limits": limits, "panel_id": "ifbench-30-v1",
                "panel_sha256": lane._digest(pinned), "model": {"label": packet.MODEL["label"], "sha256": packet.MODEL["sha256"]}, "port": 5000,
                "generation": lane.generation_config({"protocol": "paired_v1", "limits": limits}),
                "server": dict(packet._asked_server(accelerator, SERVER, 8192), beside_binary_sha256="b"),
                "harness": {"lock_sha256": lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]},
                "runner": {"lane_sha256": lane._digest([lane._sha256_file(Path(m.__file__)) for m in (lane, lane.inspect_log)])}}
    identity.update(report.pop("identity", {}))
    items = [dict(lane._item(item, "reply", "stop", 100, 60, 1.5, None, dict.fromkeys(metrics, float(n < 12)), metrics, 10**6)) for n, item in enumerate(pinned["item_ids"])]
    made = shared(packet.PANEL_FIELDS, lane.REPORT_VERSION, accelerator, 8192, 1, identity=identity, identity_sha256=lane._digest(identity), items=items,
                  attempts=[{"outcome": "finished", "wall_seconds": 60.0}], summary=lane.summarize(items, metrics),
                  observed=evidence.observed(items, metrics, (), limits["output_tokens_per_item"]))
    made["thinking"] = {"requested": "off", "verdict": lane.reasoning_verdict(made["reported_server"], made["summary"])}
    again = {"identity_sha256": made["identity_sha256"], "items": 30, "harness_regrade_identical": True, "authors_scorer_identical": True,
             "metrics": {name: {"run": 12, "authors_scorer": 12} for name in metrics}}
    made.update(report)
    change(made)
    return dict(speed_result(accelerator=accelerator), report=made, regrade=dict(again, **(regrade or {})))


def good_results(accelerator="cuda"):
    return {"inventory": {"accelerator": accelerator, "gpus": [GPU, GPU] if accelerator == "cuda" else []},
            "assets": {"model_sha256": packet.MODEL["sha256"], "runtime_id": packet.RUNTIMES[accelerator], "server_sha256": SERVER},
            "panel": panel_result(accelerator), **{name: speed_result(name, accelerator=accelerator) for name in ("gpu0", "gpu1", "split", "speed")}}


@unittest.skipIf(os.name == "nt", "Linux packet, tested on POSIX")
class PacketTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name) / "packet"
        self.ran = []

    def run_packet(self, results, accelerator="cuda", during=lambda name: None, commit=COMMIT, **options):
        def stage(output, name):
            self.ran.append(name)
            during(name)
            (output / name).mkdir(exist_ok=True)
            (output / name / "report.json").write_text(json.dumps(results[name]["report"]))
            if "regrade" in results[name]:
                (output / name / "rescore.json").write_text(json.dumps(results[name]["regrade"]))
            return results[name]

        patches = [mock.patch.object(packet, "command_output", side_effect=lambda *command: commit if "rev-parse" in command else ""),
                   mock.patch.object(packet, "inventory", return_value=results["inventory"]),
                   mock.patch.object(packet, "inventory_problem", return_value=None), mock.patch.object(packet, "disk_problem", return_value=None),
                   mock.patch.object(packet, "assets", return_value={"server": "s", "server_sha256": SERVER, "model": "m"}),
                   mock.patch.object(packet, "short_check", side_effect=lambda output, found, acc, name, devices: stage(output, name)),
                   mock.patch.object(packet, "panel", side_effect=lambda output, *_args: stage(output, "panel"))]
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for patch in patches:
                stack.enter_context(patch)
            return packet.run(self.out, accelerator, **options)

    def test_a_good_packet_passes_and_verifies_offline(self):
        self.assertTrue(self.run_packet(good_results())["passed"])
        archive = self.out / "packet-a.tar.gz"
        self.assertEqual(packet.verify(archive, COMMIT), {"digests_match": True, "commit": COMMIT, "accelerator": "cuda", "passed": True,
                                                          "consistent_with_two_gpu_cuda": True, "problems": {}})
        with self.assertRaisesRegex(packet.PacketError, "expected commit"):
            packet.verify(archive, "d" * 40)

    def test_a_cpu_rehearsal_never_counts_as_cuda_evidence(self):
        self.assertTrue(self.run_packet(good_results("cpu"), "cpu")["rehearsal"])
        outcome = packet.verify(self.out / "packet-a.tar.gz")
        self.assertEqual((outcome["passed"], outcome["consistent_with_two_gpu_cuda"]), (True, False))

    def test_each_weak_result_is_refused(self):
        def edit(*path, to):
            def change(report):
                for key in path[:-1]:
                    report = report[key]
                report[path[-1]] = to
            return change

        def speed(*path, to):
            return speed_result("speed", change=edit(*path, to=to))

        def asked(*path, to):
            return panel_result(change=edit(*path, to=to))

        metrics, row = lane.METRICS["ifbench"], ("levels", 1, "requests", 3)
        for name, result, message in (
                ("gpu0", speed_result(devices={"CPU": 900.0}), "no GPU"), ("gpu0", speed_result(added={"0": 5, "1": 5}), "memory use on GPU 0"),
                ("gpu1", speed_result(), "memory use on GPU 1"), ("split", speed_result(), "expected"),
                ("split", speed_result("split", added={"0": 900, "1": 5}), "memory use on GPU 1"),
                ("speed", speed(*row, "outcome", to="failed"), "not every request"), ("speed", speed_result("gpu0"), "not the run"),
                ("speed", speed_result("speed", levels=[]), "load level is missing"), ("gpu0", speed_result(report_version="older"), "not the run"),
                ("gpu0", speed_result(simulated=True), "expected fields"), ("gpu0", speed_result(workload_sha256="x"), "workload or the sampler"),
                ("gpu0", speed_result(sampler_confirmed_by_server_log=False), "workload or the sampler"),
                ("speed", speed_result("speed", state="incomplete", stopped_by="x", client_errors=["ProxyError"]), "(x); client errors: ProxyError"),
                ("speed", speed_result("speed", evidence_tier="community_observation"), "not managed"),
                ("speed", speed("client", to=None), "another version"), ("speed", speed("runner", "performance_sha256", to="x"), "another version"),
                ("speed", speed("reported_server", to=None), "own report"), ("speed", speed("reported_server", "slots", to=1), "own report"),
                ("speed", speed("reported_server", "gpu_layers_offloaded", to=24), "every layer"),
                ("gpu0", speed_result(engine="vllm"), "another engine"), ("gpu0", speed_result(engine_image=None), "expected fields"), ("speed", speed("hardware", to=None), "hardware is not described"),
                ("speed", speed("hardware", "host", to="alice"), "hardware is not described"), ("speed", speed("hardware", "system", to="Darwin"), "hardware is not described"),
                ("speed", speed("hardware", "cpus", to=None), "hardware is not described"), ("speed", speed("hardware", "gpus", to=["one"]), "cards of this stage"),
                ("gpu1", speed_result("gpu1", change=edit("hardware", "visible_gpus", to="0")), "cards of this stage"), ("speed", speed("hardware", "visible_gpus", to=None), "cards of this stage"),
                ("speed", speed(*row, "tokens", to=None), "no valid measurements"), ("speed", speed(*row, "tokens", to=999), "no valid measurements"),
                ("speed", speed(*row, "first_answer_ms", to=1.0), "no valid measurements"), ("speed", speed("wall_seconds", to=None), "does not match its requests"),
                ("speed", speed("levels", 0, "summary", "failed", to=5), "does not match its requests"),
                ("speed", speed("levels", 0, "summary", "first_answer_ms", to={"p50": 1.0, "p95": 1.0}), "does not match its requests"),
                ("panel", panel_result(items=[]), "not fully answered"), ("panel", panel_result(items=panel_result()["report"]["items"][:29]), "not fully answered"),
                ("panel", panel_result(items=panel_result()["report"]["items"][::-1]), "not fully answered"), ("panel", panel_result(simulated=True), "expected fields"),
                ("panel", panel_result(identity={"protocol": "reference_v1"}), "not the run"), ("panel", panel_result(identity={"generation": {"temperature": 1.0}}), "not the run"),
                ("panel", panel_result(identity_sha256="x"), "not the run"), ("panel", panel_result(identity={"runner": {"lane_sha256": "x"}}), "another version"),
                ("panel", panel_result("cpu"), "not the run"), ("panel", asked("reported_server", "build", to="b1-x"), "own report"),
                ("speed", speed(*row, "finish_reason", to="error"), "no valid measurements"), ("panel", asked("items", 2, "finish_reason", to="error"), "no valid measurements"),
                ("panel", asked("items", 2, "output_tokens", to=0), "no valid measurements"),
                ("panel", asked("summary", "graded", to=0), "does not match its items"), ("panel", asked("items", 2, "output_tokens", to=10**6), "no valid measurements"), ("panel", asked("items", 2, "scores", metrics[0], to=0.0), "does not match its items"),
                ("panel", asked("summary", "output_tokens", to=1), "does not match its items"), ("panel", asked("thinking", "verdict", to="unknown"), "does not match its items"),
                ("panel", asked("attempts", 0, "outcome", to="killed"), "did not finish"), ("panel", dict(panel_result(), regrade=None), "regrade is missing"),
                ("panel", panel_result(regrade={"authors_scorer_identical": False}), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"metrics": dict.fromkeys(metrics, {"run": 12, "authors_scorer": 11})}), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"identity_sha256": "x"}), "regrade is missing or disagrees"),
                ("assets", {"model_sha256": "other", "runtime_id": "x"}, "other files"),
                ("inventory", {"accelerator": "cuda", "gpus": [GPU]}, "does not match")):
            with self.subTest(name=name, message=message):
                self.assertIn(message, packet.stage_problem(name, result, "cuda", SERVER) or "accepted")
        for name, result in good_results().items():
            self.assertIsNone(packet.stage_problem(name, result, "cuda", SERVER))
            if name in packet.ACTIVE:
                self.assertIn("not the run", packet.stage_problem(name, result, "cuda", "6" * 64))

    def test_a_forced_failure_keeps_the_partial_evidence(self):
        outcome = self.run_packet(good_results(), force_failure="panel")
        self.assertEqual((outcome["passed"], outcome["failed_stage"], list(outcome["stages"])),
                         (False, "panel", ["inventory", "assets", "gpu0", "gpu1", "split", "panel"]))
        checked = packet.verify(self.out / "packet-a.tar.gz")
        self.assertEqual((checked["passed"], checked["problems"]["panel"], checked["problems"]["speed"]),
                         (False, "failure forced for a test", "did not run"))

    def test_a_killed_packet_continues_without_repeating_finished_stages(self):
        def kill(name):
            if name == "panel":
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_packet(good_results(), during=kill)
        saved = json.loads((self.out / "packet.json").read_text())
        self.assertEqual((saved["running"]["name"], saved["passed"]), ("panel", False))
        saved["running"]["seconds"] = 600.0  # killed ten minutes in; that time was used
        (self.out / "packet.json").write_text(json.dumps(saved))
        with self.assertRaisesRegex(packet.PacketError, "another version"):
            self.run_packet(good_results(), commit="d" * 40)
        self.ran.clear()
        outcome = self.run_packet(good_results())
        self.assertEqual((outcome["passed"], self.ran), (True, ["panel", "speed"]))
        self.assertTrue(600 <= outcome["active_seconds"] < 620, outcome["active_seconds"])
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_a_packet_that_passed_can_always_write_its_archive_again(self):
        with mock.patch.object(packet, "write_archive", side_effect=OSError(28, "No space left on device")), self.assertRaises(OSError):
            self.run_packet(good_results())
        self.ran.clear()
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, [])
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz", COMMIT)["passed"])

    def test_no_commit_no_run_and_one_run_at_a_time(self):
        with self.assertRaisesRegex(packet.PacketError, "cannot name this checkout"):
            self.run_packet(good_results(), commit="")
        self.out.mkdir()
        with packet.file_lock(self.out / ".lock"), self.assertRaisesRegex(RuntimeError, "already running"):
            self.run_packet(good_results())

    def test_text_from_other_programs_is_never_sent_back(self):
        def fault(name):
            lane._offline([sys.executable, "-c", "import sys; sys.exit('REPLY-TEXT: hf_FAKE /srv/alice/x')"], os.environ, self.out, "the authors' scorer failed")
        self.assertEqual(self.run_packet(good_results(), during=fault)["problem"], "the authors' scorer failed")
        self.assertIn("REPLY-TEXT", (self.out / "problem.txt").read_text())
        with tarfile.open(self.out / "packet-a.tar.gz") as bundle:
            for member in bundle.getmembers():
                self.assertNotIn(b"REPLY-TEXT", bundle.extractfile(member).read())
        self.assertEqual(packet.portable(FileNotFoundError(2, "no", "/srv/alice/x")), "system error ENOENT")
        self.assertEqual(packet.portable(lane.HarnessError("not started: memory is low")), "not started: memory is low")
        self.assertIn("wait for it", packet.portable(RuntimeError("Another public benchmark run is active.")))

    def test_files_from_an_earlier_attempt_count_toward_the_disk_space(self):
        cache = self.out.parent / "cache"
        for folder, size in ((self.out / "assets", 4.5), (cache, 1.3)):
            folder.mkdir(parents=True)
            with (folder / "file").open("wb") as handle:
                handle.truncate(int(size * 1e9))  # sparse, takes no space
        with mock.patch.object(lane, "default_cache", return_value=cache), mock.patch.object(packet.shutil, "disk_usage") as disk:
            for free, ready, refused in ((6.7, False, False), (6.0, False, True), (3.5, True, False), (2.5, True, True)):
                disk.return_value = mock.Mock(free=free * 1e9)
                self.assertEqual(packet.disk_problem(self.out, ready) is not None, refused, (free, ready))

    def test_each_stage_runs_on_the_right_gpus(self):
        asked, used = [], [0]

        def fake_run(request, *_args, **_options):
            asked.append((os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_DEVICE_ORDER"), request["server"]["gpu_layers"]))
            return {"state": "incomplete"}

        def smi(*_command):
            return "0, %d\n1, 7\n" % used[0]

        self.out.mkdir()
        found = {"server": "s", "server_sha256": SERVER, "model": "m"}
        with mock.patch.object(perf, "run", fake_run), mock.patch.object(lane, "run", fake_run), mock.patch.object(packet, "command_output", smi):
            for name, devices in (("gpu0", "0"), ("gpu1", "1"), ("split", "0,1")):
                packet.short_check(self.out, found, "cuda", name, devices)
            packet.panel(self.out, found, "cuda")
            packet.short_check(self.out, found, "cpu", "gpu0", "0")
            with packet.GpuWatch() as watch:
                used[0] = 2000
                watch._sample()
        self.assertEqual(asked, [("0", "PCI_BUS_ID", 99), ("1", "PCI_BUS_ID", 99), ("0,1", "PCI_BUS_ID", 99), ("0", "PCI_BUS_ID", 99), (None, None, 0)])
        self.assertEqual((watch.added_mb["0"], watch.added_mb["1"]), (2000, 0))
        with mock.patch.object(packet, "short_check", side_effect=lambda output, found, acc, name, devices: asked.append((name, devices)) or {}), \
                mock.patch.object(packet, "stage_problem", return_value=None), mock.patch.object(packet, "panel", return_value={}), \
                mock.patch.object(packet, "inventory", return_value={}), mock.patch.object(packet, "inventory_problem", return_value=None), \
                mock.patch.object(packet, "disk_problem", return_value=None), mock.patch.object(packet, "assets", return_value=found), contextlib.redirect_stdout(io.StringIO()):
            packet.run_stages(self.out, "cuda", packet.start_packet(self.out, "cuda", COMMIT), None)
        self.assertEqual(asked[5:], [("gpu0", "0"), ("gpu1", "1"), ("split", "0,1"), ("speed", "0")])

    def test_a_wrong_download_is_refused(self):
        source = self.out.parent / "source"
        source.write_bytes(b"changed")
        with mock.patch.object(packet.urllib.request, "urlopen", side_effect=lambda *_a, **_k: source.open("rb")), self.assertRaises(packet.PacketError):
            packet.download("https://example.invalid/x", self.out.parent / "target", "0" * 64, 7, packet.time.monotonic() + 5)
        self.assertFalse((self.out.parent / "target").exists())

    def test_a_failed_timed_stage_is_set_aside_and_run_again(self):
        results = good_results()
        results["split"] = speed_result("split", levels=[])
        self.assertEqual(self.run_packet(results)["failed_stage"], "split")
        self.ran.clear()
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, ["split", "panel", "speed"])
        self.assertTrue((self.out / "split.unfinished-1/report.json").is_file())

    def test_time_limits_cover_one_stage_and_the_whole_packet(self):
        with mock.patch.dict(packet.CAPS, gpu0=1):
            outcome = self.run_packet(good_results(), during=lambda name: packet.time.sleep(20))
        self.assertIn("longer than its 1 seconds", outcome["problem"])
        self.assertLess(outcome["active_seconds"], 5)
        saved = dict(outcome, active_seconds=packet.LIMITS["active_seconds"] - 100)
        (self.out / "packet.json").write_text(json.dumps(saved))
        self.ran.clear()
        self.assertIn("not enough active testing time", self.run_packet(good_results())["problem"])
        self.assertEqual(self.ran, [])
        self.assertLess(sum(packet.CAPS[name] for name in packet.ACTIVE), packet.LIMITS["active_seconds"])

    def test_an_unexpected_fault_still_leaves_an_archive(self):
        def fault(name):
            raise KeyError("secret")
        self.assertEqual(self.run_packet(good_results(), during=fault)["problem"], "unexpected KeyError")
        self.assertEqual(packet.verify(self.out / "packet-a.tar.gz")["problems"]["gpu0"], "unexpected KeyError")

    def test_an_answered_panel_is_regraded_without_asking_the_model_again(self):
        folder, good = self.out / "panel", panel_result()
        (folder / "private").mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({"state": "complete"}))
        (folder / "report.json").write_text(json.dumps(good["report"]))
        (self.out / "panel-gpu.json").write_text(json.dumps({"0": 1500}))
        found = {"server": "s", "server_sha256": SERVER, "model": "m"}
        with mock.patch.object(lane, "run", return_value=good["report"]) as asked, mock.patch.object(lane, "rescore", return_value=good["regrade"]):
            result = packet.panel(self.out, found, "cuda")
            self.assertEqual((asked.called, result["gpu_memory_added_mb"], result["regrade"]), (False, {"0": 1500}, good["regrade"]))
            for state, resume in (("incomplete", True), ("complete", False)):  # complete, but its GPU use was never saved
                (self.out / "panel-gpu.json").unlink(missing_ok=True)
                folder.mkdir(exist_ok=True)
                (folder / "run.json").write_text(json.dumps({"state": state}))
                with contextlib.redirect_stdout(io.StringIO()):
                    packet.panel(self.out, found, "cuda")
                self.assertEqual(asked.call_args.kwargs["resume"], resume)

    def test_a_report_the_lane_really_wrote_meets_the_contract(self):
        """Not a fixture made from the field list: only the lane's own code can show that the two have drifted apart (WD-032)."""
        pinned, work = lane.load_panel("ifbench-30-v1"), self.out
        work.mkdir()
        python, request = work / "home/venv/bin/python", make_request(work, build="b13368-7b923e60")
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_HARNESS % sys.executable)
        python.chmod(0o755)
        model, server = request["model"], request["server"]
        ready = {"name": "evalscope", "lock_sha256": lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]}

        def authors(_home, private, *_args):  # the stand-in harness comes without the authors' script
            rows = [json.loads(line) for line in (private / "harness/reviews" / packet.MODEL["label"] / "ifbench_default.jsonl").read_text().splitlines()]
            return {metric: [row["sample_score"]["score"]["value"][metric] for row in rows] for metric in lane.METRICS["ifbench"]}

        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for patch in (mock.patch.dict(packet.MODEL, sha256=model["sha256"]), mock.patch.dict(os.environ, INFERGRADE_HARNESS_CACHE_DIR=str(work / "cache")),
                          mock.patch.object(lane, "harness_home", return_value=work / "home"), mock.patch.object(lane, "verify_prepared", return_value=ready),
                          mock.patch.object(lane, "read_rows", return_value=[{"key": item, "prompt": "ask %s" % item} for item in pinned["item_ids"]]),
                          mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False),
                          mock.patch.object(lane, "_authors_grades", side_effect=authors)):
                stack.enter_context(patch)
            result = packet.panel(work, {"server": server["binary"], "server_sha256": server["binary_sha256"], "model": model["path"]}, "cpu")

            def judged(**change):
                return packet.stage_problem("panel", {**result, "report": {**result["report"], **change}}, "cpu", server["binary_sha256"])

            self.assertIsNone(judged())
            saved = json.loads((work / "panel/report.json").read_text())
            self.assertEqual((set(saved), saved), (packet.PANEL_FIELDS, result["report"]))
            self.assertIsNone(packet.stage_problem("panel", {**result, "report": saved}, "cpu", server["binary_sha256"]), "as read back from an archive")
            observed = saved["observed"]
            for label, change, message in (("a new field", {"extra": 1}, "expected fields"), ("no lengths and times", {"observed": None}, "another Runner version"),
                                           ("another version", {"observed": {**observed, "observed_version": "v9"}}, "another Runner version"),
                                           ("faster than it was", {"observed": {**observed, "seconds": {**observed["seconds"], "median": 0.01}}}, "do not match its items"),
                                           ("more finished replies", {"observed": {**observed, "finished": 31}}, "do not match its items")):
                with self.subTest(label):
                    self.assertIn(message, judged(**change))
            result["report"].pop("observed")
            self.assertIn("expected fields", judged(), "a report from before this field was added")

    def edited(self, change):
        files = {}
        with tarfile.open(self.out / "packet-a.tar.gz") as bundle:
            for member in bundle.getmembers():
                files[member.name] = bundle.extractfile(member).read()
        change(files)
        target = self.out / "edited.tar.gz"
        with tarfile.open(target, "w:gz") as bundle:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
        return target

    def test_edited_archives_are_refused(self):
        self.run_packet(good_results(), force_failure="speed")

        def claim_success(files, resum):
            data = json.loads(files["packet-a/packet.json"])
            data["passed"] = True
            files["packet-a/packet.json"] = json.dumps(data).encode()
            if resum:
                write_sums(files)

        def write_sums(files):
            digests = {name[9:]: packet.hashlib.sha256(body).hexdigest() for name, body in files.items() if not name.endswith("SHA256SUMS")}
            files["packet-a/SHA256SUMS"] = "".join("%s  %s\n" % (digest, name) for name, digest in digests.items()).encode()

        def drop_regrade(files):
            del files["packet-a/panel/rescore.json"]
            write_sums(files)

        for change, message in ((drop_regrade, "regrade differs"),
                                (lambda files: claim_success(files, False), "does not match its digests"),
                                (lambda files: claim_success(files, True), "does not follow"),
                                (lambda files: files.update({"packet-a/../x": b""}), "unexpected entry"),
                                (lambda files: files.update({"packet-a/notes.txt": b""}), "unexpected entry")):
            with self.subTest(message), self.assertRaisesRegex(packet.PacketError, message):
                packet.verify(self.edited(change))

    def test_a_damaged_archive_is_an_error_not_a_crash(self):
        self.run_packet(good_results())
        whole = (self.out / "packet-a.tar.gz").read_bytes()
        for broken in (whole[:len(whole) // 2], b"not an archive", b""):
            (self.out / "broken.tar.gz").write_bytes(broken)
            with self.assertRaisesRegex(packet.PacketError, "damaged"):
                packet.verify(self.out / "broken.tar.gz")

    def test_the_archive_is_not_written_if_it_would_reveal_a_path(self):
        results = good_results()
        results["speed"]["report"]["note"] = str(self.out.resolve())
        with self.assertRaisesRegex(packet.PacketError, "would reveal"):
            self.run_packet(results)
        self.assertFalse((self.out / "packet-a.tar.gz").exists())

    def test_the_runtime_archive_cannot_write_outside_its_folder(self):
        for name, link in (("../evil", None), ("lib/a.so", "../../evil"), ("lib/b.so", "/etc/passwd")):
            path = self.out.parent / "r.tar.gz"
            with tarfile.open(path, "w:gz") as bundle:
                info = tarfile.TarInfo(name)
                if link:
                    info.type, info.linkname = tarfile.SYMTYPE, link
                bundle.addfile(info, None if link else io.BytesIO(b""))
            with self.subTest(name), self.assertRaisesRegex(packet.PacketError, "unsafe"):
                packet.unpack_server(path, self.out.parent / "unpacked")

    def test_device_names_come_from_the_servers_own_lines(self):
        log = self.out.parent / "server.log"
        log.write_text("x: CPU_Mapped model buffer size =   205.08 MiB\nx:        CUDA0 model buffer size =   520.40 MiB\n"
                       "x:        CUDA1 model buffer size =   520.42 MiB\n")
        self.assertEqual(packet.devices_used(log), {"CPU": 205.08, "CUDA0": 520.40, "CUDA1": 520.42})

    def test_pins_match_the_managed_runtime_manifest(self):
        releases = {entry["runtime_id"]: entry for entry in json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]}
        for runtime_id in packet.RUNTIMES.values():
            self.assertLess(releases[runtime_id]["archive"]["size_bytes"] + packet.MODEL["size_bytes"], packet.LIMITS["download_bytes"])
        self.assertRegex(packet.MODEL["url"], r"/resolve/[0-9a-f]{40}/")


if __name__ == "__main__":
    unittest.main()
