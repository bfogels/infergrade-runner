"""Acceptance rules and the archive of server packet A. No download, GPU or model."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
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
import own_python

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
    return {**dict.fromkeys(fields), "report_version": version, "state": "complete", "evidence_tier": "managed_local_run",
            "experimental": True, "publishable": False, "reported_server": seen, **values}


def card_section(name, accelerator):
    """What card_readings writes for a stage: the server on the stage's cards, or no nvidia-smi at all."""
    nothing = {"source": "nvidia-smi", "state": "not_measured", "because": "nvidia_smi_missing", "every_seconds": 1.0, "samples": 0, "samples_without_answer": 0, "cards": []}
    if accelerator != "cuda":
        return nothing
    used = {"gpu1": (1,), "split": (0, 1)}.get(name, (0,))
    return {**nothing, "state": "measured", "because": None, "samples": 9, "cards": [
        {"card": n, "name": GPU["name"], "memory_total_mib": 24564, "used_before_load_mib": 10, "used_after_load_mib": 1510 if n in used else 10, "used_peak_mib": 1520 if n in used else 10,
         "used_after_stop_mib": 10, "lowest_free_mib": 22500, "ours_after_load_mib": 1500 if n in used else 0, "ours_peak_mib": 1510 if n in used else 0, "not_ours_peak_mib": 10,
         "used_by_this_run": n in used, "memory_attributable": True, "activity_attributable": True, "not_attributable_because": [], "busy_percent": {"mean": 60.0, "peak": 99.0},
         "power_watts": {"mean": 200.0, "peak": 300.0}, "temperature_c": None, "by_minute": [], "samples": 9, "largest_gap_seconds": 1.2} for n in (0, 1)]}


def speed_result(name="gpu0", devices=None, added=None, accelerator="cuda", change=lambda report: None, **report):
    load, start = packet.check_load(accelerator, name), 10**18 + packet.STAGES.index(name) * 10**12
    reply = {"max_tokens": load["tokens"], "thinking": False}
    levels = []
    for i, level in enumerate(load["levels"]):
        base = start + i * 45 * 10**9
        rows = [{"request": n, "outcome": "answered", "first_answer_ms": 50.0 + n, "first_token_ms": 50.0 + n, "total_ms": 400.0, "tokens": load["tokens"],
                 "finish_reason": "length", "started_ns": base + (n // level) * 10**9, "ended_ns": base + (n // level) * 10**9 + 4 * 10**8} for n in range(load["requests"])]
        levels.append({"concurrency": level, "requests": rows, "summary": perf.summarize(rows, 2000, False, 40.0)})
    made = shared(packet.SPEED_FIELDS, perf.REPORT_VERSION, accelerator, 4096, max(load["levels"]), client_errors=[], engine="llama.cpp",
                  hardware={"system": "Linux", "architecture": "x86_64", "cpus": 32, "chip": "x", "gpus": ["NVIDIA GeForce RTX 4090, 595.71.05"] * 2 if accelerator == "cuda" else [],
                            "visible_gpus": {"gpu1": "1", "split": "0,1"}.get(name, "0") if accelerator == "cuda" else None}, sampler_confirmed_by_server_log=True,
                  workload_sha256=lane.load_panel("ifbench-30-v1")["rows_sha256"], wall_seconds=90.0, levels=levels, card_readings=card_section(name, accelerator),
                  client={"lock_sha256": lane.load_pins()["harnesses"]["aiperf"]["lock_sha256"]},
                  runner={"performance_sha256": lane._sha256_file(Path(perf.__file__)), "card_readings_sha256": lane._sha256_file(Path(packet.card_readings.__file__))},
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
                "server": dict(packet._asked_server(accelerator, SERVER, 8192), beside_binary_sha256=lane._digest([])),
                "harness": {"lock_sha256": lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]},
                "runner": {"lane_sha256": lane._digest([lane._sha256_file(Path(m.__file__)) for m in (lane, lane.inspect_log)])}}
    identity.update(report.pop("identity", {}))
    items = [dict(lane._item(item, "reply", "stop", 100, 60, 1.5, None, dict.fromkeys(metrics, float(n < 12)), metrics, 10**6)) for n, item in enumerate(pinned["item_ids"])]
    made = shared(packet.PANEL_FIELDS, lane.REPORT_VERSION, accelerator, 8192, 1, identity=identity, identity_sha256=lane._digest(identity), items=items,
                  attempts=[{"outcome": "finished", "wall_seconds": 60.0,
                             "server_logged": {"generations": len(items), "output_tokens": sum(item["output_tokens"] for item in items)}}],
                  summary=lane.summarize(items, metrics),
                  observed=evidence.observed(items, metrics, (), limits["output_tokens_per_item"]))
    made["thinking"] = {"requested": "off", "verdict": lane.reasoning_verdict(made["reported_server"], made["summary"])}
    made.update(report)
    change(made)
    again = panel_regrade(made)
    return dict(speed_result(accelerator=accelerator), report=made, regrade=dict(again, **(regrade or {})))


def panel_regrade(report):
    return {"rescore_version": lane.RESCORE_VERSION, "model_server_used": False, "report_sha256": lane._digest(report),
            "identity_sha256": report["identity_sha256"], "items": len(report["items"]), "harness_regrade_identical": True,
            "authors_scorer_commit": lane.load_pins()["scorers"]["ifbench"]["commit"], "authors_scorer_identical": True,
            "metrics": {name: {"run": score["passed"], "authors_scorer": score["passed"], "harness_regrade_mismatches": [], "authors_scorer_mismatches": []}
                        for name, score in report["summary"]["scores"].items()}}


def change_second_gpu(report):
    # Keep the report internally consistent when the card sampler is present.
    report["hardware"]["gpus"][1] = "other GPU, 595.71.05"
    if "card_readings" in report:
        report["card_readings"]["cards"][1]["name"] = "other GPU"


def good_results(accelerator="cuda"):
    return {"inventory": {"accelerator": accelerator, "gpus": [GPU, GPU] if accelerator == "cuda" else []},
            "assets": {"model_sha256": packet.MODEL["sha256"], "runtime_id": packet.RUNTIMES[accelerator], "server_sha256": SERVER},
            "panel": panel_result(accelerator), **{name: speed_result(name, accelerator=accelerator) for name in ("gpu0", "gpu1", "split", "speed")}}


def stage_clock():
    """Only advance Packet A's clock when a stand-in returns an already measured stage."""
    clock = mock.Mock(wraps=packet.time)
    monotonic = packet.time.monotonic
    clock.extra = 0.0
    clock.monotonic.side_effect = lambda: monotonic() + clock.extra
    return clock


@unittest.skipIf(os.name == "nt", "Linux packet, tested on POSIX")
class PacketTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name) / "packet"
        self.ran = []

    def run_packet(self, results, accelerator="cuda", during=lambda name: None, commit=COMMIT, **options):
        clock = stage_clock()

        def stage(output, name):
            self.ran.append(name)
            during(name)
            clock.extra += 60.0 if name == "panel" else 90.0
            (output / name).mkdir(exist_ok=True)
            (output / name / "report.json").write_text(json.dumps(results[name]["report"]))
            if "regrade" in results[name]:
                (output / name / "rescore.json").write_text(json.dumps(results[name]["regrade"]))
            return results[name]

        patches = [mock.patch.object(packet, "time", clock),
                   mock.patch.object(packet, "command_output", side_effect=lambda *command: commit if "rev-parse" in command else ""),
                   mock.patch.object(packet, "inventory", return_value=results["inventory"]),
                   mock.patch.object(packet, "inventory_problem", return_value=None), mock.patch.object(packet, "disk_problem", return_value=None),
                   mock.patch.object(packet, "assets", return_value={"server": str(self.out / "server"), "server_sha256": SERVER, "model": "m"}),
                   mock.patch.object(packet, "short_check", side_effect=lambda output, found, acc, name, devices: stage(output, name)),
                   mock.patch.object(packet, "panel", side_effect=lambda output, *_args: stage(output, "panel"))]
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for patch in patches:
                stack.enter_context(patch)
            return packet.run(self.out, accelerator, **options)

    def test_damaged_stage_records_stop_resume_and_verification_before_replacement(self):
        self.run_packet(good_results())
        checkpoint = self.out / "packet.json"
        archive = self.out / "packet-a.tar.gz"
        original, saved = checkpoint.read_bytes(), archive.read_bytes()
        self.ran.clear()
        for path, value in ((("active_seconds",), None), (("running",), None),
                            (("stages", "gpu0"), []), (("stages", "gpu0", "result"), False),
                            (("stages", "gpu0", "problem"), None), (("stages", "gpu0", "problem"), False),
                            (("stages", "gpu0", "problem"), []), (("stages", "gpu0", "problem"), "")):
            with self.subTest(path=path, value=value):
                data = json.loads(original)
                field = data
                for key in path[:-1]:
                    field = field[key]
                if value is None:
                    del field[path[-1]]
                else:
                    field[path[-1]] = value
                damaged = json.dumps(data).encode()
                checkpoint.write_bytes(damaged)
                with self.assertRaises(packet.PacketError):
                    self.run_packet(good_results())
                self.assertEqual(self.ran, [])
                self.assertEqual(checkpoint.read_bytes(), damaged)
                self.assertEqual(archive.read_bytes(), saved)
                with self.assertRaises(packet.PacketError):
                    packet.verify(packet.write_archive(self.out))
                archive.write_bytes(saved)
        checkpoint.write_bytes(original)
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, [])

    def test_reused_measurements_must_match_the_server_after_assets_are_reloaded(self):
        for accelerator in ("cuda", "cpu"):
            with self.subTest(accelerator=accelerator):
                self.out = self.out.parent / accelerator
                original = self.run_packet(good_results(accelerator), accelerator, force_failure="speed")
                self.assertEqual(original["failed_stage"], "speed")
                reports = {name: (self.out / name / "report.json").read_bytes()
                           for name in ("gpu0", "gpu1", "split", "panel")}
                self.ran.clear()
                with mock.patch.object(sys.modules[__name__], "SERVER", "6" * 64):
                    blocked = self.run_packet(good_results(accelerator), accelerator)
                self.assertEqual(self.ran, [])
                self.assertEqual(blocked["failed_stage"], "assets")
                self.assertIn("gpu0", blocked["problem"])
                self.assertEqual(blocked["active_seconds"], original["active_seconds"])
                self.assertFalse(packet.verify(self.out / "packet-a.tar.gz")["passed"])
                for name, data in reports.items():
                    self.assertEqual((self.out / name / "report.json").read_bytes(), data)

                self.assertTrue(self.run_packet(good_results(accelerator), accelerator)["passed"])
                self.assertEqual(self.ran, ["speed"])
                self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_library_changes_stop_retry_only_after_retaining_measurements(self):
        for accelerator in ("cpu", "cuda"):
            for step in ("gpu0", "gpu1", "speed"):
                with self.subTest(accelerator=accelerator, step=step):
                    self.out = self.out.parent / (accelerator + step)
                    original = self.run_packet(good_results(accelerator), accelerator, force_failure=step)
                    before = (self.out / "gpu0/report.json").read_bytes() if step != "gpu0" else None
                    library = self.out / "inert.so.0"
                    library.write_bytes(b"changed")
                    self.ran.clear()
                    results = good_results(accelerator)
                    if step == "gpu0":
                        server = results["panel"]["report"]["identity"]["server"]
                        server["beside_binary_sha256"] = lane._libraries_digest(self.out / "server")
                        results["panel"] = panel_result(accelerator, identity={"server": server})
                        self.assertTrue(self.run_packet(results, accelerator)["passed"])
                    else:
                        blocked = self.run_packet(results, accelerator)
                        self.assertEqual(self.ran, [])
                        self.assertEqual(blocked["failed_stage"], "assets")
                        self.assertIn("libraries", blocked["problem"])
                        self.assertEqual(blocked["active_seconds"], original["active_seconds"])
                        self.assertFalse(packet.verify(self.out / "packet-a.tar.gz")["passed"])
                        self.assertEqual((self.out / "gpu0/report.json").read_bytes(), before)
                        library.unlink()
                        self.assertTrue(self.run_packet(results, accelerator)["passed"])
                    self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_panel_libraries_must_agree_with_packet_during_capture_and_verification(self):
        results = good_results()
        server = dict(results["panel"]["report"]["identity"]["server"], beside_binary_sha256="8" * 64)
        results["panel"] = panel_result(identity={"server": server})
        blocked = self.run_packet(results)
        self.assertEqual(blocked["failed_stage"], "panel")
        self.assertIn("libraries", blocked["problem"])
        self.assertNotIn("speed", self.ran)
        self.assertFalse(packet.verify(self.out / "packet-a.tar.gz")["passed"])
        self.out = self.out.parent / "clean"
        passed = self.run_packet(good_results())
        self.assertTrue(passed["passed"])
        checkpoint = self.out / "packet.json"
        for digest in ("8" * 64, None, "?", False):
            with self.subTest(digest=digest):
                checkpoint.write_text(json.dumps(dict(passed, server_libraries_sha256=digest)))
                with self.assertRaisesRegex(packet.PacketError, "librar"):
                    packet.verify(packet.write_archive(self.out))
        del passed["server_libraries_sha256"]
        checkpoint.write_text(json.dumps(passed))
        self.assertTrue(packet.verify(packet.write_archive(self.out))["passed"])

    def test_library_receipt_survives_failed_inventory_and_cannot_be_rolled_back(self):
        first = self.run_packet(good_results(), force_failure="gpu1")
        self.ran.clear()
        receipt = first.pop("server_libraries_sha256")
        checkpoint = self.out / "packet.json"
        checkpoint.write_text(json.dumps(first))
        with self.assertRaisesRegex(packet.PacketError, "archive"):
            self.run_packet(good_results())
        checkpoint.write_text(json.dumps(dict(first, server_libraries_sha256=receipt)))
        failed = self.run_packet(good_results(), force_failure="inventory")
        self.assertEqual(failed["server_libraries_sha256"], receipt)
        (self.out / "inert.so.0").write_bytes(b"changed")
        self.assertEqual(self.run_packet(good_results())["failed_stage"], "assets")
        self.assertEqual(self.ran, [])

    def test_older_packet_can_recover_library_identity_from_its_retained_panel(self):
        earlier = self.run_packet(good_results(), force_failure="speed")
        del earlier["server_libraries_sha256"]
        (self.out / "packet.json").write_text(json.dumps(earlier))
        packet.write_archive(self.out)
        self.ran.clear()
        (self.out / "inert.so.0").write_bytes(b"changed")
        self.assertEqual(self.run_packet(good_results())["failed_stage"], "assets")
        self.assertEqual(self.ran, [])

    def test_assets_can_change_before_the_first_measurement(self):
        self.assertFalse(self.run_packet(good_results(), force_failure="gpu0")["passed"])
        with mock.patch.object(sys.modules[__name__], "SERVER", "6" * 64):
            self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, list(packet.ACTIVE))
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_reused_stages_require_the_same_gpu_names_but_allow_driver_updates(self):
        self.assertFalse(self.run_packet(good_results(), force_failure="inventory")["passed"])
        self.assertFalse(self.run_packet(good_results(), force_failure="speed")["passed"])
        self.ran.clear()
        other = good_results()
        other["inventory"]["gpus"] = [GPU, {**GPU, "name": "other GPU"}]
        refused = self.run_packet(other)
        self.assertEqual(self.ran, [])
        self.assertEqual(refused["failed_stage"], "inventory")
        self.assertIn("GPU", refused["problem"])
        self.assertFalse(packet.verify(self.out / "packet-a.tar.gz")["passed"])

        same = good_results()
        same["inventory"]["gpus"] = [{**GPU, "driver_version": "600.1"}] * 2
        same["speed"]["report"]["hardware"]["gpus"] = [GPU["name"] + ", 600.1"] * 2
        self.assertTrue(self.run_packet(same)["passed"])
        self.assertEqual(self.ran, ["speed"])
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_each_speed_report_must_agree_with_inventory_even_when_resealed(self):
        self.assertTrue(self.run_packet(good_results())["passed"])
        summary = self.out / "packet.json"
        original = summary.read_bytes()
        for name in ("gpu0", "gpu1", "split", "speed", "inventory"):
            with self.subTest(name=name):
                state = json.loads(original)
                result = state["stages"][name]["result"]
                if name == "inventory":
                    result["gpus"][1]["name"] = "other GPU"
                else:
                    report = result["report"]
                    change_second_gpu(report)
                    (self.out / name / "report.json").write_text(json.dumps(report))
                summary.write_text(json.dumps(state))
                archive = packet.write_archive(self.out)
                if name != "inventory":
                    saved = json.loads(original)["stages"][name]["result"]["report"]
                    (self.out / name / "report.json").write_text(json.dumps(saved))
                with self.assertRaisesRegex(packet.PacketError, "GPUs in"):
                    packet.verify(archive)
        summary.write_bytes(original)
        self.assertTrue(packet.verify(packet.write_archive(self.out))["passed"])

    def test_a_new_speed_report_on_another_gpu_fails_the_live_stage(self):
        results = good_results()
        change_second_gpu(results["gpu1"]["report"])
        outcome = self.run_packet(results)
        self.assertEqual(self.ran, ["gpu0", "gpu1"])
        self.assertEqual(outcome["failed_stage"], "gpu1")
        self.assertIn("GPUs in gpu1", outcome["problem"])
        self.assertFalse(packet.verify(self.out / "packet-a.tar.gz")["passed"])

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

    def test_panel_limits_remain_whole_numbers_even_with_fresh_digests(self):
        for accelerator in ("cpu", "cuda"):
            valid = panel_result(accelerator)
            self.assertIsNone(packet.stage_problem("panel", valid, accelerator, SERVER))
            for key in lane.LIMITS:
                with self.subTest(accelerator=accelerator, key=key):
                    result = panel_result(accelerator)
                    report = result["report"]
                    limits = report["identity"]["limits"]
                    limits[key] = float(limits[key])
                    report["identity_sha256"] = lane._digest(report["identity"])
                    result["regrade"] = panel_regrade(report)
                    self.assertIn("limits", packet.stage_problem("panel", result, accelerator, SERVER) or "")

    def test_panel_requires_an_offline_regrade_bound_to_this_report(self):
        for key, value in (("authors_scorer_commit", "0" * 40), ("report_sha256", "0" * 64), ("rescore_version", "other"),
                           ("model_server_used", True), ("authors_scorer_identical", "false"), ("evidence_class", "replayed")):
            with self.subTest(key=key):
                self.assertIn("regrade", packet.stage_problem("panel", panel_result(regrade={key: value}), "cuda", SERVER) or "")
        result = panel_result()
        result["regrade"]["metrics"]["prompt_level_strict"]["authors_scorer_mismatches"] = [1]
        self.assertIn("regrade", packet.stage_problem("panel", result, "cuda", SERVER) or "")
        cached = panel_result(change=lambda r: r["items"][0].update(cached=True))
        self.assertIn("regrade", packet.stage_problem("panel", cached, "cuda", SERVER) or "")

    def test_reported_counts_must_be_integers_even_when_numerically_equal(self):
        for accelerator in ("cpu", "cuda"):
            for field, value in (("context_tokens_per_slot", 8192.0), ("slots", 1.0), ("slots", True)):
                with self.subTest(accelerator=accelerator, field=field, value=value):
                    result = panel_result(accelerator, change=lambda r: r["reported_server"].update({field: value}))
                    self.assertIn("own report", packet.stage_problem("panel", result, accelerator, SERVER) or "accepted")

        for total, offloaded in ((True, True), (1, True), (True, 1), (0, 0), (-1, -1), ("0", "0"),
                                 (2.5, 2.5), (25, 25.0), (25.0, 25), (None, None)):
            with self.subTest(total=total, offloaded=offloaded):
                result = speed_result()
                result["report"]["reported_server"].update(gpu_layers_total=total, gpu_layers_offloaded=offloaded)
                self.assertIn("every layer", packet.stage_problem("gpu0", result, "cuda", SERVER) or "accepted")

    def test_speed_requires_the_pinned_json_types_and_explicit_sampler_confirmation(self):
        for accelerator in ("cpu", "cuda"):
            def problem(change):
                result = speed_result("speed", accelerator=accelerator, change=change)
                return packet.stage_problem("speed", result, accelerator, SERVER)

            self.assertIsNone(problem(lambda report: None))
            for value in ("false", 1, 1.0):
                with self.subTest(accelerator=accelerator, sampler=value):
                    self.assertIn("sampler", problem(lambda report: report.update(sampler_confirmed_by_server_log=value)) or "accepted")
            for path, convert in ((("server", "context_tokens"), float), (("server", "gpu_layers"), float),
                                  (("reply", "thinking"), int), (("body", "chat_template_kwargs", "enable_thinking"), int),
                                  (("load", "requests_per_level"), float), (("body", "max_tokens"), float), (("slots",), float)):
                def change(report):
                    field = report["request"]
                    for key in path[:-1]:
                        field = field[key]
                    field[path[-1]] = convert(field[path[-1]])

                with self.subTest(accelerator=accelerator, path=path):
                    self.assertIn("not the run", problem(change) or "accepted")
            self.assertIn("load level", problem(lambda r: r["levels"][0].update(concurrency=True)) or "accepted")
            self.assertIn("not every request", problem(lambda r: r["levels"][0]["requests"][0].update(request=False)) or "accepted")

    def test_cpu_rehearsals_allow_absent_layer_counts_but_no_gpu_offload(self):
        def check(total, offloaded):
            result = speed_result("speed", accelerator="cpu")
            result["report"]["reported_server"].update(gpu_layers_total=total, gpu_layers_offloaded=offloaded)
            return packet.stage_problem("speed", result, "cpu", SERVER)

        for pair in ((None, None), (0, 0), (25, 0)):
            self.assertIsNone(check(*pair), pair)
        for pair in ((1, 2), (1, 1), (25, 1), (True, 0), (25, False), ("0", 0),
                     (25, 0.0), (25.0, 0), (-1, 0), (25, -1), (None, 0), (25, None)):
            with self.subTest(pair=pair):
                self.assertIn("CPU", check(*pair) or "accepted")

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
                ("speed", speed_result("speed", stopped_by="interrupted"), "completion"),
                ("gpu0", speed_result(client_errors=["ProxyError"]), "completion"),
                ("gpu0", speed_result(publishable=True), "private"),
                ("gpu0", speed_result(experimental=False), "private"),
                ("speed", speed("runner", "managed_vllm_sha256", to=None), "another engine"),
                ("speed", speed("reported_server", "engine", to="vllm"), "own report"),
                ("panel", asked("reported_server", "engine", to=None), "own report"),
                ("panel", panel_result(experimental=False), "private"),
                ("speed", speed("client", to=None), "another version"), ("speed", speed("runner", "performance_sha256", to="x"), "another version"),
                ("speed", speed("reported_server", to=None), "own report"), ("speed", speed("reported_server", "slots", to=1), "own report"),
                ("speed", speed("reported_server", "gpu_layers_offloaded", to=24), "every layer"),
                ("gpu0", speed_result(engine="vllm"), "another engine"), ("gpu0", speed_result(engine_image=None), "expected fields"), ("speed", speed("hardware", to=None), "hardware is not described"),
                ("speed", speed("hardware", "host", to="alice"), "hardware is not described"), ("speed", speed("hardware", "system", to="Darwin"), "hardware is not described"),
                ("speed", speed("hardware", "cpus", to=None), "hardware is not described"), ("speed", speed("hardware", "gpus", to=["one"]), "cards of this stage"),
                ("gpu1", speed_result("gpu1", change=edit("hardware", "visible_gpus", to="0")), "cards of this stage"), ("speed", speed("hardware", "visible_gpus", to=None), "cards of this stage"),
                ("gpu1", speed_result("gpu1", card_readings=card_section("gpu0", "cuda")), "on cards [0], expected [1]"), ("split", speed_result("split", card_readings=card_section("gpu0", "cuda")), "expected [0, 1]"),
                ("speed", speed("card_readings", "cards", 0, "uuid", to="GPU-aaaa"), "card readings do not have the expected fields"), ("speed", speed("card_readings", "cards", 0, "used_peak_mib", to=10), "contradict each other"),
                ("speed", speed_result("speed", card_readings=card_section("speed", "cpu")), "do not cover"), ("speed", speed("runner", "card_readings_sha256", to="0"), "another version"),
                ("speed", speed_result("speed", change=lambda made: made["card_readings"]["cards"].__setitem__(1, packet.card_readings.unreadable_entry(1, None, 2.0))), "do not cover"),
                ("speed", speed(*row, "tokens", to=None), "no valid measurements"), ("speed", speed(*row, "tokens", to=999), "no valid measurements"),
                ("speed", speed(*row, "first_answer_ms", to=1.0), "no valid measurements"), ("speed", speed("wall_seconds", to=None), "does not match its requests"),
                ("speed", speed("levels", 0, "summary", "failed", to=5), "does not match its requests"),
                ("speed", speed("levels", 0, "summary", "first_answer_ms", to={"p50": 1.0, "p95": 1.0}), "does not match its requests"),
                ("panel", panel_result(items=[]), "not fully answered"), ("panel", panel_result(items=panel_result()["report"]["items"][:29]), "not fully answered"),
                ("panel", panel_result(items=panel_result()["report"]["items"][::-1]), "not fully answered"), ("panel", panel_result(simulated=True), "expected fields"),
                ("panel", panel_result(identity={"protocol": "reference_v1"}), "not the run"), ("panel", panel_result(identity={"protocol": "default_v1"}), "not the run"),
                ("panel", panel_result(identity={"generation": {"temperature": 1.0}}), "not the run"),
                ("panel", panel_result(identity_sha256="x"), "not the run"), ("panel", panel_result(identity={"runner": {"lane_sha256": "x"}}), "another version"),
                ("panel", panel_result("cpu"), "not the run"), ("panel", asked("reported_server", "build", to="b1-x"), "own report"),
                ("speed", speed(*row, "finish_reason", to="error"), "no valid measurements"), ("panel", asked("items", 2, "finish_reason", to="error"), "no valid measurements"),
                ("panel", asked("items", 2, "output_tokens", to=0), "no valid measurements"),
                ("panel", asked("summary", "graded", to=0), "does not match its items"), ("panel", asked("items", 2, "output_tokens", to=10**6), "no valid measurements"), ("panel", asked("items", 2, "scores", metrics[0], to=0.0), "does not match its items"),
                ("panel", asked("summary", "output_tokens", to=1), "does not match its items"), ("panel", asked("thinking", "verdict", to="unknown"), "does not match its items"),
                ("panel", asked("attempts", 0, "outcome", to="killed"), "did not finish"), ("panel", dict(panel_result(), regrade=None), "regrade is missing"),
                ("panel", panel_result(publishable=None), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"compare_version": None}), "regrade is missing or disagrees"),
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
        self.assertIsNone(packet.stage_problem("speed", speed("reported_server", "engine", to="llama.cpp"), "cuda", SERVER))

    def _changed_speed(self, **change):
        result = speed_result("speed")
        level = result["report"]["levels"][0]
        level["requests"][0].update(change)
        level["summary"] = perf.summarize(level["requests"], 2000, False, level["summary"]["seconds_to_drain"])
        return result

    def test_each_load_must_be_reached_in_its_own_time_window(self):
        for case in ("control", "serial", "excess", "overlap", "gap", "drains", "over_limit"):
            result = speed_result("speed")
            report = result["report"]
            for i, level in enumerate(report["levels"]):
                concurrency = {"serial": 1, "excess": 6}.get(case, level["concurrency"])
                offset = {"overlap": 0, "gap": 100}.get(case, 45)
                for n, row in enumerate(level["requests"]):
                    start = 10**18 + (offset * i + n // concurrency) * 10**9
                    row.update(started_ns=start, ended_ns=start + 400_000_000)
                level["summary"] = perf.summarize(level["requests"], 2000, False, 40.0)
            report["wall_seconds"] = {"drains": 70.0, "over_limit": 600.0}.get(case, 90.0)
            with self.subTest(case=case):
                problem = packet.stage_problem("speed", result, "cuda", SERVER)
                self.assertEqual(problem is None, case == "control", problem)

    def test_clock_tolerance_does_not_accumulate_across_events(self):
        for change, valid in (({"first_token_ms": 405, "first_answer_ms": 405, "total_ms": 405}, True),
                              ({"first_token_ms": 355, "first_answer_ms": 350, "total_ms": 350}, True),
                              ({"first_token_ms": 406, "first_answer_ms": 402}, False),
                              ({"first_token_ms": 355.1, "first_answer_ms": 353, "total_ms": 350}, False),
                              ({"total_ms": 405, "first_answer_ms": 408}, False)):
            with self.subTest(change=change):
                problem = packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER)
                self.assertEqual(problem is None, valid, problem)

    def test_supplied_usage_and_thinking_must_agree_with_a_real_reply(self):
        for change in ({"thinking_tokens": None, "prompt_tokens": None, "reused_prompt_tokens": None},
                       {"separate_thinking": True, "inline_thinking": False, "thinking_tokens": 1,
                        "prompt_tokens": 5, "reused_prompt_tokens": 0}):
            self.assertIsNone(packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER))
        for change in ({"inline_thinking": []}, {"separate_thinking": "false"}, {"thinking_tokens": -1},
                       {"thinking_tokens": False}, {"prompt_tokens": 0}, {"prompt_tokens": True}, {"prompt_tokens": 2.0},
                       {"reused_prompt_tokens": -1}, {"reused_prompt_tokens": 2, "prompt_tokens": 1}):
            with self.subTest(change=change):
                self.assertIn("no valid measurements", packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER) or "")

    def test_answered_requests_cannot_also_have_failed_for_context(self):
        for flag in (False, True, 0, "false", None):
            with self.subTest(flag=flag):
                result = self._changed_speed(context_too_small=flag)
                problem = packet.stage_problem("speed", result, "cuda", SERVER)
                self.assertEqual(problem is None, flag is False, problem)

        # The same inconsistency must invalidate a previously accepted archive.
        results = good_results()
        results["gpu0"]["report"]["levels"][-1]["requests"][-1]["context_too_small"] = True
        with mock.patch("infergrade.packet_a_verifier._speed_problem", return_value=None):
            self.assertTrue(self.run_packet(results)["passed"])
        with self.assertRaisesRegex(packet.PacketError, "verdict"):
            packet.verify(self.out / "packet-a.tar.gz", COMMIT)

    def test_thinking_usage_is_part_of_completion_usage(self):
        for count in (None, 0, 1, 2, 3):
            with self.subTest(count=count):
                result = self._changed_speed(tokens=2, finish_reason="stop", thinking_tokens=count)
                problem = packet.stage_problem("speed", result, "cuda", SERVER)
                self.assertEqual(problem is None, count != 3, problem)

    def test_complete_speed_accepts_only_null_or_empty_error_lists(self):
        for errors in (None, [], False, 0, "", {}, ["TimeoutError"]):
            with self.subTest(errors=errors):
                problem = packet.stage_problem("gpu0", speed_result(client_errors=errors), "cuda", SERVER)
                self.assertEqual(problem is None, errors in (None, []), problem)

    def test_latency_cannot_exceed_the_request_span_beyond_clock_tolerance(self):
        start = speed_result("speed")["report"]["levels"][0]["requests"][0]["started_ns"]
        for change, valid in (({"total_ms": 350.0}, True), ({"total_ms": 405.0}, True),
                              ({"total_ms": 405.001}, False), ({"total_ms": 30000.0}, False),
                              ({"ended_ns": start + 1}, False), ({"started_ns": True}, False),
                              ({"started_ns": float(start)}, False), ({"ended_ns": float(start + 400_000_000)}, False)):
            with self.subTest(change=change):
                problem = packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER)
                if valid:
                    self.assertIsNone(problem)
                else:
                    self.assertIn("no valid measurements", problem or "")

    def test_answered_requests_cannot_be_early_cutoffs_even_with_rebuilt_totals(self):
        for change in ({}, {"finish_reason": "stop", "tokens": 1}):
            self.assertIsNone(packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER))
        for change in ({"tokens": 1}, {"tokens": 1.5, "finish_reason": "stop"}, {"tokens": True}, {"cut_off_early": True}):
            with self.subTest(change=change):
                self.assertIn("no valid measurements", packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER) or "")

        # A prior writer could accept an early length ending as a fast success.
        results = {**good_results(), "speed": self._changed_speed(tokens=1)}
        with mock.patch("infergrade.packet_a_verifier._speed_problem", return_value=None):
            self.assertTrue(self.run_packet(results)["passed"])
        with self.assertRaisesRegex(packet.PacketError, "verdict"):
            packet.verify(self.out / "packet-a.tar.gz", COMMIT)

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
        finished = sum(outcome["stages"][name]["seconds"] for name in packet.ACTIVE)
        self.assertAlmostEqual(outcome["active_seconds"] - finished, 600 + packet.HEARTBEAT)
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_resealed_stage_times_must_cover_measured_work(self):
        packet_path = self.out / "packet.json"
        self.run_packet(good_results())
        original = packet_path.read_text()

        def verify(change):
            saved = json.loads(original)
            change(saved)
            packet_path.write_text(json.dumps(saved))
            return packet.verify(packet.write_archive(self.out), COMMIT)

        for value in (0, 1, -100, True, float("inf"), float("nan")):
            def shrink(saved):
                for name in packet.ACTIVE:
                    saved["stages"][name]["seconds"] = value
                saved["active_seconds"] = value * len(packet.ACTIVE)

            with self.subTest(seconds=value), self.assertRaisesRegex(packet.PacketError, "verdict"):
                verify(shrink)
        for name in packet.ACTIVE:
            with self.subTest(stage=name), self.assertRaisesRegex(packet.PacketError, "verdict"):
                verify(lambda saved: saved["stages"][name].update(seconds=1.0))
        with self.assertRaisesRegex(packet.PacketError, "verdict"):
            verify(lambda saved: saved.update(active_seconds=saved["active_seconds"] - 0.1))

    def test_panel_resume_charges_prior_attempts_even_when_only_the_regrade_remains(self):
        def earlier(report):
            report["attempts"].insert(0, {"outcome": "killed", "wall_seconds": 20.0,
                                          "server_logged": {"generations": 0, "output_tokens": 0}})

        results = good_results()
        results["panel"] = panel_result(change=earlier)
        saved = packet.start_packet(self.out, "cuda", COMMIT)
        saved["running"] = {"name": "panel", "seconds": 20.0}
        self.out.mkdir()
        path = self.out / "packet.json"
        path.write_text(json.dumps(saved))
        done = self.run_packet(results)
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])
        current = sum(done["stages"][name]["seconds"] for name in packet.ACTIVE)
        for regrade_only in (False, True):
            if regrade_only:
                done["stages"]["panel"]["seconds"] = 1.0
                # Surplus time alone does not prove that this was a regrade.
                path.write_text(json.dumps(dict(done, active_seconds=current + 21)))
                with self.assertRaisesRegex(packet.PacketError, "verdict"):
                    packet.verify(packet.write_archive(self.out))
                done["stages"]["panel"]["result"]["regrade_only"] = True
            # A fresh attempt costs 60 s, a cached panel still owes those 60 s plus a new regrade.
            due = current + 20 + int(regrade_only)
            for active, valid in ((due, True), (due - 1, False)):
                with self.subTest(cached=regrade_only, seconds=active):
                    path.write_text(json.dumps(dict(done, active_seconds=active)))
                    archive = packet.write_archive(self.out)
                    if valid:
                        self.assertTrue(packet.verify(archive)["passed"])
                    else:
                        with self.assertRaisesRegex(packet.PacketError, "verdict"):
                            packet.verify(archive)

    def test_an_interrupted_speed_report_must_fit_the_clock_before_retry(self):
        results = good_results()
        report = self.out / "speed/report.json"

        def kill(name):
            if name == "speed":
                report.parent.mkdir()
                report.write_text(json.dumps(results[name]["report"]))
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_packet(results, during=kill)
        self.ran.clear()
        checkpoint = self.out / "packet.json"
        saved = json.loads(checkpoint.read_text())
        original = report.read_bytes()
        due = results["speed"]["report"]["wall_seconds"] - packet.HEARTBEAT
        for elapsed in (0, due - 0.1):
            saved["running"]["seconds"] = elapsed
            checkpoint.write_text(json.dumps(saved))
            with self.subTest(elapsed=elapsed), self.assertRaisesRegex(packet.PacketError, "speed time"):
                self.run_packet(results)
            self.assertEqual(self.ran, [])
            self.assertEqual(json.loads(checkpoint.read_text()), saved)
            self.assertEqual(report.read_bytes(), original)
            self.assertFalse((self.out / "speed.unfinished-1").exists())

        saved["running"]["seconds"] = due
        checkpoint.write_text(json.dumps(saved))
        for damaged in (b"{", b"{}", b'{"wall_seconds": true}', b'{"wall_seconds": -1}'):
            report.write_bytes(damaged)
            with self.subTest(damaged=damaged), self.assertRaises(packet.PacketError):
                self.run_packet(results)
            self.assertEqual(self.ran, [])
        report.write_bytes(original)
        done = self.run_packet(results)
        self.assertEqual(self.ran, ["speed"])
        spent = sum(done["stages"][name]["seconds"] for name in packet.ACTIVE)
        self.assertAlmostEqual(done["active_seconds"] - spent, due + packet.HEARTBEAT)
        self.assertEqual((self.out / "speed.unfinished-1/report.json").read_bytes(), original)
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_damaged_panel_clocks_refuse_retry_before_replacing_evidence(self):
        results = good_results()
        self.assertEqual(self.run_packet(results, force_failure="panel")["failed_stage"], "panel")
        self.ran.clear()
        checkpoint, archive = self.out / "packet.json", self.out / "packet-a.tar.gz"
        original = checkpoint.read_bytes(), archive.read_bytes()
        folder = self.out / "panel"
        folder.mkdir()
        for filename in ("run.json", "report.json"):
            path = folder / filename
            for data in (b"{", bytes([255]), b"null"):
                with self.subTest(filename=filename, data=data):
                    path.write_bytes(data)
                    with self.assertRaisesRegex(packet.PacketError, "panel"):
                        self.run_packet(results)
                    self.assertEqual(self.ran, [])
                    self.assertEqual(path.read_bytes(), data)
                    self.assertEqual((checkpoint.read_bytes(), archive.read_bytes()), original)
            path.unlink()
        self.assertTrue(self.run_packet(results)["passed"])

    def test_interrupted_panel_work_is_paid_before_resuming(self):
        def kill(name):
            if name == "panel":
                raise KeyboardInterrupt

        results = good_results()
        with self.assertRaises(KeyboardInterrupt):
            self.run_packet(results, during=kill)
        folder = self.out / "panel"
        folder.mkdir()
        path = self.out / "packet.json"
        saved = json.loads(path.read_text())
        report = results["panel"]["report"]
        self.ran.clear()
        for filename in ("report.json", "run.json"):
            data = report if filename == "report.json" else {"state": "incomplete", "attempts": report["attempts"]}
            (folder / filename).write_text(json.dumps(data))
            with self.subTest(filename=filename), self.assertRaisesRegex(packet.PacketError, "panel time"):
                self.run_packet(results)
            self.assertEqual(self.ran, [])
            (folder / filename).unlink()
        (folder / "run.json").write_text(json.dumps({"state": "complete", "attempts": report["attempts"]}))
        (folder / "report.json").write_text(json.dumps(report))
        (self.out / "panel-gpu.json").write_text(json.dumps({"0": 1500}))
        results["panel"]["regrade_only"] = True
        saved["running"]["seconds"] = 60.0
        path.write_text(json.dumps(saved))
        self.assertTrue(self.run_packet(results)["passed"])
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_a_failed_regrade_cannot_restart_an_answered_panel_without_its_checkpoint(self):
        for state in (None, "unknown"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                self.out = Path(directory) / "packet"
                results = good_results()
                results["panel"] = panel_result(regrade={"authors_scorer_identical": False})
                self.assertEqual(self.run_packet(results)["failed_stage"], "panel")
                if state:
                    (self.out / "panel/run.json").write_text(json.dumps({
                        "state": state, "attempts": results["panel"]["report"]["attempts"]}))
                files = ["packet.json", "packet-a.tar.gz", "panel/report.json", "panel/rescore.json"]
                before = [(self.out / name).read_bytes() for name in files]
                self.ran.clear()
                with self.assertRaisesRegex(packet.PacketError, "panel/run.json"):
                    self.run_packet(good_results())
                self.assertEqual(self.ran, [])
                self.assertEqual([(self.out / name).read_bytes() for name in files], before)

    def test_interrupted_resume_cannot_use_the_previous_panel_gpu_reading(self):
        folder = self.out / "panel"
        folder.mkdir(parents=True)
        record = folder / "run.json"
        record.write_text(json.dumps({"state": "incomplete"}))
        measured = self.out / "panel-gpu.json"
        measured.write_text('{"0": 1500}')
        prior = self.out / "panel-gpu.json.unfinished-1"
        prior.write_text("earlier reading")
        found = {"server": "s", "server_sha256": SERVER, "model": "m"}

        def interrupted(*args, **kwargs):
            self.assertTrue(kwargs["resume"])
            record.write_text(json.dumps({"state": "complete"}))
            raise packet.PacketError("lost connection before new sample")

        with mock.patch.object(lane, "run", side_effect=interrupted), mock.patch.object(packet, "GpuWatch"), \
                self.assertRaisesRegex(packet.PacketError, "lost connection"):
            packet.panel(self.out, found, "cuda")
        self.assertFalse(measured.exists())
        self.assertEqual(prior.read_text(), "earlier reading")
        self.assertEqual((self.out / "panel-gpu.json.unfinished-2").read_text(), '{"0": 1500}')

    def test_panel_never_moves_observed_work_aside_if_run_json_was_lost(self):
        found = {"server": "s", "server_sha256": SERVER, "model": "m"}
        for relative in ("panel/report.json", "panel/rescore.json", "panel/private/server.log", "panel-gpu.json"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                receipt = work / relative
                receipt.parent.mkdir(parents=True, exist_ok=True)
                receipt.write_text("prior work")
                with mock.patch.object(packet, "GpuWatch", side_effect=AssertionError("started another panel")), \
                        self.assertRaisesRegex(packet.PacketError, "panel/run.json"):
                    packet.panel(work, found, "cuda")
                self.assertEqual(receipt.read_text(), "prior work")
                self.assertFalse((work / "panel.unfinished-1").exists())

    def test_rebuilding_a_passed_packet_cannot_discard_an_archived_panel_checkpoint(self):
        results = good_results()
        self.assertTrue(self.run_packet(results)["passed"])
        checkpoint = self.out / "panel/run.json"
        checkpoint.write_text(json.dumps({"state": "complete", "attempts": results["panel"]["report"]["attempts"]}))
        archive = packet.write_archive(self.out)
        before = archive.read_bytes()
        checkpoint.unlink()
        self.ran.clear()
        with self.assertRaisesRegex(packet.PacketError, "panel/run.json"):
            self.run_packet(results)
        self.assertEqual(self.ran, [])
        self.assertEqual(archive.read_bytes(), before)

    def _archive_failed_panel(self):
        results = good_results()
        results["panel"] = panel_result(regrade={"authors_scorer_identical": False})
        self.assertEqual(self.run_packet(results)["failed_stage"], "panel")
        checkpoint = self.out / "panel/run.json"
        checkpoint.write_text(json.dumps({"state": "complete", "attempts": results["panel"]["report"]["attempts"]}))
        return results, checkpoint, packet.write_archive(self.out)

    def test_losing_a_checkpoint_during_retry_preserves_the_previous_archive(self):
        results, checkpoint, archive = self._archive_failed_panel()
        before = archive.read_bytes()

        def lose_checkpoint(name):
            self.assertEqual(name, "panel")
            checkpoint.rename(self.out / "lost.json")
            packet._panel_record(self.out, "run.json")

        with self.assertRaisesRegex(packet.PacketError, "panel/run.json"):
            self.run_packet(results, during=lose_checkpoint)
        self.assertEqual(archive.read_bytes(), before)
        self.assertEqual(packet.read_archive(archive)["panel/run.json"], (self.out / "lost.json").read_bytes())
        self.assertEqual(json.loads((self.out / "packet.json").read_text())["failed_stage"], "panel")

    def test_no_archive_for_a_panel_with_only_a_gpu_reading(self):
        self.out.mkdir(exist_ok=True)
        (self.out / "panel-gpu.json").write_text('{"0": 1500}')
        with self.assertRaisesRegex(packet.PacketError, "panel/run.json"):
            packet.write_archive(self.out)
        self.assertFalse((self.out / "packet-a.tar.gz").exists())

    def test_busy_start_after_setting_aside_a_panel_can_be_retried(self):
        results, record, archive = self._archive_failed_panel()
        checkpoint = record.read_bytes()
        run_panel = packet.panel

        def busy(name):
            self.assertEqual(name, "panel")
            with mock.patch.object(packet, "GpuWatch"), mock.patch.object(lane, "run", side_effect=lane.HarnessError("not started: busy")):
                run_panel(self.out, {"server": "s", "server_sha256": SERVER, "model": "m"}, "cuda")

        failed = self.run_packet(results, during=busy)
        self.assertEqual(failed["problem"], "not started: busy")
        self.assertEqual(json.loads(packet.read_archive(archive)["packet.json"])["problem"], failed["problem"])
        self.assertEqual((self.out / "panel.unfinished-1/run.json").read_bytes(), checkpoint)
        self.ran.clear()
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, ["panel", "speed"])
        self.assertTrue(packet.verify(archive, COMMIT)["passed"])

    def test_second_interruption_points_to_the_retained_panel(self):
        results, record, archive = self._archive_failed_panel()
        checkpoint = record.read_bytes()
        before = archive.read_bytes()

        def interrupt(name):
            self.assertEqual(name, "panel")
            packet.set_aside(record.parent)
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_packet(results, during=interrupt)
        self.ran.clear()
        with self.assertRaisesRegex(packet.PacketError, "copy panel.unfinished-1/run.json.*panel/run.json.*archive.*new folder"):
            self.run_packet(results)
        self.assertEqual(self.ran, [])
        self.assertEqual((self.out / "panel.unfinished-1/run.json").read_bytes(), checkpoint)
        self.assertEqual(archive.read_bytes(), before)

    def test_a_timeout_charges_cleanup_and_allows_a_budgeted_retry(self):
        def late(name):
            if name == "gpu0":
                packet.time.extra += packet.CAPS[name] + 0.1
                raise packet.StageTimeout("timeout followed by cleanup")

        failed = self.run_packet(good_results(), during=late)
        self.assertEqual(failed["failed_stage"], "gpu0")
        self.assertGreater(failed["active_seconds"], packet.CAPS["gpu0"])
        self.assertFalse(packet.verify(self.out / "packet-a.tar.gz")["passed"])
        done = self.run_packet(good_results())
        finished = sum(done["stages"][name]["seconds"] for name in packet.ACTIVE)
        self.assertAlmostEqual(done["active_seconds"] - finished, failed["active_seconds"])
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

    def test_a_late_success_stops_immediately_and_cannot_be_kept(self):
        def late(name):
            if name == "gpu0":
                packet.time.extra += packet.CAPS[name]

        failed = self.run_packet(good_results(), during=late)
        self.assertEqual((failed["failed_stage"], self.ran), ("gpu0", ["gpu0"]))
        failed["stages"]["gpu0"]["problem"] = None
        (self.out / "packet.json").write_text(json.dumps(failed))
        with self.assertRaisesRegex(packet.PacketError, "stage time"):
            self.run_packet(good_results())

    def test_unfinished_cleanup_is_charged_before_retry(self):
        saved = packet.start_packet(self.out, "cuda", COMMIT)
        self.out.mkdir()
        path = self.out / "packet.json"
        for name in ("assets", "gpu0"):
            saved["running"] = {"name": name, "seconds": packet.CAPS[name] + 1}
            path.write_text(json.dumps(saved))
            resumed = packet.start_packet(self.out, "cuda", COMMIT)
            due = 0 if name == "assets" else packet.CAPS[name] + 1 + packet.HEARTBEAT
            self.assertEqual(resumed["active_seconds"], due)
        saved["active_seconds"] = packet.LIMITS["active_seconds"] - due + 1
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(packet.PacketError, "budget"):
            self.run_packet(good_results())
        self.assertEqual(self.ran, [])

    def test_an_invalid_saved_clock_cannot_fund_another_attempt(self):
        self.run_packet(good_results(), force_failure="panel")
        path = self.out / "packet.json"
        saved = json.loads(path.read_text())
        self.ran.clear()
        for field, value in (("active_seconds", -1), ("active_seconds", True), ("active_seconds", 0),
                             ("running", {"name": "panel", "seconds": -1000}),
                             ("running", {"name": "panel", "seconds": False})):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(packet.PacketError, "time"):
                path.write_text(json.dumps({**saved, field: value}))
                self.run_packet(good_results())
        self.assertEqual(self.ran, [])

    def test_lost_packet_clock_cannot_restart_a_stage_even_before_the_first_archive(self):
        results = good_results()
        root = self.out
        for relative in ("gpu0/report.json", "panel/run.json", "panel/rescore.json", "panel-gpu.json",
                         "split.unfinished-1/report.json"):
            with self.subTest(relative=relative):
                self.out = root / relative.replace("/", "-")
                path = self.out / relative
                path.parent.mkdir(parents=True)
                path.write_text("{}")
                with self.assertRaisesRegex(packet.PacketError, "packet.json"):
                    self.run_packet(results)
                self.assertEqual(self.ran, [])
                self.assertEqual(path.read_text(), "{}")
                self.assertFalse((self.out / "packet.json").exists())
                self.assertFalse((self.out / "packet-a.tar.gz").exists())

    def test_resume_preserves_the_archive_when_paid_evidence_has_changed(self):
        self.run_packet(good_results(), force_failure="speed")
        archive = self.out / "packet-a.tar.gz"
        checkpoint = self.out / "packet.json"
        original = archive.read_bytes(), checkpoint.read_bytes()
        self.ran.clear()
        for relative in ("gpu0/report.json", "panel/rescore.json", "packet.json"):
            path = self.out / relative
            saved = path.read_bytes()
            with self.subTest(relative=relative):
                path.unlink()
                with self.assertRaises(packet.PacketError):
                    self.run_packet(good_results())
                self.assertFalse(path.exists())
                path.write_bytes(saved)
                self.assertEqual(self.ran, [])
                self.assertEqual((archive.read_bytes(), checkpoint.read_bytes()), original)

    def test_rebuilding_an_archive_checks_exact_json_types_in_the_finished_reports(self):
        self.run_packet(good_results())
        path = self.out / "speed/report.json"
        report = json.loads(path.read_text())
        report["request"]["reply"]["thinking"] = 0
        path.write_text(json.dumps(report))
        archive = self.out / "packet-a.tar.gz"
        before = archive.read_bytes()
        self.ran.clear()
        with self.assertRaisesRegex(packet.PacketError, "report differs"):
            self.run_packet(good_results())
        self.assertEqual(self.ran, [])
        self.assertEqual(archive.read_bytes(), before)
        with self.assertRaisesRegex(packet.PacketError, "report differs"):
            packet.verify(packet.write_archive(self.out), COMMIT)

    def test_an_older_checkpoint_cannot_replace_the_archive_after_a_successful_retry(self):
        self.run_packet(good_results(), force_failure="speed")
        checkpoint = self.out / "packet.json"
        first = checkpoint.read_bytes()
        self.assertTrue(self.run_packet(good_results())["passed"])
        latest = checkpoint.read_bytes()
        archive = self.out / "packet-a.tar.gz"
        original = archive.read_bytes()

        checkpoint.write_bytes(first)
        self.ran.clear()
        with self.assertRaisesRegex(packet.PacketError, "archive"):
            self.run_packet(good_results())
        self.assertEqual(self.ran, [])
        self.assertEqual(checkpoint.read_bytes(), first)
        self.assertEqual(archive.read_bytes(), original)
        self.assertFalse((self.out / "speed.unfinished-1").exists())

        # The raw report still proves the clock is short without the archive.
        archive.unlink()
        with self.assertRaisesRegex(packet.PacketError, "speed time"):
            self.run_packet(good_results())
        self.assertEqual(self.ran, [])
        self.assertEqual(checkpoint.read_bytes(), first)
        self.assertFalse(archive.exists())
        self.assertFalse((self.out / "speed.unfinished-1").exists())

        checkpoint.write_bytes(latest)
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, [])
        self.assertTrue(packet.verify(archive, COMMIT)["passed"])

    def test_a_saved_pass_must_be_boolean_and_follow_from_the_stages(self):
        failed = self.run_packet(good_results(), force_failure="speed")
        checkpoint = self.out / "packet.json"
        archive = self.out / "packet-a.tar.gz"
        original = archive.read_bytes()
        self.ran.clear()
        for change in ({"passed": True}, {"passed": 1}, {"passed": "false"},
                       {"passed": 0}, {"rehearsal": 0}, {"rehearsal": True}):
            with self.subTest(change=change):
                checkpoint.write_text(json.dumps({**failed, **change}))
                with self.assertRaises(packet.PacketError):
                    self.run_packet(good_results())
                self.assertEqual(self.ran, [])
                self.assertEqual(archive.read_bytes(), original)

        checkpoint.write_text(json.dumps(failed))
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, ["speed"])

    def test_verification_rejects_wrong_flag_types_and_malformed_packet_data(self):
        done = self.run_packet(good_results())
        for data in (json.dumps({**done, "passed": 1}), json.dumps({**done, "rehearsal": 0}),
                     json.dumps({**done, "failed_stage": "speed"}), "[]", "{", "{}"):
            with self.subTest(data=data[:30]):
                (self.out / "packet.json").write_text(data)
                with self.assertRaises(packet.PacketError):
                    packet.verify(packet.write_archive(self.out))
        with self.assertRaises(packet.PacketError):
            packet.verify(self.edited(lambda files: files.update({"packet-a/SHA256SUMS": b"bad row"})))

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

    def test_reduced_retry_space_requires_the_pinned_files_and_both_tools(self):
        state = self.run_packet(good_results(), force_failure="speed")
        self.assertTrue(state["files_ready"])
        root = self.out.parent
        runtime = packet.RUNTIMES["cuda"]
        (root / "runtime").mkdir()
        release = {"runtime_id": runtime, "archive": {"size_bytes": 4}}
        (root / "runtime/llama_cpp_native_releases.json").write_text(json.dumps({"runtimes": [release]}))
        folder = self.out / "assets"
        folder.mkdir(exist_ok=True)  # The download counter can precede either file.
        archive, model = folder / (runtime + ".tar.gz"), folder / packet.MODEL["file"]
        checkpoint = self.out / "packet.json"

        def refused():
            ready = packet.start_packet(self.out, "cuda", COMMIT)["files_ready"]
            return packet.disk_problem(self.out, ready) is not None

        with mock.patch.object(packet, "ROOT", root), mock.patch.dict(packet.MODEL, size_bytes=3), \
                mock.patch.object(lane, "default_cache", return_value=root / "cache"), \
                mock.patch.object(packet.shutil, "disk_usage", return_value=mock.Mock(free=3.5e9)), \
                mock.patch.object(lane, "verify_prepared") as verify:
            self.assertTrue(refused(), "missing downloads")
            model.write_bytes(b"abc")
            archive.write_bytes(b"ab")
            self.assertTrue(refused(), "truncated runtime")
            archive.write_bytes(b"abcd")
            verify.side_effect = [None, lane.HarnessError("missing tool")]
            self.assertTrue(refused(), "missing second tool")
            verify.side_effect = None
            self.assertFalse(refused(), "everything is still present")
            for value in ("false", 1, False):
                checkpoint.write_text(json.dumps({**state, "files_ready": value}))
                self.assertTrue(refused(), "only true enables the reduced space threshold")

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
        # The direct panel call left a GPU record without a packet checkpoint.
        with self.assertRaisesRegex(packet.PacketError, "packet.json is missing"):
            packet.start_packet(self.out, "cuda", COMMIT)
        fresh = self.out.with_name("stages")
        fresh.mkdir()
        results = good_results()
        with mock.patch.object(packet, "short_check", side_effect=lambda output, found, acc, name, devices: asked.append((name, devices)) or results[name]), \
                mock.patch.object(packet, "stage_problem", return_value=None), mock.patch.object(packet, "panel", return_value=results["panel"]), \
                mock.patch.object(packet, "inventory", return_value=results["inventory"]), mock.patch.object(packet, "inventory_problem", return_value=None), \
                mock.patch.object(packet, "disk_problem", return_value=None), mock.patch.object(packet, "assets", return_value=found), contextlib.redirect_stdout(io.StringIO()):
            packet.run_stages(fresh, "cuda", packet.start_packet(fresh, "cuda", COMMIT), None)
        self.assertEqual(asked[5:], [("gpu0", "0"), ("gpu1", "1"), ("split", "0,1"), ("speed", "0")])

    def test_retry_checks_room_for_both_missing_pins_before_spending_again(self):
        runtime, model = b"x" * 8, b"y" * 11
        folder = self.out / "assets"
        folder.mkdir(parents=True)
        archive = folder / (packet.RUNTIMES["cuda"] + ".tar.gz")
        cached = folder / packet.MODEL["file"]
        counter = folder / "download-bytes.json"

        def pin(data):
            return {"url": "https://example.invalid/file", "size_bytes": len(data),
                    "sha256": packet.hashlib.sha256(data).hexdigest()}

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(packet.LIMITS, download_bytes=25))
            stack.enter_context(mock.patch.object(packet, "_runtime_archive", return_value=pin(runtime)))
            stack.enter_context(mock.patch.dict(packet.MODEL, **pin(model)))
            stack.enter_context(mock.patch.object(packet, "unpack_server", return_value=archive))
            prepare = stack.enter_context(mock.patch.object(lane, "prepare"))
            fetch = stack.enter_context(mock.patch.object(packet.urllib.request, "urlopen",
                                                         side_effect=[io.BytesIO(b"z" * 8), io.BytesIO(runtime)]))
            with self.assertRaisesRegex(packet.PacketError, "pinned file"):
                packet.assets(self.out, "cuda")
            # 17 bytes remain. The runtime alone would fit, but both need 19.
            for existing in (None, b"z" * len(model)):
                if existing is not None:
                    cached.write_bytes(existing)
                with self.assertRaisesRegex(packet.PacketError, "budget"):
                    packet.assets(self.out, "cuda")
                self.assertEqual(fetch.call_count, 1)
                prepare.assert_not_called()
                self.assertEqual(archive.with_suffix(".partial").read_bytes(), b"z" * 8)
                self.assertEqual(json.loads(counter.read_text()), 8)

            cached.write_bytes(model)
            packet.assets(self.out, "cuda")
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(json.loads(counter.read_text()), 16)
            self.assertEqual(archive.read_bytes(), runtime)
            self.assertEqual(cached.read_bytes(), model)

    def test_asset_retries_share_the_pinned_byte_budget_and_keep_cache_hits(self):
        archive, model = b"x" * 8, b"y" * 11

        def pin(data):
            return {"url": "https://example.invalid/file", "size_bytes": len(data),
                    "sha256": packet.hashlib.sha256(data).hexdigest()}

        for truncated in (6, 10):
            with self.subTest(truncated=truncated), contextlib.ExitStack() as stack:
                work = self.out / str(truncated)
                runtime = work / "assets" / (packet.RUNTIMES["cuda"] + ".tar.gz")
                stack.enter_context(mock.patch.dict(packet.LIMITS, download_bytes=25))
                stack.enter_context(mock.patch.object(packet, "_runtime_archive", return_value=pin(archive)))
                stack.enter_context(mock.patch.dict(packet.MODEL, **pin(model)))
                stack.enter_context(mock.patch.object(packet, "unpack_server", return_value=runtime))
                stack.enter_context(mock.patch.object(lane, "prepare"))
                streams = [io.BytesIO(data) for data in (archive, model[:truncated], model)]
                fetch = stack.enter_context(mock.patch.object(packet.urllib.request, "urlopen", side_effect=streams))
                with self.assertRaisesRegex(packet.PacketError, "pinned file"):
                    packet.assets(work, "cuda")
                counter = runtime.parent / "download-bytes.json"
                self.assertEqual(json.loads(counter.read_text()), 8 + truncated)
                if truncated == 10:
                    with self.assertRaisesRegex(packet.PacketError, "budget"):
                        packet.assets(work, "cuda")
                    self.assertEqual(fetch.call_count, 2)
                    self.assertEqual((runtime.parent / packet.MODEL["file"]).with_suffix(".partial").read_bytes(), model[:10])
                else:
                    packet.assets(work, "cuda")
                    packet.assets(work, "cuda")
                    self.assertEqual(fetch.call_count, 3)
                    self.assertEqual(json.loads(counter.read_text()), 25)
                self.assertEqual(runtime.read_bytes(), archive)

    def test_asset_reservation_survives_an_interrupted_read_and_invalid_receipts(self):
        folder = self.out / "assets"
        folder.mkdir(parents=True)
        counter = folder / "download-bytes.json"

        def fetch():
            packet.download("https://example.invalid/file", folder / "model", "0" * 64, 7, packet.time.monotonic() + 5)

        with mock.patch.dict(packet.LIMITS, download_bytes=10), mock.patch.object(packet.urllib.request, "urlopen") as url:
            response = url.return_value.__enter__.return_value
            response.read.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                fetch()
            self.assertGreaterEqual(json.loads(counter.read_text()), 7)
            for data in (counter.read_text(), "false", "-1", "11", "1.0", "{"):
                with self.subTest(data=data):
                    counter.write_text(data)
                    with self.assertRaises(packet.PacketError):
                        fetch()
            self.assertEqual(url.call_count, 1)

    def test_completed_archive_cannot_lose_the_final_asset_total(self):
        counter = self.out / "assets" / "download-bytes.json"
        counter.parent.mkdir(parents=True)
        counter.write_text("12")
        done = self.run_packet(good_results())
        checkpoint, archive = self.out / "packet.json", self.out / "packet-a.tar.gz"
        original = checkpoint.read_bytes(), archive.read_bytes()
        self.ran.clear()
        for count in (0, 11, None):
            with self.subTest(count=count):
                edited = dict(done, asset_bytes=count)
                if count is None:
                    del edited["asset_bytes"]
                checkpoint.write_text(json.dumps(edited))
                with self.assertRaisesRegex(packet.PacketError, "counter"):
                    self.run_packet(good_results())
                self.assertEqual(archive.read_bytes(), original[1])
                self.assertEqual(json.loads(checkpoint.read_text()), edited)
                self.assertEqual(self.ran, [])
        checkpoint.write_bytes(original[0])
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, [])

    def test_checkpoint_and_archive_keep_a_floor_on_asset_receipts(self):
        counter = self.out / "assets" / "download-bytes.json"
        counter.parent.mkdir(parents=True)
        counter.write_text("12")
        saved = self.run_packet(good_results(), force_failure="speed")
        self.assertEqual(saved["asset_bytes"], 12)
        self.ran.clear()
        archive = self.out / "packet-a.tar.gz"
        original = archive.read_bytes()
        for previous in ("11", None):
            if previous is None:
                counter.unlink()
            else:
                counter.write_text(previous)
            with self.assertRaisesRegex(packet.PacketError, "counter"):
                self.run_packet(good_results())
            self.assertEqual(self.ran, [])
            self.assertEqual(archive.read_bytes(), original)
        # Lowering both local values still cannot erase the archive's floor.
        checkpoint = self.out / "packet.json"
        checkpoint.write_text(json.dumps({**saved, "asset_bytes": 0}))
        counter.write_text("0")
        with self.assertRaisesRegex(packet.PacketError, "counter"):
            self.run_packet(good_results())
        self.assertEqual(archive.read_bytes(), original)
        counter.write_text("12")
        self.assertTrue(self.run_packet(good_results())["passed"])
        current = json.loads(checkpoint.read_bytes())
        for count in (False, -1, packet.LIMITS["download_bytes"] + 1):
            checkpoint.write_text(json.dumps({**current, "asset_bytes": count}))
            with self.assertRaisesRegex(packet.PacketError, "counter"):
                packet.verify(packet.write_archive(self.out))

    def test_old_packet_without_a_counter_can_verify_and_reuse_files_but_cannot_fetch(self):
        self.run_packet(good_results())
        checkpoint = self.out / "packet.json"
        saved = json.loads(checkpoint.read_bytes())
        del saved["asset_bytes"]
        checkpoint.write_text(json.dumps(saved))
        self.assertTrue(packet.verify(packet.write_archive(self.out))["passed"])
        folder = self.out / "assets"
        (folder / "download-bytes.json").unlink()
        target = folder / "model"
        target.write_bytes(b"ok")
        with mock.patch.object(packet.urllib.request, "urlopen") as url:
            packet.download("mock", target, packet.hashlib.sha256(b"ok").hexdigest(), 2, packet.time.monotonic() + 5)
            with self.assertRaisesRegex(packet.PacketError, "counter"):
                packet.download("mock", target, "0" * 64, 2, packet.time.monotonic() + 5)
            url.assert_not_called()
        self.assertTrue(self.run_packet(good_results())["passed"])

    def test_a_wrong_download_is_refused(self):
        source = self.out.parent / "source"
        source.write_bytes(b"changed")
        with mock.patch.object(packet.urllib.request, "urlopen", side_effect=lambda *_a, **_k: source.open("rb")), self.assertRaises(packet.PacketError):
            packet.download("https://example.invalid/x", self.out.parent / "target", "0" * 64, 7, packet.time.monotonic() + 5)
        self.assertFalse((self.out.parent / "target").exists())

    def test_a_failed_report_with_an_invalid_duration_still_has_its_parent_charge(self):
        results = good_results()
        results["speed"]["report"]["wall_seconds"] = None
        failed = self.run_packet(results)
        self.assertEqual(failed["failed_stage"], "speed")
        self.ran.clear()
        done = self.run_packet(good_results())
        self.assertEqual(self.ran, ["speed"])
        self.assertEqual(done["active_seconds"], failed["active_seconds"] + done["stages"]["speed"]["seconds"])
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])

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
            self.assertIs(result["regrade_only"], True)
            self.assertEqual((asked.called, result["gpu_memory_added_mb"], result["regrade"]), (False, {"0": 1500}, good["regrade"]))
            for state, resume in (("incomplete", True), ("complete", False)):  # complete, but its GPU use was never saved
                (self.out / "panel-gpu.json").unlink(missing_ok=True)
                folder.mkdir(exist_ok=True)
                (folder / "run.json").write_text(json.dumps({"state": state}))
                with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(packet, "command_output", return_value=""):
                    fresh = packet.panel(self.out, found, "cuda")
                self.assertNotIn("regrade_only", fresh)
                self.assertEqual(asked.call_args.kwargs["resume"], resume)

    def test_a_report_the_lane_really_wrote_meets_the_contract(self):
        """Not a fixture made from the field list: only the lane's own code can show that the two have drifted apart (WD-032)."""
        pinned, work = lane.load_panel("ifbench-30-v1"), self.out
        work.mkdir()
        python, request = work / "home/venv/bin/python", make_request(work, build="b13368-7b923e60")
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_HARNESS % own_python.LINE)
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
