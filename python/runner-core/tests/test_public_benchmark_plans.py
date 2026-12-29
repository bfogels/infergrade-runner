"""Offline plan tests. Structural fixtures only, no model, harness process or upstream data."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infergrade import experimental_jobs as jobs, public_benchmark_plans as plans, public_harness as lane


class Plans(unittest.TestCase):
    def test_cli_and_worker_boundary(self):
        parser = argparse.ArgumentParser()
        lane.add_arguments(parser)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(lane, "run", side_effect=AssertionError):
            self.assertEqual(lane.command(parser.parse_args(["plan", "--panel", plans.IFBENCH])), 0)
        plan = json.loads(out.getvalue())
        self.assertEqual(plan, plans.plan(plans.IFBENCH))
        self.assertEqual(plan["status"], "plan_only")
        self.assertFalse(plan["dataset_checked"] or plan["setup_files_checked"])
        self.assertEqual(plan["items"], 300)
        self.assertEqual(plan["job"]["limits"], dict(wall_seconds=14400, request_timeout_seconds=1200,
                                                     output_tokens_per_item=32768, total_output_tokens=9830400))
        self.assertEqual(plan["context_tokens"], 49152)
        cfg = plan["generation_config"]
        self.assertEqual((cfg["max_tokens"], cfg["timeout"], cfg["temperature"], cfg["seed"]), (32768, 1200, 1, 1))
        extra = cfg["extra_body"]
        self.assertIs(extra["chat_template_kwargs"]["enable_thinking"], True)
        self.assertEqual((extra["top_p"], extra["top_k"]), (0.95, 0))
        with self.assertRaisesRegex(jobs.JobError, "paired_v1"):
            jobs.validate_job(plan["job"])
        with self.assertRaisesRegex(lane.HarnessError, "unknown panel"):
            lane.load_panel(plans.IFBENCH)
        with self.assertRaises(lane.HarnessError):
            plans.plan("other")

    def test_setup_resolution_and_private_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary, file, setup = folder / "binary", folder / "model", folder / "setups"
            binary.write_bytes(b"binary")
            file.write_bytes(b"fixture")
            digest = lane._sha256_file(file)
            model = dict(label=plans.SPARK, path=str(file), sha256=digest)
            server = dict(mode="managed", binary=str(binary), binary_sha256=lane._sha256_file(binary),
                          context_tokens=49152, gpu_layers=99)
            setup.write_text(json.dumps({"setups": {plans.SPARK: dict(model=model, server=server)}}))
            with self.assertRaisesRegex(lane.HarnessError, "pinned Spark"):
                plans.plan(plans.IFBENCH, setups=setup)
            with patch.object(plans, "MODEL_SHA", digest):
                plan = plans.plan(plans.IFBENCH, setups=setup)
                self.assertTrue(plan["setup_files_checked"])
                self.assertNotIn(tmp, json.dumps(plan))
                binary.write_bytes(b"changed")
                with self.assertRaisesRegex(lane.HarnessError, "server binary"):
                    plans.plan(plans.IFBENCH, setups=setup)
                server["context_tokens"] = 4096
                setup.write_text(json.dumps({"setups": {plans.SPARK: dict(model=model, server=server)}}))
                with self.assertRaisesRegex(lane.HarnessError, "49152"):
                    plans.plan(plans.IFBENCH, setups=setup)

    def test_membership_order_and_drift(self):
        short = lane.load_panel("ifbench-30-v1")
        rows = [{"key": str(i), "prompt": str(i)} for i in reversed(range(300))]
        chosen = [dict(key=k, prompt=k) for k in short["item_ids"]]
        short["rows_sha256"] = hashlib.sha256("".join(map(lane._canonical_row, chosen)).encode()).hexdigest()

        def fixture():
            raw = "".join(map(lane._canonical_row, rows)).encode()
            return raw, dict(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

        raw, pin = fixture()
        panel = plans._full_panel(short, raw, pin)
        self.assertEqual(panel["item_ids"], [row["key"] for row in rows])
        with self.assertRaisesRegex(lane.HarnessError, "pin"):
            plans._full_panel(short, raw[::-1], pin)
        rows[0]["prompt"] = rows[1]["prompt"]
        with self.assertRaisesRegex(lane.HarnessError, "ambiguous"):
            plans._full_panel(short, *fixture())
        rows[0]["prompt"] = "299"
        rows[-4]["prompt"] = "changed"
        with self.assertRaisesRegex(lane.HarnessError, "pinned rows"):
            plans._full_panel(short, *fixture())

    def test_empty_cache_does_not_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(lane.HarnessError, "no prepared"):
                plans.plan(plans.IFBENCH, cache=Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_native_staging_and_both_regrade_inputs(self):
        # Structural rows and native files only. Neither upstream scorer is installed or called.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary, model, setups = root / "binary", root / "model", root / "setups"
            binary.write_bytes(b"binary")
            model.write_bytes(b"model")
            label = plans.SPARK
            setup = dict(model=dict(label=label, path=str(model), sha256=lane._sha256_file(model)),
                         server=dict(mode="managed", binary=str(binary), binary_sha256=lane._sha256_file(binary),
                                     context_tokens=49152, gpu_layers=99))
            setups.write_text(json.dumps({"setups": {label: setup}}))
            short, pins = lane.load_panel("ifbench-30-v1"), lane.load_pins()
            # Shaped like a real IFBench row: one set of values for each rule. A key without values is refused before a regrade.
            rows = [dict(key=str(i), prompt=str(i), instruction_id_list=["rule"], kwargs=[{}]) for i in range(300)]
            short["rows_sha256"] = hashlib.sha256("".join(lane._canonical_row(rows[int(k)])
                                                         for k in short["item_ids"]).encode()).hexdigest()
            raw = "".join(map(lane._canonical_row, reversed(rows))).encode()
            pin = pins["scorers"]["ifbench"]["files"][short["dataset"]["file"]]
            pin.update(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            home = lane.harness_home(lane.harness_pins(pins, "evalscope"), root)
            source = home / "scorers/ifbench" / short["dataset"]["file"]
            source.parent.mkdir(parents=True)
            source.write_bytes(raw)
            with patch.object(plans, "MODEL_SHA", setup["model"]["sha256"]), \
                    patch.object(lane, "IFBENCH_DATA_SHA", pin["sha256"]), \
                    patch.object(lane, "load_pins", return_value=pins), patch.object(lane, "load_panel", return_value=short):
                request = plans.build_request(plans.IFBENCH, setups)
                checked, panel, ordered = plans.materialize_panel(plans.IFBENCH, root)
                self.assertEqual(checked, home)
                self.assertEqual(ordered, rows[::-1])
                preview = plans.plan(plans.IFBENCH, setups=setups, cache=root)
                identity = lane._identity(request, panel, {}, 12345)
                self.assertEqual(identity["panel_sha256"], preview["panel_sha256"])
                cmd = lane.server_command(request, 12345)
                self.assertEqual([cmd[cmd.index(flag) + 1] for flag in ("-np", "-c", "-ngl")], ["1", "49152", "99"])
                with self.assertRaisesRegex(lane.HarnessError, "plan only"):
                    lane.run(request, root / "out", root)
                self.assertFalse((root / "out").exists())
                dataset, private, scratch = root / "dataset", root / "private", root / "scratch"
                dataset.mkdir()
                scratch.mkdir()
                lane._write_rows(dataset, ordered)
                self.assertEqual((dataset / "default_train.jsonl").read_bytes(), raw)
                cmd = lane.harness_command(home, request, panel, "http://127.0.0.1:9/v1", dataset, private / "harness")
                self.assertEqual(json.loads(cmd[cmd.index("--generation-config") + 1]), preview["generation_config"])
                metrics = lane.METRICS["ifbench"]
                values = dict.fromkeys(metrics, 0.0)
                predictions, reviews = [], []
                for i, row in enumerate(ordered):
                    answer = dict(role="assistant", content=str(i))
                    common = dict(index=i, messages=[dict(role="user", content=row["prompt"]), answer])
                    output = dict(usage=dict(input_tokens=7, output_tokens=2), time=0.1,
                                  choices=[dict(stop_reason="stop", message=answer)])
                    predictions.append(dict(common, metadata=row, model_output=output))
                    reviews.append(dict(common, sample_score=dict(sample_metadata=row, score=dict(status="success", value=values))))
                for kind, records in (("predictions", predictions), ("reviews", reviews)):
                    file = private / "harness" / kind / label / "ifbench_default.jsonl"
                    file.parent.mkdir(parents=True)
                    file.write_text("".join(map(lane._canonical_row, records)))

                def offline(command, env, folder, failure):
                    if "--rerun-review" in command:
                        self.assertEqual((folder / "dataset/default_train.jsonl").read_bytes(), raw)
                        return
                    self.assertEqual((folder / "input.jsonl").read_bytes(), raw)
                    self.assertEqual(lane._jsonl(folder / "replies.jsonl"),
                                     [dict(prompt=r["prompt"], response=str(i)) for i, r in enumerate(ordered)])
                    (folder / "official").mkdir()
                    for name in ("strict", "loose"):
                        path = folder / "official" / ("replies-eval_results_%s.jsonl" % name)
                        path.write_text("".join(lane._canonical_row(dict(
                            prompt=r["prompt"], response=str(i), instruction_id_list=["rule"],
                            follow_instruction_list=[False], follow_all_instructions=False))
                            for i, r in enumerate(ordered)))

                with patch.object(lane, "_offline", side_effect=offline), patch.object(lane, "_closed_base", return_value="http://127.0.0.1:9/v1"):
                    self.assertEqual(lane._regrade_evalscope(home, private, scratch, panel, label, identity), [values] * 300)
                    self.assertEqual(lane._authors_grades(home, private, scratch, panel, label), dict.fromkeys(metrics, [0.] * 300))
                    source.write_bytes("".join(map(lane._canonical_row, rows)).encode())
                    with self.assertRaisesRegex(lane.HarnessError, "pin"):
                        lane._authors_grades(home, private, scratch, panel, label)
                    with self.assertRaisesRegex(lane.HarnessError, "pin"):
                        lane._regrade_evalscope(home, private, scratch, panel, label, identity)


class PacketBinding(unittest.TestCase):
    """Exercise the real archive writer, verifier and request binder with synthetic files."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.binary = self.root / "llama-server"
        self.binary.write_bytes(b"fixture, not an executable program")
        self.binary.chmod(0o700)
        self.library = self.root / "libggml.so.1"
        self.library.write_bytes(b"adjacent library")
        model = self.root / "model"
        model.write_bytes(b"model")
        self.setups = self.root / "setups"
        self.setup = dict(model=dict(label=plans.SPARK, path=str(model), sha256=lane._sha256_file(model)),
                          server=dict(mode="managed", binary=str(self.binary), binary_sha256=lane._sha256_file(self.binary),
                                      context_tokens=49152, gpu_layers=99))
        self.save()
        pin = patch.object(plans, "MODEL_SHA", self.setup["model"]["sha256"])
        pin.start()
        self.addCleanup(pin.stop)

    def save(self):
        self.setups.write_text(json.dumps({"setups": {plans.SPARK: self.setup}}))

    def archive(self, mode="cuda", commit="36c9adb809bf2ddc47c5ce84fdbf1563986ebe27", historical=True):
        import test_server_packet_a as fixture
        case = fixture.PacketTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        # Reconstruct the earlier producer's source hashes only while generating the fixture.
        blobs = {
            "public_harness.py": "405fabf77380d9d152e6140c6745f6dc3bcb20e98c0d1d8cc3ab01467ae7eae9",
            "public_harness_inspect.py": "caf918a93febb0a214e9f97d2bed39dc98cc0ee0fd9d3a7fb83a5868e8c188f6",
            "endpoint_performance.py": "9a2e6df6f1ae8d75ab04b6acdd19e0971f25470d99c845c04a60884c70d984f1",
            "card_readings.py": "0bc907453daf6a7624e4b80218d9644df515ca6994400a12c1c6e80676c4a21c",
        }
        original = lane._sha256_file
        libraries = lane._libraries_digest(self.binary)

        def source(path):
            return blobs[path.name] if historical and path.name in blobs else original(path)

        with patch.object(fixture, "SERVER", original(self.binary)), patch.object(lane, "_sha256_file", source), \
                patch.object(lane, "_libraries_digest", return_value=libraries):
            results = fixture.good_results(mode)
            server = results["panel"]["report"]["identity"]["server"]
            server["beside_binary_sha256"] = libraries
            results["panel"] = fixture.panel_result(mode, identity={"server": server})
            self.assertTrue(case.run_packet(results, mode, commit=commit)["passed"])
        return case.out / "packet-a.tar.gz"

    def test_cli_packet_binding_is_read_only_and_plan_only(self):
        archive = self.archive()
        before = {f: f.read_bytes() for f in [archive, *self.root.iterdir()]}
        parser = argparse.ArgumentParser()
        lane.add_arguments(parser)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = lane.command(parser.parse_args(["plan", "--panel", plans.IFBENCH, "--setups", str(self.setups),
                                                     "--packet-a", str(archive)]))
        self.assertEqual(result, 0)
        self.assertNotIn(str(self.root), output.getvalue())
        self.assertNotIn(str(archive), output.getvalue())
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["status"], "plan_only")
        self.assertEqual(plan["packet_a"]["archive_sha256"], lane._sha256_file(archive))
        self.assertEqual(plan["packet_a"]["runtime_id"], "llama-cpp-b13368-glibc228-x86_64-cuda")
        self.assertEqual(plan["packet_a"]["beside_binary_sha256"], lane._libraries_digest(self.binary))
        self.assertEqual(before, {f: f.read_bytes() for f in [archive, *self.root.iterdir()]})
        with self.assertRaises(jobs.JobError):
            jobs.validate_job(plan["job"])
        request, _ = plans.bind_packet_a(plans.IFBENCH, self.setups, archive)
        with self.assertRaisesRegex(lane.HarnessError, "plan only"):
            lane.run(request, self.root / "out", self.root)

    def test_bad_or_wrong_packet(self):
        for change in (dict(mode="cpu"), dict(commit="e" * 40), dict(historical=False)):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, "could not verify"):
                plans.bind_packet_a(plans.IFBENCH, self.setups, self.archive(**change))
        damaged = self.root / "broken.tar.gz"
        damaged.write_bytes(b"broken")
        with self.assertRaisesRegex(lane.HarnessError, "could not verify"):
            plans.bind_packet_a(plans.IFBENCH, self.setups, damaged)
        with self.assertRaisesRegex(lane.HarnessError, "requires --setups"):
            plans.plan(plans.IFBENCH, packet_a=damaged)

    def test_mutable_operator_setup_cannot_override_packet(self):
        archive = self.archive()
        self.library.write_bytes(b"other")
        with self.assertRaisesRegex(lane.HarnessError, "libraries"):
            plans.bind_packet_a(plans.IFBENCH, self.setups, archive)
        self.library.unlink()
        with self.assertRaisesRegex(lane.HarnessError, "libraries"):
            plans.bind_packet_a(plans.IFBENCH, self.setups, archive)
        self.binary.write_bytes(b"other")
        self.setup["server"]["binary_sha256"] = lane._sha256_file(self.binary)
        self.save()
        with self.assertRaisesRegex(lane.HarnessError, "executable differs"):
            plans.bind_packet_a(plans.IFBENCH, self.setups, archive)

    def test_desktop_layout_binds_without_scripts(self):
        import shutil
        import subprocess
        import sys

        root = lane.runner_root()
        resources = self.root / "App with spaces" / "Resources"
        (resources / "schemas").mkdir(parents=True)
        src = resources / "runner-core/src"
        shutil.copytree(Path(plans.__file__).parent, src / "infergrade",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        config = root / "apps/desktop-runner/src-tauri/tauri.conf.json"
        for source, target in json.loads(config.read_text())["bundle"]["resources"].items():
            if target.startswith("runtime/public_harness/"):
                dest = resources / target
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(config.parent / source, dest)
        self.assertFalse((resources / "scripts").exists())
        probe = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from infergrade import public_benchmark_plans as plans
plans.MODEL_SHA = sys.argv[2]
_, receipt = plans.bind_packet_a(plans.IFBENCH, Path(sys.argv[3]), Path(sys.argv[4]))
print(receipt["archive_sha256"])
"""
        def run(archive):
            return subprocess.run([sys.executable, "-I", "-B", "-S", "-c", probe, str(src),
                                   plans.MODEL_SHA, str(self.setups), str(archive)],
                                  capture_output=True, text=True, env={}, cwd=resources, timeout=60)

        archive = self.archive()
        result = run(archive)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), lane._sha256_file(archive))
        self.assertIn("could not verify", run(self.archive(mode="cpu")).stderr)
        (src / "infergrade/packet_a_verifier.py").unlink()
        self.assertIn("requires the bundled Runner verifier", run(archive).stderr)
