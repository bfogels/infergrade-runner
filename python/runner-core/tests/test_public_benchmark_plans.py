"""Offline plan tests. Structural fixtures only, no model, harness process or upstream data."""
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
