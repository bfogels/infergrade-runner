"""Managed experimental jobs respect the paired machine's physical GPU choice."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import json
import subprocess
import sys
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infergrade import cuda_device_policy as policy, experimental_jobs as jobs
from infergrade.native_cuda_devices import Device
from test_experimental_jobs import FakeHub, PANEL_JOB, SPEED_JOB

A, B = ("GPU-" + char * 8 + "-" + (char * 4 + "-") * 3 + char * 12 for char in "ab")
CARDS = (Device(A, 1, "01", "RTX 4090", 24576), Device(B, 0, "02", "RTX 4090", 24576))
MASK, ORDER = "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"


class WorkerGpuTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.dict(os.environ, INFERGRADE_CONFIG_DIR=str(self.root / "config")))
        os.environ.pop(MASK, None)
        os.environ[ORDER] = "FASTEST_FIRST"
        self.inventory = stack.enter_context(patch.object(policy, "inventory", return_value=CARDS))
        stack.enter_context(patch.object(jobs, "ready_now", return_value=(["small-q4"], None)))
        self.setups = {"small-q4": {"model": {"label": "sample"}, "server": {"mode": "managed"}}}

    def once(self, job, key="one"):
        hub = FakeHub(job)
        queue = jobs.Queue("http://127.0.0.1:1")
        queue.call = hub.call
        def run(*args, **kwargs):
            env = jobs.lane._base_env({})
            probe = "import json,os; print(json.dumps([os.getenv('CUDA_VISIBLE_DEVICES'),os.getenv('CUDA_DEVICE_ORDER')]))"
            self.seen = tuple(json.loads(subprocess.check_output([sys.executable, "-I", "-c", probe], env=env)))
            self.assertNotIn("GPU-", str(jobs.perf.hardware()["visible_gpus"]))
            return {"state": "complete", "stopped_by": None, "attempts": [{"outcome": "finished"}]}
        with patch.object(jobs.lane, "run", run), patch.object(jobs.perf, "run", run):
            result = jobs.work_once(queue, self.setups, self.root / key, self.root / "cache", lambda _: None)
        self.assertEqual(result["status"], "completed")
        self.assertNotIn(A, json.dumps(hub.offer))
        self.assertNotIn(B, json.dumps(hub.offer))

    def test_selection_order_reloaded_and_scope_restored(self):
        for i, cards in enumerate(([B], [A, B], [B, A], [])):
            policy.set_policy(cards)
            self.once((PANEL_JOB, SPEED_JOB)[i % 2], str(i))
            self.assertEqual(self.seen, (",".join(cards), "PCI_BUS_ID") if cards else (None, "FASTEST_FIRST"))
            self.assertNotIn(MASK, os.environ)
            self.assertEqual(os.environ[ORDER], "FASTEST_FIRST")

    def test_missing_and_replaced_cards_refused_before_claim(self):
        policy.set_policy([A, B])
        for found in (CARDS[:1], (CARDS[0], Device(B, 0, "02", "Other", 24576))):
            self.inventory.return_value = found
            with patch.object(jobs.Queue, "claim") as claim, self.assertRaisesRegex(jobs.JobError, "GPU"):
                jobs.work_once(jobs.Queue("http://127.0.0.1:1"), self.setups, self.root, self.root, print)
            claim.assert_not_called()

    def test_explicit_mask_including_empty_is_preserved(self):
        policy.set_policy([A])
        for i, visible in enumerate(["", "0"]):
            os.environ[MASK] = visible
            self.once(PANEL_JOB, str(i))
            self.assertEqual(self.seen, (visible, "FASTEST_FIRST"))

    def test_attached_endpoint_is_not_placed_by_worker(self):
        policy.set_policy([A])
        self.setups["small-q4"]["server"]["mode"] = "attach"
        self.once(SPEED_JOB)
        self.assertEqual(self.seen, (None, "FASTEST_FIRST"))

    def test_change_during_claim_refuses_launch(self):
        policy.set_policy([A])
        hub = FakeHub(PANEL_JOB)
        queue = jobs.Queue("http://127.0.0.1:1")

        def call(path, payload):
            if path == "/claim":
                policy.set_policy([B])
            return hub.call(path, payload)

        queue.call = call
        with patch.object(jobs.lane, "run") as run:
            result = jobs.work_once(queue, self.setups, self.root, self.root, lambda _: None)
        self.assertEqual(result["status"], "failed")
        self.assertIn("GPU selection changed", result["reason"])
        run.assert_not_called()

    def test_changed_mask_cannot_resume_interrupted_panel(self):
        policy.set_policy([A])
        hub = FakeHub(PANEL_JOB)
        queue = jobs.Queue("http://127.0.0.1:1")
        queue.call = hub.call
        with patch.object(jobs.lane, "run", side_effect=InterruptedError) as run:
            for card, expected in ((A, "interrupted"), (B, "failed")):
                policy.set_policy([card])
                result = jobs.work_once(queue, self.setups, self.root, self.root, lambda _: None)
                self.assertEqual(result["status"], expected)
                self.assertNotIn(MASK, os.environ)
            self.assertEqual(run.call_count, 1)
        self.assertNotIn(A, (self.root / "job-00000001/devices.json").read_text())

    def test_legacy_partial_panel_has_no_trusted_selection(self):
        folder = self.root / "job-00000001/run-1"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({"state": "incomplete"}))
        queue = jobs.Queue("http://127.0.0.1:1")
        queue.call = FakeHub(PANEL_JOB).call
        with patch.object(jobs.lane, "run", side_effect=InterruptedError) as run:
            result = jobs.work_once(queue, self.setups, self.root, self.root, lambda _: None)
        self.assertEqual(result["status"], "failed")
        run.assert_not_called()
