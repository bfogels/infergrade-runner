import argparse
import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infergrade import ifbench_recovery as recovery, ifbench_cell as cell
from test_ifbench_cell import ROWS, synthetic, exchange

lane, plans = cell.lane, cell.plans


class Frozen(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.root = home / "frozen"
        self.root.mkdir(mode=0o700)
        (self.root / ".lock").touch()
        self.dataset = home / "fixture.jsonl"
        raw = "".join(map(lane._canonical_row, ROWS)).encode()
        self.dataset.write_bytes(raw)
        short, spec, _ = plans._sources(plans.IFBENCH)
        short["rows_sha256"] = hashlib.sha256("".join(
            lane._canonical_row(ROWS[int(k)]) for k in short["item_ids"]).encode()).hexdigest()
        pin = dict(sha256=cell.sha(self.dataset), size_bytes=len(raw))
        self.panel = plans._full_panel(short, raw, pin)
        policy, code = {"synthetic": True}, ["test"]
        receipt = dict(archive_sha256="a"*64, commit="b"*40, binary_sha256="c"*64, beside_binary_sha256="d"*64)
        for obj, key, value in ((recovery, "POLICY", cell.digest(policy)), (recovery, "CODE", cell.digest(code)),
                                (lane, "IFBENCH_DATA_SHA", pin["sha256"])):
            self.enterContext(patch.object(obj, key, value))
        self.enterContext(patch.object(plans, "_sources", return_value=(short, spec, pin)))
        self.enterContext(patch.object(plans, "packet_receipt", return_value=receipt))
        self.plan = dict(policy=policy, code=code, pilot_id="0"*32, dataset_sha256=pin["sha256"],
                         packet_a=dict(archive="a"*64, commit="b"*40, binary="c"*64, libraries="d"*64),
                         panel=self.panel, pins_sha256=cell.digest(spec), harness=spec)
        cell.save(self.root / "plan.json", self.plan)
        definition = plans.plan(plans.IFBENCH)
        self.req = dict(definition["job"], model={"label": plans.SPARK}, sampler=definition["sampler"], seed=1)

    def freeze(self, tail=False):
        def adapter(*args):
            synthetic(*args, end=54)
            if tail:
                cell.save(args[0] / "wire/054.json", {"body": exchange(self.req, ROWS[54])[0]})
            return "deadline" if tail else "interrupted"

        base = self.root / "cell0"
        with patch.object(cell.time, "monotonic", side_effect=[0, 14355]):
            cell._attempt(adapter, base, 0, cell.digest(self.plan), [], 0, [], self.req, self.panel,
                          ROWS, self.root, None, None)
        cell.save(self.root / "ledger.json", [cell.sha(base / "checkpoint.json")])

    def inspect(self, status):
        parser = argparse.ArgumentParser()
        lane.add_arguments(parser)
        args = parser.parse_args(["recover-prefix", "--frozen", str(self.root), "--packet-a", "fixture",
                                  "--dataset", str(self.dataset)])
        before = cell.tree(self.root)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                patch.object(cell, "_attempt", side_effect=AssertionError), \
                patch.object(cell, "_regrade", side_effect=AssertionError):
            self.assertEqual(lane.command(args), status)
        self.assertEqual(cell.tree(self.root), before)
        self.assertNotIn("private-", out.getvalue())
        if status == 2:
            self.assertFalse(out.getvalue())
            return
        result = json.loads(out.getvalue())
        self.assertEqual((result["completed_prefix"], result["panel_size"]), (54, 300))
        self.assertEqual((result["seconds_charged"], result["original_seconds_left"]), (14355, 45))
        self.assertEqual(result["completed_output_tokens"], 162)
        self.assertEqual(result["remaining_draws"], None if status == 3 else 246)
        self.assertIsNone(result["score"])
        self.assertFalse(result["continuation_authorized"])
        self.assertEqual(result["additional_seconds"], 0)
        return result

    def test_clean_cutoff_and_changed_file(self):
        self.freeze()
        self.assertFalse(self.inspect(0)["ambiguous_draw"])
        (self.root / "cell0/try1/private/wire/000.json").write_text("{}")
        self.inspect(2)

    def test_ambiguous_timeout_and_unclosed_ledger(self):
        self.freeze(tail=True)
        self.assertTrue(self.inspect(3)["ambiguous_draw"])
        cell.save(self.root / "ledger.json", [None])
        self.inspect(2)

    def test_foreign_plan(self):
        self.freeze()
        cell.save(self.root / "plan.json", dict(self.plan, code=["different"]))
        self.inspect(2)
