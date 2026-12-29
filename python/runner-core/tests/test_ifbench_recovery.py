import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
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
        self.req = dict(definition["job"], server={"mode": "managed", "gpu_layers": 99}, model={"label": plans.SPARK}, sampler=definition["sampler"], seed=1)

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

    def inspect(self, status, *extra):
        parser = argparse.ArgumentParser()
        lane.add_arguments(parser)
        args = parser.parse_args(["recover-prefix", "--frozen", str(self.root), "--packet-a", "fixture",
                                  "--dataset", str(self.dataset), *extra])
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

    def extension(self, proposal):
        return recovery.continue_once(self.root, self.root.parent / "archive", self.dataset,
                                      self.root.parent / "setups", self.root.parent, self.root.parent, proposal)

    def test_extension_is_explicit_and_single_use(self):
        self.freeze()
        report = self.inspect(0)
        self.assertIsNone(recovery.proposal(report, 15))
        with self.assertRaises(cell.Refused):
            recovery.proposal(report, 0)
        request = recovery.proposal(report, 3600)
        self.assertEqual((request["first_unasked"], request["max_new_calls"]), (55, 246))
        self.assertEqual(request["generation_window_seconds"], 3600)
        preview = self.inspect(0, "--propose-extra-seconds", "3600")
        self.assertEqual(preview["proposal"], request)
        self.assertFalse(preview["proposal"]["authorized"])
        with self.assertRaisesRegex(cell.Refused, "no additional time"):
            self.extension(request)
        with self.assertRaisesRegex(cell.Refused, "stale"):
            self.extension(dict(request, previous_seconds=0))
        self.assertFalse((self.root.parent / self.plan["pilot_id"]).exists())
        launches = []

        def run(*args):
            folder, _, _, _, _, _, prior, _, deadline, entry = args
            launches.append(entry["reservation"]["carried"])
            self.assertEqual(deadline, 3600)
            self.assertTrue((prior / "wire/053.json").exists())
            synthetic(*args, end=55)
            self.assertEqual([p.name for p in (folder / "wire").iterdir()], ["054.json"])
            return "interrupted"

        before = cell.tree(self.root)
        self.allow_fixture(run)
        with patch.object(cell.time, "monotonic", side_effect=[0, 120]):
            result = self.extension(request)
        self.assertEqual((result["answered"], result["seconds_charged"], result["gpu_seconds_charged"]),
                         (55, 14475, 14475))
        self.assertIsNone(result["score"])
        with self.assertRaises(FileExistsError):
            self.extension(recovery.proposal(report, 7200))
        self.assertEqual(launches, [54])
        self.assertEqual(before, cell.tree(self.root))

    def allow_fixture(self, execute):
        self.enterContext(patch.object(recovery, "_authorize_extension", return_value=execute))
        self.enterContext(patch.object(plans, "bind_packet_a", return_value=(self.req, plans.packet_receipt(None))))
        self.enterContext(patch.object(plans, "materialize_panel", return_value=(self.root.parent, self.panel, ROWS)))
        self.enterContext(patch.object(lane, "verify_prepared", return_value=self.plan["harness"]))
        self.enterContext(patch.object(lane, "check_files"))

    def test_ambiguous_never_reserves(self):
        self.freeze(tail=True)
        self.assertIsNone(recovery.proposal(self.inspect(3), 3600))
        with patch.object(recovery, "_authorize_extension", side_effect=AssertionError):
            with self.assertRaisesRegex(cell.Refused, "no clean continuation"):
                self.extension({"requested_extra_seconds": 3600})

    def test_full_extension_regrades_all_answers(self):
        self.freeze()
        request = recovery.proposal(self.inspect(0), 3600)
        self.allow_fixture(synthetic)
        grades = [{m: float(i % 2) for m in cell.METRICS} for i in range(300)]
        with patch.object(lane, "_regrade_evalscope", return_value=grades) as replay, \
                patch.object(lane, "_authors_grades", return_value={m: [g[m] for g in grades] for m in cell.METRICS}):
            result = self.extension(request)
        replay.assert_called_once()
        self.assertEqual(result["answered"], 300)
        self.assertEqual(result["score"], dict.fromkeys(cell.METRICS, 150))
        folder = self.root.parent / self.plan["pilot_id"] / "attempts/try2/private/wire"
        self.assertEqual(sorted(p.name for p in folder.iterdir()), [f"{i:03}.json" for i in range(54, 300)])
