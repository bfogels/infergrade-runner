"""quant-fidelity perplexity records are a separate metric, never attainment (not even 1.0).

Bundles come from the real capabilities.attach_quant_fidelity_capability_artifact writer with a synthetic
FidelityExecution (fidelity_writer_fixture); no model, corpus or perplexity tool runs.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fidelity_writer_fixture as fixture  # noqa: E402
from infergrade import capability_calibration as cal  # noqa: E402
from infergrade.benchmark_readiness import audit_benchmark_readiness  # noqa: E402

REASON = "separate_metric_perplexity"
STATES = {
    "measured 7": fixture.fidelity("measured", 7.0),
    "measured 1": fixture.fidelity("measured", 1.0),
    "skipped": fixture.fidelity("skipped", reasons=["fidelity_not_requested"]),
    "not_yet_measured": fixture.fidelity("not_yet_measured", reasons=["perplexity_unavailable"]),
    "quarantined": fixture.fidelity("not_comparable", reasons=["comparability_key_mismatch"]),
}


class PerplexitySeparateMetricTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def bundle(self, name, run, edit_summary=None, edit_artifact=None):
        bench = Path(fixture.write_bundle(str(self.root / name), run))
        for filename, edit in (("summary.json", edit_summary), ("capability_run.json", edit_artifact)):
            if edit:
                payload = json.loads((bench / filename).read_text())
                edit(payload)
                (bench / filename).write_text(json.dumps(payload))
        return bench

    def standalone(self, bench, name):
        target = self.root / name
        target.mkdir()
        shutil.copy(bench / "capability_run.json", target)
        return target

    def load(self, *paths):
        rejected, withheld = [], []
        observations = cal.extract_calibration_observations(
            cal.load_json_documents([str(p) for p in paths]),
            rejected_capability_runs=rejected, withheld_capability_runs=withheld)
        admitted = [o for o in observations if o.get("admission_status") not in ("rejected", "withheld")]
        return observations, admitted, rejected, withheld

    def assertSeparate(self, path):
        observations, admitted, rejected, withheld = self.load(path)
        self.assertEqual((admitted, rejected), ([], []))
        self.assertEqual([(w["withheld_reason"], w["benchmark_id"]) for w in withheld],
                         [(REASON, "perplexity_reference_v1")])
        self.assertTrue(all(o.get("score") is None for o in observations))
        return observations

    def test_writer_states_are_excluded_in_bundles_and_standalone(self):
        for label, run in STATES.items():
            with self.subTest(label):
                bench = self.bundle(label.replace(" ", "-"), run)
                observations = self.assertSeparate(bench)
                self.assertSeparate(self.standalone(bench, label.replace(" ", "-") + "-alone"))
                audit = cal.audit_capability_observations(observations, observations[0]["score_version"])
                self.assertEqual(audit["metrics"]["withheld_capability_run_reasons"], {REASON: 1})
                self.assertEqual(audit["metrics"]["observation_count"], 0)

    def test_readiness_counts_but_is_not_blocked(self):
        documents = cal.load_json_documents([str(self.bundle(k.replace(" ", "-"), v)) for k, v in STATES.items()])
        report = audit_benchmark_readiness(documents)
        self.assertEqual(report["rejected_capability_run_count"], 0)
        self.assertEqual(report["withheld_capability_run_reasons"], {REASON: len(STATES)})
        self.assertNotIn("capability_run_admission_rejected", json.dumps(report))

    def test_contradictory_siblings_get_no_exemption(self):
        cases = {
            "sibling benchmark id": (STATES["measured 1"], lambda s: s.update(benchmark_id="mmlu_pro_reference_v1")),
            "sibling value": (STATES["measured 7"], lambda s: s["primary_metric"].update(value=6.5)),
            "sibling value at 1": (STATES["measured 1"], lambda s: s["primary_metric"].update(value=0.9)),
            "sibling state": (STATES["skipped"], lambda s: s.update(state="failed")),
            "sibling status": (STATES["measured 7"], lambda s: s.update(status="skipped")),
            "sibling metrics": (STATES["measured 7"], lambda s: s["metrics"].update(perplexity=8.0)),
        }
        for label, (run, edit) in cases.items():
            with self.subTest(label):
                _, admitted, rejected, withheld = self.load(self.bundle(label.replace(" ", "-"), run, edit_summary=edit))
                self.assertEqual((admitted, withheld), ([], []))
                self.assertEqual(len(rejected), 1)

    def test_records_without_writer_identity_are_rejected_never_scored(self):
        def score_one(payload):  # internally inconsistent: score 1.0 but the measured metric says 7.0
            payload["summary"]["score"] = 1.0
            payload["tasks"][0]["score"] = 1.0
        cases = {
            "foreign run id": lambda a: a.update(capability_run_id="caprun_mmlu_0123456789"),
            "foreign policy": lambda a: a["protocol"].update(scoring_policy="mmlu_pro_v1"),
            "foreign surface": lambda a: a["evidence"].update(surface="local_assistant_capability"),
            "higher is better": lambda a: a["summary"].update(lower_is_better=False),
            "score 1 contradicts metric": score_one,
            "schema invalid": lambda a: a["tasks"][0].update(score="7"),
        }
        for label, edit in cases.items():
            with self.subTest(label):
                bench = self.bundle(label.replace(" ", "-"), STATES["measured 7"], edit_artifact=edit)
                for path in (bench, self.standalone(bench, label.replace(" ", "-") + "-alone")):
                    _, admitted, rejected, withheld = self.load(path)
                    self.assertEqual((admitted, withheld), ([], []))
                    self.assertEqual(len(rejected), 1)

    def test_identity_comes_from_the_record_not_the_path(self):
        bench = self.bundle("moved", STATES["measured 1"])
        moved = self.root / "elsewhere" / "artifacts" / "capability" / "mmlu_pro_reference_v1"
        moved.parent.mkdir(parents=True)
        shutil.copytree(bench, moved)
        self.assertSeparate(moved)
        stripped = self.bundle("stripped", STATES["measured 1"], edit_artifact=lambda a: a["protocol"].pop("task_version"))
        _, admitted, _, withheld = self.load(stripped)
        self.assertEqual(admitted, [])
        self.assertNotIn(REASON, [w["withheld_reason"] for w in withheld])


if __name__ == "__main__":
    unittest.main()
