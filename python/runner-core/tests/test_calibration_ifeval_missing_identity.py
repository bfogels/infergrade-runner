"""the native IFEval writer omits protocol.task_version; such runs are withheld, never scored or inferred.

Bundles come from the real capabilities._write_ifeval_capability_run_artifact with synthetic strict/loose
result files and a matching summary (ifeval_writer_fixture); no evaluator or model runs.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ifeval_writer_fixture as fixture  # noqa: E402
import calibration_bundle_fixture as evalplus  # noqa: E402
from infergrade import capability_calibration as cal  # noqa: E402

REASON = "missing_benchmark_identity"


class IFEvalMissingIdentityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def bundle(self, name, edit_summary=None, edit_artifact=None, **kwargs):
        bench = Path(fixture.write_bundle(str(self.root / name), **kwargs))
        for filename, edit in (("summary.json", edit_summary), ("capability_run.json", edit_artifact)):
            if edit:
                payload = json.loads((bench / filename).read_text())
                edit(payload)
                (bench / filename).write_text(json.dumps(payload))
        return bench

    def load(self, *paths):
        rejected, withheld = [], []
        observations = cal.extract_calibration_observations(
            cal.load_json_documents([str(p) for p in paths]),
            rejected_capability_runs=rejected, withheld_capability_runs=withheld)
        admitted = [o for o in observations if o.get("admission_status") == "current_verified"]
        return observations, admitted, rejected, withheld

    def assertWithheldOnly(self, bench):
        observations, admitted, rejected, withheld = self.load(bench)
        self.assertNotIn("task_version", json.loads((bench / "capability_run.json").read_text())["protocol"])
        self.assertEqual((admitted, rejected), ([], []))
        self.assertEqual([(w["withheld_reason"], w["benchmark_id"], w["score_version"]) for w in withheld],
                         [(REASON, None, None)])
        self.assertTrue(all(o.get("score") is None for o in observations))
        return observations

    def assertNoExemption(self, bench):
        _, admitted, rejected, withheld = self.load(bench)
        self.assertEqual((admitted, withheld), ([], []))
        self.assertEqual(len(rejected), 1)
        return rejected[0]["admission_errors"]

    def test_valid_writer_shapes_are_withheld_and_counted(self):
        for label, kwargs in {"scored": {}, "partial generation": {"generation_failures": 2},
                              "quarantined": {"gate": "blocked", "status": "not_comparable"},
                              "other directory name": {"directory": "evalplus_mbpp"}}.items():
            with self.subTest(label):
                observations = self.assertWithheldOnly(self.bundle(label.replace(" ", "-"), **kwargs))
                audit = cal.audit_capability_observations(observations, "benchmark:ifeval:any")
                self.assertEqual(audit["metrics"]["withheld_capability_run_reasons"], {REASON: 1})
                self.assertEqual(audit["metrics"]["withheld_capability_run_count"], 1)

    def test_contradictory_siblings_get_no_exemption(self):
        cases = {
            "summary benchmark id": lambda s: s.update(benchmark_id="evalplus_mbpp"),
            "summary id missing": lambda s: s.pop("benchmark_id"),
            "summary status unknown": lambda s: s.update(status="unknown"),
            "summary wrong metric": lambda s: s["primary_metric"].update(name="prompt_loose_accuracy"),
            "summary string score": lambda s: s["primary_metric"].update(value=str(s["primary_metric"]["value"])),
            "summary policy": lambda s: s.update(scoring_policy="ifeval_other_v2"),
            "summary policy absent": lambda s: s.pop("scoring_policy"),
            "summary score": lambda s: s["primary_metric"].update(value=0.5),
            "summary strict count": lambda s: s["metrics"].update(prompt_strict_correct_count=19),
            "summary evaluator": lambda s: s.update(native_evaluator={"protocol_id": "other"}),
            "summary status failed": lambda s: s.update(status="failed"),
            "summary gate": lambda s: s.update(output_shape_gate={"status": "blocked"}),
        }
        for label, edit in cases.items():
            with self.subTest(label):
                self.assertNoExemption(self.bundle(label.replace(" ", "-"), edit_summary=edit))
        # Edits that only one binding catches: the sibling says degraded (artifact state would be partial,
        # the score still matches), or both metric dicts agree on 19 while the artifact's strict count is 20.
        self.assertNoExemption(self.bundle("degraded", edit_summary=lambda s: s.update(status="degraded")))
        self.assertNoExemption(self.bundle(
            "strict-count-only", edit_summary=lambda s: s["metrics"].update(prompt_strict_correct_count=19),
            edit_artifact=lambda a: a["summary"]["strict_loose_metrics"].update(prompt_strict_correct_count=19)))

    def test_invalid_or_foreign_artifacts_get_no_exemption(self):
        def policy_everywhere(payload):
            payload["protocol"]["scoring_policy"] = "ifeval_other_v2"
        artifact_cases = {
            "invalid record": lambda a: a["tasks"][0].update(score="1"),
            "foreign policy": lambda a: policy_everywhere(a),
            "foreign fixture": lambda a: a["protocol"].update(fixture_revision="other"),
            "missing evaluator": lambda a: a["protocol"].pop("native_evaluator"),
            "foreign run id": lambda a: a.update(capability_run_id="caprun_mmlu_0123456789"),
        }
        for label, edit in artifact_cases.items():
            with self.subTest(label):
                errors = self.assertNoExemption(self.bundle(label.replace(" ", "-"), edit_artifact=edit))
                self.assertTrue(errors)

    def test_other_protocol_stripped_of_identity_gets_no_exemption(self):
        producer = evalplus.BundleProducer()
        producer.setUp()
        try:
            producer.run_suite({"evalplus_humaneval": evalplus.V2})
            bundle = Path(producer.tempdir)
            artifact = next(Path(bundle).rglob("capability_run.json"))
            payload = json.loads(artifact.read_text())
            payload["protocol"].pop("task_version")
            artifact.write_text(json.dumps(payload))
            _, admitted, rejected, withheld = self.load(bundle)
            self.assertEqual((admitted, withheld), ([], []))
            self.assertEqual(len(rejected), 1)
        finally:
            producer.doCleanups()

    def test_standalone_copy_is_never_scored_or_exempted(self):
        bench = self.bundle("src")
        alone = self.root / "alone"
        alone.mkdir()
        shutil.copy(bench / "capability_run.json", alone)
        _, admitted, rejected, withheld = self.load(alone)
        self.assertEqual((admitted, withheld), ([], []))


if __name__ == "__main__":
    unittest.main()
