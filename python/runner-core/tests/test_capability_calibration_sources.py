"""Loader origin, bundle sibling checks and copy dedup for calibration inputs.

Synthetic only: capability runs come from the mocked EvalPlus harness in
test_capabilities_evalplus_policy (no container, model or real evidence).
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration_bundle_fixture as harness  # noqa: E402
from infergrade import capability_calibration as cal  # noqa: E402

KEY = "evalplus_humaneval"


class CalibrationSourceTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="ig-cal-sources-"))
        self.addCleanup(shutil.rmtree, self.work)
        self.suite = harness.BundleProducer()
        self.suite.setUp()
        self.addCleanup(self.suite.doCleanups)

    def bundle(self, name, policy=harness.V3, retry=None):
        """Run the mocked suite; optionally re-run in the same directory (a retry)."""
        self.suite.run_suite({KEY: policy})
        if retry is not None:
            self.suite.run_suite({KEY: retry})
        target = self.work / name
        shutil.copytree(self.suite.tempdir, target)
        shutil.rmtree(self.suite.tempdir)
        os.makedirs(self.suite.tempdir)
        return target

    def run_dir(self, bundle):
        return bundle / "artifacts" / "capability" / KEY

    def extract(self, *paths):
        rejected = []
        documents = cal.load_json_documents([str(p) for p in paths])
        observations = cal.extract_calibration_observations(documents, rejected_capability_runs=rejected)
        admitted = [o for o in observations if o.get("admission_status") == "current_verified"]
        return documents, admitted, rejected

    # Origin is loader state, not payload ---------------------------------------------
    def test_standalone_valid_file_is_admitted_without_injected_keys(self):
        bundle = self.bundle("b1")
        standalone = self.work / "standalone"
        standalone.mkdir()
        shutil.copy(self.run_dir(bundle) / "capability_run.json", standalone / "capability_run.json")
        documents, admitted, rejected = self.extract(standalone)
        self.assertEqual((len(admitted), rejected), (1, []))
        run = next(d for d in documents if d.get("artifact_kind") == "capability_run")
        self.assertNotIn("_source", run)
        self.assertEqual(run.source_path, str(standalone / "capability_run.json"))
        self.assertIsNone(run.bundle_summary)
        self.assertEqual(json.loads(json.dumps(run)), json.loads((standalone / "capability_run.json").read_text()))

    def test_user_injected_source_on_a_strict_artifact_is_rejected(self):
        bundle = self.bundle("b1")
        path = self.run_dir(bundle) / "capability_run.json"
        payload = json.loads(path.read_text())
        payload["_source"] = "/forged/elsewhere.json"
        path.write_text(json.dumps(payload))
        _, admitted, rejected = self.extract(path)
        self.assertEqual(admitted, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("not allowed", " ".join(rejected[0]["admission_errors"]))
        self.assertNotIn("forged", json.dumps(rejected))

    def test_legacy_generic_documents_keep_their_source_key(self):
        path = self.work / "results-export.json"
        path.write_text(json.dumps({"results": [{"result_id": "r1"}, {"result_id": "r2"}]}))
        documents = cal.load_json_documents([str(path)])
        self.assertEqual([d["_source"] for d in documents], [str(path), str(path)])
        self.assertEqual(cal._document_source({"_source": "/legacy.json"}), "/legacy.json")
        self.assertEqual(cal._document_source({"artifact_kind": "capability_run", "_source": "/x"}), "")

    # Bundle layout: sibling summary must agree ----------------------------------------
    def test_completed_bundle_is_admitted(self):
        _, admitted, rejected = self.extract(self.bundle("b1"))
        self.assertEqual((len(admitted), rejected), (1, []))

    def test_stale_artifact_after_failed_retry_is_withheld_observably(self):
        # The retry fails through the writer's own failure path (no scorer-policy guard needed).
        bundle = self.bundle("b1", policy=harness.V3, retry=harness.FAIL)
        self.assertTrue((self.run_dir(bundle) / "capability_run.json").exists())  # the stale file
        withheld = []
        documents = cal.load_json_documents([str(bundle)])
        observations = cal.extract_calibration_observations(
            documents, rejected_capability_runs=(rejected := []), withheld_capability_runs=withheld)
        self.assertEqual([o for o in observations if o.get("admission_status") == "current_verified"], [])
        self.assertEqual(rejected, [])  # an explicit failed sibling withholds, it is not an admission failure
        self.assertEqual([(w["withheld_reason"], w["benchmark_id"]) for w in withheld],
                         [("bundle_summary_failed", KEY)])

    def test_missing_unreadable_or_contradictory_summary_is_withheld(self):
        def edit(field, value):
            def mutate(summary_path):
                summary = json.loads(summary_path.read_text())
                if "." in field:
                    outer, inner = field.split(".")
                    summary[outer][inner] = value
                else:
                    summary[field] = value
                summary_path.write_text(json.dumps(summary))
            return mutate

        cases = {
            "missing": (lambda p: p.unlink(), "bundle summary missing"),
            "unreadable": (lambda p: p.write_text("{not json"), "bundle summary unreadable"),
            "not an object": (lambda p: p.write_text("[]"), "bundle summary unreadable"),
            "benchmark": (edit("benchmark_id", "evalplus_mbpp"), "bundle summary benchmark differs"),
            "score": (edit("primary_metric.value", 0.25), "bundle summary score differs"),
            "null score": (edit("primary_metric.value", None), "bundle summary score differs"),
            "policy": (edit("scoring_policy", harness.V2), "bundle summary scorer policy differs"),
            "not completed": (edit("status", "not_comparable"), "bundle summary status is not completed"),
        }
        for label, (mutate, reason) in cases.items():
            with self.subTest(label):
                bundle = self.bundle("b-" + label.replace(" ", "-"))
                mutate(self.run_dir(bundle) / "summary.json")
                _, admitted, rejected = self.extract(bundle)
                self.assertEqual(admitted, [])
                self.assertIn(reason, rejected[0]["admission_errors"])

    def test_evalplus_summary_without_policy_is_withheld(self):
        bundle = self.bundle("b1")
        summary_path = self.run_dir(bundle) / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary.pop("scoring_policy")
        summary_path.write_text(json.dumps(summary))
        _, admitted, rejected = self.extract(bundle)  # the EvalPlus producer always writes it
        self.assertEqual(admitted, [])
        self.assertIn("bundle summary scorer policy differs", rejected[0]["admission_errors"])

    # Copies ----------------------------------------------------------------------------
    def test_copied_bundle_directory_counts_once_in_either_order(self):
        original = self.bundle("original")
        copy_dir = self.work / "copy-of-original"
        shutil.copytree(original, copy_dir)
        for order in ((original, copy_dir), (copy_dir, original)):
            with self.subTest(order=[p.name for p in order]):
                _, admitted, rejected = self.extract(*order)
                self.assertEqual(rejected, [])
                self.assertEqual(len(admitted), 1)
                self.assertEqual(admitted[0]["duplicate_copy_count"], 2)
                self.assertNotIn("integrity_conflicts", admitted[0])
                self.assertNotIn("_outcome_sha256", admitted[0])
                self.assertNotIn(str(self.work), json.dumps(admitted[0]["duplicate_source_fingerprints"]))

    def test_same_id_with_only_a_different_write_time_is_one_outcome(self):
        original = self.bundle("original")
        later = self.work / "later"
        shutil.copytree(original, later)
        path = self.run_dir(later) / "capability_run.json"
        payload = json.loads(path.read_text())
        payload["created_at"] = "2099-01-01T00:00:00Z"
        path.write_text(json.dumps(payload))
        _, admitted, rejected = self.extract(original, later)
        self.assertEqual(rejected, [])
        self.assertEqual(len(admitted), 1)
        self.assertEqual(admitted[0]["duplicate_copy_count"], 2)
        self.assertNotIn("integrity_conflicts", admitted[0])

    def test_evalplus_v2_and_v3_never_share_a_score_version(self):
        v2 = self.bundle("v2", policy=harness.V2)
        v3 = self.bundle("v3", policy=harness.V3)
        _, admitted, rejected = self.extract(v2, v3)
        self.assertEqual(rejected, [])
        versions = sorted(o["score_version"] for o in admitted)
        self.assertEqual(len(admitted), 2)
        self.assertEqual(len(set(versions)), 2)
        legacy = [v for v in versions if not v.endswith(harness.V3)]
        self.assertEqual(legacy, ["benchmark:%s:%s" % (KEY, legacy[0].split(":", 2)[2])])  # v2 unchanged form
        self.assertIn("benchmark:%s:" % KEY, versions[1])
        self.assertTrue(any(v.endswith(":" + harness.V3) for v in versions))
        # Filtering by one score version never returns the other policy's run.
        for version in versions:
            documents = cal.load_json_documents([str(v2), str(v3)])
            only = [o for o in cal.extract_calibration_observations(documents, score_version=version)
                    if o.get("admission_status") == "current_verified"]
            self.assertEqual([o["score_version"] for o in only], [version])
        self.assertEqual(cal._component_score_version("other_benchmark", {"fixture_revision": "r",
                                                                         "scoring_policy": "x"}),
                         "benchmark:other_benchmark:r")
        self.assertEqual(cal._component_score_version(KEY, {"fixture_revision": "r"}),
                         "benchmark:%s:r:unknown_scoring_policy" % KEY)

    # EvalPlus producer fields, renamed copies, malformed kinds ----------------------
    def _edit_summary(self, bundle, mutate):
        path = self.run_dir(bundle) / "summary.json"
        summary = json.loads(path.read_text())
        mutate(summary)
        path.write_text(json.dumps(summary))

    def test_evalplus_bundle_requires_producer_fields_and_per_task_agreement(self):
        def swap_outcomes(summary):
            for row in summary["case_results"]:
                row["passed"] = not row["passed"]
                row["plus_passed"] = not row["plus_passed"]

        cases = {
            "benchmark_id missing": (lambda s: s.pop("benchmark_id"), "bundle summary benchmark differs"),
            "scorer missing": (lambda s: s.pop("scoring_policy"), "bundle summary scorer policy differs"),
            "wrong metric name": (lambda s: s["primary_metric"].update(name="wrong_metric"),
                                  "bundle summary primary metric differs"),
            "outcomes swapped at the same 0.5": (swap_outcomes, "bundle summary per-task outcome differs"),
            "per-task results missing": (lambda s: s.pop("case_results"), "bundle summary has no per-task results"),
            "a scored task missing": (lambda s: s["case_results"].pop(0), "bundle summary task membership differs"),
            "a task repeated": (lambda s: s["case_results"].append(dict(s["case_results"][0])),
                                "bundle summary repeats a task"),
        }
        for label, (mutate, reason) in cases.items():
            with self.subTest(label):
                bundle = self.bundle("ep-" + label.replace(" ", "-").replace(".", ""))
                self._edit_summary(bundle, mutate)
                _, admitted, rejected = self.extract(bundle)
                self.assertEqual(admitted, [])
                self.assertIn(reason, rejected[0]["admission_errors"])

    def test_renamed_copy_inside_the_bundle_directory_gets_the_same_checks(self):
        failed = self.bundle("failed")
        run_dir = self.run_dir(failed)
        shutil.copy(run_dir / "capability_run.json", run_dir / "stale-copy.json")
        self._edit_summary(failed, lambda s: s.update(status="failed"))
        withheld = []
        observations = cal.extract_calibration_observations(
            cal.load_json_documents([str(failed)]), rejected_capability_runs=(rejected := []),
            withheld_capability_runs=withheld)
        self.assertEqual([o for o in observations if o.get("admission_status") == "current_verified"], [])
        self.assertEqual(rejected, [])
        self.assertEqual([w["withheld_reason"] for w in withheld], ["bundle_summary_failed"] * 2)
        completed = self.bundle("completed")
        shutil.copy(self.run_dir(completed) / "capability_run.json", self.run_dir(completed) / "renamed.json")
        _, admitted, rejected = self.extract(completed)
        self.assertEqual((len(admitted), rejected), (1, []))  # same bundle scope: counted once
        self.assertNotIn("integrity_conflicts", admitted[0])

    def test_malformed_artifact_kind_never_raises(self):
        for kind in ([], {}, 3, None):
            with self.subTest(kind=repr(kind)):
                path = self.work / ("kind-%s.json" % type(kind).__name__)
                path.write_text(json.dumps({"artifact_kind": kind}))
                documents = cal.load_json_documents([str(path)])
                self.assertEqual(len(documents), 1)
                cal.extract_calibration_observations(documents, rejected_capability_runs=[])
                self.assertEqual(cal._document_source(documents[0]), str(path))

    def test_evalplus_rules_are_not_imposed_on_other_benchmarks(self):
        document = cal.LoadedDocument({"protocol": {"task_version": "mmlu_pro_reference_v1",
                                                    "scoring_policy": "p"},
                                       "summary": {"score": 0.5}, "tasks": []})
        document.source_path = "/b/artifacts/capability/mmlu_pro_reference_v1/capability_run.json"
        document.bundle_summary = {"status": "completed", "primary_metric": {"name": "accuracy", "value": 0.5}}
        self.assertEqual(cal._bundle_summary_errors(document), [])

    # producer-faithful membership, flags and metrics ---------------------------------
    def test_single_mutations_of_a_v3_summary_are_withheld(self):
        def other_task(summary):
            summary["case_results"].append(dict(summary["case_results"][0], task_id="other"))

        def int_flags(summary):
            for row in summary["case_results"]:
                row["base_passed"] = int(row["base_passed"])

        cases = {
            "total_count 1000": (lambda s: s["metrics"].update(total_count=1000),
                                 "bundle summary counts differ from per-task results"),
            "pass_at_1_plus 0.0": (lambda s: s["metrics"].update(pass_at_1_plus=0.0),
                                   "bundle summary pass_at_1_plus differs from per-task results"),
            "extra task 'other'": (other_task, "bundle summary task membership differs"),
            "integer base_passed": (int_flags, "bundle summary per-task flags are malformed"),
            "null row": (lambda s: s["case_results"].append(None), "bundle summary has a malformed per-task row"),
            "passed inconsistent with v3 flags": (lambda s: s["case_results"][1].update(passed=True),
                                                  "bundle summary per-task flags are inconsistent"),
        }
        for label, (mutate, reason) in cases.items():
            with self.subTest(label):
                bundle = self.bundle("mutated-" + "".join(ch for ch in label if ch.isalnum()))
                self._edit_summary(bundle, mutate)
                _, admitted, rejected = self.extract(bundle)
                self.assertEqual(admitted, [])
                self.assertIn(reason, rejected[0]["admission_errors"])

    def test_producer_compatibility(self):
        for policy in (harness.V2, harness.V3):
            with self.subTest(policy):
                _, admitted, rejected = self.extract(self.bundle("compat-" + policy[-2:], policy=policy))
                self.assertEqual((len(admitted), rejected), (1, []))
        # v2 pass@1 values come from the upstream aggregate and are not recomputed.
        legacy = self.bundle("legacy-aggregate", policy=harness.V2)
        self._edit_summary(legacy, lambda s: s["metrics"].update(pass_at_1_base=0.0))
        artifact = self.run_dir(legacy) / "capability_run.json"  # the writer copies the metric verbatim
        payload = json.loads(artifact.read_text())
        payload["summary"]["pass_at_1_base"] = 0.0
        artifact.write_text(json.dumps(payload))
        _, admitted, rejected = self.extract(legacy)
        self.assertEqual((len(admitted), rejected), (1, []))

    def _unit_errors(self, policy, rows, tasks, metrics=None, value=0.5):
        passed = sum(1 for row in rows if isinstance(row, dict) and row.get("passed") is True)
        metrics = metrics or {"total_count": len(rows), "passed_count": passed, "failed_count": len(rows) - passed}
        copied = {key: metrics[key] for key in ("passed_count", "failed_count", "pass_at_1_base", "pass_at_1_plus")
                  if key in metrics}  # the writer copies these container metrics into the artifact summary
        document = cal.LoadedDocument({"protocol": {"task_version": KEY, "scoring_policy": policy},
                                       "summary": dict(copied, score=value), "tasks": tasks})
        summary = {"benchmark_id": KEY, "scoring_policy": policy, "status": "completed",
                   "primary_metric": {"name": "pass_at_1_plus", "value": value}, "case_results": rows,
                   "metrics": metrics}
        return cal._evalplus_bundle_errors(document, summary, document["protocol"])

    def test_legacy_null_flags_and_unscored_tasks(self):
        rows = [{"task_id": "t0", "base_passed": True, "plus_passed": None, "passed": True},
                {"task_id": "t1", "base_passed": None, "plus_passed": None, "passed": False}]
        tasks = [{"task_id": "t0", "state": "scored", "score": 1.0, "base_passed": True, "plus_passed": None},
                 {"task_id": "t1", "state": "failed", "score": None}]  # unscored: outcome not compared
        self.assertEqual(self._unit_errors(harness.V2, rows, tasks), [])
        self.assertIn("bundle summary per-task flags are malformed",
                      self._unit_errors(harness.V3, rows, tasks))  # v3 never writes null flags
        wrong = [dict(rows[0], passed=False), rows[1]]
        self.assertIn("bundle summary per-task flags are inconsistent", self._unit_errors(harness.V2, wrong, tasks))
        self.assertIn("bundle summary task membership differs",
                      self._unit_errors(harness.V2, rows[:1], tasks))  # unscored task still needs its row

    def test_conflicting_outcomes_under_one_id_are_never_independent(self):
        base = {"score_version": "benchmark:x:r1", "observation_id": "caprun_same", "score": 0.5,
                "admission_status": "current_verified"}
        copies = [dict(base, source="/a/artifacts/capability/x/capability_run.json", _outcome_sha256="1" * 64),
                  dict(base, source="/b/artifacts/capability/x/capability_run.json", score=0.9,
                       _outcome_sha256="2" * 64)]
        for order in (copies, list(reversed(copies))):
            merged = cal._merge_same_run_copies([dict(c) for c in order])
            self.assertEqual(len(merged), 1)
            self.assertEqual(merged[0]["integrity_conflicts"], ["duplicate_run_outcome_conflict"])
            self.assertEqual(merged[0]["score"], 0.5)  # chosen by outcome digest, not path order
        unrelated = cal._merge_same_run_copies([{"observation_id": "a"}, {"observation_id": "a"}])
        self.assertEqual(len(unrelated), 2)  # non-run observations keep existing dedup semantics


if __name__ == "__main__":
    unittest.main()
