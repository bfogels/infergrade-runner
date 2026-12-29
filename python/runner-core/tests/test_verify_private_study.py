"""Tests for scripts/verify_private_study.py (synthetic bundles only; no inference, network or real data)."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import test_study_capture as t
from infergrade import capabilities as cap
from infergrade import runner
from infergrade.models import DeploymentExecution

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
KEY = "mmlu_pro_reference_v1"
SHA = hashlib.sha256(b"synthetic model identity only").hexdigest()


def load_verifier():
    spec = importlib.util.spec_from_file_location("verify_private_study",
                                                  os.path.join(REPO_ROOT, "scripts", "verify_private_study.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Adapter(object):
    def __init__(self, root):
        self.root = root
        self.receipt = None
        self.calls = 0

    def resolve_version(self, **kwargs):
        return "synthetic"

    def runtime_metadata(self, request):
        return {}

    def default_backend_flags(self):
        return []

    def run_capability(self, request, progress_callback=None):
        return cap.execute_capability_suite(self, request, progress_callback)

    def generate_text(self, request, prompt, max_tokens):
        if self.receipt is None:
            self.receipt = t._receipt(self.root)
        self.calls += 1
        return {"text": "BCDC"[self.calls - 1], "status": "completed", "error": None,
                "runtime_placement": self.receipt}

    def run_deployment_profile(self, request, profile_id, progress_callback=None):
        metrics = dict(ttft_p50_ms=120.0, ttft_p95_ms=120.0, latency_p50_ms=500.0, latency_p95_ms=500.0,
                       decode_tokens_per_second_p50=40.0, decode_tokens_per_second_p95=40.0,
                       request_throughput_per_minute=120.0, peak_vram_mb=1500.0, load_time_ms=200.0,
                       oom_or_failure_rate=0.0, deployment_confidence=0.9)
        return DeploymentExecution(profile_id=profile_id, metrics=metrics, status="completed", artifacts={})


def make_bundle(root, simulate=False, profiles=("interactive_chat_v1",)):
    """A finalized synthetic bundle through the real run_infergrade (scorer, fixtures, lock and image faked)."""

    def prepare(spec, benchmark_dir, tier):
        with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(case) + "\n" for case in t.CASES))
        with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump({"benchmark_id": KEY, "dataset_revision": "54611cde22c74cca43dd78732198de6abe971398",
                       "sample_policy": "category_round_robin_v1", "category_count": 2}, handle)

    def evaluate(spec, benchmark_dir, expected_count):
        t.SCORER["evaluate"](benchmark_dir)
        with open(os.path.join(benchmark_dir, "summary.json"), "r", encoding="utf-8") as handle:
            return json.load(handle)

    request = t.RunRequest(model="local/synthetic", backend="llama.cpp", tier="standard", use_case="general_assistant",
                           deployment_profiles=list(profiles), benchmark_check_ids=[KEY], output_dir=root,
                           simulate=simulate, quant_artifact_sha256=SHA)
    image = {"container_image": "ghcr.io/bfogels/infergrade-mmlu-pro:%s" % t.__version__,
             "container_image_id": "sha256:" + "5" * 64,
             "container_repo_digests": ["ghcr.io/bfogels/infergrade-mmlu-pro@sha256:" + "5" * 64]}
    with mock.patch.object(runner, "get_adapter", return_value=_Adapter(root)), \
            mock.patch.object(runner, "capture_environment", return_value={"accelerator_type": "cpu"}), \
            mock.patch.object(runner, "resolve_runtime_lock", return_value=None), \
            mock.patch.object(cap, "_prepare_benchmark_cases", side_effect=prepare), \
            mock.patch.object(cap, "_evaluate_benchmark", side_effect=evaluate), \
            mock.patch.object(cap, "container_image_identity", return_value=image):
        runner.run_infergrade(request)
    return request


def snapshot(root):
    out = {}
    for folder, _, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, root)] = hashlib.sha256(handle.read()).hexdigest()
    return out


class VerifyPrivateStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = load_verifier()
        cls.tmp = tempfile.mkdtemp(prefix="infergrade-verify-study-")
        cls.bundle = os.path.join(cls.tmp, "bundle")
        request = make_bundle(cls.bundle)
        cls.selection = cap._benchmark_selection_check(cap.selection_metadata_for_request(request), KEY)
        cls.simulated = os.path.join(cls.tmp, "simulated")
        make_bundle(cls.simulated, simulate=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def copy(self):
        target = tempfile.mkdtemp(dir=self.tmp)
        os.rmdir(target)
        shutil.copytree(self.bundle, target, symlinks=True)
        return target

    def path(self, root, relative):
        return os.path.join(root, *relative.split("/"))

    def edit(self, root, relative, change):
        path = self.path(root, relative)
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        change(data)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def edit_rows(self, root, relative, change):
        path = self.path(root, relative)
        with open(path, "r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        change(rows)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r) + "\n" for r in rows))

    def refused(self, root, reason, **kwargs):
        with self.assertRaises(self.v.Refusal) as caught:
            self.v.verify_bundle(root, **kwargs)
        self.assertEqual(caught.exception.reason, reason)

    # -- positive ------------------------------------------------------------------------------
    def test_valid_bundle_is_internally_consistent(self):
        before = snapshot(self.bundle)
        report = self.v.verify_bundle(self.bundle)
        self.assertEqual(report["disposition"], "internally_consistent")
        self.assertEqual(report["counts"], {"total": 4, "correct": 3, "invalid": 0, "invocations": 1,
                                            "profiles_checked": 1})
        self.assertIn("mmlu_pro_reference_v1 study of this bundle only", report["claim_scope"])
        self.assertIn("Internal consistency only", report["limitation"])
        self.assertEqual(snapshot(self.bundle), before)  # nothing written into the bundle
        base = os.path.join(self.bundle, "artifacts", "capability", KEY)
        def rows(name):
            with open(os.path.join(base, name), encoding="utf-8") as handle:
                return [json.loads(line) for line in handle if line.strip()]
        with open(os.path.join(base, "summary.json"), encoding="utf-8") as handle:
            in_memory = t.sc.build_study_commitment(SHA, json.load(handle), rows("predictions.jsonl"),
                                                    rows("cases.jsonl"), self.selection, t.LETTER)
        self.assertEqual(report["study_commitment_sha256"], in_memory["study_commitment_sha256"])

    def test_retained_digest(self):
        digest = self.v.verify_bundle(self.bundle)["study_commitment_sha256"]
        self.assertEqual(self.v.verify_bundle(self.bundle, expected_study_digest=digest)["disposition"],
                         "matches_retained_digest")
        self.refused(self.bundle, "expected_digest_mismatch", expected_study_digest="0" * 64)
        self.refused(self.bundle, "expected_digest_invalid", expected_study_digest=digest.upper())
        self.refused(self.bundle, "expected_digest_invalid", expected_study_digest=digest + "\n")

    def test_help_exits_successfully(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.v.main(["--help"]), 0)

    def test_jsonl_preserves_unicode_and_escaped_quotes_in_strings(self):
        value = 'line\u2028next\u0085part\\"' + "{" * 100
        root = self.copy()
        self.write_text(root, "probe.jsonl", json.dumps(value, ensure_ascii=False) + "\n")
        self.assertEqual(self.v.Bundle(root).jsonl("probe.jsonl"), [value])

    def test_cli_output_is_allowlisted(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.v.main(["--bundle", self.bundle])
        self.assertEqual(code, 0)
        report = json.loads(out.getvalue())
        self.assertEqual(set(report), {"verifier_version", "claim_scope", "disposition", "study_commitment_sha256",
                                       "commitment_version", "counts", "limitation"})
        with open(os.path.join(self.bundle, "summary.json"), encoding="utf-8") as handle:
            bundle_id = json.load(handle)["bundle_id"]
        for needle in (self.tmp, bundle_id, t.PROMPT_MARKER, "mmlu_pro/1", "synthetic", "general_assistant"):
            self.assertNotIn(needle, out.getvalue())
        broken = self.copy()
        os.remove(self.path(broken, "progress.json"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.v.main(["--bundle", broken])
        self.assertEqual(code, 1)
        refusal = json.loads(out.getvalue())
        self.assertEqual((refusal["disposition"], refusal["reason"]), ("refused", "bundle_unreadable"))
        self.assertNotIn(self.tmp, out.getvalue())

    # -- links and non-regular paths -------------------------------------------------------------
    def test_links_are_refused(self):
        root = self.copy()
        target = self.path(root, "artifacts/capability/%s/predictions.jsonl" % KEY)
        shutil.copy(target, target + ".real")
        os.remove(target)
        os.symlink(target + ".real", target)
        self.refused(root, "path_not_regular")
        root = self.copy()
        capability = self.path(root, "artifacts/capability")
        os.rename(capability, capability + "-real")
        os.symlink(capability + "-real", capability)
        self.refused(root, "path_not_regular")
        link = os.path.join(self.tmp, "bundle-link")
        os.symlink(self.bundle, link)
        self.refused(link, "path_not_regular")
        root = self.copy()
        os.remove(self.path(root, "summary.json"))
        os.mkdir(self.path(root, "summary.json"))
        self.refused(root, "path_not_regular")

    def test_bundle_content_is_never_executed(self):
        root = self.copy()
        marker = os.path.join(self.tmp, "executed-marker")
        planted = self.path(root, "containers/capability-mmlu-pro")
        os.makedirs(planted)
        with open(os.path.join(planted, "runner.py"), "w", encoding="utf-8") as handle:
            handle.write("open(%r, 'w').write('x')\n_prediction_letter = lambda text: 'B'\n" % marker)
        self.v.verify_bundle(root)
        self.assertFalse(os.path.exists(marker))

    # -- run state, identity, selection and digests ---------------------------------------------
    def test_run_state_and_identity(self):
        cases = [
            ("run_not_completed", "progress.json", lambda d: d.update(status="running")),
            ("bundle_invalid", "validation.json", lambda d: d.update(valid=False)),
            ("bundle_invalid", "manifest.json", lambda d: d["status"].update(capability_status="partial")),
            ("simulated_run", "summary.json", lambda d: d.update(simulated=True)),
            ("simulated_run", "provenance/backend_config.json", lambda d: d.update(simulate=True)),
            ("bundle_identity_mismatch", "progress.json", lambda d: d.update(bundle_id="qb_other")),
            ("not_local_run", "results/interactive_chat_v1.json",
             lambda d: d["execution"].update(execution_mode="cloud_container")),
            ("selection_inconsistent", "summary.json", lambda d: d["benchmark_selection"]["benchmark_checks"]
             .append(dict(d["benchmark_selection"]["benchmark_checks"][0], check_id="gpqa_diamond_reference_v1"))),
            ("model_digest_inconsistent", "provenance/model_artifact.json",
             lambda d: d.update(quant_artifact_sha256="f" * 64)),
            ("model_digest_inconsistent", "results/interactive_chat_v1.json",
             lambda d: d["configuration"].update(quant_artifact_sha256=SHA[:16])),
            ("model_digest_inconsistent", "provenance/model_artifact.json",
             lambda d: d.update(artifact_resolution={"sha256": "e" * 64})),
            ("result_membership_mismatch", "manifest.json", lambda d: d["files"].update(results=["../outside.json"])),
        ]
        for reason, relative, change in cases:
            with self.subTest(reason=reason, file=relative):
                root = self.copy()
                self.edit(root, relative, change)
                self.refused(root, reason)

    # -- selection reconciliation, malformed documents, profile studies ----------------------------
    def test_other_checks_with_one_mmlu_pro_are_accepted(self):
        root = self.copy()

        ids = [KEY, "perplexity_reference_v1"]
        selection = cap.selection_metadata_for_request(
            t.RunRequest(model="local/synthetic", backend="llama.cpp", tier="standard", use_case="general_assistant",
                         deployment_profiles=["interactive_chat_v1"], benchmark_check_ids=ids, output_dir=root))
        self.edit(root, "summary.json", lambda d: d.update(benchmark_selection=selection, benchmark_check_ids=ids))
        self.refused(root, "selection_inconsistent")
        self.edit(root, "results/interactive_chat_v1.json",
                  lambda d: d["capability"].update(benchmark_selection=selection))
        before = snapshot(root)
        report = self.v.verify_bundle(root)
        self.assertEqual(report["disposition"], "internally_consistent")
        self.assertEqual(report["study_commitment_sha256"], self.v.verify_bundle(self.bundle)["study_commitment_sha256"])
        self.assertEqual(snapshot(root), before)

    def test_selection_lists_must_reconcile(self):
        def no_mmlu(d):
            selection = d["benchmark_selection"]
            selection["benchmark_checks"][0]["check_id"] = "gpqa_diamond_reference_v1"
            selection["benchmark_check_ids"] = d["benchmark_check_ids"] = ["gpqa_diamond_reference_v1"]
        cases = [
            ("selection_inconsistent", lambda d: d["benchmark_selection"].update(benchmark_check_ids=[])),
            ("selection_inconsistent", lambda d: d.update(benchmark_check_ids=[KEY, KEY])),
            ("selection_inconsistent", lambda d: d["benchmark_selection"]["benchmark_checks"].append(
                dict(d["benchmark_selection"]["benchmark_checks"][0]))),
            ("selection_not_single_mmlu_pro", no_mmlu),
            ("document_malformed", lambda d: d.update(benchmark_selection=[])),
        ]
        for reason, change in cases:
            with self.subTest(reason=reason):
                root = self.copy()
                self.edit(root, "summary.json", change)
                self.refused(root, reason)

    def test_malformed_and_stale_documents(self):
        result = "results/interactive_chat_v1.json"
        cases = [
            ("document_malformed", "manifest.json", lambda d: d.update(status="completed")),
            ("selection_inconsistent", "summary.json", lambda d: d["benchmark_selection"].update(benchmark_check_ids=[])),
            ("document_malformed", "summary.json", lambda d: d.update(validation="valid")),
            ("result_membership_mismatch", result, lambda d: d.update(result_id="other")),
            ("profile_study_mismatch", result,
             lambda d: d["capability"]["benchmark_results"][KEY]["primary_metric"].update(value=0)),
            ("document_malformed", "progress.json", lambda d: d.update(deployment_profiles=[])),
            ("document_malformed", "summary.json", lambda d: d.update(deployment_profiles="interactive_chat_v1")),
        ]
        for reason, relative, change in cases:
            with self.subTest(reason=reason, file=relative):
                root = self.copy()
                self.edit(root, relative, change)
                before = snapshot(root)
                self.refused(root, reason)
                self.assertEqual(snapshot(root), before)

    def test_profile_study_fields_cover_same_count_drift(self):
        result = "results/interactive_chat_v1.json"
        for field, change in (
                ("case_results", lambda r: r["case_results"][0].update(predicted="J")),
                ("status", lambda r: r.update(status="degraded")),
                ("protocol_identity", lambda r: r["protocol_identity"].update(fingerprint_sha256="0" * 64))):
            with self.subTest(field=field):
                root = self.copy()
                self.edit(root, result, lambda d: change(d["capability"]["benchmark_results"][KEY]))
                self.refused(root, "profile_study_mismatch")
        root = self.copy()
        self.edit(root, result, lambda d: d["capability"]["benchmark_results"].pop(KEY))
        self.refused(root, "profile_study_missing")

    # -- strict JSON, nesting depth, exact receipt types, link boundary -----------------------------
    def write_text(self, root, relative, text):
        with open(self.path(root, relative), "w", encoding="utf-8") as handle:
            handle.write(text)

    def read_text(self, root, relative):
        with open(self.path(root, relative), encoding="utf-8") as handle:
            return handle.read()

    def test_strict_json_everywhere(self):
        predictions = "artifacts/capability/%s/predictions.jsonl" % KEY
        digest = self.v.verify_bundle(self.bundle)["study_commitment_sha256"]
        cases = [
            ("json_duplicate_key", "validation.json", lambda text: text.replace("{", '{"valid": false, ', 1)),
            ("json_duplicate_key", "summary.json", lambda text: text.replace(
                '"benchmark_selection": {', '"benchmark_selection": {"benchmark_checks": [], ', 1)),
            ("json_duplicate_key", predictions, lambda text: text.replace("{", '{"case_id": null, ', 1)),
            ("json_non_finite_number", "validation.json", lambda text: text.replace("{", '{"test": NaN, ', 1)),
            ("json_non_finite_number", predictions, lambda text: text.replace("{", '{"x": -Infinity, ', 1)),
            ("json_non_finite_number", "summary.json", lambda text: text.replace("{", '{"x": 1e999, ', 1)),
            ("json_too_deep", "validation.json", lambda text: "[" * 5000 + "0" + "]" * 5000),
        ]
        for reason, relative, change in cases:
            with self.subTest(reason=reason, file=relative):
                root = self.copy()
                self.write_text(root, relative, change(self.read_text(root, relative)))
                self.refused(root, reason, expected_study_digest=digest)
        out = io.StringIO()
        root = self.copy()
        self.write_text(root, "validation.json", "[" * 5000 + "0" + "]" * 5000)
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.v.main(["--bundle", root]), 1)  # a reason code, not a traceback
        self.assertEqual(json.loads(out.getvalue())["reason"], "json_too_deep")

    def test_nesting_depth_is_bounded_independently_of_the_decoder(self):
        limit = self.v.MAX_JSON_DEPTH
        digest = self.v.verify_bundle(self.bundle)["study_commitment_sha256"]
        predictions = "artifacts/capability/%s/predictions.jsonl" % KEY

        def probe(depth):
            # An ignored field whose value nests ``depth`` containers below the document root (depth 1).
            return '{"probe": %s0%s, ' % ("[" * depth, "]" * depth)
        for relative in ("validation.json", predictions):
            with self.subTest(file=relative, depth=limit):
                root = self.copy()
                self.write_text(root, relative, self.read_text(root, relative).replace("{", probe(limit - 1), 1))
                if relative == "validation.json":  # an ignored field at the limit is read and changes nothing
                    self.assertEqual(self.v.verify_bundle(root, expected_study_digest=digest)["disposition"],
                                     "matches_retained_digest")
                else:  # read at the limit; the extra row field is bound evidence, so the retained digest differs
                    self.refused(root, "expected_digest_mismatch", expected_study_digest=digest)
            with self.subTest(file=relative, depth=limit + 1):
                root = self.copy()
                self.write_text(root, relative, self.read_text(root, relative).replace("{", probe(limit), 1))
                self.refused(root, "json_too_deep", expected_study_digest=digest)
        for text in ("[" * (limit + 1) + "]" * (limit + 1), '{"a": ' * (limit + 1) + "0" + "}" * (limit + 1)):
            with self.subTest(document=text[:3]):
                root = self.copy()
                self.write_text(root, "validation.json", text)
                self.refused(root, "json_too_deep")
        root = self.copy()  # brackets inside strings do not count
        self.write_text(root, "validation.json", self.read_text(root, "validation.json").replace(
            "{", '{"note": "%s", ' % ("[" * (limit + 5)), 1))
        self.assertEqual(self.v.verify_bundle(root, expected_study_digest=digest)["disposition"],
                         "matches_retained_digest")
        self.assertTrue(self.v.json_depth_within("[" * limit + "]" * limit))
        self.assertFalse(self.v.json_depth_within("[" * (limit + 1) + "]" * (limit + 1)))

    def test_bundle_documents_are_far_below_the_depth_limit(self):
        deepest = 0
        for folder, _, names in os.walk(self.bundle):
            for name in names:
                if name.endswith((".json", ".jsonl")):
                    with open(os.path.join(folder, name), encoding="utf-8") as handle:
                        text = handle.read()
                    for depth in range(1, self.v.MAX_JSON_DEPTH + 1):
                        if self.v.json_depth_within(text, depth):
                            deepest = max(deepest, depth)
                            break
                    else:
                        self.fail("Fixture exceeds the depth limit")
        self.assertLess(deepest, self.v.MAX_JSON_DEPTH // 4, deepest)

    def test_persisted_receipt_requires_exact_types(self):
        relative = "artifacts/runtime-placement/" + os.listdir(self.path(self.bundle, "artifacts/runtime-placement"))[0]
        root = self.copy()
        self.edit(root, relative, lambda d: d.update(total_layers=float(d["total_layers"])))
        self.refused(root, "placement_persisted_mismatch")

    def test_link_boundary_is_the_selected_directory(self):
        alias = os.path.join(self.tmp, "parent-alias")
        os.symlink(self.tmp, alias)  # a symlinked parent above the selected directory is outside the boundary
        report = self.v.verify_bundle(os.path.join(alias, "bundle"))
        self.assertEqual(report["disposition"], "internally_consistent")
        selected_link = os.path.join(self.tmp, "bundle-alias-root")
        os.symlink(self.bundle, selected_link)  # the selected directory itself may not be a link
        for suffix in ("", os.sep, os.sep + "."):
            self.refused(selected_link + suffix, "path_not_regular")

    def test_simulated_run_is_refused(self):
        self.refused(self.simulated, "simulated_run")

    # -- placement ---------------------------------------------------------------------------------
    def test_embedded_and_persisted_placement(self):
        placement = os.listdir(self.path(self.bundle, "artifacts/runtime-placement"))
        self.assertEqual(len(placement), 1)
        relative = "artifacts/runtime-placement/" + placement[0]
        root = self.copy()
        os.remove(self.path(root, relative))
        self.refused(root, "placement_persisted_missing")
        root = self.copy()
        self.edit(root, relative, lambda d: d.update(requested_context_tokens=8192))
        self.refused(root, "placement_persisted_mismatch")
        root = self.copy()
        self.edit_rows(root, "artifacts/capability/%s/predictions.jsonl" % KEY,
                       lambda rows: rows[0].pop("runtime_placement"))
        self.refused(root, "commitment_placement_receipt_missing")

    # -- tampered or missing study evidence --------------------------------------------------------
    def test_oversized_latency_returns_a_reason_without_a_traceback(self):
        root = self.copy()
        self.edit_rows(root, "artifacts/capability/%s/predictions.jsonl" % KEY,
                       lambda rows: rows[0].update(latency_ms=10 ** 350))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(self.v.main(["--bundle", root]), 1)
        self.assertEqual(json.loads(out.getvalue())["reason"], "document_malformed")
        self.assertEqual(err.getvalue(), "")

    def test_tampered_or_missing_study_evidence(self):
        base = "artifacts/capability/%s/" % KEY
        root = self.copy()
        self.edit_rows(root, base + "predictions.jsonl", lambda rows: rows[3].update(completion="D"))
        self.refused(root, "commitment_case_outcome_mismatch")
        root = self.copy()
        self.edit(root, base + "summary.json", lambda d: d["metrics"].update(correct_count=4))
        self.refused(root, "commitment_totals_mismatch")
        root = self.copy()
        self.edit(root, base + "summary.json", lambda d: d.update(scoring_policy="unrelated"))
        self.refused(root, "commitment_protocol_identity_inconsistent")
        root = self.copy()
        self.edit_rows(root, base + "cases.jsonl", lambda rows: rows.pop())
        self.refused(root, "commitment_task_link_mismatch")
        root = self.copy()
        os.remove(self.path(root, base + "predictions.jsonl"))
        self.refused(root, "bundle_unreadable")
        root = self.copy()
        with open(self.path(root, base + "summary.json"), "w", encoding="utf-8") as handle:
            handle.write("{not json")
        self.refused(root, "json_invalid")

    def test_untrusted_scorer_path_is_refused(self):
        with self.assertRaises(self.v.Refusal) as caught:
            self.v.trusted_prediction_letter(os.path.join(self.tmp, "missing-runner.py"))
        self.assertEqual(caught.exception.reason, "trusted_scorer_unavailable")



class TwoProfileTests(unittest.TestCase):
    """Two real synthetic profiles; profile, id and progress path must match together."""

    PROFILES = ["interactive_chat_v1", "long_context_v1"]

    @classmethod
    def setUpClass(cls):
        cls.v = load_verifier()
        cls.tmp = tempfile.mkdtemp(prefix="infergrade-verify-two-")
        cls.base = os.path.join(cls.tmp, "base")
        make_bundle(cls.base, profiles=cls.PROFILES)
        cls.digest = cls.v.verify_bundle(cls.base)["study_commitment_sha256"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def run_case(self, case):
        root = os.path.join(self.tmp, case)
        shutil.copytree(self.base, root)

        def load(rel):
            with open(os.path.join(root, rel), encoding="utf-8") as handle:
                return json.load(handle)

        def save(rel, data):
            with open(os.path.join(root, rel), "w", encoding="utf-8") as handle:
                json.dump(data, handle)
        s, m, p = load("summary.json"), load("manifest.json"), load("progress.json")
        paths = m["files"]["results"]
        self.assertEqual((len(paths), s["result_count"], s["deployment_profiles"]), (2, 2, self.PROFILES))
        first, second = [p["deployment_profiles"][name] for name in self.PROFILES]
        a, b = load(paths[0]), load(paths[1])
        if case == "swapped_summary_ids":
            s["result_ids"].reverse()
        if case == "swapped_profile_names":
            s["deployment_profiles"].reverse()
        if case == "crossed_progress_paths":
            first["result_path"], second["result_path"] = second["result_path"], first["result_path"]
        if case == "failed_profile":
            second["status"] = "failed"
        if case == "swapped_stored_ids":
            a["result_id"], b["result_id"] = b["result_id"], a["result_id"]
        capability = b["capability"]
        study = capability["benchmark_results"][KEY]
        if case == "resumed_scoring":
            study.pop("phase_timings", None)
        if case in ("generation_failure_count", "model_output_failure_count", "unscored_generation_failure_count"):
            study[case] = 1
        if case == "wrong_observation":
            study["task_performance"]["item_observations"][0]["placement_invocation_id"] = "0" * 32
        if case == "wrong_study":
            study["benchmark_id"] = "gpqa_diamond_reference_v1"
        if case == "wrong_total":
            study["metrics"]["correct_count"] = 0
        if case == "wrong_count_type":
            study["completed_cases"] = float(study["completed_cases"])
        if case == "wrong_policy":
            capability["benchmark_selection"]["benchmark_checks"][0]["score_policy_id"] = "other"
        if case == "missing_selected":
            capability["selected_benchmark_check_ids"] = []
        if case == "missing_nested":
            capability["benchmark_selection"]["benchmark_check_ids"] = []
        if case == "malformed_selection":
            capability["benchmark_selection"] = False
        if case == "missing_executed":
            capability["benchmark_coverage"]["executed_benchmark_ids"] = []
        if case == "not_scored":
            capability["benchmark_coverage"]["scored_benchmark_ids"] = []
        if case == "missing_despite_scored":
            capability["benchmark_coverage"]["missing_benchmark_ids"] = [KEY]
        if case == "simulated_manifest":
            m["status"]["deployment_status"] = "simulated"
        if case == "simulated_deployment":
            b["deployment"]["deployment_status"] = "simulated"
        if case == "partial_capability":
            capability["capability_status"] = "partial"
        if case == "mismatched_second_study":
            b["capability"]["benchmark_results"][KEY]["primary_metric"]["value"] = 0.0
        if case == "second_study_missing":
            del b["capability"]["benchmark_results"][KEY]
        if case == "duplicate_manifest_path":
            m["files"]["results"] = [paths[0], paths[0]]
        if case == "extra_separator":
            first["result_path"] = first["result_path"].replace("results/", "results//")
        if case == "windows_paths":
            m["files"]["results"] = [path.replace("/", "\\") for path in paths]
            for row in (first, second):
                row["result_path"] = row["result_path"].replace("/", "\\")
        for rel, data in zip(["summary.json", "manifest.json", "progress.json"] + paths, [s, m, p, a, b]):
            save(rel, data)
        before = snapshot(root)
        try:
            outcome = self.v.verify_bundle(root, self.digest)
        except self.v.Refusal as exc:
            outcome = exc.reason
        self.assertEqual(snapshot(root), before)
        return outcome

    def test_positive_two_profiles_and_native_separators(self):
        for case in ("control", "windows_paths", "resumed_scoring"):
            with self.subTest(case=case):
                report = self.run_case(case)
                self.assertIsInstance(report, dict, report)
                self.assertEqual(report["counts"]["profiles_checked"], 2)

    def test_negative_controls(self):
        expected = {
            "swapped_summary_ids": "result_membership_mismatch",
            "swapped_profile_names": "result_membership_mismatch",
            "crossed_progress_paths": "result_membership_mismatch",
            "failed_profile": "profile_not_completed",
            "swapped_stored_ids": "result_membership_mismatch",
            "generation_failure_count": "profile_study_mismatch",
            "model_output_failure_count": "profile_study_mismatch",
            "unscored_generation_failure_count": "profile_study_mismatch",
            "wrong_observation": "profile_study_mismatch",
            "wrong_study": "profile_study_mismatch",
            "wrong_total": "profile_study_mismatch",
            "wrong_count_type": "profile_study_mismatch",
            "wrong_policy": "selection_inconsistent",
            "missing_selected": "selection_inconsistent",
            "missing_nested": "selection_inconsistent",
            "malformed_selection": "selection_inconsistent",
            "missing_executed": "selection_inconsistent",
            "not_scored": "selection_inconsistent",
            "missing_despite_scored": "selection_inconsistent",
            "simulated_manifest": "bundle_invalid",
            "simulated_deployment": "profile_not_completed",
            "partial_capability": "profile_not_completed",
            "mismatched_second_study": "profile_study_mismatch",
            "second_study_missing": "profile_study_missing",
            "duplicate_manifest_path": "result_membership_mismatch",
            "extra_separator": "result_membership_mismatch",
        }
        self.assertEqual({case: self.run_case(case) for case in expected}, expected)


if __name__ == "__main__":
    unittest.main()
