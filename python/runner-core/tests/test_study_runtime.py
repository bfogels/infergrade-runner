"""Runtime binding for private study verification (v2, explicitly selected). Synthetic bundles only:
fixture runtime files are never executed; no inference, network or real data."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import test_verify_private_study as vt
from infergrade import capabilities as cap
from infergrade import runner, study_capture, study_runtime
from infergrade import runtime_locks as rl

t = vt.t


def make_native_bundle(root, workdir):
    """Like test_verify_private_study.make_bundle, but local_native with a real runtime lock over fixture files."""
    env = {"INFERGRADE_RUNTIME_CACHE_DIR": os.path.join(workdir, "cache")}
    os.makedirs(os.path.join(workdir, "bin"), exist_ok=True)
    for role, name in (("CLI", "llama-cli"), ("SERVER", "llama-server"), ("PERPLEXITY", "llama-perplexity")):
        path = os.path.join(workdir, "bin", name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\n# fixture, never executed\nexit 97\n")
        os.chmod(path, 0o755)
        env["INFERGRADE_LLAMA_CPP_%s" % role] = path

    def prepare(spec, benchmark_dir, tier):
        with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(case) + "\n" for case in t.CASES))
        with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump({"benchmark_id": vt.KEY, "dataset_revision": "54611cde22c74cca43dd78732198de6abe971398",
                       "sample_policy": "category_round_robin_v1", "category_count": 2}, handle)

    def evaluate(spec, benchmark_dir, expected_count):
        t.SCORER["evaluate"](benchmark_dir)
        with open(os.path.join(benchmark_dir, "summary.json"), "r", encoding="utf-8") as handle:
            return json.load(handle)

    request = t.RunRequest(model="local/synthetic", backend="llama.cpp", tier="standard", use_case="general_assistant",
                           deployment_profiles=["interactive_chat_v1", "batch_generation_v1"],
                           benchmark_check_ids=[vt.KEY], output_dir=root, simulate=False,
                           quant_artifact_sha256=vt.SHA, execution_mode="local_native")
    image = {"container_image": "ghcr.io/bfogels/infergrade-mmlu-pro:%s" % t.__version__,
             "container_image_id": "sha256:" + "5" * 64,
             "container_repo_digests": ["ghcr.io/bfogels/infergrade-mmlu-pro@sha256:" + "5" * 64]}
    with mock.patch.dict(os.environ, env), \
            mock.patch.object(rl, "selected_llama_cpp_runtime", return_value=None), \
            mock.patch.object(rl, "_installed_exact_artifact_runtime", return_value=None), \
            mock.patch.object(runner, "get_adapter", return_value=vt._Adapter(root)), \
            mock.patch.object(runner, "capture_environment", return_value={"accelerator_type": "gpu"}), \
            mock.patch.object(cap, "_prepare_benchmark_cases", side_effect=prepare), \
            mock.patch.object(cap, "_evaluate_benchmark", side_effect=evaluate), \
            mock.patch.object(cap, "container_image_identity", return_value=image):
        runner.run_infergrade(request)


class _Bundles(unittest.TestCase):
    """Shared synthetic native and container bundles plus edit helpers (no tests of its own)."""

    @classmethod
    def setUpClass(cls):
        cls.v = vt.load_verifier()
        cls.tmp = tempfile.mkdtemp(prefix="infergrade-study-runtime-")
        cls.container = os.path.join(cls.tmp, "container")
        vt.make_bundle(cls.container)
        cls.native = os.path.join(cls.tmp, "native")
        make_native_bundle(cls.native, cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def copy(self, source):
        target = tempfile.mkdtemp(dir=self.tmp)
        os.rmdir(target)
        shutil.copytree(source, target)
        return target

    def edit(self, root, relative, change):
        path = os.path.join(root, *relative.split("/"))
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        change(data)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def refused(self, root, reason, version=2):
        with self.assertRaises(self.v.Refusal) as caught:
            self.v.verify_bundle(root, commitment_version=version)
        self.assertEqual(caught.exception.reason, reason)

    def _evidence(self, root):
        def load(rel):
            with open(os.path.join(root, *rel.split("/")), encoding="utf-8") as handle:
                return json.load(handle)

        records = [load("results/%s.json" % p) for p in load("summary.json")["deployment_profiles"]]
        manifest = load("manifest.json")
        return load("summary.json")["bundle_id"], load("progress.json"), records, manifest["files"], load(
            "artifacts/receipts/runtime_receipt.json")



class StudyRuntimeBindingTests(_Bundles):
    def test_v1_is_unchanged_and_v2_must_be_chosen(self):
        for root in (self.container, self.native):
            with self.subTest(root=os.path.basename(root)):
                v1 = self.v.verify_bundle(root)
                self.assertEqual(v1["commitment_version"], study_capture.COMMITMENT_VERSION)
                self.assertNotIn("runtime_binding_state", v1)
                self.assertEqual(self.v.verify_bundle(root, commitment_version=1), v1)
                v2 = self.v.verify_bundle(root, commitment_version=2)
                self.assertEqual(v2["commitment_version"], study_capture.COMMITMENT_VERSION_V2)
                self.assertNotEqual(v2["study_commitment_sha256"], v1["study_commitment_sha256"])
                with self.assertRaises(self.v.Refusal) as caught:  # v1 retained digest never matches v2
                    self.v.verify_bundle(root, v1["study_commitment_sha256"], commitment_version=2)
                self.assertEqual(caught.exception.reason, "expected_digest_mismatch")
        with self.assertRaises(self.v.Refusal):
            self.v.verify_bundle(self.native, commitment_version=3)

    def test_native_bound_and_container_explicitly_unbound(self):
        self.assertEqual(self.v.verify_bundle(self.native, commitment_version=2)["runtime_binding_state"], "bound")
        self.assertEqual(self.v.verify_bundle(self.container, commitment_version=2)["runtime_binding_state"],
                         "not_bound")

    def test_native_missing_or_mismatched_attachments_are_refused(self):
        cases = [
            ("runtime_receipt_artifact_missing", "manifest.json", lambda d: d["files"].pop("runtime_receipt")),
            ("runtime_receipt_invalid", "results/batch_generation_v1.json",
             lambda d: d["execution"].pop("runtime_receipt")),
            ("runtime_receipt_invalid", "artifacts/receipts/runtime_receipt.json",
             lambda d: d["verification"].update(postrun="failed")),
            ("runtime_receipt_invalid", "artifacts/receipts/runtime_receipt.json",
             lambda d: d["files"][0].update(sha256="0" * 64)),
            # == in the upload check accepts 2.0 for 2; the binding is type-strict.
            ("runtime_receipt_mismatch", "results/batch_generation_v1.json",
             lambda d: d["execution"]["runtime_receipt"].update(
                 content_manifest_file_count=float(d["execution"]["runtime_receipt"]["content_manifest_file_count"]))),
            ("runtime_lock_mismatch", "progress.json", lambda d: d["runtime_lock"].update(runtime_build_id="1" * 64)),
            ("runtime_lock_mismatch", "progress.json", lambda d: d.pop("runtime_lock")),
            ("execution_mode_inconsistent", "results/interactive_chat_v1.json",
             lambda d: d["configuration"].update(backend_execution="container")),
        ]
        for reason, relative, change in cases:
            with self.subTest(reason=reason, relative=relative):
                root = self.copy(self.native)
                self.edit(root, relative, change)
                self.refused(root, reason)
                if reason == "runtime_lock_mismatch":
                    self.v.verify_bundle(root)  # v1 still ignores the runtime

    def test_container_with_runtime_evidence_is_refused_not_ignored(self):
        root = self.copy(self.container)
        with open(os.path.join(self.native, "results", "interactive_chat_v1.json"), encoding="utf-8") as handle:
            receipt = json.load(handle)["execution"]["runtime_receipt"]
        self.edit(root, "results/interactive_chat_v1.json", lambda d: d["execution"].update(runtime_receipt=receipt))
        self.refused(root, "runtime_receipt_unexpected")

    def test_receipt_from_another_bundle_is_not_owned(self):
        bundle_id, progress, records, files, receipt = self._evidence(self.native)
        binding = study_runtime.runtime_binding(bundle_id, progress, records, files, receipt)
        self.assertEqual((binding["state"], binding["lock_id_scheme"]), ("bound", "role_bound"))
        self.assertTrue(all(binding["verification"][k] == "passed" for k in ("prelaunch", "postrun")))
        with self.assertRaises(study_runtime.RuntimeBindingError) as caught:
            study_runtime.runtime_binding("qb_other_bundle", progress, records, files, receipt)
        self.assertEqual(caught.exception.reason, "runtime_lock_not_owned")

    def test_commitment_versions_never_cross(self):
        bundle_id, progress, records, files, receipt = self._evidence(self.native)
        binding = study_runtime.runtime_binding(bundle_id, progress, records, files, receipt)
        base = os.path.join(self.native, "artifacts", "capability", vt.KEY)

        def rows(name):
            with open(os.path.join(base, name), encoding="utf-8") as handle:
                return [json.loads(line) for line in handle]

        with open(os.path.join(base, "summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(os.path.join(self.native, "summary.json"), encoding="utf-8") as handle:
            request_summary = json.load(handle)
        selection = [c for c in request_summary["benchmark_selection"]["benchmark_checks"] if c["check_id"] == vt.KEY][0]
        args = (vt.SHA, summary, rows("predictions.jsonl"), rows("cases.jsonl"), selection, self.v.trusted_prediction_letter())
        v1 = study_capture.build_study_commitment(*args)
        v2 = study_capture.build_study_commitment(*args, binding)
        self.assertEqual(set(v2) - set(v1), {"runtime"})
        study_capture.verify_study_commitment(v1, *args)
        study_capture.verify_study_commitment(v2, *args, binding)
        for commitment, supplied, reason in ((v1, binding, "commitment_version_mismatch"),
                                             (v2, None, "commitment_version_mismatch"),
                                             (v2, dict(binding, runtime_build_id="2" * 64), "runtime_mismatch")):
            with self.subTest(reason=reason):
                with self.assertRaises(study_capture.StudyCommitmentError) as caught:
                    study_capture.verify_study_commitment(commitment, *args, supplied)
                self.assertEqual(caught.exception.reason, reason)


class BindingBoundaryTests(_Bundles):
    """C90b: exact binding shapes, false-like container values and version selectors."""

    def _commitment_args(self):
        base = os.path.join(self.native, "artifacts", "capability", vt.KEY)

        def rows(name):
            with open(os.path.join(base, name), encoding="utf-8") as handle:
                return [json.loads(line) for line in handle]

        with open(os.path.join(base, "summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(os.path.join(self.native, "summary.json"), encoding="utf-8") as handle:
            checks = json.load(handle)["benchmark_selection"]["benchmark_checks"]
        selection = [c for c in checks if c["check_id"] == vt.KEY][0]
        return (vt.SHA, summary, rows("predictions.jsonl"), rows("cases.jsonl"), selection,
                self.v.trusted_prediction_letter())

    def test_only_the_two_exact_binding_shapes_are_accepted(self):
        args = self._commitment_args()
        good = study_runtime.runtime_binding(*self._evidence(self.native))
        unbound = {"binding_version": study_runtime.BINDING_VERSION, "state": "not_bound",
                   "reason": "container_execution"}
        study_runtime.validated_binding(good)
        study_runtime.validated_binding(unbound)
        v2 = study_capture.build_study_commitment(*args, good)
        malformed = [
            {"state": "bound"}, {"state": "not_bound"}, dict(unbound, extra=1), dict(unbound, reason="other"),
            dict(good, extra=1), dict(good, state="not_bound"), dict(good, lock_id_scheme="other"),
            dict(good, runtime_build_id=good["runtime_build_id"].upper()), dict(good, runtime_lock_id=None),
            dict(good, locked_roles=tuple(good["locked_roles"])), dict(good, locked_roles=["cli", "cli"]),
            dict(good, locked_roles=["cli", "gpu"]), dict(good, verification=dict(good["verification"], postrun="failed")),
            dict(good, verification=dict(good["verification"], silent_substitution_allowed=0)),
            dict(good, binding_version="other"), [("state", "bound")], "bound",
        ]
        for binding in malformed:
            with self.subTest(binding=repr(binding)[:80]):
                with self.assertRaises(ValueError):
                    study_runtime.validated_binding(binding)
                for call in (lambda: study_capture.build_study_commitment(*args, binding),
                             lambda: study_capture.verify_study_commitment(v2, *args, binding)):
                    with self.assertRaises(study_capture.StudyCommitmentError) as caught:
                        call()
                    self.assertEqual(caught.exception.reason, "runtime_binding_invalid")

    def test_false_like_container_runtime_values_are_refused(self):
        for value in (False, 0, [], {}, None, ""):
            for relative, change in (
                    ("results/interactive_chat_v1.json", lambda d, x=value: d["execution"].update(runtime_receipt=x)),
                    ("progress.json", lambda d, x=value: d.update(runtime_lock=x)),
                    ("manifest.json", lambda d, x=value: d["files"].update(runtime_receipt=x))):
                with self.subTest(value=repr(value), relative=relative):
                    root = self.copy(self.container)
                    self.edit(root, relative, change)
                    self.refused(root, "runtime_receipt_unexpected")
        self.assertEqual(self.v.verify_bundle(self.container, commitment_version=2)["runtime_binding_state"],
                         "not_bound")  # the actual default (keys absent) still passes

    def test_false_like_native_values_are_refused(self):
        for value in (False, 0, [], {}, None):
            for relative, change, reason in (
                    ("results/batch_generation_v1.json",
                     lambda d, x=value: d["execution"].update(runtime_receipt=x), "runtime_receipt_invalid"),
                    ("progress.json", lambda d, x=value: d.update(runtime_lock=x), "runtime_lock_mismatch")):
                with self.subTest(value=repr(value), relative=relative):
                    root = self.copy(self.native)
                    self.edit(root, relative, change)
                    self.refused(root, reason)

    def test_non_integer_version_selectors_are_refused(self):
        for selector in (True, False, 2.0, "2", None, 0, 3):
            with self.subTest(selector=repr(selector)):
                with self.assertRaises(self.v.Refusal) as caught:
                    self.v.verify_bundle(self.container, commitment_version=selector)
                self.assertEqual(caught.exception.reason, "commitment_version_invalid")


class NativeRoleTests(_Bundles):
    """C90c: bound native evidence needs both cli and server (runtime_locks refuses to lock without them)."""

    def _without(self, role):
        """Native evidence rewritten in memory without one role, consistently: files, role_files, digests,
        compact copies, progress lock and a recomputed (owned) lock id, so only the role set differs."""
        import copy
        import hashlib
        bundle_id, progress, records, files, receipt = copy.deepcopy(self._evidence(self.native))
        if role is not None:
            for item in receipt["files"]:
                item["roles"] = [r for r in item["roles"] if r != role]
            receipt["role_files"] = [item for item in receipt["files"] if item["roles"]]
            receipt["locked_roles"] = [r for r in receipt["locked_roles"] if r != role]
            receipt["content_manifest_sha256"] = hashlib.sha256(json.dumps(
                receipt["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            receipt["runtime_lock_id"] = rl._lock_id(bundle_id, receipt["runtime_build_id"], receipt["locked_roles"],
                                                     rl._role_bindings(receipt["files"]))
            compact = {key: value for key, value in receipt.items() if key != "files"}
            for record in records:
                record["execution"]["runtime_receipt"] = copy.deepcopy(compact)
            for key in ("runtime_lock_id", "locked_roles"):
                progress["runtime_lock"][key] = copy.deepcopy(receipt[key])
        return bundle_id, progress, records, files, receipt

    def test_cli_and_server_are_required_for_bound_native_evidence(self):
        self.assertEqual(self._evidence(self.native)[4]["locked_roles"], ["cli", "perplexity", "server"])
        for omitted, expected in ((None, ["cli", "perplexity", "server"]), ("perplexity", ["cli", "server"])):
            with self.subTest(omitted=omitted):
                binding = study_runtime.runtime_binding(*self._without(omitted))
                self.assertEqual((binding["state"], binding["locked_roles"]), ("bound", expected))
                study_runtime.validated_binding(binding)
        for omitted in ("cli", "server"):
            with self.subTest(omitted=omitted):
                with self.assertRaises(study_runtime.RuntimeBindingError) as caught:
                    study_runtime.runtime_binding(*self._without(omitted))
                self.assertEqual(caught.exception.reason, "runtime_roles_incomplete")

    def test_commitment_boundary_rejects_incomplete_or_unordered_roles(self):
        good = study_runtime.runtime_binding(*self._evidence(self.native))
        args = BindingBoundaryTests._commitment_args(self)
        v2 = study_capture.build_study_commitment(*args, good)
        for roles in (["cli", "server"], ["cli", "perplexity", "server"]):
            study_runtime.validated_binding(dict(good, locked_roles=roles))
        for roles in (["cli", "perplexity"], ["perplexity", "server"], ["server", "cli"], ["cli", "server", "server"]):
            binding = dict(good, locked_roles=roles)
            with self.subTest(roles=roles):
                with self.assertRaises(ValueError):
                    study_runtime.validated_binding(binding)
                for call in (lambda: study_capture.build_study_commitment(*args, binding),
                             lambda: study_capture.verify_study_commitment(v2, *args, binding)):
                    with self.assertRaises(study_capture.StudyCommitmentError) as caught:
                        call()
                    self.assertEqual(caught.exception.reason, "runtime_binding_invalid")
        self.assertEqual(self.v.verify_bundle(self.native)["commitment_version"],
                         study_capture.COMMITMENT_VERSION)  # v1 unaffected


class EvidenceAgreementTests(_Bundles):
    """C92 (S68): role holders, typed role_files projection, lock version and maturity must agree."""

    def _rewrite(self, change_receipt=None, change_lock=None, legacy=False, rebuild_role_files=True):
        """Native evidence with consistent derived fields after a change: role_files (unless the change sets
        them itself), manifest digest, a recomputed owned lock id (role-bound unless legacy) and every compact
        copy."""
        import copy
        bundle_id, progress, records, files, receipt = copy.deepcopy(self._evidence(self.native))
        if change_receipt:
            change_receipt(receipt)
            if rebuild_role_files:
                receipt["role_files"] = [item for item in receipt["files"] if item["roles"]]
            receipt["content_manifest_sha256"] = rl._canonical_sha256(receipt["files"])
            receipt["runtime_lock_id"] = rl._lock_id(bundle_id, receipt["runtime_build_id"], receipt["locked_roles"],
                                                     None if legacy else rl._role_bindings(receipt["files"]))
            progress["runtime_lock"]["runtime_lock_id"] = receipt["runtime_lock_id"]
            compact = {key: value for key, value in receipt.items() if key != "files"}
            for record in records:
                record["execution"]["runtime_receipt"] = copy.deepcopy(compact)
        if change_lock:
            change_lock(progress["runtime_lock"])
        return bundle_id, progress, records, files, receipt

    def assert_refused(self, evidence, reason):
        with self.assertRaises(study_runtime.RuntimeBindingError) as caught:
            study_runtime.runtime_binding(*evidence)
        self.assertEqual(caught.exception.reason, reason)

    def test_two_files_claiming_one_role_are_refused(self):
        def duplicate_server(receipt):
            next(item for item in receipt["files"] if "server" not in item["roles"])["roles"].append("server")
        self.assert_refused(self._rewrite(duplicate_server), "runtime_role_holder_invalid")

    def test_one_file_may_hold_several_roles(self):
        def alias_server_to_cli(receipt):
            for item in receipt["files"]:
                if "server" in item["roles"]:
                    item["roles"].remove("server")
            next(item for item in receipt["files"] if "cli" in item["roles"])["roles"].append("server")
            for item in receipt["files"]:
                item["roles"].sort()
        binding = study_runtime.runtime_binding(*self._rewrite(alias_server_to_cli))
        self.assertEqual((binding["state"], binding["lock_id_scheme"]), ("bound", "role_bound"))

    def test_legacy_lock_id_still_binds(self):
        binding = study_runtime.runtime_binding(*self._rewrite(lambda receipt: None, legacy=True))
        self.assertEqual(binding["lock_id_scheme"], "legacy")

    def test_role_files_must_be_the_typed_projection_of_files(self):
        def keep_role_files(receipt):  # only the role_files copy changes; files keep the integer
            receipt["role_files"] = [dict(item) for item in receipt["files"] if item["roles"]]
            receipt["role_files"][0]["size_bytes"] = float(receipt["role_files"][0]["size_bytes"])
        self.assert_refused(self._rewrite(keep_role_files, rebuild_role_files=False), "runtime_receipt_mismatch")

    def test_progress_lock_version_and_maturity_must_agree(self):
        for label, change in (("maturity", lambda lock: lock.update(maturity="synthetic-conflict")),
                              ("lock_version false", lambda lock: lock.update(lock_version=False)),
                              ("lock_version other", lambda lock: lock.update(lock_version="infergrade_runtime_lock_v0")),
                              ("lock_version missing", lambda lock: lock.pop("lock_version")),
                              ("maturity missing", lambda lock: lock.pop("maturity"))):
            with self.subTest(label=label):
                self.assert_refused(self._rewrite(change_lock=change), "runtime_lock_mismatch")
        self.assertEqual(study_runtime.runtime_binding(*self._rewrite())["state"], "bound")

    def test_mutations_on_disk_are_refused_by_the_verifier(self):
        def duplicate_server(receipt):
            next(item for item in receipt["files"] if "server" not in item["roles"])["roles"].append("server")
        cases = (("runtime_role_holder_invalid", dict(change_receipt=duplicate_server)),
                 ("runtime_lock_mismatch", dict(change_lock=lambda lock: lock.update(maturity="synthetic-conflict"))))
        for reason, kwargs in cases:
            with self.subTest(reason=reason):
                root = self.copy(self.native)
                bundle_id, progress, records, files, receipt = self._rewrite(**kwargs)
                for record in records:
                    with open(os.path.join(root, "results", record["deployment"]["deployment_profile_id"] + ".json"),
                              "w", encoding="utf-8") as handle:
                        json.dump(record, handle)
                with open(os.path.join(root, "progress.json"), "w", encoding="utf-8") as handle:
                    json.dump(progress, handle)
                with open(os.path.join(root, *files["runtime_receipt"].split("/")), "w", encoding="utf-8") as handle:
                    json.dump(receipt, handle)
                self.refused(root, reason)
                self.v.verify_bundle(root)  # v1 is unaffected


if __name__ == "__main__":
    unittest.main()
