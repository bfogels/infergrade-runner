"""Bench with a build that is not the catalog pin (explicit unpinned managed build or catalog rollback).

Synthetic controls only, reusing the test_speed_bench fixtures: no model, runtime, network or install.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_speed_bench as t  # noqa: E402

sb = t.sb
PRIMARY_ID, EXPLICIT_ID, ROLLBACK_ID = "a" * 64, "b" * 64, "c" * 64


def runtime(kind):
    rt = t.fake_runtime(pinned=kind == "primary")
    identity = rt["identity"]
    identity["selection_basis"] = {"primary": "active_signed_catalog", "explicit": "explicit_managed_build_unpinned",
                                   "rollback": "catalog_rollback"}[kind]
    identity["runtime_build_id"] = {"primary": PRIMARY_ID, "explicit": EXPLICIT_ID, "rollback": ROLLBACK_ID}[kind]
    return rt


def rows_with(fn):
    lines = t.MEASURE_JSONL.splitlines()
    return "\n".join(fn(i, line) for i, line in enumerate(lines)) + "\n"


class NonprimaryBench(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = os.path.join(self.tmp.name, "model.gguf")
        t.write_synthetic_gguf(self.model)

    def tearDown(self):
        self.tmp.cleanup()

    def bench(self, kind, rt=None, **overrides):
        runner = t.default_runner(**overrides)
        rt = rt or runtime(kind)
        options = t.smoke_options(self.model, runtime_build_id=None if kind == "primary"
                                  else rt["identity"]["runtime_build_id"])
        return t.run_with(options, runner, rt), runner

    def refused(self, kind, fragment, rt=None, calls=None, **overrides):
        runner = t.default_runner(**overrides)
        rt = rt or runtime(kind)
        options = t.smoke_options(self.model, runtime_build_id=rt["identity"]["runtime_build_id"])
        with self.assertRaises(sb.BenchError) as ctx:
            t.run_with(options, runner, rt)
        self.assertIn(fragment, str(ctx.exception))
        if calls is not None:
            self.assertEqual(len(runner.calls), calls)
        return runner

    # --- genuine matching cases are preserved --------------------------------------------------------

    def test_primary_is_unchanged(self):
        record, runner = self.bench("primary")
        self.assertNotIn("scope", record)
        self.assertFalse(any(w.startswith("This measurement applies only") for w in record["warnings"]))
        self.assertIn("build id %s" % PRIMARY_ID[:12], sb.render_summary(record))
        self.assertNotIn(PRIMARY_ID, sb.render_summary(record))

    def test_explicit_unpinned_genuine_match_completes_with_scope(self):
        record, runner = self.bench("explicit")
        self.assertEqual(record["status"], "complete")
        scope = record["scope"]
        self.assertEqual((scope["own_machine_only"], scope["not_the_catalog_pin"], scope["catalog_rollback"]),
                         (True, True, False))
        self.assertEqual(scope["comparable_only_with_runtime_build_id"], EXPLICIT_ID)
        self.assertFalse(scope["pool_rank_or_join_with_other_builds"])
        self.assertEqual(record["warnings"][0], scope["statement"])
        summary = sb.render_summary(record).splitlines()
        # The complete scope warning comes first with the full id; Runtime gives the short id and points up.
        self.assertTrue(summary[1].startswith("WARNING       This measurement applies only to this machine and build %s" % EXPLICIT_ID))
        self.assertIn("build id %s (full id in the warning above)" % EXPLICIT_ID[:12], "\n".join(summary))
        self.assertEqual("\n".join(summary).count(EXPLICIT_ID), 1)

    def test_rollback_is_distinct_even_with_the_same_release_label(self):
        record, _ = self.bench("rollback")
        primary, _ = self.bench("primary")
        self.assertEqual(record["runtime"]["build"], primary["runtime"]["build"])  # same label b10069
        self.assertTrue(record["scope"]["catalog_rollback"])
        self.assertEqual(record["scope"]["comparable_only_with_runtime_build_id"], ROLLBACK_ID)
        self.assertIn("the catalog rollback build", record["scope"]["statement"])
        self.assertIn("even one with the same release label", record["scope"]["statement"])
        self.assertNotEqual(record["runtime"]["runtime_build_id"], primary["runtime"]["runtime_build_id"])

    def test_missing_context_reports_still_complete_for_nonprimary(self):
        stdout = t.MEASURE_JSONL.replace('"n_kv_max": 768, ', "")
        record, _ = self.bench("explicit", **{"measure-r": t.measure_ok(stdout=stdout)})
        self.assertEqual(record["context"]["state"], sb.CONTEXT_NOT_CONFIRMED)  # missing, not contradictory
        self.assertIn("scope", record)

    # --- positive version agreement before probe ------------------------------------------------------

    def test_unknown_version_refused_before_probe(self):
        for kind in ("explicit", "rollback"):
            self.refused(kind, "reported no parseable version", calls=1,
                         version=sb.ChildResult(0, "no version", "", 0.05))

    def test_version_without_commit_refused_before_probe(self):
        self.refused("explicit", "version line has no commit", calls=1,
                     version=sb.ChildResult(0, "version: 10069", "", 0.05))

    def test_missing_release_label_refused_before_probe(self):
        rt = runtime("rollback")
        rt["identity"]["build"] = None
        self.refused("rollback", "no numbered release label", rt=rt, calls=1)

    def test_contradicting_version_refused(self):
        self.refused("explicit", "the bench tool reports build 20000", calls=1,
                     version=sb.ChildResult(0, "version: 20000 (abcd1234)", "", 0.05))

    def test_primary_unknown_version_still_completes_with_warning(self):
        record, _ = self.bench("primary", version=sb.ChildResult(0, "no version", "", 0.05))
        self.assertIsNone(record["runtime"]["version_reported"]["matches_release"])
        self.assertIn("Could not compare the bench tool version with the managed package release.", record["warnings"])

    # --- confirmed workload mismatches and contradictory context --------------------------------------

    def test_confirmed_kv_cache_mismatch_refused_for_nonprimary(self):
        log = t.RUNTIME_LOG.replace("K (f16)", "K (q8_0)")
        self.refused("explicit", "cache_types: requested ['f16', 'f16'], reported ['q8_0', 'f16']",
                     **{"measure-r": t.measure_ok(log=log)})
        record, _ = self.bench("primary", **{"measure-r": t.measure_ok(log=log)})
        self.assertEqual(record["settings"]["mismatches"][0]["setting"], "cache_types")  # primary unchanged

    def test_json_and_log_context_contradiction_refused_for_nonprimary(self):
        stdout = t.MEASURE_JSONL.replace('"n_kv_max": 768', '"n_kv_max": 1024')
        self.refused("rollback", "disagree on the allocated context", **{"measure-r": t.measure_ok(stdout=stdout)})
        record, _ = self.bench("primary", **{"measure-r": t.measure_ok(stdout=stdout)})
        self.assertEqual(record["context"]["state"], sb.CONTEXT_NOT_CONFIRMED)  # primary unchanged

    def test_differing_contexts_across_depths_refused_for_nonprimary(self):
        stdout = rows_with(lambda i, line: line.replace('"n_kv_max": 768', '"n_kv_max": 1024') if i >= 3 else line)
        self.refused("explicit", "different allocated contexts", **{"measure-r": t.measure_ok(stdout=stdout)})

    def test_confirmed_allocated_context_mismatch_refused_for_nonprimary(self):
        stdout = t.MEASURE_JSONL.replace('"n_kv_max": 768', '"n_kv_max": 1024')
        log = t.RUNTIME_LOG.replace("n_ctx         = 768", "n_ctx         = 1024")
        self.refused("explicit", "allocated_context: requested 768, reported 1024",
                     **{"measure-r": t.measure_ok(stdout=stdout, log=log)})

    def test_partial_json_does_not_mask_a_different_context(self):
        stdout = rows_with(lambda i, line: line.replace('"n_kv_max": 768, ', "") if i < 3
                           else line.replace('"n_kv_max": 768', '"n_kv_max": 1024'))
        log = t.RUNTIME_LOG.replace("n_ctx         = 768", "n_ctx         = 1024")
        self.refused("explicit", "allocated context of 1024", **{"measure-r": t.measure_ok(stdout=stdout, log=log)})

    def test_conflicting_logs_without_json_context(self):
        stdout = t.MEASURE_JSONL.replace('"n_kv_max": 768, ', "")
        log = t.RUNTIME_LOG + "llama_context: n_ctx         = 1024\n"
        self.refused("rollback", "different allocated contexts", **{"measure-r": t.measure_ok(stdout=stdout, log=log)})

    def test_explicit_flash_attention_choice_must_match_runtime(self):
        rt = runtime("explicit")
        options = t.smoke_options(self.model, runtime_build_id=EXPLICIT_ID, flash_attn="off")
        with self.assertRaisesRegex(sb.BenchError, "Requested Flash Attention disabled"):
            t.run_with(options, t.default_runner(), rt)

    def test_conflicting_cache_and_flash_logs_are_refused_in_either_order(self):
        log = t.RUNTIME_LOG
        for before, after in (("K (f16)", "K (q8_0)"), ("Attention enabled", "Attention disabled")):
            line = next(s for s in log.splitlines(True) if before in s).replace(before, after)
            for kind in ("explicit", "rollback"):
                for reported in (line + log, log + line):
                    with self.subTest(setting=before, kind=kind, first=reported.startswith(line)):
                        self.refused(kind, "conflicting values", **{"measure-r": t.measure_ok(log=reported)})
            record, _ = self.bench("primary", **{"measure-r": t.measure_ok(log=line + log)})
            self.assertEqual(record["status"], "complete")

    def test_duplicate_or_absent_settings_do_not_count_as_conflicts(self):
        sparse = "".join(line for line in t.RUNTIME_LOG.splitlines(True)
                         if "K (" not in line and "Attention" not in line)
        for log in (sparse, t.RUNTIME_LOG * 2):
            record, _ = self.bench("explicit", **{"measure-r": t.measure_ok(log=log)})
            self.assertEqual(record["status"], "complete")

    def test_unsupported_flag_still_stops_at_probe(self):
        self.refused("explicit", "load probe", **{"probe-r": sb.ChildResult(1, "", "unsupported flag", 0.1)})

    def test_only_the_verified_tool_is_executed(self):
        _, runner = self.bench("rollback")
        self.assertTrue(all(call["command"][0] == "/opt/fake-runtime/llama-batched-bench" for call in runner.calls))


if __name__ == "__main__":
    unittest.main()
