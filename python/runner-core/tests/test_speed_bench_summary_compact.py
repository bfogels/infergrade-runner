"""Compact bench summary: fits 80 columns, key results on the first 24 lines, limited rates under Details.

Mocked records only (test_speed_bench fixtures). Presentation only: no JSON, policy or execution change.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_speed_bench as t  # noqa: E402
import test_speed_bench_nonprimary as n  # noqa: E402

sb = t.sb
W = getattr(sb, "SUMMARY_WIDTH", 80)  # constant added by this change
PARTIAL = t.RUNTIME_LOG.replace("offloaded 23/23", "offloaded 20/23")
ONE_TOKEN_ROWS = "\n".join([
    t._ROW % (128, 1, 129, "0.079098", "1618.245728", "0.006200", "161.290323", "0.085298"),
    t._ROW % (256, 1, 257, "0.148579", "1722.989136", "0.006300", "158.730159", "0.154879"),
]) + "\n"


class CompactSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = os.path.join(self.tmp.name, "model.gguf")
        t.write_synthetic_gguf(self.model)

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, kind="primary", options=None, **overrides):
        rt = n.runtime(kind)
        opts = options or t.smoke_options(self.model, runtime_build_id=None if kind == "primary"
                                          else rt["identity"]["runtime_build_id"])
        return t.run_with(opts, t.default_runner(**overrides), rt)

    def cases(self):
        return {
            "catalog": self.record(),
            "explicit": self.record("explicit"),
            "rollback": self.record("rollback"),
            "partial": self.record(**{"measure-r": t.measure_ok(log=PARTIAL), "probe-r": t.probe_ok(log=PARTIAL)}),
            "flash_off_enabled": self.record(options=t.smoke_options(self.model, flash_attn="off")),
            "three_runs": self.record(options=t.smoke_options(self.model, repeat=3)),
            "one_token": self.one_token(),
        }

    def one_token(self):
        return self.record(options=t.smoke_options(self.model, depths=(256,), n_gen=1, repetitions=1, context=768),
                           **{"measure-r": t.measure_ok(stdout=ONE_TOKEN_ROWS)})

    def wrapped(self, record):
        before = copy.deepcopy(record)
        lines = sb.render_summary(record, width=W).splitlines()
        self.assertEqual(record, before)  # presentation only
        return lines

    def index(self, lines, prefix):
        return next(i for i, line in enumerate(lines) if line.startswith(prefix))

    def test_every_line_fits_80_columns_and_wrapping_keeps_all_text(self):
        for name, record in self.cases().items():
            with self.subTest(case=name):
                lines = self.wrapped(record)
                self.assertLessEqual(max(len(line) for line in lines), W, [x for x in lines if len(x) > W])
                logical = sb.render_summary(record)
                self.assertEqual(" ".join("\n".join(lines).split()), " ".join(logical.split()))
                for line in lines:  # continuation lines are indented under a label or under the table
                    self.assertFalse(line.startswith(" ") and not line.startswith("  "), line)

    def test_cli_prints_the_80_column_summary(self):
        def run(options, **kwargs):
            return t.run_with(options, t.default_runner(), **kwargs)

        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(sb.cli_main(t.bench_args(self.model, depths="256,512", n_gen=16, repetitions=2), run=run), 0)
        lines = out.getvalue().splitlines()
        self.assertTrue(lines[0].startswith("InferGrade bench (EXPERIMENTAL)"))
        self.assertLessEqual(max(len(line) for line in lines), W)
        self.assertTrue(any(line.startswith(" " * 14) for line in lines))

    def test_normal_case_key_results_within_24_lines(self):
        for name in ("catalog", "explicit", "rollback", "one_token"):
            with self.subTest(case=name):
                lines = self.wrapped(self.cases()[name])
                last_rate = max(i for i, line in enumerate(lines) if line.startswith(("  256 ", "  512 ")))
                self.assertLess(last_rate, 24, "\n".join(lines[:last_rate + 1]))  # rates by line 24
                head = lines[:24]
                self.assertTrue(any(line.startswith("Results") for line in head))
                self.assertTrue(any(line.startswith("Not measured") for line in head))
                self.assertLess(self.index(lines, "  filled tokens"), self.index(lines, "Device"))

    def test_limits_and_warnings_first_and_limited_rates_only_under_details(self):
        for name in ("partial", "flash_off_enabled"):
            with self.subTest(case=name):
                lines = self.wrapped(self.cases()[name])
                details = self.index(lines, "Details       Rates measured under the LIMIT lines")
                self.assertLess(self.index(lines, "LIMIT"), self.index(lines, "Measured"))
                for prefix in ("Your file", "Settings", "Context", "GPU offload"):
                    self.assertLess(self.index(lines, prefix), details, prefix)
                self.assertFalse(any(line.startswith(("  256 ", "  512 ", "Results")) for line in lines[:details]))
                self.assertGreater(self.index(lines, "  256 "), details)
                self.assertGreater(self.index(lines, "Load time"), self.index(lines, "  Prompt time"))

    def test_one_depth_one_token_control(self):
        record = self.one_token()
        self.assertEqual(record["settings"]["requested"]["n_gen"], 1)
        logical = sb.render_summary(record).splitlines()
        measured = logical[self.index(logical, "Measured")]
        self.assertIn("A prompt of 256 runtime-generated token ids, then 1 generated token per iteration.", measured)
        self.assertIn("1 repetition per length in one process.", measured)
        self.assertIn("Room for 1 output token.", "\n".join(logical))
        self.assertIn("  One measurement per depth.", logical)
        self.assertIn("Sample standard deviation is unavailable", "\n".join(logical))
        self.assertNotIn("+/-", "\n".join(logical))
        self.assertNotIn("for every depth", "\n".join(logical))

    def test_scope_warning_full_id_once_json_unchanged(self):
        record = self.record("explicit")
        build_id = record["runtime"]["runtime_build_id"]
        lines = self.wrapped(record)
        text = "\n".join(lines)
        self.assertTrue(lines[1].startswith("WARNING       This measurement applies only to this machine and build"))
        self.assertIn("build id %s (full id in the warning above)" % build_id[:12], " ".join(text.split()))
        self.assertEqual(text.count(build_id), 1)
        self.assertLess(text.index(build_id), text.index("  filled tokens"))
        self.assertGreater(self.index(lines, "Runtime"), self.index(lines, "  Prompt time"))
        self.assertEqual(record["warnings"][0], record["scope"]["statement"])  # record keeps the full statement
        self.assertIn(build_id, record["warnings"][0])

    def test_direct_sentences_without_semicolons_and_no_unsupported_claims(self):
        for name, record in self.cases().items():
            with self.subTest(case=name):
                text = sb.render_summary(record, width=W)
                self.assertNotIn(";", text)
                for phrase in ("cold", "empty cache", "recommend", "chat-ready", "needs ", "will fit", "identical",
                               "ttft", "parallel requests"):
                    self.assertNotIn(phrase, text.lower())

    def test_prompt_time_column_and_meaning(self):
        lines = sb.render_summary(self.record()).splitlines()
        self.assertTrue(lines[self.index(lines, "  filled tokens")].rstrip().endswith("prompt time (s)"))
        self.assertTrue(lines[self.index(lines, "  256 ")].rstrip().endswith("0.15"))
        self.assertEqual(lines[self.index(lines, "  Prompt time")].strip(),
                         "Prompt time is prompt processing only. It excludes generation and is not the time to first "
                         "visible text.")


if __name__ == "__main__":
    unittest.main()
