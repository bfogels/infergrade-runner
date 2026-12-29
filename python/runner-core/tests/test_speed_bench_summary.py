"""Bench summary presentation: plain-language scope, limits before figures, unreported settings kept apart.

Mocked records from the test_speed_bench fixtures only. render_summary is presentation; JSON is untouched.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_speed_bench as t  # noqa: E402
import test_speed_bench_nonprimary as n  # noqa: E402

sb = t.sb
NO_OFFLOAD = "\n".join(line for line in t.RUNTIME_LOG.splitlines() if "offloaded" not in line) + "\n"
NO_KV_FLASH = "\n".join(line for line in t.RUNTIME_LOG.splitlines()
                        if "K (" not in line and "flash attention" not in line.lower()) + "\n"
DETAIL_PREFIXES = ("Load time", "Memory", "Runtime bufs", "Machine", "Run 1", "Wall clock")


class SummaryPresentation(unittest.TestCase):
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

    def lines(self, record):
        return sb.render_summary(record).splitlines()

    def index(self, lines, prefix):
        return next(i for i, line in enumerate(lines) if line.startswith(prefix))

    def test_plain_language_block_states_what_was_measured(self):
        lines = self.lines(self.record())
        measured = lines[self.index(lines, "Measured")]
        self.assertIn("One synthetic sequence on this machine", measured)
        self.assertIn("Prompts of 256 and 512 runtime-generated token ids", measured)
        self.assertIn("then 16 generated tokens per iteration", measured)
        self.assertIn("2 repetitions per length in one process", measured)
        how = lines[self.index(lines, "  Prompt time")]  # compact layout: directly under the table
        self.assertIn("excludes generation and is not the time to first visible text", how)
        self.assertIn("No verdict on whether this file suits your use.", lines[self.index(lines, "Not measured")])

    def test_repeat_runs_are_described(self):
        lines = self.lines(self.record(options=t.smoke_options(self.model, repeat=3)))
        self.assertIn("2 repetitions per length in each of 3 separate runs", lines[self.index(lines, "Measured")])
        self.assertIn("median of the per-run means across 3 runs", "\n".join(lines))  # repeat basis kept

    def test_order_warnings_then_scope_then_figures_and_all_details_kept(self):
        lines = self.lines(self.record("explicit"))
        self.assertTrue(lines[1].startswith("WARNING       This measurement applies only to this machine"))
        table = self.index(lines, "  filled tokens")
        for prefix in ("Measured", "Not measured"):  # compact layout: scope first, then results, then setup
            self.assertLess(self.index(lines, prefix), table, prefix)
        self.assertLess(max(i for i, line in enumerate(lines) if line.startswith("WARNING")), self.index(lines, "Measured"))
        for prefix in ("Settings", "Context", "GPU offload") + DETAIL_PREFIXES:
            self.assertGreater(self.index(lines, prefix), table, prefix)

    def test_no_second_numeric_table_and_no_figures_in_the_plain_block(self):
        text = sb.render_summary(self.record())
        self.assertEqual(text.count("prompt tok/s"), 1)  # the table header only
        plain = [line for line in text.splitlines() if line.startswith(("Measured", "Not measured"))]
        self.assertFalse(any(re.search(r"\d+\.\d|1,7|159", line) for line in plain), plain)

    def test_no_unsupported_claims(self):
        text = sb.render_summary(self.record()).lower()
        for phrase in ("cold", "empty cache", "recommend", "comfortable", "chat-ready", "needs ", "will fit",
                       "identical", "ttft", "parallel requests"):
            self.assertNotIn(phrase, text)

    def test_confirmed_run_shows_results_without_limits(self):
        lines = self.lines(self.record())
        self.assertFalse(any(line.startswith("LIMIT") for line in lines))
        self.assertTrue(lines[self.index(lines, "  filled tokens") - 1].startswith("Results"))

    def test_limited_runs_flag_the_limit_before_any_rate(self):
        cases = {
            "context": dict(options=t.smoke_options(self.model, repeat=2),
                            **{"measure-r": t.measure_ok(stdout=t.with_contexts(768, 768, 1024, 1024, 1024))}),
            "partial": {"measure-r": t.measure_ok(log=t.RUNTIME_LOG.replace("offloaded 23/23", "offloaded 20/23")),
                        "probe-r": t.probe_ok(log=t.RUNTIME_LOG.replace("offloaded 23/23", "offloaded 20/23"))},
            "placement": dict(options=t.smoke_options(self.model, repeat=3),
                              **{"measure-r": t.measure_ok(log=NO_OFFLOAD), "probe-r": t.probe_ok(log=NO_OFFLOAD)}),
            "mismatch": {"measure-r": t.measure_ok(log=t.RUNTIME_LOG.replace("K (f16)", "K (q8_0)"))},
            "skipped": dict(options=t.smoke_options(self.model, depths=(256, 512, 4096))),
        }
        expected = {"context": "not confirmed equal across the tested depths", "partial": "Partial GPU offload",
                    "placement": "GPU placement was not confirmed", "mismatch": "settings different from the request",
                    "skipped": "Some requested depths were skipped"}
        for name, overrides in cases.items():
            with self.subTest(case=name):
                lines = self.lines(self.record(**overrides))
                limits = [i for i, line in enumerate(lines) if line.startswith("LIMIT")]
                self.assertTrue(limits, name)
                self.assertTrue(any(expected[name] in lines[i] for i in limits), [lines[i] for i in limits])
                table = self.index(lines, "  filled tokens")
                self.assertLess(max(limits), self.index(lines, "Your file"))
                self.assertTrue(lines[table - 1].startswith("Details"), lines[table - 1])

    def test_unreported_kv_and_flash_are_kept_apart(self):
        lines = self.lines(self.record(**{"measure-r": t.measure_ok(log=NO_KV_FLASH)}))
        i = self.index(lines, "Settings")
        self.assertNotIn("K/V", lines[i])
        self.assertNotIn("flash", lines[i])
        self.assertEqual(lines[i + 1].strip(), "Not reported by the runtime, so unconfirmed: K/V cache types "
                                               "(requested f16/f16), flash attention (requested auto).")
        reported = self.lines(self.record())
        j = self.index(reported, "Settings")
        self.assertIn("K/V f16/f16, flash attention enabled (requested auto)", reported[j])
        self.assertFalse(reported[j + 1].strip().startswith("Not reported"))

    def test_render_does_not_change_the_record(self):
        record = self.record(options=t.smoke_options(self.model, repeat=2))
        before = copy.deepcopy(record)
        sb.render_summary(record)
        self.assertEqual(record, before)

    def test_withheld_values_still_shown(self):
        record = self.record(options=t.smoke_options(self.model, repeat=2),
                             **{"measure-r": t.measure_ok(stdout=t.with_contexts(768, 768, 1024, 1024, 1024))})
        self.assertIn("withheld (context not confirmed)", sb.render_summary(record))


if __name__ == "__main__":
    unittest.main()
