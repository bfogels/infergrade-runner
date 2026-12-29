"""Batch sizes and requested versus resolved Flash Attention in bench summaries.

Mocked records only (test_speed_bench fixtures). Presentation only: no JSON, policy or execution change.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_speed_bench as t  # noqa: E402
import test_speed_bench_nonprimary as n  # noqa: E402

sb = t.sb
NO_FLASH = "\n".join(line for line in t.RUNTIME_LOG.splitlines() if "flash attention" not in line.lower()) + "\n"
FLASH_DISABLED = t.RUNTIME_LOG.replace("Flash Attention enabled", "Flash Attention disabled")


class SummarySettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = os.path.join(self.tmp.name, "model.gguf")
        t.write_synthetic_gguf(self.model)

    def tearDown(self):
        self.tmp.cleanup()

    def summary(self, rows=t.MEASURE_JSONL, log=t.RUNTIME_LOG, **options):
        record = t.run_with(t.smoke_options(self.model, **options),
                            t.default_runner(**{"measure-r": t.measure_ok(stdout=rows, log=log)}), n.runtime("primary"))
        before = copy.deepcopy(record)
        text = sb.render_summary(record)
        self.assertEqual(record, before)  # presentation only
        return record, text.splitlines()

    def settings(self, lines):
        i = next(k for k, line in enumerate(lines) if line.startswith("Settings"))
        unconfirmed = lines[i + 1].strip() if lines[i + 1].strip().startswith("Not reported") else ""
        return lines[i], unconfirmed

    def limits(self, lines):
        return [line for line in lines if line.startswith("LIMIT")]

    def heading(self, lines):
        table = next(k for k, line in enumerate(lines) if line.startswith("  filled tokens"))
        return lines[table - 1].split()[0]

    # --- batch and microbatch independently ------------------------------------------------------

    def test_only_microbatch_missing(self):
        for batch, mismatch in ((2048, False), (1024, True)):
            with self.subTest(batch=batch):
                rows = t.MEASURE_JSONL.replace('"n_ubatch": 512, ', "").replace('"n_batch": 2048', '"n_batch": %d' % batch)
                record, lines = self.summary(rows=rows)
                shown, unconfirmed = self.settings(lines)
                self.assertIn("batch %d" % batch, shown)
                self.assertNotIn("microbatch", shown)
                self.assertIn("microbatch (requested 512)", unconfirmed)
                self.assertNotIn("batch (requested", unconfirmed.replace("microbatch (requested", ""))
                self.assertEqual(bool(record["settings"]["mismatches"]), mismatch)
                self.assertEqual(any("different from the request" in x for x in self.limits(lines)), mismatch)

    def test_only_batch_missing(self):
        for ubatch, mismatch in ((512, False), (256, True)):
            with self.subTest(ubatch=ubatch):
                rows = t.MEASURE_JSONL.replace('"n_batch": 2048, ', "").replace('"n_ubatch": 512', '"n_ubatch": %d' % ubatch)
                record, lines = self.summary(rows=rows)
                shown, unconfirmed = self.settings(lines)
                self.assertIn("microbatch %d" % ubatch, shown)
                self.assertIn("batch (requested 2048)", unconfirmed)
                self.assertNotIn("microbatch (requested", unconfirmed)
                self.assertEqual(bool(record["settings"]["mismatches"]), mismatch)

    def test_both_reported_and_both_missing(self):
        _, lines = self.summary()
        shown, unconfirmed = self.settings(lines)
        self.assertIn("batch 2048, microbatch 512", shown)
        self.assertEqual(unconfirmed, "")
        rows = t.MEASURE_JSONL.replace('"n_batch": 2048, ', "").replace('"n_ubatch": 512, ', "")
        _, lines = self.summary(rows=rows)
        _, unconfirmed = self.settings(lines)
        self.assertIn("batch (requested 2048), microbatch (requested 512)", unconfirmed)

    # --- requested versus resolved flash attention -----------------------------------------------

    def test_explicit_opposite_flash_is_a_limit_before_figures(self):
        cases = ((dict(flash_attn="off"), t.RUNTIME_LOG, "requested off but the runtime reported it enabled",
                  "flash attention enabled (requested off)"),
                 (dict(flash_attn="on"), FLASH_DISABLED, "requested on but the runtime reported it disabled",
                  "flash attention disabled (requested on)"))
        for options, log, limit, shown_text in cases:
            with self.subTest(options=options):
                _, lines = self.summary(log=log, **options)
                shown, _ = self.settings(lines)
                self.assertIn(shown_text, shown)
                self.assertTrue(any(limit in x for x in self.limits(lines)), self.limits(lines))
                self.assertEqual(self.heading(lines), "Details")

    def test_auto_missing_and_consistent_flash_are_not_limits(self):
        cases = ((dict(flash_attn="auto"), t.RUNTIME_LOG, "flash attention enabled (requested auto)", ""),
                 (dict(flash_attn="auto"), FLASH_DISABLED, "flash attention disabled (requested auto)", ""),
                 (dict(flash_attn="off"), NO_FLASH, None, "flash attention (requested off)"),
                 (dict(flash_attn="on"), t.RUNTIME_LOG, "flash attention enabled (requested on)", ""),
                 (dict(flash_attn="off"), FLASH_DISABLED, "flash attention disabled (requested off)", ""))
        for options, log, shown_text, unconfirmed_text in cases:
            with self.subTest(options=options, resolved=log == FLASH_DISABLED, missing=log == NO_FLASH):
                _, lines = self.summary(log=log, **options)
                shown, unconfirmed = self.settings(lines)
                if shown_text:
                    self.assertIn(shown_text, shown)
                else:
                    self.assertNotIn("flash", shown)
                    self.assertIn(unconfirmed_text, unconfirmed)
                self.assertFalse(any("Flash attention was requested" in x for x in self.limits(lines)))
                self.assertEqual(self.heading(lines), "Results")


if __name__ == "__main__":
    unittest.main()
