"""First screen: the complete scope warning, the file before results, and spreads moved out of the rate table.

Mocked records only (test_speed_bench fixtures). Presentation only: no JSON, policy or execution change.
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
W = getattr(sb, "SUMMARY_WIDTH", 80)
ROW = re.compile(r"^  [0-9][0-9,]* +[0-9]")


def flat(text):
    return " ".join(text.split())


class FirstScreen(unittest.TestCase):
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

    def render(self, record, width=W):
        before = copy.deepcopy(record)
        text = sb.render_summary(record, width=width)
        self.assertEqual(record, before)  # presentation only
        return text

    def test_complete_scope_warning_before_figures_for_explicit_and_rollback(self):
        for kind, label in (("explicit", "an explicitly selected unpinned managed build"),
                            ("rollback", "the catalog rollback build")):
            with self.subTest(kind=kind):
                record = self.record(kind)
                statement = record["scope"]["statement"]
                self.assertEqual(record["warnings"][0], statement)
                text = self.render(record)
                lines = text.splitlines()
                self.assertTrue(lines[1].startswith("WARNING       "))
                self.assertIn(flat("WARNING " + statement), flat(text))  # verbatim, whitespace normalised
                self.assertIn(label, statement)
                first_rate = next(i for i, line in enumerate(lines) if ROW.match(line))
                warning_end = flat(text).index(flat("WARNING " + statement)) + len(flat("WARNING " + statement))
                self.assertLess(warning_end, flat(text).index(flat(lines[first_rate])))  # whole warning before figures
                build_id = record["runtime"]["runtime_build_id"]
                self.assertEqual(text.count(build_id), 1)
                self.assertIn("build id %s (full id in the warning above)" % build_id[:12], flat(text))
                self.assertLess(first_rate, 24)  # rates still by line 24

    def test_primary_keeps_short_id_without_pointer(self):
        text = self.render(self.record())
        build_id = self.record()["runtime"]["runtime_build_id"]
        self.assertIn("build id %s" % build_id[:12], text)
        self.assertNotIn(build_id, text)
        self.assertNotIn("full id in the warning above", text)

    def test_file_and_digest_before_results(self):
        for kind in ("primary", "explicit"):
            with self.subTest(kind=kind):
                record = self.record(kind)
                lines = self.render(record).splitlines()
                file_line = next(i for i, line in enumerate(lines) if line.startswith("Your file"))
                self.assertIn("%s, sha256 %s" % (record["file"]["filename"], record["file"]["sha256"][:16]), lines[file_line])
                self.assertLess(file_line, next(i for i, line in enumerate(lines) if line.startswith("Results")))
                self.assertLess(file_line, 24)

    def test_table_has_exact_rates_and_no_spread(self):
        record = self.record()
        lines = self.render(record, width=None).splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith("  filled tokens"))
        rows = [line for line in lines if ROW.match(line)]
        self.assertEqual(len(rows), len(record["measurements"]))
        for row, item in zip(rows, record["measurements"]):
            self.assertNotIn("+/-", row)
            self.assertEqual(row.split()[1:], [sb._fmt(item["pp_tokens_per_s"]), sb._fmt(item["tg_tokens_per_s"]),
                                               sb._fmt(item["prompt_processing_s"], 2)])
        self.assertNotIn("+/-", lines[header])
        self.assertEqual(sum(1 for line in lines if line.startswith("  filled tokens")), 1)  # one numeric table

    def test_spread_lines_name_basis_and_sample_size(self):
        within = self.render(self.record(), width=None)
        self.assertIn("Spread        256 filled: prompt +/- 13.3, generation +/- 1.4 tok/s, the sample standard "
                      "deviation of 2 repetitions in one process.", within)
        self.assertIn("              512 filled: prompt +/- 2.6, generation +/- 0.4 tok/s, the sample standard "
                      "deviation of 2 repetitions in one process.", within)
        runs = self.render(self.record(options=t.smoke_options(self.model, repeat=3)), width=None)
        self.assertIn("the sample standard deviation of those per-run means (3 separate runs).", runs)
        self.assertIn("256 filled per-run means: prompt min", runs)
        self.assertIn("generation min", runs)
        self.assertIn("Rates show the median of the per-run means across 3 runs.", runs)
        for text in (within, runs):
            spread = text.index("Spread")
            self.assertGreater(spread, text.index("Details"))
            self.assertGreater(spread, text.index("  Prompt time"))
            for phrase in ("reliable", "precise", "accurate", "stable", "trust"):
                self.assertNotIn(phrase, text[spread:spread + 600].lower())

    def test_single_measurement_and_limited_cases_keep_their_behaviour(self):
        rows = t.MEASURE_JSONL.strip().splitlines()
        one = self.render(self.record(options=t.smoke_options(self.model, repetitions=1),
                                      **{"measure-r": t.measure_ok("\n".join(rows[i] for i in (0, 1, 3)))}), width=None)
        self.assertIn("  One measurement per depth.", one)
        self.assertIn("Sample standard deviation is unavailable", one)
        self.assertNotIn("+/-", one)
        partial = t.RUNTIME_LOG.replace("offloaded 23/23", "offloaded 20/23")
        limited = self.render(self.record(**{"measure-r": t.measure_ok(log=partial), "probe-r": t.probe_ok(log=partial)}))
        lines = limited.splitlines()
        details = next(i for i, line in enumerate(lines) if line.startswith("Details       Rates measured"))
        self.assertFalse(any(ROW.match(line) for line in lines[:details]))
        self.assertLess(next(i for i, line in enumerate(lines) if line.startswith("LIMIT")),
                        next(i for i, line in enumerate(lines) if line.startswith("Your file")))
        self.assertGreater(limited.index("Spread"), limited.index("  Prompt time"))

    def test_no_blanket_checks_or_all_gpu_claim_and_80_columns(self):
        for record in (self.record(), self.record("explicit"), self.record("rollback")):
            text = self.render(record)
            self.assertLessEqual(max(len(line) for line in text.splitlines()), W)
            head = "\n".join(text.splitlines()[:24]).lower()
            for phrase in ("checks passed", "all checks", "all layers on the gpu", "verified"):
                self.assertNotIn(phrase, head)


if __name__ == "__main__":
    unittest.main()
