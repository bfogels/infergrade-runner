"""Experimental quant divergence wrapper (infergrade.quant_divergence).

Every run here uses a scripted stand-in for llama-perplexity that writes a real probabilities-file layout and
prints the summary format of the pinned llama.cpp build. No model, runtime or network; all records are synthetic.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from infergrade import quant_divergence as qd
import own_python

MARKER = "SECRET-CORPUS-TEXT-123"
VOCAB = 300

# Printed by llama-perplexity --kl-divergence at the pinned llama.cpp revision (tools/perplexity/perplexity.cpp).
SUMMARY = """
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              \u0394p RMS            Same top p
   1     301.1234 \u00b1   12.3456       0.01234 \u00b1    0.00456       0.01500 \u00b1    0.00100     3.210 \u00b1  0.210 %    91.373 \u00b1  1.760 %

====== Perplexity statistics ======
Mean PPL(Q)                   : 301.123400 \u00b1  12.345600
Mean PPL(base)                : 297.430000 \u00b1  12.100000
Cor(ln(PPL(Q)), ln(PPL(base))):  99.52%
Mean ln(PPL(Q)/PPL(base))     :   0.012340 \u00b1   0.004560
Mean PPL(Q)/PPL(base)         :   1.012416 \u00b1   0.004617
Mean PPL(Q)-PPL(base)         :   3.693400 \u00b1   1.380000

====== KL divergence statistics ======
Mean    KLD:   0.015000 \u00b1   0.001000
Maximum KLD:   1.250000
99.9%   KLD:   0.900000
99.0%   KLD:   0.210000
95.0%   KLD:   0.060000
90.0%   KLD:   0.035000
Median  KLD:   0.007000
10.0%   KLD:   0.000300
 5.0%   KLD:   0.000100
 1.0%   KLD:   0.000010
 0.1%   KLD:  -0.000002
Minimum KLD:  -0.000010

====== Token probability statistics ======
Mean    \u0394p: -0.120 \u00b1 0.050 %
Maximum \u0394p: 45.100%
99.9%   \u0394p: 30.000%
99.0%   \u0394p: 11.000%
95.0%   \u0394p:  4.500%
90.0%   \u0394p:  2.500%
75.0%   \u0394p:  0.500%
Median  \u0394p: -0.000%
25.0%   \u0394p: -0.700%
10.0%   \u0394p: -2.900%
 5.0%   \u0394p: -5.000%
 1.0%   \u0394p: -12.000%
 0.1%   \u0394p: -33.000%
Minimum \u0394p: -51.000%
RMS \u0394p    :  3.210 \u00b1 0.210 %
Same top p: 91.373 \u00b1 1.760 %
"""

# A model file here is a small text file: "vocab=<n>" and "mode=<behaviour>" drive the stand-in.
FAKE_TOOL = r'''#!%(python)s
import os, struct, sys
args = sys.argv[1:]
if "--version" in args:
    sys.stderr.write("version: 1 (fake0)\nbuilt with a test\n")
    sys.exit(0)
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
path = opt("-m")
if open(path, "rb").read(4) == b"GGUF":
    path += ".fake"  # a real GGUF header on disk; the stand-in's behaviour is beside it
model = dict(line.split("=", 1) for line in open(path).read().split())
quiet = any(key.startswith("LLAMA_") for key in os.environ)  # a variable that would silence error lines
vocab, mode = int(model["vocab"]), model.get("mode", "ok")
out, ctx = opt("--kl-divergence-base"), int(opt("-c"))
if mode == "fail":
    sys.stderr.write("error: unable to load model\n")
    sys.exit(1)
if "--kl-divergence" not in args:
    text = open(opt("-f"), "rb").read()
    chunks = min(int(opt("--chunks")), len(text) // ctx)
    if chunks < 1:
        sys.stderr.write("you need at least %%d tokens\n" %% (2 * ctx))
        sys.exit(0)
    row = 2 * ((vocab + 1) // 2) + 4
    with open(out, "wb") as handle:
        handle.write(b"_logits_" + struct.pack("<Iii", ctx, vocab, chunks))
        handle.write(struct.pack("<%%di" %% (ctx * chunks), *[b %% vocab for b in text[:ctx * chunks]]))
        handle.write(bytes(chunks * (ctx - 1 - ctx // 2) * row * 2))
    sys.exit(0)
header = open(out, "rb").read(20)
saved_ctx, saved_vocab, _ = struct.unpack("<Iii", header[8:])
if saved_vocab != vocab and not quiet:
    sys.stderr.write("kl_divergence: inconsistent vocabulary (%%d vs %%d)\n" %% (saved_vocab, vocab))
summary = open(%(summary)r, encoding="utf-8").read()
if mode == "nosummary":
    summary = summary.split("====== Perplexity")[0]
if mode == "early":
    summary = "general.description str = Mean    KLD:   0.000001 \u00b1   0.000001\n" + summary
if mode == "twice":
    summary += "Mean    KLD:   0.500000 \u00b1   0.001000\n"
if mode == "negative":
    summary = summary.replace("Maximum KLD:   1.250000", "Maximum KLD:  -5.000000")
if mode == "disorder":
    summary = summary.replace("99.0%%   KLD:   0.210000", "99.0%%   KLD:   0.950000")
if mode == "nan":
    summary = summary.replace("Mean    KLD:   0.015000", "Mean    KLD:        nan")
sys.stdout.buffer.write(summary.encode("utf-8"))
'''


@unittest.skipIf(os.name == "nt", "the scripted stand-in is a POSIX executable")
class QuantDivergenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        (self.dir / "summary.txt").write_text(SUMMARY, encoding="utf-8")
        self.tool = self.make_tool("llama-perplexity")
        self.corpus = self.dir / "text.txt"
        self.corpus.write_bytes((MARKER + " ").encode("ascii") * 400)
        self.reference_model = self.model("model-F16.gguf")
        self.quant = self.model("model-Q4_K_M.gguf", note="smaller")
        self.logits = str(self.dir / "ref.logits")

    def make_tool(self, name, comment=""):
        path = self.dir / name
        path.write_text(FAKE_TOOL % {"python": own_python.LINE, "summary": str(self.dir / "summary.txt")} + comment)
        path.chmod(0o755)
        return str(path)

    def model(self, name, vocab=VOCAB, mode="ok", note=""):
        path = self.dir / name
        path.write_text("vocab=%d mode=%s note=%s\n" % (vocab, mode, note or name))
        return str(path)

    def gguf_model(self, name, tokens, vocab=VOCAB):
        """A real GGUF header declaring `tokens` tokens; the stand-in behaves as a `vocab`-token model."""
        path = self.dir / name
        key = b"tokenizer.ggml.tokens"
        path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key
                         + struct.pack("<IIQ", 9, 8, tokens) + struct.pack("<Q", 0) * tokens)
        (self.dir / (name + ".fake")).write_text("vocab=%d mode=ok note=%s\n" % (vocab, name))
        return str(path)

    def reference(self, **overrides):
        options = dict(context_tokens=64, chunks=8, perplexity_path=self.tool, synthetic=True)
        options.update(overrides)
        return qd.save_reference(self.reference_model, str(self.corpus), self.logits, **options)

    def compare(self, model, out, **overrides):
        options = dict(perplexity_path=self.tool)
        options.update(overrides)
        return qd.compare(self.logits, model, str(self.dir / out), **options)

    def refused(self, reason, call, *args, **kwargs):
        with self.assertRaises(qd.DivergenceError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.reason, reason)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = qd.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_reference_identity_describes_the_saved_file(self):
        identity = self.reference()
        logits = identity["logits"]
        self.assertEqual((logits["context_tokens"], logits["chunks"], logits["vocabulary_size"]), (64, 8, VOCAB))
        self.assertEqual(logits["scored_tokens"], 8 * 31)
        self.assertEqual(logits["size_bytes"], os.path.getsize(self.logits))
        self.assertEqual(json.loads(Path(self.logits + ".json").read_text()), identity)
        self.assertEqual(qd.load_reference(self.logits), identity)

    def test_compare_records_the_tool_summary_and_marks_the_self_control(self):
        self.reference()
        control = self.compare(self.reference_model, "f16.json")
        record = self.compare(self.quant, "q4.json")
        self.assertEqual(control["role"], "self_control")
        self.assertEqual(record["role"], "candidate")
        stats = record["statistics"]
        self.assertEqual(stats["same_top_token_pct"], 91.373)
        self.assertEqual(stats["same_top_token_pct_uncertainty"], 1.76)
        self.assertEqual((stats["kld_mean"], stats["kld_mean_uncertainty"]), (0.015, 0.001))
        self.assertEqual((stats["kld_median"], stats["kld_p90"], stats["kld_p95"], stats["kld_p99"],
                          stats["kld_p999"], stats["kld_max"]), (0.007, 0.035, 0.06, 0.21, 0.9, 1.25))
        self.assertEqual(stats["probability_shift_rms_pct"], 3.21)
        self.assertEqual((stats["perplexity_candidate"], stats["perplexity_reference"]), (301.1234, 297.43))
        self.assertEqual(stats["perplexity_log_ratio"], 0.01234)
        self.assertEqual(json.loads((self.dir / "q4.json").read_text()), record)
        self.assertEqual(record["scored_tokens"], 8 * 31)

    def test_records_carry_no_text_or_paths(self):
        self.reference()
        self.compare(self.quant, "q4.json")
        for name in ("ref.logits.json", "q4.json"):
            saved = (self.dir / name).read_text()
            self.assertNotIn(MARKER, saved)
            self.assertNotIn(str(self.dir), saved)

    def test_read_groups_by_reference_and_says_when_the_control_is_missing(self):
        self.reference()
        self.compare(self.quant, "q4.json")
        code, out, _ = self.run_cli("read", str(self.dir / "q4.json"))
        self.assertEqual(code, 0)
        self.assertIn("No self-comparison is among the records shown", out)
        self.assertIn("[synthetic]", out)
        self.assertIn("Synthetic check, not a measurement.", out)
        self.assertTrue(out.rstrip().endswith(qd.QUALITY))
        self.compare(self.reference_model, "f16.json")
        code, out, _ = self.run_cli("read", str(self.dir / "q4.json"), str(self.dir / "f16.json"), "--json")
        result = json.loads(out)
        self.assertEqual(len(result["groups"]), 1)
        group = result["groups"][0]
        self.assertTrue(group["self_control_recorded"])
        self.assertEqual([row["candidate"]["label"] for row in group["rows"]],
                         sorted((r["candidate"]["label"] for r in group["rows"]),
                                key=lambda label: -os.path.getsize(str(self.dir / label))))

    def test_different_references_are_never_tabulated_together(self):
        self.reference()
        first = self.compare(self.quant, "a.json")
        self.logits = str(self.dir / "other.logits")
        self.reference(chunks=4)
        second = self.compare(self.quant, "b.json")
        self.assertNotEqual(first["reference_key"], second["reference_key"])
        self.assertEqual(len(qd.derive([first, second])["groups"]), 2)

    def test_the_same_file_twice_against_one_reference_is_refused(self):
        self.reference()
        record = self.compare(self.quant, "a.json")
        self.refused("record_invalid", qd.derive, [record, dict(record)])

    def test_vocabulary_mismatch_is_refused_although_the_tool_keeps_printing(self):
        self.reference()
        other = self.model("other-model.gguf", vocab=VOCAB + 2)
        self.refused("vocabulary_mismatch", self.compare, other, "x.json")
        self.assertFalse((self.dir / "x.json").exists())

    def test_mismatch_refusal_survives_an_environment_that_silences_the_tool(self):
        self.reference()
        other = self.model("other-model.gguf", vocab=VOCAB + 2)
        os.environ["LLAMA_ARG_LOG_VERBOSITY"] = "0"
        self.addCleanup(os.environ.pop, "LLAMA_ARG_LOG_VERBOSITY", None)
        os.environ["GGML_METAL_FUSION_DISABLE"] = "1"
        self.addCleanup(os.environ.pop, "GGML_METAL_FUSION_DISABLE", None)
        scrubbed = qd._tool_environment()
        self.assertNotIn("LLAMA_ARG_LOG_VERBOSITY", scrubbed)
        self.assertNotIn("GGML_METAL_FUSION_DISABLE", scrubbed)
        self.assertEqual(scrubbed.get("PATH"), os.environ.get("PATH"))
        self.refused("vocabulary_mismatch", self.compare, other, "x.json")

    def test_a_gguf_declaring_another_vocabulary_is_refused_without_the_tool_saying_so(self):
        self.reference()
        self.assertEqual(qd.read_gguf_vocabulary_size(self.gguf_model("same.gguf", VOCAB)), VOCAB)
        self.assertIsNone(qd.read_gguf_vocabulary_size(self.quant))
        self.assertEqual(self.compare(self.gguf_model("ok.gguf", VOCAB), "ok.json")["role"], "candidate")
        # The stand-in sees a matching vocabulary and prints a clean summary; the header check still refuses.
        self.refused("vocabulary_mismatch", self.compare, self.gguf_model("other.gguf", VOCAB + 2), "x.json")
        self.assertFalse((self.dir / "x.json").exists())

    def test_only_the_statistics_section_is_read_and_each_line_once(self):
        self.reference()
        record = self.compare(self.model("early.gguf", mode="early"), "early.json")
        self.assertEqual(record["statistics"]["kld_mean"], 0.015)
        self.refused("summary_missing", self.compare, self.model("twice.gguf", mode="twice"), "twice.json")
        self.refused("summary_out_of_range", self.compare, self.model("neg.gguf", mode="negative"), "neg.json")
        self.refused("summary_out_of_range", self.compare, self.model("dis.gguf", mode="disorder"), "dis.json")
        # The self-comparison's slightly negative zero stays legal.
        control = SUMMARY.replace("Mean    KLD:   0.015000", "Mean    KLD:  -0.000000")
        self.assertEqual(qd.parse_divergence_output(control)["kld_mean"], 0.0)

    def test_reference_key_and_record_carry_the_saved_probabilities_and_build(self):
        identity = self.reference()
        self.assertEqual(identity["runtime"]["build"], "b1-fake0")
        record = self.compare(self.quant, "a.json")
        self.assertEqual(record["reference_logits_sha256"], identity["logits"]["sha256"])
        other = dict(identity["logits"], sha256="d" * 64)
        self.assertNotEqual(
            qd._reference_key("a" * 64, "b" * 64, identity["logits"], identity["runtime"], None),
            qd._reference_key("a" * 64, "b" * 64, other, identity["runtime"], None))
        self.assertNotEqual(
            qd._reference_key("a" * 64, "b" * 64, other, identity["runtime"], None),
            qd._reference_key("a" * 64, "b" * 64, other, dict(identity["runtime"], build="b2-fake0"), None))

    def test_identity_settings_must_agree_with_the_probabilities_file(self):
        identity = self.reference()
        identity["settings"]["chunks"] = 4
        Path(self.logits + ".json").write_text(json.dumps(identity))
        self.refused("record_invalid", self.compare, self.quant, "a.json")

    def test_unwritable_output_is_refused_before_the_tool_runs_and_failures_name_no_path(self):
        self.refused("output_unwritable", self.reference_at, str(self.dir / "absent" / "ref.logits"))
        self.reference()
        self.refused("output_unwritable", self.compare, self.quant, os.path.join("absent", "a.json"))
        with self.assertRaises(qd.DivergenceError) as caught:
            self.compare(self.model("c.gguf", mode="fail"), "c.json")
        self.assertNotIn(str(self.dir), str(caught.exception))
        self.assertNotIn("unable to load", str(caught.exception))

    def reference_at(self, out):
        return qd.save_reference(self.reference_model, str(self.corpus), out, context_tokens=64, chunks=8,
                                 perplexity_path=self.tool, synthetic=True)

    def test_an_interrupted_reference_leaves_no_probabilities_behind(self):
        original = qd._write_json

        def interrupted(path, value):
            raise KeyboardInterrupt()
        qd._write_json = interrupted
        self.addCleanup(setattr, qd, "_write_json", original)
        with self.assertRaises(KeyboardInterrupt):
            self.reference()
        self.assertFalse(os.path.exists(self.logits))
        self.assertFalse(os.path.exists(self.logits + ".json"))

    def test_a_file_that_appears_during_the_run_is_left_alone(self):
        self.reference()
        target = self.dir / "late.json"
        original = qd._run_tool

        def racing(command, timeout_s):
            result = original(command, timeout_s)
            target.write_text("someone else's file")
            return result
        qd._run_tool = racing
        self.addCleanup(setattr, qd, "_run_tool", original)
        self.refused("output_exists", self.compare, self.quant, "late.json")
        self.assertEqual(target.read_text(), "someone else's file")

    def test_the_table_names_the_build_or_says_none_was_reported(self):
        self.reference()
        record = self.compare(self.quant, "a.json")
        self.assertIn("build b1-fake0", qd.render(qd.derive([record])))
        silent = json.loads(json.dumps(record))
        silent["runtime"]["build"] = None
        self.assertIn("build not reported by the tool", qd.render(qd.derive([silent])))

    def test_missing_or_non_finite_summary_is_refused(self):
        self.reference()
        self.refused("summary_missing", self.compare, self.model("a.gguf", mode="nosummary"), "a.json")
        self.refused("summary_not_finite", self.compare, self.model("b.gguf", mode="nan"), "b.json")
        self.refused("tool_failed", self.compare, self.model("c.gguf", mode="fail"), "c.json")
        self.assertEqual(sorted(p.name for p in self.dir.glob("*.json")), ["ref.logits.json"])

    def test_every_tool_refusal_marker_is_recognized(self):
        for marker, reason in qd._TOOL_REFUSALS:
            self.refused(reason, qd.parse_divergence_output, "kl_divergence: %s\n%s" % (marker, SUMMARY))

    def test_a_changed_reference_or_tool_is_refused(self):
        self.reference()
        other_tool = self.make_tool("llama-perplexity-other", comment="# another build\n")
        self.refused("tool_changed", self.compare, self.quant, "a.json", perplexity_path=other_tool)
        with open(self.logits, "r+b") as handle:
            handle.seek(-1, os.SEEK_END)
            handle.write(b"\x01")
        self.refused("reference_changed", self.compare, self.quant, "b.json")
        with open(self.logits, "ab") as handle:
            handle.write(b"\x00")
        self.refused("reference_truncated", self.compare, self.quant, "c.json")

    def test_an_edited_identity_file_is_refused(self):
        identity = self.reference()
        identity["reference"]["sha256"] = "c" * 64
        Path(self.logits + ".json").write_text(json.dumps(identity))
        self.refused("record_invalid", self.compare, self.quant, "a.json")

    def test_a_short_text_leaves_no_partial_reference(self):
        self.corpus.write_bytes(b"x" * 200)
        self.refused("text_too_short", self.reference)
        self.assertFalse(os.path.exists(self.logits))
        self.corpus.write_bytes(b"x" * 10)
        self.refused("text_too_short", self.reference)
        self.assertFalse(os.path.exists(self.logits + ".json"))

    def test_request_refusals(self):
        self.refused("settings_invalid", self.reference, context_tokens=8)
        self.refused("settings_invalid", self.reference, context_tokens=16, chunks=2)
        self.refused("tool_missing", self.reference, perplexity_path=str(self.dir / "absent"))
        self.refused("label_invalid", self.reference, label="../etc/passwd")
        self.reference()
        self.refused("output_exists", self.reference)
        self.compare(self.quant, "a.json")
        self.refused("output_exists", self.compare, self.quant, "a.json")

    def test_logits_header_refusals(self):
        bad = self.dir / "bad.logits"
        bad.write_bytes(b"not a logits file at all")
        self.refused("reference_unreadable", qd.read_logits_header, str(bad))
        bad.write_bytes(b"_logits_" + struct.pack("<Iii", 64, VOCAB, 8))
        self.refused("reference_truncated", qd.read_logits_header, str(bad))
        self.refused("reference_unreadable", qd.read_logits_header, str(self.dir / "absent.logits"))

    def test_records_reject_unknown_fields_and_inconsistent_roles(self):
        self.reference()
        record = self.compare(self.quant, "a.json")
        self.refused("record_invalid", qd.validate_record, dict(record, prompt="text"))
        self.refused("record_invalid", qd.validate_record, dict(record, role="self_control"))
        self.refused("record_invalid", qd.validate_record, dict(record, scored_tokens=record["scored_tokens"] + 1))
        stats = dict(record["statistics"], same_top_token_pct=101.0)
        self.refused("record_invalid", qd.validate_record, dict(record, statistics=stats))

    def test_cli_exit_codes(self):
        code, out, _ = self.run_cli("reference", "--model", self.reference_model, "--corpus", str(self.corpus),
                                    "--out", self.logits, "--context", "64", "--chunks", "8", "--synthetic",
                                    "--perplexity-path", self.tool)
        self.assertEqual(code, 0)
        self.assertIn("248 scored tokens", out)
        code, out, _ = self.run_cli("compare", "--reference", self.logits, "--model", self.quant, "--out",
                                    str(self.dir / "q4.json"), "--perplexity-path", self.tool)
        self.assertEqual(code, 0)
        self.assertIn("91.37%", out)
        code, out, err = self.run_cli("compare", "--reference", self.logits, "--model", self.quant, "--out",
                                      str(self.dir / "q4.json"), "--perplexity-path", self.tool)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("Refused (output_exists)", err)
        code, _, err = self.run_cli("read", str(self.dir / "absent.json"))
        self.assertEqual(code, 2)
        self.assertIn("Refused (input_unreadable)", err)


if __name__ == "__main__":
    unittest.main()
