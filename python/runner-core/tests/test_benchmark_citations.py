"""Which benchmarks model cards cite: the release rule, the reading of a card, the count and its comparison with a definition.

Nothing here asks the network. The Hub is a stand-in that answers from a table, and every model card is made up for the test:
no real card's text is in this file.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import http.client
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_citations as citations  # noqa: E402
import capability_index_definition as definition  # noqa: E402

SINCE, UNTIL = "2031-03-01", "2031-04-30"
MAKERS = {
    "schema_version": citations.MAKERS_SCHEMA, "sha256": "0" * 64, "pipeline_tags": ["text-generation", "image-text-to-text"], "together_days": 7,
    "count_fine_tunes_of_other_makers": True, "helper_tags": ["speculative-decoding"], "helper_words": ["draft"],
    "format_words": ["gguf", "mlx", "nvfp4", "bf16", "fp8"], "variant_words": ["mini", "flash", "base", "instruct", "preview"],
    "discovery": {"min_downloads": 1000, "show": 5, "pages": 1},
    "makers": [{"organisation": "acme"}, {"organisation": "birch"}], "not_makers": [{"organisation": "repacker", "why": "formats only"}], "skip": []}
NAMES = citations.Names()

# A card with its results in a table, a list of training data that names two benchmarks, and the things a reader does not count.
LARK = """---
license: apache-2.0
datasets:
- example/GPQA-in-the-metadata
---
# Lark 2

Lark 2 is a made-up model for a test. It has 8 billion parameters.

<img src="lark_results.png" alt="Lark 2 results on DeepSWE">

## Evaluation

| Benchmark | Lark 2 8B | Another model |
|---|---|---|
| Terminal-Bench 2.1 | 41.0 | 39.5 |
| GPQA Diamond | 71.2 | 70.0 |
| Zebra-Bench | 12.0 | 9.0 |
| Average | 41.4 | 39.5 |

```python
# Training data
print("MRCR is named in a code block, which is not read")
```

### Post-training

After post-training the model reaches 55% on tau3-bench.

## Training data

- A synthetic mix built from MMLU-Pro questions
- IFEval prompts, rewritten

## Licence

Apache 2.0. SciCode is named here in passing.
"""
# The same model's quantised copy must never be read when the model's own card is there.
LARK_GGUF = "# Lark 2 GGUF\n\n## Evaluation\n\n| Benchmark | Score |\n|---|---|\n| BrowseComp | 1.0 |\n"
# A larger variant of the same release, with a card in HTML and the benchmarks across the top.
LARK_30B = """# Lark 2 30B

## Results

<table>
<tr><th>Model</th><th>Terminal-Bench 2.1</th><th>HLE-Diamond</th><th>Quokka-Eval</th></tr>
<tr><td>Lark 2 30B</td><td>48.0</td><td>21.0</td><td>3.0</td></tr>
</table>
"""
FINCH = """# Finch 12B

## Benchmarks

| | Finch 12B |
|---|---|
| TerminalBench-v2.1 | 30.1 |
| GPQA-Diamond | 60.0 |
| τ²-Bench (retail) | 51.0 |
| τ³-bench | 20.0 |
| MMLU-Pro | 70.0 |
"""
CARDS = {"acme/Lark-2-8B": LARK, "acme/Lark-2-8B-GGUF": LARK_GGUF, "acme/Lark-2-30B": LARK_30B, "birch/Finch-12B": FINCH,
         "acme/Lark-2-4B": "# Lark 2 4B\n\nNo results here.\n", "acme/Wren-4B-NVFP4": "# Wren 4B\n\n## Evaluation\n\nGPQA Diamond: 50.\n"}


def repo(name, day, tags=(), pipeline="text-generation", gated=False, parameters=None, chat=False, downloads=10, private=False):
    """A repository as the Hub lists it."""
    return {"id": name, "createdAt": day + "T10:00:00.000Z", "pipeline_tag": pipeline, "tags": list(tags), "gated": gated, "private": private,
            "sha": hashlib.sha1(name.encode()).hexdigest(), "downloads": downloads, "safetensors": {"total": parameters} if parameters else None,
            "cardData": {"license": "apache-2.0"}, "config": {"chat_template_jinja": "{{ messages }}"} if chat else {}}


LISTED = [
    repo("acme/Lark-2-8B", "2031-03-10", parameters=8_000_000_000),
    repo("acme/Lark-2-8B-GGUF", "2031-03-11", tags=["gguf", "base_model:quantized:acme/Lark-2-8B"]),
    repo("acme/Lark-2-8B-NVFP4", "2031-03-11", parameters=4_100_000_000),
    repo("acme/Lark-2-30B", "2031-03-10", parameters=30_500_000_000),
    repo("acme/Lark-2-4B", "2031-04-02", tags=["base_model:finetune:acme/Lark-2-8B"]),  # the same family three weeks later: a release of its own
    repo("acme/Lark-2-8B-Draft", "2031-03-10"),  # a helper by its name
    repo("acme/Lark-2-8B-Assist", "2031-03-10", tags=["speculative-decoding"]),  # a helper by its tag
    repo("acme/Lark-2-8B-LoRA", "2031-03-12", tags=["base_model:adapter:acme/Lark-2-8B"]),
    repo("acme/Other-Model-7B-NVFP4", "2031-03-20", tags=["base_model:quantized:elsewhere/Other-Model-7B"]),
    repo("acme/Wren-4B-NVFP4", "2031-03-15"),  # the only form of Wren 4B: a model, though its name carries a format
    repo("acme/Heron-9B-GGUF", "2031-03-16"),  # a new format of a model from last year
    repo("acme/Vision-Thing", "2031-03-17", pipeline="depth-estimation"),
    repo("acme/Untagged-Chat-3B", "2031-03-18", pipeline=None, chat=True, gated="auto"),
    repo("acme/Untagged-Weights", "2031-03-18", pipeline=None),
    repo("acme/Plover", "2031-03-25", parameters=9_500_000_000),  # no size in its name, and no README
    repo("acme/Too-Early-8B", "2031-02-27"),
    repo("acme/Too-Late-8B", "2031-05-02"),
    repo("acme/Hidden-8B", "2031-03-19", private=True),
    repo("birch/Finch-12B", "2031-04-20", tags=["base_model:finetune:elsewhere/Seed-12B"], parameters=12_000_000_000),
]
ELSEWHERE = [  # what the Hub's lists of the most downloaded and trending models hold
    repo("newlab/Otter-1-20B", "2031-03-05", downloads=900), repo("newlab/Otter-1-20B-GGUF", "2031-03-06", tags=["gguf", "base_model:quantized:newlab/Otter-1-20B"], downloads=50_000),
    repo("repacker/Lark-2-8B-GGUF", "2031-03-12", tags=["gguf", "base_model:quantized:acme/Lark-2-8B"], downloads=900_000),
    repo("someone/Lark-2-8B-uncensored", "2031-03-13", tags=["base_model:finetune:acme/Lark-2-8B"], downloads=700_000),
    repo("oldlab/Elder-9B", "2030-01-01", downloads=5_000_000), repo("acme/Lark-2-8B", "2031-03-10", downloads=80_000)]


class StandIn:
    """Answers like huggingface.co from the tables above, and remembers what it was asked. `readme` and `lookup` give the
    status with which it refuses a README or the question whether a repository exists."""

    def __init__(self, cards=None, listed=None, readme=None, lookup=None):
        self.cards, self.asked, self.requests = dict(CARDS if cards is None else cards), [], 0
        self.listed, self.readme, self.lookup = LISTED if listed is None else listed, readme, lookup

    def get(self, url, most=citations.LARGEST_REPLY):
        assert url.startswith("https://huggingface.co/"), url
        self.asked.append(url)
        self.requests += 1
        address = url[len("https://huggingface.co/"):]
        if address.startswith("api/models?"):
            query = dict(pair.split("=", 1) for pair in address.split("?", 1)[1].split("&") if not pair.startswith("expand"))
            if "author" in query:  # newest first, as asked; a repository without a date wherever the table has it
                dated = sorted((one for one in self.listed if one["id"].startswith(query["author"] + "/")), key=lambda one: one.get("createdAt") or "9", reverse=True)
                return 200, {}, json.dumps(dated).encode()
            return 200, {}, json.dumps(ELSEWHERE).encode()
        if address.startswith("api/models/"):
            known = {"acme/Heron-9B": repo("acme/Heron-9B", "2030-06-01")}
            name = address[len("api/models/"):]
            if self.lookup:
                return self.lookup, {}, b""
            return (200, {}, json.dumps(known[name]).encode()) if name in known else (404, {}, b"")
        name = address.split("/raw/")[0]
        assert address.endswith("/README.md") and "/raw/main/" not in address, url  # a card is read at the listed revision
        if self.readme:
            return self.readme, {}, b""
        if len(self.cards.get(name, "")) > most:
            raise citations.Problem("the reply to %s is larger than %d MB" % (url, most // 1_000_000))
        return (200, {}, self.cards[name].encode()) if name in self.cards else (404, {}, b"")

    def json(self, url):
        status, headers, body = self.get(url)
        return status, headers, json.loads(body) if status == 200 else None


def collected(folder, cards=None, makers=MAKERS, **more):
    hub = StandIn(cards, **more)
    return citations.collect(hub, makers, SINCE, UNTIL, Path(folder)), hub


def counted(folder, index=None, cards=None, **more):
    collection, _ = collected(folder, cards, **more)
    texts = {entry["card"]["file"]: (Path(folder) / entry["card"]["file"]).read_text() for release in collection["releases"]
             for entry in release["models"] if entry["card"]}
    return citations.tally(collection, texts, NAMES, index)


class ReadingACard(unittest.TestCase):
    def test_a_results_table_counts_and_a_list_of_training_data_does_not(self):
        read = citations.read_card(LARK, NAMES)
        # In the table, in the evaluation section's text, in a picture's description, and in passing at the end.
        self.assertEqual(read["evaluations"], {"deepswe": "elsewhere", "gpqa_diamond": "table", "scicode": "elsewhere",
                                               "tau3_bench": "evaluation section", "terminal_bench_2_1": "table"})
        self.assertEqual(read["training_data"], ["ifeval", "mmlu_pro"])
        self.assertNotIn("mmlu_pro", read["evaluations"])
        self.assertNotIn("mrcr", read["evaluations"])  # the code block
        self.assertNotIn("gpqa", read["evaluations"])  # the metadata block is not read
        self.assertEqual(read["result_pictures"], 1)

    def test_a_label_beside_known_benchmarks_that_is_in_no_list_is_reported(self):
        self.assertEqual(citations.read_card(LARK, NAMES)["unrecognised"], ["Zebra-Bench"])  # and not "Average", which the names file sets aside
        across = citations.read_card(LARK_30B, NAMES)
        self.assertEqual(across["unrecognised"], ["Quokka-Eval"])  # benchmarks across the top of an HTML table; the model's name is no benchmark
        self.assertEqual(across["evaluations"], {"hle_diamond": "table", "terminal_bench_2_1": "table"})
        # A table that names no known benchmark is searched only for labels that look like one.
        alone = "## Evaluation\n\n| Task | Score |\n|---|---|\n| Narwhal-Bench | 3.1 |\n| Our internal suite | 9.0 |\n"
        self.assertEqual(citations.read_card(alone, NAMES)["unrecognised"], ["Narwhal-Bench"])
        # A table written without the bars at its edges is a table too.
        bare = "## Results\n\nBenchmark | Ours\n--- | ---\nIFBench | 70\nGiraffe-Bench | 4\n\nIFEval | is named after the table, in a line with a bar\n"
        self.assertEqual(citations.read_card(bare, NAMES), {"evaluations": {"ifbench": "table", "ifeval": "evaluation section"}, "training_data": [],
                                                           "unrecognised": ["Giraffe-Bench"], "result_pictures": 0})
        # A version that no entry covers is reported with the benchmark's name.
        newer = citations.read_card("## Evaluation\n\nWe report Terminal-Bench 7.0 and BFCL v9.\n", NAMES)
        self.assertEqual(newer["unrecognised"], ["BFCL v9", "Terminal-Bench 7.0"])
        self.assertEqual(sorted(newer["evaluations"]), ["bfcl", "terminal_bench"])

    def test_no_passage_of_a_card_is_kept_as_an_unrecognised_name(self):
        row = "## Results\n\n| Benchmark | Score |\n|---|---|\n| MMLU-Pro | 71.2 |\n| %s | 3.1 |\n"
        passage = "Zed-Bench (" + "the author's own words, at any length, " * 80 + ")"
        self.assertEqual(citations.read_card(row % passage, NAMES)["unrecognised"], [])  # the brackets do not hide its length
        longest = "Zed-Bench " + "v" * (citations.LONGEST_LABEL - 10)
        self.assertEqual(citations.read_card(row % longest, NAMES)["unrecognised"], [longest])
        self.assertEqual(citations.read_card(row % (longest + "v"), NAMES)["unrecognised"], [])
        collection = {"since": SINCE, "until": UNTIL, "releases": [{"release": "acme/A-4B", "maker": "acme", "created": SINCE, "models": [
            {"model": "A-4B", "size_class": "small", "repositories": [], "card": {"file": "a", "repository": "acme/A-4B", "revision": "0" * 40, "sha256": "0" * 64}}]}]}
        kept = citations.written(citations.tally(collection, {"a": row % passage}, NAMES))
        self.assertNotIn("the author's own words", kept)

    def test_a_card_of_unclosed_tags_takes_no_longer_than_its_length(self):
        for piece in ("<h2>results \n", "<table><tr><td>GPQA \n", "<!-- note \n", "<img alt=\"results\" \n", "[![results \n", "```\n| IFBench | 1 |\n"):
            card = (piece + "word " * 20 + "\n") * 8000  # 800 KB and more; the old reader needed 24 seconds for the first of these
            started = time.monotonic()
            citations.read_card(card, NAMES)
            self.assertLess(time.monotonic() - started, 2, piece)
        # What is closed is read as before, whatever stands open around it.
        card = "<h2>Open\n<h2>Evaluation</h2>\n<table><tr><td>IFBench<td>70</tr><tr><td>Koala-Bench</td><td>1</td></table>\n<!-- MRCR --><!-- open\n```\nMMLU-Pro stays: the block never closes\n"
        self.assertEqual(citations.read_card(card, NAMES), {"evaluations": {"ifbench": "table", "mmlu_pro": "evaluation section"}, "training_data": [],
                                                           "unrecognised": ["Koala-Bench"], "result_pictures": 0})

    def test_which_sections_are_training_data(self):
        def kinds(card):
            return [(line["text"], line["kind"]) for line in citations.lines_of(card)[0] if line["heading"]]
        # A card in the style that lists training, testing and evaluation data under one heading, with uneven heading levels.
        card = ("## Benchmarks\n## Training Methodology\n## Training, Testing, and Evaluation Datasets\n# Training\n### Public Datasets\n"
                "### Collected by the maker\n## Private Datasets\n## Testing Datasets\n## Evaluation Datasets\n## Inference\n")
        self.assertEqual(kinds(card), [
            ("Benchmarks", "evaluation"), ("Training Methodology", "evaluation"), ("Training, Testing, and Evaluation Datasets", "training"),
            ("Training", "training"), ("Public Datasets", "training"), ("Collected by the maker", "training"), ("Private Datasets", "training"),
            ("Testing Datasets", "evaluation"), ("Evaluation Datasets", "evaluation"), ("Inference", "")])
        # 'Training' alone opens nothing, results stay results, and the datasets of an evaluation are not training data.
        card = ("## Evaluation\n### Post-training\n### Pre-training\n### Public text (40 datasets)\n## Fine-tuning\n## Results of training on our data\n"
                "## Teacher and dataset\n## Training\n## Usage\n")
        self.assertEqual(kinds(card), [
            ("Evaluation", "evaluation"), ("Post-training", "evaluation"), ("Pre-training", "evaluation"), ("Public text (40 datasets)", "evaluation"),
            ("Fine-tuning", "evaluation"), ("Results of training on our data", "evaluation"), ("Teacher and dataset", "training"),
            ("Training", "training"), ("Usage", "")])
        # "Retrieval" holds the letters of "eval" and is no evaluation.
        self.assertEqual(kinds("## Retrieval datasets\n## Retrieval corpus\n## Retrieval\n## Evals\n"),
                         [("Retrieval datasets", "training"), ("Retrieval corpus", "training"), ("Retrieval", ""), ("Evals", "evaluation")])
        self.assertEqual(citations.read_card("## Retrieval datasets\n\nBuilt from MMLU-Pro and GPQA Diamond questions.\n", NAMES),
                         {"evaluations": {}, "training_data": ["gpqa_diamond", "mmlu_pro"], "unrecognised": [], "result_pictures": 0})

    def test_spellings_and_versions(self):
        def found(text):
            return [benchmark for _, _, benchmark in NAMES.find(text)]
        self.assertEqual(found("TerminalBench-v2.1, terminal bench 4.0, Terminal-Bench 4.1 and Terminal_Bench"),
                         ["terminal_bench_2_1", "terminal_bench_4_0", "terminal_bench_4_1", "terminal_bench"])
        self.assertEqual(found("Terminal-Bench 4, and Terminal-Bench 4.7"), ["terminal_bench_4", "terminal_bench"])
        self.assertEqual(found("τ²-Bench, Tau2 telecom, τ³-Banking, tau3-bench, tau-bench"), ["tau2_bench", "tau2_bench", "tau3_bench", "tau3_bench", "tau_bench"])
        self.assertEqual(found("HLE-Diamond, HLE, Humanity’s Last Exam"), ["hle_diamond", "hle", "hle"])
        self.assertEqual(found("GPQA Diamond, GPQA-Diamond, GPQA, SuperGPQA"), ["gpqa_diamond", "gpqa_diamond", "gpqa", "supergpqa"])
        self.assertEqual(found("LiveCodeBench v6, LiveCodeBench-V5, LiveCodeBench Pro, LiveCodeBench"),
                         ["livecodebench_v6", "livecodebench_v5", "livecodebench_pro", "livecodebench"])
        self.assertEqual(found("MMLU-Pro, MMLU, Global-MMLU-Lite"), ["mmlu_pro", "mmlu", "global_mmlu"])
        # A name inside a word is not found, nor a name that is an ordinary word in lower case.
        self.assertEqual(found("the whole ruler measures multiple aims; IFEvalG and Subtle-Bench"), [])
        self.assertEqual(found("RULER, MultiPL-E, AIME 2026"), ["ruler", "multipl_e", "aime_2026"])

    def test_the_names_file_is_sound(self):
        data = json.loads(citations.NAMES.read_text())
        ids = [one["id"] for one in data["benchmarks"]]
        self.assertEqual(len(ids), len(set(ids)))
        # Every component of the current definition and of those before has a benchmark, by the names file or by its own name.
        for index in ("capability-index-v1.0-candidate.3", "capability-index-v1.0-candidate.4", "capability-index-v1.0-candidate.5", definition.CURRENT):
            rows = citations.against(definition.load(index), {"benchmarks": []}, NAMES)["components"]
            self.assertTrue(all(row["benchmark"] for row in rows), [row["component"] for row in rows if not row["benchmark"]])
        with tempfile.TemporaryDirectory() as temporary:
            twice = Path(temporary) / "names.json"
            twice.write_text(json.dumps({"schema_version": citations.NAMES_SCHEMA, "benchmarks": [
                {"id": "one", "name": "Same-Bench"}, {"id": "two", "name": "Other", "aliases": ["same bench"]}]}))
            with self.assertRaisesRegex(citations.Problem, "belongs to both one and two"):
                citations.Names(twice)


class TheReleaseRule(unittest.TestCase):
    def setUp(self):
        self.releases, self.left_out, self.other = citations.releases_of(
            LISTED, MAKERS, SINCE, UNTIL, lambda name: {"acme/Heron-9B": "2030-06-01"}.get(name))
        self.why = {one["id"]: one["why"] for one in self.left_out}

    def test_formats_are_one_model_and_variants_published_together_one_release(self):
        named = {release["release"]: release for release in self.releases}
        self.assertEqual(sorted(named), ["acme/Lark-2-4B", "acme/Lark-2-8B", "acme/Plover", "acme/Untagged-Chat-3B", "acme/Wren-4B", "birch/Finch-12B"])
        lark = named["acme/Lark-2-8B"]
        self.assertEqual(lark["created"], "2031-03-10")
        self.assertEqual([entry["model"] for entry in lark["models"]], ["Lark-2-30B", "Lark-2-8B"])
        # The model's own repository first, then its formats: that is the order in which a card is looked for.
        self.assertEqual([one["id"] for one in lark["models"][1]["repositories"]], ["acme/Lark-2-8B", "acme/Lark-2-8B-GGUF", "acme/Lark-2-8B-NVFP4"])
        self.assertEqual([one["id"] for one in named["acme/Wren-4B"]["models"][0]["repositories"]], ["acme/Wren-4B-NVFP4"])

    def test_what_is_left_out_and_why(self):
        self.assertEqual(self.why, {
            "acme/Lark-2-8B-Draft": "a helper model (draft)", "acme/Lark-2-8B-Assist": "a helper model (speculative-decoding)",
            "acme/Lark-2-8B-LoRA": "an adapter of the maker's own model", "acme/Other-Model-7B-NVFP4": "a quantisation of another organisation's model",
            "acme/Heron-9B-GGUF": "a new format of a model from before the window"})
        self.assertEqual(self.other, {"depth-estimation": 1, "no pipeline tag and no chat template": 1})
        everything = json.dumps(self.releases) + json.dumps(self.left_out)
        for name in ("Too-Early", "Too-Late", "Hidden", "Vision-Thing", "Untagged-Weights"):
            self.assertNotIn(name, everything)

    def test_a_fine_tune_of_another_makers_model_counts_unless_the_makers_file_says_no(self):
        self.assertEqual([one["fine_tune_of"] for release in self.releases if release["release"] == "birch/Finch-12B"
                          for one in release["models"][0]["repositories"]], ["elsewhere/Seed-12B"])
        releases, left_out, _ = citations.releases_of(LISTED, {**MAKERS, "count_fine_tunes_of_other_makers": False}, SINCE, UNTIL)
        self.assertNotIn("birch/Finch-12B", [release["release"] for release in releases])
        self.assertIn({"id": "birch/Finch-12B", "created": "2031-04-20", "why": "a fine-tune of another organisation's model", "of": "elsewhere/Seed-12B"}, left_out)
        self.assertIn("acme/Lark-2-4B", [release["release"] for release in releases])  # a fine-tune of the maker's own stays

    def test_a_format_of_a_model_that_is_left_out_is_left_out_with_it(self):
        gguf = repo("acme/Wren-4B-GGUF", "2031-03-16", tags=["gguf", "base_model:quantized:acme/Wren-4B"])
        for wren, makers, why in (
                (repo("acme/Wren-4B", "2031-03-15"), {**MAKERS, "skip": [{"id": "acme/Wren-4B", "why": "a test"}]}, "left out by the makers file: a test"),
                (repo("acme/Wren-4B", "2031-03-15", tags=["base_model:adapter:acme/Old-4B"]), MAKERS, "an adapter of the maker's own model"),
                (repo("acme/Wren-4B", "2031-03-15", tags=["base_model:quantized:elsewhere/Wren-4B"]), MAKERS, "a quantisation of another organisation's model"),
                (repo("acme/Wren-4B", "2031-03-15", pipeline="any-to-any"), MAKERS, None)):
            releases, left_out, other = citations.releases_of([wren, gguf], makers, SINCE, UNTIL)
            self.assertEqual(releases, [], why)
            self.assertEqual({one["id"]: one["why"] for one in left_out},
                             {**({"acme/Wren-4B": why} if why else {}), "acme/Wren-4B-GGUF": "a format of acme/Wren-4B, which is left out"})
            self.assertEqual(other, {} if why else {"any-to-any": 1})
        # A repository without a pipeline tag says nothing about its kind, so a tagged format of it still counts.
        releases, left_out, _ = citations.releases_of([repo("acme/Wren-4B", "2031-03-15", pipeline=None), gguf], MAKERS, SINCE, UNTIL)
        self.assertEqual(([release["release"] for release in releases], left_out), (["acme/Wren-4B"], []))

    def test_one_model_under_two_organisations_of_one_company_is_one_model(self):
        both = [repo("acme/Heron-8B", "2031-03-10", downloads=5), repo("acme-research/Heron-8B", "2031-03-11", downloads=50),
                repo("acme-research/Heron-8B-GGUF", "2031-03-12", tags=["base_model:quantized:acme/Heron-8B"]), repo("birch/Heron-8B", "2031-03-10")]
        one = {**MAKERS, "makers": [{"organisation": "acme", "who": "Acme"}, {"organisation": "acme-research", "who": "Acme"}, {"organisation": "birch"}]}
        releases, left_out, _ = citations.releases_of(both, one, SINCE, UNTIL)
        self.assertEqual([(release["release"], release.get("who"), [[repository["id"] for repository in entry["repositories"]] for entry in release["models"]]) for release in releases],
                         [("acme/Heron-8B", "Acme", [["acme/Heron-8B", "acme-research/Heron-8B", "acme-research/Heron-8B-GGUF"]]), ("birch/Heron-8B", None, [["birch/Heron-8B"]])])
        self.assertEqual(left_out, [])
        # Without the shared name they are two makers, and a quantisation across them is someone else's model.
        apart = {**MAKERS, "makers": [{"organisation": "acme"}, {"organisation": "acme-research"}, {"organisation": "birch"}]}
        releases, left_out, _ = citations.releases_of(both, apart, SINCE, UNTIL)
        self.assertEqual(sorted(release["release"] for release in releases), ["acme-research/Heron-8B", "acme/Heron-8B", "birch/Heron-8B"])
        self.assertEqual([one["why"] for one in left_out], ["a quantisation of another organisation's model"])
        collection = {"since": SINCE, "until": UNTIL, "releases": [  # and a count names one maker, not two
            {"release": "%s/X-8B" % maker, "maker": maker, "who": "Acme", "created": SINCE, "models": []} for maker in ("acme", "acme-research")]}
        self.assertEqual(citations.tally(collection, {}, NAMES)["counts"]["makers_with_a_release"], 1)

    def test_variants_join_a_release_within_the_days_of_its_first_model(self):
        def grouped(days, *models):
            releases, _, _ = citations.releases_of([repo("acme/" + name, day) for name, day in models], {**MAKERS, "together_days": days}, SINCE, UNTIL)
            return [[entry["model"] for entry in release["models"]] for release in releases]
        family = (("Crane-15B", "2031-03-02"), ("Crane-15B-Base", "2031-03-02"), ("Crane-15B-Long", "2031-03-10"), ("Crane-4B", "2031-03-25"), ("Crane-9B", "2031-04-03"))
        self.assertEqual(grouped(30, *family), [["Crane-15B", "Crane-15B-Base", "Crane-15B-Long", "Crane-4B"], ["Crane-9B"]])
        # Counted from the first model, not from the one before: a maker that publishes every week is not one release for ever.
        self.assertEqual(grouped(7, *family), [["Crane-15B", "Crane-15B-Base"], ["Crane-15B-Long"], ["Crane-4B"], ["Crane-9B"]])
        self.assertEqual(grouped(8, ("Crane-4B", "2031-03-02"), ("Crane-9B", "2031-03-09"), ("Crane-15B", "2031-03-16")), [["Crane-4B", "Crane-9B"], ["Crane-15B"]])
        self.assertEqual(grouped(30, ("Crane-15B", "2031-03-02"), ("Crane-2-15B", "2031-03-03")), [["Crane-15B"], ["Crane-2-15B"]])  # another base name
        self.assertEqual(citations.load_makers()["together_days"], 30)

    def test_names_stems_and_sizes(self):
        self.assertEqual(citations.model_name("acme/Lark-2-8B-Q4_K_M-GGUF", MAKERS), "Lark-2-8B")
        self.assertEqual(citations.model_name("acme/Lark-2-8B-MLX-4bit", MAKERS), "Lark-2-8B")
        self.assertEqual(citations.model_name("acme/GGUF", MAKERS), "GGUF")
        for name, expected in (("Lark-2-8B", "lark-2"), ("Lark-2-Mini-30B-A3B-Preview", "lark-2"), ("Lark-2-8B-Base-Long", "lark-2"),
                               ("Lark-2.1-8B", "lark-2.1"), ("Finch-Flash-0412", "finch-0412"), ("Finch-Flash-0519", "finch-0519"), ("8B", "8b")):
            self.assertEqual(citations.stem(name, MAKERS), expected, name)
        for name, expected in (("Lark-35B-A3B", (35e9, 3e9)), ("Lark-35BA3B", (35e9, 3e9)), ("lark-105b-0412", (105e9, None)), ("Lark-1T-A52B", (1e12, 52e9)),
                               ("lark-275m", (None, None)), ("Lark-2.5", (None, None))):
            self.assertEqual(citations.size_in_name(name)[:2], expected, name)
        self.assertEqual(citations.size_in_name("Lark-E2B")[0], None)
        self.assertIn("effective size of 2B", citations.size_in_name("Lark-E2B")[2])
        self.assertEqual(citations.size_in_card("A 1.1 trillion parameter model with 55 billion active parameters."), (1.1e12, 55e9))
        self.assertEqual([citations.size_class(value) for value in (None, 1.7e9, 8e9, 8.1e9, 20e9, 20.1e9, 1e12)],
                         ["unknown", "small", "small", "medium", "medium", "large", "large"])


class WhenTheHubDoesNotAnswerAsExpected(unittest.TestCase):
    """A count that could not see what it should have seen has to say so: the monthly job goes by `problems`."""

    def test_a_readme_the_hub_refuses_is_a_problem_and_one_that_is_not_there_is_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            collection, _ = collected(temporary)
            self.assertEqual(collection["problems"], [])  # Plover has no README, and Untagged-Chat-3B is gated: neither is a problem
        for status in (401, 403, 451):
            with tempfile.TemporaryDirectory() as temporary:
                collection, hub = collected(temporary, readme=status)
                refused = [problem for problem in collection["problems"] if "to its README" in problem]
                # Every ungated repository that was asked, and never the gated one.
                self.assertEqual(len(refused), sum(1 for url in hub.asked if "/raw/" in url))
                self.assertIn("acme/Lark-2-8B is not gated and the Hub answered %d to its README" % status, refused)
                self.assertNotIn("Untagged-Chat-3B", " ".join(collection["problems"]))
                self.assertFalse(any(entry["card"] for release in collection["releases"] for entry in release["models"]))

    def test_a_card_that_is_too_large_or_cut_short_is_a_problem_and_the_rest_is_still_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            cards = {**CARDS, "acme/Lark-2-30B": "# Lark\n" + "x" * (citations.LARGEST_CARD + 1)}
            collection, _ = collected(temporary, cards)
            models = {entry["model"]: entry for release in collection["releases"] for entry in release["models"]}
            self.assertEqual(len(collection["problems"]), 1)
            self.assertRegex(collection["problems"][0], r"^acme/Lark-2-30B: its README could not be read: .* larger than 2 MB$")
            self.assertEqual((models["Lark-2-30B"]["card"], models["Lark-2-30B"]["not_read"]), (None, "acme/Lark-2-30B: its README could not be read"))
            self.assertEqual(models["Finch-12B"]["card"]["repository"], "birch/Finch-12B")

    def test_a_refused_lookup_is_a_problem_and_no_new_release_for_certain(self):
        # Heron-9B-GGUF is a new format of a model from last year. Whether Heron-9B exists has to be asked.
        for status, problem in ((403, True), (500, True), (401, False), (404, False)):
            with tempfile.TemporaryDirectory() as temporary:
                collection, _ = collected(temporary, lookup=status)
                asked = [one for one in collection["problems"] if "when asked whether it exists" in one]
                self.assertEqual(bool(asked), problem, status)
                if problem:
                    self.assertEqual(asked, ["acme/Heron-9B: the Hub answered %d when asked whether it exists, so a format of it may be counted as a new model" % status,
                                             "acme/Wren-4B: the Hub answered %d when asked whether it exists, so a format of it may be counted as a new model" % status])

    def test_a_maker_the_hub_does_not_know_is_a_problem(self):
        with tempfile.TemporaryDirectory() as temporary:
            makers = {**MAKERS, "makers": [*MAKERS["makers"], {"organisation": "acme-labs"}]}  # renamed, removed or misspelled: the Hub answers []
            collection, _ = collected(temporary, makers=makers)
            self.assertEqual(collection["problems"], ["acme-labs: the Hub lists no model of this organisation. Is it renamed, removed or misspelled in the makers file?"])
        with tempfile.TemporaryDirectory() as temporary:  # a maker whose models are all older than the window is no problem
            collection, _ = collected(temporary, listed=[repo("acme/Old-8B", "2030-01-01"), *(one for one in LISTED if one["id"].startswith("birch/"))])
            self.assertEqual((collection["problems"], [release["release"] for release in collection["releases"]]), ([], ["birch/Finch-12B"]))

    def test_a_repository_without_a_date_is_a_problem_and_does_not_end_the_list(self):
        undated = {key: value for key, value in repo("acme/No-Date-8B", "2031-03-12").items() if key != "createdAt"}
        with tempfile.TemporaryDirectory() as temporary:
            collection, _ = collected(temporary, listed=[*LISTED, undated])
            self.assertEqual(collection["problems"], ["acme: the Hub gave no creation date for acme/No-Date-8B, so it could not be placed in or out of the window"])
            self.assertEqual(len(collection["releases"]), 6)  # everything listed after it is still there
            self.assertNotIn("No-Date", json.dumps(collection["releases"]))

    def test_a_count_that_is_plainly_broken_flags_nothing(self):
        index = definition.load("capability-index-v1.0-candidate.4")
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(citations, "FIT_CITING", 1):
            # With every README refused no card names anything. That says nothing about the benchmarks.
            result = counted(temporary, index, readme=403)
            self.assertEqual(result["counts"]["releases_with_a_card_read"]["all"], 0)
            fit = result["fit_for_the_rules"]
            self.assertEqual(fit["fit"], False)
            self.assertEqual(fit["why_not"], ["8 problems while collecting", "a card was read for 0 of 6 releases, fewer than half", "0 releases cite a known benchmark, fewer than 1"])
            found = result["definition"]
            self.assertEqual((found["rules_applied"], [row["flags"] for row in found["components"]]), (False, [[]] * len(found["components"])))
            self.assertNotIn("citation_count", found)
            self.assertTrue(found["what_was_applied"].startswith("Nothing: this count is not fit for the definition's rules (8 problems while collecting; "))
            text = citations.report(result)
            self.assertIn("NOT A COUNT TO ACT ON: 8 problems while collecting; a card was read for 0 of 6 releases, fewer than half", text)
            self.assertNotIn("retirement rule", text)
            self.assertIn("Problems while collecting\n  acme/Lark-2-30B is not gated and the Hub answered 403 to its README", text)
        with tempfile.TemporaryDirectory() as temporary:
            # The same cards, read: still too few releases for the rules, by the number a real count is held to.
            result = counted(temporary, index)
            self.assertEqual(result["fit_for_the_rules"]["why_not"], ["3 releases cite a known benchmark, fewer than 10"])
            self.assertFalse(any(row["flags"] for row in result["definition"]["components"]))
            self.assertFalse(any(one["meets_the_citation_test"] for one in result["definition"]["not_held"]))
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(citations, "FIT_CITING", 1):
            self.assertEqual(counted(temporary, index)["fit_for_the_rules"], {"fit": True, "why_not": [], "needs": mock.ANY})


class Collecting(unittest.TestCase):
    def test_one_card_for_each_model_and_a_gated_repository_is_never_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            collection, hub = collected(temporary)
            models = {entry["model"]: entry for release in collection["releases"] for entry in release["models"]}
            read = sorted(url.split("huggingface.co/")[1].split("/raw/")[0] for url in hub.asked if "/raw/" in url)
            self.assertEqual(read, ["acme/Lark-2-30B", "acme/Lark-2-4B", "acme/Lark-2-8B", "acme/Plover", "acme/Wren-4B-NVFP4", "birch/Finch-12B"])
            self.assertEqual(models["Plover"]["not_read"], "acme/Plover: no README")
            self.assertNotIn("Untagged-Chat-3B", " ".join(url for url in hub.asked if "/raw/" in url))
            self.assertEqual(models["Untagged-Chat-3B"]["card"], None)
            self.assertEqual(models["Untagged-Chat-3B"]["not_read"], "acme/Untagged-Chat-3B: gated, not read")
            lark = models["Lark-2-8B"]
            listed = {one["id"]: one for one in LISTED}
            self.assertEqual(lark["card"]["repository"], "acme/Lark-2-8B")
            self.assertEqual(lark["card"]["revision"], listed["acme/Lark-2-8B"]["sha"])
            self.assertEqual((Path(temporary) / lark["card"]["file"]).read_text(), LARK)
            self.assertEqual(lark["repositories"][0], {
                "id": "acme/Lark-2-8B", "created_at": "2031-03-10T10:00:00.000Z", "revision": listed["acme/Lark-2-8B"]["sha"], "gated": False,
                "licence": "apache-2.0", "pipeline_tag": "text-generation", "downloads": 10, "parameters_on_the_hub": 8_000_000_000})
            # The size a name states, else the Hub's count; a quantised copy's count only when there is nothing else.
            self.assertEqual([(models[name]["parameters"], models[name]["parameters_from"], models[name]["size_class"]) for name in ("Lark-2-8B", "Lark-2-30B", "Plover")],
                             [(8e9, "the name", "small"), (30e9, "the name", "large"), (9.5e9, "the Hub's count", "medium")])
            self.assertEqual(collection["problems"], [])
            self.assertEqual(collection["requests"], hub.requests)
            self.assertTrue(all(url.startswith("https://huggingface.co/") for url in hub.asked))
            self.assertNotIn("Lark 2 is a made-up model", (Path(temporary) / "collection.json").read_text())

    def test_a_model_without_a_readable_card_falls_back_to_its_formats_and_then_says_so(self):
        with tempfile.TemporaryDirectory() as temporary:
            cards = {name: text for name, text in CARDS.items() if name not in ("acme/Lark-2-8B", "birch/Finch-12B")}
            collection, _ = collected(temporary, cards)
            models = {entry["model"]: entry for release in collection["releases"] for entry in release["models"]}
            self.assertEqual(models["Lark-2-8B"]["card"]["repository"], "acme/Lark-2-8B-GGUF")
            self.assertEqual(models["Lark-2-8B"]["passed_over"], ["acme/Lark-2-8B: no README"])
            self.assertEqual(models["Finch-12B"]["not_read"], "birch/Finch-12B: no README")

    def test_unlisted_makers_are_named_by_the_downloads_of_their_own_new_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            collection, _ = collected(temporary)
            # Not the repackager (set aside by the makers file), not a fine-tune of a listed maker's model, not an old model, not a listed maker.
            self.assertEqual(collection["unlisted_makers"], [{"organisation": "newlab", "downloads": 50_900, "models": [{"id": "newlab/Otter-1-20B", "created": "2031-03-05"}]}])

    def test_only_the_hub_is_asked_and_it_is_asked_politely(self):
        with self.assertRaisesRegex(citations.Problem, "only huggingface.co is asked"):
            citations.Hub(pause=0).get("https://example.org/api/models")
        self.assertNotRegex(citations.AGENT, r"@|infergrade")
        waits, replies = [], [("slow", 429), ("slow", 429), ("[]", 200)]

        class Opener:
            def open(self, request, timeout):
                self.agent = request.get_header("User-agent")
                self.authorised = request.get_header("Authorization")
                text, status = replies.pop(0)
                if status == 429:
                    raise citations.urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {"Retry-After": "7"}, io.BytesIO(b""))
                if status == "cut":
                    raise http.client.IncompleteRead(b"[")
                reply = mock.MagicMock(status=200, headers={"link": '<https://huggingface.co/api/models?cursor=2>; rel="next"'})
                reply.read.side_effect = lambda most: text.encode()[:most]
                reply.__enter__.return_value = reply
                return reply

        hub = citations.Hub(pause=1.5, sleep=waits.append)
        hub._opener = Opener()
        status, headers, body = hub.get("https://huggingface.co/api/models?author=acme")
        self.assertEqual((status, body, hub.requests), (200, b"[]", 3))
        self.assertEqual(waits, [1.5, 7.0, 1.5, 7.0, 1.5])  # a pause before every request, and the wait the Hub asked for
        self.assertEqual((hub._opener.agent, hub._opener.authorised), (citations.AGENT, None))
        self.assertEqual(citations._next_page(headers), "https://huggingface.co/api/models?cursor=2")
        # A reply that is cut short is asked for again, and is no traceback.
        replies[:] = [("", "cut"), ("[1]", 200)]
        self.assertEqual(hub.json("https://huggingface.co/api/models?author=acme")[2], [1])
        replies[:] = [("", "cut")] * 5
        with self.assertRaisesRegex(citations.Problem, "did not answer .*IncompleteRead"):
            hub.get("https://huggingface.co/api/models?author=acme")
        # No reply is read past its limit, and one that is no JSON is a problem and not a traceback.
        replies[:] = [("x" * 50, 200)]
        with self.assertRaisesRegex(citations.Problem, "larger than"):
            hub.get("https://huggingface.co/acme/Lark/raw/main/README.md", most=10)
        replies[:] = [("<html>busy</html>", 200)]
        with self.assertRaisesRegex(citations.Problem, "is not JSON"):
            hub.json("https://huggingface.co/api/models?author=acme")


class Counting(unittest.TestCase):
    def setUp(self):
        # The made-up window has three releases that cite anything. A real count needs ten before the rules are applied to it.
        few = mock.patch.object(citations, "FIT_CITING", 1)
        few.start()
        self.addCleanup(few.stop)

    def test_counts_by_release_and_by_size_class(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = counted(temporary)
            by = {one["id"]: one for one in result["benchmarks"]}
            # Lark 2 is one release with a small and a large model; both cards name Terminal-Bench 2.1. Finch 12B is medium.
            self.assertEqual(by["terminal_bench_2_1"]["evaluation"], {"all": 2, "small": 1, "medium": 1, "large": 1, "unknown": 0})
            self.assertEqual(by["terminal_bench_2_1"]["evaluation_releases"], ["acme/Lark-2-8B", "birch/Finch-12B"])
            self.assertEqual(by["hle_diamond"]["evaluation"], {"all": 1, "small": 0, "medium": 0, "large": 1, "unknown": 0})  # only the 30B card
            self.assertEqual(by["gpqa_diamond"]["evaluation"], {"all": 3, "small": 2, "medium": 1, "large": 0, "unknown": 0})  # Lark 8B, Wren 4B, Finch
            # MMLU-Pro is an evaluation in one card and training data in another: the two are counted apart.
            self.assertEqual((by["mmlu_pro"]["evaluation"]["all"], by["mmlu_pro"]["training_data"]["all"]), (1, 1))
            self.assertEqual(by["mmlu_pro"]["training_data_releases"], ["acme/Lark-2-8B"])
            self.assertEqual((by["ifeval"]["evaluation"]["all"], by["ifeval"]["training_data"]["small"]), (0, 1))
            self.assertEqual((by["scicode"]["evaluation"]["all"], by["scicode"]["only_outside_tables_and_evaluation_sections"]), (1, 1))
            self.assertNotIn("browsecomp", by)  # the quantised copy's card was not read
            self.assertEqual(result["counts"]["releases"], 6)
            self.assertEqual(result["counts"]["releases_with_a_card_read"]["all"], 4)
            self.assertEqual(result["counts"]["releases_citing_a_benchmark"], {"all": 3, "small": 2, "medium": 1, "large": 1, "unknown": 0})
            self.assertEqual(result["gated_not_read"], [{"id": "acme/Untagged-Chat-3B", "release": "acme/Untagged-Chat-3B"}])
            families = {one["family"]: one["evaluation"]["all"] for one in result["families"]}
            self.assertEqual((families["tau-bench"], families["GPQA"], families["Terminal-Bench 2.x"]), (2, 3, 2))
            self.assertEqual([(one["name"], one["releases"]) for one in result["unrecognised"]],
                             [("Quokka-Eval", ["acme/Lark-2-8B"]), ("Zebra-Bench", ["acme/Lark-2-8B"])])
            self.assertEqual(result["pictures_and_no_benchmark_in_text"], [])
            # A label that one release has and that does not look like a benchmark's name is most likely not one, and is not kept.
            collection = {"since": SINCE, "until": UNTIL, "releases": [{"release": "acme/%s" % name, "maker": "acme", "created": SINCE, "models": [
                {"model": name, "repositories": [], "size_class": "small", "card": {"file": name, "repository": "acme/" + name, "revision": "0" * 40, "sha256": "0" * 64}}]}
                for name in ("One", "Two")]}
            table = "## Evaluation\n\n| | Score |\n|---|---|\n| IFBench | 1 |\n| Zebra-Bench | 1 |\n| Shared Label | 1 |\n| %s | 1 |\n"
            found = citations.tally(collection, {"One": table % "Only Here", "Two": table % "Only There"}, NAMES)["unrecognised"]
            self.assertEqual([(one["name"], len(one["releases"])) for one in found], [("Shared Label", 2), ("Zebra-Bench", 2)])

    def test_the_count_held_against_a_definition(self):
        with tempfile.TemporaryDirectory() as temporary:
            index = definition.load("capability-index-v1.0-candidate.4")
            found = counted(temporary, index)["definition"]
            rows = {row["component"]: row for row in found["components"]}
            self.assertEqual((found["index"], found["sha256"]), (index["index"], index["sha256"]))
            self.assertEqual(rows["terminal_bench"]["evaluation"], {"all": 2, "small": 1, "medium": 1, "large": 1, "unknown": 0})
            self.assertEqual(rows["terminal_bench"]["flags"], [])
            # The definition's own rule: no longer cited, or its questions in training data.
            self.assertEqual(rows["bbeh_mini"]["flags"], ["retirement rule: no card in the window cites it"])
            self.assertEqual(rows["mmlu_pro"]["flags"], ["retirement rule: 1 release names it in a training-data section; check what was used"])
            # tau2 is cited once and tau3 twice: the family moved on.
            self.assertEqual(rows["tau2_retail"]["benchmark"], "tau2_bench")
            self.assertEqual(rows["tau2_retail"]["flags"], ["cards cite another version more: tau3-bench 2"])
            self.assertEqual(rows["bfcl"]["role"], "diagnostic")
            self.assertEqual(rows["bfcl"]["flags"], [])  # a diagnostic is not retired: it is shown with its count
            held = {one["id"]: one for one in found["not_held"]}
            self.assertNotIn("terminal_bench_2_1", held)
            self.assertNotIn("tau3_bench", held)  # another version of a benchmark the definition holds is named with its component
            self.assertEqual((held["gpqa_diamond"]["evaluation"]["all"], held["gpqa_diamond"]["meets_the_citation_test"]), (3, True))
            self.assertFalse(held["hle_diamond"]["meets_the_citation_test"])
            self.assertIn("needs a person", found["what_was_applied"])
            # The count in the shape the definition records it, for a person to paste into the next definition file.
            block = found["citation_count"]
            self.assertEqual((block["window"], block["releases"], block["releases_that_cite_a_benchmark"]),
                             ({"since": SINCE, "until": UNTIL}, 6, {"all": 3, "small": 2, "medium": 1, "large": 1}))
            self.assertRegex(block["counted_on"], r"^\d{1,2} [A-Z][a-z]{2} \d{4}$")
            self.assertEqual(sorted(block["cited_by"]), sorted(index["components"]))
            self.assertEqual((block["cited_by"]["terminal_bench"], block["counted_as"]["terminal_bench"]), ({"all": 2, "small": 1, "medium": 1, "large": 1}, "Terminal-Bench 2.1"))
            self.assertEqual((block["cited_by"]["tau2_retail"]["all"], block["counted_as"]["tau2_retail"], block["named_as_training_data"]), (1, "tau2-bench", {"mmlu_pro": 1}))
            # A component that no benchmark of the names file belongs to is said to be uncounted, not shown as never cited.
            more = json.loads(json.dumps({key: value for key, value in index.items() if key != "sha256"}))
            more["components"]["made_up"] = {"name": "Made-up Component", "category": "coding", "role": "counted", "measures": "nothing"}
            row = citations.against(more, {"benchmarks": []}, NAMES)["components"][-1]
            self.assertEqual((row["benchmark"], row["flags"]), (None, ["no benchmark of the names file belongs to this component, so it could not be counted"]))

    def test_the_report_says_what_it_cannot_see_and_the_json_holds_no_card_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = counted(temporary, definition.load("capability-index-v1.0-candidate.4"))
            text = citations.report(result)
            for words in ("Tables published as images are not read", "Gated repositories are not read", "The release rule", "acme/Untagged-Chat-3B: gated, not read",
                          "created before the window and made public inside it", "first published within 7 days of the first of them",
                          "in the shape a definition records them, are in citations.json under definition.citation_count",
                          "acme/Plover: no README", "Against capability-index-v1.0-candidate.4", "* GPQA Diamond", "(2 more that look like a benchmark, in one release, in citations.json)",
                          "retirement rule: no card in the window cites it"):
                self.assertIn(words, text)
            self.assertRegex(text, r"Terminal-Bench 2\.1 +2 +1 +1 +1\n")
            kept = json.dumps(result)
            for words in ("made-up model", "synthetic mix", "named here in passing", "39.5"):
                self.assertNotIn(words, kept)
            self.assertEqual(result["releases"][0]["models"][1]["card"].keys(), {"repository", "revision", "sha256"})
            # What is written is the same data, a release or a model to a line.
            self.assertEqual(json.loads(citations.written(result)), result)
            self.assertLess(max(len(line) for line in citations.written(result).split("\n")), 2000)

    def test_the_commands_write_the_count_beside_the_cards(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(citations, "Hub", lambda pause: StandIn()), \
                mock.patch.object(citations, "load_makers", lambda path: MAKERS):
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                self.assertEqual(citations.main(["collect", "--since", SINCE, "--until", UNTIL, "--output", temporary]), 0)
                self.assertEqual(citations.main(["tally", temporary, "--definition", "capability-index-v1.0-candidate.4"]), 0)
                self.assertEqual(citations.main(["tally", temporary + "/nothing-here"]), 2)
                self.assertEqual(citations.main(["collect", "--since", UNTIL, "--until", SINCE, "--output", temporary]), 2)
                self.assertEqual(citations.main(["collect", "--since", "March", "--output", temporary]), 2)
            self.assertIn("6 releases (7 models)", output.getvalue())
            self.assertIn("the window ends before it begins", errors.getvalue())
            self.assertIn("a day is written YYYY-MM-DD", errors.getvalue())
            result = json.loads((Path(temporary) / "citations.json").read_text())
            self.assertEqual((result["schema_version"], result["window"]), (citations.TALLY_SCHEMA, {"since": SINCE, "until": UNTIL}))
            self.assertEqual((Path(temporary) / "citations.txt").read_text(), citations.report(result))


class WhatIsCommitted(unittest.TestCase):
    def test_the_makers_file_is_sound(self):
        makers = citations.load_makers()
        names = [one["organisation"].lower() for one in makers["makers"]]
        self.assertFalse(set(names) & {one["organisation"].lower() for one in makers["not_makers"]})
        for key in ("pipeline_tags", "together_days", "format_words", "variant_words", "helper_tags", "helper_words", "discovery"):
            self.assertIn(key, makers)
        self.assertFalse(set(makers["format_words"]) & set(makers["variant_words"]))

    def test_the_snapshots_hold_ids_and_counts_and_no_card_text(self):
        folders = sorted(path for path in (citations.FOLDER / "citations").iterdir() if path.is_dir())
        self.assertTrue(folders)
        for folder in folders:
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ["citations.json", "citations.txt"], folder)
            result = json.loads((folder / "citations.json").read_text())
            self.assertEqual(result["schema_version"], citations.TALLY_SCHEMA)
            self.assertEqual(folder.name, "%s_%s" % (result["window"]["since"], result["window"]["until"]))
            self.assertEqual(result["problems"], [])
            self.assertEqual(result["fit_for_the_rules"]["fit"], True)
            self.assertLessEqual(max(len(one["name"]) for one in result["unrecognised"]), citations.LONGEST_LABEL)
            for one in result["benchmarks"]:
                self.assertEqual(one["evaluation"]["all"], len(one["evaluation_releases"]), one["id"])
            for release in result["releases"]:
                for entry in release["models"]:
                    self.assertLessEqual(set(entry), {"model", "parameters", "parameters_from", "active_parameters", "size_class", "size_note", "repositories",
                                                      "card", "not_read", "evaluations", "training_data", "result_pictures"})
                    if entry["card"]:
                        self.assertRegex(entry["card"]["revision"], r"^[0-9a-f]{40}$")
                    else:
                        self.assertTrue(entry["not_read"])
            self.assertTrue((folder / "citations.txt").read_text().startswith("Benchmarks cited in the model cards of open-weight text models, %s to %s\n" % (
                result["window"]["since"], result["window"]["until"])))

    def test_the_workflow_asks_without_a_token_and_changes_nothing(self):
        workflow = (ROOT / ".github/workflows/benchmark-citations.yml").read_text()
        self.assertIn("workflow_dispatch:", workflow)
        self.assertRegex(workflow, r'schedule:\n    - cron: "\d+ \d+ \d+ \* \*"')  # once a month
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertIn("benchmark_citations.py collect --days", workflow)
        self.assertIn("benchmark_citations.py tally", workflow)
        self.assertIn("GITHUB_STEP_SUMMARY", workflow)
        self.assertIn("citations.json", workflow)
        for words in ("secrets.", "HF_TOKEN", "git push", "git commit", "gh pr", "contents: write", "pull-requests"):
            self.assertNotIn(words, workflow)
        # Red when a maker, a card or a lookup could not be asked, or the count is too thin for the rules.
        self.assertIn("jq -e '(.problems | length == 0) and .fit_for_the_rules.fit'", workflow)


if __name__ == "__main__":
    unittest.main()
