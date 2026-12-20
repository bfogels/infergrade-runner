"""Two finished speed runs side by side: what may be compared, what it is called, and no winner."""
import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import endpoint_compare as pair, endpoint_performance as perf, managed_vllm as vllm, public_harness as lane

HARDWARE = {"system": "Linux", "architecture": "x86_64", "cpus": 32, "gpus": ["NVIDIA GeForce RTX 4090, 595.71.05"] * 2, "chip": "x", "visible_gpus": "0"}


def rows(first_ms=200.0, total_ms=1000.0, count=6, start=1):
    """One finished reply after another, as `account` returns them."""
    return [{"request": n, "outcome": "answered", "kind": perf.KINDS[n % 3], "first_answer_ms": first_ms, "total_ms": total_ms, "first_token_ms": first_ms, "finish_reason": "stop", "separate_thinking": False,
             "inline_thinking": False, "tokens": 50, "thinking_tokens": None, "prompt_tokens": 2700, "reused_prompt_tokens": 2600 if n % 3 == 1 else 0,
             "started_ns": start + n * 10 ** 9, "ended_ns": start + (n + 1) * 10 ** 9} for n in range(count)]


def report(requests, engine="llama.cpp", target=2000, **changes):
    files = {"config.json": "1" * 64, "model.safetensors": "2" * 64}
    request = {"workload": perf.DOCUMENTS, "load": {"concurrency": [1], "requests_per_level": len(requests)}, "reply": {"max_tokens": 64, "thinking": False},
               "limits": {"wall_seconds": 60, "request_timeout_seconds": 20}, "first_answer_target_ms": target,
               "body": perf.request_body({"workload": perf.DOCUMENTS, "reply": {"max_tokens": 64, "thinking": False}}),
               "model": {"label": "m", "sha256": "3" * 64} if engine == "llama.cpp" else {"label": "m", "repository": "org/m", "revision": "a" * 40, "files": files},
               "server": {"mode": "managed", "binary_sha256": "4" * 64, "context_tokens": 16384, "gpu_layers": 99} if engine == "llama.cpp" else
               {"mode": vllm.MODE, "cards": [0], "format": "awq", "context_tokens": 16384, "max_sessions": 1, "memory_share": 0.9, "prefix_caching": True}}
    made = {"report_version": perf.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "engine": engine, "request": request, "sampler_confirmed_by_server_log": True,
            "workload_sha256": "5" * 64, "client": {"version": "0.15.0"}, "reported_server": {"build": "b1", "chat_template_sha256": "6" * 64, "slots": 1, "context_tokens_per_slot": 16384}, "hardware": dict(HARDWARE),
            "levels": [{"concurrency": 1, "summary": perf.summarize(requests, target), "by_kind": perf.by_kind(requests, target, False), "unexpected_reuse": 0, "requests": requests}]}
    made.update(changes)
    return json.loads(json.dumps(made))


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.llama, self.vllm = report(rows()), report(rows(120.0, 700.0), "vllm")

    def refused(self, message, first=None, second=None):
        with self.assertRaisesRegex(lane.HarnessError, message):
            pair.compare(first or self.llama, second or self.vllm)

    def test_two_engines_are_a_practical_comparison_without_a_winner(self):
        found = pair.compare(self.llama, self.vllm)
        self.assertEqual((found["label"], found["winner"]), ("practical_deployment", None))
        self.assertIn("repeat both in alternating order", found["winner_withheld"])
        self.assertIn("the weight files are not the same", found["not_controlled_because"])
        level = found["levels"][0]
        self.assertEqual([level[side]["first_answer_ms"]["p50"] for side in ("first", "second")], [200.0, 120.0])
        self.assertEqual([level[side]["finished_ms"]["p95"] for side in ("first", "second")], [1000.0, 700.0])
        self.assertEqual([(level[side]["on_time_share"], level[side]["tokens"]) for side in ("first", "second")], [(1.0, 300), (1.0, 300)])
        self.assertEqual(level["second"]["by_kind"]["follow_up"]["reused_prompt_tokens"], 5200)
        self.assertTrue(level["read_alike"])
        self.assertEqual((found["notes"], found["sides"]["first"]["weak_spots"]), ([], []))

    def test_controlled_has_to_be_earned(self):
        newer = report(rows(150.0))
        newer["request"]["server"]["binary_sha256"] = "9" * 64  # only the build
        self.assertEqual((pair.label(self.llama, newer)["label"], pair.compare(self.llama, newer)["winner"]), ("controlled", None))
        other_vllm = copy.deepcopy(self.vllm)
        self.assertEqual(pair.label(self.vllm, other_vllm)["label"], "controlled")
        for path, value in ((("request", "model", "sha256"), "8" * 64), (("request", "server", "gpu_layers"), 20), (("reported_server", "chat_template_sha256"), "7" * 64),
                            (("reported_server", "slots"), 2), (("evidence_tier",), "community_observation")):
            changed = copy.deepcopy(newer)
            node = changed
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path):
                self.assertEqual(pair.label(self.llama, changed)["label"], "practical_deployment")
        for key, value in (("prefix_caching", False), ("memory_share", 0.8), ("reasoning_parser", "qwen3"), ("format", "gptq")):
            changed = copy.deepcopy(self.vllm)
            changed["request"]["server"][key] = value
            with self.subTest(key=key):
                self.assertEqual(pair.label(self.vllm, changed)["label"], "practical_deployment")
        unnamed = copy.deepcopy(self.llama)
        del unnamed["request"]["model"]["sha256"]
        self.assertEqual(pair.label(unnamed, copy.deepcopy(unnamed))["label"], "practical_deployment", "two unknown files are not the same file")

    def test_runs_that_answer_different_questions_are_refused(self):
        for path, value, name in ((("workload_sha256",), "0" * 64, "workload"), (("request", "workload"), "short-chat-30-v1", "workload"), (("request", "reply", "max_tokens"), 128, "reply limit"),
                                  (("request", "reply", "thinking"), True, "thinking mode"), (("request", "limits", "request_timeout_seconds"), 5, "request timeout"),
                                  (("request", "body", "temperature"), 0.5, "settings sent"), (("client", "version"), "0.16.0", "the client"), (("hardware", "gpus"), ["another"], "the hardware"),
                                  (("request", "server", "context_tokens"), 8192, "context per session"), (("request", "server", "cards"), [0, 1], "number of cards")):
            changed = copy.deepcopy(self.vllm)
            node = changed
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            if path[-1] == "thinking":  # the same replies, summarized as that mode would
                for row in changed["levels"][0]["requests"]:
                    row["separate_thinking"] = True
                again = changed["levels"][0]["requests"]
                changed["levels"][0].update(summary=perf.summarize(again, 2000, True), by_kind=perf.by_kind(again, 2000, True))
            with self.subTest(path=path):
                self.refused("differ in: .*" + name, second=changed)
        self.refused("load levels", second=report(rows(120.0, count=9), "vllm"))
        self.refused("first answer target", second=report(rows(120.0), "vllm", target=1000))

    def test_only_complete_and_consistent_reports_count(self):
        self.refused("only complete", second=dict(self.vllm, state="incomplete"))
        self.refused("did not record the hardware", second={key: value for key, value in self.vllm.items() if key != "hardware"})
        self.refused("copies of one run", second=copy.deepcopy(self.llama))
        for change in (lambda level: level["summary"].update(on_time=99), lambda level: level["summary"].update(seconds_to_drain=0.1), lambda level: level["requests"].pop(),
                       lambda level: level["summary"]["first_answer_ms"].update(p50=1.0), lambda level: level["by_kind"]["first"].update(tokens=1)):
            changed = copy.deepcopy(self.vllm)
            change(changed["levels"][0])
            self.refused("do not follow from its requests", second=changed)
        empty = copy.deepcopy(self.vllm)
        empty["levels"] = []
        self.refused("every load level", second=empty)
        self.refused("unexpected shape", second=dict(self.vllm, levels=[{}]))

    def test_missing_figures_stay_missing(self):
        requests = rows(120.0)
        for row in requests[3:]:
            row.update(outcome="failed", first_answer_ms=None, total_ms=None)
        found = pair.compare(self.llama, report(requests, "vllm"))
        second = found["levels"][0]["second"]
        self.assertEqual((second["first_answer_ms"]["p95"], second["finished_ms"]["p95"], second["on_time_share"], second["failed"]), (None, None, 0.5, 3))
        self.assertIsNone(found["levels"][0]["read_alike"])
        self.assertIn("not shown that both servers read the questions alike", found["notes"][0])

    def test_weak_spots_are_shown_beside_the_figures(self):
        requests = rows(120.0)
        for row in requests:
            row["prompt_tokens"] = 2900
        for row in requests[:2]:
            row["finish_reason"] = "length"
        weak = report(requests, "vllm", sampler_confirmed_by_server_log=False)
        weak["levels"][0]["unexpected_reuse"] = None
        weak["request"]["server"]["cards"] = [1]
        found = pair.compare(self.llama, weak)
        said = " ".join(found["sides"]["second"]["weak_spots"])
        for part in ("does not confirm the sampler", "2 of 6 replies ran into the reply limit", "nobody knows how much"):
            self.assertIn(part, said)
        self.assertIn("different prompt lengths", found["notes"][0])
        self.assertIn("different cards", found["notes"][1])

    def test_an_attached_server_proves_nothing_about_its_setup(self):
        attached = report(rows(120.0), None, evidence_tier="community_observation", sampler_confirmed_by_server_log=False, reported_server={})
        attached["request"].update(server={"mode": "attach", "url": "x"}, model={"label": "m"})
        found = pair.compare(self.llama, attached)
        self.assertEqual((found["label"], found["sides"]["second"]["cards"], found["context_tokens"]), ("practical_deployment", None, 16384))
        self.assertEqual(len(found["sides"]["second"]["weak_spots"]), 2)
        self.assertIn("unknown which cards", found["notes"][0])

    def test_cards_of_a_llama_cpp_run(self):
        for visible, layers, wanted in (("0,1", 99, ["0", "1"]), (None, 99, ["0", "1"]), ("", 99, []), ("0", 0, [])):
            changed = copy.deepcopy(self.llama)
            changed["hardware"]["visible_gpus"], changed["request"]["server"]["gpu_layers"] = visible, layers
            self.assertEqual(pair.cards(changed), wanted)

    def test_folders_are_read_as_they_were_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            one, two = Path(temporary) / "one", Path(temporary) / "two"
            for folder, made in ((one, self.llama), (two, self.vllm)):
                folder.mkdir()
                (folder / "report.json").write_text(json.dumps(made))
            self.assertEqual(pair.run(one, two)["label"], "practical_deployment")
            with self.assertRaisesRegex(lane.HarnessError, "with itself"):
                pair.run(one, one)
            with self.assertRaisesRegex(lane.HarnessError, "report.json"):
                pair.run(one, Path(temporary))


class CommandTests(unittest.TestCase):
    def command(self, *words):
        parser, out, err = argparse.ArgumentParser(), io.StringIO(), io.StringIO()
        perf.add_arguments(parser)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            return perf.command(parser.parse_args(words)), out.getvalue(), err.getvalue()

    def test_one_command_for_a_run_a_comparison_and_the_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            for name, made in (("one", report(rows())), ("two", report(rows(120.0), "vllm"))):
                (Path(temporary) / name).mkdir()
                (Path(temporary) / name / "report.json").write_text(json.dumps(made))
            code, out, _err = self.command("--compare", temporary + "/one", temporary + "/two")
            self.assertEqual((code, json.loads(out)["winner"]), (0, None))
            self.assertEqual(self.command("--compare", temporary + "/one", temporary + "/none")[0], 2)
            self.assertIn("--output is required", self.command("--request-file", "x")[2])
            with mock.patch.object(vllm, "prepare", return_value={"label": "m"}) as prepare:
                self.assertEqual(json.loads(self.command("--prepare-vllm", "org/m@" + "a" * 40, "--output", temporary + "/model")[1]), {"model": {"label": "m"}})
            self.assertEqual(prepare.call_args[0][:2], ("org/m@" + "a" * 40, Path(temporary + "/model")))
            refusal = vllm.ServerFailure("out_of_memory_at_load")
            (Path(temporary) / "request.json").write_text("{}")
            with mock.patch.object(perf, "run", side_effect=refusal):
                code, _out, err = self.command("--request-file", temporary + "/request.json", "--output", temporary + "/run")
            self.assertEqual((code, "out_of_memory_at_load" in err, refusal.code), (2, True, "out_of_memory_at_load"))

    def test_a_card_chosen_by_serial_number_is_not_named(self):
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-1234abcd, 1"):
            self.assertEqual(perf.hardware()["visible_gpus"], "named,1")


if __name__ == "__main__":
    unittest.main()
