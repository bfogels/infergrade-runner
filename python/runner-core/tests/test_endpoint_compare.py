"""Two finished speed runs side by side: what may be compared, what it is called, and no winner."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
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


KNOWN = perf.known_lengths(perf.DOCUMENTS)["lengths"]  # what an honest server counts, give or take its chat template


def rows(first_ms=200.0, total_ms=1000.0, count=6, start=1):
    """One finished reply after another, as `account` returns them."""
    return [{"request": n, "outcome": "answered", "kind": perf.KINDS[n % 3], "first_answer_ms": first_ms, "total_ms": total_ms, "first_token_ms": first_ms, "finish_reason": "stop", "separate_thinking": False,
             "inline_thinking": False, "tokens": 50, "thinking_tokens": None, "prompt_tokens": KNOWN[n % 90] + 40, "reused_prompt_tokens": min(600, KNOWN[n % 90]) if n % 3 == 1 else 0,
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
        self.assertEqual(level["second"]["by_kind"]["follow_up"]["reused_prompt_tokens"], 1200)
        self.assertTrue(level["read_alike"])
        self.assertEqual(found["sides"]["first"]["weak_spots"], [])
        self.assertEqual(len(found["notes"]), 1)
        self.assertIn("weight files differ", found["notes"][0], "nothing proves that both sides ran the same model")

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

    def test_the_same_weights_with_another_tokenizer_are_not_controlled(self):
        """The guide promises that only the engine build differs."""
        for files, named in (({"config.json": "7" * 64}, "config.json"), ({"tokenizer.json": "7" * 64}, "tokenizer.json"), ({"config.json": "7" * 64, "tokenizer.json": "8" * 64}, "config.json, tokenizer.json")):
            other = report(rows(150.0), "vllm")
            other["request"]["model"]["files"].update(files)
            found = pair.compare(self.vllm, other)
            with self.subTest(files=files):
                self.assertEqual((found["label"], found["notes"]), ("practical_deployment", []))
                self.assertEqual(found["not_controlled_because"], ["these model files differ or exist on one side only: " + named])
        self.assertEqual(pair.compare(self.vllm, report(rows(150.0), "vllm"))["label"], "controlled")

    def on_cards(self, visible, gpus, first_ms=200.0):
        made = report(rows(first_ms))
        made["hardware"].update(visible_gpus=visible, gpus=["NVIDIA GeForce %s, 595.71.05" % name for name in gpus])
        return made

    def test_other_or_unnamed_cards_are_never_controlled(self):
        mixed, alike = ("RTX 4090", "RTX 3060"), ("RTX 4090", "RTX 4090")
        self.refused("differ in: the card model", self.on_cards("0", mixed), self.on_cards("1", mixed, 150.0))
        for visible, gpus, notes in ((("0", "1"), alike, 1), (("named", "named"), alike, 1), (("0", "named"), alike, 1), (("named", "named"), mixed, 2), (("0", "named"), mixed, 2), (("0", "7"), mixed, 1)):
            found = pair.compare(self.on_cards(visible[0], gpus), self.on_cards(visible[1], gpus, 150.0))
            with self.subTest(visible=visible, gpus=gpus):
                self.assertEqual((found["label"], len(found["notes"])), ("practical_deployment", notes))
        for visible, gpus in (("0", mixed), ("0", alike), (None, mixed), ("0,1", mixed)):
            with self.subTest(visible=visible, gpus=gpus):
                self.assertEqual(pair.compare(self.on_cards(visible, gpus), self.on_cards(visible, gpus, 150.0))["label"], "controlled")

    def test_different_weights_are_always_said(self):
        other = report(rows(150.0))
        other["request"]["model"]["sha256"] = "8" * 64
        self.assertIn("nothing here shows that they come from the same model", pair.compare(self.llama, other)["notes"][0])
        self.assertEqual(pair.compare(self.llama, report(rows(150.0)))["notes"], [])

    def test_a_model_that_is_only_partly_on_the_card_is_no_fair_opponent(self):
        slow = report(rows(900.0))
        for on_card, total, layers, said in ((1, 37, 1, "only 1 of 37 layers"), (36, 37, 36, "only 36 of 37 layers"), (None, 37, 99, "only 0 of 37 layers"), (None, None, 0, "on the processor")):
            slow["reported_server"].update(gpu_layers_offloaded=on_card, gpu_layers_total=total)
            slow["request"]["server"]["gpu_layers"] = layers
            with self.subTest(said=said):
                self.assertIn(said, " ".join(pair.weak_spots(slow)))
        slow["reported_server"].update(gpu_layers_offloaded=37, gpu_layers_total=37)
        slow["request"]["server"]["gpu_layers"] = 99
        self.assertEqual(pair.weak_spots(slow), [])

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

    def test_contradictory_provenance_cannot_become_a_controlled_comparison(self):
        for change in ({"simulated": True}, {"replayed": True}, {"evidence_class": "estimated"},
                       {"runner": {"origin": "replayed"}}, {"stopped_by": "interrupted"}, {"publishable": True}):
            with self.subTest(change=change):
                self.refused("not a completed measurement", second=report(rows(150), **change))
        for key in ("source", "evidence", "evidence_source"):
            for value in ("estimated", "externally_reported"):
                with self.subTest(key=key, value=value):
                    self.refused("not a completed measurement", second=report(rows(150), **{key: value}))
        attached = report(rows(150))
        attached["request"]["server"]["mode"] = "attach"
        self.refused("server mode", second=attached)
        self.assertEqual(pair.compare(self.llama, report(rows(150), simulated=False))["label"], "controlled")
        for change in ({"estimated": True}, {"Externally_Reported": True}, {"source": "Estimated"}, {"origin": "Replayed"}):
            with self.subTest(change=change):
                self.refused("not a completed measurement", second=report(rows(150), **change))

    def test_a_long_level_that_slows_down_is_shown_and_named(self):
        def long(late_ms):
            requests = rows(30.0, 400.0, count=270)
            for row in requests[180:]:
                row["first_answer_ms"] = late_ms if row["request"] % 6 == 0 else 30.0
                row["total_ms"] = late_ms + 400.0 if row["request"] % 6 == 0 else 400.0
            start = 1
            for row in requests:
                end = start + int(row["total_ms"] * 1e6)
                row.update(started_ns=start, ended_ns=end)
                start = end
            made = report(requests)
            made["request"]["limits"]["wall_seconds"] = 300
            made["request"]["load"]["requests_per_level"] = 270
            made["levels"][0]["by_round"] = perf.by_round(requests, 2000, False)
            return json.loads(json.dumps(made))

        found = pair.compare(long(30.0), long(1990.0))
        level = found["levels"][0]
        self.assertEqual([part["first_answer_ms"]["p95"] for part in level["second"]["by_round"]], [30.0, 30.0, 1990.0])
        said = " ".join(found["sides"]["second"]["weak_spots"])
        self.assertIn("the last of 3 rounds was clearly slower: 95th percentile of the first answer 1990 ms, against 30 ms in the first", said)
        self.assertNotIn("clearly slower", " ".join(found["sides"]["first"]["weak_spots"]))
        self.assertGreater(level["second"]["on_time_share"], 0.9)  # the whole level hides it

    def test_shortened_prompts_and_broken_card_readings(self):
        short = rows(150)
        for row in short:
            row["prompt_tokens"] = 100
        self.assertIn("shortened them", " ".join(pair.weak_spots(report(short))))
        uncounted = rows(150)
        for row in uncounted:
            row["prompt_tokens"] = None
        self.assertIn("would not show", " ".join(pair.weak_spots(report(uncounted))))
        self.assertNotIn("would not show", " ".join(pair.weak_spots(report(rows(150)))))
        broken = report(rows(150), card_readings={"source": "nvidia-smi"})
        self.refused("card readings", second=broken)

    def test_consistent_summaries_cannot_hide_contradictory_request_records(self):
        for change in ({"request": 1}, {"kind": "fresh"}, {"total_ms": 120}, {"reused_prompt_tokens": 2100}):
            with self.subTest(change=change):
                requests = rows(150)
                requests[0].update(change)
                self.refused("do not follow from its requests", second=report(requests))
        requests = rows(150)
        requests[0]["reused_prompt_tokens"] = 2100
        reused = report(requests)
        reused["levels"][0]["unexpected_reuse"] = 1
        self.assertTrue(pair.compare(self.llama, reused)["sides"]["second"]["weak_spots"])

    def test_wall_seconds_cover_sequential_loads_but_not_the_sum_of_concurrent_waits(self):
        made = report(rows())
        later = rows(start=6_000_000_001)
        for row in later[3:]:  # two conversations in parallel
            row["started_ns"] -= 3_000_000_000
            row["ended_ns"] -= 3_000_000_000
        level = report(later)["levels"][0]
        level["concurrency"] = 2
        made["levels"].append(level)
        made["request"]["load"]["concurrency"].append(2)
        made["reported_server"]["slots"] = 2
        self.assertEqual([entry["summary"]["seconds_to_drain"] for entry in made["levels"]], [6, 3])
        pair.check(made)  # older receipt with no wall clock
        for wall in (None, False, -1, 0, float("inf"), 8.994):
            with self.subTest(wall=wall), self.assertRaises(lane.HarnessError):
                pair.check(dict(made, wall_seconds=wall))
        pair.check(dict(made, wall_seconds=8.995))
        pair.check(dict(made, wall_seconds=9))
        level["summary"] = perf.summarize(later, 2000, False, 4.0)
        with self.assertRaises(lane.HarnessError):
            pair.check(dict(made, wall_seconds=9))
        pair.check(dict(made, wall_seconds=10))

    def test_partial_clocks_still_bound_the_whole_run(self):
        for key, index in (("started_ns", 0), ("ended_ns", -1)):
            requests = rows()
            requests[index].pop(key)
            made = report(requests, wall_seconds=6)
            made["levels"][0]["summary"] = perf.summarize(requests, 2000, False, 6)
            pair.check(made)
            with self.assertRaises(lane.HarnessError):
                pair.check(dict(made, wall_seconds=5.5))
        requests[-1]["started_ns"] += 100_000_000_000
        with self.assertRaises(lane.HarnessError):
            pair.check(report(requests, wall_seconds=6))

    def test_partial_clocks_at_both_edges_constrain_the_same_load(self):
        requests = rows(start=10**18)
        requests[0].pop("started_ns")
        requests[-1].pop("ended_ns")
        made = report(requests, wall_seconds=5.995)
        made["levels"][0]["summary"] = perf.summarize(requests, 2000, False, 6)
        pair.check(made)
        with self.assertRaises(lane.HarnessError):
            pair.check(dict(made, wall_seconds=5.994))

    def test_a_partial_clock_cannot_inflate_the_on_time_rate(self):
        for omit in (1, 2, 3):
            requests = rows()
            if omit & 1:
                requests[0].pop("started_ns")
            if omit & 2:
                requests[-1].pop("ended_ns")
            for wall in ({}, {"wall_seconds": 10}):
                for drain in (4, 5.994, 5.995, 6, 7):
                    with self.subTest(omit=omit, wall=wall, drain=drain):
                        made = report(requests, **wall)
                        made["levels"][0]["summary"] = perf.summarize(requests, 2000, False, drain)
                        if drain >= 5.995:
                            pair.check(made)
                        else:
                            with self.assertRaises(lane.HarnessError):
                                pair.check(made)

    def test_unanchored_replies_still_occupy_a_slot(self):
        requests = rows()
        for row in requests[:-1]:
            row.pop("started_ns")
            row.pop("ended_ns")
        for sessions, seconds in ((1, 6), (2, 3)):
            for wall in ({}, {"wall_seconds": 10}):
                for drain in (seconds, seconds - 1):
                    with self.subTest(sessions=sessions, wall=wall, drain=drain):
                        made = report(requests, **wall)
                        made["request"]["load"]["concurrency"] = [sessions]
                        made["reported_server"]["slots"] = sessions
                        made["levels"][0].update(concurrency=sessions, summary=perf.summarize(requests, 2000, False, drain))
                        if drain == seconds:
                            pair.check(made)
                        else:
                            with self.assertRaises(lane.HarnessError):
                                pair.check(made)

    def test_different_chats_can_overlap_but_their_own_turns_cannot(self):
        requests = rows()
        for i, row in enumerate(requests):
            row.pop("started_ns")
            row.pop("ended_ns")
            if i < 3:
                row["total_ms"] = 2004
        made = report(requests, wall_seconds=6)
        made["request"]["load"]["concurrency"] = [2]
        made["reported_server"]["slots"] = 2
        made["levels"][0]["concurrency"] = 2
        pair.check(made)
        with self.assertRaises(lane.HarnessError):
            pair.check(dict(made, wall_seconds=5))

    def test_turns_without_clocks_must_fit_between_known_times(self):
        for missing in ((0, 1), (4, 5), (1, 4)):
            requests = rows(start=10**18)
            for row in requests[3:]:
                row["started_ns"] += 10**10
                row["ended_ns"] += 10**10
            for i in missing:
                requests[i].pop("started_ns")
                requests[i].pop("ended_ns")
            made = report(requests)
            level = made["levels"][0]
            level["summary"] = perf.summarize(requests, 2000, False, 16)
            pair.check(made)
            if missing == (1, 4):
                # The middle turn may use the full 5 ms clock tolerance, but no more.
                third = level["requests"][2]
                third["started_ns"] -= 5_000_000
                third["ended_ns"] -= 5_000_000
                pair.check(made)
                third["started_ns"] -= 1
                third["ended_ns"] -= 1
            else:
                level["summary"] = perf.summarize(requests, 2000, False, 14)
            with self.subTest(missing=missing), self.assertRaises(lane.HarnessError):
                pair.check(made)

    def test_without_client_clocks_a_single_reply_still_has_to_fit(self):
        requests = rows()
        for row in requests:
            row.pop("started_ns")
            row.pop("ended_ns")
        pair.check(report(requests, wall_seconds=6))
        with self.assertRaises(lane.HarnessError):
            pair.check(report(requests, wall_seconds=.5))

    def test_missing_figures_stay_missing(self):
        requests = rows(120.0)
        for row in requests[3:]:
            row.update(outcome="failed", first_answer_ms=None, total_ms=None)
        found = pair.compare(self.llama, report(requests, "vllm"))
        second = found["levels"][0]["second"]
        self.assertEqual((second["first_answer_ms"]["p95"], second["finished_ms"]["p95"], second["on_time_share"], second["failed"]), (None, None, 0.5, 3))
        self.assertIsNone(found["levels"][0]["read_alike"])
        self.assertIn("not shown that both servers read the questions alike", found["notes"][1])

    def test_weak_spots_are_shown_beside_the_figures(self):
        requests = rows(120.0)
        for row in requests:
            row["prompt_tokens"] = 2900
        for row in requests[:2]:
            row.update(finish_reason="length", tokens=64)
        weak = report(requests, "vllm", sampler_confirmed_by_server_log=False)
        weak["levels"][0].update(unexpected_reuse=None, preemptions=3)
        weak["request"]["server"]["cards"] = [1]
        found = pair.compare(self.llama, weak)
        said = " ".join(found["sides"]["second"]["weak_spots"])
        for part in ("does not confirm the sampler", "started requests over 3 times", "2 of 6 replies ran into the reply limit", "nobody knows how much"):
            self.assertIn(part, said)
        self.assertIn("different prompt lengths", found["notes"][1])
        self.assertIn("different cards", found["notes"][2])

    def test_a_run_beside_another_load_says_so(self):
        self.assertEqual(pair.weak_spots(self.llama), [])
        self.assertIn("no timing evidence", " ".join(pair.weak_spots(report(rows(), beside_others=True))))

    def test_reuse_and_rounds_must_agree_with_each_document_workload(self):
        for workload in perf.CHATS:
            with self.subTest(workload=workload):
                requests = rows(count=180)
                requests[0]["reused_prompt_tokens"] = 2100
                side = report(requests)
                side["request"]["workload"] = workload
                side["request"]["server"]["context_tokens"] = perf.CHATS[workload] + 64
                level = side["levels"][0]
                level["by_round"] = perf.by_round(requests, 2000, False)
                with self.assertRaisesRegex(lane.HarnessError, "do not follow"):
                    pair.check(side)
                level["unexpected_reuse"] = 1
                pair.check(side)
                level["by_round"][1]["started_ns"] += 1
                with self.assertRaisesRegex(lane.HarnessError, "do not follow"):
                    pair.check(side)

    def test_unknown_reuse_is_a_weak_spot_for_every_document_workload(self):
        for workload in perf.CHATS:
            side = report(rows(120.0), "vllm")
            side["request"]["workload"] = workload
            side["levels"][0]["unexpected_reuse"] = None
            self.assertIn("nobody knows how much", " ".join(pair.weak_spots(side)), workload)

    def test_an_attached_server_proves_nothing_about_its_setup(self):
        attached = report(rows(120.0), None, evidence_tier="community_observation", sampler_confirmed_by_server_log=False, reported_server={})
        attached["request"].update(server={"mode": "attach", "url": "x"}, model={"label": "m"})
        found = pair.compare(self.llama, attached)
        self.assertEqual((found["label"], found["sides"]["second"]["cards"], found["context_tokens"]), ("practical_deployment", None, 16384))
        self.assertEqual(len(found["sides"]["second"]["weak_spots"]), 2)
        self.assertIn("unknown which cards", found["notes"][1])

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
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-1234abcd, 1", CUDA_DEVICE_ORDER="PCI_BUS_ID"):
            self.assertEqual(perf.hardware()["visible_gpus"], "named,1")
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1", CUDA_DEVICE_ORDER="FASTEST_FIRST"):
            self.assertEqual(perf.hardware()["visible_gpus"], "named", "CUDA's own numbers are not those of nvidia-smi")


if __name__ == "__main__":
    unittest.main()
