"""Comparing finished runs: only fair pairs, no verdict from runs that cannot carry one, and every result with its limit."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
import zlib

from infergrade import cli
from infergrade import paired_difference as paired
from infergrade import public_harness as lane
from infergrade import public_harness_compare as pair
from infergrade import public_harness_evidence as evidence


class CompareTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def made(self, name, wrong=(), panel="mmlu-pro-compare-350-v1", model="a", scores=None, identity=(), items=(), regrade=(), server=(), seal=True, seed=1, temperature=0.0, limit=4096, **report):
        """A finished and regraded run in which every question is right except `wrong`. `items` changes the first items."""
        pinned = lane.load_panel(panel)
        metrics, ids = lane.METRICS[pinned["benchmark"]], pinned["item_ids"]
        rows = [lane._item(item, "%s-%s-%s" % (model, n in wrong, seed), "stop", 100, 50, 1.5, None, dict.fromkeys(metrics, scores[n] if scores else float(n not in wrong)), metrics, limit)
                for n, item in enumerate(ids)]
        for row, change in zip(rows, items):
            row.update(change)
        known = {"panel_id": panel, "panel_sha256": lane._digest(pinned), "protocol": "paired_v1", "limits": {"output_tokens_per_item": limit, "x": 1},
                 "model": {"label": model, "sha256": model * 64}, "port": ord(model),
                 "runner": {"v": 1}, **dict(identity)}
        known["limits"] = {"request_timeout_seconds": 120, **known["limits"]}
        requested = {"paired_v1": "off", "reference_v1": "on", "default_v1": "no_switch_sent"}[known["protocol"]]
        if requested == "no_switch_sent":  # what a managed server shows before the first question
            server = {"prompt_without_switch": "same_as_on", **dict(server)}
        known.setdefault("sampler", {"settings": {"temperature": temperature}, "source": "https://huggingface.co/org/model/blob/" + "a" * 40 + "/README.md"} if requested != "off" else None)
        if "generation" not in known:
            known["generation"] = lane.generation_config({**known, "seed": seed})
        known["server"] = {"mode": "managed", **known.get("server", {})}
        made = {"report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": known, "identity_sha256": lane._digest(known), "items": rows,
                "summary": lane.summarize(rows, metrics), "thinking": {"requested": requested}, "attempts": [{"started_unix": zlib.crc32(name.encode()), "wall_seconds": 600.0}],
                "reported_server": {"build": "b1", "chat_template_sha256": "t", "context_tokens_per_slot": 8192, "slots": 1, "gpu_layers_offloaded": 9, "gpu_layers_total": 9, **dict(server)}, **report}
        folder = self.work / name
        folder.mkdir(exist_ok=True)
        (folder / "report.json").write_text(json.dumps(made))
        if seal:
            self.seal(folder, metrics, regrade)
        return folder

    def seal(self, folder, metrics=("correct",), regrade=()):
        """What `rescore` would write for the report as it is now."""
        made = lane._load(folder / "report.json")
        sums = {name: sum(item["scores"][name] for item in made["items"]) for name in metrics}
        total = {name: value / len(made["items"]) if name in lane._CONTINUOUS else int(value) for name, value in sums.items()}
        again = {"rescore_version": lane.RESCORE_VERSION, "model_server_used": False, "authors_scorer_commit": None,
                 "identity_sha256": made["identity_sha256"], "report_sha256": lane._digest(made), "items": len(made["items"]), "harness_regrade_identical": True, "authors_scorer_identical": None,
                 "metrics": {name: {"run": total[name], "harness_regrade_mismatches": []} for name in metrics}, **dict(regrade)}
        (folder / "rescore.json").write_text(json.dumps(again))

    def test_a_matching_digest_does_not_resolve_conflicting_document_kinds_or_outcomes(self):
        panel = "mmlu-pro-28-v1"
        for role, other_kind in (("report", ("rescore_version", lane.RESCORE_VERSION)),
                                 ("regrade", ("report_version", lane.REPORT_VERSION))):
            kinds = (other_kind, ("compare_version", pair.COMPARE_VERSION), ("curve_check_version", pair.CURVE_CHECK_VERSION))
            changes = [{key: value} for key, version in kinds for value in (None, version)]
            changes.extend([{"stopped_by": "interrupted"}, {"server_failure": "exit"}, {"publishable": True}])
            for change in changes:
                with self.subTest(role=role, change=change):
                    args = change if role == "report" else {"regrade": change}
                    folder = self.made("mixed", panel=panel, **args)
                    with self.assertRaisesRegex(lane.HarnessError, "conflicting"):
                        pair.load(folder)

        # A nested reference to another document does not change the enclosing kind.
        extra = {"extension": {"compare_version": pair.COMPARE_VERSION}, "stopped_by": None, "publishable": False}
        pair.load(self.made("control", panel=panel, regrade=extra, **extra))

    def test_a_complete_managed_report_cannot_end_in_an_explicitly_failed_attempt(self):
        def read(last):
            attempts = [{"outcome": "interrupted"}, last]
            return pair.load(self.made("resumed", panel="mmlu-pro-28-v1", attempts=attempts))

        read({})  # Some older records omit the outcome.
        read({"outcome": "finished"})
        for value in ("running", "interrupted", "failed", "killed", "refused", None, False, []):
            with self.subTest(outcome=value), self.assertRaisesRegex(lane.HarnessError, "last attempt"):
                read({"outcome": value})

    def test_recorded_managed_command_must_match_the_run(self):
        for slots in (1, 3):
            request = {"model": {"label": "a", "path": "<model>"},
                       "server": {"binary": "<llama-server>", "context_tokens": 8192, "gpu_layers": 9}}
            identity = {"server": {"context_tokens": 8192, "gpu_layers": 9}}
            if slots > 1:
                identity["concurrency"] = slots
            command = lane.server_command(request, 5000, slots)

            def read(arguments, label="a", port=5000):
                return pair.load(self.made("settings", panel="mmlu-pro-28-v1", server={"slots": slots},
                                           identity=dict(identity, port=port), model_label=label,
                                           requested_server=arguments))

            launch = {"arguments": command}
            read(launch)
            read(None, None)
            with self.assertRaisesRegex(lane.HarnessError, "model label"):
                read(launch, label="other")
            for flag in ("--port", "-np", "-c", "-ngl", "--alias"):
                changed = command.copy()
                changed[command.index(flag) + 1] = "2"
                with self.subTest(slots=slots, flag=flag), self.assertRaisesRegex(lane.HarnessError, "launch"):
                    read({"arguments": changed})
            for invalid in ({}, [], {"arguments": command + ["-c", "4096"]}):
                with self.assertRaisesRegex(lane.HarnessError, "launch"):
                    read(invalid)
            for port in (True, 0, 65536, "5000"):
                with self.assertRaisesRegex(lane.HarnessError, "launch"):
                    read({"arguments": lane.server_command(request, port, slots)}, port=port)

    def test_contributing_attempts_must_agree_on_server_observations(self):
        def read(first, last, **fields):
            attempts = [{"outcome": "interrupted", "server": first, **fields},
                        {"outcome": "finished", "server": last}]
            return pair.load(self.made("resumed", panel="mmlu-pro-28-v1", attempts=attempts))

        read({"build": "older"}, {"build": "b1"}, asked=False, server_logged={"generations": 0})
        read({"build": "b1"}, None, asked=True)
        with self.assertRaisesRegex(lane.HarnessError, "attempt"):
            read([], None, asked=True)
        for key, wrong in (("context_tokens_per_slot", 512), ("gpu_layers_total", 10), ("slots", True),
                           ("chat_template_sha256", "other"), ("build", "different")):
            for change in ({"asked": True}, {"server_logged": {"generations": 1}}):
                with self.subTest(key=key, earlier=change), self.assertRaisesRegex(lane.HarnessError, "attempt"):
                    read({key: wrong}, None, **change)
            with self.subTest(key=key), self.assertRaisesRegex(lane.HarnessError, "attempt"):
                read(None, {key: wrong})
        # The final report can omit a field that two contributing attempts recorded.
        with self.assertRaisesRegex(lane.HarnessError, "attempt"):
            read({"served_model_sha256": "one"}, {"served_model_sha256": "two"}, asked=True)

    def test_managed_library_identity_is_checked_before_comparing_runs(self):
        def read(**server):
            return pair.load(self.made("libraries", panel="mmlu-pro-28-v1", identity={"server": server}))

        legacy = read()
        current = read(beside_binary_sha256=lane._digest([]))
        self.assertIsNone(pair.unfair(legacy, read()))
        self.assertIsNone(pair.unfair(current, read(beside_binary_sha256=lane._digest([]))))
        self.assertIn("server", pair.unfair(legacy, current))
        self.assertIn("server", pair.unfair(current, read(beside_binary_sha256="f" * 64)))
        for value in (None, False, [], {}, 1, "", "a" * 63, "a" * 65, "A" * 64, "g" * 64):
            with self.subTest(value=value), self.assertRaisesRegex(lane.HarnessError, "library digest"):
                read(beside_binary_sha256=value)

    def test_managed_server_counts_must_be_possible_before_comparison(self):
        def read(**seen):
            return pair.load(self.made("control", panel="mmlu-pro-28-v1", server=seen))

        for field, value in (("slots", True), ("slots", -1), ("slots", 1.0), ("context_tokens_per_slot", 8192.0),
                             ("context_tokens_per_slot", 0), ("gpu_layers_total", 9.0), ("gpu_layers_offloaded", True),
                             ("gpu_layers_offloaded", 2.5), ("gpu_layers_offloaded", -1), ("gpu_layers_offloaded", 10)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(lane.HarnessError, "server count"):
                read(**{field: value})
        for total, offloaded in ((None, None), (0, 0), (9, 0), (9, 4), (9, 9)):
            with self.subTest(total=total, offloaded=offloaded):
                read(gpu_layers_total=total, gpu_layers_offloaded=offloaded)

    def test_managed_observations_must_confirm_explicit_settings(self):
        def read(request, offloaded=9, total=9, context=8192, slots=1):
            observed = dict(gpu_layers_offloaded=offloaded, gpu_layers_total=total,
                            context_tokens_per_slot=context, slots=slots)
            return pair.load(self.made("settings", panel="mmlu-pro-28-v1", identity={"server": request}, server=observed))

        for layers, done, total in ((0, None, None), (999, 9, 9), (4, 4, 9), (4, 5, 9)):
            read({"context_tokens": 8192, "gpu_layers": layers}, done, total)
        # Older identities do not establish a requested slot count.
        read({}, None, None, context=None, slots=4)
        for layers, done, total in ((999, 8, 9), (999, 0, 9), (4, 3, 9), (4, None, None), (4, 4, None),
                                    (True, 9, 9), (4.0, 9, 9), (-1, 9, 9), (1000, 9, 9)):
            with self.subTest(layers=layers, done=done, total=total), self.assertRaisesRegex(lane.HarnessError, "gpu_layers"):
                read({"gpu_layers": layers}, done, total)
        for asked, seen in ((8192, 4096), (8192, None), (8192.0, 8192), (511, 511), (1048577, 1048577)):
            with self.subTest(asked=asked, seen=seen), self.assertRaisesRegex(lane.HarnessError, "context_tokens"):
                read({"context_tokens": asked}, context=seen)

    def test_omitting_requested_concurrency_cannot_raise_the_quality_slot_limit(self):
        def read(slots):
            return pair.load(self.made("legacy", panel="mmlu-pro-28-v1", server={"slots": slots}))

        # Historical receipts need not establish a requested load.
        for slots in (None, 1, lane.documents.MAX_CONCURRENCY):
            with self.subTest(slots=slots):
                self.assertNotIn("concurrency", read(slots)["identity"])
        for slots in (lane.documents.MAX_CONCURRENCY + 1, 32, 64):
            with self.subTest(slots=slots), self.assertRaisesRegex(lane.HarnessError, "slots"):
                read(slots)

    def test_protocol_must_match_effective_generation_even_after_regrade(self):
        for protocol in ("paired_v1", "reference_v1", "default_v1"):
            folder = self.made("control", panel="mmlu-pro-28-v1", identity={"protocol": protocol}, temperature=1.0)
            original = pair.load(folder)
            changes = [
                ("temperature", lambda g: g.update(temperature=1.2)),
                ("max_tokens", lambda g: g.update(max_tokens=130)),
                ("timeout", lambda g: g.update(timeout=0)),
                ("penalty", lambda g: g["extra_body"].update(repeat_penalty=2.0)),
                ("thinking", lambda g: g["extra_body"].update(chat_template_kwargs={"enable_thinking": protocol != "reference_v1"})),  # for default_v1: any switch at all
                ("empty switch", lambda g: g["extra_body"].update(chat_template_kwargs={})),
                ("missing", lambda g: g.pop("extra_body")),
                ("seed", lambda g: g.update(seed=2 if protocol == "paired_v1" else lane.MAX_SEED + 1)),
                ("boolean", lambda g: g.update(seed=True)),
            ]
            for name, change in changes:
                with self.subTest(protocol=protocol, field=name):
                    generation = copy.deepcopy(original["identity"]["generation"])
                    change(generation)
                    made = self.made("changed", panel="mmlu-pro-28-v1", identity={"protocol": protocol, "generation": generation}, temperature=1.0)
                    with self.assertRaises(lane.HarnessError):
                        pair.load(made)

    def test_thinking_and_sampler_cannot_contradict_the_protocol(self):
        for protocol, wrong in (("paired_v1", "on"), ("reference_v1", "off"), ("paired_v1", "no_switch_sent"), ("reference_v1", "no_switch_sent"), ("default_v1", "on"), ("default_v1", "off"), ("default_v1", "model_default")):
            with self.subTest(protocol=protocol, field="thinking", wrong=wrong), self.assertRaisesRegex(lane.HarnessError, "contradicts the protocol"):
                pair.load(self.made("mode", panel="mmlu-pro-28-v1", identity={"protocol": protocol}, thinking={"requested": wrong}))
            generation = pair.load(self.made("control", panel="mmlu-pro-28-v1", identity={"protocol": protocol}))["identity"]["generation"]
            identity = {"protocol": protocol, "generation": generation, "sampler": {} if protocol == "paired_v1" else None}
            folder = self.made("sampler", panel="mmlu-pro-28-v1", identity=identity)
            with self.subTest(protocol=protocol, field="sampler"), self.assertRaises(lane.HarnessError):
                pair.load(folder)

        # The default seed is recorded even when a request cannot name one.
        with self.assertRaisesRegex(lane.HarnessError, "seed"):
            pair.load(self.made("greedy", panel="mmlu-pro-28-v1", identity={"protocol": "reference_v1"}, seed=2))

    def test_offline_regrade_requires_consistent_scorer_evidence(self):
        folder = self.made("official", panel="ifbench-30-v1")
        path = folder / "rescore.json"
        again = lane._load(path)
        again.update(authors_scorer_commit=lane.load_pins()["scorers"]["ifbench"]["commit"], authors_scorer_identical=True)
        for grade in again["metrics"].values():
            grade.update(authors_scorer=int(grade["run"]), authors_scorer_mismatches=[])
        path.write_text(json.dumps(again))
        pair.load(folder)
        for name in ("run", "authors_scorer"):
            for number in (30.0, 30 + 1e-10):
                with self.subTest(field=name, number=number):
                    broken = json.loads(json.dumps(again))
                    broken["metrics"]["prompt_level_strict"][name] = number
                    path.write_text(json.dumps(broken))
                    with self.assertRaisesRegex(lane.HarnessError, "regrade"):
                        pair.load(folder)
        for section, changes in (("top", {"model_server_used": True, "rescore_version": "unknown", "harness_regrade_identical": "false",
                                         "authors_scorer_identical": 1, "authors_scorer_commit": "0" * 40}),
                                 ("strict", {"authors_scorer_mismatches": [1], "authors_scorer": 29, "harness_regrade_mismatches": "", "run": "30"})):
            for field, value in changes.items():
                with self.subTest(field=field):
                    broken = json.loads(json.dumps(again))
                    target = broken if section == "top" else broken["metrics"]["prompt_level_strict"]
                    target[field] = value
                    path.write_text(json.dumps(broken))
                    with self.assertRaisesRegex(lane.HarnessError, "regrade"):
                        pair.load(folder)
                    del target[field]
                    path.write_text(json.dumps(broken))
                    with self.assertRaisesRegex(lane.HarnessError, "regrade"):
                        pair.load(folder)
        with self.assertRaisesRegex(lane.HarnessError, "regrade"):
            pair.load(self.made("no-scorer", regrade={"authors_scorer_identical": True}))

    def edit(self, folder, change, seal):
        report = lane._load(folder / "report.json")
        change(report)
        (folder / "report.json").write_text(json.dumps(report))
        if seal:
            self.seal(folder)

    def test_the_plans_cases_get_the_plans_answers(self):
        reference = self.made("q8", range(100))
        for label, wrong, verdict, change in (("nothing changed", range(100), "no_damage_beyond_margin", (0, 0)), ("a collapse", range(160), "damage_beyond_margin", (0, 60)),
                                              ("too close to call", list(range(95)) + list(range(100, 109)), "unresolved", (5, 9))):
            with self.subTest(label):
                found = pair.run(reference, self.made("q4", wrong, model="b"), 0.03, 0.05)
                answer = found["metrics"]["correct"]
                self.assertEqual((answer["verdict"], (answer["gains"], answer["losses"]), len(answer["changed_items"])), (verdict, change, sum(change)))
                self.assertEqual((found["items"], found["publishable"], found["same_model_file"]), (350, False, False))
                self.assertEqual(answer["passed"], {"comparator": 250, "candidate": 350 - len(wrong)})

    def test_attempt_start_records_are_checked_before_excluding_shared_replies(self):
        one = self.made("one", panel="mmlu-pro-28-v1")
        start = lane._load(one / "report.json")["attempts"][0]["started_unix"]

        def compare(starts):
            attempts = [{"started_unix": value, "wall_seconds": 1.0} for value in starts]
            other = self.made("two", panel="mmlu-pro-28-v1", model="b", attempts=attempts)
            return pair.run(one, other, 0.03, 0.05)

        compare([10, 10, 11])  # Short retries can start in the same second within one run.
        for starts in ([], [None], [False], [0], [-1], [1.5], [10**400], [str(start)], [{}], [[]], [11, 10]):
            with self.subTest(starts=starts), self.assertRaisesRegex(lane.HarnessError, "attempt start"):
                compare(starts)
        for attempts in (None, [{}]):
            other = self.made("other", panel="mmlu-pro-28-v1", model="b")
            self.edit(other, lambda r: r.pop("attempts") if attempts is None else r.update(attempts=attempts), seal=True)
            with self.assertRaisesRegex(lane.HarnessError, "attempt start"):
                pair.run(one, other, 0.03, 0.05)

    def test_whole_run_seconds_requires_valid_attempt_times_within_each_run_budget(self):
        def run(name, model, times, limit=10):
            attempts = [{"started_unix": ord(model) + i, "wall_seconds": value} for i, value in enumerate(times)]
            if times[-1] is ...:
                attempts[-1].pop("wall_seconds")
            limits = {"wall_seconds": limit, "output_tokens_per_item": 4096}
            return self.made(name, panel="mmlu-pro-28-v1", identity={"limits": limits}, model=model, attempts=attempts)

        one = run("one", "a", [8])
        # A killed attempt may have saved no time yet. Keep the charge for every other try.
        resumed = run("two", "b", [0.0, 0.25, 9.75])
        self.assertEqual(pair.run(one, resumed, 0.03, 0.05)["whole_run_seconds"], {"comparator": 8, "candidate": 10})
        for times in ([...], [None], ["2"], [True], [-1, 5], [1, 0], [10**400], [1e308, 1e308], [5, 5.001]):
            with self.subTest(times=times), self.assertRaisesRegex(lane.HarnessError, "wall"):
                pair.run(one, run("two", "b", times), 0.03, 0.05)
        for limit in (False, 10.0, "10", 9, 10**400):
            with self.subTest(limit=limit), self.assertRaisesRegex(lane.HarnessError, "wall"):
                pair.run(run("one", "a", [1], limit), run("two", "b", [2], limit), 0.03, 0.05)

    def test_a_repeat_is_named_as_one(self):
        found = pair.run(self.made("one"), self.made("two"), 0.03, 0.05)
        self.assertEqual((found["same_model_file"], found["replies_that_differ"]), (True, 0))
        with self.assertRaisesRegex(lane.HarnessError, "with itself"):
            pair.run(self.work / "one", self.work / "one", 0.03, 0.05)
        shutil.copytree(self.work / "one", self.work / "copy")
        with self.assertRaisesRegex(lane.HarnessError, "copies of one run"):
            pair.run(self.work / "one", self.work / "copy", 0.03, 0.05)
        self.edit(self.work / "copy", lambda report: report["attempts"].append({"started_unix": 5, "wall_seconds": 1.0}), seal=True)
        with self.assertRaisesRegex(lane.HarnessError, "share replies"):  # copied half way, then finished on its own
            pair.run(self.work / "one", self.work / "copy", 0.03, 0.05)

    def test_continuous_scores_use_the_grouped_interval(self):
        size = len(lane.load_panel("mrcr-2needle-12-v1")["item_ids"])
        found = pair.run(self.made("one", panel="mrcr-2needle-12-v1", scores=[0.9] * size), self.made("two", panel="mrcr-2needle-12-v1", model="b", scores=[0.5 + n / 100 for n in range(size)]), 0.03, 0.05)
        self.assertEqual((found["metrics"]["mrcr_score"]["groups"], "gains" in found["metrics"]["mrcr_score"]), (size, False))

    def test_an_unfair_pair_is_refused(self):
        reference = self.made("q8")
        for label, change, message in (("limits", {"identity": {"limits": {"output_tokens_per_item": 4096, "x": 2}}}, "differ in: limits"), ("protocol", {"identity": {"protocol": "reference_v1"}}, "protocol"),
                                       ("no thinking switch", {"identity": {"protocol": "default_v1"}}, "differ in: generation, protocol, sampler"),
                                       ("our code", {"identity": {"runner": {"v": 2}}}, "runner"), ("panel", {"panel": "mmlu-pro-28-v1"}, "panel_id"),
                                       ("engine", {"server": {"build": "b2"}}, "build"), ("template", {"server": {"chat_template_sha256": "u"}}, "chat_template"),
                                       ("half on the GPU", {"server": {"gpu_layers_offloaded": 4}}, "gpu_layers"), ("one attached", {"evidence_tier": "community_observation"}, "managed"), ("another context", {"server": {"context_tokens_per_slot": 4096}}, "context_tokens")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                pair.run(reference, self.made("q4", model="b", **change), 0.03, 0.05)

    def test_unfinished_or_unproven_runs_are_refused(self):
        reference = self.made("q8")
        for label, change, message in (("incomplete", {"state": "incomplete"}, "complete runs"), ("older report", {"report_version": "old"}, "complete runs"),
                                       ("a run without its seed", {"identity": {"generation": {}}}, "which seed"),
                                       ("regrade of another run", {"regrade": {"identity_sha256": "x"}}, "regrade"), ("regrade differs", {"regrade": {"harness_regrade_identical": False}}, "regrade"),
                                       ("authors differ", {"regrade": {"authors_scorer_identical": False}}, "regrade"),
                                       ("a listed mismatch", {"regrade": {"metrics": {"correct": {"run": 350, "harness_regrade_mismatches": [1]}}}}, "regrade"),
                                       ("another total", {"regrade": {"metrics": {"correct": {"run": 300, "harness_regrade_mismatches": []}}}}, "regrade")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                pair.run(reference, self.made("q4", model="b", **change), 0.03, 0.05)
        (self.work / "q4/rescore.json").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "rescore"):
            pair.load(self.work / "q4")  # callers that judge model files or builds still need the regrade

    def strict(self, comparator, candidate, **options):
        """The comparison as callers get it that do not ask for caveats: every weak spot withholds."""
        return pair.compare([pair.load(comparator)], [pair.load(candidate)], 0.03, 0.05, **options)

    def test_a_regrade_that_is_missing_or_could_not_run_is_a_caveat_and_one_that_contradicts_the_report_is_refused(self):
        reference, candidate = self.made("q8"), self.made("q4", range(100), model="b")
        (candidate / "rescore.json").unlink()
        found = pair.run(reference, candidate, 0.03, 0.05)
        self.assertEqual((found["metrics"]["correct"]["verdict"], found["weak_spots"], found["caveats"]["comparator"]), ("damage_beyond_margin", {"comparator": [], "candidate": []}, []))
        self.assertEqual(found["caveats"]["candidate"], [{"caveat": "regrade_missing", "words": "the offline regrade has not run, so its grades rest on the run's own grading alone"}])
        # A regrade of another report says nothing about this one. The report still has to agree with itself.
        report = lane._load(candidate / "report.json")
        (candidate / "rescore.json").write_text(json.dumps({"report_sha256": "0" * 64, "harness_regrade_identical": True}))
        self.assertEqual([one["caveat"] for one in pair.run(reference, candidate, 0.03, 0.05)["caveats"]["candidate"]], ["regrade_of_another_report"])
        (candidate / "rescore.json").unlink()
        # What `rescore` leaves when it ends without grades: the kind decides.
        note = {"rescore_version": lane.RESCORE_VERSION, "identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report)}
        (candidate / lane.REGRADE_FAILED).write_text(json.dumps({**note, "kind": lane.REGRADE_NOT_RUN, "reason": "the harness is not prepared"}))
        told = pair.run(reference, candidate, 0.03, 0.05)["caveats"]["candidate"]
        self.assertEqual((told[0]["caveat"], "the harness is not prepared" in told[0]["words"]), ("regrade_could_not_run", True))
        (candidate / lane.REGRADE_FAILED).write_text(json.dumps({**note, "kind": lane.REGRADE_CONTRADICTED, "reason": "saved log changed since the run: x"}))
        with self.assertRaisesRegex(lane.HarnessError, "contradicts its saved files: saved log changed"):
            pair.run(reference, candidate, 0.03, 0.05)
        # A note about another report is no note about this one, and one of an unknown kind is none either.
        for stale in ({**note, "report_sha256": "1" * 64, "kind": lane.REGRADE_CONTRADICTED, "reason": "x"}, {**note, "kind": "other", "reason": "x"}):
            (candidate / lane.REGRADE_FAILED).write_text(json.dumps(stale))
            self.assertEqual([one["caveat"] for one in pair.run(reference, candidate, 0.03, 0.05)["caveats"]["candidate"]], ["regrade_missing"])
        # A regrade of this very report that is there has to agree, whatever a later note says about a regrade that could not run.
        self.seal(candidate)
        (candidate / lane.REGRADE_FAILED).write_text(json.dumps({**note, "kind": lane.REGRADE_NOT_RUN, "reason": "out of time"}))
        self.assertEqual(pair.run(reference, candidate, 0.03, 0.05)["caveats"]["candidate"], [])
        self.seal(candidate, regrade={"harness_regrade_identical": False})
        with self.assertRaisesRegex(lane.HarnessError, "regrade is missing or disagrees"):
            pair.run(reference, candidate, 0.03, 0.05)

    def test_a_run_that_counts_questions_without_a_grade_as_not_right_is_not_paired(self):
        folder = self.made("q4", model="b", seal=False)
        report = lane._load(folder / "report.json")
        report["items"][0].update(status="ungraded", scores=None)
        report["summary"] = lane.summarize(report["items"], ("correct",))
        self.assertEqual((report["summary"]["scores"]["correct"]["passed"], report["summary"]["without_a_grade"]["items"]), (349, 1), "the run itself keeps its score")
        (folder / "report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(lane.HarnessError, "1 of 350 questions without a grade.*needs a grade on both sides"):
            pair.run(self.made("q8"), folder, 0.03, 0.05)

    def test_an_edited_report_is_refused_even_with_a_matching_regrade(self):
        def scores(value):
            return lambda report: [item["scores"].update(correct=value) for item in report["items"]]
        for label, change, message in (("a repeated question", lambda r: r["items"].__setitem__(-1, r["items"][0]), "panel's order"), ("another order", lambda r: r["items"].reverse(), "panel's order"),
                                       ("unknown questions", lambda r: [item.update(item_id=n) for n, item in enumerate(r["items"])], "panel's order"), ("a lost question", lambda r: r["items"].pop(), "panel's order"),
                                       ("scores of 7", scores(7), "valid grade"), ("scores of 0.99", scores(0.99), "valid grade"), ("scores that are true", scores(True), "valid grade"),
                                       ("other scores", scores(0.0), "summary"), ("hidden cut-offs", lambda r: [item.update(hit_token_cap=True, finish_reason="max_tokens") for item in r["items"]], "summary"),
                                       ("other limits", lambda r: r["identity"]["limits"].update(x=2), "recorded ones")):
            with self.subTest(label):
                reference, candidate = self.made("q8"), self.made("q4", model="b")
                for folder in (reference, candidate):
                    self.edit(folder, change, seal=False)
                with self.assertRaisesRegex(lane.HarnessError, "not the one that was regraded"):
                    pair.load(candidate)
                with self.assertRaisesRegex(lane.HarnessError, message):  # a regrade of another report is no regrade: the report still contradicts itself
                    pair.run(reference, candidate, 0.03, 0.05)
                for folder in (reference, candidate):
                    self.seal(folder)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    pair.run(reference, candidate, 0.03, 0.05)

    def test_even_matching_totals_cannot_hide_impossible_single_replies(self):
        for change in ({"finish_reason": "error"}, {"finish_reason": "max_tokens"}, {"hit_token_cap": True},
                       {"output_tokens": 4096, "hit_token_cap": True}, {"output_tokens": 4097}, {"output_tokens": 0}, {"output_tokens": True},
                       {"model_reply": "false"}, {"hit_token_cap": 0}, {"empty_answer": 0}, {"inline_think_tag": 0},
                       {"reasoning_characters": -1}, {"reasoning_characters": True}):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, "valid grade"):
                pair.load(self.made("invalid", panel="mmlu-pro-28-v1", items=[change] * 28))
        # A reply can end by itself at exactly the cap, and that one is whole. A harness can also report a length stop before the cap.
        capped = [{"output_tokens": 4096}, {"output_tokens": 4096, "finish_reason": "max_tokens", "hit_token_cap": True}, {"finish_reason": "max_tokens", "hit_token_cap": True}]
        report = pair.load(self.made("capped", panel="mmlu-pro-28-v1", items=capped))
        self.assertEqual(report["summary"]["hit_token_cap"], 2)

    def test_weak_runs_show_numbers_but_no_verdict_and_no_damage(self):
        """The rules of a comparison that is not asked for caveats, which callers that judge model files or builds rely on."""
        capped, stray, empty = {"finish_reason": "max_tokens", "hit_token_cap": True}, {"inline_think_tag": True}, {"empty_answer": True}
        for items, words, verdict in (([capped] * 36, "36 of 350 replies were cut off", "withheld"), ([stray] * 8, "8 of 350", "withheld"), ([empty] * 36, "36 of 350 replies were empty", "withheld"),
                                      ([{**capped, **stray}] * 7 + [capped] * 28, None, "damage_beyond_margin")):
            for weak_side in ("q8", "q4"):
                found = self.strict(self.made("q8", items=items if weak_side == "q8" else ()), self.made("q4", range(100), model="b", items=items if weak_side == "q4" else ()))
                answer = found["metrics"]["correct"]
                self.assertEqual((answer["verdict"], answer["change_detected"]), (verdict, None if words else "loss"), "a withheld control has shown nothing")
                self.assertIn(words or "", " ".join(found["weak_spots"]["comparator" if weak_side == "q8" else "candidate"]))
                self.assertLess(answer["interval"][1], 0)
                self.assertNotIn("caveats", found, "a comparison that was not asked for them keeps its exact fields")

    def test_with_caveats_many_cut_off_replies_withhold_a_verdict_only_if_counting_them_changes_it(self):
        capped = {"finish_reason": "max_tokens", "hit_token_cap": True}
        # 36 of 350 is more than a tenth. The candidate lost 200 questions, the 36 among them: counted as won, 164 lost against 36 won is still damage.
        found = pair.run(self.made("q8", items=[capped] * 36), self.made("q4", range(200), model="b"), 0.03, 0.05)
        answer = found["metrics"]["correct"]
        self.assertEqual((answer["verdict"], answer["change_detected"], answer["outcome"], answer["budget_specific"]), ("damage_beyond_margin", "loss", "loss_detected", False))
        self.assertEqual(found["weak_spots"], {"comparator": [], "candidate": []})
        self.assertEqual(found["caveats"], {"comparator": [{"caveat": pair.CUT_OFF, "items": 36, "of": 350, "words": "36 of 350 replies were cut off"}], "candidate": []})
        self.assertEqual({way: answer["cut_off_check"][way]["verdict"] for way in ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won")},
                         dict.fromkeys(("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won"), "damage_beyond_margin"))
        # The candidate lost 100, the 36 among them. Counted as won, 64 lost against 36 won no longer proves damage beyond the margin: withheld, with all three shown.
        found = pair.run(self.made("q8", items=[capped] * 36), self.made("q4", range(100), model="b"), 0.03, 0.05)
        answer = found["metrics"]["correct"]
        self.assertEqual((answer["verdict"], answer["change_detected"], answer["outcome"], answer["larger_than_margin"], answer["budget_specific"]), ("withheld", None, "withheld", None, True))
        self.assertIn("withheld: over 10% of a side's replies were cut off, and the answer changes with how they are counted", answer["budget_label"])
        self.assertEqual([answer["cut_off_check"][way]["verdict"] for way in ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won")],
                         ["damage_beyond_margin", "damage_beyond_margin", "unresolved"], "what was found as graded stays in the check")
        self.assertEqual((found["weak_spots"], found["caveats"]["comparator"][0]["caveat"]), ({"comparator": [], "candidate": []}, pair.CUT_OFF))
        # 35 of 350 is a tenth and not more. As before, such a result is not withheld: it is marked as holding only at this limit.
        found = pair.run(self.made("q8", items=[capped] * 35), self.made("q4", range(90), model="b"), 0.03, 0.05)
        answer = found["metrics"]["correct"]
        self.assertEqual((answer["verdict"], answer["budget_specific"], found["caveats"]), ("damage_beyond_margin", True, {"comparator": [], "candidate": []}))
        self.assertEqual(answer["cut_off_check"]["cut_off_counted_as_won"]["verdict"], "unresolved")
        # Whichever side has them.
        found = pair.run(self.made("q8"), self.made("q4", range(100), model="b", items=[capped] * 36), 0.03, 0.05)
        self.assertEqual((found["metrics"]["correct"]["verdict"], [one["caveat"] for one in found["caveats"]["candidate"]]), ("withheld", [pair.CUT_OFF]))

    def test_with_caveats_empty_replies_and_thinking_that_is_not_as_asked_never_withhold_a_verdict(self):
        stray, empty = {"inline_think_tag": True}, {"empty_answer": True}
        for items, name, count in (([empty] * 36, pair.EMPTY, 36), ([stray] * 8, pair.STRAY_THINKING, 8)):
            for weak_side in ("comparator", "candidate"):
                found = pair.run(self.made("q8", items=items if weak_side == "comparator" else ()), self.made("q4", range(100), model="b", items=items if weak_side == "candidate" else ()), 0.03, 0.05)
                self.assertEqual((found["metrics"]["correct"]["verdict"], found["metrics"]["correct"]["change_detected"], found["weak_spots"]), ("damage_beyond_margin", "loss", {"comparator": [], "candidate": []}))
                (told,) = found["caveats"][weak_side]
                self.assertEqual((told["caveat"], told["items"], told["of"]), (name, count, 350))
        # At the threshold and not above it there is nothing to say: 35 of 350 empty, 7 of 350 with thinking.
        for items in ([empty] * 35, [stray] * 7):
            self.assertEqual(pair.run(self.made("q8", items=items), self.made("q4", range(100), model="b"), 0.03, 0.05)["caveats"], {"comparator": [], "candidate": []})

    def test_thinking_that_was_asked_for_and_is_not_there_is_a_caveat(self):
        asked = {"identity": {"protocol": "reference_v1"}, "thinking": {"requested": "on"}}
        folders = self.made("q8", **asked), self.made("q4", model="b", items=[{"reasoning_characters": 9}], **asked)
        found = pair.run(*folders, 0.03, 0.05)
        self.assertEqual((found["metrics"]["correct"]["verdict"], found["weak_spots"], found["caveats"]["candidate"]), ("no_damage_beyond_margin", {"comparator": [], "candidate": []}, []))
        self.assertEqual(found["caveats"]["comparator"], [{"caveat": pair.NO_THINKING, "items": 0, "of": 350, "words": "thinking was on, yet no reply holds any"}])
        strict = self.strict(*folders)  # without caveats it withholds, as before
        self.assertEqual((strict["metrics"]["correct"]["verdict"], len(strict["weak_spots"]["comparator"]), strict["weak_spots"]["candidate"]), ("withheld", 1, []))

    def test_runs_without_a_thinking_switch_compare_only_with_each_other_and_thinking_is_never_a_weak_spot(self):
        default = {"identity": {"protocol": "default_v1"}, "temperature": 1.0}
        for other in ("paired_v1", "reference_v1"):
            with self.subTest(other), self.assertRaisesRegex(lane.HarnessError, "differ in: generation, protocol"):
                pair.run(self.made("q8", **default), self.made("q4", model="b", identity={"protocol": other}, temperature=1.0), 0.03, 0.05)
        # Nothing was asked for, so replies full of thinking beside replies without any are a finding, not a fault.
        for thinks in (0, 350):
            found = pair.run(self.made("q8", items=[{"reasoning_characters": 9}] * thinks, **default), self.made("q4", range(100), model="b", **default), 0.03, 0.05)
            self.assertEqual((found["protocol"], found["weak_spots"], found["metrics"]["correct"]["verdict"]), ("default_v1", {"comparator": [], "candidate": []}, "damage_beyond_margin"))
        self.assertEqual(found["caveats"], {"comparator": [], "candidate": []}, "nor is it a caveat")
        # Every other weak spot still counts.
        capped = {"finish_reason": "max_tokens", "hit_token_cap": True}
        found = self.strict(self.made("q8", items=[capped] * 36, **default), self.made("q4", range(100), model="b", **default))
        self.assertEqual((found["metrics"]["correct"]["verdict"], found["weak_spots"]["comparator"]), ("withheld", ["36 of 350 replies were cut off"]))
        # The server chose the prompt here, so two runs must have got the same one. With a switch sent, that probe decides nothing.
        sides = [{"server": {"prompt_without_switch": seen}} for seen in ("same_as_on", "same_as_off")]
        with self.assertRaisesRegex(lane.HarnessError, "different values for: prompt_without_switch"):
            pair.run(self.made("q8", **sides[0], **default), self.made("q4", model="b", **sides[1], **default), 0.03, 0.05)
        pair.run(self.made("q8", **sides[0]), self.made("q4", model="b", **sides[1]), 0.03, 0.05)

    def test_a_managed_run_without_a_thinking_switch_must_show_what_the_server_made_of_it(self):
        """Two runs that both lack the probe would otherwise agree with each other about nothing."""
        default = {"identity": {"protocol": "default_v1"}, "temperature": 1.0}
        plain = {"build": "b1", "chat_template_sha256": "t", "context_tokens_per_slot": 8192, "slots": 1, "gpu_layers_offloaded": 9, "gpu_layers_total": 9}
        for name, lacking in (("null", {"server": {"prompt_without_switch": None}}), ("missing", {"reported_server": plain}), ("no server report", {"reported_server": None}),
                              ("another word", {"server": {"prompt_without_switch": "on"}}), ("true", {"server": {"prompt_without_switch": True}})):
            with self.subTest(name):
                for other in (lacking, {}):  # against a run that lacks it too, and against one that shows it
                    with self.assertRaisesRegex(lane.HarnessError, "not established"):
                        pair.run(self.made("q8", **lacking, **default), self.made("q4", model="b", **other, **default), 0.03, 0.05)
                with self.assertRaisesRegex(lane.HarnessError, "not established"):
                    pair.load(self.made("alone", panel="mmlu-pro-28-v1", **lacking, **default))
        for value in lane.PROMPT_WITHOUT_SWITCH:
            pair.load(self.made("shown", panel="mmlu-pro-28-v1", server={"prompt_without_switch": value}, **default))
        # With a switch sent the probe decides nothing, so older reports of the other protocols still load.
        for protocol in ("paired_v1", "reference_v1"):
            pair.load(self.made("switched", panel="mmlu-pro-28-v1", identity={"protocol": protocol}, reported_server=plain))
        # An attached server proves nothing about itself anyway: two such runs are compared and get no verdict. One value against none is still refused.
        attached = {"evidence_tier": "community_observation", **default}
        found = pair.run(self.made("q8", reported_server={}, **attached), self.made("q4", range(100), model="b", reported_server={}, **attached), 0.03, 0.05)
        self.assertEqual((found["metrics"]["correct"]["verdict"], found["metrics"]["correct"]["change_detected"]), ("withheld", None))
        with self.assertRaisesRegex(lane.HarnessError, "different values for: .*prompt_without_switch"):
            pair.run(self.made("q8", reported_server={}, **attached), self.made("q4", model="b", reported_server={"prompt_without_switch": "same_as_on"}, **attached), 0.03, 0.05)

    def test_two_attached_servers_get_no_verdict(self):
        unknown = {"evidence_tier": "community_observation", "reported_server": {}}
        found = pair.run(self.made("q8", **unknown), self.made("q4", range(100), model="b", **unknown), 0.03, 0.05)
        self.assertEqual((found["metrics"]["correct"]["verdict"], found["metrics"]["correct"]["change_detected"]), ("withheld", None))

    def test_smaller_panels_are_the_start_of_the_large_one(self):
        whole = lane.load_panel("mmlu-pro-compare-1000-v1")
        self.assertFalse(set(whole["item_ids"]) & set(lane.load_panel("mmlu-pro-28-v1")["item_ids"]))
        for count in (350, 700):
            part = lane.load_panel("mmlu-pro-compare-%d-v1" % count)
            self.assertEqual((part["panel_id"], part["dataset"]), ("mmlu-pro-compare-%d-v1" % count, whole["dataset"]))
            for key in ("item_ids", "strata", "item_sha256", "sent_sha256"):
                self.assertEqual(part[key], whole[key][:count])

    def found(self, comparator, candidate, **options):
        return pair.run(comparator, candidate, 0.03, 0.05, **options)

    def test_equal_totals_do_not_hide_changed_answers(self):
        answer = self.found(self.made("q8", range(100)), self.made("q4", range(20, 120), model="b"))["metrics"]["correct"]
        self.assertEqual(answer["answers"], {"both_right": 230, "both_wrong": 80, "gained": 20, "lost": 20})
        self.assertEqual((answer["changed_share"], answer["difference"], answer["passed"]), (40 / 350, 0.0, {"comparator": 250, "candidate": 250}))

    def test_found_is_kept_apart_from_larger_than_the_margin(self):
        for interval, change, verdict, expected in (
                ((-0.028, -0.004), "loss", "no_damage_beyond_margin", ("loss_detected", False)), ((-0.08, -0.04), "loss", "damage_beyond_margin", ("loss_detected", True)),
                ((-0.06, -0.01), "loss", "unresolved", ("loss_detected", None)), ((0.004, 0.028), "gain", "no_damage_beyond_margin", ("improvement_detected", False)),
                ((0.04, 0.08), "gain", "no_damage_beyond_margin", ("improvement_detected", True)), ((0.01, 0.06), "gain", "no_damage_beyond_margin", ("improvement_detected", None)),
                ((-0.02, 0.02), None, "no_damage_beyond_margin", ("equivalent_within_margin", False)), ((-0.02, 0.03), None, "no_damage_beyond_margin", ("unresolved", None)),
                ((0.47, 0.56), "gain", "unresolved", ("improvement_detected", True)), ((-0.05, 0.02), None, "unresolved", ("unresolved", None)), ((-0.02, 0.02), None, "unresolved", ("unresolved", None)), (None, None, "unresolved", ("unresolved", None)),
                ((-0.08, -0.04), None, "withheld", ("withheld", None))):
            with self.subTest(interval=interval, verdict=verdict):
                self.assertEqual(pair.outcome({"interval": interval, "margin": 0.03, "verdict": verdict, "change_detected": change}), expected)

    def test_small_panels_of_fractions_treat_gains_and_losses_alike(self):
        """12 questions can never be cleared, but a large change shows in either direction."""
        def both_ways(changes):
            answers = [paired.compare_groups({str(n): [sign * change] for n, change in enumerate(changes)}, 0.03) for sign in (1, -1)]
            return [pair.outcome(answer) for answer in answers]
        self.assertEqual(both_ways([0.45 + n / 100 for n in range(12)]), [("improvement_detected", True), ("loss_detected", True)])
        self.assertEqual(both_ways([0.01 + n / 5000 for n in range(12)]), [("unresolved", None)] * 2)
        self.assertEqual(both_ways([(-1) ** n * n / 5000 for n in range(12)]), [("unresolved", None)] * 2)

    def test_a_gain_and_a_loss_of_one_size_get_the_same_treatment(self):
        one, two = self.made("one", range(100)), self.made("two", range(160), model="b")
        loss, gain = self.found(one, two)["metrics"]["correct"], self.found(two, one)["metrics"]["correct"]
        self.assertEqual([(a["outcome"], a["larger_than_margin"]) for a in (loss, gain)], [("loss_detected", True), ("improvement_detected", True)])
        for left, right in zip(loss["interval"], reversed(gain["interval"])):
            self.assertAlmostEqual(left, -right)
        self.assertIn("not a claim", " ".join(self.found(one, two)["notes"]))

    def test_questions_are_never_paired_by_position_alone(self):
        """Files are checked when they are read. Reports held in memory reach the statistics directly."""
        one, two = (pair.load(self.made(name, range(20), model=name)) for name in ("a", "b"))
        items = two["items"]
        for label, wrong in (("another order", items[::-1]), ("a question missing", items[:-1]), ("a question twice", [*items[:-1], items[0]]), ("another question", [*items[:-1], {**items[-1], "item_id": "x"}])):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, "same questions in the same order"):
                pair._judge(one["items"], wrong, "correct", 0.03, 0.05, False)

    def test_the_plan_for_equivalence_stands_beside_the_one_for_no_damage(self):
        """`outcome` can be open while damage is ruled out. Then only the plan for equivalence says what is missing."""
        answer = self.found(self.made("q8", range(100)), self.made("q4", range(4, 101), model="b"))["metrics"]["correct"]
        self.assertEqual((answer["verdict"], answer["outcome"]), ("no_damage_beyond_margin", "equivalent_within_margin"))
        self.assertEqual(set(answer["items_for_equivalence"].values()), {None})
        answer = self.found(self.made("q8", range(100)), self.made("q4", range(10, 104), model="b"))["metrics"]["correct"]
        self.assertEqual((answer["verdict"], answer["outcome"]), ("no_damage_beyond_margin", "unresolved"))
        self.assertEqual(set(answer["items_to_clear"].values()), {None})
        self.assertEqual(answer["items_for_equivalence"]["if_nothing_really_changed"], paired.items_for_equivalence(14 / 350, 0.03))

    def test_the_output_says_how_far_its_plans_and_rates_can_be_trusted(self):
        """The plans aim at 80% and often miss it, and one statement misses its nominal error. A reader of the JSON has to see that."""
        answer = self.found(self.made("q8", range(100)), self.made("q4", range(3, 109), model="b"))["metrics"]["correct"]
        check, clear, equal = answer["method_check"], answer["items_to_clear"]["if_nothing_really_changed"], answer["items_for_equivalence"]["if_nothing_really_changed"]
        self.assertEqual((answer["gains"], answer["losses"], answer["verdict"], clear), (3, 9, "unresolved", None), "350 questions are already past that plan")
        real = check["plans"]["exact_chance_if_nothing_really_changed"]
        self.assertEqual((check["plans"]["aimed_at"], check["plans"]["assumed_share_of_changed_answers"], real["items_to_clear"]), (0.8, 12 / 350, None))
        self.assertEqual(real["items_for_equivalence"], paired.chance_if_unchanged(equal, 12 / 350, 0.03)[1])
        self.assertLess(real["items_for_equivalence"], 0.7)
        self.assertEqual((check["nominal_error_per_statement"], check["questions"], check["worst_error"]), (0.025, 350, paired.worst_errors(350, 0.03)))
        self.assertIn("exact enumeration for 350 questions", check["worst_error_from"])
        self.assertIn("drawn at random from one population. A fixed set of unequal questions can do worse", check["worst_error_from"])
        seeds = [[self.drawn("%s%d" % (model, seed), range(seed + (model == "d") * 30), seed, model) for seed in (1, 2)] for model in "cd"]
        check = self.found(*seeds)["metrics"]["correct"]["method_check"]
        self.assertEqual((check["worst_error"], check["plans"]), (None, None))
        self.assertIn("not computed for these 350 questions", check["worst_error_from"])

    def test_error_rates_are_those_of_this_many_questions_or_absent(self):
        """A placeholder of zero once stood here, labelled as enumerated."""
        check = pair.method_check(paired.compare(0, 3, 134, 0.03), 134, 0.05)
        self.assertGreaterEqual(check["worst_error"]["damage_beyond_margin"], 0.052817)
        self.assertTrue(all(0.01 < error < 0.06 for error in check["worst_error"].values()), check)
        other = pair.method_check(paired.compare(0, 3, 135, 0.03), 135, 0.05)
        self.assertNotEqual(check["worst_error"], other["worst_error"], "never the figure of another count")
        strict = pair.method_check(paired.compare(0, 3, 134, 0.03, 0.01), 134, 0.01)
        self.assertLess(strict["worst_error"]["damage_beyond_margin"], 0.02)
        large = pair.method_check(paired.compare(0, 3, 1001, 0.03), 1001, 0.05)
        self.assertEqual((large["worst_error"], large["worst_error_from"]), (None, "not computed for 1001 questions: over 1,000"))

    def test_cut_off_replies_that_could_decide_it_make_a_result_budget_specific(self):
        """WD-026: two equal runs, each with the same 14 wrong answers cut off. No changed answer, and still not settled."""
        capped = [{"finish_reason": "max_tokens", "hit_token_cap": True}] * 14
        answer = self.found(self.made("q8", range(14), items=capped), self.made("q4", range(14), model="b", items=capped))["metrics"]["correct"]
        self.assertEqual((answer["verdict"], answer["outcome"], answer["answers"]["both_wrong"]), ("no_damage_beyond_margin", "equivalent_within_margin", 14))
        self.assertIs(answer["budget_specific"], True)
        self.assertIn("budget-specific", answer["budget_label"])
        self.assertIn("4096", answer["budget_label"])
        check = answer["cut_off_check"]
        self.assertEqual((check["cut_off_in_either"], check["cut_off_counted_as_lost"]["difference"], check["cut_off_counted_as_won"]["difference"]), (14, -0.04, 0.04))
        self.assertEqual([check[way]["outcome"] for way in ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won")],
                         ["equivalent_within_margin", "loss_detected", "improvement_detected"])
        self.assertEqual(check["cut_off_counted_as_lost"]["interval"], list(paired.score_interval(0, 14, 350)))

    def test_a_result_the_cut_off_replies_cannot_change_still_names_its_limit(self):
        for items, cut in (((), 0), ([{"finish_reason": "max_tokens", "hit_token_cap": True}], 1)):
            answer = self.found(self.made("q8"), self.made("q4", range(100), model="b", items=items))["metrics"]["correct"]
            self.assertEqual((answer["budget_specific"], answer["cut_off_check"]["cut_off_in_either"], answer["outcome"]), (False, cut, "loss_detected"))
            self.assertIn("at a limit of 4096", answer["budget_label"])

    def test_a_withheld_result_is_withheld_all_three_ways(self):
        """WD-028: a second way of counting must not bring back a verdict that the weak run lost."""
        unknown = {"evidence_tier": "community_observation", "reported_server": {}}
        for answer in (self.strict(self.made("q8"), self.made("q4", model="b", items=[{"inline_think_tag": True}] * 10))["metrics"]["correct"],
                       # With caveats a server that Runner did not start still withholds, and all three ways with it.
                       self.found(self.made("q8", **unknown), self.made("q4", range(100), model="b", **unknown))["metrics"]["correct"]):
            self.assertEqual((answer["outcome"], answer["larger_than_margin"], answer["budget_specific"], answer["budget_label"]), ("withheld", None, None, "withheld"))
            for way in ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won"):
                self.assertEqual((answer["cut_off_check"][way]["verdict"], answer["cut_off_check"][way]["change_detected"]), ("withheld", None))

    def test_time_and_length_stand_beside_the_score(self):
        found = self.found(self.made("q8"), self.made("q4", model="b", items=[{"seconds": 3.0, "output_tokens": 200}] * 350))
        self.assertEqual((found["side_by_side"]["seconds"]["median_ratio"], found["side_by_side"]["output_tokens"]["total_ratio"]), (2.0, 4.0))
        self.assertEqual([found["observed"][side]["metrics"]["correct"]["seconds_per_correct_finished_answer"] for side in ("comparator", "candidate")], [1.5, 3.0])
        self.assertEqual(found["whole_run_seconds"], {"comparator": 600.0, "candidate": 600.0})
        self.assertIn("indicative", found["side_by_side"]["timing"])

    def test_a_repeat_shows_the_noise_beside_the_pair(self):
        q8, q4 = self.made("q8"), self.made("q4", range(6), model="b")
        self.assertIsNone(self.found(q8, q4)["metrics"]["correct"]["changed_share_in_repeat"], "no repeat is not the same as no noise")
        for side, again, changed in (("candidate", self.made("q4-again", range(3, 8), model="b"), 5), ("comparator", self.made("q8-again", range(2)), 2)):
            found = self.found(q8, q4, repeat=again)
            self.assertEqual((found["repeat"]["repeats"], found["repeat"]["items"], found["repeat"]["seeds"]), (side, 350, [1, 1]))
            answer = found["metrics"]["correct"]
            self.assertEqual((answer["changed_share"], answer["changed_share_in_repeat"]), (6 / 350, changed / 350))
            self.assertIn("the same seed gave other replies", found["repeat"]["shows"])
        self.assertEqual(found["repeat"]["metrics"]["correct"]["answers"], {"both_right": 348, "both_wrong": 0, "gained": 0, "lost": 2})

    def test_a_repeat_of_something_else_is_refused(self):
        q8, q4 = self.made("q8"), self.made("q4", model="b")
        for label, change, message in (("another file", {"model": "c"}, "model"), ("another limit", {"model": "b", "limit": 8192}, "generation, limits"), ("another engine", {"model": "b", "server": {"build": "b2"}}, "build"),
                                       ("another seed is another setting when nothing is drawn", {"model": "b", "identity": {"protocol": "reference_v1"}}, "protocol"),
                                       ("an attached server", {"model": "b", "evidence_tier": "community_observation"}, "managed")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, "not the same setup as either side.*" + message):
                self.found(q8, q4, repeat=self.made("again", **change))
        with self.assertRaisesRegex(lane.HarnessError, "with itself"):
            self.found(q8, q4, repeat=q4)
        shutil.copytree(q4, self.work / "copy")
        with self.assertRaisesRegex(lane.HarnessError, "copies of one run"):
            self.found(q8, q4, repeat=self.work / "copy")
        unproven = {"identity": {"model": {"label": "m"}}, "evidence_tier": "community_observation"}
        with self.assertRaisesRegex(lane.HarnessError, "nothing proves"):
            self.found(self.made("one", **unproven), self.made("two", **unproven), repeat=self.made("three", **unproven))

    def drawn(self, name, wrong, seed, model="a", **change):
        return self.made(name, wrong, model=model, seed=seed, temperature=1.0, identity={"protocol": "reference_v1"}, items=[{"reasoning_characters": 9}], thinking={"requested": "on"}, **change)

    def test_several_seeds_count_each_question_once(self):
        """Three draws of 350 questions are 350 groups, not 1,050 questions."""
        wrong = {1: (range(20), range(40)), 2: (range(10), range(5, 30)), 3: (range(15), range(30))}
        q8 = [self.drawn("q8-%d" % seed, wrong[seed][0], seed) for seed in (1, 2, 3)]
        q4 = [self.drawn("q4-%d" % seed, wrong[seed][1], seed, "b") for seed in (3, 1, 2)]  # in any order
        found = self.found(q8, q4)
        answer = found["metrics"]["correct"]
        changes = {str(item): [float((n in wrong[seed][0]) - (n in wrong[seed][1])) for seed in (1, 2, 3)] for n, item in enumerate(lane.load_panel("mmlu-pro-compare-350-v1")["item_ids"])}
        self.assertEqual(answer["interval"], list(paired.clustered_interval(changes, 0.025)))
        self.assertEqual((answer["groups"], answer["items"], found["items"], found["replies_per_side"], found["seeds"]), (350, 1050, 350, 1050, [1, 2, 3]))
        self.assertEqual(answer["answers"], {"both_right": 350 * 3 - 40 - 30 - 30, "both_wrong": 20 + 5 + 15, "gained": 5, "lost": 20 + 20 + 15})
        self.assertEqual((answer["outcome"], len(answer["changed_items"])), ("loss_detected", 35), "questions 1 to 5 and 11 to 40")
        self.assertEqual(found["observed"]["candidate"]["scheduled"], 1050)
        self.assertEqual(found["whole_run_seconds"], {"comparator": 1800, "candidate": 1800})

    def test_cut_off_replies_are_counted_three_ways_for_every_seed(self):
        capped = {"finish_reason": "max_tokens", "hit_token_cap": True, "reasoning_characters": 9}
        sides = [[self.drawn("%s-%d" % (model, seed), range(20), seed, model) for seed in (1, 2)] for model in "ab"]
        self.edit(sides[1][0], lambda report: ([item.update(capped) for item in report["items"][:12]], report.update(summary=lane.summarize(report["items"], ("correct",)))), seal=True)
        check = self.found(*sides)["metrics"]["correct"]["cut_off_check"]
        self.assertEqual((check["cut_off_in_either"], check["cut_off_counted_as_lost"]["difference"], check["cut_off_counted_as_won"]["difference"]), (12, -12 / 700, 12 / 700))

    def test_runs_are_paired_by_seed_or_refused(self):
        one, two, other = self.drawn("a1", (), 1), self.drawn("a2", range(1), 2), [self.drawn("b1", (), 1, "b"), self.drawn("b2", range(1), 2, "b")]
        for label, comparator, candidate, message in (("another seed", one, other[1], r"comparator used \[1\] and the candidate \[2\]"), ("a seed short", [one, two], other[0], "paired by seed"),
                                                      ("a seed twice", [one, self.drawn("a1b", range(2), 1)], other, "two runs with one seed"),
                                                      ("two files on one side", [one, self.drawn("c2", range(1), 2, "c")], other, "not one setup: the runs also differ in: model")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                self.found(comparator, candidate)
        self.assertEqual(self.found(one, other[0], repeat=other[1])["repeat"]["shows"], "how much another draw changes")

    def test_a_repeat_is_called_what_it_turned_out_to_be(self):
        q8, q4 = self.drawn("q8", range(5), 1), self.drawn("q4", range(9), 1, "b")

        def copy_replies(name, seed, **change):
            """Another run of Q4 with exactly the same replies."""
            def copied(report):
                for item, other in zip(report["items"], lane._load(q4 / "report.json")["items"]):
                    item.update(reply_sha256=other["reply_sha256"], **change)
                report["summary"] = lane.summarize(report["items"], ("correct",))
            folder = self.drawn(name, range(9), seed, "b")
            self.edit(folder, copied, seal=True)
            return folder

        for label, repeat, words, share, weak in (
                ("another seed that did nothing", copy_replies("idle", 2), "the seed had no effect", None, 1), ("another seed", self.drawn("other", range(12), 2, "b"), "how much another draw changes", 3 / 350, 0),
                ("the same text after other thinking", copy_replies("thought", 2, output_tokens=51), "how much another draw changes", 0.0, 0),
                ("the same seed, the same replies", copy_replies("same", 1), "nothing about another draw", 0.0, 0),
                ("the same seed, other replies", self.drawn("noisy", range(11), 1, "b"), "does not repeat itself", 2 / 350, 0)):
            with self.subTest(label):
                found = self.found(q8, q4, repeat=repeat)
                self.assertIn(words, found["repeat"]["shows"])
                self.assertEqual((found["metrics"]["correct"]["changed_share_in_repeat"], len(found["repeat"]["weak_spots"])), (share, weak))
                self.assertEqual(found["repeat"]["metrics"]["correct"]["answers"] is None, share is None)

    def test_a_noisy_repeat_does_not_cancel_a_one_sided_loss(self):
        found = self.found(self.made("q8", range(20, 26)), self.made("q4", range(14, 32), model="b"), repeat=self.made("q8-again", range(26, 32)))
        answer, again = found["metrics"]["correct"], found["repeat"]["metrics"]["correct"]
        self.assertEqual(answer["changed_share"], answer["changed_share_in_repeat"])
        self.assertEqual([(a["answers"]["gained"], a["answers"]["lost"]) for a in (answer, again)], [(0, 12), (6, 6)])
        self.assertEqual(answer["outcome"], "loss_detected")

    def test_a_seed_without_effect_gets_no_verdict(self):
        runs = [self.drawn("a1", (), 1), self.drawn("a2", (), 2)]
        self.edit(runs[1], lambda report: [item.update(reply_sha256=other["reply_sha256"]) for item, other in zip(report["items"], lane._load(runs[0] / "report.json")["items"])], seal=True)
        found = self.found(runs, [self.drawn("b1", (), 1, "b"), self.drawn("b2", (), 2, "b")])
        self.assertEqual((found["metrics"]["correct"]["outcome"], found["weak_spots"]["candidate"]), ("withheld", []))
        self.assertIn("the seed had no effect", found["weak_spots"]["comparator"][0])

    def test_reports_from_before_lengths_and_times_were_added(self):
        old, new = self.made("q8"), self.made("q4", model="b")
        limit = 4096

        def add(report):
            report["observed"] = evidence.observed(report["items"], ("correct",), (), limit)
        self.edit(new, add, seal=True)
        self.assertEqual(self.found(old, new)["observed"]["comparator"], self.found(old, new)["observed"]["candidate"], "worked out from the items either way")
        for label, change, message in (("flattering times", lambda r: r["observed"]["seconds"].update(median=0.1), "do not match"), ("nothing", lambda r: r.update(observed=None), "another Runner version"),
                                       ("another version", lambda r: r["observed"].update(observed_version="v9"), "another Runner version"),
                                       ("no length limit flag", lambda r: r["items"][0].pop("empty_answer"), "older Runner made this report")):
            with self.subTest(label):
                self.edit(new, add, seal=True)
                self.edit(new, change, seal=True)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.found(old, new)
                new = self.made("q4", model="b")

    def test_conversation_totals_cannot_be_used_as_per_reply_limits(self):
        one = self.made("full", panel="bfcl-multi-turn-40-v1", limit=4096, items=[{"reply_tokens": [20, 30]}] * 40)
        two = self.made("other", panel="bfcl-multi-turn-40-v1", model="b", limit=4096, items=[{"reply_tokens": [10, 10, 30]}] * 40)
        short = self.made("short", panel="bfcl-multi-turn-40-v1", limit=2048)
        repeat = self.made("older", panel="bfcl-multi-turn-40-v1", limit=4096)
        result = pair.run(one, two, 0.03, 0.05, repeat=repeat)
        for summary in (result["observed"]["comparator"], result["side_by_side"], result["repeat"]["side_by_side"]):
            self.assertIn("elapsed conversation time including tool calls", summary["timing"])
        report = pair.load(one)
        report["summary"].update(hit_token_cap=5, empty_answers=6, items_with_reasoning=7)
        for why in pair.weak_spots(report):
            self.assertIn("of 40 conversations", why)
        self.assertEqual(result["repeat"]["reply_counts"], {"original": 80, "repeat": None})
        self.assertEqual(result["repeat"]["items_with_different_replies"], 0)
        self.assertEqual(result["diagnostic"]["headline_weight"], 0)
        self.assertEqual(result["reply_counts"], {"comparator": 80, "candidate": 120})
        self.assertIsNone(result["replies_per_side"])
        self.assertEqual(result["items_with_different_replies"], 40)
        self.assertIn("per reply", result["metrics"]["correct"]["budget_label"])
        seen = result["observed"]["comparator"]
        self.assertEqual(seen["output_tokens"]["total"], 40 * 50)
        self.assertIsNone(seen["metrics"]["correct"]["correct_and_finished_within_tokens"])
        self.assertIsNone(seen["output_tokens_per_item_limit"])
        with self.assertRaisesRegex(lane.HarnessError, "multiple replies"):
            pair.check_curve(one, short)

    def test_bfcl_single_turn_is_compared_as_single_replies_and_is_no_diagnostic(self):
        panel = "bfcl-single-turn-40-v1"
        one, two, short = self.made("one", panel=panel), self.made("two", panel=panel, model="b", wrong=range(3)), self.made("short", panel=panel, limit=2048)
        result = pair.run(one, two, 0.03, 0.05)
        self.assertEqual(("diagnostic" in result, "reply_counts" in result, result["replies_per_side"], result["metrics"]["correct"]["losses"]), (False, False, 40, 3))
        seen = result["observed"]["comparator"]
        self.assertEqual((seen["output_tokens_per_item_limit"], seen["metrics"]["correct"]["correct_and_finished_within_tokens"][-1]), (4096, {"tokens": 4096, "items": 40, "share": 1.0}))
        self.assertNotIn("conversation", seen["timing"])
        self.assertTrue(pair.check_curve(one, short)["metrics"]["correct"]["holds_at_the_shorter_limit"])

    def test_diagnostics_are_marked_from_the_panel_even_in_older_reports(self):
        for panel, count in (("super-gpqa-26-v1", 26), ("mmlu-pro-28-v1", 28)):
            one, two, short = self.made(panel, panel=panel, limit=4096), self.made(panel + "-b", panel=panel, model="b", limit=4096), self.made(panel + "-s", panel=panel, limit=2048)
            self.assertNotIn("diagnostic", pair.load(one), "this stands for a report made before the mark")
            for result in (pair.run(one, two, 0.03, 0.05), pair.check_curve(one, short)):
                self.assertEqual((result["items"], result.get("diagnostic", {}).get("headline_weight")), (count, 0 if panel == "super-gpqa-26-v1" else None))

    def test_a_derived_curve_is_checked_against_a_real_run(self):
        long = self.made("8k", range(10), limit=8192, items=[{}] * 20 + [{"output_tokens": 5000}, {"output_tokens": 4096}, {"output_tokens": 300}])
        real = self.made("4k", range(10), items=[{}] * 20 + [{"output_tokens": 4096, "finish_reason": "max_tokens", "hit_token_cap": True}, {"output_tokens": 4096}, {"output_tokens": 300}])
        found = pair.check_curve(long, real)
        self.assertEqual((found["limits"], found["metrics"]["correct"]["holds_at_the_shorter_limit"]), ({"derived_from": 8192, "real": 4096}, True))
        self.assertIn("Only the point at 4096 tokens was tried as a real limit.", found["scope"])
        self.assertEqual(found["weak_spots"], {"longer": [], "shorter": []})
        # 350 questions without a difference still leave about 1% open. A 3-point claim needs to know that.
        beyond = found["metrics"]["correct"]["beyond_these_questions"]
        self.assertAlmostEqual(beyond["share_that_could_differ"], 0.01086, places=5)
        self.assertEqual((beyond["questions"], beyond["tokens"]), (350, 4096))
        self.assertIn("independent", beyond["assumes"])
        weak = pair.check_curve(long, self.made("4k-weak", items=[{"inline_think_tag": True}] * 10))["weak_spots"]
        self.assertEqual((weak["longer"], len(weak["shorter"])), ([], 1))
        self.assertEqual(found["metrics"]["correct"]["correct_and_finished_within_tokens"][0], {"tokens": 256, "longer_run": 337, "shorter_run": 337, "items_that_differ": 0})
        self.assertEqual(found["metrics"]["correct"]["correct_and_finished_within_tokens"][-1], {"tokens": 4096, "longer_run": 338, "shorter_run": 338, "items_that_differ": 0})
        moved = pair.check_curve(long, self.made("4k-b", range(1, 11), items=[{}] * 20 + [{"finish_reason": "max_tokens", "hit_token_cap": True}] * 2))["metrics"]["correct"]
        self.assertEqual((moved["holds_at_the_shorter_limit"], len(moved["items_that_differ"])), (False, 2), "equal totals, other questions")
        self.assertEqual([step["items_that_differ"] for step in moved["correct_and_finished_within_tokens"]], [3, 2, 2, 2, 2])  # one more reply took 300 tokens in the longer run only
        self.assertGreater(moved["beyond_these_questions"]["share_that_could_differ"], 0.02)
        self.assertEqual(len({step["tokens"]: step for step in moved["correct_and_finished_within_tokens"] if step["longer_run"] == step["shorter_run"]}), 5 - 1)
        for label, pair_of, message in (("the wrong way round", (real, long), "larger"), ("another file", (long, self.made("x", model="b")), "differ in: model"),
                                        ("another engine", (long, self.made("y", server={"build": "b2"})), "build")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                pair.check_curve(*pair_of)

    def test_agreement_at_the_real_limit_says_nothing_about_lower_points(self):
        """WD-255. All 350 answers are right and finish in time in both runs, but at 256 tokens the two runs differ by half, or in every single question."""
        def made(name, lengths, **options):
            return self.made(name, items=[{"output_tokens": length, "reply_sha256": hashlib.sha256(b"%d:%d" % (n, length)).hexdigest()} for n, length in enumerate(lengths)], **options)
        long = made("long", [180, 380] * 175, limit=8192)
        for name, lengths, at_256 in (("same", [180, 380] * 175, (175, 175, 0)), ("slower", [380] * 350, (175, 0, 175)), ("swapped", [380, 180] * 175, (175, 175, 350))):
            with self.subTest(name):
                found = pair.check_curve(long, made(name, lengths))
                answer = found["metrics"]["correct"]
                self.assertNotIn("holds", answer, "it would sound like the whole curve")
                self.assertEqual((answer["holds_at_the_shorter_limit"], answer["items_that_differ"], answer["beyond_these_questions"]["tokens"]), (True, [], 4096))
                first, *middle, last = answer["correct_and_finished_within_tokens"]
                self.assertEqual(first, dict(zip(("tokens", "longer_run", "shorter_run", "items_that_differ"), (256, *at_256))))
                self.assertEqual({(step["longer_run"], step["shorter_run"], step["items_that_differ"]) for step in (*middle, last)}, {(350, 350, 0)})

    def test_the_sizes_in_the_docs_are_computed(self):
        text = (Path(__file__).resolve().parents[3] / "docs/public_harness_lane.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| (\d) points \| (\d+)% \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \|$", text, re.MULTILINE)
        self.assertEqual(len(rows), 6)
        for margin, changed, *sizes in rows:
            for seeds, size in zip((1, 2, 3, 5), sizes):
                wanted = paired.items_to_clear(int(changed) / 100 / seeds, int(margin) / 100, alpha=0.05 if seeds == 1 else 0.025, power=0.9)
                self.assertEqual(int(size.replace(",", "")), max(200, wanted), (margin, changed, seeds))

    def test_the_command(self):
        self.made("q8"), self.made("q4", model="b")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = cli.main(["public-benchmark", "compare", "--reference", str(self.work / "q8"), "--candidate", str(self.work / "q4"), "--margin", "0.03"])
        self.assertEqual((code, json.loads(out.getvalue())["margin"]), (0, 0.03))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["public-benchmark", "compare", "--reference", str(self.work / "q8"), "--candidate", str(self.work / "q4"), "--margin", "3"]), 2)
        several = ["--comparator", str(self.drawn("a1", (), 1)), str(self.drawn("a2", range(1), 2)), "--candidate", str(self.drawn("b1", (), 1, "b")), str(self.drawn("b2", range(1), 2, "b")),
                   "--repeat", str(self.drawn("b3", range(3), 3, "b")), "--margin", "0.03"]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["public-benchmark", "compare", *several]), 0)
        self.assertEqual((json.loads(out.getvalue())["seeds"], json.loads(out.getvalue())["repeat"]["seeds"]), ([1, 2], [1, 3]))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["public-benchmark", "check-curve", "--longer", str(self.made("8k", limit=8192)), "--shorter", str(self.work / "q8")]), 0)
        self.assertTrue(json.loads(out.getvalue())["metrics"]["correct"]["holds_at_the_shorter_limit"])


if __name__ == "__main__":
    unittest.main()
