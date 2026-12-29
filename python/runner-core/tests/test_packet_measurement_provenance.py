"""Packet acceptance includes the origin of every measurement, even on offline verification."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import os
import unittest
from unittest.mock import patch

import test_server_packet_a as a
import test_server_packet_b as b


AGENT = "strong-agent-native"


@unittest.skipIf(os.name == "nt", "Linux packets, tested on POSIX")
class PacketProvenanceTests(unittest.TestCase):
    def test_both_packets_require_server_coverage_across_all_attempts(self):
        for counts, valid in (([30], True), ([10, 20], True), ([11, 20], True),
                              ([0], False), ([29], False), ([31], False), ([30.0], False),
                              ([True, 29], False), ([None, 30], False), ([-1, 31], False), ([12, 20], False)):
            def change(report):
                last = report["attempts"][-1]
                tokens = report["items"][0]["output_tokens"]
                report["attempts"] = [
                    {**(last if i == len(counts) - 1 else {"outcome": "interrupted", "wall_seconds": 1.0}),
                     "server_logged": {"generations": count, "output_tokens": count * tokens} if count is not None else {}}
                    for i, count in enumerate(counts)]

            with self.subTest(counts=counts):
                self._check_panels(change, valid)

    def _check_panels(self, change, valid):
        name = "small-ifbench-standard"
        panel = a.panel_result(change=change)
        report = b.text_report(name, change=change)
        for packet, problem in (("A", a.packet.stage_problem("panel", panel, "cuda", a.SERVER)),
                                ("B", b.packet.text_problem(name, report, b.regrade_of(report), "cuda", b.SERVER))):
            with self.subTest(packet=packet):
                self.assertEqual(problem is None, valid, problem)

    def test_panel_launch_must_match_the_pinned_request_in_both_packets(self):
        for case in ("original", "absent", "label", "empty", "alias", "context", "layers", "slots",
                     "port", "extra", "boolean", "float", "zero", "oversize"):
            def change(report):
                identity = report["identity"]
                report["model_label"] = identity["model"]["label"]
                if case == "absent":
                    report.update(model_label=None, requested_server=None)
                    return
                ports = {"boolean": True, "float": 5000.0, "zero": 0, "oversize": 65536}
                if case in ports:
                    identity["port"] = ports[case]
                    report["identity_sha256"] = a.lane._digest(identity)
                request = {"server": dict(identity["server"], binary="<llama-server>"),
                           "model": dict(identity["model"], path="<model>")}
                arguments = a.lane.server_command(request, identity["port"])
                report["requested_server"] = {"arguments": arguments}
                flags = {"alias": "--alias", "context": "-c", "layers": "-ngl", "slots": "-np", "port": "--port"}
                if case in flags:
                    arguments[arguments.index(flags[case]) + 1] = "2"
                elif case == "label":
                    report["model_label"] = "other"
                elif case == "empty":
                    report["requested_server"] = {}
                elif case == "extra":
                    arguments.extend(["-np", "2"])

            with self.subTest(case=case):
                self._check_panels(change, case in ("original", "absent"))

    def test_speed_label_must_agree_with_the_pinned_model_when_supplied(self):
        for label in (a.packet.MODEL["label"], None, "another", "", False):
            with self.subTest(label=label):
                result = a.speed_result("speed", model_label=label)
                problem = a.packet.stage_problem("speed", result, "cuda", a.SERVER)
                self.assertEqual(problem is None, label in (a.packet.MODEL["label"], None), problem)

    def test_server_observations_must_agree_across_attempts_that_contributed_replies(self):
        for where in ("last", "earlier", "refused"):
            for key, value in (("build", "b13368-other"), ("chat_template_sha256", "other"),
                               ("served_model_sha256", "other"), ("slots", True),
                               ("context_tokens_per_slot", 4096), ("gpu_layers_offloaded", 1),
                               ("gpu_layers_total", 42.0)):
                def change(report):
                    seen = report["reported_server"]
                    seen["served_model_sha256"] = "m"
                    last = report["attempts"][-1]
                    last.update(asked=True, server=dict(seen))
                    if where == "last":
                        last["server"][key] = value
                    else:
                        asked = where == "earlier"
                        report["attempts"].insert(0, {
                            "outcome": "interrupted" if asked else "refused", "wall_seconds": 0.25,
                            "asked": asked, "server": {**seen, key: value},
                            "server_logged": {"generations": int(asked), "output_tokens": int(asked)}})

                with self.subTest(where=where, key=key):
                    self._check_panels(change, where == "refused")

    def test_server_tokens_cover_saved_replies_and_only_allow_for_actual_losses(self):
        for case in ("exact", "empty", "lost", "missing", "zero", "short", "extra", "boolean", "float",
                     "negative", "without_generation", "over_cap", "excess_loss"):
            def change(report):
                attempts = report["attempts"]
                logged = attempts[0]["server_logged"]
                total = logged["output_tokens"]
                limits = report["identity"]["limits"]
                cap = limits["output_tokens_per_item"]
                if case == "missing":
                    del logged["output_tokens"]
                elif case in ("empty", "lost", "negative", "without_generation", "over_cap", "excess_loss"):
                    count = int(case not in ("empty", "without_generation"))
                    amount = {"empty": 0, "lost": cap, "negative": -1, "without_generation": 1,
                              "over_cap": cap + 1, "excess_loss": cap}[case]
                    attempts.insert(0, {"outcome": "killed", "wall_seconds": 0.0,
                                        "server_logged": {"generations": count, "output_tokens": amount}})
                    if case == "negative":
                        logged["output_tokens"] += 1
                    if case == "over_cap":
                        logged["output_tokens"] -= 1
                    if case == "excess_loss":
                        logged["output_tokens"] += 1
                else:
                    logged["output_tokens"] = {"exact": total, "zero": 0, "short": total - 1, "extra": total + 1,
                                               "boolean": True, "float": float(total)}[case]

            with self.subTest(case=case):
                self._check_panels(change, case in ("exact", "empty", "lost"))

    def test_each_attempt_must_account_for_its_share_of_the_replies(self):
        for first, final, amount, valid in ((0, 30, 0, True), (1, 30, 0, True), (1, 29, 0, False),
                                            (3, 27, 1, False), (1, 29, 1, False), (2, 29, 0, False),
                                            (0, 31, 0, False)):
            def change(report):
                last = report["attempts"][0]["server_logged"]
                last.update(generations=final, output_tokens=last["output_tokens"] - amount)
                report["attempts"].insert(0, {"outcome": "killed", "wall_seconds": 0.0,
                                              "server_logged": {"generations": first, "output_tokens": amount}})

            with self.subTest(first=first, final=final, amount=amount):
                self._check_panels(change, valid)

    def test_a_lost_reply_cannot_push_a_full_panel_over_its_budget(self):
        name = "small-ifbench-standard"
        cap = b.packet.settings(name, "cuda")["limits"]["output_tokens_per_item"]

        def capped(report):
            for item in report["items"]:
                item.update(hit_token_cap=True, finish_reason="max_tokens")

        report = b.text_report(name, tokens=lambda n: cap, change=capped)
        self.assertIsNone(b.packet.text_problem(name, report, b.regrade_of(report), "cuda", b.SERVER))
        lost = {"outcome": "killed", "wall_seconds": 0.0, "server_logged": {"generations": 1, "output_tokens": cap}}
        # The budget holds the full panel and one lost reply for each attempt the reserve allows, not one more.
        report["attempts"][:0] = [dict(lost) for _ in range(b.packet.LOST_REPLIES)]
        self.assertIsNone(b.packet.text_problem(name, report, b.regrade_of(report), "cuda", b.SERVER))
        report["attempts"].insert(0, dict(lost, server_logged={"generations": 1, "output_tokens": 1}))
        self.assertIn("budget", b.packet.text_problem(name, report, b.regrade_of(report), "cuda", b.SERVER) or "")

    def test_sequential_panels_account_for_all_attempt_times(self):
        for case in ("zero_killed", "tolerance", "too_short", "too_long", "negative", "boolean", "zero_final"):
            def change(report):
                last = report["attempts"][0]
                elapsed = sum(item["seconds"] for item in report["items"])
                prior = {"negative": -1.0, "boolean": True, "too_long": report["identity"]["limits"]["wall_seconds"]}.get(case, 0.0)
                if case == "tolerance":
                    last["wall_seconds"] = elapsed - 5
                if case == "too_short":
                    last["wall_seconds"] = elapsed - 5.01
                if case == "zero_final":
                    prior, last["wall_seconds"] = last["wall_seconds"], 0.0
                report["attempts"].insert(0, {"outcome": "killed", "wall_seconds": prior,
                                              "server_logged": {"generations": 0, "output_tokens": 0}})

            with self.subTest(case=case):
                self._check_panels(change, case in ("zero_killed", "tolerance"))

    def test_nonfinite_attempt_time_is_refused_before_regrading(self):
        panel = a.panel_result()
        for seconds in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(seconds=seconds):
                panel["report"]["attempts"][0]["wall_seconds"] = seconds
                self.assertIn("times do not add up", a.packet.regrade_problem(panel["report"], panel["regrade"]) or "")

    def test_invalid_wall_time_in_a_regraded_archive_is_refused(self):
        self._reject_archives(lambda report: report["attempts"].insert(0, {
            "outcome": "killed", "wall_seconds": -1.0, "server_logged": {"generations": 0, "output_tokens": 0}}))

    def test_a_regraded_panel_without_generations_cannot_pass_offline(self):
        def missing(report):
            report["attempts"][0]["server_logged"] = {"generations": 0}

        self._reject_archives(missing)

    def test_missing_output_tokens_in_a_regraded_archive_are_refused(self):
        self._reject_archives(lambda report: report["attempts"][0]["server_logged"].pop("output_tokens"))

    def _reject_archives(self, missing):
        first, second = a.PacketTests(), b.PacketTests()
        for case in (first, second):
            case.setUp()
            self.addCleanup(case.doCleanups)
        name = "small-ifbench-standard"
        # Emulate a writer predating both checks. The offline readers below remain unpatched.
        with patch("infergrade.packet_a_verifier.regrade_problem", return_value=None), patch.object(a.packet, "_time_problem", return_value=None):
            self.assertTrue(first.run_packet({**a.good_results(), "panel": a.panel_result(change=missing)})["passed"])
        with patch.object(b.packet.first, "regrade_problem", return_value=None), patch.object(b.packet, "_check_time", return_value=None):
            self.assertTrue(second.run_packet(reports={name: b.text_report(name, change=missing)})["passed"])
        with self.subTest(packet="A"), self.assertRaisesRegex(a.packet.PacketError, "verdict"):
            a.packet.verify(first.out / "packet-a.tar.gz", a.COMMIT)
        with self.subTest(packet="B"), self.assertRaisesRegex(b.packet.PacketError, "verdict"):
            b.packet.verify(second.out / "packet-b.tar.gz", b.COMMIT)

    def test_each_speed_request_and_agent_try_has_to_be_observed(self):
        for key, value in (("evidence_class", "replayed"), ("source", "estimated"),
                           ("simulated", True), ("response_cached", True), ("cached_tokens", 12)):
            with self.subTest(key=key):
                speed, agent = a.speed_result(), b.agent_report()
                speed["report"]["levels"][0]["requests"][0][key] = value
                agent["trials"][0][key] = value
                for reason in (a.packet.stage_problem("gpu0", speed, "cuda", a.SERVER),
                               b.packet.agent_problem(AGENT, agent, "cuda", b.SERVER)):
                    if key == "cached_tokens":  # legitimate prompt reuse
                        self.assertIsNone(reason)
                    else:
                        self.assertIn("evidence", reason or "")

    def test_packet_panels_and_endpoint_comparisons_agree_on_nested_provenance(self):
        from infergrade import endpoint_compare, public_harness
        from test_endpoint_compare import report, rows

        for marker, valid in (({"estimated": True}, False), ({"externally_reported": True}, False),
                              ({"Simulated": True}, False), ({" estimated ": 0}, False),
                              ({" Evidence_Source ": " REPLAYED "}, False), ({"source": " cached "}, False),
                              ({"response_cached": True}, False), ({"cache_hit": "false"}, False),
                              ({"cached_response": True}, False), ({"cached_response": False}, True),
                              ({"cached_tokens": 12, "cache_prompt": True}, True),
                              ({"estimated": False, "externally_reported": False, "replayed": False}, True),
                              ({"source": "https://example.org/simulated"}, True)):
            with self.subTest(marker=marker):
                self._check_panels(lambda panel: panel["items"][0].update(marker), valid)
                speed = report(rows())
                speed["levels"][0]["requests"][0].update(marker)
                if valid:
                    endpoint_compare.check(speed)
                else:
                    with self.assertRaisesRegex(public_harness.HarnessError, "completed measurement"):
                        endpoint_compare.check(speed)

    def test_a_partial_replay_cannot_contribute_agent_cost_or_forecasts(self):
        def stop(report):
            report.update(state="incomplete", stopped_by="traffic_limit", wall_seconds=3000.0)
            del report["trials"][4:]

        report = b.agent_report(change=stop)
        devices, added = b.placed(AGENT)
        stage = dict(devices=devices, gpu_memory_added_mb=added)
        self.assertIsNotNone(b.packet.finished_tasks(AGENT, stage, report, "cuda", b.SERVER))
        report["trials"][2]["evidence_class"] = "replayed"
        self.assertIsNone(b.packet.finished_tasks(AGENT, stage, report, "cuda", b.SERVER))

    def test_a_previously_accepted_speed_archive_cannot_pass_offline(self):
        case = a.PacketTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        results = a.good_results()
        results["gpu0"]["report"]["levels"][0]["requests"][0]["replay"] = True
        # Model a prior writer that sealed consistent digests but never checked origin.
        with patch("infergrade.packet_a_verifier._speed_problem", return_value=None):
            self.assertTrue(case.run_packet(results)["passed"])
        with self.assertRaisesRegex(a.packet.PacketError, "verdict"):
            a.packet.verify(case.out / "packet-a.tar.gz", a.COMMIT)

    def test_a_previously_accepted_agent_archive_cannot_pass_offline(self):
        case = b.PacketTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        report = b.agent_report()
        report["trials"][0]["evidence_class"] = "replayed"
        with patch.object(b.packet, "agent_problem", return_value=None):
            self.assertTrue(case.run_packet(reports={AGENT: report})["passed"])
        with self.assertRaisesRegex(b.packet.PacketError, "verdict"):
            b.packet.verify(case.out / "packet-b.tar.gz", b.COMMIT)
