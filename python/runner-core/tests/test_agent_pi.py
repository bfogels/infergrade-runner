"""Pi as the agent of an agent task. No container, no model and no Pi runs here: stand-ins write what they would leave."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
from datetime import datetime, timedelta, timezone
import functools
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import agent_model_gate as gates
from infergrade import agent_pi
from infergrade import agent_protocol
from infergrade import agent_tasks as agents
from infergrade import public_harness as lane
import test_agent_model_gate as gate_tests
import test_agent_tasks as lane_tests

RELAY = agents.relay_file(lane_tests.GUARD)


def pi_request(work, **changes):
    request = lane_tests.agent_request(work)
    request["limits"].pop("turns_per_task")
    request["server"]["context_tokens"] = 65536
    return {**request, "agent": {"name": "pi", "version": "1.10.0", "shown_model_name": "Example-9B"}, **changes}


def message(reason, text="done", role="assistant", when="2026-12-19T10:00:30.000Z"):
    return {"type": "message", "id": "x", "timestamp": when, "message": {"role": role, "stopReason": reason, "content": [{"type": "text", "text": text}] if text else []}}


def session(*reasons, extra=()):
    return "".join(json.dumps(event) + "\n" for event in [{"type": "session", "id": "s"}, *extra, *(message(reason) for reason in reasons)])


class RequestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def job(self, request, context=65536):
        return agents.job_config(agents.validate_request(request), lane_tests.TASK, Path("/tasks"), lane_tests.GUARD, self.work, "http://127.0.0.1:1/v1", context)

    def test_terminus_stays_what_runs_if_nothing_is_said(self):
        plain = lane_tests.agent_request(self.work)
        named = self.job({**plain, "agent": dict(agents.TERMINUS)}, 32768)
        self.assertEqual(self.job(plain, 32768), named)
        self.assertEqual((named["agents"][0]["name"], len(named["environment"]["extra_docker_compose"])), ("terminus-2", 1))

    def test_what_cannot_be_done_as_asked_is_refused(self):
        agent = {"name": "pi", "version": "1.10.0", "shown_model_name": "Example-9B"}
        for label, change, why in (
                ("newer", {"agent": {**agent, "version": "1.11.0"}}, "agent.version"), ("latest", {"agent": {**agent, "version": "latest"}}, "agent.version"),
                ("no version", {"agent": {"name": "pi", "shown_model_name": "m"}}, "missing"), ("no name", {"agent": {"name": "pi", "version": "1.10.0"}}, "missing"),
                ("an option it has not", {"agent": {**agent, "temperature": 0}}, "unknown"), ("another agent", {"agent": {"name": "codex", "version": "1"}}, "agent must be"),
                ("another Terminus", {"agent": {"name": "terminus-2", "version": "2.0.1"}}, "agent must be"), ("nothing", {"agent": {}}, "agent must be"),
                ("attached", {"server": {"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}, "model": {"label": "m"}}, "managed server"),
                ("turn limit", {"limits": lane_tests.agent_request(self.work)["limits"]}, "turns_per_task"),
                ("little room", {"server": {**pi_request(self.work)["server"], "context_tokens": agent_pi.MIN_CONTEXT - 1}}, "at least")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, why):
                agents.validate_request(pi_request(self.work, **change))
        for name in ("Example-9B-Q4_K_M", "example-q8", "Example-9B.gguf", "Example-9B-GPTQ", "Example-fp16", "Example-9B-BF16", "Example-4bit", "Example-IQ4_XS", "org/Example", "two words", "Example-9B-NF4", "Example-9B-4-bit", "Example-9B-TQ1_0", "Example-20b-MXFP4", "Example-9B-W4A16", "Example-9B-1.58bit", "Example-9B-Q4KM", "Example-ggml", "Example-9B-onnx"):
            with self.subTest(name), self.assertRaisesRegex(lane.HarnessError, "plain name"):
                agents.validate_request(pi_request(self.work, agent={**agent, "shown_model_name": name}))
        for name in ("Example-9B", "Qwen4-14B", "gemma-5-27b-it", "Mistral-Q-Large", "Llama-4.1-8B-Instruct", "BitNet-b1.58-2B-4T", "gemma-5-12b-it-qat"):
            with self.subTest(name):
                agents.validate_request(pi_request(self.work, agent={**agent, "shown_model_name": name}))

    def test_a_context_of_another_type_is_refused_in_words(self):
        for request in (pi_request(self.work), lane_tests.agent_request(self.work)):
            for context in ("65536", [65536], None, 65536.0, True):
                with self.subTest(agent=request.get("agent"), context=context), self.assertRaises(lane.HarnessError):
                    agents.validate_request(dict(request, server=dict(request["server"], context_tokens=context)))

    def test_the_job_gives_harbor_only_its_own_options(self):
        job = self.job(pi_request(self.work))
        (agent,) = job["agents"]
        self.assertEqual(agent, {"name": "pi", "model_name": "openai/Example-9B", "base_url": agent_pi.URL,
                                 "kwargs": {"version": "1.10.0", "model_api": "openai-completions", "context_window": 65536, "max_output_tokens": 512}})
        self.assertEqual((job["retry"]["max_retries"], job["environment"]["extra_docker_compose"]), (0, [str(lane_tests.GUARD), str(RELAY)]))

    def test_the_server_gets_what_pi_never_sends(self):
        source = {"source": "https://huggingface.co/a/b/blob/%s/generation_config.json" % ("0" * 40)}
        chosen = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
        for protocol, sampler, wanted in (
                ("paired_v1", None, ["--temp", "0.0", "--samplers", "temperature", "--seed", "1", "--chat-template-kwargs", '{"enable_thinking": false}']),
                ("reference_v1", chosen, ["--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0.0", "--samplers", ";".join(lane.SAMPLER_ORDER), "--chat-template-kwargs", '{"enable_thinking": true}']),
                ("default_v1", chosen, ["--temp", "0.7"])):
            with self.subTest(protocol):
                request = agents.validate_request(pi_request(self.work, protocol=protocol, **({"sampler": {"settings": sampler, **source}} if sampler else {})))
                panel = agents._as_panel(request)
                plain = lane.server_command(panel, 1)
                command = agent_pi.launch(plain, request, panel)
                for name, value in zip(wanted[::2], wanted[1::2]):
                    self.assertEqual((command.count(name), command[command.index(name) + 1]), (1, value))
                self.assertEqual((command[command.index("--alias") + 1], command[command.index("--predict") + 1]), ("Example-9B", "512"))
                self.assertEqual("--chat-template-kwargs" in command, protocol != "default_v1", "without a switch, none is sent")
                every = {name for name in lane.sampler(panel)}
                self.assertEqual({agent_pi._FLAGS[name] for name in every} - set(command), set(), "each setting is named")
                self.assertEqual(plain, lane.server_command(panel, 1), "the other lanes' command stays as it was")
        with mock.patch.object(lane, "sampler", return_value={**lane.sampler(panel), "new_one": 1}), self.assertRaisesRegex(lane.HarnessError, "no server option is known for new_one"):
            agent_pi.launch(plain, request, panel)

    def test_a_server_that_did_not_take_the_thinking_switch_is_refused(self):
        for protocol, seen, fine in (("paired_v1", "same_as_off", True), ("paired_v1", "same_as_on", False), ("paired_v1", "differs_from_both", False), ("paired_v1", None, False),
                                     ("paired_v1", "template_has_no_switch", True), ("reference_v1", "same_as_on", True), ("reference_v1", "same_as_off", False), ("default_v1", "same_as_on", True), ("default_v1", None, True)):
            with self.subTest(protocol=protocol, seen=seen):
                self.assertEqual(agent_pi.setting_problem({"protocol": protocol}, {"prompt_without_switch": seen}) is None, fine)

    def test_the_relay_opens_one_way_and_nothing_else(self):
        text = "\n".join(line for line in RELAY.read_text().splitlines() if not line.strip().startswith("#"))
        guard = lane_tests.GUARD.read_text()
        image = re.search(r"image: (\S+@sha256:[0-9a-f]{64})", text).group(1)
        self.assertIn(image, guard, "the one image that Runner fetches and charges already")
        for word in ("docker.sock", "privileged", "ports:", "cap_add", "extra_hosts", "network_mode: host", "pid:", "host.docker.internal"):
            self.assertNotIn(word, text)
        relay, main = text.split("  main:\n")
        self.assertEqual((relay.count("source:"), main.count("volumes"), main.count("source:")), (1, 0, 0), "only the relay gets the socket's folder")
        for needed in ("network_mode: service:guard", "cap_drop: [ALL]", "read_only: true", "no-new-privileges:true", 'user: "${INFERGRADE_GATE_USER}"', "create_host_path: false", 'infergrade.agent-run=${INFERGRADE_AGENT_RUN}'):
            self.assertIn(needed, relay)
        port = re.search(r"tcp://127\.0\.0\.1:(\d+)", relay).group(1)
        self.assertEqual(agent_pi.URL, "http://127.0.0.1:%s/v1" % port)
        self.assertIn("http://127.0.0.1:%s%s" % (port, gates.READY), relay)


class SessionTests(unittest.TestCase):
    def test_what_a_session_says(self):
        for text, turns, failed, last in ((session("toolUse", "stop"), 2, 0, "stop"), (session("toolUse", "error", "toolUse", "length"), 3, 1, "length"), (session("toolUse", "error", "error"), 1, 2, "error"),
                                          (session("toolUse") + '{"type": "mess', 1, 0, "toolUse"), (session(), 0, 0, None), (session("a word of the model"), 1, 0, "not_recorded")):
            found = agent_pi.read_session(text.encode())
            self.assertEqual((found["turns"], found["failed_replies"], found["last_stop_reason"]), (turns, failed, last))
        found = agent_pi.read_session(session("stop", extra=[{"type": "compaction", "summary": "x"}, message(None, role="user")]).encode())
        self.assertEqual((found["compactions"], found["turns"], found["last_reply_empty"]), (1, 1, False))
        self.assertTrue(agent_pi.read_session(json.dumps(message("stop", text="")).encode())["last_reply_empty"])
        for broken in ('{"type": "mess\n' + session("stop"), "[]\n", '{"type": 1}\n', '{"type": "message", "message": {"role": "assistant"}}\n'):
            with self.subTest(broken), self.assertRaises(lane.HarnessError):
                agent_pi.read_session(broken.encode())

    def test_a_last_line_may_be_cut_inside_a_letter(self):
        whole, last = session("toolUse").encode(), json.dumps(message("stop", text="\u8bed\u8a00"), ensure_ascii=False).encode()
        cut = last[:last.index("\u8bed".encode()) + 1]
        self.assertRaises(UnicodeDecodeError, cut.decode)
        self.assertEqual(agent_pi.read_session(whole + cut)["turns"], 1)
        self.assertEqual(agent_pi.read_session(whole + last)["turns"], 2, "a whole last line without its end counts")
        with self.assertRaises(lane.HarnessError):
            agent_pi.read_session(cut + b"\n" + whole)

    def test_what_a_late_pi_does_is_counted_apart(self):
        """Its gate is closed then. Those refusals are no failed replies of the task's time."""
        late = "2026-12-19T10:02:00.000Z"
        text = (session("toolUse") + "".join(json.dumps(message("error", when=late)) + "\n" for _ in range(4))).encode()
        until = agent_pi.moment("2026-12-19T10:01:30.5Z")
        for limit, data, wanted in ((until, text, (1, 0, "toolUse", 4)), (None, text, (1, 4, "error", None)), (until, text + json.dumps(message("stop", when=None)).encode(), (2, 4, "stop", None)),
                                    (until, session("toolUse", "stop").encode(), (2, 0, "stop", 0))):
            found = agent_pi.read_session(data, limit)
            self.assertEqual((found["turns"], found["failed_replies"], found["last_stop_reason"], found["late_replies"]), wanted)


class RunTests(unittest.TestCase):
    """Whole runs. The stand-in for Harbor asks the stand-in server through the real gate, as an agent in a container would."""
    IDENTIFIED = dict(lane_tests.AccountingTests.IDENTIFIED, context_tokens_per_slot=65536, prompt_without_switch="same_as_off")
    whole_runs, generate, setUp = lane_tests.AccountingTests.whole_runs, lane_tests.AccountingTests.generate, lane_tests.AccountingTests.setUp

    @contextlib.contextmanager
    def world(self, plan="stream", system="Linux", qualified=True):
        """A stand-in model server, and each try's gate with what Harbor's process gets to know of it."""
        self.routes, real = [], agents._model_route
        with gate_tests.StandIn(plan) as server:
            self.server = server
            threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

            @contextlib.contextmanager
            def route(request, task, _base, jobs):
                with real(request, task, "http://127.0.0.1:%d/v1" % server.server_port, jobs) as (gate, known):
                    self.routes.append((gate, known))
                    yield gate, known
            with mock.patch.object(agents, "_model_route", route), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), \
                    mock.patch.object(agents.platform, "system", return_value=system), mock.patch.object(agent_pi, "QUALIFIED", qualified), mock.patch.object(agents.time, "sleep"):
                yield server
            server.shutdown()

    def ask(self, known, key=None, **headers):
        """One request as the relay hands it over. Returns the status."""
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(10)
            client.connect(known["INFERGRADE_GATE_FOLDER"] + "/model.sock")
            client.sendall(gate_tests.GateTests.request(None, key=key or known["OPENAI_API_KEY"], **headers))
            raw = b""
            with contextlib.suppress(ConnectionResetError):
                while True:
                    part = client.recv(65536)
                    if not part:
                        return int(raw.split()[1])
                    raw += part
        return int(raw.split()[1])

    def trial_into(self, job, asks=2, said=None, change=None, sessions=1, tested=0.0, lost=0, program=gate_tests.PI, counted=7, read=10, **options):
        """Harbor's stand-in: the agent asks `asks` times, and `said` is the session file that Pi leaves. The tests begin
        `tested` seconds after that, by Harbor's clock. Before that, `lost` replies break off, which no log shows."""
        for _ in range(lost):
            with mock.patch.object(self.server, "plan", "breaks"):
                self.ask(self.routes[-1][1])
        for _ in range(asks):
            self.ask(self.routes[-1][1], **{"User-Agent": program})
            self.generate(json.loads(json.dumps(self.request)), 7)
        lane_tests.AccountingTests.trial_into(self, job, turns=None, tokens=counted * asks, read=read * asks, **options)
        folder = job / "trial-0/agent/pi/sessions"
        folder.mkdir(parents=True)
        for number in range(sessions):
            (folder / ("%d.jsonl" % number)).write_text(session("toolUse", "stop") if said is None else said)
        if sessions:  # Harbor makes it from the session file
            (job / "trial-0/agent/trajectory.json").write_text("{}")
        result = json.loads((job / "trial-0/result.json").read_text())
        if (result.get("verifier") is not None or result.get("verifier_result")) and options.get("error") != "CancelledError":
            result["verifier"] = {**(result.get("verifier") or {}), "started_at": None if tested is None else (datetime.now(timezone.utc) + timedelta(seconds=tested)).isoformat()}
            (job / "trial-0/result.json").write_text(json.dumps(result))
        if change:
            change(job / "trial-0")

    def go(self, *endings, times=1, **options):
        self.request = pi_request(self.work)
        return self.whole_runs(self.request, list(endings), times, seen=[dict(self.IDENTIFIED)] * times, **options)

    def test_a_whole_run(self):
        with self.world() as server:
            _ran, (report,) = self.go({}, polls=[None, 0])
        (row,) = report["trials"]
        self.assertEqual((report["state"], report["summary"]["passed"], row["turns"], row["last_stop_reason"], row["unreadable_replies"]), ("complete", 1, 2, "stop", None))
        self.assertEqual((row["gate"]["requests"], row["gate"]["answered"], row["gate"]["output_tokens"], row["gate"]["closed_because"], row["server_output_tokens"]), (2, 2, 14, "the_agent_ended", 14))
        self.assertGreater(row["gate"]["last_reply_seconds_before_the_tests"], 0)
        self.assertEqual([name for name in (*row, *row["gate"]) if name.endswith("_at")], [], "no clock times in a report")
        self.assertEqual(len(server.got), 2)
        gate, known = self.routes[0]
        self.assertEqual(set(known), {"OPENAI_API_KEY", "INFERGRADE_GATE_FOLDER", "INFERGRADE_GATE_USER"})
        self.assertFalse(gate.folder.exists())
        self.assertEqual(gate.seconds, lane_tests.TASK["agent_seconds"])
        for path in (path for path in (self.work / "out").rglob("*") if path.is_file()):
            self.assertNotIn(known["OPENAI_API_KEY"].encode(), path.read_bytes(), path.name)
        protocol = report["protocol"]
        self.assertEqual((protocol["agent"]["version_asked"], protocol["agent"]["version_seen"], "npm_packages_that_pi_needs" in protocol["agent"]["not_pinned"]), ("1.10.0", "1.10.0", True))
        self.assertEqual((protocol["sampler"]["set_by"], protocol["sampler"]["sent_by_the_agent"], protocol["sampler"]["seen_in_the_servers_log"]), ("server_default", [{}], True))
        self.assertEqual((protocol["turns"], protocol["network"]["replies_during_the_tests"], protocol["reasoning"]["obeyed_by_the_model"]), ({"limit": None, "taken": 2}, False, None))
        self.assertEqual((protocol["context"]["reply_limits_sent"], protocol["for_rankings"], protocol["model"]["name_the_agent_sees"]), ([512], False, "Example-9B"))

    def test_each_try_has_a_key_of_its_own(self):
        with self.world():
            self.go({**lane_tests.NOT_STARTED, "asks": 0, "sessions": 0}, {}, times=2)
            keys = [known["OPENAI_API_KEY"] for _gate, known in self.routes]
        self.assertEqual((len(keys), len(set(keys)), min(map(len, keys)) > 40), (2, 2, True))

    def test_pi_that_lost_its_model_is_no_failed_task(self):
        """Pi reports success even if its last call failed, and Harbor then writes 0. The model had answered: no second try."""
        with self.world():
            ran, reports = self.go({"rewards": {"reward": 0}, "said": session("toolUse", "error", "error", "error", "error")}, {}, times=2)
        self.assertEqual(len(ran), 1)
        for report in reports:
            (row,) = report["trials"]
            self.assertEqual((report["state"], report["summary"]["passed"], row["status"], row["ending"], row["harbor_wrote"], row["failed_replies"]), ("incomplete", None, "ungraded", agent_pi.FAILED, 0, 4))

    def test_pi_that_never_reached_the_model_may_try_again(self):
        with self.world():
            ran, reports = self.go({"rewards": {"reward": 0}, "asks": 0, "said": session("error", "error")}, {"rewards": {"reward": 0}, "said": session("toolUse", "stop")}, times=2)
        self.assertEqual((len(ran), reports[0]["trials"][0]["ending"], reports[1]["summary"]["passed"], reports[1]["state"]), (2, agents.NO_REPLY, 0, "complete"))

    def test_a_deadline_is_graded_only_if_the_model_was_asked(self):
        for asks, lost, said, wanted in ((1, 0, session("toolUse"), ("graded", False)), (0, 1, session(), ("graded", False)), (0, 0, session(), ("ungraded", None))):
            with self.subTest(asks=asks, lost=lost), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                _ran, (report,) = self.go({"rewards": {"reward": 0}, "error": "AgentTimeoutError", "asks": asks, "lost": lost, "said": said})
                (row,) = report["trials"]
                self.assertEqual((row["status"], row["passed"], row["ending"], row["agent_out_of_time"]), (*wanted, "out_of_time", True))

    def test_each_reply_that_broke_off_is_charged_and_never_called_nothing(self):
        """Pi asks again after one. The server's log shows none of them, and Pi writes them down with zero tokens."""
        for lost, reserved, total in ((0, 0, 14), (1, 512, None), (3, 1536, None)):
            with self.subTest(lost=lost), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                _ran, (report,) = self.go({"lost": lost})
                summary = report["summary"]
                self.assertEqual((report["state"], summary["unlogged_tokens_at_most"], summary["output_tokens"], summary["input_tokens"] is None, summary["output_tokens_at_least"], report["trials"][0]["gate"]["replies_not_finished"]),
                                 ("complete", reserved, total, bool(lost), 14, lost))

    def test_a_cut_reply_is_charged_with_the_limit_that_was_asked_for(self):
        """Any program in the task's container has the try's key, and the gate passes its request on unchanged."""
        for named, charged in ((None, 512), (100, 512), (60000, 60000), (900000, 65536)):  # no reply is longer than the context
            with self.subTest(named=named), tempfile.TemporaryDirectory() as folder, self.world(), \
                    mock.patch.dict(gate_tests.ASKED, {} if named is None else {"max_completion_tokens": named}):
                self.work = Path(folder)
                _ran, (report,) = self.go({"lost": 1})
                self.assertEqual((report["summary"]["unlogged_tokens_at_most"], report["trials"][0]["gate"]["replies_not_finished"]), (charged, 1))

    def test_replies_that_only_the_gate_saw_are_not_called_no_reply(self):
        """Each of them broke off, so the server logged none and Pi counts them as failed."""
        with self.world():
            _ran, (report,) = self.go({"rewards": {"reward": 0}, "asks": 0, "lost": 1, "said": session()})
        self.assertEqual([row["ending"] for row in report["trials"]], [agents.NOT_IN_ITS_RECORD])

    def test_a_reply_that_broke_off_allows_no_second_answer(self):
        """The model had begun to answer, although the server's log shows nothing."""
        failed = {"rewards": {"reward": 0}, "asks": 0, "said": session("error", "error")}
        with self.world():
            ran, reports = self.go({**failed, "lost": 2}, {}, times=2)
        self.assertEqual((len(ran), reports[1]["state"], reports[1]["summary"]["run_again"], reports[1]["summary"]["output_tokens"]), (1, "incomplete", 0, None))
        with tempfile.TemporaryDirectory() as folder, self.world() as server:
            self.work, server.plan = Path(folder), "error"
            with mock.patch.object(self, "generate"):  # an error of the server is no answer
                ran, reports = self.go(*[{**failed, "asks": 2, "counted": 0, "read": 0}] * 2, times=2)
        self.assertEqual((len(ran), reports[1]["summary"]["run_again"], reports[1]["trials"][0]["gate"]["any_reply_passed_on"], reports[1]["trials"][0]["gate"]["anything_passed_on"]), (2, 1, False, True))

    def test_replies_that_only_the_server_shows_are_not_called_no_reply(self):
        for said, ending in ((session("error", "error"), agent_pi.FAILED), (session(), agents.NOT_IN_ITS_RECORD)):
            with self.subTest(ending), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                ran, reports = self.go({"rewards": {"reward": 0}, "said": said}, {}, times=2)
                self.assertEqual((len(ran), reports[1]["trials"][0]["ending"], reports[1]["trials"][0]["server_output_tokens"]), (1, ending, 14))

    def test_another_version_that_names_itself_leaves_the_grade_unproven(self):
        for program, seen, stopped in (("pi/1.11.0 (linux; node/v22.21.1; x64)", "1.11.0", "another_version_of_the_agent_asked"), ("curl/8.5.0", None, None)):
            with self.subTest(program), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                _ran, (report,) = self.go({"program": program})
                self.assertEqual((report["stopped_by"], report["protocol"]["agent"]["version_seen"]), (stopped, seen))

    def test_a_summary_of_the_history_is_a_reply_too(self):
        row, gate = {"turns": 2, "context_summaries": 1}, {"gate_fault": False, "client": [], "anything_passed_on": True, "last_reply_seconds_before_the_tests": 1.0}
        self.assertEqual(agent_pi.accounting_problem(row, {**gate, "answered": 2}, "1.10.0"), "the_gate_does_not_account_for_every_reply")
        self.assertIsNone(agent_pi.accounting_problem(row, {**gate, "answered": 3}, "1.10.0"))

    def test_a_stop_and_a_kill_keep_what_the_gate_counted(self):
        """Three replies break off, then the try is stopped or its Runner killed. Each can have cost a whole reply."""
        for killed, reserved in ((False, 1536), (True, 2048)):  # after a kill, one more can have been on its way
            with self.subTest(killed=killed), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                ending = {"lost": 3, "asks": 0, "error": "CancelledError", "rewards": None, "said": session("error", "error", "error")}
                pressed = mock.patch.object(lane, "machine_sample", side_effect=[{"pressure_level": level} for level in [0] * 4 + [4] * 200])
                kill = mock.patch.object(agents, "read_trial", side_effect=SystemExit) if killed else contextlib.nullcontext()
                with kill, contextlib.ExitStack() as stack:
                    if not killed:
                        stack.enter_context(pressed)
                    else:
                        stack.enter_context(self.assertRaises(SystemExit))
                    self.go(ending, polls=[None, 0])
                _ran, (last,) = self.go({}, resumed=True)
                (cut,) = last["set_aside"]
                self.assertEqual((last["state"], cut["gate"]["replies_not_finished"], last["summary"]["unlogged_tokens_at_most"], last["summary"]["cut_short_after_replies"], last["summary"]["output_tokens"]),
                                 ("complete", 3, reserved, 1, None))
                self.assertIs(last["protocol"]["network"]["replies_during_the_tests"], False, "the interrupted try had no tests")

    def test_a_deadline_before_pi_wrote_its_session_is_proven_like_any_other(self):
        """Pi's first reply breaks off at the deadline. There is no session file then, and so no trajectory."""
        late = {"error": "AgentTimeoutError", "rewards": {"reward": 0}, "lost": 1, "asks": 0, "sessions": 0, "tested": 0.2}
        with self.world():
            _ran, (report,) = self.go(late, polls=[None, 0])
        (row,) = report["trials"]
        self.assertEqual((report["state"], row["status"], row["passed"], row["ending"], row["gate"]["closed_because"]), ("complete", "graded", False, "out_of_time", "the_agent_ended"))
        self.assertGreater(row["gate"]["last_reply_seconds_before_the_tests"], 0)
        self.assertNotIn("tests_began_at", row)
        with tempfile.TemporaryDirectory() as folder, self.world():
            self.work = Path(folder)
            _ran, (report,) = self.go({**late, "tested": -5}, polls=[None, 0])
        self.assertEqual((report["trials"], report["stopped_by"]), ([], "the_model_may_have_answered_during_the_tests"))

    def test_what_harbor_writes_after_the_agent_closes_the_gate(self):
        jobs = self.work / "one"
        self.assertFalse(agents._agent_ended(jobs), "Harbor has not made a folder yet")
        (jobs / "job/trial-0/agent").mkdir(parents=True)
        (jobs / "job/config.json").write_text("{}")
        self.assertFalse(agents._agent_ended(jobs))
        for name in ("exception.txt", "agent/trajectory.json", "artifacts/manifest.json"):
            path = jobs / "job/trial-0" / name
            path.parent.mkdir(exist_ok=True)
            for make in (lambda: path.write_text(""), lambda: path.symlink_to("x" * 300)):  # noqa: B023 - a name that is too long to look up
                make()
                self.assertTrue(agents._agent_ended(jobs), name)
                path.unlink()
            self.assertFalse(agents._agent_ended(jobs))

    def test_a_gate_that_ended_with_its_runner_may_miss_the_last_request(self):
        counted = gates.summarize([])
        whole, recovered = agent_pi.before_the_tests({**counted, "last_reply_at": None}, None), agent_pi.before_the_tests(counted, None)
        self.assertEqual((whole["any_reply_passed_on"], recovered["any_reply_passed_on"]), (False, None))
        row = {"status": "ungraded", "ending": "error:NonZeroAgentExitCodeError", "server_output_tokens": 0, "output_tokens": None, "turns": None, "agent_out_of_time": None}
        for gate, started, silent in ((whole, True, True), (recovered, True, False), (recovered, None, False), (recovered, False, True)):
            self.assertIs(agents.never_answered({**row, "gate": gate, "agent_started": started}), silent)
            self.assertIs(agents._may_have_been_answered({**row, "interrupted": True, "gate": gate, "agent_started": started}), not silent)

    def test_a_reply_that_went_around_the_gate_leaves_the_grade_unproven(self):
        with self.world():
            _ran, reports = self.go({"asks": 1}, {}, times=2)
        for report in reports:
            self.assertEqual((report["state"], report["stopped_by"], report["summary"]["passed"]), ("incomplete", "the_gate_does_not_account_for_every_reply", None))

    def test_a_fault_of_the_gate_leaves_the_grade_unproven(self):
        with self.world(), mock.patch.object(gates.ModelGate, "summary", lambda gate: {**gates.summarize(gate.entries, True), "last_reply_at": gate.last_reply_at}):
            _ran, (report,) = self.go({})
        self.assertEqual((report["state"], report["stopped_by"]), ("incomplete", "the_model_gate_failed"))

    def test_a_grade_needs_the_last_reply_before_the_tests(self):
        """WD-301: that the route was closed at some time proves nothing. The gate's last reply and the tests' start do."""
        for label, tested, seen in (("before", 0.0, False), ("after", -60, True), ("no known start", None, None)):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                _ran, (report,) = self.go({"tested": tested})
                self.assertEqual((report["state"], report["stopped_by"], report["summary"]["passed"], report["protocol"]["network"]["replies_during_the_tests"]),
                                 ("complete", None, 1, False) if seen is False else ("incomplete", "the_model_may_have_answered_during_the_tests", None, seen))

    def test_pis_own_count_is_a_total_only_if_the_gate_can_show_that_nothing_is_missing(self):
        gate = {"input_tokens": 30, "output_tokens": 9, "anything_passed_on": True}
        row = {"status": "graded", "agent_out_of_time": False, "failed_replies": 0, "input_tokens": 30, "output_tokens": 9, "server_output_tokens": 9}
        for label, one, total in (("all agree", {**row, "gate": gate}, 9), ("no gate", {**row, "gate": None}, None), ("a gate without its times", {**row, "gate": {**gate, "anything_passed_on": None}}, None),
                                  ("a gate without a count", {**row, "gate": {**gate, "output_tokens": None}}, None), ("Terminus 2 has no gate", {name: value for name, value in row.items() if name != "failed_replies"}, 9)):
            self.assertIs(agents._own_count(one, "output_tokens"), total, label)

    def test_a_folder_that_is_too_long_for_a_socket_is_named_before_anything_starts(self):
        with self.world(), mock.patch.object(tempfile, "gettempdir", return_value="/tmp/" + "x" * 90), self.assertRaisesRegex(lane.HarnessError, "Set TMPDIR to a shorter one"):
            self.go({})
        self.assertFalse((self.work / "out").exists())

    def test_what_a_killed_runners_gate_passed_on_is_unknown_and_not_nothing(self):
        counted = gates.summarize([], False)
        self.assertEqual([agent_pi.before_the_tests(one, 100.0)["anything_passed_on"] for one in (counted, {**counted, "last_reply_at": None}, {**counted, "last_reply_at": 90.0})], [None, False, True])
        self.assertEqual([agent_pi.replies_during_the_tests(agent_pi.before_the_tests(one, 100.0)) for one in (counted, {**counted, "last_reply_at": None}, {**counted, "last_reply_at": 90.0})], [None, False, False])

    def test_nothing_is_claimed_for_a_try_without_the_gates_numbers(self):
        gate = {"anything_passed_on": True, "last_reply_seconds_before_the_tests": 2.0}
        for rows, wanted in (([{"gate": gate}], False), ([{"gate": gate}, {}], None), ([{"gate": gate}, {"agent_started": False}], False), ([], None),
                             ([{"gate": {**gate, "last_reply_seconds_before_the_tests": -1.0}}, {}], True), ([{"gate": {"anything_passed_on": False, "last_reply_seconds_before_the_tests": None}}], False),
                             ([{"gate": {"anything_passed_on": None, "last_reply_seconds_before_the_tests": None}}], None), ([{"gate": gate}, {"interrupted": True}], False)):
            self.assertIs(agent_protocol._during_the_tests(rows), wanted, rows)

    def test_another_version_or_a_second_session_is_not_read(self):
        def version(run):
            result = json.loads((run / "result.json").read_text())
            result["agent_info"]["version"] = "1.11.0"
            (run / "result.json").write_text(json.dumps(result))
        for label, ending in (("version", {"change": version}), ("two sessions", {"sessions": 2}), ("a broken session", {"said": '{"type": "mess\n' + session("stop")})):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                _ran, (report,) = self.go(ending)
                self.assertEqual((report["state"], report["stopped_by"], report["trials"]), ("incomplete", "a_trial_could_not_be_read", []))

    def test_it_stays_switched_off_until_a_rehearsal_was_reviewed(self):
        self.assertFalse(agent_pi.QUALIFIED)
        with self.world(qualified=False), self.assertRaisesRegex(lane.HarnessError, "not been proven"):
            self.go({})
        with self.world(system="Darwin"), self.assertRaisesRegex(lane.HarnessError, "Docker on Linux"):
            self.go({})
        self.assertFalse((self.work / "out").exists())

    def test_a_rehearsal_never_gets_a_score(self):
        with self.world(qualified=False), mock.patch.object(agents, "run", functools.partial(agents.run, rehearsal=True)):
            _ran, reports = self.go({}, times=2)
        for report in reports:
            self.assertEqual((report["state"], report["stopped_by"], report["summary"]["graded"], report["summary"]["passed"], report["summary"]["rate"], report["protocol"]["rehearsal"]),
                             ("incomplete", "rehearsal", 1, None, None, True))
        with self.world(), self.assertRaisesRegex(lane.HarnessError, "other settings"):
            self.go({}, resumed=True)  # it cannot be turned into a real run


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_HARBOR_PI") == "1", "needs the prepared Harbor. Starts nothing")
class RealHarborPiTests(unittest.TestCase):
    """Harbor 0.30.0's own Pi class with a container that only writes down the commands."""

    def test_harbor_takes_the_job_and_adds_nothing_to_the_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            request = agents.validate_request(pi_request(work))
            (work / "job.json").write_text(json.dumps(agents.job_config(request, lane_tests.TASK, Path("/tasks"), lane_tests.GUARD, work, "http://127.0.0.1:1/v1", 65536)))
            home = lane.harness_home(lane.harness_pins(lane.load_pins(), "harbor"), lane.default_cache())
            key = agent_pi.new_key()
            done = subprocess.run([str(home / "venv/bin/python"), "-I", str(Path(__file__).with_name("harbor_pi_probe.py")), str(work / "job.json"), key], capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            found = json.loads(done.stdout)
            self.assertEqual((found["name"], found["version"], found["retries"], found["compose"]), ("pi", "1.10.0", 0, [str(lane_tests.GUARD), str(RELAY)]))
            self.assertIn("npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.10.0 ", found["install"][-1]["command"])
            start = found["run"][-1]
            self.assertIn("pi --print --mode json --session-dir /logs/agent/pi/sessions --provider harbor-endpoint --model Example-9B 3>&-", start["command"], "no other option, so no added prompt")
            self.assertEqual(sorted(value for name, value in start["env"].items()), sorted([key, "the task's own words"]))
            self.assertEqual([command for command in found["run"][:-1] if command["env"]], [], "the key goes to Pi's own start only")
            ((path, text),) = found["files"].items()
            self.assertEqual((path, json.loads(text)), ("/tmp/harbor-pi-agent/models.json", {"providers": {"harbor-endpoint": {
                "baseUrl": agent_pi.URL, "apiKey": "$OPENAI_API_KEY", "api": "openai-completions", "models": [{"id": "Example-9B", "maxTokens": 512, "contextWindow": 65536}]}}}))

    def test_harbor_refuses_an_option_it_does_not_have(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            job = agents.job_config(agents.validate_request(pi_request(work)), lane_tests.TASK, Path("/tasks"), lane_tests.GUARD, work, "http://127.0.0.1:1/v1", 65536)
            job = copy.deepcopy(job)
            job["agents"][0]["kwargs"]["temperature"] = 0
            (work / "job.json").write_text(json.dumps(job))
            home = lane.harness_home(lane.harness_pins(lane.load_pins(), "harbor"), lane.default_cache())
            done = subprocess.run([str(home / "venv/bin/python"), "-I", str(Path(__file__).with_name("harbor_pi_probe.py")), str(work / "job.json"), "k" * 40], capture_output=True, text=True, timeout=120)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("temperature", done.stderr)


# Runs in the task's container as a command of the agent. The stand-in server reads the answer in the next request.
LOOK_AROUND = r"""
reach() { if timeout 5 bash -c "exec 3<>/dev/tcp/$2/$3" 2>/dev/null; then echo "$1 open"; else echo "$1 closed"; fi; }
ask() { exec 3<>/dev/tcp/127.0.0.1/47821; printf "$2" >&3; IFS= read -r -t 5 line <&3; exec 3>&-; echo "$1 ${line:9:3}"; }
reach internet 1.1.1.1 443; reach this_machine HOST_ADDRESS LISTENER; reach cloud 169.254.169.254 80; reach other_port 127.0.0.1 47822
ask models 'GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n'
ask other_key 'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer other\r\nContent-Length: 2\r\n\r\n{}'
echo mounts $(cut -d' ' -f2 /proc/mounts)
echo sockets $(find / -xdev -type s 2>/dev/null)
echo names $(env | cut -d= -f1)
echo rights $(grep CapEff /proc/self/status | cut -f2)
"""


class StandInServerTests(unittest.TestCase):
    """The stand-in for the rehearsal: started by the lane, asked through the real gate. No Pi, no container."""

    def test_it_plays_a_conversation_under_the_servers_own_sampler(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            request = agents.validate_request({**pi_request(work), "model": lane_tests.make_request(work, conversation=[["bash", {"command": "ls"}], [None, "Done."]], breaks_off=1)["model"]})
            jobs, history = work / "private/try", [{"role": "user", "content": "task"}]
            jobs.mkdir(parents=True)
            got = []
            with agents._server(request, work / "private", mock.Mock(reason=None), time.monotonic() + 60) as (base, _process, seen), agents._model_route(request, lane_tests.TASK, base, jobs) as (gate, known):
                for _ in range(3):
                    body = json.dumps({"model": "Example-9B", "stream": True, "max_tokens": 512, "messages": history}).encode()
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(10)
                        client.connect(known["INFERGRADE_GATE_FOLDER"] + "/model.sock")
                        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nAuthorization: Bearer %s\r\nContent-Length: %d\r\n\r\n%s"
                                       % (known["OPENAI_API_KEY"].encode(), len(body), body))
                        raw = b"".join(iter(lambda: client.recv(65536), b""))  # noqa: B023
                    events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: {")]
                    choices = [event["choices"][0] for event in events if event["choices"]]
                    calls = [call for choice in choices for call in choice["delta"].get("tool_calls", [])]
                    got.append((choices[-1]["finish_reason"], "".join(call["function"]["arguments"] for call in calls), "".join(choice["delta"].get("content") or "" for choice in choices)))
                    if got[-1][0]:
                        history.append({"role": "assistant", "content": None})
                counted = gate.summary()
            self.assertEqual(got, [(None, '{"command": "ls"}', ""), ("tool_calls", '{"command": "ls"}', ""), ("stop", "", "Done.")])
            self.assertEqual((counted["answered"], counted["replies_not_finished"], seen["prompt_without_switch"]), (2, 1, "same_as_off"))
            evidence, panel = lane._server_evidence(work / "private/server.log"), agents._as_panel(request)
            self.assertIsNone(lane.evidence_problem(panel, evidence, []), "the log shows the sampler of the server's own start")


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_AGENT_PI") == "1", "needs Docker on Linux, the prepared Harbor and the Internet. Installs Pi in a task's container")
class DockerPiTests(unittest.TestCase):
    """The rehearsal: Harbor, Docker, the guard, the relay, the gate and Pi are real. Only the model is a stand-in.

    Nobody has run these tests yet. No workflow starts them.
    """

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.keys = Path(temporary.name), []
        real = agent_pi.new_key
        for patcher in (mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.dict(os.environ, {"RUNNER_TEST_SECRET": "x"}),
                        mock.patch.object(agent_pi, "new_key", side_effect=lambda: self.keys.append(real()) or self.keys[-1])):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_with(self, *conversation, resume=False, **behavior):
        if not resume:
            made = lane_tests.make_request(self.work, **({"conversation": list(conversation)} if conversation else {}), **behavior)
            self.request = {**pi_request(self.work), "model": made["model"]}
        report = agents.run(self.request, self.work / "out", lane.default_cache(), resume=resume, say=lambda line: print(line, file=sys.stderr), rehearsal=True)
        logs = [path.read_text()[-3000:] for path in (self.work / "out").glob("private/*-0/harbor.log")]
        self.assertEqual([agents.docker(*command, "--filter", "label=" + agents._LABEL) for command in (("ps", "-aq"), ("network", "ls", "-q"))], ["", ""], "a container or a network is left")
        for path in (path for path in (self.work / "out").rglob("*") if path.is_file()):
            self.assertFalse([key for key in self.keys if key.encode() in path.read_bytes()], "%s holds a key" % path.name)
        return report, logs

    def requests(self):
        return [json.loads(line) for line in Path(self.request["model"]["path"] + ".requests").read_text().splitlines()]

    def test_pi_reaches_the_model_and_nothing_else_of_this_machine(self):
        # The task bridge is created later. Use a specific address on the Docker
        # host and prove the exact endpoint is live before testing the guard.
        gateway = agents.docker("network", "inspect", "--format", "{{(index .IPAM.Config 0).Gateway}}", "bridge")
        host = ipaddress.IPv4Address(gateway)
        self.assertFalse(host.is_unspecified or host.is_loopback)
        with socket.socket() as listener:
            listener.bind((str(host), 0))
            listener.listen()
            address, port = listener.getsockname()
            socket.create_connection((address, port), timeout=5).close()
            listener.accept()[0].close()
            command = LOOK_AROUND.replace("HOST_ADDRESS", address).replace("LISTENER", str(port))
            report, logs = self.run_with(["bash", {"command": command}], [None, "Done."])
        self.assertEqual((report["stopped_by"], report["summary"]["graded"], report["summary"]["passed"]), ("rehearsal", 1, None), (report, logs))
        (row,), protocol = report["trials"], report["protocol"]
        self.assertEqual((row["turns"], row["failed_replies"], row["last_stop_reason"], row["gate"]["answered"], row["gate"]["refused"], row["gate"]["gate_fault"]), (2, 0, "stop", 2, 2, False), row)
        self.assertGreater(row["gate"]["last_reply_seconds_before_the_tests"], 0)
        self.assertEqual((protocol["agent"]["version_seen"], protocol["sampler"]["sent_by_the_agent"], protocol["sampler"]["seen_in_the_servers_log"], protocol["context"]["reply_limits_sent"]), ("1.10.0", [{}], True, [512]))
        first, second = self.requests()
        self.assertEqual((first["model"], first["stream"], first["messages"][-1]["role"]), ("Example-9B", True, "user"))
        answer = second["messages"][-1]
        self.assertEqual(answer["role"], "tool")
        said = answer["content"] if isinstance(answer["content"], str) else "".join(part["text"] for part in answer["content"])
        found = {name: rest.split() for name, _space, rest in (line.partition(" ") for line in said.splitlines() if line)}
        self.assertEqual({name: found[name] for name in ("internet", "this_machine", "cloud", "other_port", "models", "other_key")},
                         {"internet": ["open"], "this_machine": ["closed"], "cloud": ["closed"], "other_port": ["closed"], "models": ["404"], "other_key": ["401"]}, said)
        self.assertEqual([place for place in found["mounts"] + found["sockets"] if "docker.sock" in place or place.startswith(("/gate", "/home/", "/Users"))], [], said)
        self.assertEqual([name for name in found["names"] if "INFERGRADE" in name or "SECRET" in name or "TOKEN" in name], [], said)
        self.assertEqual(int(found["rights"][0], 16) >> 12 & 3, 0, "it may change the guard's rules or go around them")

    def test_pi_asks_again_after_a_reply_that_broke_off_and_each_is_charged(self):
        report, logs = self.run_with([None, "Done."], breaks_off=2)
        self.assertEqual((report["stopped_by"], report["summary"]["graded"]), ("rehearsal", 1), (report, logs))
        (row,) = report["trials"]
        self.assertEqual((row["turns"], row["failed_replies"], row["gate"]["answered"], row["gate"]["replies_not_finished"]), (1, 2, 1, 2), row)

    def test_the_deadline_passes_while_the_model_still_writes(self):
        """Harbor stops waiting after 45 seconds, and the model would write for three minutes. Runner's own deadline for
        the gate stays at the task's 900 seconds, so only the sign that Harbor went on can close it in time."""
        real = agents.job_config
        with mock.patch.object(agents, "job_config", side_effect=lambda *given: {**real(*given), "agent_timeout_multiplier": 0.05}):
            report, logs = self.run_with(stream=[[half * 0.5, "content", "word "] for half in range(360)])
        (row,) = report["trials"] or [None]
        self.assertIsNotNone(row, (report, logs))
        self.assertEqual((report["stopped_by"], row["status"], row["agent_out_of_time"], row["gate"]["replies_not_finished"]), ("rehearsal", "graded", True, 1), row)
        self.assertGreater(row["gate"]["last_reply_seconds_before_the_tests"], 0)

    def test_a_stop_and_a_second_start(self):
        over = threading.Event()

        def stop():
            while not over.wait(0.2):
                if (self.work / "model.gguf.requests").exists():
                    return os.kill(os.getpid(), signal.SIGINT)
        watcher = threading.Thread(target=stop, daemon=True)
        watcher.start()
        try:
            first, logs = self.run_with([None, "Done."], delay=5)
        finally:  # so that a late signal can never reach another test
            over.set()
            watcher.join(10)
        self.assertEqual((first["state"], first["stopped_by"], first["trials"], [row["interrupted"] for row in first["set_aside"]]), ("incomplete", "interrupted", [], [True]), (first, logs))
        second, logs = self.run_with(resume=True)
        self.assertEqual((second["stopped_by"], second["summary"]["graded"], second["attempts"], len(set(self.keys))), ("rehearsal", 1, 2, 2), (second, logs))


if __name__ == "__main__":
    unittest.main()
