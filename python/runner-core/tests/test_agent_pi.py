"""Pi as the agent of an agent task. No container, no model and no Pi runs here: stand-ins write what they would leave."""
import contextlib
import copy
from datetime import datetime, timedelta, timezone
import functools
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import threading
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


def message(reason, text="done", role="assistant"):
    return {"type": "message", "id": "x", "message": {"role": role, "stopReason": reason, "content": [{"type": "text", "text": text}] if text else []}}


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
        for name in ("Example-9B-Q4_K_M", "example-q8", "Example-9B.gguf", "Example-9B-GPTQ", "Example-fp16", "Example-9B-BF16", "Example-4bit", "Example-IQ4_XS", "org/Example", "two words"):
            with self.subTest(name), self.assertRaisesRegex(lane.HarnessError, "plain name"):
                agents.validate_request(pi_request(self.work, agent={**agent, "shown_model_name": name}))
        for name in ("Example-9B", "Qwen4-14B", "gemma-5-27b-it", "Mistral-Q-Large", "Llama-4.1-8B-Instruct"):
            with self.subTest(name):
                agents.validate_request(pi_request(self.work, agent={**agent, "shown_model_name": name}))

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
            found = agent_pi.read_session(text)
            self.assertEqual((found["turns"], found["failed_replies"], found["last_stop_reason"]), (turns, failed, last))
        found = agent_pi.read_session(session("stop", extra=[{"type": "compaction", "summary": "x"}, message(None, role="user")]))
        self.assertEqual((found["compactions"], found["turns"], found["last_reply_empty"]), (1, 1, False))
        self.assertTrue(agent_pi.read_session(json.dumps(message("stop", text="")))["last_reply_empty"])
        for broken in ('{"type": "mess\n' + session("stop"), "[]\n", '{"type": 1}\n', '{"type": "message", "message": {"role": "assistant"}}\n'):
            with self.subTest(broken), self.assertRaises(lane.HarnessError):
                agent_pi.read_session(broken)


class RunTests(unittest.TestCase):
    """Whole runs. The stand-in for Harbor asks the stand-in server through the real gate, as an agent in a container would."""
    IDENTIFIED = dict(lane_tests.AccountingTests.IDENTIFIED, context_tokens_per_slot=65536, prompt_without_switch="same_as_off")
    whole_runs, generate, setUp = lane_tests.AccountingTests.whole_runs, lane_tests.AccountingTests.generate, lane_tests.AccountingTests.setUp

    @contextlib.contextmanager
    def world(self, plan="stream", system="Linux", qualified=True):
        """A stand-in model server, and each try's gate with what Harbor's process gets to know of it."""
        self.routes, real = [], agents._model_route
        with gate_tests.StandIn(plan) as server:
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

    def ask(self, known, key=None):
        """One request as the relay hands it over. Returns the status."""
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(10)
            client.connect(known["INFERGRADE_GATE_FOLDER"] + "/model.sock")
            client.sendall(gate_tests.GateTests.request(None, key=key or known["OPENAI_API_KEY"]))
            raw = b""
            with contextlib.suppress(ConnectionResetError):
                while True:
                    part = client.recv(65536)
                    if not part:
                        return int(raw.split()[1])
                    raw += part
        return int(raw.split()[1])

    def trial_into(self, job, asks=2, said=None, change=None, sessions=1, tested=0.0, **options):
        """Harbor's stand-in: the agent asks `asks` times, and `said` is the session file that Pi leaves. The tests begin
        `tested` seconds after that, by Harbor's clock."""
        for _ in range(asks):
            self.ask(self.routes[-1][1])
            self.generate(json.loads(json.dumps(self.request)), 7)
        lane_tests.AccountingTests.trial_into(self, job, turns=None, tokens=7 * asks, **options)
        folder = job / "trial-0/agent/pi/sessions"
        folder.mkdir(parents=True)
        for number in range(sessions):
            (folder / ("%d.jsonl" % number)).write_text(session("toolUse", "stop") if said is None else said)
        (job / "trial-0/agent/trajectory.json").write_text("{}")
        result = json.loads((job / "trial-0/result.json").read_text())
        if result.get("verifier") is not None or result.get("verifier_result"):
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
        self.assertEqual((protocol["agent"]["version_asked"], protocol["agent"]["version_seen"], protocol["agent"]["dependencies_pinned"]), ("1.10.0", None, False))
        self.assertEqual((protocol["sampler"]["set_by"], protocol["sampler"]["sent_by_the_agent"], protocol["sampler"]["seen_in_the_servers_log"]), ("server_default", [{}], True))
        self.assertEqual((protocol["turns"], protocol["network"]["replies_during_the_tests"], protocol["reasoning"]["obeyed_by_the_model"]), ({"limit": None, "taken": 2}, False, None))
        self.assertEqual((protocol["context"]["reply_limits_sent"], protocol["for_rankings"], protocol["model"]["name_the_agent_sees"]), ([512], False, "Example-9B"))

    def test_each_try_has_a_key_of_its_own(self):
        with self.world():
            self.go({**lane_tests.NOT_STARTED, "asks": 0}, {}, times=2)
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

    def test_a_deadline_is_graded_also_without_a_reply(self):
        for asks, said in ((1, session("toolUse")), (0, session())):
            with self.subTest(asks=asks), tempfile.TemporaryDirectory() as folder, self.world():
                self.work = Path(folder)
                _ran, (report,) = self.go({"rewards": {"reward": 0}, "error": "AgentTimeoutError", "asks": asks, "said": said})
                (row,) = report["trials"]
                self.assertEqual((row["status"], row["passed"], row["ending"], row["agent_out_of_time"]), ("graded", False, "out_of_time", True))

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

    def test_nothing_is_claimed_for_a_try_without_the_gates_numbers(self):
        gate = {"any_reply_passed_on": True, "last_reply_seconds_before_the_tests": 2.0}
        for rows, wanted in (([{"gate": gate}], False), ([{"gate": gate}, {}], None), ([{"gate": gate}, {"agent_started": False}], False), ([], None),
                             ([{"gate": {**gate, "last_reply_seconds_before_the_tests": -1.0}}, {}], True), ([{"gate": {"any_reply_passed_on": False, "last_reply_seconds_before_the_tests": None}}], False)):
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


if __name__ == "__main__":
    unittest.main()
