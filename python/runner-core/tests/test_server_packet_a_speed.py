"""Packet A's command, with speed reports that endpoint_performance really wrote.

test_server_packet_a builds its reports from the packet's own list of fields, so it cannot show
that the two have drifted apart. Here only the model server and the load generator are stand-ins.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from test_public_harness import make_request
from test_server_packet_a import COMMIT, lane, packet, panel_regrade, panel_result, perf, stage_clock

# Sends the prompts like AIPerf and writes the three files Runner reads, with the same names and fields. The first requests of a level are sent only once
# all that it asks at one time have begun: these replies are so short that on a busy machine one could end before the last thread had started.
CLIENT = '''
import concurrent.futures, datetime, json, pathlib, sys, threading, time, urllib.request
url, prompts, output, workers, fixed = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), int(sys.argv[4]), json.loads(sys.argv[5])
rows = [json.loads(line)["text"] for line in open(prompts)][:int(sys.argv[6])]
output.mkdir(parents=True)
at_once = min(workers, len(rows))
all_begun = threading.Barrier(at_once, timeout=60)
def ask(number):
    payload = {**fixed, "stream": True, "messages": [{"role": "user", "content": rows[number]}]}
    start, wall, seen = time.perf_counter_ns(), time.time_ns(), []
    if number < at_once:
        all_begun.wait()
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})) as reply:
        for line in reply:
            if line.startswith(b"data: "):
                seen.append({"perf_ns": time.perf_counter_ns(), "packets": [{"value": line[6:].decode().strip()}]})
    first = next(one["perf_ns"] for one in seen if '"content": "Blue' in one["packets"][0]["value"])
    meta = {"session_num": number, "x_request_id": str(number), "benchmark_phase": "profiling", "request_start_ns": wall, "request_end_ns": wall + seen[-1]["perf_ns"] - start}
    took = lambda end: {"value": (end - start) / 1e6}
    return ({"metadata": meta, "metrics": {"time_to_first_output_token": took(first), "time_to_first_token": took(first), "request_latency": took(seen[-1]["perf_ns"])}},
            {"metadata": meta, "start_perf_ns": start, "status": 200, "payload": payload, "responses": seen})
began = datetime.datetime.now()
with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    done = list(pool.map(ask, range(len(rows))))
for name, place in (("profile_export.jsonl", 0), ("profile_export_raw.jsonl", 1)):
    (output / name).write_text("".join(json.dumps(one[place]) + "\\n" for one in done))
(output / "profile_export_aiperf.json").write_text(json.dumps({"start_time": began.isoformat(), "end_time": datetime.datetime.now().isoformat()}))
'''


@unittest.skipIf(os.name == "nt", "Linux packet, tested on POSIX")
class RealReportTests(unittest.TestCase):
    def test_the_packet_accepts_what_the_speed_run_writes(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as said:
            work, out = Path(temporary), Path(temporary) / "packet"
            made = make_request(work, build="b13368-7b923e60")
            found = {"server": made["server"]["binary"], "server_sha256": made["server"]["binary_sha256"], "model": made["model"]["path"]}

            def client(_home, request, root, prompts, output, concurrency):
                fixed = {"model": perf.model_name(request), **perf.request_body(request)}
                return [sys.executable, "-I", "-c", CLIENT, root, str(prompts), str(output), str(concurrency), json.dumps(fixed), str(request["load"]["requests_per_level"])]

            clock = stack.enter_context(mock.patch.object(packet, "time", stage_clock()))

            def panel(output, *_args):  # not a speed run; its own report has its own test
                result = panel_result("cpu")
                clock.extra += result["report"]["attempts"][-1]["wall_seconds"]
                result["report"]["identity"]["server"]["binary_sha256"] = found["server_sha256"]
                result["report"]["identity_sha256"] = lane._digest(result["report"]["identity"])
                result["regrade"] = panel_regrade(result["report"])
                (output / "panel").mkdir()
                for name, part in (("report.json", "report"), ("rescore.json", "regrade")):
                    (output / "panel" / name).write_text(json.dumps(result[part]))
                return result

            ready = {"lock_sha256": lane.load_pins()["harnesses"]["aiperf"]["lock_sha256"]}
            for patch in (mock.patch.dict(os.environ, INFERGRADE_HARNESS_CACHE_DIR=str(work / "cache")), mock.patch.dict(packet.MODEL, sha256=made["model"]["sha256"]),
                          mock.patch.object(packet, "command_output", side_effect=lambda *command: COMMIT if "rev-parse" in command else ""),
                          mock.patch.object(packet, "inventory", return_value={"accelerator": "cpu", "gpus": []}), mock.patch.object(packet, "inventory_problem", return_value=None),
                          mock.patch.object(packet, "disk_problem", return_value=None), mock.patch.object(packet, "assets", return_value=found), mock.patch.object(packet, "panel", side_effect=panel),
                          mock.patch.object(perf, "client_command", side_effect=client), mock.patch.object(lane, "verify_prepared", return_value=ready),
                          mock.patch.object(lane, "read_rows", return_value=[{"prompt": "ask %d" % n} for n in range(30)]), mock.patch.object(lane, "readiness_problem", return_value=None),
                          mock.patch.object(lane, "competing_benchmark", return_value=False), mock.patch.object(perf.agent_tasks.platform, "system", return_value="Linux")):
                stack.enter_context(patch)
            code = packet.main(["run", "--rehearse-cpu", "--output", str(out)])
            self.assertEqual(code, 0, said.getvalue())
            self.assertEqual(packet.main(["verify", str(out / "packet-a.tar.gz"), "--commit", COMMIT]), 0)
            for stage in ("gpu0", "gpu1", "split", "speed"):
                report = json.loads((out / stage / "report.json").read_text())
                self.assertEqual((set(report), report["engine"], set(report["hardware"])), (packet.SPEED_FIELDS, "llama.cpp", packet.HARDWARE_FIELDS))


if __name__ == "__main__":
    unittest.main()
