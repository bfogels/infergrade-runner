"""Card readings from recorded nvidia-smi output, then against a stand-in program. No card is involved.

Where the recorded text comes from (card ids replaced, columns that are not asked for left out):
- TWO_BUSY: raw snapshot of two cards that a vLLM server fills, driver unknown.
  github.com/word-ky/TTIE pull 180, research_log/T072M/gate_raw.txt. It has no temperature or power, so those say [N/A].
- RTX_4090: "verified live on the RTX 4090" with a desktop on it.
  github.com/noosxe/noctalia-plugin-gpu-usage DESIGN.md in its docs folder at 30677360.
- NO_MEMORY_PER_PROCESS: a container under WSL2, driver 610.59. github.com/NVIDIA/cuda-python issue 3468.
- NVML_FAILED: a container that lost its card, exit code 255. github.com/whatDiracIsCooking/nevpt2-gpu-demo issue 23.
- CARD_LOST: two RTX 4090, one fell off the bus. The same report says that nvidia-smi then hangs and cannot be killed.
  github.com/nvdriver/nvdriver issue 1842.
- No program on any card: empty, with exit code 1 from R595 on. github.com/hao-ai-lab/JetSpec issue 49.
What nvidia-smi prints in this table for a lost card is not recorded anywhere we found, so every form is tried.
"""
import contextlib
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from infergrade import card_readings as cards, endpoint_performance as perf, public_harness as lane
from test_managed_vllm import Host, vllm_request
from test_public_harness import make_request

TWO_BUSY = """0, GPU-aaaa, NVIDIA RTX A6000, 49140, 45045, 3495, 0, [N/A], [N/A]
1, GPU-bbbb, NVIDIA RTX A6000, 49140, 45043, 3497, 0, [N/A], [N/A]
"""
TWO_BUSY_PROGRAMS = "GPU-aaaa, 1337099, 44974\nGPU-bbbb, 1337100, 44974\n"
RTX_4090 = "0, GPU-aaaa, NVIDIA GeForce RTX 4090, 24564, 11880, 12200, 62, 49, 32.97\n"
NO_MEMORY_PER_PROCESS = "GPU-aaaa, 1120, [N/A]\n"
NVML_FAILED = "Failed to initialize NVML: Unknown Error\n"
CARD_LOST = "Unable to determine the device handle for GPU1: 0000:03:00.0: Unknown Error\n"
NAME = "NVIDIA GeForce RTX 4090"

# Sends the prompts like AIPerf and writes the three files Runner reads, with the same names and fields.
CLIENT = '''
import concurrent.futures, datetime, json, pathlib, sys, time, urllib.request
url, prompts, output, workers, fixed = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), int(sys.argv[4]), json.loads(sys.argv[5])
rows = [json.loads(line)["text"] for line in open(prompts)][:int(sys.argv[6])]
output.mkdir(parents=True)
def ask(number):
    payload = {**fixed, "stream": True, "messages": [{"role": "user", "content": rows[number]}]}
    start, wall, seen = time.perf_counter_ns(), time.time_ns(), []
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


class ReadingTests(unittest.TestCase):
    def test_recorded_cards(self):
        found = cards.read_cards(TWO_BUSY)
        self.assertEqual(found["GPU-aaaa"], cards.Card(0, "NVIDIA RTX A6000", 49140, 45045, 3495, (0.0, None, None)))
        self.assertEqual(cards.read_cards(RTX_4090)["GPU-aaaa"].activity, (62.0, 32.97, 49.0))

    def test_what_is_not_a_reading_is_left_out_and_never_zero(self):
        for text in ("", NVML_FAILED, CARD_LOST, "No devices were found\n", RTX_4090.replace("11880", "[N/A]"), RTX_4090.replace("24564, 11880, 12200", "[GPU is lost], [GPU is lost], [GPU is lost]"),
                     RTX_4090.replace("24564", "0"), RTX_4090.replace("12200", "24000"), RTX_4090.replace(", 32.97", "")):
            with self.subTest(text=text):
                self.assertEqual(cards.read_cards(text), {})
        self.assertEqual(cards.read_cards(RTX_4090.replace("62, 49, 32.97", "[N/A], [Not Supported], [Unknown Error]"))["GPU-aaaa"].activity, (None, None, None))
        self.assertEqual(cards.read_cards(RTX_4090.replace("62, 49, 32.97", "24564, nan, -1"))["GPU-aaaa"].activity, (None, None, None))
        self.assertEqual(list(cards.read_cards(CARD_LOST + RTX_4090)), ["GPU-aaaa"])

    def test_programs(self):
        self.assertEqual(cards.read_programs(TWO_BUSY_PROGRAMS), [("GPU-aaaa", "1337099", 44974), ("GPU-bbbb", "1337100", 44974)])
        self.assertEqual(cards.read_programs(NO_MEMORY_PER_PROCESS), [("GPU-aaaa", "1120", None)])
        self.assertEqual(cards.read_programs(""), [])  # nothing computes; that is not an error
        for text in (NVML_FAILED, CARD_LOST, TWO_BUSY_PROGRAMS + CARD_LOST):
            self.assertIsNone(cards.read_programs(text))

    def test_whose_memory_it_is(self):
        programs = cards.read_programs(TWO_BUSY_PROGRAMS + "GPU-aaaa, 7, 900\n")
        self.assertEqual(cards.share_of("GPU-aaaa", programs, {"1337099": True, "1337100": False, "7": True}), cards.Share(45874, True, False))
        self.assertEqual(cards.share_of("GPU-bbbb", programs, {"1337099": True, "1337100": False, "7": True}), cards.Share(0, False, True))
        self.assertEqual(cards.share_of("GPU-aaaa", programs, {"1337099": True, "1337100": False, "7": None}).why, "process_owner_unknown")
        self.assertEqual(cards.share_of("GPU-aaaa", cards.read_programs(NO_MEMORY_PER_PROCESS), {"1120": True}), cards.Share(None, True, False, "process_memory_not_reported"))
        self.assertEqual(cards.share_of("GPU-aaaa", cards.read_programs(NO_MEMORY_PER_PROCESS), {"1120": False}), cards.Share(0, False, True))
        self.assertEqual(cards.share_of("GPU-aaaa", None, {}).why, "process_list_unreadable")


def sample(at, used, ours, others=(0, 0), busy=90.0, gone=(), why=None):
    """One sample of two cards, taken in 0.1 s. `used`, `ours` and `others` are pairs in MiB."""
    found = {name: cards.Card(n, NAME, 24564, used[n], 24564 - 500 - used[n], (busy, 400.0 + at, 60.0)) for n, name in enumerate(("a", "b")) if n not in gone}
    return cards.Sample(at, at + 0.1, found, {name: cards.Share(None if why else ours[n], ours[n] > 0, others[n] > 0, why) for n, name in enumerate(("a", "b")) if n not in gone})


def run_of(*during, before=(300, 10), after=(310, 10), **options):
    """The report of a run with one sample before the server, these while it runs, and one after it."""
    first, last = sample(0, before, (0, 0)), sample(during[-1].began + 1, after, (0, 0))
    samples = [first, *during, last]
    marks = {"before": first, "loaded": during[0], "finished": during[-1], "stopped": last, **options.pop("marks", {})}
    entries = cards.summarize(samples, marks, options.pop("began", 0), options.pop("ended", last.ended), options.pop("followed", True), options.pop("on_cards", True))
    return {"source": "nvidia-smi", "state": "measured", "because": None, "every_seconds": 1.0, "samples": len(samples), "samples_without_answer": 0, "cards": entries}


class SummaryTests(unittest.TestCase):
    def test_changing_process_ids_cannot_change_the_card_report(self):
        # A live PID can also be a public value such as the 4090 in the card
        # name. Vary only the PIDs and compare the entire serialized report.
        def report(parent, child, neighbor):
            other = f"GPU-bbbb, {neighbor}, 8700\n"
            answers = {cards.CARDS: IDLE, cards.PROGRAMS: other,
                       cards.PROCESSES: f"{child} {parent}\n{neighbor} 1\n"}
            with mock.patch.object(cards, "time") as clock:
                clock.time_ns.return_value = 10**18
                clock.monotonic.return_value = 0
                watch = cards.Watch()
                with mock.patch.object(watch, "_ask", side_effect=answers.__getitem__), mock.patch.object(watch, "_thread"), watch:
                    watch.follow(lambda: [parent])
                    answers[cards.CARDS] = LOADED
                    answers[cards.PROGRAMS] = other + f"GPU-aaaa, {child}, 15000\n"
                    clock.monotonic.return_value = 1
                    watch.mark("loaded")
                    clock.monotonic.return_value = 2
                    watch.mark("finished")
                    answers[cards.CARDS], answers[cards.PROGRAMS] = IDLE, other
                    clock.monotonic.return_value = 3
                section = watch.report(on_cards=True)
            self.assertIsNone(cards.section_problem(section))
            first, second = section["cards"]
            self.assertEqual(first["ours_peak_mib"], 15000)
            self.assertEqual(second["not_attributable_because"], ["another_program_computing"])
            return json.dumps(section, sort_keys=True)

        self.assertEqual(report(310, 4090, 9010), report(1337098, 1337099, 1337100))

    def test_one_server_on_one_of_two_cards(self):
        section = run_of(sample(1, (15400, 10), (15000, 0)), sample(2, (15900, 10), (15500, 0)), sample(3, (15400, 10), (15000, 0)))
        first, second = section["cards"]
        self.assertIsNone(cards.section_problem(section))
        self.assertEqual({key: first[key] for key in cards._MEMORY}, {
            "used_before_load_mib": 300, "used_after_load_mib": 15400, "used_peak_mib": 15900, "used_after_stop_mib": 310, "lowest_free_mib": 8164,
            "ours_after_load_mib": 15000, "ours_peak_mib": 15500, "not_ours_peak_mib": 400})
        self.assertEqual((first["used_by_this_run"], second["used_by_this_run"], second["ours_peak_mib"]), (True, False, 0))
        self.assertEqual((first["busy_percent"], first["power_watts"]), ({"mean": 90.0, "peak": 90.0}, {"mean": 402.0, "peak": 402.0}))  # only while questions were open
        self.assertEqual((first["card"], second["card"], second["name"], second["lowest_free_mib"]), (0, 1, NAME, 24054))

    def test_memory_outside_the_compute_list_that_grows_is_not_called_ours_or_quiet(self):
        # A game starts beside the server: 9,300 MiB more in use, and no listed process holds it.
        section = run_of(sample(1, (10300, 10), (10000, 0)), sample(2, (19600, 10), (10000, 0)), sample(3, (19600, 10), (10000, 0)))
        first, second = section["cards"]
        self.assertEqual((first["memory_attributable"], first["activity_attributable"], first["not_attributable_because"], first["ours_peak_mib"]),
                         (True, False, ["unlisted_memory_grew"], 10000))
        self.assertTrue(second["activity_attributable"])
        self.assertIsNone(cards.section_problem(section))
        quiet = run_of(sample(1, (10300, 10), (10000, 0)), sample(2, (11200, 10), (10000, 0)))["cards"][0]  # the server's own contexts may add a little
        self.assertTrue(quiet["activity_attributable"])

    def test_a_server_that_frees_its_memory_at_the_end_is_not_a_stranger(self):
        # The total is read with the server still in memory, the list just after it has freed it.
        for after in (0, 2000):
            with self.subTest(after=after):
                section = run_of(sample(1, (14300, 10), (14000, 0)), sample(2, (14300, 10), (14000, 0)), sample(3, (14300, 10), (after, 0)))
                first = section["cards"][0]
                self.assertEqual((first["activity_attributable"], first["not_attributable_because"]), (True, []))
                self.assertIsNone(cards.section_problem(section))

    def test_without_a_reading_before_the_server_growth_is_unknown(self):
        first = run_of(sample(1, (14300, 10), (14000, 0)), sample(2, (14300, 10), (14000, 0)), marks={"before": None})["cards"][0]
        self.assertEqual((first["memory_attributable"], first["activity_attributable"], first["not_attributable_because"]), (True, False, ["no_reading_before_load"]))

    def test_our_memory_read_after_a_lower_total_does_not_break_our_own_report(self):
        # The last reading during the run: 9,300 in use, then the list shows the server at 14,000, because it grew in between.
        section = run_of(sample(1, (9300, 10), (9000, 0)), sample(2, (9300, 10), (14000, 0)))
        first = section["cards"][0]
        self.assertIsNone(cards.section_problem(section))
        self.assertEqual((first["ours_peak_mib"], first["used_peak_mib"]), (9300, 9300))

    def test_a_card_that_slows_down_as_it_warms_shows_by_the_minute(self):
        def at(second):
            return sample(second, (15400, 10), (15000, 0), busy=95.0 if second < 61 else 70.0)

        first = run_of(*(at(second) for second in range(1, 123)))["cards"][0]
        self.assertEqual([(minute["started_ns"], minute["busy_percent"], minute["temperature_c"]) for minute in first["by_minute"]], [(2 * 10**9, 94.6, 60.0), (62 * 10**9, 70.0, 60.0)])
        self.assertEqual(first["by_minute"][1]["power_watts"] - first["by_minute"][0]["power_watts"], 60.0)

    def test_another_program_on_one_card_is_told_apart_and_its_activity_is_not_ours(self):
        section = run_of(sample(1, (19400, 10), (15000, 0), (4000, 0)), sample(2, (21400, 10), (15000, 0), (6000, 0)), sample(3, (19400, 10), (15000, 0), (4000, 0)))
        first, second = section["cards"]
        self.assertEqual((first["ours_peak_mib"], first["not_ours_peak_mib"], first["lowest_free_mib"]), (15000, 6400, 2664))
        self.assertEqual((first["memory_attributable"], first["activity_attributable"], first["not_attributable_because"]), (True, False, ["another_program_computing"]))
        self.assertTrue(second["activity_attributable"])
        self.assertIsNone(cards.section_problem(section))

    def test_our_own_growth_is_not_called_someone_elses(self):
        # The total is read just before the process list: here the server grows, then shrinks, between the two.
        section = run_of(sample(1, (1300, 10), (9000, 0)), sample(2, (9300, 10), (15000, 0)), sample(3, (15300, 10), (2000, 0)), sample(4, (2300, 10), (2000, 0)))
        self.assertEqual(section["cards"][0]["not_ours_peak_mib"], 300)

    def test_what_was_there_before_or_after_the_server_is_not_its_peak(self):
        first = run_of(sample(1, (15400, 10), (15000, 0)), sample(2, (15400, 10), (15000, 0)), before=(20000, 10), after=(21000, 10))["cards"][0]
        self.assertEqual([first[key] for key in ("used_before_load_mib", "used_peak_mib", "lowest_free_mib", "not_ours_peak_mib", "used_after_stop_mib")], [20000, 15400, 8664, 400, 21000])

    def test_memory_that_cannot_be_told_apart_is_marked(self):
        steady = sample(1, (15400, 10), (15000, 0))
        for why, section in (("process_memory_not_reported", run_of(steady, sample(2, (15400, 10), (15000, 0), why="process_memory_not_reported"))),
                             ("process_owner_unknown", run_of(steady, sample(2, (15400, 10), (15000, 0), why="process_owner_unknown"))),
                             ("our_processes_not_listed", run_of(sample(1, (15400, 10), (0, 0)), sample(2, (15400, 10), (0, 0)))),
                             ("server_not_started_by_runner", run_of(sample(1, (15400, 10), (0, 0), (15000, 0)), followed=False))):
            with self.subTest(why=why):
                card = section["cards"][0]
                self.assertEqual((card["memory_attributable"], card["activity_attributable"], card["not_attributable_because"]), (False, False, [why]))
                self.assertEqual((card["ours_after_load_mib"], card["ours_peak_mib"], card["not_ours_peak_mib"], card["used_peak_mib"]), (None, None, None, 15400))
                self.assertIsNone(cards.section_problem(section))
        self.assertEqual(run_of(sample(1, (15400, 10), (0, 0)), on_cards=False)["cards"][0]["ours_peak_mib"], 0)  # a server on the CPU is rightly absent

    def test_a_card_that_disappears_keeps_its_gap(self):
        on_both = ((12000, 12000), (11700, 11700))
        section = run_of(sample(1, *on_both), *(sample(at, *on_both, gone=(1,)) for at in range(2, 40)))
        first, second = section["cards"]
        self.assertEqual((first["samples"], second["samples"], first["largest_gap_seconds"]), (41, 3, 1.1))
        self.assertEqual(second["largest_gap_seconds"], 39.1)
        never_back = [sample(0, (300, 10), (0, 0)), sample(1, *on_both), sample(2, *on_both, gone=(1,))]
        second = cards.summarize(never_back, {"before": never_back[0], "loaded": never_back[1], "finished": never_back[1], "stopped": None}, 0, 30, True, True)[1]
        self.assertEqual((second["largest_gap_seconds"], second["used_after_stop_mib"], second["busy_percent"]), (29.0, None, None))

    def test_gaps_count_from_before_the_server_to_after_it(self):
        self.assertEqual(cards.largest_gap([], 0, 60), 60)
        self.assertEqual(cards.largest_gap([sample(1, (1, 1), (0, 0)), sample(2, (1, 1), (0, 0)), sample(9, (1, 1), (0, 0))], 0, 10), 7.1)
        self.assertEqual(cards.largest_gap([sample(20, (1, 1), (0, 0))], 0, 21), 20.1)
        late = run_of(sample(1, (15400, 10), (15000, 0)), sample(14, (15400, 10), (15000, 0)))
        self.assertEqual(late["cards"][0]["largest_gap_seconds"], 13.1)

    def test_a_reading_that_was_missed_at_a_mark_stays_null(self):
        first = run_of(sample(1, (15400, 10), (15000, 0)), sample(2, (15400, 10), (15000, 0)), marks={"loaded": None, "before": None})["cards"][0]
        self.assertEqual((first["used_before_load_mib"], first["used_after_load_mib"], first["ours_after_load_mib"], first["busy_percent"]), (None,) * 4)

    def test_an_altered_section_is_refused(self):
        good = run_of(sample(1, (15400, 10), (15000, 0)), sample(2, (15400, 10), (15000, 0)), sample(3, (15400, 10), (15000, 0)))
        self.assertIsNone(cards.section_problem(good))
        nothing = {**good, "state": "not_measured", "because": "nvidia_smi_missing", "samples": 0, "cards": []}
        self.assertIsNone(cards.section_problem(nothing))
        for section in (None, {}, {**good, "uuid": "GPU-aaaa"}, {**good, "source": "nvml"}, {**good, "because": "nvidia_smi_missing"}, {**good, "cards": []}, {**nothing, "because": None},
                        {**nothing, "samples": 3}, {**good, "state": "simulated"}, {**good, "cards": good["cards"] + good["cards"][:1]}):
            self.assertIsNotNone(cards.section_problem(section))
        for change in ({"uuid": "GPU-aaaa"}, {"used_peak_mib": 15399}, {"ours_peak_mib": 14999}, {"ours_peak_mib": None}, {"lowest_free_mib": 20000}, {"memory_attributable": False},
                       {"not_attributable_because": ["no reason"]}, {"not_attributable_because": ["another_program_computing"]}, {"busy_percent": {"mean": 99.0, "peak": 12.0}}, {"used_peak_mib": "15400"},
                       {"largest_gap_seconds": 0}, {"used_by_this_run": False}, {"used_by_this_run": None}, {"used_by_this_run": "yes"}, {"by_minute": [{"started_ns": 1}]},
                       {"by_minute": [{**good["cards"][0]["by_minute"][0], "power_watts": 4000.0}]}, {"by_minute": 2 * good["cards"][0]["by_minute"]}, {"busy_percent": {"mean": 101.0, "peak": 101.0}},
                       {"ours_peak_mib": 15401}, {"largest_gap_seconds": float("inf")}, {"used_after_stop_mib": 30000}, {"memory_total_mib": "24564"}, {"by_minute": None},
                       {"busy_percent": {"mean": "90", "peak": 90.0}}, {"busy_percent": {"mean": float("nan"), "peak": 90.0}}, {"by_minute": [{**good["cards"][0]["by_minute"][0], "samples": 0}]},
                       {"not_attributable_because": ["card_not_readable"]}):
            with self.subTest(change=change):
                self.assertIsNotNone(cards.section_problem({**good, "cards": [{**good["cards"][0], **change}, good["cards"][1]]}))


# Like nvidia-smi: two cards. A world file says what to show, and {server} stands for the process to be found below the watched one.
STAND_IN = '''#!%s
import json, pathlib, sys, time
here = pathlib.Path(sys.argv[0]).resolve().parent
world = json.loads((here / "world.json").read_text())
with (here / "calls").open("a") as calls:
    calls.write(sys.argv[1] + "\\n")
time.sleep(world.get("sleep", 0))
print(world["cards" if sys.argv[1].startswith("--query-gpu=") else "programs"], end="")
sys.exit(world.get("exit", 0))
'''
IDLE = "0, GPU-aaaa, NVIDIA GeForce RTX 4090, 24564, 310, 23800, 0, 35, 23.21\n1, GPU-bbbb, NVIDIA GeForce RTX 4090, 24564, 9010, 15100, 40, 50, 200.00\n"
LOADED = IDLE.replace("310, 23800, 0, 35, 23.21", "15310, 8800, 97, 66, 410.50")


@unittest.skipIf(os.name == "nt", "processes as on Linux and macOS")
class WatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        program = self.work / "nvidia-smi"
        program.write_text(STAND_IN % sys.executable)
        program.chmod(0o755)
        for patch in (mock.patch.dict(os.environ, PATH="%s:%s" % (self.work, os.environ["PATH"])), mock.patch.object(cards, "ANSWER_SECONDS", 2.0)):
            patch.start()
            self.addCleanup(patch.stop)

    def show(self, **world):
        (self.work / "next.json").write_text(json.dumps({"cards": IDLE, "programs": "", **world}))
        os.replace(self.work / "next.json", self.work / "world.json")

    def start(self, *command):
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # it reads nothing, so it stays until it is killed
        self.addCleanup(process.wait)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.stdin.close)
        self.addCleanup(process.kill)
        return process

    def test_the_servers_own_child_is_found_and_the_neighbor_is_not(self):
        neighbor = self.start("sleep", "60")
        others = "GPU-bbbb, %d, 8700\n" % neighbor.pid
        self.show(programs=others)
        with cards.Watch(every=0.05) as watch:
            parent = self.start(sys.executable, "-c", "import subprocess,sys; p=subprocess.Popen(['sleep','60']); print(p.pid, flush=True); sys.stdin.read()")
            child = int(parent.stdout.readline())
            self.addCleanup(os.kill, child, 9)
            watch.follow(lambda: [parent.pid])
            self.show(cards=LOADED, programs=others + "GPU-aaaa, %d, 15000\n" % child, exit=0)
            watch.mark("loaded")
            time.sleep(0.5)
            watch.mark("finished")
            self.show(programs=others)
        section = watch.report(on_cards=True)
        self.assertIsNone(cards.section_problem(section))
        first, second = section["cards"]
        self.assertEqual((first["used_before_load_mib"], first["used_after_load_mib"], first["ours_peak_mib"], first["used_after_stop_mib"], first["activity_attributable"]), (310, 15310, 15000, 310, True))
        self.assertEqual((second["used_by_this_run"], second["ours_peak_mib"], second["not_ours_peak_mib"], second["not_attributable_because"]), (False, 0, 9010, ["another_program_computing"]))
        self.assertEqual(first["power_watts"], {"mean": 410.5, "peak": 410.5})
        text = json.dumps(section)
        for private in ("GPU-", str(self.work)):
            self.assertNotIn(private, text)
        self.assertEqual(set((self.work / "calls").read_text().split("\n")) - {""}, {cards.CARDS[1], cards.PROGRAMS[1]})

    def test_a_process_nobody_knows_is_not_guessed(self):
        self.show(programs="GPU-aaaa, 999999999, 15000\n")
        with cards.Watch(every=60) as watch:
            pass  # it was there before the server, so it is someone else's
        self.assertEqual(watch.report(True)["cards"][0]["not_attributable_because"], ["server_not_started_by_runner"])
        self.show()
        with cards.Watch(every=60) as watch:
            watch.follow(lambda: [os.getpid()])
            self.show(cards=LOADED, programs="GPU-aaaa, 999999999, 15000\n")
            watch.mark("loaded")
        self.assertEqual(watch.report(True)["cards"][0]["not_attributable_because"], ["process_owner_unknown", "our_processes_not_listed"])

    def test_without_a_usable_nvidia_smi_nothing_is_measured(self):
        for world, because in (({"cards": NVML_FAILED, "programs": NVML_FAILED, "exit": 255}, "no_card_listed"), ({"cards": "No devices were found\n", "exit": 6}, "no_card_listed"),
                               ({"sleep": 30}, "nvidia_smi_did_not_answer"), (None, "nvidia_smi_missing")):
            with self.subTest(because=because, world=world), mock.patch.object(cards, "ANSWER_SECONDS", 0.5):
                if world:
                    self.show(**world)
                else:
                    (self.work / "nvidia-smi").unlink()
                    os.environ["PATH"] = str(self.work)
                started = time.monotonic()
                with cards.Watch(every=0.05) as watch:
                    watch.follow(lambda: [os.getpid()])
                    watch.mark("loaded")
                self.assertLess(time.monotonic() - started, 8)
                section = watch.report(on_cards=True)
                self.assertEqual((section["state"], section["because"], section["samples"], section["cards"]), ("not_measured", because, 0, []))
                self.assertIsNone(cards.section_problem(section))

    def test_a_hang_in_the_middle_is_a_gap(self):
        self.show()
        with mock.patch.object(cards, "ANSWER_SECONDS", 1.0), cards.Watch(every=0.05) as watch:
            watch.follow(lambda: [os.getpid()])
            time.sleep(0.3)
            self.show(sleep=30)
            time.sleep(1.5)
            self.show()
            time.sleep(0.5)
        section = watch.report(on_cards=False)
        self.assertGreater(section["samples_without_answer"], 0)
        self.assertGreater(section["cards"][0]["largest_gap_seconds"], 1.0)
        self.assertLess(section["cards"][0]["largest_gap_seconds"], 4.0)

    def test_one_that_cannot_be_killed_holds_nothing_up_and_gets_no_company(self):
        stuck = mock.Mock(**{"communicate.side_effect": subprocess.TimeoutExpired("nvidia-smi", 1), "poll.return_value": None})
        with mock.patch.object(cards.subprocess, "Popen", return_value=stuck) as started:
            with cards.Watch(every=0.01) as watch:
                watch.mark("loaded")
                time.sleep(0.1)
            self.assertEqual(started.call_count, 1)
        self.assertEqual(watch.report(True)["because"], "nvidia_smi_did_not_answer")

    def test_a_card_lost_from_the_start_stays_in_the_section(self):
        lost = IDLE.splitlines()[0] + "\n1, GPU-bbbb, NVIDIA GeForce RTX 4090, [GPU is lost], [GPU is lost], [GPU is lost], [GPU is lost], [GPU is lost], [GPU is lost]\n"
        for shown, name in ((lost, NAME), (IDLE.splitlines()[0] + "\n" + CARD_LOST, None)):
            with self.subTest(name=name):
                self.show(cards=shown)
                with cards.Watch(every=0.05) as watch:
                    time.sleep(0.2)
                section = watch.report(on_cards=False)
                self.assertEqual((section["state"], [card["card"] for card in section["cards"]]), ("measured", [0, 1]))
                second = section["cards"][1]
                self.assertEqual((second["name"], second["samples"], second["used_peak_mib"], second["not_attributable_because"]), (name, 0, None, ["card_not_readable"]))
                self.assertIsNone(cards.section_problem(section))
        self.show(cards=CARD_LOST)
        with cards.Watch(every=0.05) as watch:
            pass
        section = watch.report(on_cards=False)
        self.assertEqual((section["state"], section["because"], section["cards"][0]["card"]), ("not_measured", "no_card_listed", 1))
        self.assertIsNone(cards.section_problem(section))

    def test_a_passing_error_is_one_missed_sample_and_only_a_missing_program_is_missing(self):
        self.show()
        real = subprocess.Popen
        calls = []

        def start(*args, **kwargs):
            calls.append(args[0][0])
            if len(calls) == 1:
                raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
            return real(*args, **kwargs)

        with mock.patch.object(cards.subprocess, "Popen", side_effect=start), cards.Watch(every=0.05) as watch:
            time.sleep(0.3)
        section = watch.report(on_cards=False)
        self.assertEqual((section["state"], section["samples_without_answer"]), ("measured", 1))
        self.assertGreater(section["samples"], 1)
        for error in (PermissionError(errno.EACCES, "denied"), OSError(errno.ENOEXEC, "Exec format error")):
            with self.subTest(error=error), mock.patch.object(cards.subprocess, "Popen", side_effect=error), cards.Watch(every=0.05) as watch:
                pass
            self.assertEqual(watch.report(False)["because"], "nvidia_smi_missing")

    def test_a_process_number_given_to_a_stranger_is_not_ours(self):
        watch, table = cards.Watch(), {"11": "10", "12": "1"}
        watch.follow(lambda: ["10"])
        with mock.patch.object(watch, "_parents", side_effect=lambda: dict(table)):
            self.assertEqual(watch._owners({"11", "12"}, {}), {"11": True, "12": False})
            table["11"] = "1"  # the server's process ended and its number now belongs to someone else
            self.assertEqual(watch._owners({"11", "12"}, {}), {"11": None, "12": False})
            self.assertEqual(cards.share_of("GPU-aaaa", [("GPU-aaaa", "11", 20000)], watch._owners({"11"}, {})).why, "process_owner_unknown")
            del table["12"]
            self.assertIsNone(watch._owners({"12"}, {})["12"])  # not found at all

    def test_an_error_in_the_run_is_passed_on_at_once(self):
        self.show()
        with self.assertRaises(KeyError), cards.Watch(every=0.05):
            raise KeyError


# Lists the stand-in model server, found by its path, on card 0.
WITH_SERVER = """#!%s
import subprocess, sys
listing = subprocess.run(["ps", "-axo", "pid=,args="], capture_output=True, text=True).stdout
server = [line.split()[0] for line in listing.splitlines() if %r in line and "-I -c" not in line]
if sys.argv[1] == "--query-gpu=name,driver_version":
    print("NVIDIA GeForce RTX 4090, 595.71.05\\n" * 2, end="")
elif sys.argv[1].startswith("--query-gpu="):
    used = 15310 if server else 310
    print("0, GPU-aaaa, NVIDIA GeForce RTX 4090, 24564, %%d, %%d, 97, 66, 410.50" %% (used, 24110 - used))
    print("1, GPU-bbbb, NVIDIA GeForce RTX 4090, 24564, 10, 24100, 0, 35, 20.00")
else:
    print("".join("GPU-aaaa, %%s, 15000\\n" %% process for process in server), end="")
"""


@unittest.skipIf(os.name == "nt", "processes as on Linux and macOS")
class RunTests(Host):
    """Whole speed runs, for both kinds of server that Runner starts. Only the load generator, the server and nvidia-smi are stand-ins."""

    def run_perf(self, request):
        def client(_home, asked, root, prompts, output, concurrency):
            fixed = {"model": perf.model_name(asked), **perf.request_body(asked)}
            return [sys.executable, "-I", "-c", CLIENT, root, str(prompts), str(output), str(concurrency), json.dumps(fixed), str(asked["load"]["requests_per_level"])]

        with contextlib.ExitStack() as stack:
            for target, name, value in ((perf, "client_command", {"side_effect": client}), (lane, "verify_prepared", {"return_value": {}}), (lane, "readiness_problem", {"return_value": None}),
                                        (lane, "read_rows", {"return_value": [{"prompt": "ask %d" % n} for n in range(30)]}), (lane, "competing_benchmark", {"return_value": False})):
                stack.enter_context(mock.patch.object(target, name, **value))
            report = perf.run({**request, "workload": "short-chat-30-v1", "load": {"concurrency": [1], "requests_per_level": 2}}, self.work / "out", self.work / "cache")
        self.assertEqual((report["state"], report["stopped_by"]), ("complete", None))
        self.assertIsNone(cards.section_problem(report["card_readings"]))
        text = (self.work / "out/report.json").read_text()
        for private in (str(self.work), "GPU-aaaa"):
            self.assertNotIn(private, text)
        return report["card_readings"]

    def llama_request(self, **server):
        made = make_request(self.work)
        return {"request_version": perf.REQUEST_VERSION, "model": made["model"], "server": {**made["server"], **server}, "reply": {"max_tokens": 64, "thinking": False},
                "first_answer_target_ms": 2000, "limits": {"wall_seconds": 60, "request_timeout_seconds": 20}}

    def test_llama_cpp(self):
        request = self.llama_request()
        (self.work / "bin" / "nvidia-smi").unlink()
        (self.work / "bin" / "nvidia-smi").write_text(WITH_SERVER % (sys.executable, request["server"]["binary"]))
        (self.work / "bin" / "nvidia-smi").chmod(0o755)
        first, second = self.run_perf(request)["cards"]
        self.assertEqual([first[key] for key in ("used_before_load_mib", "used_after_load_mib", "used_after_stop_mib", "ours_peak_mib", "not_ours_peak_mib", "memory_attributable")], [310, 15310, 310, 15000, 310, True])
        self.assertEqual((second["used_by_this_run"], second["ours_peak_mib"]), (False, 0))

    def test_vllm(self):
        request = vllm_request(self.work / "model")
        first, second = self.run_perf({**request, "server": {**request["server"], "prefix_caching": False}})["cards"]
        self.assertEqual([first[key] for key in ("used_before_load_mib", "used_after_load_mib", "used_after_stop_mib", "ours_peak_mib", "not_ours_peak_mib", "memory_attributable")], [300, 22100, 300, 21800, 300, True])
        self.assertEqual((second["used_by_this_run"], second["ours_peak_mib"]), (False, 0))

    def test_without_nvidia_smi(self):
        (self.work / "bin" / "nvidia-smi").unlink()
        section = self.run_perf(self.llama_request())
        self.assertEqual((section["state"], section["because"], section["cards"]), ("not_measured", "nvidia_smi_missing", []))


if __name__ == "__main__":
    unittest.main()
