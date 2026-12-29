"""Readiness checkpoints for the experimental speed bench (macOS kernel memory pressure).

Fake runtime, fake children and injected machine-state samples only: no model, no runtime, no host command.
Pressure is checked before hashing, after hashing, and immediately before every model-bearing child.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_speed_bench as t  # noqa: E402

sb = t.sb


def state(level=1, free=70, swap=1000.0, **extra):
    s = {"load_average_1m": 1.0, "memory_free_percent": free, "swap_used_mib": swap, "power_source": "ac",
         "memory_pressure_level": level}
    s.update(extra)
    return s


def legacy_state():
    return t.fake_state()  # no pressure field: the shape every existing test and non-macOS host produces


class Sequence:
    """Return the given samples in order, then repeat the last one."""

    def __init__(self, *samples):
        self.samples, self.calls = list(samples), 0

    def __call__(self):
        sample = self.samples[min(self.calls, len(self.samples) - 1)]
        self.calls += 1
        return copy.deepcopy(sample)


class Machine:
    """A pressure level that changes when a given child (or the hash) finishes; records the event order."""

    def __init__(self, runner, rise_after=None, to=2, alloc_fail_first_probe=False):
        self.runner, self.rise_after, self.to, self.level = runner, rise_after, to, 1
        self.alloc_fail_first_probe, self.events = alloc_fail_first_probe, []

    def state(self):
        self.events.append("state%d" % self.level)
        return state(level=self.level)

    def child(self, command, label, **kwargs):
        self.events.append(label)
        result = self.runner(command, label, **kwargs)
        if self.alloc_fail_first_probe and label.startswith("probe-r1") and len(self.runner.calls) == 2:
            result = t.alloc_failure()
        if self.rise_after and label.startswith(self.rise_after):
            self.level = self.to
        return result

    def children(self):
        return [e for e in self.events if not e.startswith(("state", "hash"))]


VOLATILE = {"measured_at", "wall_clock_s", "stage_seconds", "machine_state", "readiness"}


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = os.path.join(self.tmp.name, "synthetic-model.Q4_K_M.gguf")
        t.write_synthetic_gguf(self.model)

    def bench(self, states, repeat=1, runner=None, child=None):
        runner = runner or t.default_runner()
        record = sb.run_bench(t.smoke_options(self.model, repeat=repeat), runner_factory=lambda path: child or runner,
                              runtime_resolver=lambda opts: t.fake_runtime(), hardware_capture=t.fake_hardware,
                              state_capture=states)
        return record, runner

    def dynamic(self, repeat=2, hash_rise=False, **machine):
        machine = Machine(t.default_runner(), **machine)
        real_hash = sb.sha256_file

        def hashing(*args, **kwargs):
            machine.events.append("hash")
            if hash_rise:
                machine.level = 2
            return real_hash(*args, **kwargs)
        with mock.patch.object(sb, "sha256_file", hashing):
            try:
                record, _ = self.bench(machine.state, repeat=repeat, child=machine.child)
                return machine, record, None
            except sb.BenchDeferred as exc:
                return machine, None, exc

    def labels(self, runner):
        return [call["label"] for call in runner.calls]

    # Healthy and unchanged results ----------------------------------------------------------------------------
    def test_healthy_gates_every_model_launch_and_results_unchanged(self):
        healthy, runner = self.bench(Sequence(state(free=72), state(free=70), state(free=69)), repeat=2)
        legacy, legacy_runner = self.bench(legacy_state, repeat=2)
        checkpoints = healthy["readiness"]["checkpoints"]
        self.assertEqual([(c["stage"], c.get("run"), c.get("n_gpu_layers")) for c in checkpoints], [
            ("before_hashing", None, None), ("before_model_load", None, None),
            ("before_load_probe", 1, 999), ("before_measurement", 1, 999),
            ("before_load_probe", 2, 999), ("before_measurement", 2, 999)])
        self.assertEqual({c["pressure"] for c in checkpoints}, {"normal"})
        self.assertEqual(checkpoints[1]["free_percent_change"], -2)
        self.assertNotIn("free_percent_change", checkpoints[0])

        def strip(record):
            return {k: v for k, v in record.items() if k not in VOLATILE}

        self.assertEqual(strip(healthy), strip(legacy))  # every measured field is identical
        self.assertEqual(self.labels(runner), self.labels(legacy_runner))  # same children, same order
        self.assertEqual(healthy["machine_state"]["start"]["memory_pressure_level"], 1)
        self.assertEqual({c["pressure"] for c in legacy["readiness"]["checkpoints"]}, {"not_monitored"})
        self.assertEqual(legacy["machine_state"]["start"], legacy_state())  # legacy machine_state shape preserved

    def test_no_gate_on_swap_size_or_free_percentage_alone(self):
        record, runner = self.bench(Sequence(state(level=1, free=21, swap=15142.0)), repeat=2)
        self.assertEqual(record["status"], "complete")
        self.assertEqual({c["pressure"] for c in record["readiness"]["checkpoints"]}, {"normal"})
        self.assertTrue(any(c["label"].startswith("measure-r2") for c in runner.calls))

    # Deferral at the fixed checkpoints: nothing launched ------------------------------------------------------------
    def test_elevated_before_hashing_defers_without_hashing_or_any_child(self):
        runner = t.default_runner()
        with mock.patch.object(sb, "sha256_file", side_effect=AssertionError("hashed despite deferral")), \
                self.assertRaises(sb.BenchDeferred) as ctx:
            self.bench(Sequence(state(level=2)), runner=runner)
        self.assertEqual(runner.calls, [])
        self.assertEqual(ctx.exception.stage, "before_hashing")
        self.assertIn("before hashing the model file: macOS reports warning memory pressure", str(ctx.exception))
        self.assertIn("Nothing more was launched. No result was recorded", str(ctx.exception))

    def test_rise_during_hashing_defers_before_any_child(self):
        machine, _, exc = self.dynamic(hash_rise=True)
        self.assertEqual(machine.events, ["state1", "hash", "state2"])
        self.assertEqual(machine.children(), [])  # not even the version child
        self.assertEqual(exc.stage, "before_model_load")
        self.assertIn("after hashing, before loading the model", str(exc))

    def test_deterioration_records_free_and_swap_changes(self):
        with self.assertRaises(sb.BenchDeferred) as ctx:
            self.bench(Sequence(state(level=1, free=64, swap=1000.0), state(level=4, free=51, swap=1343.0)))
        after = ctx.exception.checkpoints[-1]
        self.assertEqual((after["pressure"], after["level"]), ("elevated", "critical"))
        self.assertEqual((after["free_percent_change"], after["swap_used_change_mib"]), (-13, 343.0))

    # Per-launch gates (the cases that R1 missed) ----------------------------------------------------------------
    def test_rise_during_version_defers_before_the_first_probe(self):
        machine, _, exc = self.dynamic(rise_after="version")
        self.assertEqual(machine.children(), ["version"])
        self.assertEqual((exc.stage, exc.checkpoints[-1]["run"], exc.checkpoints[-1]["n_gpu_layers"]),
                         ("before_load_probe", 1, 999))
        self.assertIn("before the run 1 load probe (all GPU layers)", str(exc))
        self.assertIn("Nothing more was launched. No result was recorded", str(exc))

    def test_rise_during_probe_defers_before_its_measurement(self):
        machine, _, exc = self.dynamic(rise_after="probe-r1", to=4)
        self.assertEqual(machine.children(), ["version", "probe-r1-ngl999"])
        self.assertEqual(exc.stage, "before_measurement")
        self.assertIn("Nothing more was launched. No result was recorded", str(exc))
        self.assertIn("before the run 1 measurement: macOS reports critical memory pressure", str(exc))

    def test_rise_after_allocation_failure_defers_before_the_fallback_probe(self):
        machine, _, exc = self.dynamic(rise_after="probe-r1", to=4, alloc_fail_first_probe=True)
        self.assertEqual(machine.children(), ["version", "probe-r1-ngl999"])
        self.assertEqual((exc.stage, exc.checkpoints[-1]["n_gpu_layers"]), ("before_load_probe", 22))
        self.assertIn("before the run 1 load probe (22 GPU layers)", str(exc))

    def test_healthy_fallback_gates_the_fallback_probe_too(self):
        machine, record, exc = self.dynamic(alloc_fail_first_probe=True)
        self.assertIsNone(exc)
        gates = [(c["stage"], c["run"], c["n_gpu_layers"]) for c in record["readiness"]["checkpoints"][2:]]
        self.assertEqual(gates[:3], [("before_load_probe", 1, 999), ("before_load_probe", 1, 22),
                                     ("before_measurement", 1, 22)])

    def test_rise_during_measurement_defers_before_the_next_repeat(self):
        machine, _, exc = self.dynamic(rise_after="measure-r1")
        self.assertEqual(machine.children(), ["version", "probe-r1-ngl999", "measure-r1-ngl999"])
        self.assertEqual((exc.stage, exc.checkpoints[-1]["run"]), ("before_load_probe", 2))
        self.assertIn("the 1 completed run was not reported", str(exc))

    def test_final_single_repeat_is_gated(self):
        machine, _, exc = self.dynamic(repeat=1, rise_after="probe-r1")
        self.assertEqual(machine.children(), ["version", "probe-r1-ngl999"])
        self.assertEqual(exc.stage, "before_measurement")
        self.assertIn("Nothing more was launched. No result was recorded", str(exc))
        machine, record, exc = self.dynamic(repeat=1, rise_after="measure-r1")
        self.assertIsNone(exc)  # nothing left to launch: the measured run is reported, no mid-child cancellation
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["readiness"]["checkpoints"][-1]["stage"], "before_measurement")

    def test_deferred_launch_is_never_announced(self):
        progress = []
        machine = Machine(t.default_runner(), rise_after="version")
        with self.assertRaises(sb.BenchDeferred):
            sb.run_bench(t.smoke_options(self.model), runner_factory=lambda path: machine.child,
                         runtime_resolver=lambda opts: t.fake_runtime(), hardware_capture=t.fake_hardware,
                         state_capture=machine.state, progress=progress.append)
        self.assertFalse(any(message.startswith("Run 1: load probe") for message in progress))

    def test_later_repeats_report_completed_run_count(self):
        machine, _, exc = self.dynamic(repeat=3, rise_after="measure-r2")
        self.assertIn("the 2 completed runs were not reported", str(exc))
        self.assertFalse(any(label.startswith("probe-r3") for label in machine.children()))

    # Missing, malformed and unsupported signals -----------------------------------------------------------------
    def test_unknown_signals_proceed_and_are_reported_honestly(self):
        for value in (None, 3, 0, True, "2", 2.0, 10**400, -1):
            with self.subTest(level=value if not isinstance(value, int) or abs(value) < 10**6 else "huge"):
                record, _ = self.bench(Sequence(state(level=value)))
                self.assertEqual(record["status"], "complete")
                self.assertEqual({c["pressure"] for c in record["readiness"]["checkpoints"]}, {"unknown"})
                line = [text for text in sb.render_summary(record).splitlines() if text.startswith("Readiness")]
                self.assertEqual(len(line), 1)
                self.assertIn("unknown at 4 of 4 checks", line[0])

    def test_malformed_diagnostics_never_abort(self):
        huge = 10**400
        samples = {
            "huge numbers": state(free=huge, swap=huge, load_average_1m=huge),
            "wrong types": {"memory_pressure_level": 1, "memory_free_percent": "70", "swap_used_mib": float("nan"),
                            "power_source": ["ac"], "load_average_1m": "high"},
            "not a dict": None,
            "a list": [1, 2],
        }
        for name, sample in samples.items():
            with self.subTest(name):
                record, _ = self.bench(Sequence(sample))
                self.assertEqual(record["status"], "complete")
                sb.render_summary(record)  # must not raise
                json.dumps(record, allow_nan=False)  # still valid strict JSON
                first = record["readiness"]["checkpoints"][0]
                self.assertIsNone(first["memory_free_percent"])
                self.assertIsNone(first["swap_used_mib"])
                self.assertEqual(first["power_source"], "ac" if name == "huge numbers" else None)

        def raising():
            raise RuntimeError("sampler failed")
        record, _ = self.bench(raising)
        self.assertEqual({c["pressure"] for c in record["readiness"]["checkpoints"]}, {"unknown"})
        self.assertEqual(record["machine_state"], {"start": {}, "end": {}})

    def test_pressure_parser_accepts_only_short_ascii_integers(self):
        cases = {"1": 1, "2\n": 2, " 4 ": 4, "02": 2, "999": 999, "²": None, "٢": None, "２": None, "9" * 5000: None,
                 "1000": None, "2 3": None, "-1": None, "1.0": None, "": None, None: None, "warn": None}
        for raw, expected in cases.items():
            with self.subTest(raw=raw if raw is None or len(raw) < 10 else "long"):
                self.assertEqual(sb.parse_pressure_level(raw), expected)

    def test_capture_is_macos_only_and_bounded(self):
        outputs = {"memory_pressure": "System-wide memory free percentage: 64%", "vm.swapusage": "used = 12.00M",
                   "batt": "Now drawing from 'AC Power'"}
        for raw, expected in (("2", 2), ("1\n", 1), ("²", None), ("9" * 5000, None), (None, None)):
            def capture(command, timeout=5.0, raw=raw):
                if command[-1] == "kern.memorystatus_vm_pressure_level":
                    return raw
                return next((v for k, v in outputs.items() if k in command), None)
            with self.subTest(raw=raw if raw is None or len(raw) < 10 else "long"), \
                    mock.patch.object(sb.platform, "system", return_value="Darwin"):
                s = sb.capture_machine_state(capture)
                self.assertEqual(s["memory_pressure_level"], expected)
                self.assertEqual((s["memory_free_percent"], s["swap_used_mib"], s["power_source"]), (64, 12.0, "ac"))
        broken = {"memory_pressure": "free percentage: " + "9" * 5000 + "%", "vm.swapusage": "used = 1.2.3M",
                  "batt": ""}
        with mock.patch.object(sb.platform, "system", return_value="Darwin"):
            s = sb.capture_machine_state(lambda command, timeout=5.0: next((v for k, v in broken.items() if k in command), "x"))
        self.assertEqual((s["memory_free_percent"], s["swap_used_mib"], s["memory_pressure_level"]), (None, None, None))
        with mock.patch.object(sb.platform, "system", return_value="Linux"):
            self.assertNotIn("memory_pressure_level", sb.capture_machine_state(lambda *a, **k: "2"))

    # CLI -------------------------------------------------------------------------------------------------------
    def cli(self, states, json_mode):
        runner = t.default_runner()

        def run(options, **kwargs):
            return sb.run_bench(options, runner_factory=lambda path: runner, runtime_resolver=lambda o: t.fake_runtime(),
                                hardware_capture=t.fake_hardware, state_capture=states, **kwargs)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = sb.cli_main(t.bench_args(self.model, json=json_mode, depths="256,512", n_gen=16, repetitions=2), run=run)
        return code, out.getvalue(), err.getvalue(), runner

    def test_cli_deferral_exit_code_reason_and_recheck_path(self):
        for json_mode in (False, True):
            with self.subTest(json=json_mode):
                code, out, err, runner = self.cli(Sequence(state(), state(level=2)), json_mode)
                self.assertEqual((code, sb.EXIT_DEFERRED), (75, 75))
                self.assertEqual(out, "")
                self.assertEqual(runner.calls, [])
                self.assertIn("Bench deferred after hashing, before loading the model: macOS reports warning memory pressure.", err)
                self.assertIn("To recheck safely:", err)
                self.assertIn("immediately before each model launch", err)
                self.assertNotIn(self.tmp.name, err)
                self.assertNotIn("kern.memorystatus", err)

    def test_cli_success_and_existing_failure_exits_unchanged(self):
        code, out, err, _ = self.cli(Sequence(state()), True)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["readiness"]["policy"], sb.READINESS_POLICY)
        code, out, err, _ = self.cli(legacy_state, False)
        self.assertEqual(code, 0)
        self.assertIn("Readiness     memory pressure not monitored on this platform.", out)

        def failing(options, **kwargs):
            raise sb.BenchError("synthetic failure")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(sb.cli_main(t.bench_args(self.model), run=failing), 1)

    # Report content ---------------------------------------------------------------------------------------------
    def test_summary_line_and_legacy_record(self):
        record, _ = self.bench(Sequence(state()), repeat=2)
        lines = sb.render_summary(record).splitlines()
        readiness = [text for text in lines if text.startswith("Readiness")]
        self.assertEqual(len(readiness), 1)
        self.assertIn("macOS memory pressure normal at 6 checks", readiness[0])
        self.assertIn("before each of 4 model launches", readiness[0])
        self.assertIn("not a guarantee", readiness[0])
        legacy = copy.deepcopy(record)
        del legacy["readiness"]
        self.assertEqual(sb.render_summary(legacy).splitlines(), [text for text in lines if not text.startswith("Readiness")])

    def test_readiness_block_is_sanitized_and_documents_scope(self):
        record, _ = self.bench(Sequence(state()))
        block = record["readiness"]
        self.assertEqual(set(block), {"policy", "checkpoints", "monitors", "not_monitored", "note"})
        allowed = {"stage", "pressure", "level", "memory_free_percent", "swap_used_mib", "power_source",
                   "free_percent_change", "swap_used_change_mib", "run", "n_gpu_layers"}
        for c in block["checkpoints"]:
            self.assertLessEqual(set(c), allowed)
        text = json.dumps(block)
        self.assertNotIn(self.tmp.name, text)
        self.assertNotIn("/", text)
        self.assertIn("pressure while a model child is running", block["not_monitored"])
        self.assertIn("including GPU-layer fallbacks", block["monitors"][0])


if __name__ == "__main__":
    unittest.main()
