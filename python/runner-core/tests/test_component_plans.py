import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
import unittest

from infergrade import public_benchmark_plans as plans, public_harness as lane
import test_public_harness_compare as fixtures


class Components(unittest.TestCase):
    def test_coverage(self):
        spec = plans._coverage()
        self.assertEqual(len(spec["components"]), 9)
        self.assertEqual(spec["uncovered"], ["tool_use"])
        self.assertEqual(len(spec["decisions"]), 14)
        self.assertFalse(spec["runnable"])

    def test_saved_inspect_reference(self):
        case = fixtures.CompareTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        spec = lane.harness_pins(lane.load_pins(), "inspect")
        harness = dict(name=spec["name"], lock_sha256=spec["lock_sha256"], packages=spec["packages"])
        for panel, count in zip(plans.INSPECT_PANELS, [1000, 46]):
            output = case.made(panel, panel=panel, wrong=(1,), temperature=1.0,
                               identity=dict(protocol="reference_v1", harness=harness))
            args = argparse.Namespace(panel=panel, output=output, advance=False, setups=None, packet_a=None)
            bundle = plans.component(args, None)
            self.assertEqual(bundle["result"]["correct"], count - 1)
            self.assertEqual(bundle["plan"]["screen"], count == 46)
            args.advance = True
            with self.assertRaises(lane.HarnessError):
                plans.component(args, None)
            args.advance = False
            (output / "rescore.json").unlink()
            with self.assertRaises(lane.HarnessError):
                plans.component(args, None)
