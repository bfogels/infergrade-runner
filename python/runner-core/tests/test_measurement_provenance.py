"""An internally consistent regrade cannot turn a replay into an observation."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import unittest

from infergrade import public_harness as lane
from infergrade import public_harness_compare as compare
import test_public_harness_compare as fixtures


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.files = fixtures.CompareTests()
        self.files.setUp()
        self.addCleanup(self.files.doCleanups)

    def load(self, **options):
        return compare.load(self.files.made("run", panel="mmlu-pro-28-v1", **options))

    def test_regrade_does_not_change_where_the_replies_came_from(self):
        for change in ({"simulated": True}, {"evidence_class": "replayed"}, {"source": "estimated"},
                       {"evidence_source": "externally_reported"}, {"items": [{"cached": True}]},
                       {"items": [{"origin": "simulated"}]}, {"regrade": {"evidence_class": "simulated"}},
                       {"identity": {"server": {"mode": "attach"}}}, {"evidence": "Simulated"}, {"regrade": {"source": "simulation"}}):
            with self.subTest(change=change), self.assertRaises(lane.HarnessError):
                self.load(**change)

    def test_a_managed_run_needs_a_recorded_server_mode(self):
        folder = self.files.made("missing", panel="mmlu-pro-28-v1")

        def remove_mode(report):
            del report["identity"]["server"]["mode"]
            report["identity_sha256"] = lane._digest(report["identity"])

        self.files.edit(folder, remove_mode, seal=True)
        with self.assertRaisesRegex(lane.HarnessError, "managed server"):
            compare.load(folder)

    def test_observations_keep_their_actual_tier(self):
        self.assertFalse(compare.weak_spots(self.load(evidence_class="observed", simulated=False, items=[{"cached_tokens": 40}])))
        attached = self.load(identity={"server": {"mode": "attach"}}, evidence_tier="community_observation")
        self.assertTrue(compare.weak_spots(attached))
