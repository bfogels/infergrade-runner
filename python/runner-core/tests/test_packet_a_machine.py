"""`on_gpus` shows a run only its own cards, and leaves the environment as it found it."""
import os
import unittest
from unittest import mock

from infergrade.packet_a_machine import on_gpus

NAMES = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")


def seen():
    return tuple(os.environ.get(name) for name in NAMES)


class OnGpusTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        for name in NAMES:
            os.environ.pop(name, None)

    def test_each_run_sees_its_own_cards_in_the_order_of_nvidia_smi(self):
        for cards in ("0", "1", "0,1"):
            with self.subTest(cards=cards):
                self.assertEqual(on_gpus(cards, seen), (cards, "PCI_BUS_ID"))
                self.assertEqual(seen(), (None, None))

    def test_no_cards_changes_nothing(self):
        self.assertEqual(on_gpus(None, seen), (None, None))
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        self.assertEqual(on_gpus(None, seen), ("3", None))

    def test_earlier_values_come_back_also_after_an_error(self):
        def fail():
            self.assertEqual(seen(), ("1", "PCI_BUS_ID"))
            raise KeyboardInterrupt("stopped")

        for before in ({}, {"CUDA_VISIBLE_DEVICES": "3"}, {"CUDA_VISIBLE_DEVICES": "", "CUDA_DEVICE_ORDER": "FASTEST_FIRST"}):
            with self.subTest(before=before), mock.patch.dict(os.environ, before):
                was = seen()
                self.assertEqual(on_gpus("1", seen), ("1", "PCI_BUS_ID"))
                self.assertEqual(seen(), was)
                with self.assertRaises(KeyboardInterrupt):
                    on_gpus("1", fail)
                self.assertEqual(seen(), was)


if __name__ == "__main__":
    unittest.main()
