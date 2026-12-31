"""What let an index run stand still for hours: more questions at once than can be answered within one request's time, and nothing that said so.

A harness gives up a request after REQUEST_SECONDS and asks it again from the first token. If each of many questions at once is written too slowly
to end within that time, the same questions are asked over and over. No model runs here, and the speeds are invented.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import capability_index as index
from infergrade import capability_index_at_once as at_once
from infergrade import public_harness as lane
from own_harness_cache import use_own_harness_cache
import test_public_harness as harness_tests

REPLY = 32768  # the reply limit of index v0.2
CEILING = 16
BY_MEMORY = {"asked": CEILING, "used": CEILING, "because": "memory_estimate"}


def setUpModule():
    use_own_harness_cache()


def together(count):
    """Tokens a second of a large model on a small machine, all places added up. More at once always write more, and each of them ever slower: 24 alone, 11 at 4, 5 at 16."""
    return 24 * count ** 0.46


class HowManyAtOnceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.request = harness_tests.make_request(self.work)
        self.request["limits"].update(output_tokens_per_item=REPLY, request_timeout_seconds=index.REQUEST_SECONDS)

    def chosen(self, burst):
        """What the index makes of the memory rule's 16, with this in place of a burst of requests."""
        with mock.patch.object(at_once, "busy", return_value=None), mock.patch.object(lane, "leashed", lambda *_: contextlib.nullcontext()), \
                mock.patch.object(lane, "_wait_ready"), mock.patch.object(lane, "_free_port", return_value=1), mock.patch.object(at_once, "burst", burst):
            return index.fastest_under("metal", CEILING, BY_MEMORY, self.request, {}, self.work / "cache", lambda _line: None, [], gate=None)

    def test_a_failed_measurement_does_not_leave_the_most_that_memory_holds(self):
        def fails(*_):
            raise lane.HarnessError("the server did not answer every request of the measurement as asked")
        used, why = self.chosen(fails)
        self.assertIn("did not answer every request", why["measurement"]["not_measured"])
        self.assertLess(used, CEILING, "nobody knows how fast this machine is, and it is asked the most that its memory holds")

    def test_the_number_that_a_measurement_chooses_lets_a_whole_reply_end_within_one_requests_time(self):
        used, why = self.chosen(lambda _base, _sampler, count, *_: together(count))
        self.assertEqual(why["because"], at_once.MEASURED)
        seconds = REPLY * used / together(used)
        self.assertLessEqual(seconds, index.REQUEST_SECONDS, "%d at once: by the measurement's own readings a reply of %d tokens takes longer than a request may" % (used, REPLY))


class AskedAgainTests(harness_tests.RunTests):
    """A real run of the lane with the stand-in server and harness."""
    # Only the set-up is wanted, not the other tests again.
    locals().update({name: None for name in dir(harness_tests.RunTests) if name.startswith("test_")})

    # The line that llama-server writes when a client hangs up. It writes no "eval time" for such a reply, so counting those does not find it.
    HANGS_UP = '    def log_start(self, body, slot=0, task=0):\n        print("0.24.586.320 W srv          stop: cancel task, id_task = 990", flush=True)\n'

    def said(self, folder, hung_up):
        """What the report says about its attempt and its items, without clocks, machine readings and digests."""
        work = self.work / folder
        work.mkdir()
        request = harness_tests.make_request(work)
        if hung_up:
            binary = Path(request["server"]["binary"])
            text = binary.read_text()
            self.assertEqual(text.count("    def log_start(self, body, slot=0, task=0):\n"), 1)
            binary.write_text(text.replace("    def log_start(self, body, slot=0, task=0):\n", self.HANGS_UP))
            request["server"]["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        self.out = work / "out"
        report = self.run_lane(request)
        self.assertEqual("cancel task" in (self.out / "private/server.log").read_text(), hung_up)
        attempt, = report["attempts"]
        return (report["state"], {key: value for key, value in attempt.items() if key not in ("started_unix", "wall_seconds", "machine_before", "machine_after", "machine_peak", "server")},
                [{key: value for key, value in item.items() if key != "seconds"} for item in report["items"]])

    def test_a_report_says_that_requests_were_given_up_while_the_server_wrote(self):
        clean, again = self.said("clean", False), self.said("again", True)
        self.assertEqual((clean[0], again[0]), ("complete", "complete"))
        self.assertNotEqual(clean, again, "the server's log has requests that were cancelled, and the report reads like that of a run without any")


if __name__ == "__main__":
    unittest.main()
