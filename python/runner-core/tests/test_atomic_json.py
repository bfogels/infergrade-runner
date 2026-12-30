import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import errno
import json
import multiprocessing
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from infergrade import atomic_json
from infergrade.atomic_json import dumps_like_write_json, write_json_atomic
from infergrade.utils import write_json

PAYLOADS = [
    {},
    {"b": 1, "a": [1, 2.5, None, True], "c": {"z": "y", "x": []}},
    {"unicode": "café ☃ \U0001f600", "esc": "tab\tquote\"back\\slash\nnewline"},
    {"floats": [0.1, 1e-300, 1e300, -0.0, float("nan"), float("inf")], "big": 2 ** 70},
    {"nested": {"level": {"level": {"level": [{"k": i} for i in range(5)]}}}},
]


def _big_payload(writer, n):
    return {"writer": writer, "n": n, "blob": ["%d-%d-%d" % (writer, n, i) for i in range(1500)]}


def _process_writer(path, writer, count):
    for n in range(count):
        write_json_atomic(path, _big_payload(writer, n))


def _leftovers(directory, name):
    return [p for p in os.listdir(directory) if p != name]


class _PartialWriter:
    """Wraps a text handle: writes the first part of the text, then raises."""

    def __init__(self, handle, exc):
        self.handle, self.exc, self.written = handle, exc, 0

    def write(self, text):
        part = text[: max(1, len(text) // 2)]
        self.handle.write(part)
        self.handle.flush()
        self.written += len(part)
        raise self.exc

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.close()
        return False


class AtomicJsonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.path = os.path.join(self.dir, "results.json")

    def tearDown(self):
        self.tmp.cleanup()

    def old(self, text=b'{"old": true}\n'):
        Path(self.path).write_bytes(text)
        return text

    def test_bytes_match_write_json(self):
        other = os.path.join(self.dir, "reference.json")
        for payload in PAYLOADS:
            write_json(other, payload)
            write_json_atomic(self.path, payload)
            self.assertEqual(Path(self.path).read_bytes(), Path(other).read_bytes())
            # Text mode writes os.linesep for each newline (CRLF on Windows), exactly like write_json.
            expected = dumps_like_write_json(payload).replace("\n", os.linesep).encode("utf-8")
            self.assertEqual(expected, Path(other).read_bytes())
        self.assertEqual(sorted(os.listdir(self.dir)), ["reference.json", "results.json"])

    def test_creates_parent_directory(self):
        nested = os.path.join(self.dir, "a", "b", "summary.json")
        write_json_atomic(nested, {"ok": 1})
        self.assertEqual(json.loads(Path(nested).read_text()), {"ok": 1})

    def test_serialization_error_touches_nothing(self):
        old = self.old()
        with self.assertRaises(TypeError):
            write_json_atomic(self.path, {"fine": 1, "bad": object()})
        self.assertEqual(Path(self.path).read_bytes(), old)
        self.assertEqual(_leftovers(self.dir, "results.json"), [])
        absent = os.path.join(self.dir, "absent.json")
        with self.assertRaises(TypeError):
            write_json_atomic(absent, {"bad": {1, 2}})
        self.assertFalse(os.path.exists(absent))

    def test_interrupted_after_some_bytes_preserves_old_and_absent(self):
        real_fdopen = os.fdopen
        for existing in (True, False):
            target = self.path if existing else os.path.join(self.dir, "new.json")
            old = self.old() if existing else None
            seen = []

            def fdopen(fd, *args, **kwargs):
                wrapper = _PartialWriter(real_fdopen(fd, *args, **kwargs), OSError(errno.ENOSPC, "disk full"))
                seen.append(wrapper)
                return wrapper

            with mock.patch.object(atomic_json.os, "fdopen", side_effect=fdopen):
                with self.assertRaises(OSError):
                    write_json_atomic(target, PAYLOADS[1])
            self.assertGreater(seen[0].written, 0)  # some bytes really reached the temporary file
            if existing:
                self.assertEqual(Path(target).read_bytes(), old)
            else:
                self.assertFalse(os.path.exists(target))
            self.assertEqual(_leftovers(self.dir, "results.json"), [])

    def test_keyboard_interrupt_during_write_cleans_up(self):
        old = self.old()
        real_fdopen = os.fdopen
        with mock.patch.object(atomic_json.os, "fdopen",
                               side_effect=lambda fd, *a, **k: _PartialWriter(real_fdopen(fd, *a, **k),
                                                                              KeyboardInterrupt())):
            with self.assertRaises(KeyboardInterrupt):
                write_json_atomic(self.path, PAYLOADS[2])
        self.assertEqual(Path(self.path).read_bytes(), old)
        self.assertEqual(_leftovers(self.dir, "results.json"), [])

    def test_failed_replace_preserves_old_and_absent(self):
        old = self.old()
        with mock.patch.object(atomic_json.os, "replace", side_effect=OSError(errno.EXDEV, "cross-device")):
            with self.assertRaises(OSError):
                write_json_atomic(self.path, PAYLOADS[1])
            absent = os.path.join(self.dir, "absent.json")
            with self.assertRaises(OSError):
                write_json_atomic(absent, PAYLOADS[1])
        self.assertEqual(Path(self.path).read_bytes(), old)
        self.assertFalse(os.path.exists(absent))
        self.assertEqual(_leftovers(self.dir, "results.json"), [])

    def test_directory_target_refused_and_cleaned(self):
        os.mkdir(self.path)
        with self.assertRaises(OSError):
            write_json_atomic(self.path, {"x": 1})
        self.assertTrue(os.path.isdir(self.path))
        self.assertEqual(_leftovers(self.dir, "results.json"), [])

    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_private_permissions(self):
        write_json_atomic(self.path, {"x": 1})
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        other = os.path.join(self.dir, "shared.json")
        write_json_atomic(other, {"x": 1}, mode=0o640)
        self.assertEqual(stat.S_IMODE(os.stat(other).st_mode), 0o640)
        os.chmod(self.path, 0o644)
        write_json_atomic(self.path, {"x": 2})
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)  # replacement is private by default

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_symlink_target_is_replaced_not_followed(self):
        outside = os.path.join(self.dir, "outside.json")
        Path(outside).write_bytes(b"keep\n")
        os.symlink(outside, self.path)
        write_json_atomic(self.path, {"x": 1})
        self.assertFalse(os.path.islink(self.path))
        self.assertEqual(Path(outside).read_bytes(), b"keep\n")

    def test_durable_syncs_file_and_directory(self):
        with mock.patch.object(atomic_json.os, "fsync", wraps=os.fsync) as fsync:
            write_json_atomic(self.path, {"x": 1})
            self.assertEqual(fsync.call_count, 0)
            write_json_atomic(self.path, {"x": 2}, durable=True)
            self.assertEqual(fsync.call_count, 1 if os.name == "nt" else 2)
        self.assertEqual(json.loads(Path(self.path).read_text()), {"x": 2})

    @unittest.skipIf(os.name == "nt", "directory sync is skipped on Windows")
    def test_unsupported_directory_sync_is_skipped(self):
        real_open = os.open

        def refuse_dirs(path, flags, *args):
            if os.path.isdir(path):
                raise OSError(errno.EINVAL, "unsupported")
            return real_open(path, flags, *args)

        with mock.patch.object(atomic_json.os, "open", side_effect=refuse_dirs):
            write_json_atomic(self.path, {"x": 3}, durable=True)
        self.assertEqual(json.loads(Path(self.path).read_text()), {"x": 3})

    @unittest.skipIf(os.name == "nt", "Windows: os.replace over a file a reader holds open raises PermissionError "
                                      "(sharing violation); the helper then fails safe. See additional/README.md")
    def test_concurrent_threads_only_complete_documents(self):
        expected = {json.dumps(_big_payload(w, n), sort_keys=True) for w in range(6) for n in range(30)}
        write_json_atomic(self.path, _big_payload(0, 0))
        stop, bad, reads = threading.Event(), [], [0]

        def reader():
            while not stop.is_set():
                try:
                    doc = json.loads(Path(self.path).read_text(encoding="utf-8"))
                except ValueError as exc:
                    bad.append(str(exc))
                    continue
                reads[0] += 1
                if json.dumps(doc, sort_keys=True) not in expected:
                    bad.append("unexpected document")

        writer_errors = []

        def writer(w):
            try:
                for n in range(30):
                    write_json_atomic(self.path, _big_payload(w, n))
            except BaseException as exc:  # a writer failure must fail the test, not just print
                writer_errors.append(repr(exc))

        r = threading.Thread(target=reader)
        r.start()
        writers = [threading.Thread(target=writer, args=(w,)) for w in range(6)]
        for t in writers:
            t.start()
        for t in writers:
            t.join()
        stop.set()
        r.join()
        self.assertEqual(writer_errors, [])
        self.assertEqual(bad, [])
        self.assertGreater(reads[0], 0)
        self.assertIn(json.dumps(json.loads(Path(self.path).read_text()), sort_keys=True), expected)
        self.assertEqual(_leftovers(self.dir, "results.json"), [])

    @unittest.skipIf(os.name == "nt", "Windows: os.replace over a file a reader holds open raises PermissionError "
                                      "(sharing violation); the helper then fails safe. See additional/README.md")
    def test_concurrent_processes_only_complete_documents(self):
        expected = {json.dumps(_big_payload(w, n), sort_keys=True) for w in range(3) for n in range(20)}
        write_json_atomic(self.path, _big_payload(0, 0))
        ctx = multiprocessing.get_context("spawn")
        procs = [ctx.Process(target=_process_writer, args=(self.path, w, 20)) for w in range(3)]
        for p in procs:
            p.start()
        bad, reads = [], 0
        while any(p.is_alive() for p in procs):
            try:
                doc = json.loads(Path(self.path).read_text(encoding="utf-8"))
            except ValueError as exc:
                bad.append(str(exc))
                continue
            reads += 1
            if json.dumps(doc, sort_keys=True) not in expected:
                bad.append("unexpected document")
        for p in procs:
            p.join()
            self.assertEqual(p.exitcode, 0)
        self.assertEqual(bad, [])
        self.assertGreater(reads, 0)
        self.assertEqual(_leftovers(self.dir, "results.json"), [])

    def test_contrast_plain_write_json_truncates_on_interruption(self):
        # Control: the existing writer leaves a partial document when serialization fails mid-way.
        old = self.old()
        self.assertTrue(old)
        with self.assertRaises(TypeError):
            write_json(self.path, {"a": 1, "z": object()})
        with self.assertRaises(ValueError):
            json.loads(Path(self.path).read_text())


if __name__ == "__main__":
    unittest.main()
