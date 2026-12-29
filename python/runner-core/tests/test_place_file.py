"""A finished download gets its name and never replaces another file, on each way there is. Somebody else takes the name in the last moment before each step."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import errno
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import place_file

DATA, OTHER = b"the finished download" * 1000, b"somebody else's file"
SHA = hashlib.sha256(DATA).hexdigest()
NO_LINKS = OSError(errno.ENOTSUP, "no hard links here")


class PlaceFileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source, self.target = self.folder / "m.gguf.partial", self.folder / "m.gguf"
        self.source.write_bytes(DATA)

    @contextlib.contextmanager
    def way(self, name, arrives=None):
        """Only this way works, and `arrives` is written under the name right before its one step, after everything that could look has looked."""
        link, rename, copy = os.link, place_file.rename_exclusive, place_file._copy_exclusive

        def before(step):
            def call(*args):
                if arrives is not None:
                    self.target.write_bytes(arrives)
                return step(*args)
            return call
        with mock.patch.object(place_file.os, "link", before(link) if name == "link" else mock.Mock(side_effect=NO_LINKS)), \
                mock.patch.object(place_file, "rename_exclusive", before(rename) if name == "rename" else mock.Mock(return_value=False)), \
                mock.patch.object(place_file, "_copy_exclusive", before(copy) if name == "copy" else mock.Mock(side_effect=AssertionError("not this way"))):
            yield

    def ways(self):
        """The ones that this machine's temporary folder has. The copy is there on every one."""
        found = ["copy"]
        for name, step in (("link", os.link), ("rename", place_file.rename_exclusive)):
            one, other = self.folder / "try", self.folder / "tried"
            one.write_bytes(b"x")
            with contextlib.suppress(OSError):
                if step(one, other) is not False:
                    found.append(name)
            for path in (one, other):
                path.unlink(missing_ok=True)
        return found

    def place(self):
        place_file.place(self.source, self.target, SHA, len(DATA))

    def test_each_way_places_the_file_and_leaves_nothing_else(self):
        for name in self.ways():
            with self.subTest(name), self.way(name):
                self.source.write_bytes(DATA)
                self.place()
                self.assertEqual((self.target.read_bytes(), list(self.folder.iterdir())), (DATA, [self.target]))
                self.target.unlink()

    def test_another_file_that_takes_the_name_in_the_last_moment_is_never_replaced(self):
        for name in self.ways():
            with self.subTest(name), self.way(name, OTHER):
                self.source.write_bytes(DATA)
                with self.assertRaises(FileExistsError):
                    self.place()
                self.assertEqual((self.target.read_bytes(), self.source.read_bytes()), (OTHER, DATA))  # and the download is kept
                self.target.unlink()

    def test_the_same_file_that_takes_the_name_in_the_last_moment_is_as_good(self):
        for name in self.ways():
            with self.subTest(name), self.way(name, DATA):
                self.source.write_bytes(DATA)
                self.place()
                self.assertEqual((self.target.read_bytes(), list(self.folder.iterdir())), (DATA, [self.target]))
                self.target.unlink()

    def test_a_link_to_nothing_holds_the_name_too(self):
        for name in self.ways():
            with self.subTest(name), self.way(name):
                self.target.symlink_to(self.folder / "nowhere")
                with self.assertRaises(FileExistsError):
                    self.place()
                self.assertTrue(self.target.is_symlink() and not (self.folder / "nowhere").exists())
                self.target.unlink()

    def test_an_error_that_does_not_say_there_are_no_links_ends_it(self):
        for number in (errno.EIO, errno.ENOSPC, errno.EACCES, errno.EROFS, None):
            with self.subTest(number), mock.patch.object(place_file.os, "link", side_effect=OSError(number, "broken") if number else OSError("broken")), \
                    mock.patch.object(place_file, "rename_exclusive") as rename, mock.patch.object(place_file, "_copy_exclusive") as copy, self.assertRaises(OSError):
                self.place()
            self.assertEqual((rename.called, copy.called, list(self.folder.iterdir())), (False, False, [self.source]))
        for number in place_file.NO_LINKS:
            with self.subTest(number), mock.patch.object(place_file.os, "link", side_effect=OSError(number, "no links")), mock.patch.object(place_file, "rename_exclusive", return_value=True) as rename:
                self.place()
                rename.assert_called_once()

    def test_the_rename_says_what_the_system_says(self):
        library = mock.Mock()
        with mock.patch.object(place_file.os, "name", "posix"), mock.patch.object(place_file.ctypes, "CDLL", return_value=library):
            for system, call in (("darwin", library.renamex_np), ("linux", library.renameat2)):
                call.return_value = -1
                with mock.patch.object(place_file.sys, "platform", system):
                    for number in place_file.NO_SUCH_RENAME:
                        with mock.patch.object(place_file.ctypes, "get_errno", return_value=number):
                            self.assertFalse(place_file.rename_exclusive(self.source, self.target))
                    for number, kind in ((errno.EEXIST, FileExistsError), (errno.EIO, OSError)):
                        with mock.patch.object(place_file.ctypes, "get_errno", return_value=number), self.assertRaises(kind):
                            place_file.rename_exclusive(self.source, self.target)
            with mock.patch.object(place_file.sys, "platform", "another"):
                self.assertFalse(place_file.rename_exclusive(self.source, self.target))
        with mock.patch.object(place_file.os, "name", "posix"), mock.patch.object(place_file.ctypes, "CDLL", return_value=object()):  # a library without the call
            for system in ("darwin", "linux"):
                with mock.patch.object(place_file.sys, "platform", system):
                    self.assertFalse(place_file.rename_exclusive(self.source, self.target))

    def test_a_copy_that_breaks_off_stays_and_says_so(self):
        for why, failing in (("full", mock.patch.object(place_file.shutil, "copyfileobj", side_effect=OSError(errno.EIO, "full"))),
                             ("what was written is not what was copied", mock.patch.object(place_file, "_is_whole", return_value=False))):
            with self.subTest(why), self.way("copy"), failing, self.assertRaises(place_file.IncompleteCopy) as caught:
                self.place()
            self.assertEqual((caught.exception.strerror, caught.exception.filename), (why, str(self.target)))
            self.assertEqual((self.target.read_bytes(), self.source.read_bytes()), (b"", DATA))  # emptied, and the download is kept
            self.assertFalse(place_file.pinned_files.is_this_file(self.target, SHA, len(DATA)))
            with self.assertRaises(FileExistsError):  # and it is another file for the next try
                self.place()
            self.target.unlink()
        with self.way("copy"), mock.patch.object(place_file.shutil, "copyfileobj", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.place()
        self.assertEqual((self.target.read_bytes(), self.source.read_bytes()), (b"", DATA))

    def test_a_file_that_replaces_a_broken_copy_is_never_touched(self):
        def comes():
            self.target.unlink(missing_ok=True)
            self.target.write_bytes(OTHER)

        def early(*_args):  # while the copy is written
            comes()
            raise OSError(errno.EIO, "broken")
        real = os.ftruncate

        def late(number, length):  # after the copy failed and was looked at, before anything that could still follow
            comes()
            return real(number, length)

        def last(number):  # after everything but the end of the descriptor
            comes()
            return close(number)
        close = os.close
        broken = mock.patch.object(place_file.shutil, "copyfileobj", side_effect=OSError(errno.EIO, "broken"))
        for name, hooks in (("early", (mock.patch.object(place_file.shutil, "copyfileobj", early),)), ("late", (broken, mock.patch.object(place_file.os, "ftruncate", late))),
                            ("last", (broken, mock.patch.object(place_file.os, "close", last)))):
            with self.subTest(name), self.way("copy"), contextlib.ExitStack() as stack, self.assertRaises(OSError) as caught:
                for hook in hooks:
                    stack.enter_context(hook)
                self.place()
            self.assertEqual(caught.exception.strerror, "broken")
            self.assertEqual((self.target.read_bytes(), self.source.read_bytes()), (OTHER, DATA))
            self.target.unlink()
        with self.way("copy"), mock.patch.object(place_file, "_is_whole", side_effect=lambda *_args: comes() or True), self.assertRaises(FileExistsError):  # after a whole copy
            self.place()
        self.assertEqual((self.target.read_bytes(), self.source.read_bytes()), (OTHER, DATA))

    def test_nothing_is_begun_where_the_disk_has_no_room_for_a_second_copy(self):
        with self.way("copy"), mock.patch.object(place_file.shutil, "disk_usage", return_value=mock.Mock(free=len(DATA) - 1)), self.assertRaisesRegex(OSError, "room for the file twice"):
            self.place()
        self.assertEqual(list(self.folder.iterdir()), [self.source])

    def test_the_module_removes_no_name_but_the_finished_downloads_own(self):
        import inspect
        import re
        self.assertEqual(set(re.findall(r"(\w+(?:\.\w+)?)\.?(?:unlink|remove|rmtree|replace)\(", inspect.getsource(place_file))), {"source"})


if __name__ == "__main__":
    unittest.main()
