import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[3] / "scripts"), *sys.path]):
    from smoke_managed_cuda_loader import check_version


class CudaLoaderVersionTests(unittest.TestCase):
    def test_selected_build(self):
        for build, line in [
            ("11429", "version: 0.6.0-dev (build 11429, commit d8123504)"),
            ("13368", "version: 1.2.0-dev (build 13368, commit 7b923e60)"),
        ]:
            runtime = f"llama-cpp-b{build}-glibc228-x86_64-cuda"
            check_version(runtime, "llama-cli", 0, line)
            for status, output in [
                (1, line), (0, line.replace(build, build + "0")),
                (0, f"version: 9994 (commit {build})"), (0, ""),
            ]:
                with self.subTest(status=status, output=output), self.assertRaises(ValueError):
                    check_version(runtime, "llama-cli", status, output)
