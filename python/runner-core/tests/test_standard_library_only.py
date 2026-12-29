"""Runner core ships inside the desktop app, which installs no packages."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src/infergrade"
# Both are optional: the importing function goes on without them.
OPTIONAL = {("tls.py", "certifi"), ("request.py", "yaml")}


def imported_packages(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.split(".")[0]


@unittest.skipIf(sys.version_info < (3, 10), "Python lists its own modules from 3.10")
class StandardLibraryOnly(unittest.TestCase):
    def test_package_imports_nothing_that_would_have_to_be_installed(self):
        known = set(sys.stdlib_module_names) | {"infergrade"}
        files = sorted(PACKAGE.rglob("*.py"))
        self.assertTrue(files)
        found = {(path.relative_to(PACKAGE).as_posix(), name)
                 for path in files for name in imported_packages(path.read_text(encoding="utf-8"))
                 if name not in known}
        self.assertEqual(found - OPTIONAL, set(), "Use the standard library, or run the package in its own "
                         "environment as public_harness.py does. A pip install does not reach desktop users.")


if __name__ == "__main__":
    unittest.main()
