"""The documentation holds together: links resolve, every page is in the index, and generated pages are fresh."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import importlib.util
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VENDORED = ("third_party/ifbench/", "third_party/ifstruct/", "third_party/instruction_following_eval/")
SOURCE = (".py", ".rs", ".js", ".mjs", ".html", ".sh", ".ps1", ".yml", ".yaml", ".toml", ".json", ".md")


def tracked():
    """The files of the repository, or None outside a Git checkout."""
    try:
        listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    names = listed.stdout.decode("utf-8").splitlines()
    return [name for name in names if (ROOT / name).is_file() and not name.startswith(VENDORED)]


def anchors(text):
    """The anchors that GitHub makes from a page's headings."""
    found, seen = set(), {}
    for line in re.sub(r"(?ms)^\s*```.*?^\s*```", "", text).splitlines():
        heading = re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        if heading:
            words = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading.group(1)).lower()
            slug = re.sub(r"[^\w\- ]", "", words).replace(" ", "-")
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            found.add("%s-%d" % (slug, count) if count else slug)
    return found


class DocsTests(unittest.TestCase):
    def setUp(self):
        self.files = tracked()
        if self.files is None:
            self.skipTest("not a Git checkout")

    def read(self, name):
        return (ROOT / name).read_text(encoding="utf-8")

    def test_relative_links_and_their_anchors_resolve(self):
        broken = []
        for name in self.files:
            if not name.endswith(".md"):
                continue
            text = re.sub(r"(?ms)^\s*```.*?^\s*```", "", self.read(name))
            for link in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"`[^`\n]*`", "", text)):
                if re.match(r"[a-z]+:", link):
                    continue
                path, _, anchor = link.partition("#")
                target = (ROOT / name).parent / path if path else ROOT / name
                if not target.exists():
                    broken.append("%s: %s" % (name, link))
                elif anchor and target.suffix == ".md" and anchor not in anchors(target.read_text(encoding="utf-8")):
                    broken.append("%s: %s has no such heading" % (name, link))
        self.assertEqual(broken, [])

    def test_every_page_is_in_the_index(self):
        index = set(re.findall(r"\]\(([^)#\s]+\.md)", self.read("docs/README.md")))
        pages = [name[len("docs/"):] for name in self.files if name.startswith("docs/") and name.endswith(".md") and name != "docs/README.md"]
        self.assertEqual([page for page in pages if page not in index], [], "add it to docs/README.md")
        words = sum(len(self.read("docs/" + page).split()) for page in pages)
        print("\ndocs/: %d pages and the index, %d words" % (len(pages), words), file=sys.stderr)

    def test_every_page_that_the_source_names_exists(self):
        """A message that sends a user to a page that is gone is a fault, in a comment too."""
        missing = []
        for name in self.files:
            if not name.endswith(SOURCE) or name == "python/runner-core/tests/test_docs.py":
                continue
            for page in re.findall(r"(?<![\w./-])((?:docs|runtime/public_harness)/[\w./-]*?\.md)\b", self.read(name)):
                if not (ROOT / page).is_file():
                    missing.append("%s names %s" % (name, page))
        self.assertEqual(sorted(set(missing)), [])

    def test_the_generated_pages_are_fresh(self):
        spec = importlib.util.spec_from_file_location("generate_docs", str(ROOT / "scripts/generate_docs.py"))
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        self.assertEqual(generator.stale(), [], "run python3 scripts/generate_docs.py")

    def test_the_agent_file_is_short_and_has_one_source(self):
        self.assertEqual(self.read("CLAUDE.md"), "@AGENTS.md\n")
        self.assertLessEqual(len(self.read("AGENTS.md").splitlines()), 120)


if __name__ == "__main__":
    unittest.main()
