"""A model whose GGUF file is split into parts: its manifest, which files make one whole set, and where the parts lie.

A split model has no file SHA-256. It is known by a split manifest: its format, every part in order, their total size, and one digest over those lines,
the split manifest digest. That digest is never written or read where a file's SHA-256 stands (`identity_of`).

llama.cpp is given the first part's path. It makes the other paths from it, `NAME-%05d-of-%05d.gguf` in the same folder, so the parts keep the names that they
have in their repository and lie together in a folder of their own. Nothing here fetches, reads or writes a file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Pattern, Sequence

FIELD = "split_manifest"  # in a job's model, in a benchmark request's model and in a report's setup.model, always in the place of the file's sha256
FORMAT = "infergrade.split_manifest.v1"  # stands in every manifest. Another way to make the digest is another format
FEWEST, MOST = 2, 32  # a survey of 75 recent repositories had at most 9. 32 parts of 31 GB are the largest model that a job may name (1 TB), in a job of at most 18 KB
LONGEST_NAME = 200  # characters. A download that is under way adds 21 to its file's name, and most disks end at 255
_PART = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf", re.ASCII | re.DOTALL)
_SHA = re.compile(r"[0-9a-f]{64}")


def manifest_digest(parts: Sequence[Mapping[str, Any]]) -> str:
    """The split manifest digest of `infergrade.split_manifest.v1` is the SHA-256 of one line per part, in order: the part's SHA-256 as 64 lowercase hexadecimal digits, one ASCII space, its size in bytes as a positive decimal number without padding, and a line feed. A line feed ends every line, the last one too, and there are no other bytes."""
    return hashlib.sha256(b"".join(b"%s %d\n" % (part["sha256"].encode("ascii"), part["size_bytes"]) for part in parts)).hexdigest()


def total_bytes(parts: Sequence[Mapping[str, Any]]) -> int:
    return sum(part["size_bytes"] for part in parts)


def without_links(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """The manifest as a request and a report have it: each part's digest and size in order. Where they are from stays in the job."""
    return {"format": manifest["format"], "sha256": manifest["sha256"], "size_bytes": manifest["size_bytes"],
            "parts": [{"sha256": part["sha256"], "size_bytes": part["size_bytes"]} for part in manifest["parts"]]}


def identity_of(model: Optional[Mapping[str, Any]]) -> Optional[str]:
    """What tells one model from another, for comparing two and for the name of what is kept about one: a file's SHA-256, or the split manifest digest behind
    its format's name, so that neither is ever equal to the other. None where neither is known."""
    held = (model or {}).get(FIELD)
    return "%s:%s" % (held["format"], held["sha256"]) if held else (model or {}).get("sha256")


def digest_field(model: Optional[Mapping[str, Any]], before: str = "") -> Dict[str, Any]:
    """The digest under the name of what it is: `sha256` of a file, or `split_manifest_sha256`. `before` is put before either name."""
    held = (model or {}).get(FIELD)
    return {before + "split_manifest_sha256": held["sha256"]} if held else {before + "sha256": (model or {}).get("sha256")}


def shown(identity: Any) -> str:
    """The beginning of an `identity_of`, for a sentence."""
    text = str(identity)
    return "split manifest %s" % text.split(":", 1)[1][:16] if text.startswith("infergrade.split_manifest.") else text[:16]


def kept_name(model: Mapping[str, Any]) -> str:
    """32 digits of a file's SHA-256 for the name of a file about it, and for a split model the same with what they are."""
    held = model.get(FIELD)
    return "%s-%s" % (held["format"].replace("infergrade.", ""), held["sha256"][:32]) if held else str(model.get("sha256"))[:32]


class PartName(NamedTuple):
    """What the file name of a part says."""
    stem: str
    number: int
    total: int


def part_name(name: str) -> Optional[PartName]:
    """What this file name says as a part's, or None where it is none: also where nothing stands before the number. The one place that decides it, for the rule and for
    where the parts go, so that whatever the rule takes has a place. `name` is a file's name alone, never a link or a path."""
    found = _PART.fullmatch(name)
    return PartName(found.group(1), int(found.group(2)), int(found.group(3))) if found and found.group(1) else None


def _certain(name: str) -> PartName:
    """`part_name` of a file that the rule has taken."""
    found = part_name(name)
    if found is None:
        raise ValueError("%s is no part of a split model" % name)
    return found


def _manifest_problem(manifest: Any, fields: Sequence[str], most_bytes: Optional[int] = None) -> Optional[str]:
    where = "model." + FIELD
    if not isinstance(manifest, dict) or set(manifest) != {"format", "sha256", "size_bytes", "parts"}:
        return "%s must have exactly format, sha256, size_bytes and parts" % where
    if manifest["format"] != FORMAT:
        return "%s.format must be %s" % (where, FORMAT)
    parts = manifest["parts"]
    if not isinstance(parts, list) or not FEWEST <= len(parts) <= MOST:
        return "%s.parts must list the %d to %d files of the model" % (where, FEWEST, MOST)
    for part in parts:
        if not isinstance(part, dict) or set(part) != set(fields):
            return "each of %s.parts must have exactly %s and %s" % (where, ", ".join(fields[:-1]), fields[-1])
        if not isinstance(part["sha256"], str) or not _SHA.fullmatch(part["sha256"]):
            return "the sha256 of each of %s.parts must be the 64 lowercase hexadecimal digits of that file's SHA-256" % where
        if type(part["size_bytes"]) is not int or part["size_bytes"] < 1:
            return "the size_bytes of each of %s.parts must be that file's size in bytes" % where
    if most_bytes is not None and total_bytes(parts) > most_bytes:
        return "the files of %s.parts may have at most %d bytes together" % (where, most_bytes)
    if type(manifest["size_bytes"]) is not int or manifest["size_bytes"] != total_bytes(parts):
        return "%s.size_bytes is not the sum of its parts" % where
    return None if manifest["sha256"] == manifest_digest(parts) else "%s.sha256 is not the split manifest digest of its parts" % where


def problem(manifest: Any, link: Pattern[str], most_bytes: int) -> Optional[str]:
    """Why this is no split model that can be fetched, or None. Word for word the Hub's rule for a job.

    `link` is what the address of one GGUF file at a fixed revision looks like. What stands before the file name is the repository, the revision and the folder, and is the same for all."""
    found = _manifest_problem(manifest, ("url", "sha256", "size_bytes"), most_bytes)
    if found:
        return found
    parts = manifest["parts"]
    for part in parts:
        if not isinstance(part["url"], str) or len(part["url"]) > 400 or not link.fullmatch(part["url"]):
            return "the url of each of model.%s.parts must be a Hugging Face link to one GGUF file at a fixed revision: https://huggingface.co/ORG/MODEL/resolve/<40-digit commit>/FILE.gguf" % FIELD
        if len(name_of(part)) > LONGEST_NAME:
            return "the file names of model.%s.parts may have at most %d characters" % (FIELD, LONGEST_NAME)
        if _PART.fullmatch(name_of(part)) and part_name(name_of(part)) is None:
            return "each file of model.%s.parts needs a name before its number: NAME-00001-of-%05d.gguf" % (FIELD, len(parts))
    names = [part_name(name_of(part)) for part in parts]
    if len({part["url"].rsplit("/", 1)[0] for part in parts}) == 1 and all(names) and len({(one.stem, one.total) for one in names if one}) == 1:  # all of one set
        numbers, total = [one.number for one in names if one], _certain(name_of(parts[0])).total
        if numbers == list(range(1, total + 1)):
            return None
        if len(set(numbers)) == len(parts) < total and set(numbers) <= set(range(1, total + 1)):  # what is missing is never taken from another set
            return "model.%s.parts is an incomplete split set: %d of its %d files" % (FIELD, len(parts), total)
    return "model.%s.parts must be all the parts of one model, in order and from one folder at one revision: NAME-00001-of-%05d.gguf to NAME-%05d-of-%05d.gguf" % ((FIELD,) + (len(parts),) * 3)


def report_problem(manifest: Any) -> Optional[str]:
    """Why this is not a manifest as a report has it (`without_links`), or None. The answer repeats nothing of what stands there."""
    return _manifest_problem(manifest, ("sha256", "size_bytes"))


def request_problem(model: Mapping[str, Any]) -> Optional[str]:
    """Why a benchmark request cannot name this split model, or None. There `path` is the first part."""
    found = _manifest_problem(model[FIELD], ("sha256", "size_bytes"))
    if found:
        return found
    named = part_name(Path(model["path"]).name)
    return None if named and (named.number, named.total) == (1, len(model[FIELD]["parts"])) else "model.path must be the first of as many parts as model.%s names" % FIELD


def name_of(part: Mapping[str, Any]) -> str:
    """The part's file name: what stands behind the last slash of its link."""
    return str(part["url"]).rsplit("/", 1)[1]


def first_file(manifest: Mapping[str, Any]) -> str:
    """Where the first part goes, below the folder for models. The set has a folder of its own with the beginning of its split manifest digest in the name, because its
    files cannot be renamed where another model's have the same names."""
    first = name_of(manifest["parts"][0])
    return "%s-%s/%s" % (_certain(first).stem[:150], manifest["sha256"][:12], first)


def beside(first: Path, count: int) -> List[Path]:
    """The paths of all parts, as llama.cpp makes them from the first one's."""
    stem = _certain(first.name).stem
    return [first.with_name("%s-%05d-of-%05d.gguf" % (stem, number, count)) for number in range(1, count + 1)]
