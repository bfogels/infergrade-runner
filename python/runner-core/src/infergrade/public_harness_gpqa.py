"""GPQA Diamond for the public benchmark lane: the questions, taken from their authors' own archive.

The pinned inspect_evals task reads one file of questions and accepts no other bytes than those of the digest it
carries. Left alone it downloads that file from a plain copy on another site. The benchmark's authors ask that the
questions are not shown in plain text online. They publish them in an archive with a password, and give the password
in their README. Runner fetches that archive when it prepares, and here the same file is taken out of it and put where
the task looks. The task finds the bytes it expects and downloads nothing.

Contains no prompt, parser or scorer: inspect_evals asks and grades. See runtime/public_harness/gpqa_diamond/README.md.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping
import zipfile
import zlib

from infergrade import public_harness as lane

BENCHMARK = "gpqa_diamond"
# The task asks every question four times unless it is told otherwise. Here each is asked once, with the harness's own option.
EPOCHS = 1
# Where the task keeps its file, below the folder that INSPECT_EVALS_CACHE_DIR names.
_PLACE = Path("gpqa") / "gpqa_diamond.csv"


def questions(home: Path, panel: Mapping[str, Any]) -> bytes:
    """The file of questions out of the prepared archive. Archive and file must both be the pinned bytes."""
    pin = panel["dataset"]
    path, fetch = home / "scorers" / BENCHMARK / pin["file"], "run `infergrade public-benchmark prepare --panel %s`" % panel["panel_id"]
    if not path.is_file():
        raise lane.HarnessError("this panel's data is not here yet; %s" % fetch)
    if lane._sha256_file(path) != lane.data_pin(panel)["sha256"]:
        raise lane.HarnessError("this panel's data is damaged; %s" % fetch)
    try:
        with zipfile.ZipFile(str(path)) as archive:
            found = archive.read(pin["member"], pwd=pin["password"].encode())
    except (KeyError, RuntimeError, zipfile.BadZipFile, zlib.error):  # no such file in it, or another password
        found = b""
    if hashlib.sha256(found).hexdigest() != pin["member_sha256"]:
        raise lane.HarnessError("the archive does not hold the pinned questions")
    return found


def verified(home: Path, panel: Mapping[str, Any]) -> Dict[str, Any]:
    """What the lane sets on top of the harness, for a run's identity. Refuses before a run starts if the questions are not here."""
    questions(home, panel)
    return {"epochs": EPOCHS, "questions_sha256": panel["dataset"]["member_sha256"]}


def environment(home: Path, folder: Path, panel: Mapping[str, Any]) -> Dict[str, str]:
    """Put a fresh copy of the pinned questions where the harness looks, so it never downloads, and ask each question once."""
    found, target = questions(home, panel), folder / "inspect_evals" / _PLACE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(found)
    return {"INSPECT_EVALS_CACHE_DIR": str(folder / "inspect_evals"), "INSPECT_EVAL_EPOCHS": str(EPOCHS)}
