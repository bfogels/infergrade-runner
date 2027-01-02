#!/usr/bin/env python3
"""Run the capability index for one model file on this machine (experimental candidate).

  python3 scripts/capability_index.py plan   --model spark-x2.6-4b --tier-name standard
  python3 scripts/capability_index.py run    --model spark-x2.6-4b --tier-name standard
  python3 scripts/capability_index.py report --output index-runs/spark-x2.6-4b-q4_k_m-standard
  python3 scripts/capability_index.py compare index-runs/model-a-standard index-runs/model-b-standard

The script only calls this module, which is part of the package. From an installed Runner the same commands are
`infergrade capability-index plan` and so on.

One command asks one model the index's components and writes `index-report.txt`. Questions, prompts,
answer reading and grading are the pinned public harnesses' own (EvalScope and Inspect). This command
only starts the pinned llama-server, hands each panel to the public benchmark lane and adds up what the
lane reports. The same command again continues a stopped run. The run itself uploads nothing; `deliver` sends a finished one.
See docs/capability-index.md.
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import hashlib
import http.client
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
from statistics import NormalDist
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request

from infergrade.paths import runner_root

ROOT = runner_root()  # the checkout, or what an installed Runner carries in its place: runtime/ is below it
from infergrade import capability_index_definition as definition  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402 - `run --batch` and `pool`
from infergrade import capability_index_html  # noqa: E402
from infergrade import capability_index_evidence as evidence  # noqa: E402
from infergrade import capability_index_file_settings as file_settings  # noqa: E402 - the settings of a file where its maker's could not be established, for the index beside v0.2
from infergrade import capability_index_migrate as migrate  # noqa: E402 - `migrate`: what two definitions differ in, and what a run is worth under another
from infergrade import packet_a_machine as packet  # noqa: E402 - the helpers that already ran on the two-GPU server
from infergrade import __version__, agent_tasks  # noqa: E402
from infergrade import llama_cpp_builds  # noqa: E402 - which llama-server a run fetches
from infergrade import paired_difference  # noqa: E402
from infergrade import kept_folder  # noqa: E402 - the folder for models, known by what it is
from infergrade import place_file  # noqa: E402
from infergrade import pinned_files  # noqa: E402 - where a fetched file goes beside other people's
from infergrade import split_model  # noqa: E402 - a model in several files
from infergrade import capability_index_at_once as at_once_measured  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_automation as automation  # noqa: E402
from infergrade import public_harness_bfcl as bfcl  # noqa: E402
from infergrade import public_harness_card_sampling as card_sampling  # noqa: E402
from infergrade import public_harness_escalate as escalate  # noqa: E402
from infergrade import public_harness_livecodebench as lcb  # noqa: E402
from infergrade import public_harness_queue as queue  # noqa: E402
from infergrade import public_harness_sandbox as sandbox  # noqa: E402
from infergrade import public_harness_scicode as scicode  # noqa: E402
from infergrade import public_harness_tau2 as tau2  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

# The name of the report's format. From candidate_2 on the rule is: any change to what a number in a report means, or to the
# report's shape, gets a new name, so that a reader made for the old rule says "newer format" and not "does not add up". A new
# index definition alone does not: a report names its definition and that file's sha256. candidate_2: the index's interval is
# put together from the rows' intervals, MRCR and SciCode carry Student's t, a pair's difference has `interval_from`, `level`
# and `questions` in place of `error`, the setup can name a customer, and a row of conversations carries what the lane saw of them.
# candidate_3: an index is also an estimate when its tier does not ask a counted component (`estimated`, `not_measured` and the new
# `tier_leaves_out`), where until then only the tier's own components were looked for. A row says what scores its floor
# (`floor_is`), a row of programs carries where they were tested and how they ended, a row can carry a second number of its
# benchmark (`also_reported`), the projected hours name what they lack, and `cut_off_much` names counted scores that the reply limit may decide.
# candidate_4: a score is measured, and beyond that verified or not (`measured`, `verified`, `not_verified` on a row, `verified` and
# `not_verified` on the index and on a pair of a comparison). A row's `regrade` says "matches" or "differs" only for a regrade that
# names this very report, and can say "of another run"; a regrade that differs says on how many (`regrade_differs_on`). Thinking
# text inside answers no longer takes a score out of the index at any share, so `counted` and the index mean something else for
# such a run: the row says the count and share, and `thinking_much` names the counted scores where the share is large.
# candidate_5: a comparison no longer refuses runs that differ in tier, panel, reply limit, customer, turns or sandbox. It names what
# differs (`notes`), leaves a component out of the differences (`components_left_out`) or pairs only the questions that both runs asked
# (a pair's `shared_questions`), so a pair's `index_difference` can be over fewer questions than either run's own index. Its `tier` is
# null for runs of several tiers, beside `tiers`. A row of a report carries `reply_budget`: how many replies reached an answer and how
# many ran out of tokens. The comparison's file carries this name too.
# candidate_6: three changes to what a number means. (a) A regrade that differs takes no score out of the index where the grading ran
# programs that the model wrote (LiveCodeBench, SciCode); that began while reports were still named candidate_5, so under
# that name `counted` can mean either. (b) A tau2 score holds the conversations that outgrew a context or came to nothing, as not passed, where one of
# them used to leave no score. (c) A score can stand with a few questions that have no grade, counted as not right. A row says so in
# `caveats`, with `score_if_all_right` as the most that the score could then have been, outside its interval; a row without a score can say
# why in `no_score`. `regrade` can be "contradicted", with `regrade_problem`: the report is not what its own saved files say, and its score is not counted.
# Added to candidate_6 before anything released read it, so without a new name: a row of LiveCodeBench has `grade_integrity`, what its
# grades are protected against (null for a run from before the lane said so), and a caveat `grades_not_protected` beside every score, whose
# count is all of its questions. And `without_a_grade.kinds` can name why a problem's own sandbox gave no grade.
# candidate_7, with the definition capability-index-v1.0-candidate.6: four changes to what a number means, and new parts. (a) Whether a row is
# counted can depend on how many questions the run asked of it: tau2 retail counts from 36 conversations on, and a run that asked fewer shows it
# (`too_few_to_count`, with `diagnostic` true and `counted` false in that run), so `tier_leaves_out` and `not_measured` can name a benchmark that
# the run did ask. (b) A row's `reply_limit` is the first of several where the limit escalates: `reply_ceiling` is the last, `escalation` holds what
# each limit gave, `cut_off` and `reply_budget.ran_out_of_tokens` then count the replies that ran out at the last limit asked, and `passed_within`
# is about each question's last reply. (c) The index has `questions`, `says_first` (at most three caveats, the ones a reader needs with the number)
# and `never_answered`; the report has `measured_on`. (d) `batch` is part of this format: a run that asked a batch no longer has a format name
# of its own, and its setup can name a `round`. The setup also holds `reply_ceilings` and `escalation`.
# Added to candidate_7 with the definition capability-index-v1.0-candidate.7, as new fields that change no earlier one: a row has
# `reply_limits_asked`, every limit it was asked with in order (one where nothing was asked again, also where the definition's tier
# asks once with its last limit), each of a row's `escalation.rungs` has `at_once` and, where that was decided for it, `at_once_chosen`,
# and the setup has `reply_ladders` and, in `escalation`, `one_limit_where_it_fits`. `reply_ceilings` is the last limit of the run's tier.
# Added with capability-index-v1.0-candidate.8, optional: the setup's `at_once` where the cards' memory decided how many questions were
# asked at once (`slots` is then the most), and a row's `at_once_chosen`, with the figures behind the row's own `slots`.
# Later under the same name: on Apple Silicon `at_once.chosen_by` is `this_macs_free_memory`, and `at_once_chosen` of a row and of its later rungs
# has the same `chosen_by` and in `memory` also `working_set_mib`, the most that Metal recommends for this Mac.
# Added to candidate_7 on the day it was first written, before anything read it, so without a new name: `extension`, a part of the report of its
# own. What the definition's extension holds (Terminal-Bench 2.1 and 4.1) has its rows there and not among `components`: each with `tasks`,
# `passed` and an interval, never in the index and in no category. A comparison's file has `extension` too, with the difference of each pair on
# the tasks that both runs asked.
# Added to candidate_7 in the same way, optional and read by nothing yet: `setup.model.source`, where the model file came from when
# that is known (`repository`, `revision`, `provider`). It is no part of what makes two runs the same setup: the file's sha256 is.
# Added in the same way: `setup.model.sampler_sent`, every sampler setting sent with a request, also those that the card does not name and
# that are therefore off. `sampler` stays what the card says. The lane's own record of each benchmark has it too, and `pool` compares that.
# Added with capability-index-v1.0-candidate.9: a row's `sampling`, where its replies were sampled (`ran_on`) and why (`because`), read from the
# server's log, and the setup's `sampling_on_card`, whether the run asked for the card.
# Since candidate.10 `because` can also be `the_models_sampler_has_top_k_or_a_penalty`, in both.
# Added with capability-index-v1.0-candidate.11, as new fields: the report's `asked_under`, the definition that the run was asked under, beside the
# index's own, which is the one it is read with; the setup's `definition`, where that is recorded; the index's `regrade_once_differed`; a row's
# `items_sha256`, `scoring_version`, `lane_sha256` and `model_sha256`, `disputed` where its grades are in doubt, `sandbox` for SciCode too, and `sampling`
# for agent tasks too. `earlier_regrade_differed_on` can stand on any benchmark's row, is null where the number is not known, and such a row is
# not verified (`regrade_once_differed`). Other reasons are `model_not_recorded` and `request_timeout_retry`. `sampling.counts_as` says with which runs a
# row's sampling is matched, and is part of what makes two runs the same setup: `as_the_processor`, `card_sampler_not_plain`, or null for none.
# Added with capability-index-v1.0-candidate.13, as new fields: a row's `reply_limits_count_as`, the last reply limit in tokens, by which runs are
# matched, beside the real `reply_limits_asked`. In a comparison's file each run has its own `index` and `scores`, a benchmark is left out only
# for the pairs that do not match on it, `components_used` are those that every pair is compared on, `pairs_tested` counts the pairs that are
# compared, `pairs_not_compared` names the others, and `index_column` says whether the table's indexes are each run's own.
# Added in the same way, as new fields that change no number: a row's `empty_replies`, how many of its replies came back with nothing or
# next to nothing, and with many of them the row's caveat `many_empty_replies`; the index's `empty_replies`, the counted benchmarks with
# many, and the same caveat in `says_first`. In a comparison's file each run has `many_empty_replies`, for every score in the table.
# Added with capability-index-v1.0-candidate.14, as a new field: `reasoning_history` on the rows of tau2 retail and SciCode, whether the model got
# its own earlier reasoning back (`sent`: all or none) and why (`because`, null for a run from before the lane recorded it, which sent none).
# Since capability-index-v1.0-candidate.15 tau2 retail's row has `sent`: harness_default, `resolves_to`: all, what the pinned harness does then,
# and `because`: null. A reader takes `resolves_to` where it stands, and `sent` otherwise.
# Since capability-index-v1.0-candidate.16 runs are matched by the whole of `reply_limits_asked`, in order. `reply_limits_count_as` is still the last
# limit and matches nothing by itself. In a comparison's file a note `reply_limit` has both lists as its `values`, and the note `reply_limits_asked` is gone.
# Added in the same way: the setup's `slots_given` (true) where --slots named the number, so that neither memory nor a measurement had a say.
# Added in the same way: a row's `at_once_chosen` can say `because`: fastest_measured and `chosen_by`: measured_on_this_machine, with the readings of
# that setup measurement in `measurement`, or in `measurement.not_measured` why there are none. It is part of nothing that makes two runs the same setup.
# Added in the same way, for a run that was asked with --one-queue: the setup's `one_queue` (true), and `one_queue` on the row of each benchmark that
# shared its server with others: the server's own figures of its replies. Such a row has no `wall_seconds` and no `tokens_per_second`, because its time
# overlaps with the others'. The report's `one_queue` has the time and the speed of all of them together.
# Added with capability-index-v0.2, as a new field: the setup's `asked_once` (true) where the run's tier names one reply limit alone. Every question
# was then asked once, on any machine, and runs that differ in how many were asked at once or in `one_queue` are one setup. Such a run has no
# `reply_ceilings`, `reply_ladders` or `escalation`. A row can have the caveat `reply_limit_not_the_definitions`.
# candidate_8: what a public result has to show (capability_index_evidence.py). In the setup, for every run and also where the values are the usual ones:
# `context_tokens` (by benchmark, what a place had by its server's own word), `kv_cache` (`k` and `v`, from the server's log, or null) with `kv_cache_by_benchmark`, `server_build` (the build
# that Runner's pin `expected`, the one that `ran`, and `pinned`), `sampling` (by benchmark, where the server sampled, its chain and settings), `reasoning_confirmed`
# (whether the server showed the level, and by what), `harnesses` (by benchmark, the packages that asked and graded) and `overrides`, a list of
# `name` and `value`, empty where nothing was set otherwise than the definition. `overrides` is absent, and `pinned` null, where the run did not record it. A row
# has its own `server` and `harness`. Since 2026-12-29, before anything read candidate_8, the setup's `one_queue`, `slots_given` and `asked_once` are true or false and `batch`,
# `at_once`, `customer`, `reasoning`, `terminal_bench_turns` and `model.source` null where there is none, and a run of a batch has its `round` also when that is 1. A report without one of these
# is of a folder that an earlier version began: there it is not known, and it does not mean false. New too: `time_per_task`, on each row and for the run. Nothing of candidate_7 is gone or means something else.
# `passed_by_question` on a row with a score: which of its questions passed, one character each in the order of the panel, see `by_question`.
# New where the model is split into several files, and nowhere else: `setup.model.split_manifest` in the place of its `sha256`, and `model_split_manifest_sha256` in the place of `model_sha256`.
# `publishable` is gone, which was false in every report before: it was written when no index report left the machine, and read as a promise that a run stays private.
# Nothing here read it. `experimental` stays: the index is, and its method can still change. Whether a run is public no field says (capability_index_job.for_the_hub).
VERSION = "infergrade.capability_index_run.candidate_8"
HF = "https://huggingface.co/"
_HF_FILE = re.compile(r"https://huggingface\.co/([A-Za-z0-9][\w.-]*)/([A-Za-z0-9][\w.-]*)/resolve/([^/?#]+)/[^?#]+")
_PUBLIC_FILE = re.compile(r"https://huggingface\.co/([A-Za-z0-9][\w.-]*)/([A-Za-z0-9][\w.-]*)/resolve/([0-9a-f]{40})/(?:[\w+-][\w.+-]*/)*[\w+-][\w.+-]*\.gguf", re.ASCII)


def model_source(url: Any) -> Optional[Dict[str, str]]:
    """Where a model file came from, when its address says so to anybody: the Hugging Face repository, the full commit and the repository's owner, who made this file (for a
    GGUF, the quantization). Only a public locator does: huggingface.co, a repository, a full commit and a GGUF file, and nothing beside them. A branch can point to another
    file tomorrow, and any other address can be private or carry a key. A file's name is no evidence of who made it."""
    found = _PUBLIC_FILE.fullmatch(url) if isinstance(url, str) else None
    return {"repository": "%s/%s" % found.group(1, 2), "revision": found.group(3), "provider": found.group(1)} if found else None


NOT_PUBLIC = {"locator": "not_public"}  # a setup's `model.source` for a file from any other address. The address itself stands nowhere
RECEIPTS, RECEIPT = ".infergrade-receipts", "infergrade.model_fetch.1"  # a folder of Runner's own among the files that it fetches, and what each of its receipts begins with


FOLDER_GONE = "the folder for models is gone, or another one is in its place, so nothing more was written. Connect its drive or put the folder back, and start again"
_kept: Optional[kept_folder.KeptFolder] = None  # the folder that this call writes models and servers into


@contextlib.contextmanager
def keeping(folder: kept_folder.KeptFolder) -> Iterator[kept_folder.KeptFolder]:
    """As long as this lasts nothing is written below this folder's path unless the very same folder is there. The experimental worker sets it when it
    claims a job. An error that comes of the folder's loss is said as that."""
    global _kept
    before, _kept = _kept, folder
    try:
        yield folder
    except (OSError, kept_folder.Gone) as error:
        with _says_which():
            folder.check()
            if isinstance(error, kept_folder.Gone):
                raise
        raise
    finally:
        _kept = before


@contextlib.contextmanager
def _says_which() -> Iterator[None]:
    try:
        yield
    except kept_folder.Gone as error:
        raise IndexError_("%s: %s" % (FOLDER_GONE, error)) from None


def _still_there(path: Path) -> bool:
    """Asked right before anything is written at this path. Whether a folder is kept. The path is in it then, or nothing is written at all."""
    if _kept is None:
        return False
    with _says_which():
        if not _kept.holds(path):
            raise kept_folder.Gone(str(path))
        _kept.check()
    return True


def _files_of(args: argparse.Namespace, beside: Path) -> kept_folder.KeptFolder:
    """The folder for the model and the server: the one that --files names, which has to be there, or Runner's own beside the run's folder.

    Whoever claimed a job keeps its folder already, and then there is no other one for the whole job. The name on the line is compared with the
    kept one as it is written: to look where it leads now would follow a link that was put in the folder's place."""
    if _kept is not None:
        with _says_which():
            if os.path.abspath(args.files or beside) != str(_kept.path):
                raise kept_folder.Gone(str(args.files or beside))
            if not _kept.to_be_made:
                _kept.check()
        return _kept
    path = (Path(args.files) if args.files else beside).resolve()
    folder = kept_folder.KeptFolder(path, own=not args.files)
    if args.files:
        try:
            folder.check()
        except kept_folder.Gone:
            raise IndexError_("there is no folder at %s. Make it, or name another one with --files" % path) from None
    return folder


def _receipt_at(files: Path, sha256: str) -> Path:
    return files / RECEIPTS / (sha256 + ".json")


def _receipt(files: Path, sha256: str) -> Optional[Dict[str, Any]]:
    """What Runner wrote of a download of this file: its receipt, empty where there is none, and None where something lies there that is none of Runner's."""
    place = _receipt_at(files, sha256)
    if place.parent.is_symlink() or place.is_symlink():
        return None
    if not os.path.lexists(place):
        return None if os.path.lexists(place.parent) and not place.parent.is_dir() else {}
    try:
        found = json.loads(place.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and found.get("receipt") == RECEIPT else None


def _write_receipt(files: Path, sha256: str, **what: Any) -> None:
    """Best effort: without a receipt a report says less, and nothing else changes. Never over something that is not Runner's."""
    if _receipt(files, sha256) is not None:
        with contextlib.suppress(OSError):
            place = _receipt_at(files, sha256)
            place.parent.mkdir(parents=not _still_there(place), exist_ok=True)
            _still_there(place)
            write_json_atomic(str(place), {"receipt": RECEIPT, "sha256": sha256, **what}, make_folder=False)


def _which_file(file: Path) -> Dict[str, Any]:
    """What tells this very file from a copy that somebody puts in its place."""
    seen = file.stat()
    return {"file": file.name, "size_bytes": seen.st_size, "inode": seen.st_ino, "modified_ns": seen.st_mtime_ns}


def source_of(model: Mapping[str, Any], file: Path, sha256: Optional[str], receipts: Optional[Path] = None) -> Optional[Dict[str, str]]:
    """The setup's `model.source`: where the file is from by its address, and in `known_from` how that is known.

    `stated`: a person said it of a file on this machine. `fetched`: this Runner downloaded this very file from that Hugging Face repository at that commit, by the receipt
    that it wrote when it had received and checked it. Without either there is no `known_from`: a file that was found may have come from anywhere, also where its bytes are
    the same. Runner's downloads never use a token. Nothing here checks a statement: a Hub can, by the file's digest and size. An address that is no public locator is not
    recorded, only that it is none (`NOT_PUBLIC`)."""
    if model.get(split_model.FIELD):  # fetched only where every part was. The receipts lie beside the set's own folder
        parts = model[split_model.FIELD]["parts"]
        each = [source_of({"url": part["url"]}, path, part["sha256"], file.parent.parent) for path, part in zip(split_model.beside(file, len(parts)), parts)]
        return next((one for one in each if one and "known_from" not in one), each[0])
    if not model.get("url"):
        return None
    found = model_source(model["url"])
    if not found:
        return dict(NOT_PUBLIC)
    if model.get("path"):
        return {**found, "known_from": "stated"}
    whole = {"state": "fetched", "url": model["url"], **_which_file(file)}
    receipt = _receipt(receipts or file.parent, str(sha256)) or {}
    return {**found, **({"known_from": "fetched"} if {key: receipt.get(key) for key in whole} == whole else {})}


def without_a_query(name: str) -> str:
    """A model file's name up to the first `?` or `#`: a key can stand behind either. A file of a person's own that has one of the two in its name loses a part of it in
    reports, which is the smaller harm."""
    kept = re.split(r"[?#]", name)[0].strip()
    return "model.gguf" if kept in ("", ".gguf") else kept  # a suffix alone is the end of an address, and no name


def label_from(name: str) -> str:
    """A short name for a model file that was given none."""
    return re.sub(r"[^a-z0-9._-]+", "-", Path(name).stem.lower()).strip("-.")[:64]


def without_a_key(model: Mapping[str, Any]) -> Dict[str, Any]:
    """A saved run's model as it may be reported. Earlier versions made the file's name from the whole address, and a label from that name."""
    file = model.get("file")
    kept = without_a_query(file) if isinstance(file, str) else file
    if file == kept:
        return dict(model)
    return {**model, "file": kept, **({"label": label_from(kept)} if model.get("label") == label_from(file) else {})}


NAMED = "model_names"  # in a folder's own record alone, never in a report: how the names of its model were made since the folder was begun
NAMED_BY_PATH = "infergrade.model_names.1"  # from the path of an address or of a file, or by a person


def names_known(setup: Mapping[str, Any]) -> bool:
    """Whether nothing of an address can stand in the names of a saved run's model: the folder was begun by a version that never takes a name from a whole address, or the names
    are the ones that Runner itself has for a file that it lists. A name does not show where it is from: the end of a query can look like any file. Continuing an older folder
    makes nothing known, because its earlier part keeps what it had."""
    model = setup["model"]
    listed = ({key: one.get(key) for key in ("label", "file", "sha256")} for one in MODELS.values())
    return setup.get(NAMED) == NAMED_BY_PATH or {key: model.get(key) for key in ("label", "file", "sha256")} in listed


def without_an_address(setup: Mapping[str, Any]) -> Dict[str, Any]:
    """The setup of an earlier version's folder without what an address left in it. The file's name was once taken from the whole address, with the key that a query can
    hold, and a source could name a branch."""
    model = without_a_key(setup["model"])
    held = model.get("source")
    if held and held.get("repository") and not re.fullmatch(r"[0-9a-f]{40}", str(held.get("revision"))):
        model["source"] = dict(NOT_PUBLIC)
    return {**{key: value for key, value in setup.items() if key != NAMED}, "model": model}


def _name_in(address: str) -> str:
    """The file's name in an address, without its query, its fragment and all else that is no name."""
    return without_a_query(Path(urllib.parse.unquote(urllib.parse.urlsplit(address).path)).name)


def _usable(address: Any) -> str:
    """An address that a model file can be fetched from. The refusal does not repeat it."""
    try:
        parts = urllib.parse.urlsplit(address if isinstance(address, str) else "")
        whole = parts.scheme in ("https", "http") and bool(parts.hostname) and (parts.port or True)
    except ValueError:
        parts, whole = None, False
    if not whole or parts is None or any(ord(mark) <= 32 or ord(mark) == 127 for mark in str(address)):
        raise IndexError_("the model file's url is no address that a file can be fetched from")
    if "@" in parts.netloc:
        raise IndexError_("the model file's url has a user name or a password in it. Runner fetches with neither, and does not write such an address anywhere. Take it out, or fetch the file yourself and name its path")
    return str(address)


def stated_source(link: Any) -> str:
    """A link that can say where a local file came from: one GGUF file at one commit."""
    found = _HF_FILE.fullmatch(link) if isinstance(link, str) else None
    if not model_source(link):
        raise IndexError_("the source of a local model file is a link such as https://huggingface.co/ORG/REPO/resolve/<40-digit commit>/FILE.gguf%s" % (
            ". %s is a branch or a tag, which can point to another file tomorrow: name the commit" % found.group(3) if found and not re.fullmatch(r"[0-9a-f]{40}", found.group(3)) else ""))
    return str(link)

# What is asked ---------------------------------------------------------------------------------------
# The index is data: runtime/capability_index/<index>.json names its categories, the benchmarks in each, whether each is
# counted or only shown, its limits and floor, and the panel each tier asks (scripts/capability_index_definition.py).
# A change to any of it is a new file and a new index name. `floor` is what a model scores without the skill, and
# `tokens_guess` what a small model wrote for one question when measured, or a guess where the definition says so.
# Everything below that names a benchmark reads it from here; `use` puts another definition in the place of all of it.
DEFINITION = definition.load()
INDEX = DEFINITION["index"]
COMPONENTS, TIERS, ON_REQUEST, RUN_ORDER, CATEGORIES, NOT_IN_THIS_RUN = definition.tables(DEFINITION)
CUSTOMER = DEFINITION.get("customer") or {}  # the fixed small model that plays the customer in tau2 conversations
TERMINAL_BENCH = "terminal-bench-2.1:"  # how its panel is written in a run's setup, before sample_12, sample_30, all or one task's name
LINUX_ONLY = "Terminal-Bench needs Linux on x86_64: its task containers are built for it"
THINKING_MUCH = 0.10  # above this share of answers with thinking text inside, the report says so beside the index itself. The score stays counted at any share
CONTRADICTED = "contradicted"  # what a row's `regrade` says when the regrade found that the report is not what its own saved files say
ANOTHER_RUN = "of another run"  # what a row's `regrade` says when the regrade in its folder does not name this report
CUT_OFF_MUCH = 0.10  # above this share of cut-off replies, the reply limit may decide the score
CUT_OFF_MOST = 0.25  # above this share in a counted component, the report says so beside the index itself, not only among the remarks
PROTOCOL = DEFINITION["protocol"]  # reference_v1: thinking on, the sampler from the model's card
PROMPT_ROOM = 8192  # context beside the reply, for the question and the chat template
LONG_PROMPT_MARGIN = 1.2  # a panel that records its lengths counts them with o200k_base; a model's own tokenizer may need more
REQUEST_SECONDS = 3600  # the longest silence of one request
LIMIT_STEPS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
NEVER_ANSWERED_MUCH = 0.10  # above this share of a counted benchmark's replies without an answer, the report says so with the index itself
EMPTY_MUCH = 0.10  # above this share of empty replies that no reply limit explains, a score carries a mark. In the runs of this index so far
# one benchmark's share was 44% and another's 67%, both in one run, and no other was above 8.3%, which was one task of twelve
NEXT_TO_NOTHING = 2  # tokens: a reply of so few is an end token, or one word before it
MANY_EMPTY = "many_empty_replies"
MOST_FIRST = 3  # how many caveats stand with the index number. The rest is under "Read before using a score"
BREAKDOWNS = {"server_exited", "harness_failed", "interrupted", "killed", "failed"}  # continue from the saved replies
MOST_BREAKDOWNS = 3  # attempts in one call: the first, and two that continue after a breakdown
FAMILY_ALPHA = 0.05  # what all the differences of one comparison may be wrong by together: each pair gets an equal share of it
STAYS_HERE = "Experimental. The run uploads nothing. Only a worker that took it as a Hub job, or `deliver`, sends the report, which can become public there."
SHARED_ONLY = ("Where two runs asked other panels of a benchmark, the index and the scores in the table are each run's own, over all the questions it asked, "
               "and the differences are over the questions that both asked. So such a difference is not the difference of the two numbers in the table")
NOT_MATCHED = "No benchmark was asked and graded under the same conditions in any two of these runs, so no difference is given and no run is named as higher"
NO_SHARED = "These runs share no counted component, so no difference is given and no run is named as higher"
OWN_INDEX = "The index column is each run's own index, over all that it counts, in the order given. It describes each run and ranks none"
FEW_SHARED = 100  # below this many shared questions a pair's verdict rests on a handful of answers, and the comparison says so
BUSY_MINUTES, BUSY_POLL = 30, 15  # how long to wait for another benchmark or model server to end, and how often to look
CUT_OFF_WORDS = "Such a score may measure stopping in time, not the benchmark's skill. It is part of this index."
THINKING_WORDS = "The harness grades that text as answer, so such a score can be off by that share. It is part of this index."
SANDBOXES = {sandbox.MACOS: "macOS's own sandbox", sandbox.LINUX: "Linux's own sandbox", sandbox.DOCKER: "a container without network"}


def use(found: Mapping[str, Any]) -> None:
    """Work with this definition of the index in place of the current one.

    The command itself never calls this: it runs, reports and compares by the current definition. It is here so that one
    definition is one argument: the tests of the adding up keep to an older file, which is never edited, and so do not
    change when a benchmark is replaced.
    """
    global DEFINITION, INDEX, COMPONENTS, TIERS, ON_REQUEST, RUN_ORDER, CATEGORIES, NOT_IN_THIS_RUN, CUSTOMER, PROTOCOL
    DEFINITION, INDEX, CUSTOMER, PROTOCOL = found, found["index"], found.get("customer") or {}, found["protocol"]
    COMPONENTS, TIERS, ON_REQUEST, RUN_ORDER, CATEGORIES, NOT_IN_THIS_RUN = definition.tables(found)
    capability_index_html.CATEGORIES, capability_index_html.NO_COUNTED = CATEGORIES, NOT_IN_THIS_RUN  # the page's names are the report's
    capability_index_html.STATE, capability_index_html.NAME = definition.state_words(found), definition.index_words(found)
    capability_index_html.COMPONENT_NAMES = {name: spec["name"] for name, spec in COMPONENTS.items()}
    capability_index_html.TIER_NAMES = {tier: definition.tier_name(found, tier) for tier in TIERS}


@contextlib.contextmanager
def working_by(wanted: Any) -> Iterator[None]:
    """Work with this index and put the earlier one back after, however it ends. Nothing changes without one.

    `wanted` is a name, as `--index` gives it, or a definition that was loaded before. Whoever has checked or shown a definition hands over
    that very one: a draft's file can change, and what is read from it a second time may be another."""
    before = DEFINITION
    try:
        if isinstance(wanted, str) and wanted and wanted != INDEX:
            use(definition.load(wanted))
        elif wanted and not isinstance(wanted, str) and wanted is not DEFINITION:
            use(wanted)
        yield
    finally:
        if DEFINITION is not before:
            use(before)


def named_index(words: Optional[Sequence[str]]) -> Optional[str]:
    """The index that a command line names. It is looked for before the line is parsed: which tiers and options there are depends on it.
    None where it names none, or one that is not here, which the parser or the command then says."""
    words = list(sys.argv[1:] if words is None else words)
    found = next((words[at + 1] if word == "--index" else word[8:] for at, word in enumerate(words) if word.startswith("--index=") or word == "--index" and at + 1 < len(words)), None)
    return found if found in definition.offered() and (definition.FOLDER / (found + ".json")).is_file() else None


def tier_here(setup: Mapping[str, Any]) -> str:
    """A saved run's tier by the name that the definition in use has for it. `standard` is 100 GPQA Diamond questions in candidate.16
    and 50 in v0.1, so the word alone does not say what was asked. Without a counterpart here the run keeps its own word."""
    asked = (setup.get("definition") or {}).get("index") or definition.LAST_CANDIDATE  # only a candidate's folder can lack it, and they name their tiers alike
    if asked == INDEX or not (definition.FOLDER / (str(asked) + ".json")).is_file():
        return setup["tier"]
    return definition.same_tier(definition.load(asked), setup["tier"], DEFINITION) or setup["tier"]


def tier_shown(tier: str) -> str:
    """What a person reads for a tier of the definition in use. What is stored and sent is its id."""
    return definition.tier_name(DEFINITION, tier)


def tier_as_asked(summary: Mapping[str, Any]) -> str:
    """A run's tier by the name it has in the index that the run was asked under, with that index: "Standard (v0.1-stable-ids)"."""
    asked = (summary.get("asked_under") or {}).get("index") or definition.LAST_CANDIDATE
    found = definition.load(asked) if (definition.FOLDER / (asked + ".json")).is_file() else DEFINITION
    tier = summary["setup"]["tier"]
    return "%s (%s)" % (definition.tier_name(found, definition.same_tier(DEFINITION, tier, found) or tier), migrate.short(asked))


def of_a_draft(summaries: Sequence[Mapping[str, Any]]) -> bool:
    """Whether these runs were asked under several indexes and one is v0.2 or a draft of it. A tier's name alone then says too little."""
    asked = {(summary.get("asked_under") or {}).get("index") for summary in summaries}
    return len(asked) > 1 and bool(asked & {definition.V02, *definition.DRAFTS})


def places(folders: Sequence[Path]) -> List[str]:
    """What tells several run folders apart: their names, or as much of their paths as it takes. A worker's runs all lie in a folder `index`."""
    for depth in range(1, max((len(folder.parts) for folder in folders), default=1) + 1):
        found = ["/".join(folder.parts[-depth:]) for folder in folders]
        if len(set(found)) == len(set(folders)):
            return found
    return [str(folder) for folder in folders]


def run_names(folders: Sequence[Path], summaries: Sequence[Mapping[str, Any]]) -> List[str]:
    """What each run is called where several stand together: its model's label. Runs that share one also carry what tells them apart.

    That is the index that each was asked under, then its tier, how it was asked to think, its batch, its machine and at last its folder, which is
    what a person typed. Each is
    taken in this order only where it tells something apart, and no more of them than it takes until every name is another."""
    labels = [summary["setup"]["model"]["label"] for summary in summaries]
    where, names = places(folders), list(labels)

    def told(at: int) -> List[str]:
        setup, asked = summaries[at]["setup"], summaries[at].get("asked_under") or {}
        batch = "batch %s%s" % (setup["batch"], " asked %d times" % setup["round"] if setup.get("round", 1) > 1 else "") if setup.get("batch") else "no batch"
        machine = setup.get("machine") or {}
        return [migrate.short(asked.get("index") or "index not recorded"), tier_as_asked(summaries[at]).rsplit(" (", 1)[0], level_words(level_of(setup)), batch,
                " and ".join(gpu["name"] for gpu in machine.get("gpus") or []) or machine.get("chip") or machine.get("system") or "machine not recorded", where[at]]

    for label in {label for label in labels if labels.count(label) > 1}:
        group = [at for at, one in enumerate(labels) if one == label]
        known, taken = {at: told(at) for at in group}, []
        for number in range(6):
            apart = len({tuple(known[at][part] for part in taken) for at in group})
            if apart == len(group):
                break
            if len({tuple(known[at][part] for part in [*taken, number]) for at in group}) > apart:
                taken.append(number)
        for place, at in enumerate(group, 1):  # one folder named twice is told apart by its place alone
            names[at] = "%s (%s)" % (label, ", ".join([known[at][part] for part in taken] + ([] if len({tuple(known[one][part] for part in taken) for one in group}) == len(group) else ["run %d" % place])))
    return names


def tiers_of_drafts(names: Sequence[str], summaries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """For a pool: each run's tier with its index, where they were asked under several and one is a draft. Nothing otherwise."""
    return {"tiers": {name: tier_as_asked(summary) for name, summary in zip(names, summaries)}} if of_a_draft(summaries) else {}


def add_extras(args: argparse.Namespace) -> None:
    """--extras NAME or NAME=SIZE, with commas between them: the same as each one's own option, which this sets."""
    offered = {one["component"]: DEFINITION["on_request"][one["component"]] for one in (DEFINITION.get("extras") or {}).get("choose", ())}
    for word in filter(None, (word.strip() for word in (getattr(args, "extras", None) or "").split(","))):
        name, _, size = word.partition("=")
        if name not in offered:
            raise IndexError_("unknown extra: %s. There are: %s" % (name, ", ".join(offered)))
        if COMPONENTS[name].get("agent"):
            args.extension = [*(args.extension or []), agent_prefix(name) + (size or DEFINITION["extension"]["components"][name]["samples"][0])]
        elif "panels" in offered[name]:
            if size and size not in offered[name]["panels"]:
                raise IndexError_("the extra %s takes one of: %s" % (name, ", ".join(offered[name]["panels"])))
            setattr(args, flag_of(name), size or next(iter(offered[name]["panels"])))
        elif size:
            raise IndexError_("the extra %s has one size" % name)
        else:
            setattr(args, flag_of(name), True)


def expected() -> List[str]:
    """The counted components that the index is meant to hold: every one that some tier asks. One that runs only on request is not."""
    return [name for name, spec in COMPONENTS.items() if not spec.get("diagnostic") and any(name in panels for panels in TIERS.values())]


def agent_benchmark(component: str) -> str:
    """Which set of agent tasks a component asks: Terminal-Bench 2.1 where a definition names none, as every definition before the extension."""
    return COMPONENTS[component].get("benchmark") or agent_tasks.BENCHMARKS[0]


def agent_prefix(component: str) -> str:
    """How an agent component's panel is written in a run's setup, before the name of its sample or task: terminal-bench-4.1:sample_6."""
    return agent_benchmark(component) + ":"


def agent_pins(component: str) -> Dict[str, Any]:
    """The pinned task list of an agent component's benchmark."""
    name = agent_benchmark(component)
    return agent_tasks.load_tasks() if name == agent_tasks.BENCHMARKS[0] else agent_tasks.load_tasks(name)


def agent_tasks_of(component: str, panel: str) -> List[Dict[str, Any]]:
    return agent_tasks.chosen_tasks(agent_pins(component), panel[len(agent_prefix(component)):])


def agent_seconds(component: str, panel: str) -> int:
    """The time an agent component's tasks may take, by their own limits: each task's time for the agent, cut to the benchmark's cap
    here (an hour a task for Terminal-Bench 4.1), and for its tests, and a quarter more for images and containers."""
    pins = agent_pins(component)
    cap = pins.get("agent_seconds_per_task")
    return int(1.25 * sum(min(task["agent_seconds"], cap or task["agent_seconds"]) + task["verifier_seconds"] for task in agent_tasks_of(component, panel)))


def extension_names() -> List[str]:
    """The components of the definition's extension: asked on request, reported in a place of their own, never in the index."""
    return [name for name, spec in COMPONENTS.items() if spec.get("extension")]


def too_few(component: str, panel: str) -> bool:
    """Whether this panel asks fewer questions of a benchmark than it counts from: tau2 retail's 12 conversations of the quick tier.
    Such a run asks and shows the benchmark, and its index is without it."""
    least = COMPONENTS[component].get("counted_from")
    try:
        return bool(least) and size_of(component, panel) < least
    except lane.HarnessError:  # a panel that this copy of Runner does not have: the row says so itself
        return False


def counts(component: str, panel: Optional[str]) -> bool:
    """Whether a run that asks this panel of a component can count it: it is no diagnostic, and the panel is large enough."""
    return not COMPONENTS[component].get("diagnostic") and not (panel is not None and too_few(component, panel))


def lane_escalates() -> bool:
    """Whether this copy of the lane asks again, with a larger limit, a reply that ran out. It does from the version that has
    `public_harness_escalate`; an older lane refuses a request that names an escalation. A function, so that the fallback
    to one fixed limit can be tried where the lane does escalate."""
    try:
        importlib.import_module("infergrade.public_harness_escalate")
    except ImportError:
        return False
    return True


# What a reply to a re-ask is, in a few words for a row: the lane's own verdict for the run, never the setup's word alone.
RE_ASKS = {"continued": "re-asks continued", "asked_again": "re-asks are new draws"}


# ---- The one place where the index hands escalating reply limits to the lane ---------------------------------------------------
# The fields are the lane's (its `public_harness_escalate`): `limits.output_tokens_per_item` is the first limit, `escalation` names
# the last one and the factor between two, `server.context_tokens` is sized for the first limit and the lane adds the difference for
# each later one, and `limits.total_output_tokens` and `limits.wall_seconds` are for all limits together. Where this copy of the
# lane does not escalate yet, the request stays one with a fixed limit, and the run's setup and report say so.
# `ladder` names every limit, for a tier whose definition lists them; `ceiling` alone is the last one, reached by the factor.
def with_escalation(request: Dict[str, Any], component: str, first: int, ceiling: Optional[int], count: int, ladder: Optional[List[int]] = None) -> Dict[str, Any]:
    if ladder and len(ladder) > 1 and lane_escalates():
        request["escalation"] = {"ceiling_tokens": ladder[-1], "limits": list(ladder)}
        # A reply that never ends is asked at every limit.
        request["limits"]["total_output_tokens"] = min(50_000_000, (count + 8) * sum(ladder))
        return request
    if not ceiling or ceiling <= first or not lane_escalates():
        return request
    factor = (DEFINITION.get("reply_limits") or {}).get("factor", 2)
    request["escalation"] = {"ceiling_tokens": ceiling, "factor": factor}
    # A reply that never ends is asked at every limit: first, first x factor, ... and the ceiling. Their sum is under twice the ceiling.
    request["limits"]["total_output_tokens"] = min(50_000_000, (count + 8) * 2 * ceiling)
    return request


def flag_of(name: str) -> str:
    """How the command line's parser names the option that brings a component on request: --tool-use-diagnostic is tool_use_diagnostic."""
    return DEFINITION["on_request"][name]["flag"].split()[0].lstrip("-").replace("-", "_")

# Models with a pinned file and the sampler their card names. Any other model comes as a JSON file, see the guide.
MODELS: Dict[str, Dict[str, Any]] = {
    "lfm3-1.7b": {
        "label": "lfm3-1.7b-q4_k_m", "file": packet.MODEL["file"], "bytes": packet.MODEL["size_bytes"], "sha256": packet.MODEL["sha256"],
        "url": packet.MODEL["url"], "cards": "0",
        "sampler": {"settings": {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1},
                    "source": HF + "LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/README.md"}},
    "spark-x2.6-4b": {
        "label": "spark-x2.6-4b-q4_k_m", "file": "Spark-X2.6-4B-Q4_K_M.gguf", "bytes": 2600225280,
        "sha256": "4a4bc916769115e091a3c3703b61d68be382845284a5d316657c2b9e9ca32c6a", "cards": "0",
        "url": HF + "Xylolabs/Spark-X2.6-4B-GGUF/resolve/51c4cb98f8a6177c32de8b520625a9e566fa5cdd/Spark-X2.6-4B-Q4_K_M.gguf",
        # Top-k is off because its makers say so: top_k=0 and -1 in the card, -1 in generation_config.json and in this GGUF file.
        # llama-server is slow without one, with many questions at once. That is no reason to send another value.
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
                    "source": HF + "XHToken/Spark-X2.6-4B/blob/12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"},
        "reasoning": {"switch": True, "levels": ["low", "high"], "source": HF + "XHToken/Spark-X2.6-4B/blob/12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"}},
    "minicpm5-15b-a2.5b": {
        "label": "minicpm5-15b-a2.5b-q4_k_m", "file": "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", "bytes": 9115883936,
        "sha256": "658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523", "cards": "0",
        "url": HF + "openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/b88a7997e986940c7c55bb6f584ff73d2322ae66/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0},
                    "source": HF + "openbmb/MiniCPM5-15B-A2.5B/blob/060a32668a2363f99451509bac436c103e7c5268/README.md"},
        # Its card names other settings for general tasks without thinking.
        "reasoning": {"switch": True, "levels": [], "source": HF + "openbmb/MiniCPM5-15B-A2.5B/blob/060a32668a2363f99451509bac436c103e7c5268/README.md",
                      "off_settings": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}}},
    "ornith-1.5-35b-a3b": {
        "label": "ornith-1.5-35b-a3b-q4_k_m", "file": "Ornith-1.5-35B-Q4_K_M.gguf", "bytes": 21713463040,
        "sha256": "42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f", "cards": "0,1",
        "url": HF + "ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/12393612fd4f730ff5aadc23e9b8f9648aa49ceb/Ornith-1.5-35B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                    "source": HF + "ornith-ai/Ornith-1.5-35B-A3B/blob/10fbf86fed7ecee4a061f8b499a618f46001cac1/README.md"},
        # Its card says that it thinks by default and names no levels. The switch is the one of its chat template.
        "reasoning": {"switch": True, "levels": [], "source": HF + "ornith-ai/Ornith-1.5-35B-A3B/blob/10fbf86fed7ecee4a061f8b499a618f46001cac1/chat_template.jinja"}},
    # The shortlist of 29 December 2026. Digests and sizes are the ones that Hugging Face lists for each file at its revision, samplers are the makers' own, and the
    # levels are those that the maker's card or template names. What was read of each template is the maker's published one at the pinned revision and what Hugging Face shows of one
    # GGUF in the repository, which need not be the file named here. Nobody has read it out of the file that a run uses. What counts is the proof that each run asks of the pinned server.
    "minico-m2.1-1.7b": {
        "label": "minico-m2.1-1.7b-q4_k_m", "file": "Minico-M2.1-1.7B-Q4_K_M.gguf", "bytes": 1099628736,
        "sha256": "0e6f36d8107d553932ed56c4b5f8d045e5b0981dfc3f20b07569d136f04240db", "cards": "0",
        "url": HF + "Mincofficial/Minico-M2.1-1.7B-GGUF/resolve/6be0a2d192e956ad2137a7c339e837c1c6c14c57/Minico-M2.1-1.7B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "min_p": 0.05},
                    "source": HF + "Mincofficial/Minico-M2.1-1.7B/blob/5da5765a1c6f0e61ff2900a25513aa1c34467612/README.md"},
        # It cannot be asked without thinking: its template turns enable_thinking=false into the level low. The prompt says "high" for medium and "max" for high.
        "reasoning": {"switch": True, "levels": ["low", "medium", "high"], "no_off": "low", "source": HF + "Mincofficial/Minico-M2.1-1.7B/blob/5da5765a1c6f0e61ff2900a25513aa1c34467612/chat_template.jinja"}},
    "sage-a1.5-27b": {
        "label": "sage-a1.5-27b-q4_k_m", "file": "InternScience_Sage-A1.5-27B-Q4_K_M.gguf", "bytes": 17376833728,
        "sha256": "5d013bc0a4f2776321fb82e69faea9760121b3133bb4312d6f6ca9ff5f43d92c", "cards": "0",
        "url": HF + "bartowski/InternScience_Sage-A1.5-27B-GGUF/resolve/d02ca081bfba00552d0ae693399d280b481f4816/InternScience_Sage-A1.5-27B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0},
                    "source": HF + "InternScience/Sage-A1.5-27B/blob/9d673b308dc18ff7d645159b3e3a6102974c3666/README.md"},
        # Its template has these three levels and no "high".
        "reasoning": {"switch": True, "levels": ["low", "medium", "xhigh"], "source": HF + "InternScience/Sage-A1.5-27B/blob/9d673b308dc18ff7d645159b3e3a6102974c3666/chat_template.jinja"}},
    # The card recommends no sampler. These are the settings of its own evaluation, which it ran at the level high, and `sampler_is` says so where a run shows its sampler.
    "llm-jp-4.2-8b-thinking": {
        "sampler_is": "the maker's evaluation settings, because its card recommends no sampler",
        "label": "llm-jp-4.2-8b-thinking-q4_k_m", "file": "llm-jp-4.2-8b-thinking-Q4_K_M.gguf", "bytes": 5499921408,
        "sha256": "4eed346a5cea7985be814051375852179cfc7f4afbb1ebf5eb30ecea2df6a6ef", "cards": "0",
        "url": HF + "llm-jp/llm-jp-4.2-8b-thinking-GGUF/resolve/65a67ffcb6a89e8227fde913a473d7eeb86db184/llm-jp-4.2-8b-thinking-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 0.8, "top_p": 1.0, "top_k": 64},
                    "source": HF + "llm-jp/llm-jp-4.2-8b-thinking/blob/505077473272386be3de44eea539cb3fbda72dc3/README.md"},
        # The template takes any word as the level. The maker names two: medium, its default, and high, in the card. It ignores enable_thinking=false and asks at its default.
        "reasoning": {"switch": True, "levels": ["medium", "high"], "no_off": "medium", "source": HF + "llm-jp/llm-jp-4.2-8b-thinking/blob/505077473272386be3de44eea539cb3fbda72dc3/README.md"}},
    # The card has top_k=-1, which it calls disabled. That is 0 here.
    "cascade-3-30b-a3b": {
        "label": "cascade-3-30b-a3b-q4_k_m", "file": "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf", "bytes": 24725747968,
        "sha256": "03a38c83897fe361cd2f30dd0e53c86dcbe76049191f590ef5c2ab279415501a", "cards": "0,1",
        "url": HF + "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
                    "source": HF + "nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md"}},
    "cascade-3-30b-a3b-q4_0": {
        "label": "cascade-3-30b-a3b-q4_0", "file": "Nemotron-Labs-Cascade-3-30B-A3B-Q4_0.gguf", "bytes": 18272333056,
        "sha256": "5cbf353d79c5ce80c30d2ff8b55024e7f7f0391c7cdf233e061ec053b658c3c9", "cards": "0,1",
        "url": HF + "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5/Nemotron-Labs-Cascade-3-30B-A3B-Q4_0.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
                    "source": HF + "nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md"}},
    "muse-glimmer-1.5-30b": {
        "label": "muse-glimmer-1.5-30b-q4_k_m", "file": "Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "bytes": 17306348160,
        "sha256": "70c3bdbb72b581b457ec7b53199b9a6411f857f9212faa4c6ae908d302cf3b32", "cards": "0,1",
        "url": HF + "bartowski/Muse-Glimmer-1.5-30B-GGUF/resolve/3c3ccdaf7ac7a143554f67852ad2979e7ceb3733/Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "source": HF + "meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/README.md"},
        # Its template ignores enable_thinking=false and asks at its default, xhigh.
        "reasoning": {"switch": True, "levels": ["low", "medium", "high", "xhigh"], "no_off": "xhigh", "source": HF + "meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/README.md"}},
    # For agents and tools the card names temperature 1.0. The settings here are its own for everything else, with and without thinking.
    "nanbeige4.3-3b": {
        "label": "nanbeige4.3-3b-q4_k_m", "file": "Nanbeige4.3-3B-Q4_K_M.gguf", "bytes": 2793675360,
        "sha256": "13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8", "cards": "0",
        "url": HF + "Nanbeige/Nanbeige4.3-3B-GGUF/resolve/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                    "source": HF + "Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/README.md"}},
    "qwen4-35b-a3b": {
        "label": "qwen4-35b-a3b-q4_k_m", "file": "Qwen4-35B-A3B-Q4_K_M.gguf", "bytes": 37308182816,
        "sha256": "e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7", "cards": "0,1",
        "url": HF + "bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0},
                    "source": HF + "Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md"},
        "reasoning": {"switch": True, "levels": ["low", "high", "xhigh"], "source": HF + "Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md",
                      "off_settings": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}}},
    "qwen4-35b-a3b-q3_k_m": {
        "label": "qwen4-35b-a3b-q3_k_m", "file": "Qwen4-35B-A3B-Q3_K_M.gguf", "bytes": 29715747104,
        "sha256": "e36621e05ecf7f35b40ed0b774fed9a0875f7862956842c3b3cb22fe2899b713", "cards": "0,1",
        "url": HF + "bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-Q3_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0},
                    "source": HF + "Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md"},
        "reasoning": {"switch": True, "levels": ["low", "high", "xhigh"], "source": HF + "Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md",
                      "off_settings": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}}},
    # No `reasoning`: its published template has no level and no switch. It thinks by itself. To confirm that, both files need `fixed`: the prompt of one user message `x`, rendered by the
    # pinned server from the very file, and that file's template digest. Nobody has read them yet, so `one_prompt` says what a run of them is until then. With `fixed` it goes.
    "flint-1.1": {
        "one_prompt": "not_read",
        "label": "flint-1.1-q4_k_m", "file": "Flint-v1.1-Q4_K_M.gguf", "bytes": 23387911136,
        "sha256": "fc382a81e3be5b848eb2d38e90037ee334ec3f7ffcaaffef2988f858ca09c637", "cards": "0,1",
        "url": HF + "ggml-org/Flint-v1.1-GGUF/resolve/1b02bc87634fcb7d93250afdd9f4303f7aa118c8/Flint-v1.1-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                    "source": HF + "RecursiveSI/flint-v1.1/blob/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469/README.md"}},
    "flint-1.1-ud-q3_k_xl": {
        "one_prompt": "not_read",
        "label": "flint-1.1-ud-q3_k_xl", "file": "flint-v1.1-UD-Q3_K_XL.gguf", "bytes": 18544260864,
        "sha256": "33a03fc567d6eacfa94445c7f2b6cdd6f08c982e5a653b494b9f72b0647381a3", "cards": "0,1",
        "url": HF + "unsloth/flint-v1.1-GGUF/resolve/3a53d35c54c9cc25c24d535df4d262e10ab04b33/flint-v1.1-UD-Q3_K_XL.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                    "source": HF + "RecursiveSI/flint-v1.1/blob/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469/README.md"}},
    "ternary-bonsai-2.5-27b": {
        "label": "ternary-bonsai-2.5-27b-q2_0", "file": "Ternary-Bonsai-2.5-27B-Q2_0.gguf", "bytes": 7673194848,
        "sha256": "84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa", "cards": "0",
        "url": HF + "prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-Q2_0.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0},
                    "source": HF + "prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md"},
        # The template also takes low. The card says that this model does not support it.
        "reasoning": {"switch": True, "levels": ["medium", "xhigh"], "source": HF + "prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md",
                      "off_settings": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}}},
    "nemotron-3.5-bolt-e2b": {
        "label": "nemotron-3.5-bolt-e2b-q4_k_m", "file": "Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf", "bytes": 4094252352,
        "sha256": "ca72b685d193c997f7a118aa00d95bf82b6ca69de7b91e540b4b602ac570c014", "cards": "0",
        "url": HF + "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/resolve/2d9e14bfc11f514814d65fd3c1f7126ded6cc524/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95},
                    "source": HF + "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/blob/2d9e14bfc11f514814d65fd3c1f7126ded6cc524/README.md"},
        # Its template does not think unless enable_thinking says so, which each request does. The sampler is the same both ways.
        "reasoning": {"switch": True, "levels": [], "source": HF + "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/blob/2d9e14bfc11f514814d65fd3c1f7126ded6cc524/README.md"}},
    # More files, listed on 30 December 2026. What was read of each template is the one in the header of the very file named here, at its pinned revision. The proof that each run asks of the
    # pinned server counts here too.
    # Its card names the levels low and xhigh. Its template has high as well. The card names no other settings for thinking turned off.
    "agent-venus-35b-a3b": {
        "label": "agent-venus-35b-a3b-q4_k_m", "file": "Agent-Venus-35BA3B-Q4_K_M.gguf", "bytes": 36129599648,
        "sha256": "51d618c055229bc676eeb3c4f5837daa48d8acd452f167988a327bdc9dd8d3a3", "cards": "0,1",
        "url": HF + "bartowski/Agent-Venus-35BA3B-GGUF/resolve/c851f85043b1b617f42638578c31ad9e7c210896/Agent-Venus-35BA3B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                    "source": HF + "inclusionAI/Agent-Venus-35BA3B/blob/f9604f120965577fa23fd3197cc1bd4ceaa011bd/README.md"},
        "reasoning": {"switch": True, "levels": ["low", "high", "xhigh"], "source": HF + "inclusionAI/Agent-Venus-35BA3B/blob/f9604f120965577fa23fd3197cc1bd4ceaa011bd/tokenizer-compat/chat_template.jinja"}},
    # At Q4 this model does not fit on two 24 GB cards. This file at 2 bits is one that leaves them room for a context.
    "nemochonk-nano-95b-a7b-ud-q2_k_xl": {
        "label": "nemochonk-nano-95b-a7b-ud-q2_k_xl", "file": "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf", "bytes": 38325811744,
        "sha256": "fd09188dc98e3e33729367362be9d7287440c0c5a727de7b8f621d54efbad329", "cards": "0,1",
        "url": HF + "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
                    "source": HF + "mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/README.md"},
        # The template in the file ignores enable_thinking=false and asks at its default, high.
        "reasoning": {"switch": True, "levels": ["low", "high", "max"], "no_off": "high", "source": HF + "mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/README.md"}},
    # A smaller file of muse-glimmer-1.5-30b, from the same revision, with the same template and on the same cards, so that the two differ in the quantization alone.
    "muse-glimmer-1.5-30b-q3_k_m": {
        "label": "muse-glimmer-1.5-30b-q3_k_m", "file": "Muse-Glimmer-1.5-30B-Q3_K_M.gguf", "bytes": 13962543488,
        "sha256": "470939b115ebd3f2da574d9af60a678abeea1a20ca9361d55efc34621d51d190", "cards": "0,1",
        "url": HF + "bartowski/Muse-Glimmer-1.5-30B-GGUF/resolve/3c3ccdaf7ac7a143554f67852ad2979e7ceb3733/Muse-Glimmer-1.5-30B-Q3_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "source": HF + "meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/README.md"},
        "reasoning": {"switch": True, "levels": ["low", "medium", "high", "xhigh"], "no_off": "xhigh", "source": HF + "meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/README.md"}},
    # The settings are those of its card's one example. The card says nothing of thinking. The switch is the one of its chat template, which thinks by default.
    "openfrognano-4b": {
        "label": "openfrognano-4b-q4_k_m", "file": "Tiiny_OpenFrogNano-4B-Q4_K_M.gguf", "bytes": 2736583328,
        "sha256": "f7768dcff3b1ae2db82f111a6d3495a63f0b06811c902ddd1e3f2d3f52717745", "cards": "0",
        "url": HF + "bartowski/Tiiny_OpenFrogNano-4B-GGUF/resolve/fda227e0ccd4001a834356b3fa1503e922532ed0/Tiiny_OpenFrogNano-4B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 0.6, "top_p": 1.0},
                    "source": HF + "Tiiny/OpenFrogNano-4B/blob/6d2660ad59487fbbef8dcf4d04ddcfb427e0f2af/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "Tiiny/OpenFrogNano-4B/blob/6d2660ad59487fbbef8dcf4d04ddcfb427e0f2af/chat_template.jinja"}},
    # Both MedGemma 2 files were tuned for medicine. Their templates do not think unless enable_thinking says so, which each request does. The sampler is the same both ways.
    "medgemma-2-26b-a4b": {
        "label": "medgemma-2-26b-a4b-q4_k_m", "file": "medgemma-2-26B-A4B-it-Q4_K_M.gguf", "bytes": 16392451136,
        "sha256": "b2fcdd1cb5c8f7d78b6996969840f0a189575258ebf9c7a27962391a37b722b9", "cards": "0",
        "url": HF + "ggml-org/medgemma-2-26B-A4B-it-GGUF/resolve/81e8c820099d82ce84cdc907dcc9618f9749e976/medgemma-2-26B-A4B-it-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "source": HF + "google/medgemma-2-26B-A4B-it/blob/7b3cfd24a9016d61812993108993b225c840f38e/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "google/medgemma-2-26B-A4B-it/blob/7b3cfd24a9016d61812993108993b225c840f38e/README.md"}},
    "medgemma-2-e4b": {
        "label": "medgemma-2-e4b-q4_k_m", "file": "medgemma-2-E4B-it-Q4_K_M.gguf", "bytes": 5648984352,
        "sha256": "dd1faa93f7ad4c163101340870d38a33d16d1006701290d96fc515fe5341da6f", "cards": "0",
        "url": HF + "ggml-org/medgemma-2-E4B-it-GGUF/resolve/4f44cb925ca052cb7152d759c0edfcfea68a6116/medgemma-2-E4B-it-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "source": HF + "google/medgemma-2-E4B-it/blob/394ee9f08c07a240872abc64a7b63e0bb8cbc13b/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "google/medgemma-2-E4B-it/blob/394ee9f08c07a240872abc64a7b63e0bb8cbc13b/README.md"}},
    # Its template does not think unless enable_thinking says so. The card wants it on.
    "apriel-agent-26b-a4b": {
        "label": "apriel-agent-26b-a4b-q4_k_m", "file": "Apriel-Agent-26B-A4B-Preview-Q4_K_M.gguf", "bytes": 17724680544,
        "sha256": "39ea0522e219a87daec8baaa0bc93fdf0ea85ec087449459cb6cde83747e0984", "cards": "0",
        "url": HF + "Xylolabs/Apriel-Agent-26B-A4B-Preview-GGUF/resolve/556845f2ee89d5136dde8919b3821d831a623a8b/Apriel-Agent-26B-A4B-Preview-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "source": HF + "ServiceNow-AI/Apriel-Agent-26B-A4B-Preview/blob/744fa2d243bc242d217e595352ecb8040f4f8838/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "ServiceNow-AI/Apriel-Agent-26B-A4B-Preview/blob/744fa2d243bc242d217e595352ecb8040f4f8838/README.md"}},
    "s5-nano": {
        "label": "s5-nano-q4_k_m", "file": "S5-nano-Q4_K_M.gguf", "bytes": 2783446688,
        "sha256": "c7040c0770c427d06eb22643e41f061a1bc30e267f07dbcad5a9861b4564003b", "cards": "0",
        "url": HF + "maritaca-ai/S5-nano-GGUF/resolve/75b83a53e0e6d6e2617434ea0a31d153904c72ee/S5-nano-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0},
                    "source": HF + "maritaca-ai/S5-nano/blob/fe3a3581c33cb22917770ef1987b7c6e30929425/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "maritaca-ai/S5-nano/blob/fe3a3581c33cb22917770ef1987b7c6e30929425/README.md",
                      "off_settings": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}}},
    # Second files of three models above, listed on 1 January 2027. Each is of the same repository and revision as the file listed before it, and is asked with the same settings. The headers
    # of both files were read at that revision: they have the same template, sampler keys, context length and architecture.
    # By its card the file at Q4_K_M was trained further for its quantization and this one was not. So the two differ in more than the quantization. Its header calls itself Q4_K_M, and its
    # tensors are Q8_0.
    "nanbeige4.3-3b-q8_0": {
        "label": "nanbeige4.3-3b-q8_0", "file": "Nanbeige4.3-3B-Q8_0.gguf", "bytes": 4434786912,
        "sha256": "ce7e36fe9782fbe45d960d3dcca0fce46026b7cffdc7c209ddb8b10b75aad097", "cards": "0",
        "url": HF + "Nanbeige/Nanbeige4.3-3B-GGUF/resolve/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q8_0.gguf",
        "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                    "source": HF + "Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/README.md"}},
    "cascade-3-30b-a3b-q8_0": {
        "label": "cascade-3-30b-a3b-q8_0", "file": "Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf", "bytes": 33585503488,
        "sha256": "82900b52e767786fe6511b198df0c92202a45fbec642801479dcbc16b4f69537", "cards": "0,1",
        "url": HF + "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
                    "source": HF + "nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md"},
        "reasoning": {"switch": True, "levels": [], "source": HF + "nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md"}},
    # The file's own header has the sampler of its card: temperature 1.0, top_p 1.0, min_p 0.005. Its template takes low, high and max, asks at high where no level is named, and ignores
    # enable_thinking=false. The card's default is high too. The reviewed setting is the one of the file at UD-Q2_K_XL: max, the highest level that the card names, which the server is started at.
    "nemochonk-nano-95b-a7b-ud-iq2_xxs": {
        "label": "nemochonk-nano-95b-a7b-ud-iq2_xxs", "file": "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "bytes": 26760020512,
        "sha256": "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839", "cards": "0,1",
        "url": HF + "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
                    "source": HF + "mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/README.md"},
        "reasoning": {"switch": True, "levels": ["low", "high", "max"], "no_off": "high", "source": HF + "mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/README.md"}},
}


evidence.SAMPLER_IS.update({one["sha256"]: (one["sampler"]["settings"], one["sampler_is"]) for one in MODELS.values() if "sampler_is" in one})


class IndexError_(RuntimeError):
    """The message is for the person at the terminal."""


# Machine and files -------------------------------------------------------------------------------------

def accelerator() -> str:
    system, machine = platform.system(), platform.machine()
    if system == "Darwin" and machine == "arm64":
        return "metal"
    if system == "Linux" and machine == "x86_64":
        return "cuda" if packet.command_output("nvidia-smi", "--query-gpu=index", "--format=csv,noheader").strip() else "cpu"
    raise IndexError_("this command runs on Linux x86_64 and on Apple Silicon Macs")


RUNTIMES = {kind: llama_cpp_builds.runtime_id(kind) for kind in llama_cpp_builds.MACHINES}


def runtime_pin(kind: str) -> Dict[str, Any]:
    lacking = llama_cpp_builds.lacks(kind)
    if lacking:
        raise IndexError_("%s. `run --server-binary` takes one of your own" % lacking)
    return dict(llama_cpp_builds.archive(kind) or {})


def sha256_of(path: Path) -> str:
    return lane._sha256_file(path)


class _Refused(IndexError_):
    """The server's answer cannot be a part of the pinned file. Trying again would bring the same."""


def _bytes_to_take(response: Any, have: int, size: int, name: str) -> Tuple[int, int]:
    """Where in the file this answer begins and how many bytes of it may be written, from its status and headers. Refused if it cannot be the pinned file's.

    A server may ignore the range that it was asked for and send the whole file (200): then the download begins again at 0.
    """
    headers = getattr(response, "headers", None) or {}
    length = headers.get("Content-Length")
    length = int(length) if str(length or "").strip().isdecimal() else None
    if response.status == 206:
        found = re.fullmatch(r"\s*bytes (\d+)-(\d+)/(\d+|\*)\s*", str(headers.get("Content-Range") or ""), re.IGNORECASE)
        first, last = (int(found.group(1)), int(found.group(2))) if found else (-1, -1)
        if not have or not found or first != have or not first <= last < size or found.group(3) not in ("*", str(size)) or length not in (None, last - first + 1):
            raise _Refused("could not fetch %s: the server sent another part of a file than the one that was asked for" % name)
        return have, last - first + 1
    if response.status != 200:
        raise OSError("the server answered with HTTP %s" % response.status)
    if length not in (None, size):
        raise _Refused("%s is not the pinned file: the server's has %s bytes, and the pinned one %s. Is the link the file itself, and not a page about it?" % (
            name, format(length, ","), format(size, ",")))
    return 0, size


INCOMPLETE_COPY = "an incomplete copy"


def _put_in_place(partial: Path, target: Path, sha256: Optional[str] = None, size: Optional[int] = None) -> None:
    """Give the finished download its name, without ever writing over what somebody put there meanwhile (`place_file`)."""
    _still_there(target)
    try:
        place_file.place(partial, target, sha256 or sha256_of(partial), partial.stat().st_size if size is None else size)
    except FileExistsError:
        _still_there(target)
        raise IndexError_("another program wrote %s while it was fetched. That file was left as it is; run the command again" % target.name) from None
    except place_file.IncompleteCopy as error:
        _still_there(target)
        raise IndexError_("could not fetch %s: %s was left at %s (%s). It is never used as the file. Run the command again: the download is kept as %s, and nothing has to be removed for that. Remove the file at that path only if you have made sure yourself that it is the incomplete copy" % (
            target.name, INCOMPLETE_COPY, target, error.strerror, partial.name)) from error
    except OSError as error:
        _still_there(target)
        raise IndexError_("could not fetch %s: it is here and could not be given its name (%s). It is kept as %s; run the command again" % (
            target.name, error.strerror or type(error).__name__, partial.name)) from error


# Who wants to know how far a download is: called with the stage, the bytes that are there and the bytes of the whole file. The experimental worker sets it for a job.
watching: Optional[Callable[[Optional[str], int, int], None]] = None
MODEL, SERVER = "fetching_model", "fetching_server"  # the stages


@contextlib.contextmanager
def watched(listener: Callable[[Optional[str], int, int], None]) -> Iterator[None]:
    """Tell `listener` how far each download of this call is. A stage of None: that download is over."""
    global watching
    before, watching = watching, listener
    try:
        yield
    finally:
        watching = before


def _went_wrong(error: Exception) -> str:
    """What a failed try says, without an address: neither the one that was asked for nor one that a server sent the download on to."""
    if isinstance(error, urllib.error.HTTPError):
        return "HTTP Error %s: %s" % (error.code, http.client.responses.get(error.code, "an answer without a name"))
    return re.sub(r"\S*://\S*", "an address", str(error))


def fetch(url: str, target: Path, sha256: str, size: int, say: Callable[[str], None], tell: Callable[[int], None] = lambda there: None) -> bool:
    """Get one pinned file. A broken connection continues where it stopped. The digest decides. `tell` hears how many bytes of it are there.

    No more than `size` bytes are ever written, whatever the server sends. An answer that cannot be the file is refused, and what was fetched
    is removed. A file at `target` with other content is refused and left as it is: `pinned_files.place_for` finds a free name first.

    True where this call received the end of the file from the address, checked the whole and put it in its place. False where the file was simply there.
    """
    _still_there(target)
    if pinned_files.is_this_file(target, sha256, size):
        return False
    if os.path.lexists(target):
        raise IndexError_("there is another file named %s where it should go. It was left as it is; move it away, or choose another folder" % target.name)
    if not _still_there(target):  # a folder that is kept is there, and is never made here
        target.parent.mkdir(parents=True, exist_ok=True)
    partial, tries, received = pinned_files.partial_of(target, sha256), 0, 0
    if os.path.lexists(partial) and (partial.is_symlink() or not partial.is_file()):
        raise IndexError_("%s is no file that a download could continue. It was left as it is; move it away" % partial.name)
    say("fetching %s, %.1f GB" % (target.name, size / 1e9))
    try:
        while True:
            _still_there(target)
            have = partial.stat().st_size if partial.is_file() else 0
            tell(min(have, size))
            if have >= size:
                break
            error: Any = None
            try:
                request = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
                with urllib.request.urlopen(request, timeout=60) as response:
                    start, left = _bytes_to_take(response, have, size, target.name)
                    _still_there(target)
                    with partial.open("ab" if start else "wb") as handle:
                        shown = time.monotonic()
                        while True:
                            block = response.read(min(1 << 20, left + 1))  # one more than may come, to notice it
                            if len(block) > left:
                                raise _Refused("%s is not the pinned file: the server sends more than its %s bytes" % (target.name, format(size, ",")))
                            if not block:
                                break
                            _still_there(target)
                            handle.write(block)
                            left, received = left - len(block), received + len(block)
                            tell(handle.tell())
                            if time.monotonic() - shown > 30:
                                shown = time.monotonic()
                                say("  %s: %.1f of %.1f GB" % (target.name, handle.tell() / 1e9, size / 1e9))
            except http.client.InvalidURL:  # its words quote the address
                raise _Refused("could not fetch %s: its url, or one that it leads to, is no address that a file can be fetched from" % target.name) from None
            except (OSError, http.client.HTTPException) as failed:
                error = failed
            # A pass that left no more of the file than there was is a failed try, whatever the server answered: one that ignores the
            # range and sends a short page again and again would otherwise be asked without end and without a pause.
            now = partial.stat().st_size if partial.is_file() else 0
            if error is None and now > have:
                tries = 0
                continue
            tries += 1
            if tries > 8:
                raise IndexError_("could not fetch %s: %s" % (target.name, _went_wrong(error) if error else "the server sent %s of its %s bytes and no more. Is the link the file itself, and not a page about it?" % (
                    format(now, ","), format(size, ",")))) from None  # the error itself can quote an address
            time.sleep(min(60, 5 * tries))
        if not pinned_files.is_this_file(partial, sha256, size):
            raise _Refused("%s is not the pinned file" % target.name)
    except _Refused as refused:
        _still_there(target)
        partial.unlink(missing_ok=True)
        raise IndexError_("%s%s What was fetched of it was removed; run the command again" % (refused, "" if str(refused).endswith("?") else ".")) from None
    _put_in_place(partial, target, sha256, size)
    return received > 0


def fetched(url: str, wished: Path, sha256: str, size: int, say: Callable[[str], None], stage: str = MODEL) -> Path:
    """The pinned file, fetched if it is not there, under the wished name or another where that one holds other data. Called under the lock for fetching."""
    target, there = pinned_files.place_for(wished, sha256, size)
    if target is None:
        raise IndexError_("%s has no free name in its folder: other files have all that it could get. Move them away, or choose another folder" % wished.name)
    if there:
        say("using the %s already in %s" % ("server" if stage == SERVER else "model file", target.parent))
    else:
        if target.name != wished.name and os.path.lexists(wished):
            say("%s holds other data and is left as it is, so the file gets the name %s. Remove it only if you have made sure that it is left from a copy that broke off" % (wished, target.name))
        _received(url, target, sha256, size, say, stage, target.parent)
    return target


def _received(url: str, target: Path, sha256: str, size: int, say: Callable[[str], None], stage: str, receipts: Path) -> None:
    """Fetch the pinned file to this very path, with its receipt in that folder."""
    listener = watching or (lambda stage, there, whole: None)
    # A public address is noted before the first byte, so that a download that goes on later is known to be of one address too. No other address is written down.
    public, partial = stage == MODEL and model_source(url) is not None, pinned_files.partial_of(target, sha256)
    earlier = _receipt(receipts, sha256) or {}
    one_address = public and (not os.path.lexists(partial) or (earlier.get("state"), earlier.get("url")) == ("begun", url))
    if one_address:
        _write_receipt(receipts, sha256, state="begun", url=url)
    received = False
    try:
        received = fetch(url, target, sha256, size, say, lambda there: listener(stage, there, size))
    finally:
        listener(None, 0, 0)
        if one_address and not received and not os.path.lexists(partial) and (_receipt(receipts, sha256) or {}).get("state") == "begun":  # nothing of a download is left
            _still_there(target)
            _receipt_at(receipts, sha256).unlink(missing_ok=True)
    if one_address and received:
        _write_receipt(receipts, sha256, state="fetched", url=url, **_which_file(target))


@contextlib.contextmanager
def _fetching_into(folder: kept_folder.KeptFolder) -> Iterator[None]:
    """With the folder's lock, and with the folder kept until all is fetched. Runner's own is made here, where it is missing."""
    with _says_which():
        folder.make()
    with keeping(folder):
        with file_lock(folder.path / ".fetch.lock", blocking=True):
            _still_there(folder.path)  # waiting for another run's download can take hours
            yield


def server_files(files: Path, kind: str, binary: Optional[str], say: Callable[[str], None]) -> Dict[str, str]:
    if binary:
        path = Path(binary).expanduser().resolve()
        if not path.is_file():
            raise IndexError_("there is no server binary at %s" % path)
        return {"server": str(path), "server_sha256": sha256_of(path), "beside_binary_sha256": lane._libraries_digest(path), "runtime": batches.CUSTOM_SERVER}
    pin = runtime_pin(kind)
    archive = fetched(pin["url"], files / (RUNTIMES[kind] + ".tar.gz"), pin["sha256"], pin["size_bytes"], say, SERVER)
    programs = (pin["server_sha256"], pin["beside_server_sha256"]) if "beside_server_sha256" in pin else None
    server = unpacked_server(archive, files / RUNTIMES[kind], pin["sha256"], programs)
    program, libraries = programs or (sha256_of(server), lane._libraries_digest(server))
    return {"server": str(server), "server_sha256": program, LIBRARIES: libraries, "server_archive_sha256": pin["sha256"], "runtime": RUNTIMES[kind]}


def unpacked_server(archive: Path, folder: Path, digest: str, programs: Optional[Tuple[str, str]] = None) -> Path:
    """The pinned server, unpacked once and never written over.

    Another run may be using the folder. macOS kills every later start of a program whose file was rewritten while it
    ran, and Linux refuses the write. So a folder that is already there is only compared with the archive, file by file.

    Each time, the server and every library in its folder are read and held to the digests that the table has for this archive (`programs`;
    without them they are read from the archive, which takes longer). The note in the folder only says where the server lies and saves the
    comparison with the archive. It proves nothing: a file can change after it was written, and size and time can stay the same.
    """
    programs = programs or tuple(llama_cpp_builds.programs_in(archive).values())  # type: ignore[assignment]

    def checked(server: Path) -> Path:
        if (sha256_of(server), lane._libraries_digest(server)) != programs:
            raise IndexError_("%s holds another or a damaged copy of the server. Remove that folder when no run is using it, and run this again" % folder)
        return server

    marker = folder / ".infergrade-unpacked.json"
    if marker.is_file():
        note = json.loads(marker.read_text(encoding="utf-8"))
        if note.get("archive_sha256") == digest and (folder / note["server"]).is_file():
            return checked(folder / note["server"])
    if folder.exists():
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                target = folder / member.name
                if member.isfile() and (target.is_symlink() or not target.is_file() or target.stat().st_size != member.size
                                        or sha256_of(target) != hashlib.sha256(bundle.extractfile(member).read()).hexdigest()):
                    raise IndexError_("%s holds another or a damaged copy of the server. Remove that folder when no run is using it, and run this again" % folder)
        found = sorted(folder.rglob("llama-server"))
        if len(found) != 1:
            raise IndexError_("%s has no single llama-server. Remove that folder when no run is using it, and run this again" % folder)
        server = found[0]
    else:
        fresh = folder.with_name("%s.unpacking-%d" % (folder.name, os.getpid()))
        kept = _still_there(fresh)
        shutil.rmtree(fresh, ignore_errors=True)
        inside = (packet.unpack_server(archive, fresh, lambda: _still_there(fresh) and None) if kept else packet.unpack_server(archive, fresh)).relative_to(fresh)
        _still_there(fresh)
        fresh.rename(folder)
        server = folder / inside
    checked(server)
    _still_there(marker)
    write_json_atomic(str(marker), {"archive_sha256": digest, "server": str(server.relative_to(folder))}, make_folder=False)
    return server


def sampler_from(words: str, source: Optional[str]) -> Dict[str, Any]:
    """`temperature=0.6,top_p=0.95` and the link to the model card that names it."""
    settings: Dict[str, Any] = {}
    for word in words.split(","):
        name, _, value = word.strip().partition("=")
        try:
            settings[name] = int(value) if name == "top_k" else float(value)
        except ValueError:
            raise IndexError_("--sampler takes settings such as temperature=0.6,top_p=0.95") from None
    if not source:
        raise IndexError_("--sampler needs --sampler-source: the Hugging Face link, at a fixed revision, to the model card that names these settings")
    return {"settings": settings, "source": source}


# How a model is asked to think ------------------------------------------------------------------------------
# A model's entry says it in `reasoning`: `switch`, whether its chat template has one that turns thinking on and off, `levels`, the
# efforts it documents, the lowest first, `source`, the maker's page that says so, and `off_settings` where that page names other sampler
# settings without thinking. A model that does not think has `switch` false. `no_off` is the level that its template asks at when thinking is turned off: such a model
# cannot be asked without thinking, and nothing is prepared for a run that wants it. A run of a model whose entry does not say so finds out by the prompts, before the first question.
# Where rendering two ways can show nothing, the entry can declare what its pinned chat template renders, each with `template_sha256` and the `source` that was read:
# `marker`, for exactly one documented level: words (`text`) that the prompt holds at that level alone. `fixed`, for a model without any selector: its `mode`
# (thinks or does_not_think) and `render_sha256`, the digest of the whole prompt of one user message `x`. One example level in a card makes no fixed mode. The level that a run was asked with is in its setup.
HIGHEST, OFF, ON, NO_THINKING, TEMPLATES_OWN, ALWAYS = "highest", batches.OFF, batches.ON, batches.NO_THINKING, batches.TEMPLATES_OWN, batches.ALWAYS
_PINNED = re.compile(r"https://huggingface\.co/[\w.-]+/[\w.-]+/blob/[0-9a-f]{40}/[\w./-]+")


def reasoning_problem(found: Any) -> Optional[str]:
    """Why this is not what a model's entry says of its thinking, or None."""
    if not isinstance(found, dict) or not {"switch", "levels", "source"} <= set(found) <= {"switch", "levels", "source", "off_settings", "no_off", "marker", "fixed"} or type(found["switch"]) is not bool \
            or not isinstance(found["levels"], list) or not all(isinstance(level, str) and re.fullmatch(r"[a-z]{1,16}", level) for level in found["levels"]):
        return "reasoning needs switch (true or false), levels (the lowest first, each one word) and source"
    if len(set(found["levels"])) != len(found["levels"]) or set(found["levels"]) & {HIGHEST, OFF, ON, "none", "default"} or found["levels"] and not found["switch"]:
        return "reasoning.levels are the efforts that the maker names, each once, of a model that thinks"
    if "no_off" in found and (found["no_off"] not in found["levels"] or "off_settings" in found):
        return "reasoning.no_off is the one of the levels that the template asks at when thinking is turned off, for a model without settings for off"
    if not isinstance(found["source"], str) or not _PINNED.fullmatch(found["source"]):
        return "reasoning.source must be the Hugging Face link, at a fixed revision, to the page that says how the model thinks"
    for name, wanted, fits in (("marker", {"text", "template_sha256", "source"}, len(found["levels"]) == 1), ("fixed", {"mode", "render_sha256", "template_sha256", "source"}, not found["switch"])):
        one = found.get(name)
        if name in found and (not fits or not isinstance(one, dict) or set(one) != wanted or not all(isinstance(value, str) and value for value in one.values()) or not _PINNED.fullmatch(one["source"])
                              or one.get("mode", "thinks") not in ("thinks", NO_THINKING) or not all(re.fullmatch(r"[0-9a-f]{64}", value) for key, value in one.items() if key.endswith("sha256"))):
            return "reasoning.%s is %s" % (name, "for a model with exactly one level: text, template_sha256 and source" if name == "marker" else
                                           "for a model without a switch and without levels: mode (thinks or does_not_think), render_sha256, template_sha256 and source")
    return None


def reasoning_from(words: str, source: Optional[str]) -> Dict[str, Any]:
    """--thinking-levels: `low,high`, or `on` for a model with a switch and no levels, or `none` for one that does not think."""
    levels = [word.strip() for word in words.split(",") if word.strip()]
    found = {"switch": levels != ["none"], "levels": [] if levels in (["none"], ["on"]) else levels, "source": source}
    if not levels or reasoning_problem(found):
        raise IndexError_("--thinking-levels takes the maker's levels, the lowest first, such as low,high, or on, or none, with --thinking-source: %s" % (reasoning_problem(found) or "nothing was named"))
    return found


def listed_as(model: Mapping[str, Any]) -> Mapping[str, Any]:
    """Runner's own entry of this very file, by its digest, whatever it was named by. Empty where it lists none."""
    return next((one for one in MODELS.values() if one["sha256"] == model.get("sha256")), {})


def asked_to_think(model: Mapping[str, Any], wanted: Optional[str]) -> Dict[str, Any]:
    """The model as a run asks it: with `thinking`, what is recorded and what the server is started with. As it is under an index that says nothing of it."""
    if not DEFINITION.get("reasoning"):
        if wanted not in (None, HIGHEST):
            raise IndexError_("--thinking goes with an index that says how a model is asked to think, and %s does not" % INDEX)
        return dict(model)
    known, wanted = model.get("reasoning"), wanted or HIGHEST
    levels = (known or {}).get("levels") or []
    listed = listed_as(model)  # also where the command line names the levels of a listed file
    no_off = (known or {}).get("no_off") or (listed.get("reasoning") or {}).get("no_off")
    if wanted == OFF and (no_off or listed.get("one_prompt")):
        raise IndexError_("%s. --thinking takes %s" % (lane.no_off(no_off), ", ".join([HIGHEST, *levels])))
    if wanted == HIGHEST:
        level = TEMPLATES_OWN if known is None else ALWAYS if (known.get("fixed") or {}).get("mode") == "thinks" else NO_THINKING if not known["switch"] else levels[-1] if levels else ON
    elif wanted == OFF:
        if known is not None and not known["switch"]:
            raise IndexError_("%s %s, so there is nothing to turn off" % (model["label"], "always thinks" if (known.get("fixed") or {}).get("mode") == "thinks" else "does not think"))
        level = OFF
    elif wanted in levels:
        level = wanted
    else:
        raise IndexError_("%s has no level %s. --thinking takes %s" % (model["label"], wanted, ", ".join([HIGHEST, *levels, *([] if no_off or listed.get("one_prompt") else [OFF])]) if known else
                                                                       "%s or %s here, because nothing says which levels it has: say it with --thinking-levels and --thinking-source" % (HIGHEST, OFF)))
    sampler = {**model["sampler"], "settings": dict(known["off_settings"])} if level == OFF and (known or {}).get("off_settings") else model["sampler"]
    declared = {} if known is None or level == OFF else {"marker": known["marker"]["text"], "template_sha256": known["marker"]["template_sha256"]} if known.get("marker") else {
        name: known["fixed"][name] for name in ("render_sha256", "template_sha256")} if known.get("fixed") else {}
    return {**model, "sampler": sampler, "thinking": {**({"expected": declared} if declared else {}),
        "asked": wanted, "level": level, "levels": levels if known else None, "source": known["source"] if known else None,
        "server": ["--reasoning-effort", level] if level in levels else [], "sent": {"enable_thinking": level != OFF}}}


level_words, level_of = batches.level_words, batches.level_of


def sampler_lines(model: Mapping[str, Any]) -> List[str]:
    """For `plan` and `run`: what a sampler is that its maker recommends to nobody."""
    said = evidence.sampler_is({"sha256": model.get("sha256"), "sampler": model["sampler"]})
    return ["Sampler   %s: %s" % (said, evidence._settings(model["sampler"]["settings"]))] if said else []


def thinking_line(model: Mapping[str, Any]) -> Optional[str]:
    """For `plan` and `run`: how the model is asked to think, by what, and what the server is given."""
    held = model.get("thinking")
    if not held:
        return None
    if held["level"] == TEMPLATES_OWN and listed_as(model).get("one_prompt"):
        return ("Reasoning the model thinks by itself: its published template has one prompt, with nothing to select. That is NOT CONFIRMED for this file, so a run of it cannot count as a reference run. "
                "It is confirmed once the prompt that the pinned server renders from this very file is in Runner's entry")
    why = "the highest of %s" % ", ".join(held["levels"]) if held["asked"] == HIGHEST and held["levels"] else "it has on and off, and no levels" if held["level"] == ON else None
    return "Reasoning %s%s. %s" % (level_words(held["level"]), " (%s)" % why if why else "", "The server is started with %s" % " ".join(held["server"]) if held["server"] else
                                   "Each request says enable_thinking %s" % str(held["sent"]["enable_thinking"]).lower()) + (
        ". To name its levels: --thinking-levels and --thinking-source" if held["level"] == TEMPLATES_OWN else "")


def load_model(name: str, sampler: Optional[str] = None, source: Optional[str] = None, label: Optional[str] = None, levels: Optional[str] = None,
               levels_source: Optional[str] = None, model_source_: Optional[str] = None) -> Dict[str, Any]:
    """`_load_model`, with what the command line says of the model's thinking, which goes before what its entry says, and of a local file's source."""
    model = _load_model(name, sampler, source, label)
    if model_source_ and (name in MODELS or not name.lower().endswith(".gguf")):
        raise IndexError_("--model-source goes with a GGUF file given by its path. A listed model has its source, and a model file in JSON names it as `url`")
    if model_source_ or model.get("path") and model.get("url"):  # the local file is what runs, so its address is a statement
        model["url"] = stated_source(model_source_ or model["url"])
    model = known_by_digest(model)
    if levels or levels_source:
        model["reasoning"] = reasoning_from(levels or "", levels_source)
    elif "reasoning" not in model:  # a file that Runner lists, given by its path or link
        listed = next((one for one in MODELS.values() if one["sha256"] == model.get("sha256")), None) or {}
        model.update({"reasoning": listed["reasoning"]} if "reasoning" in listed else {})
    if "reasoning" in model and reasoning_problem(model["reasoning"]):
        raise IndexError_("the model file's %s" % reasoning_problem(model["reasoning"]))
    return model


def known_by_digest(model: Dict[str, Any]) -> Dict[str, Any]:
    """The model with its file's digest where that file may be one that Runner lists, whatever name or path it was given by. Only a file of a listed one's exact size is read."""
    path = Path(model["path"]).expanduser() if model.get("path") and not model.get("sha256") else None
    if path is None or not path.is_file() or path.stat().st_size not in {one["bytes"] for one in MODELS.values()}:
        return model
    digest = sha256_of(path)
    return {**model, "sha256": digest} if any(one["sha256"] == digest for one in MODELS.values()) else model


def _load_model(name: str, sampler: Optional[str] = None, source: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
    """A listed model, a GGUF file with its sampler given on the command line, or a JSON file:
    label, sampler {settings, source}, and either url + sha256 + bytes or path. A model in several files has `split_manifest` in their place, as in a job."""
    if name in MODELS:
        return dict(MODELS[name])
    path = Path(name).expanduser()
    if not path.is_file():
        raise IndexError_("%s is neither a listed model (%s) nor a file" % (name, ", ".join(sorted(MODELS))))
    if path.suffix.lower() == ".gguf":
        if not sampler:
            raise IndexError_("a GGUF file needs --sampler and --sampler-source, quoted from its model card")
        named = label or label_from(without_a_query(path.name))  # a browser can keep a file under its whole address
        # A file that leaves no room for a context on one 24 GB card gets both, unless --cards says otherwise.
        return {"label": named, "path": str(path), "file": without_a_query(path.name), "cards": "0,1" if path.stat().st_size >= 18e9 else "0",
                "sampler": sampler_from(sampler, source)}
    model = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in ("label", "sampler") if key not in model]
    if split_model.FIELD in model:
        manifest = model[split_model.FIELD]
        wrong = "the model file of a split model needs label, sampler and split_manifest, and no path, url or sha256" if missing or {"path", "url", "sha256"} & set(model) else split_model.problem(manifest, _PUBLIC_FILE, 10**12)
        if wrong or model.get("bytes") not in (None, manifest["size_bytes"]):
            raise IndexError_(wrong or "the model file's bytes are not those of its split_manifest")
        return {"cards": "0", **model, "bytes": manifest["size_bytes"], "file": split_model.first_file(manifest)}
    if missing or not ("path" in model or all(key in model for key in ("url", "sha256", "bytes"))):
        raise IndexError_("the model file needs label, sampler, and either path or url with sha256 and bytes")
    model.setdefault("cards", "0")
    if "path" not in model:
        _usable(model["url"])
    model.setdefault("file", Path(model["path"]).name if "path" in model else _name_in(model["url"]))
    if "path" not in model:
        model["file"] = without_a_query(model["file"])
    return model


def fetched_parts(model: Mapping[str, Any], files: Path, say: Callable[[str], None]) -> Path:
    """The first file of a split model, once every part is there under its own name and was checked. Called under the lock for fetching.

    Each part is fetched and continued as a single file is, but to its very name: llama.cpp finds the parts by their names. So a name that holds anything else is
    refused and left as it is, and a copy of a part under another name is not looked for. What is there stays where a later part fails, and the same command goes on."""
    first, parts = files / model["file"], model[split_model.FIELD]["parts"]
    folder, paths = first.parent, split_model.beside(first, len(parts))
    if os.path.lexists(folder) and (folder.is_symlink() or not folder.is_dir()):
        raise IndexError_("%s is no folder of Runner's own for the parts of a model. It was left as it is; move it away" % folder)
    folder.mkdir(parents=not _still_there(folder), exist_ok=True)
    listener, whole, before, new = watching or (lambda stage, there, whole: None), split_model.total_bytes(parts), 0, False
    try:
        for path, part in zip(paths, parts):
            if os.path.lexists(path):
                if not lane.is_this_part(path, part):
                    _still_there(path)
                    raise IndexError_("there is another file named %s in %s, where a part of the model should go. It was left as it is; move it away" % (path.name, folder))
            else:
                new = True
                with watched(lambda stage, there, _size: listener(stage, before + there, whole) if stage else None):  # noqa: B023 - called here and now
                    _received(part["url"], path, part["sha256"], part["size_bytes"], say, MODEL, files)
            before += part["size_bytes"]
    finally:
        listener(None, 0, 0)
    _still_there(first)
    lane.check_parts(first, model[split_model.FIELD])  # all of them, as they lie there now
    if not new:
        say("using the %d files of the model already in %s" % (len(parts), folder))
    return first


def _asked_model(model: Mapping[str, Any], found: Mapping[str, Any]) -> Dict[str, Any]:
    """The model in the lane's words. Of a split one the path is its first file, and the lane checks every part."""
    held = model.get(split_model.FIELD)
    return {"label": model["label"], "path": found["model"], **({split_model.FIELD: split_model.without_links(held)} if held else {"sha256": found["model_sha256"]})}


def model_file(model: Dict[str, Any], files: Path, say: Callable[[str], None]) -> Tuple[str, Optional[str]]:
    """The path that the server is given, and the file's SHA-256. A split model has none, and the path is its first part's."""
    if model.get(split_model.FIELD):
        return str(fetched_parts(model, files, say)), None
    if model.get("path"):
        path = Path(model["path"]).expanduser().resolve()
        if not path.is_file():
            raise IndexError_("there is no model file at %s" % path)
        digest = sha256_of(path)
        if model.get("sha256") not in (None, digest):
            raise IndexError_("the model file is not the one its sha256 names")
        return str(path), digest
    return str(fetched(model["url"], files / model["file"], model["sha256"], model["bytes"], say)), model["sha256"]


def machine(kind: str) -> Dict[str, Any]:
    seen, memory = packet.inventory(kind), memory_gb()
    chip = packet.command_output("sysctl", "-n", "machdep.cpu.brand_string").strip() if seen["system"] == "Darwin" else None
    return {"accelerator": kind, "system": seen["system"], "machine": seen["machine"], "os": seen["os"], "chip": chip,
            "gpus": [{key: gpu.get(key) for key in ("index", "name", "memory.total", "driver_version")} for gpu in seen["gpus"]],
            "cpu_count": seen["cpu_count"], "python": seen["python"], **({} if memory is None else {"memory_bytes": round(memory * 2**30)})}


# The server names what it runs on each time it starts: `common_param:   - CUDA0   : NVIDIA GeForce RTX 5090 (32109 MiB, 31603 MiB free)`.
_DEVICES = re.compile(r"[\d.]+ I cmn\s+common_param: device_info:")
_DEVICE = re.compile(r"[\d.]+ I cmn\s+common_param:\s+- ([A-Za-z]+)\d*\s*: (.+) \((\d+) MiB, \d+ MiB free\)\s*$")


def machines_of(folder: Path, report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The machines that asked this benchmark, by its own server logs, each once and the first first. Empty where no log names one.

    Two machines are one here when their cards, processor and system have the same names."""
    attempts = report.get("attempts")  # a list of attempts for most benchmarks, a count for agent tasks
    parts = (*(attempts if isinstance(attempts, list) else []), report)
    system = next((seen["system"] for part in parts for seen in (part.get("machine_before") or {}, part.get("machine") or {}) if seen.get("system")), None)
    logs = [path for path in (folder / "private/server.log", *folder.glob(escalate.RUNGS + "/*/private/server.log")) if path.is_file()]
    found: Dict[Any, Dict[str, Any]] = {}
    for log in sorted(logs, key=lambda path: path.stat().st_mtime):
        starts: List[Dict[str, Any]] = []
        with log.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if _DEVICES.match(line):
                    starts.append({"cards": [], "processor": None, "system": system})
                device = _DEVICE.match(line) if starts else None
                if device and device.group(1) == "CPU":
                    starts[-1]["processor"] = device.group(2)
                elif device and device.group(1) != "BLAS":  # a library on the processor, not a card
                    starts[-1]["cards"].append({"name": device.group(2), "memory_mib": int(device.group(3))})
        for one in starts:
            if one["cards"] or one["processor"]:
                found.setdefault(capability_index_html.machine_key(one), one)
    return list(found.values())


def card_list(words: str) -> str:
    """The cards of a run as its setup names them: "1,0" and "0,1" are one setup."""
    return ",".join(sorted(set(words.replace(" ", "").split(","))))


def another_machine(before: Mapping[str, Any], now: Mapping[str, Any]) -> bool:
    """Whether two setups' machines differ in what decides speed. A Python or a driver of another version is no other machine."""
    def facts(seen: Mapping[str, Any]) -> Tuple[Any, ...]:
        return ([gpu.get("name") for gpu in seen.get("gpus") or []], seen.get("chip"), seen.get("system"), seen.get("cpu_count"))
    return facts(before) != facts(now)


def commit() -> Optional[str]:
    """The version of this Runner, or None where it cannot be told: no git on the PATH, or a git that does not answer."""
    if not (ROOT / ".git").exists() or (ROOT / "python/runner-core/src/infergrade").resolve() != Path(__file__).resolve().parent:
        return "v" + __version__  # an installed Runner: it has no checkout of its own to ask, and the package records no commit of its build
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60)
        head = done.stdout.strip() if done.returncode == 0 else None
        if head and subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=60).stdout.strip():
            head += "+changes"
    except (OSError, subprocess.SubprocessError):
        return None
    return head


# One component ----------------------------------------------------------------------------------------

def context_for(reply: int, panel: Optional[Mapping[str, Any]] = None) -> int:
    """Context for one question in progress: the reply and room for the question. llama-server rounds each slot's
    context up to a multiple of 256 and the lane wants the exact figure confirmed, so this is a multiple of 1,024."""
    room = int(LONG_PROMPT_MARGIN * max(panel["prompt_tokens"])) if panel and "prompt_tokens" in panel else PROMPT_ROOM
    least = (panel or {}).get("min_context_tokens") or 0  # a panel can name the least it runs with, whatever the reply limit
    return -(-max(reply + room, least) // 1024) * 1024


def place_context(component: str, reply: int, panel: Optional[Mapping[str, Any]] = None) -> int:
    """Context for one question of this benchmark with this reply limit. In an index that asks once, every benchmark that is asked several at once
    gets the same: a server that one queue shares holds the largest, and by itself a benchmark would otherwise be asked with another."""
    fitted = COMPONENTS[component].get("context") or context_for(reply, panel)
    # Also with --reply-limit: a smaller limit keeps the context of the definition's, as it does in a queue.
    least = max(context_for(reply), context_for(COMPONENTS[component]["reply"]))
    return max(fitted, least) if definition.asks_once(DEFINITION, definition.first_tier(DEFINITION)) and not COMPONENTS[component].get("one_at_a_time") else fitted


def request_for(component: str, panel: str, model: Mapping[str, Any], found: Mapping[str, str], kind: str,
                slots: int, seed: int, reply: int, hours: float, turns: Optional[int] = None, free_disk: int = 30, ceiling: Optional[int] = None,
                ladder: Optional[List[int]] = None, on_card: bool = False) -> Dict[str, Any]:
    hours = max(hours, COMPONENTS[component].get("hours") or 0)  # a benchmark can have a longer time budget than the others
    if COMPONENTS[component].get("agent"):
        spec, tasks = COMPONENTS[component], size_of(component, panel)
        if spec.get("extension"):
            # An extension's tasks get the time their own limits allow, whatever --hours says: a run that ends at 12 hours with tasks left has no score.
            hours = min(14 * 24, max(hours, agent_seconds(component, panel) / 3600))
            free_disk = max(free_disk, spec.get("free_disk_gb") or 0)
        named = {} if agent_benchmark(component) == agent_tasks.BENCHMARKS[0] else {"benchmark": agent_benchmark(component)}  # without a name the lane runs 2.1, as it always did
        return {"request_version": agent_tasks.REQUEST_VERSION, **named, "tasks": panel[len(agent_prefix(component)):], "trials": 1, "protocol": PROTOCOL,
                "model": _asked_model(model, found),
                "server": {"mode": "managed", "binary": found["server"], "binary_sha256": found["server_sha256"],
                           "context_tokens": spec["context"], "gpu_layers": 0 if kind == "cpu" else 99},
                # The agent asks more often than it takes turns: it also summarizes, and asks again after a reply it cannot read.
                "limits": {"turns_per_task": turns or spec["turns"], "output_tokens_per_reply": reply,
                           "total_output_tokens": min(50_000_000, tasks * (2 * (turns or spec["turns"]) + 8) * reply),
                           "wall_seconds": int(hours * 3600), "time_multiplier": 1, "free_disk_gb": free_disk},
                "sampler": model["sampler"]}
    pinned = lane.load_panel(panel)
    count = scheduled(pinned)
    count *= COMPONENTS[component].get("replies_per_item", 1)  # for the limit on all tokens: a conversation is many replies
    request: Dict[str, Any] = {
        "request_version": lane.REQUEST_VERSION, "panel": panel, "protocol": PROTOCOL,
        "model": _asked_model(model, found),
        "server": {"mode": "managed", "binary": found["server"], "binary_sha256": found["server_sha256"],
                   "context_tokens": place_context(component, reply, pinned), "gpu_layers": 0 if kind == "cpu" else 99},
        "limits": {"output_tokens_per_item": reply, "total_output_tokens": min(50_000_000, (count + 8) * reply),
                   "wall_seconds": int(hours * 3600), "request_timeout_seconds": REQUEST_SECONDS},
        "sampler": model["sampler"]}
    if model["sampler"]["settings"]["temperature"] > 0:
        request["seed"] = seed
    if slots > 1 and not COMPONENTS[component].get("one_at_a_time"):
        request["concurrency"] = slots
    if COMPONENTS[component].get("needs_customer"):  # the second model of a conversation, on the processor
        request["customer"] = {"label": found["customer_label"], "path": found["customer"], "sha256": found["customer_sha256"],
                               "context_tokens": CUSTOMER["context_tokens"], "threads": CUSTOMER["threads"]}
    if COMPONENTS[component].get("model_code"):  # graded by running programs that the model wrote: the index only ever asks for a sandbox
        request[lcb.FIELD] = lcb.IN_A_SANDBOX
    if on_card:
        request["server"][card_sampling.FIELD] = True
    held = model.get("thinking") or {}
    if held.get("server"):
        request["server"].update({lane.EFFORT: held["level"], lane.LEVELS: list(held["levels"])})
    if held.get("expected"):
        request["server"][lane.EXPECTED] = dict(held["expected"])
    if held.get("level") == OFF:
        request[lane.THINKING] = OFF
        if held.get("levels"):  # thinking off has to be another prompt than each of them
            request["server"][lane.LEVELS] = list(held["levels"])
    return with_escalation(request, component, reply, ceiling, count, ladder)


def bytes_of(model: Mapping[str, Any]) -> int:
    return model.get("bytes") or (Path(model["path"]).expanduser().stat().st_size if model.get("path") and Path(model["path"]).expanduser().is_file() else 0)


def memory_gb() -> Optional[float]:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def customer_problem(kind: str, model: Mapping[str, Any], shared: bool = False) -> Optional[str]:
    """Why this machine cannot host the customer model beside the model under test, or None. The customer runs on the
    processor and in ordinary memory. On NVIDIA cards the model under test is elsewhere; on a Mac and on a processor
    it shares that memory. Four gigabytes are left to the system. A run that shares the machine with another one on
    another card leaves room for that run's customer too."""
    have = memory_gb()
    beside = 0.0 if kind == "cuda" else 1.2 * bytes_of(model) / 2**30
    need = CUSTOMER["memory_gb"] * (2 if shared else 1) + beside + 4
    if have is not None and have < need:
        return "this machine has %.0f GB of memory, and the customer model beside %s needs about %.0f GB" % (
            have, "this model and another run's customer" if shared else "this model", need)
    return None


def left_out_words(gone: Sequence[str], kept: Iterable[str]) -> str:
    """What it means for the index that these components are left out of a run that still asks `kept`, in one sentence."""
    listed = ", ".join(COMPONENTS[name]["name"] for name in gone)
    counted = [name for name in gone if not COMPONENTS[name].get("diagnostic")]
    if not counted:
        return "%s is left out. It is only shown beside the index, which does not need it" % listed
    still = {COMPONENTS[name]["category"] for name in kept if name not in gone and not COMPONENTS[name].get("diagnostic")}
    lost = [label.lower() for category, label in CATEGORIES.items() if category not in still and any(COMPONENTS[name]["category"] == category for name in counted)]
    return "%s is left out and %s" % (listed, "%s is not measured" % " and ".join(lost) if lost else "the index is an estimate without it")


# Which server made a run ------------------------------------------------------------------------------------

def servers_of(output: Path, setup: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The llama-servers that asked the benchmarks in this run folder, by the benchmarks' own records: runtime, both digests and the benchmarks.
    Where none has begun, or none says, it is what the folder's setup holds."""
    found: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    for name in setup["panels"]:
        for record in ("report.json", "run.json"):
            try:
                identity = json.loads((output / "runs" / name / record).read_text(encoding="utf-8")).get("identity") or {}
                programs = batches.programs_of(identity)
            except (OSError, ValueError, AttributeError):
                continue
            if None not in programs:
                one = found.setdefault(programs, {"runtime": batches.runtime_of(identity, setup), "server_sha256": programs[0], "beside_binary_sha256": programs[1], "benchmarks": []})
                one["benchmarks"].append(name)
                break
    if found:
        return list(found.values())
    # A folder of index v0.2 from before the table of builds has the libraries' digest with the archive that was unpacked for it.
    unpacked = (setup.get("server_expected") or {}) if setup.get("server_archive_sha256") else {}
    return [{"runtime": setup.get("runtime"), "server_sha256": setup.get("server_sha256"), "beside_binary_sha256": setup.get(LIBRARIES) or unpacked.get("beside_binary_sha256"), "benchmarks": []}]


LIBRARIES = "beside_binary_sha256"  # in the setup that a run folder keeps, beside `server_sha256`. A report has it in each row's `server` and in `server_build`, and not here: its readers know every field by name


def libraries_in(found: Mapping[str, Any]) -> Dict[str, Any]:
    return {LIBRARIES: found[LIBRARIES]} if found.get(LIBRARIES) else {}


def as_it_was_made(output: Path, setup: Mapping[str, Any]) -> Dict[str, Any]:
    """The setup of a report: its server is the one that asked, whatever this version of the command pins or an earlier call wrote into the folder."""
    made = servers_of(output, setup)
    told = made[0]["runtime"] if len(made) == 1 else " and ".join("%s (%s)" % (one["runtime"], ", ".join(COMPONENTS[name]["name"] if name in COMPONENTS else name for name in one["benchmarks"])) for one in made)
    return {**{name: value for name, value in setup.items() if name != LIBRARIES}, **({"runtime": told} if told is not None else {})}


def another_server(made: Sequence[Mapping[str, Any]], now: Mapping[str, Any], by_name: bool = False) -> Optional[str]:
    """Why a folder that these servers made must not go on with the server of `now`, or None. Both digests decide. llama-server alone does not: it is
    the same file in several builds. Where a digest is not known, the builds' names have to be the same.

    `by_name` is for the look before anything is fetched: a pinned server of the same name is held to its digests once it is here."""
    def same(one: Mapping[str, Any]) -> bool:
        mine, other = ((server.get("server_sha256"), server.get(LIBRARIES)) for server in (one, now))
        named_alike = batches.build_of(one.get("runtime")) == batches.build_of(now.get("runtime"))
        if None not in mine and mine == other:
            return True
        if by_name and now.get("runtime") != batches.CUSTOM_SERVER:
            return named_alike
        return None in (*mine, *other) and named_alike and (None in (mine[0], other[0]) or mine[0] == other[0])

    others = [one for one in made if not same(one)]
    if not others:
        return None
    if len(made) > 1:
        return "It has benchmarks of %d servers: %s. It cannot be continued. `report` reads it as it is; ask again in a new folder" % (len(made), ", ".join(str(one["runtime"]) for one in made))
    name = str(others[0]["runtime"])
    return "It was made with %s, and this run would use %s. Nothing in it was changed. `report`, `compare` and `pool` read it as it is. To go on with it, name %s; to ask with the other one, choose a new --output" % (
        "the llama.cpp server %s" % name if name != batches.CUSTOM_SERVER else "a server %s" % name,
        now["runtime"] if now["runtime"] != batches.CUSTOM_SERVER else "the one %s" % now["runtime"],
        "the same file again with --server-binary" if name == batches.CUSTOM_SERVER else "the llama-server of that build with --server-binary")


def refuse_another_server(output: Path, kind: str, binary: Optional[str], record: str = "index-run.json") -> None:
    """Before anything is prepared, fetched or written: can the server be had, and may a run folder that is there already go on with it?
    `record`: the file in which the folder keeps its setup. The scripts beside this command keep theirs under other names."""
    if not binary:
        runtime_pin(kind)  # a build without a server for this machine ends the call here
    try:
        before = json.loads((output / record).read_text(encoding="utf-8"))["setup"]
        made = servers_of(output, before) if record == "index-run.json" else [before]
    except (OSError, ValueError, KeyError, TypeError):
        return  # no run, or none that can be read: what comes later says which
    if binary:
        path = Path(binary).expanduser().resolve()
        if not path.is_file():
            return
        now = {"runtime": batches.CUSTOM_SERVER, "server_sha256": sha256_of(path), LIBRARIES: lane._libraries_digest(path)}
    else:
        pin = runtime_pin(kind)
        now = {"runtime": RUNTIMES[kind], "server_sha256": pin["server_sha256"], LIBRARIES: pin["beside_server_sha256"]}
    if not all(one.get("runtime") == batches.CUSTOM_SERVER or llama_cpp_builds.pinned(one.get("runtime")) for one in made):
        return  # a name that says nothing: the digests decide, once the server is here
    why = another_server(made, now, by_name=True)
    if why:
        raise IndexError_("%s holds a finished or begun run of another server. %s" % (output, why))


def finished_here(output: Path) -> List[str]:
    """The components that an earlier call finished in this run folder: each has its score, whatever this machine can ask today."""
    def finished(name: str) -> bool:
        folder = output / "runs" / name
        try:
            if COMPONENTS[name].get("agent"):
                return bool(json.loads((folder / "run.json").read_text(encoding="utf-8")).get("complete")) and (folder / "report.json").is_file()
            return json.loads((folder / "report.json").read_text(encoding="utf-8")).get("state") == "complete"
        except (OSError, ValueError, AttributeError):
            return False
    return [name for name in COMPONENTS if finished(name)]


def stays(done: Sequence[str], why: str, say: Callable[[str], None]) -> None:
    """Say of components that this machine cannot ask and that are finished in the folder: nothing is left out, and nothing is asked."""
    if done:
        say("%s %s finished in this folder and %s score stays. Not asked again here: %s" % (
            ", ".join(COMPONENTS[name]["name"] for name in done), "is" if len(done) == 1 else "are", "its" if len(done) == 1 else "their", why))


def sandbox_problem(cache: Path) -> Optional[str]:
    """Why this machine has no sandbox that the lane accepts for programs a model wrote, in the lane's own words, or None.

    macOS has its own, and Linux has its own where the kernel allows it. Any other machine needs a container. With
    Docker running there is nothing to say: the run's preparation builds the container if it is not there.
    """
    container = False
    try:
        container = sandbox.kind() == sandbox.DOCKER
        if container and docker_ready():
            return None
        sandbox.verified(cache, cache)
    except lane.HarnessError as error:
        return "%s%s" % (error, ". With Docker running, this command builds that container itself" if container else "")
    return None


def with_a_sandbox(panels: Mapping[str, str], cache: Path, named: bool, say: Callable[[str], None], left: Optional[Dict[str, str]] = None,
                   done: Sequence[str] = ()) -> Dict[str, str]:
    """The panels this machine can ask: all of them, or all but those graded by running the model's programs where there is no sandbox for them.

    The index never has such programs run on the open machine. As with Docker and the customer: a component that was named
    with --components is refused in a sentence, and one that only the tier brings is left out with a line and the reason.
    """
    needs = [name for name in panels if COMPONENTS[name].get("model_code")]
    none = sandbox_problem(cache) if needs else None
    if not none:
        return dict(panels)
    new = [name for name in needs if name not in done]  # `done`: finished in this folder by an earlier call, so nothing of it is left out
    stays([name for name in needs if name in done], "no sandbox for the programs that the model writes", say)
    if named and new:
        raise IndexError_("%s is graded by running programs that the model wrote, and this machine has no sandbox for them: %s" % (COMPONENTS[new[0]]["name"], none))
    if new:
        say("%s: no sandbox for the programs that the model writes. %s" % (left_out_words(new, panels), none))
    if left is not None:
        left.update({name: "no sandbox for the model's programs: %s" % none for name in new})
    return {name: panel for name, panel in panels.items() if name not in needs}


def with_room_for_the_customer(panels: Mapping[str, str], kind: str, model: Mapping[str, Any], named: bool, say: Callable[[str], None],
                               left: Optional[Dict[str, str]] = None, shared: bool = False, done: Sequence[str] = ()) -> Dict[str, str]:
    """The panels this machine can ask: all of them, or all but those that need a customer model where memory is too little for one.

    As with Docker: a component that was named with --components is refused in a sentence, and one that only the tier brings
    is left out with a line, and the report then says why tool use was not measured.
    """
    needs = [name for name in panels if COMPONENTS[name].get("needs_customer")]
    no_room = customer_problem(kind, model, shared) if needs else None
    if needs and CUSTOMER.get("model") not in MODELS:  # the customer's file is pinned in the list of models, like any other
        raise IndexError_("the index's definition names %s as the customer, which is not a listed model with a pinned file" % CUSTOMER.get("model"))
    if not no_room:
        return dict(panels)
    new = [name for name in needs if name not in done]  # as for a sandbox: what is finished in the folder is not left out
    stays([name for name in needs if name in done], "no room for the customer model", say)
    if named and new:
        raise IndexError_("%s needs a second model as the customer, and %s" % (COMPONENTS[new[0]]["name"], no_room))
    if new:
        say("%s: %s" % (left_out_words(new, panels), no_room))
    if left is not None:
        left.update({name: "no room for the customer model: %s" % no_room for name in new})
    return {name: panel for name, panel in panels.items() if name not in needs}


NO_ROOM = "the server exited while loading the model"
# What the lane says when another run of it has the machine: the normal listener holds these locks from download to upload,
# with no model server in the process list for `wait_until_free` to see. A plain RuntimeError, not the lane's own HarnessError.
LOCKED = ("Another public benchmark run is active.", "Another harness preparation is running.", "Cannot replace a harness during a benchmark.",
          "This run is being regraded already.")
STAYED_BUSY = "this machine stayed busy with another benchmark or its preparation"  # how a run ends that could not even prepare: the worker gives such a job back


def locked(error: BaseException) -> bool:
    return type(error) is RuntimeError and str(error) in LOCKED


def when_the_lane_is_free(call: Callable[[], Any], say: Callable[[str], None]) -> Tuple[Any, Optional[str]]:
    """Call the lane, and where another run holds its lock wait as for a busy machine. Returns what the call gave and None,
    or None and what was still in the way after the wait. Every other error is the caller's."""
    waited, told = 0.0, False
    while True:
        try:
            return call(), None
        except RuntimeError as error:
            if not locked(error):
                raise
            if waited >= BUSY_MINUTES * 60:
                return None, str(error)
            if not told:
                told = True
                say("   waiting, at most %d minutes: %s" % (BUSY_MINUTES, error))
            time.sleep(BUSY_POLL)
            waited += BUSY_POLL


def asked_before(folder: Path) -> bool:
    """Whether any attempt in this folder got as far as asking a question.

    A run with escalating limits writes its attempts into its own run.json only when it ends, so after a kill they are in its rungs' alone."""
    return (folder / "run.json").is_file() and any(attempt.get("asked") for record in (folder / "run.json", *folder.glob(escalate.RUNGS + "/*/run.json"))
                                                   for attempt in json.loads(record.read_text(encoding="utf-8")).get("attempts") or [])


# What a component's folder holds only once a question was asked: a report, the harness's own files and what it wrote on its way.
AFTER_ASKING = ("report.json", "private/harness.log", "private/harness", "private/%s" % sandbox.COLLECT, "private/%s" % sandbox.REPLIES)


def unclear(folder: Path) -> Optional[str]:
    """Why it cannot be told whether anything was asked in this folder, or None where that is known either way.

    Known to be asked: an attempt says so, in the folder's own record or in that of one of its reply limits. Known not to be: every record
    can be read, none says so, and nothing lies there that only asking leaves. A model that could not be loaded leaves that.
    """
    def holds_files(path: Path) -> bool:
        return path.is_file() or path.is_dir() and any(one.is_file() for one in path.rglob("*"))

    limits = sorted(path for path in (folder / escalate.RUNGS).glob("*") if path.is_dir())
    asked, left = False, []
    for place in (folder, *limits):
        name, record = place.relative_to(folder.parent), place / "run.json"
        if record.is_file():
            try:
                asked = asked or any(attempt.get("asked") for attempt in json.loads(record.read_text(encoding="utf-8")).get("attempts") or [])
            except (OSError, ValueError, AttributeError, TypeError):
                return "%s cannot be read" % (name / "run.json")
        elif place != folder and holds_files(place) or place == folder and any(map(holds_files, limits)):
            left.append("%s holds files and no run.json" % name)
        # Beside those, whatever this version does not know. Names that begin with a dot are locks and half-written records.
        others = sorted(one.name for one in place.glob("[!.]*") if one.name not in ("run.json", "private", escalate.RUNGS, *AFTER_ASKING))
        left += ["%s is there and no attempt says that a question was asked" % (name / one) for one in (*AFTER_ASKING, *others) if holds_files(place / one)]
    return None if asked and (folder / "run.json").is_file() or not left else left[0]


def remove_unasked(folder: Path) -> None:
    """Remove a component's folder that was begun and never asked, so that it can begin again. The one place where a run removes one."""
    if unclear(folder) or asked_before(folder):
        raise IndexError_(kept_words(folder))
    shutil.rmtree(folder)


def kept_words(folder: Path) -> str:
    return "it is not known whether questions were asked in %s: %s. Nothing in it was changed. Move the folder away to ask this benchmark from the start" % (
        folder, unclear(folder) or "it holds replies")


def settled_limits(folder: Path) -> Optional[List[int]]:
    """The reply limits that the run in this folder asks with, when it has asked any: one, or the first and those it asks again with."""
    if not asked_before(folder):
        return None
    identity = json.loads((folder / "run.json").read_text(encoding="utf-8")).get("identity") or {}
    rising, first = identity.get("escalation") or {}, (identity.get("limits") or {}).get("output_tokens_per_item")
    return list(rising["limits"]) if rising.get("escalates") and rising.get("limits") else [first] if first else None


def settled_slots(folder: Path) -> Optional[int]:
    """How many questions at once the run in this folder asks, when it has asked any."""
    if not asked_before(folder):
        return None
    return (json.loads((folder / "run.json").read_text(encoding="utf-8")).get("identity") or {}).get("concurrency", 1)


def settled_on_card(folder: Path) -> Optional[bool]:
    """Whether the run in this folder asked its server to sample on the card, when it has asked any question."""
    if not asked_before(folder):
        return None
    return bool(((json.loads((folder / "run.json").read_text(encoding="utf-8")).get("identity") or {}).get("server") or {}).get(card_sampling.FIELD))


def wait_until_free(say: Callable[[str], None], shared: bool = False) -> Optional[str]:
    """The lane refuses to start beside another model server or benchmark, or under memory pressure. Wait for it instead of failing.

    On a shared machine another run on other cards is expected, so only memory pressure is waited for.
    Returns what is still in the way after the wait, or None. The caller then ends the whole run.
    """
    waited, told, problem = 0.0, False, None
    while waited < BUSY_MINUTES * 60:
        problem = lane.readiness_problem(lane.machine_sample(), not shared and lane.competing_benchmark())
        if not problem:
            return None
        if not told:
            told = True
            say("   waiting, at most %d minutes: %s" % (BUSY_MINUTES, problem))
        time.sleep(BUSY_POLL)
        waited += BUSY_POLL
    return problem


def cache_for(cards: Optional[str], shared: bool) -> Path:
    """Where the harnesses live. Two runs at once each need their own folder, because a cache folder serves one run at a time."""
    cache = lane.default_cache()
    return cache.with_name("%s-cards-%s" % (cache.name, cards.replace(",", "-"))) if shared and cards else cache


Clear = Callable[[Dict[str, Any]], Tuple[Dict[str, Any], Optional[lane.Go]]]  # see `run_component`


def not_watched(request: Dict[str, Any]) -> Tuple[Dict[str, Any], None]:
    """The `clear` of a script that a person runs outside an index run, whose number at once is its own. Within an index run a start with this is refused."""
    return request, None


def run_agent(folder: Path, request: Dict[str, Any], cards: Optional[str], say: Callable[[str], None], cache: Path, shared: bool = False, *, clear: Clear) -> Dict[str, Any]:
    """Run or continue the agent tasks. The lane tries a task without a grade again itself, and nothing is graded twice.

    The agent-tasks lane never starts beside another run, so on a shared machine this waits for the other run to end.
    """
    record_path, note = folder / "run.json", {"outcome": None, "regrade": None, "problem": None}
    for _ in range(MOST_BREAKDOWNS):
        record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
        if record and record.get("complete") and (folder / "report.json").is_file():
            note["outcome"] = "finished"
            break
        busy = wait_until_free(say)
        if busy:
            note.update(problem="gave up after %d minutes: %s" % (BUSY_MINUTES, busy), gave_up=True)
            return note
        try:
            report, held = when_the_lane_is_free(lambda: packet.on_gpus(cards, lambda: agent_tasks.run(
                request, folder, cache, resume=record is not None, say=lambda line: say("   " + line), go=clear(request)[1])), say)  # noqa: B023 - called here and now
            if held:
                note.update(problem="gave up after %d minutes: %s" % (BUSY_MINUTES, held), gave_up=True)
                return note
        except lane.NoRoom as error:
            return over_note(error)
        except (lane.HarnessError, RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
            if str(error).startswith("interrupted"):
                note["outcome"] = "interrupted"
                return note
            note["problem"] = str(error)
            if "not started:" in str(error):
                say("   %s; trying again" % error)
                time.sleep(BUSY_POLL)
                continue
            return note
        note["problem"], note["outcome"] = None, report["stopped_by"] or "finished"
        break
    return note


# Where a number that memory decided is only a ceiling, and a short measurement chooses below it. NVIDIA cards are not here because nobody has tried it on one.
MEASURED_ON = ("metal",)
TAKES = "takes-%s.json"  # beside the kept measurements: what a model file's server took when it was last looked at here, for `plan`


# What the worker gives back, word for word, for a job that the memory estimate has no room for. It is an observation of this machine at that moment, and says
# nothing of the model or of whether the file can run here.
OVER_BUDGET = "memory estimate exceeded available budget, run not attempted"
# The same for a run that has answers already. What is complete stands behind it (`over_budget_ending`). It is not the memory guard's ending either: that one ends a
# benchmark while it is being asked, because macOS or the card says that memory is short, and this one starts nothing more, because an estimate has no room for it.
STOPPED_OVER_BUDGET = "run started, stopped before the next benchmark because the memory estimate exceeded available budget"
OVER = "over_budget"  # in a note while the run that made it still goes on: why nothing more may be started. It is taken out before the note is saved


# And where it is not known whether there is room, before the first answer or after it.
UNAVAILABLE = "run stopped before the next start because the free memory or the model's own memory figure was unavailable"


def has_answers(output: Path, panels: Iterable[str]) -> bool:
    return any(unclear(folder) or asked_before(folder) for folder in (output / "runs" / name for name in panels))


def over_budget_ending(output: Path, panels: Iterable[str], error: lane.NoRoom) -> str:
    """How a run that nobody watches ends where the memory gate lets nothing more start: which of the three it is, and what of the run is complete."""
    panels, unknown = list(panels), isinstance(error, lane.NoReading)
    complete = [COMPONENTS[name]["name"] for name in finished_here(output) if name in panels]
    if not unknown and not complete and not has_answers(output, panels):
        return OVER_BUDGET
    said = "%s, %d of %d benchmarks complete" % (UNAVAILABLE if unknown else STOPPED_OVER_BUDGET, len(complete), len(panels))
    named = "%s (%s)" % (said, ", ".join(complete).replace(": ", " "))
    return named if complete and len(named) <= 300 else said  # the Hub keeps 300 characters of a reason


ASKED_FOR, BEGAN_WITH, CHOSEN = "that was asked for", "that this run began with", "that was chosen"


def short_of(why: Mapping[str, Any], at_once: int = 1, whose: str = ASKED_FOR) -> Optional[lane.NoRoom]:
    """What a look at the memory says against a start with `at_once` questions at once. One of three: None, there is room; lane.NoRoom, there is not, for these or for
    even one; and lane.NoReading, it is not known, because the look or the model's own figures gave no numbers. Not known is never None."""
    memory = why.get("memory") or {}
    if not all(type(memory.get(name)) in (int, float) and math.isfinite(memory[name]) for name in ("free_mib", "model_and_buffers_mib", "each_mib")) or type(why.get("used")) is not int:
        return lane.NoReading("the free memory of this machine, or what this model takes of it, could not be learned")
    if over_budget(why):
        return lane.NoRoom(over_budget(why))
    if at_once < 2 or why["used"] >= at_once:
        return None
    return lane.NoRoom("%d questions at once, the number %s, need about %.1f GB with the model, and %.1f GB can be used%s" % (
        at_once, whose, *escalate.needed_and_usable(at_once, memory), "" if whose == CHOSEN else ". A run that nobody watches never changes that number by itself"))


class Gate:
    """The one place that decides, for an index run, whether a model server may be started now and with how many places.

    `ask` reads the memory for exactly the start that comes next, and never takes an earlier reading or a choice in the place of that. Its answer (`lane.Go`) is good for one start,
    and the start requires it. In a run that nobody watches:

    - Go needs a number for the free memory and one for what the model takes. Where either is missing nothing is started (lane.NoReading). The one start without the model's
      figure is the load that shows it (`first`). On an NVIDIA card a server that finds no room ends by itself, so there not knowing stops nothing.
    - A number that the run chose itself is made smaller where fewer fit, as long as the run has asked nothing with it.
    - Once it has asked a benchmark at a context, every later one at that context is asked with that number (`floor`). A request for another is a fault in the code that asks.
    - Such a number, and one that somebody named, is never changed: where it does not fit nothing is started (lane.NoRoom).

    A run that a person started goes on in every case, and is warned where a look finds too little."""

    def __init__(self, kind: str, cards: Optional[str], memory: List[Optional[Dict[str, float]]], unattended: bool, named: bool, say: Callable[[str], None], asked_with: Callable[[int], int]) -> None:
        self.kind, self.cards, self.memory, self.unattended, self.named, self.say, self.asked_with = kind, cards, memory, unattended, named, say, asked_with
        self.warned: Set[int] = set()

    def floor(self, context: int) -> int:
        """With how many at once this run has asked at this context, in this call or an earlier one. 0 where it has not, and in a run that a person watches, which nothing holds to it."""
        return self.asked_with(context) if self.unattended else 0

    def read(self, most: int, context: int) -> Tuple[int, Dict[str, Any]]:
        """How many fit now, of at most `most`, and the figures, without `memory` among them where one is missing."""
        seen = self.memory[0] if self.memory else None
        try:
            if self.kind == "metal":
                return escalate.mac_slots(most, context, seen)
            return escalate.first_slots(most, 1, context, seen, packet.on_gpus(self.cards, escalate.free_gpu_mib))
        except (KeyError, TypeError, ValueError, OverflowError, OSError):  # figures that are none
            return 1, {"asked": most, "used": 1, "because": escalate.NO_FIGURES, **({"chosen_by": escalate.BY_THIS_MAC} if self.kind == "metal" else {})}

    def against(self, why: Mapping[str, Any], at_once: int, whose: str) -> Optional[lane.NoRoom]:
        """`short_of`, as far as it keeps this machine from starting anything."""
        error = short_of(why, at_once, whose)
        return None if isinstance(error, lane.NoReading) and (self.kind != "metal" or not self.unattended) else error

    def ask(self, at_once: int, context: int, *, own: bool = False, alone: bool = False, trial: bool = False, later: Optional[bool] = None) -> lane.Go:
        """The answer for a server with `at_once` places of `context` tokens.

        `own`: this very benchmark or queue has asked with that number. `alone`: a benchmark that is only ever asked one at a time. `trial`: a measurement, whose readings are of this
        number or of none. `later`: a later reply limit, which older indexes ask with a number of its own; true where it has asked."""
        floor = 0 if self.named or own or alone or trial or later is not None else self.floor(context)
        if floor and at_once != floor:
            raise lane.NotCleared("this run has asked with %d at once at %d tokens of context, and was about to ask with %d" % (floor, context, at_once))
        least = 1 if later is False and not self.named or not (self.named or own or alone or trial or later or floor) else at_once
        whose = ASKED_FOR if self.named else BEGAN_WITH if floor or own or later else CHOSEN

        def answer(places: int, capped: Optional[Mapping[str, Any]] = None) -> lane.Go:
            return lane.Go(places, context, self.again, lambda number, size, begun: self.ask(number, size, later=begun), capped)
        if not self.unattended and (not self.memory or self.memory[0] is None):  # with --slots a person's run does not look
            return answer(at_once)
        fits, why = self.read(max(2, at_once), context)
        error = self.against(why, at_once, whose)
        if not error:
            return answer(at_once)
        if not self.unattended:
            if at_once not in self.warned:
                self.warned.add(at_once)
                self.say("   WARNING: the memory estimate was exceeded: %s. The run starts all the same, %s. Its memory guard, which stops it when memory pressure is critical, is the protection" % (
                    error, "one at a time" if at_once == 1 else "with %d at once" % at_once))
            return answer(at_once)
        if isinstance(error, lane.NoReading) or over_budget(why) or fits < least:
            raise error
        return answer(fits, why)

    def again(self, at_once: int, context: int, reading: Any = None) -> None:
        """Whether that still holds, where time has gone by since the answer. A server is about to start with this number, so it is not made smaller here."""
        if not self.unattended:
            return
        if isinstance(reading, Path):  # a second model beside the first, on the processors. What it takes is not known, so it goes by the least, its file
            if self.kind != "metal":
                return
            try:
                found = {"free_mib": float((escalate.mac_memory() or {})["mib"]), "model_and_buffers_mib": reading.stat().st_size / 2 ** 20, "each_mib": 0}
            except (KeyError, TypeError, ValueError, OSError):
                raise lane.NoReading("the free memory of this machine could not be learned") from None
            if not escalate.needed_and_usable(0, found)[1] * 1024 >= found["model_and_buffers_mib"]:
                raise lane.NoRoom("the model that plays the customer is %.1f GB, and %.1f GB can be used" % escalate.needed_and_usable(0, found))
            return
        error = self.against(self.read(max(2, at_once), context)[1], at_once, ASKED_FOR if self.named else CHOSEN)
        if error:
            raise error

    def first(self, model: Mapping[str, Any], context: int) -> lane.Go:
        """For the load that shows what the model takes. Before it that is known from an earlier load here, or not. Good only for a reading of the moment of the start."""
        def look(at_once: int, size: int, reading: Any) -> None:
            error = over_budget_before(model, self.kind, [(at_once, size)], reading) if self.unattended else None
            if error:
                raise error
        return lane.Go(1, context, look, read=False)


def over_note(error: lane.NoRoom) -> Dict[str, Any]:
    return {"outcome": None, "regrade": None, "problem": "not started, because %s: %s" % (
        "it was not known whether there is room in memory" if isinstance(error, lane.NoReading) else "the memory estimate exceeded available budget", error), OVER: error}


def over_budget(why: Mapping[str, Any]) -> Optional[str]:
    """In words, where by the memory rule's own figures not even one question at a time fits. None where one does, or where nothing is known."""
    memory = why.get("memory") or {}
    if not memory.get("estimate_exceeded"):
        return None
    return "one question at a time needs about %.1f GB with the model, and %.1f GB can be used" % escalate.needed_and_usable(1, memory)


def over_budget_before(model: Mapping[str, Any], kind: str, needs: Sequence[Tuple[int, int]], found: Optional[Mapping[str, Any]] = None) -> Optional[lane.NoRoom]:
    """`short_of` before anything is fetched or started, on a Mac, for each (questions at once, context) of `needs`. By what this model's server took when it was last loaded here. Where that is not known, by the
    size of the model file alone, which is the least that has to be in memory: every part of it is counted, also what is only mapped. lane.NoReading where macOS gives no
    figure. None elsewhere: on a card a server that finds no room ends by itself while it loads."""
    if kind != "metal":
        return None
    try:
        read = float((found or escalate.mac_memory() or {})["mib"])
        if not math.isfinite(read):
            raise ValueError
        free = max(0.0, read)
    except (KeyError, TypeError, ValueError, OSError):
        return lane.NoReading("the free memory of this machine could not be learned")
    seen: Dict[str, Any] = {}
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
        kept = lane._load(lane.default_cache() / at_once_measured.KEPT / (TAKES % split_model.kept_name(model)))
        seen = {name: float(kept[name]) for name in ("cache_mib_per_token", "other_mib", "working_set_mib", "processor_mib")}
    if seen:
        free = max(0.0, min(seen["working_set_mib"], free - seen["processor_mib"]))
    else:
        seen = {"cache_mib_per_token": 0.0, "other_mib": bytes_of(model) / 2 ** 20}
        if escalate.needed_and_usable(0, {"free_mib": free, "model_and_buffers_mib": seen["other_mib"], "each_mib": 0})[1] * 1024 >= seen["other_mib"]:
            return None
        return lane.NoRoom("the model file alone is %.1f GB, and %.1f GB can be used" % escalate.needed_and_usable(0, {"free_mib": free, "model_and_buffers_mib": seen["other_mib"], "each_mib": 0}))
    return next(filter(None, (short_of(escalate.slots_that_fit(max(2, at_once), context, seen, free)[1], at_once) for at_once, context in needs)), None)


def closing_words(fits: int, memory: Mapping[str, Any]) -> Optional[str]:
    """What a person can do where other programs keep a run from asking more at once, or None: said only where a number that engines are
    fast with, a power of two, would come within reach. From what the machine reports, without a word of which programs they are."""
    closed = memory.get("fit_with_others_closed") or 0
    if not closed or 2 ** (closed.bit_length() - 1) <= fits:
        return None
    if memory.get("estimate_exceeded"):
        return "Memory: not even one at a time fits now. Other programs hold %.1f GB. With them closed about %d would fit" % (memory["others_hold_mib"] / 1024, closed)
    return "Memory: %d at once fit%s now. Other programs hold %.1f GB. With them closed about %d would fit" % (fits, "s" if fits == 1 else "", memory["others_hold_mib"] / 1024, closed)


def at_a_terminal() -> bool:
    """Whether a person reads what is printed. Not so where a worker takes it in, or a file."""
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def largest_programs(most: int = 3) -> str:
    """The programs with the most in memory, for the terminal alone. Which programs a person uses is their own business: this goes into no file, no report and no message."""
    held: Dict[str, int] = {}
    for line in lane._output("ps", "-axo", "rss=,comm=").splitlines():
        size, _, path = line.strip().partition(" ")
        if size.isdigit() and path:
            name = next((part[:-len(".app")] for part in path.split("/") if part.endswith(".app")), path.strip().rsplit("/", 1)[-1])
            held[name] = held.get(name, 0) + int(size)
    return ", ".join("%s %.1f GB" % (name, size / 2 ** 20) for name, size in sorted(held.items(), key=lambda one: -one[1])[:most])


def say_what_closing_would_do(fits: int, why: Mapping[str, Any], say: Callable[[str], None], said: List[bool], indent: str = "   ") -> None:
    """Once in a run, before anything is asked. The names of programs only where a person is looking at a terminal: what a worker or a file takes in has the figures alone."""
    words = None if said else closing_words(fits, why.get("memory") or {})
    if words:
        said.append(True)
        say(indent + words)
        if at_a_terminal():
            print("%sThe largest now: %s" % (indent, largest_programs()), flush=True)


REPLY_SPEEDS = "reply-speeds.json"  # in the run's folder, and only there: no report has it and nothing sends it


def note_reply_speeds(output: Path, component: str, row: Mapping[str, Any], say: Callable[[str], None]) -> None:
    """Keep and say how long this benchmark's replies really took, beside the speed that the measurement gave for one reply with as many at once. The two
    together are what `at_once_measured.ROOM` can be set from. One entry for each server log: a later reply limit has its own, and can have its own number at once."""
    folder, found = output / "runs" / component, []
    chosen = [row.get("at_once_chosen") or {}, *(rung.get("at_once_chosen") or {} for rung in (row.get("escalation") or {}).get("rungs") or [])]
    for log in [folder / "private/server.log", *sorted(folder.glob(escalate.RUNGS + "/*/private/server.log"))]:
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            seen = lane.reply_speeds(log)
            if not seen:
                continue
            at_once = json.loads((log.parent.parent / "run.json").read_text(encoding="utf-8"))["identity"].get("concurrency", 1)
            totals = [one["tokens_per_second"] for why in chosen for one in (why.get("measurement") or {}).get("tried") or [] if why.get("used") == at_once == one["at_once"]]
            measured = round(totals[0] / at_once, 2) if totals else None
            found.append({"log": log.relative_to(output).as_posix(), **seen, "at_once": at_once, **({"measured_tokens_per_second_for_one_reply": measured} if totals else {})})
            slowest = seen["slowest_long_reply_tokens_per_second"]
            say("   replies: the longest took %s s, the most tokens in one %s%s. %d at once%s" % (
                format(round(seen["longest_reply_seconds"]), ","), format(seen["most_tokens_in_a_reply"], ","),
                ", the slowest of those from %s tokens on %.1f tokens a second" % (format(lane.LONG_REPLY, ","), slowest) if slowest else "",
                at_once, ", where the measurement gave %.1f for one reply" % measured if totals else ""))
    if found:
        with contextlib.suppress(OSError, ValueError):
            kept = json.loads((output / REPLY_SPEEDS).read_text(encoding="utf-8")) if (output / REPLY_SPEEDS).is_file() else {}
            write_json_atomic(str(output / REPLY_SPEEDS), {**kept, component: found})


def fastest_under(kind: str, ceiling: int, why: Mapping[str, Any], request: Mapping[str, Any], seen: Mapping[str, Any], cache: Path, say: Callable[[str], None],
                  afresh: List[bool], locked: bool = False, *, gate: Optional[Callable[[int, int], lane.Go]]) -> Tuple[int, Dict[str, Any]]:
    """(how many at once, why): the number that this server writes fastest with on this machine, of those that memory allows. `ceiling` and `why` are the
    memory rule's own answer, which stands on a backend that this measurement is not made on. Where it is made and fails, see `best_known`. `afresh` holds one True until the first measurement that a person asked for anew."""
    if ceiling < 2 or why["because"] == escalate.NO_FIGURES:
        return ceiling, dict(why)
    if kind not in MEASURED_ON:
        say("   %s" % at_once_measured.NOT_ON_THIS_BACKEND)
        return ceiling, at_once_measured.settled_by(why, {"not_measured": at_once_measured.NOT_ON_THIS_BACKEND})
    found = at_once_measured.best_known(request, ceiling, seen, cache, lambda line: say("   " + line), afresh=bool(afresh), locked=locked, gate=gate)
    if not found.get("kept"):
        afresh.clear()  # what is kept now is the fresh one
    if "not_measured" in found:
        say("   not measured how many at once is fastest: %s" % found["not_measured"])
    if "tried" not in found:
        say("   %s" % found["words"])
    else:
        say("   %s. Tokens a second %s: %s (%s)" % (found["words"], at_once_measured.RANKS_ONLY, at_once_measured.tried_words(found["tried"]), "kept, measured %s" % found["measured"] if found.get("kept") else "%.0f s" % found["seconds"]))
    chosen = at_once_measured.settled_by(why, found)
    return chosen["used"], chosen


def look_at_memory(memory: List[Optional[Dict[str, float]]], request: Dict[str, Any], cards: Optional[str], say: Callable[[str], None], cache: Path,
                   shared: bool, *, go: Optional[lane.Go]) -> Optional[Dict[str, Any]]:
    """Put into `memory` what the model's server takes on the cards, or None where that cannot be seen. Returns None, or the note of a
    benchmark that cannot be asked now: the machine stayed busy, or the run was stopped meanwhile."""
    def gave_up(why: str) -> Dict[str, Any]:
        return {"outcome": None, "regrade": None, "problem": "gave up after %d minutes: %s" % (BUSY_MINUTES, why), "gave_up": True}
    busy = wait_until_free(say, shared)
    if busy:
        return gave_up(busy)
    try:
        seen, held = when_the_lane_is_free(lambda: packet.on_gpus(cards, lambda: escalate.memory_of(request, cache, lambda line: say("   " + line), go)), say)
    except lane.NoRoom as error:
        return over_note(error)
    except lane.HarnessError:
        return {"outcome": "interrupted", "regrade": None, "problem": None}
    if held:
        return gave_up(held)
    memory.append(seen)
    if seen and "settled_mib" in seen:
        with contextlib.suppress(OSError):
            (cache / at_once_measured.KEPT).mkdir(exist_ok=True, mode=0o700)
            write_json_atomic(str(cache / at_once_measured.KEPT / (TAKES % split_model.kept_name(request["model"]))), {name: seen[name] for name in ("cache_mib_per_token", "other_mib", "working_set_mib", "processor_mib")})
    return None


# In a component's note, and only there: its programs left something running that Runner could not end for certain, and its PIDs. The component has
# no score as long as the note stands, and the call that wrote it ended there. The next call asks or regrades the component and writes a new note.
UNSETTLED = "may_still_run"
NOTHING_ELSE = "stopped. Nothing else was started."  # how the call that ended there says so. The experimental worker knows that stop by it and by the note


def run_component(folder: Path, request: Dict[str, Any], cards: Optional[str], say: Callable[[str], None], cache: Path, shared: bool = False,
                  by_this_macs_memory: bool = False, settle: Optional[Callable[..., Any]] = None, *, clear: Clear) -> Dict[str, Any]:
    """`_run_component`, and a note with UNSETTLED if a program's leftovers may still run, from the run or from the regrade. Nothing is tried again then."""
    try:
        return _run_component(folder, request, cards, say, cache, shared, by_this_macs_memory, settle, clear=clear)
    except lane.CleanupUnconfirmed as error:
        return {"outcome": None, "regrade": None, "problem": str(error), UNSETTLED: error.pids}


def _run_component(folder: Path, request: Dict[str, Any], cards: Optional[str], say: Callable[[str], None], cache: Path, shared: bool = False,
                   by_this_macs_memory: bool = False, settle: Optional[Callable[..., Any]] = None, *, clear: Clear) -> Dict[str, Any]:
    """Run or continue one panel, then grade its saved replies again offline. Returns what the report needs.
    `clear` is asked right before every start: it gives the request to start with, which can be for fewer at once, and the memory gate's answer for it."""
    record_path, note = folder / "run.json", {"outcome": None, "regrade": None, "problem": None}
    ended = ended_for_good(folder)
    if ended:  # the harness holds the conversation as finished: a continued run would load both models and end the same way
        say("   not asked again: %s" % ending_in_words(json.loads((folder / "report.json").read_text(encoding="utf-8"))))
        note["outcome"] = ended
        return note
    heard = lane._Stop.heard
    for tried in range(MOST_BREAKDOWNS):
        record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
        if record and record.get("state") == "complete" and (folder / "report.json").is_file():
            break
        busy = wait_until_free(say, shared)
        if busy:
            note.update(problem="gave up after %d minutes: %s" % (BUSY_MINUTES, busy), gave_up=True)
            return note

        def begins() -> Dict[str, Any]:
            ready, go = clear(request)
            return lane.run(ready, folder, cache, resume=record is not None, say=lambda line: say("   " + line), beside_others=shared, go=go,  # noqa: B023 - called here and now
                            **({"by_this_macs_memory": True} if by_this_macs_memory else {}), **({"settle": settle} if settle else {}))
        try:
            report, held = when_the_lane_is_free(lambda: packet.on_gpus(cards, begins), say)
            if held:  # another run of the lane has the machine: as when the machine stays busy, the run ends here and continues later
                note.update(problem="gave up after %d minutes: %s" % (BUSY_MINUTES, held), gave_up=True)
                return note
        except lane.NoRoom as error:
            if record_path.is_file() and not asked_before(folder) and tried + 1 < MOST_BREAKDOWNS:  # there was room when the lane was called and not when its server was due
                remove_unasked(folder)
                continue
            return over_note(error)  # what was asked is kept, also at an earlier reply limit
        except lane.HarnessError as error:
            if str(error).startswith("interrupted"):  # stopped while the model was loading
                note["outcome"] = "interrupted"
                return note
            note["problem"] = str(error)
            if "not started:" in str(error):  # something else began in the moment between the two looks
                say("   %s; trying again" % error)
                time.sleep(BUSY_POLL)
                continue
            return note
        note["problem"], note["outcome"] = None, last_outcome(report)
        if lane._Stop.heard != heard:  # stopped. The grades are checked when the same command continues
            return note
        if report["state"] == "complete" or note["outcome"] not in BREAKDOWNS or note["outcome"] in ("interrupted", "killed"):
            break
        say("   %s; continuing from the saved replies" % note["outcome"])
    return graded_again(folder, note, say, cache)


def graded_again(folder: Path, note: Dict[str, Any], say: Callable[[str], None], cache: Path) -> Dict[str, Any]:
    """Grade the saved replies of a finished run again offline, and add to its note how that ended."""
    if not (folder / "report.json").is_file():
        return note
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    note["outcome"] = last_outcome(report)
    if report["state"] == "complete":
        try:
            # A regrade runs saved programs again where a benchmark has any. Never outside a sandbox: the index asked for none to run there.
            doubt = contradiction(folder, report)
            regrade = None if doubt else regraded_before(folder, report)
            if regrade and differs(regrade) and runs_programs(report) and (earlier_regrade(folder, report) or {SECOND_BEGUN: True}).get(SECOND_BEGUN):
                # A regrade of programs that differs is made once more. The first one is kept beside it from before the second begins, so
                # that a stop in between does not lose that it differed. Two that differ are not made a third time.
                say("   the regrade gave other grades than the run. The programs are graded once more, and the first regrade stays on record")
                first = regrade
                write_json_atomic(str(folder / EARLIER_REGRADE), {**first, SECOND_BEGUN: True})
                regrade = lane.rescore(folder, cache, model_code_on_this_machine=False)
                write_json_atomic(str(folder / EARLIER_REGRADE), first)
            regrade = regrade or lane.rescore(folder, cache, model_code_on_this_machine=False)
            note["regrade"] = "differs" if differs(regrade) else "matches"
        except lane.HarnessError as error:
            # Two kinds. A report that is not what its own saved files say has a number in doubt, and that stands until a regrade ends
            # with grades. A regrade that could not be done says nothing about the score. An error that names no kind is of the second.
            doubt = str(error) if getattr(error, "kind", lane.REGRADE_NOT_RUN) == lane.REGRADE_CONTRADICTED else doubt
            note.update({"regrade": "failed: %s" % error}, **({"regrade_problem": doubt} if doubt else {}))  # a row then says CONTRADICTED
        except RuntimeError as error:  # another regrade of this run, or another run of the lane, has the lock
            if not locked(error):
                raise
            note["regrade"] = "failed: %s" % error
    return note


# Several benchmarks at one server ------------------------------------------------------------------------

QUEUE = "queue"  # the folder beside runs/ that holds the log and the figures of the server that they shared


def one_queue_problem(component: str, panel: str, tier: str, kind: str, model: Mapping[str, Any], escalates_: bool) -> Optional[str]:
    """Why this benchmark is asked by itself although the run asks in one queue, or None."""
    spec = COMPONENTS[component]
    if spec.get("agent") or spec.get("needs_customer") or spec.get("one_at_a_time"):
        return "it is asked one at a time"
    if not escalate.escalates(lane.load_panel(panel)):
        return "one of its questions is many replies"
    if escalates_ and not (definition.one_limit(DEFINITION, tier) and lane_escalates()):
        return "the %s tier asks again what ran out, with a larger limit" % tier_shown(tier)
    if asks_for_the_card(component, panel, tier, kind, model):
        return "its server samples on the graphics card"
    return None


def queued_before(folder: Path) -> Optional[Dict[str, Any]]:
    """The identity of the run in this folder, if it was begun in one queue and has asked."""
    if not asked_before(folder):
        return None
    identity = json.loads((folder / "run.json").read_text(encoding="utf-8")).get("identity") or {}
    return identity if queue.queued(identity) else None


def going_on_with(folder: Path) -> Optional[Tuple[int, int, Path]]:
    """(questions at once, context of each, the server's log) of the asking that a continued run in this folder goes on with. None where none was begun:
    the next one then gets its number from the memory of that moment. Of a benchmark with several reply limits it is the first that is not complete."""
    limits = sorted((path for path in (folder / escalate.RUNGS).glob("*") if path.name.isdigit()), key=lambda path: int(path.name))
    for place in limits or [folder]:
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            record = json.loads((place / "run.json").read_text(encoding="utf-8"))
            if record.get("state") != "complete":
                return record["identity"].get("concurrency", 1), record["identity"]["server"]["context_tokens"], place / "private/server.log"
    return None


def no_room_to_go_on(at_once: int, context: int, log: Path, say: Callable[[str], None]) -> Optional[str]:
    """Why a run that was begun with this many questions at once cannot go on now, or None. It keeps its number, because that is part of what it was
    begun as, and it never starts what this Mac cannot hold: so it waits for memory, for as long as for a busy machine, and then ends with what to do.

    By the memory rule's own figures. What the model and a place take is in the log of the server that asked before. One at a time always goes on, as it always starts."""
    if at_once < 2:
        return None
    try:
        with log.open("rb") as lines:  # what it wrote while it loaded is at the beginning
            seen = escalate.memory_seen(lines.read(1 << 20))
    except OSError:
        seen = None
    until, told = time.monotonic() + BUSY_MINUTES * 60, False
    say("   looking at the free memory for %d seconds: this run goes on with %d at once" % (escalate.MAC_LOOKS * escalate.MAC_LOOK_SECONDS, at_once))
    while True:
        fits, why = escalate.mac_slots(at_once, context, seen)
        if fits >= at_once:
            return None
        if time.monotonic() > until:
            break
        if not told:
            told = True
            say("   waiting, at most %d minutes: it was begun with %d at once, and memory holds %s now" % (BUSY_MINUTES, at_once, fits if "memory" in why else "no number that is known"))
        time.sleep(BUSY_POLL)
    need = " That needs %.1f GB with the model, and %.1f GB can be used." % (escalate.needed_and_usable(at_once, why["memory"])) if "memory" in why else " This Mac's free memory could not be learned."
    return "gave up after %d minutes: it was begun with %d questions at once, and a run keeps its number.%s Its replies are kept. Close other programs and give the same command again, or begin a new folder, whose number is chosen anew" % (
        BUSY_MINUTES, at_once, need)


class _NoQueue(Exception):
    """Too few at once fit for a server that several benchmarks share."""


def say_who_measured(components: Sequence[Mapping[str, Any]]) -> None:
    """Beside a number at once that a measurement chose: whether this run made the measurement or found it kept (`measured_by`), and when it was made. A benchmark
    that took what an earlier one of this run had measured has it from this run."""
    held = [one["at_once_chosen"] for one in components if ((one.get("at_once_chosen") or {}).get("measurement") or {}).get("measured")]
    mine = {why["measurement"]["measured"] for why in held if why["measurement"].get("kept") is False}
    for why in held:
        why.update(measured_by="this_run" if why["measurement"]["measured"] in mine else "an_earlier_measurement", measured_at=why["measurement"]["measured"])


def started_with_fewer(components: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """For a report: which benchmarks the memory gate started with fewer at once than had been chosen."""
    held = [(one["name"], one["at_once_chosen"]["capped"]) for one in components if (one.get("at_once_chosen") or {}).get("capped")]
    return "Started with fewer at once than was chosen, because less memory was free by then: %s" % ", ".join("%s %d instead of %d" % (name, why["to"], why["from"]) for name, why in held) if held else None


def capped_words(at_once: int, go: lane.Go) -> str:
    return "%d at once, and not the %d that were chosen: there is less free memory now that the server is to be started" % (go.at_once, at_once)


def ask_in_one_queue(output: Path, able: Sequence[str], asks_with: Callable[..., Dict[str, Any]], fit: Callable[[int], Tuple[Optional[Dict[str, Any]], int, Optional[Dict[str, Any]]]],
                     fastest: Callable[[int, int, Mapping[str, Any]], Tuple[int, Dict[str, Any]]], enough: int, cards: Optional[str], say: Callable[[str], None], cache: Path, shared: bool,
                     look_again: bool = False, *, gate: Gate) -> Dict[str, Dict[str, Any]]:
    """Run or continue these benchmarks at one server, and return a note for each as `run_component` does, before any regrade, with `asked_now`.

    Benchmarks without a note are asked one after another as usual: those that are finished, those that this folder began by themselves, and all of
    them where fewer than two can share a server or the memory holds fewer than `enough` questions at once.
    `look_again`: a run that goes on looks first whether this Mac still holds what it was begun with.
    `gate` is asked right before every start of the server, whatever was read or chosen before. A new queue can get fewer places from it."""
    folders = {name: output / "runs" / name for name in able}
    before = {name: queued_before(folder) for name, folder in folders.items() if not unclear(folder)}
    names = [name for name in before if name not in finished_here(output) and not ended_for_good(folders[name]) and (before[name] or not asked_before(folders[name]))]
    begun = [identity for identity in before.values() if identity]  # finished ones too: the folder keeps what it began with
    if not names or len(names) < 2 and not begun:
        return {}
    chosen = None
    if begun:
        context, at_once = begun[0]["server"]["context_tokens"], begun[0].get("concurrency", 1)
        names = [name for name in names if asks_with(name, at_once)["server"]["context_tokens"] <= context]
        waited = no_room_to_go_on(at_once, context, output / QUEUE / queue.LOG, say) if look_again and names else None
        if waited:
            return {name: {"outcome": None, "regrade": None, "problem": waited, "gave_up": True, "asked_now": False} for name in names}
    else:
        context = max(asks_with(name, 2)["server"]["context_tokens"] for name in names)
        unseen, at_once, chosen = fit(context)
        if unseen:
            return {name: {**unseen, "asked_now": False} for name in names}
        if at_once < enough:
            say("not in one queue: %d at once fit in memory with %s tokens of context each, and one queue needs %d. Asking one benchmark after another" % (at_once, format(context, ","), enough))
            return {}
        if chosen:
            try:
                at_once, chosen = (at_once, chosen) if gate.floor(context) else fastest(at_once, context, chosen)
            except lane.HarnessError:  # stopped meanwhile
                return {name: {"outcome": "interrupted", "regrade": None, "problem": None, "asked_now": False} for name in names}
            if at_once < 2:
                say("not in one queue: one at a time is as fast here as several. Asking one benchmark after another")
                return {}
            enough = min(enough, at_once)
    notes: Dict[str, Dict[str, Any]] = {name: {"outcome": None, "regrade": None, "problem": None, "asked_now": False} for name in names}
    heard, todo, tries = lane._Stop.heard, list(names), 0

    def begins() -> Dict[str, Any]:
        nonlocal at_once, chosen
        go = gate.ask(at_once, context, own=bool(begun) or any(asked_before(folders[name]) for name in names))
        if go.capped:
            say("   %s" % capped_words(at_once, go))
            chosen, at_once = escalate.capped(chosen, at_once, go), go.at_once
            if at_once < enough:
                raise _NoQueue()
        say("one queue: %s, %d at once, %s tokens of context each" % (", ".join(COMPONENTS[name]["name"] for name in todo), at_once, format(context, ",")))
        return queue.run([(COMPONENTS[name]["name"], asks_with(name, at_once, context), folders[name]) for name in todo], output / QUEUE, cache,
                         say=lambda line: say("   " + line), beside_others=shared, go=go)
    while tries < MOST_BREAKDOWNS:
        tries += 1
        busy = wait_until_free(say, shared)
        if busy:
            return {name: {**note, "problem": "gave up after %d minutes: %s" % (BUSY_MINUTES, busy), "gave_up": True} if name in todo else note for name, note in notes.items()}
        for name in todo:  # begun and never asked: it holds no reply, and may name another number
            if (folders[name] / "run.json").is_file() and not asked_before(folders[name]):
                remove_unasked(folders[name])
        try:
            ended, held = when_the_lane_is_free(lambda: packet.on_gpus(cards, begins), say)
        except _NoQueue:
            say("not in one queue: %d at once fit in memory now, and one queue needs %d. Asking one benchmark after another" % (at_once, enough))
            return {}
        except lane.NoRoom as error:
            if not begun and tries < MOST_BREAKDOWNS and not any(asked_before(folder) for folder in folders.values()) and (output / QUEUE / queue.LOG).is_file() and not gate.named:
                continue  # there was room when the queue was called and not when its server was due
            return {name: {**note, **over_note(error)} if name in todo else note for name, note in notes.items()}
        except lane.HarnessError as error:
            words = str(error)
            if words.startswith("interrupted"):
                return {name: {**note, "outcome": "interrupted"} if name in todo else note for name, note in notes.items()}
            if "not started:" in words:
                say("   %s; trying again" % error)
                time.sleep(BUSY_POLL)
                continue
            if words.startswith(NO_ROOM) and not begun and not any(asked_before(folder) for folder in folders.values()):
                if chosen and at_once > enough:
                    at_once -= 1
                    chosen = {**chosen, "used": at_once, "because": escalate.COULD_NOT_LOAD}
                    say("   the server could not load the model for %d questions at once; trying %d" % (at_once + 1, at_once))
                    tries -= 1  # nothing was asked, and there are only so many numbers to try
                    continue
                say("   the server could not load the model for %d questions at once in one queue. Asking one benchmark after another" % at_once)
                return {}
            return {name: {**note, "problem": words} if name in todo else note for name, note in notes.items()}
        if held:
            return {name: {**note, "problem": "gave up after %d minutes: %s" % (BUSY_MINUTES, held), "gave_up": True} if name in todo else note for name, note in notes.items()}
        again = []
        for name in todo:
            found = ended[COMPONENTS[name]["name"]]
            note = notes[name] = {"outcome": None, "regrade": None, "problem": None, "asked_now": notes[name]["asked_now"] or asked_before(folders[name]), **({"at_once_chosen": chosen} if chosen else {})}
            if isinstance(found, lane.CleanupUnconfirmed):
                note.update(problem=str(found), **{UNSETTLED: found.pids})
            elif isinstance(found, lane.HarnessError):
                note.update({"outcome": "interrupted"} if str(found).startswith("interrupted") else {"problem": str(found)})
            elif isinstance(found, BaseException):
                raise found
            elif found is None:  # it had not begun when the queue ended
                note["outcome"] = "interrupted" if lane._Stop.heard != heard else None
                again.append(name)
            else:
                note["outcome"] = last_outcome(found)
                if found["state"] != "complete" and note["outcome"] in BREAKDOWNS and note["outcome"] not in ("interrupted", "killed"):
                    again.append(name)
        if not again or lane._Stop.heard != heard or any(UNSETTLED in note for note in notes.values()):
            break
        say("   %s; continuing from the saved replies" % ", ".join("%s: %s" % (COMPONENTS[name]["name"], notes[name]["outcome"] or "not begun") for name in again))
        todo = again
    return notes


EARLIER_REGRADE = "rescore-earlier.json"  # the first regrade of a benchmark's programs, kept when it differed and a second one was made
SECOND_BEGUN = "second_regrade_begun"  # in that file until the second one has ended with grades
ONCE_DIFFERED = "regrade_once_differed"  # why a row is not verified, and the index's list of such benchmarks


def differs(regrade: Mapping[str, Any]) -> bool:
    return not (regrade.get("harness_regrade_identical") and regrade.get("authors_scorer_identical") is not False)


# Beside every LiveCodeBench score, and no reason against counting or verifying it: a standing limit of the benchmark and no finding about a run.
NOT_PROTECTED = "grades_not_protected"
SHARED_SANDBOX = ("This run is from before each problem's program had a sandbox of its own, or does not say whether it had: where all programs shared one, "
                  "a program could read the other problems' tests and change their grades.")


def protection_caveat(result: Mapping[str, Any]) -> Dict[str, Any]:
    """What a LiveCodeBench run's grades are not protected against, in the lane's own sentences of today, whatever version of them its report holds."""
    own = (result.get("grade_integrity") or {}).get("one_sandbox_per_problem")
    points = [lcb.OWN_GRADE, *([] if own else [SHARED_SANDBOX]), lcb.UNCHECKED]
    return {"caveat": NOT_PROTECTED, "items": result["questions"], "of": result["questions"], "words": " ".join(points).rstrip(".")}


def runs_programs(report: Mapping[str, Any]) -> bool:
    """Whether this benchmark is graded by running programs that the model wrote: LiveCodeBench, and SciCode's steps."""
    return lcb.FIELD in (report.get("identity") or {}) or any("steps" in item for item in report.get("items") or [])


def earlier_regrade(folder: Path, report: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The first regrade of this very report, if a second one was made because it differed. See `run_component`."""
    try:
        earlier = json.loads((folder / EARLIER_REGRADE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    same = report.get("identity_sha256") and earlier.get("identity_sha256") == report["identity_sha256"] and earlier.get("report_sha256") == lane._digest(report)
    return earlier if same else None


def differs_on(regrade: Mapping[str, Any]) -> Optional[int]:
    """On how many questions a regrade gave other grades, or None where it does not say."""
    return len({*differing(regrade, "harness_regrade"), *differing(regrade, "authors_scorer")}) or None


def noted_difference(folder: Path, note: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """For the run's own record: of which report a regrade once gave other grades, and on how many questions. None where none did.

    The lane keeps only its last regrade. So this is noted, and a later regrade that matches, by `run` or by hand, does not remove it.
    """
    if not (folder / "report.json").is_file():
        return None
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    for regrade in (earlier_regrade(folder, report), regraded_before(folder, report)):
        if regrade and differs(regrade):
            return {"report_sha256": lane._digest(report), "on": differs_on(regrade)}
    return note.get("regrade_differed") or ({"report_sha256": lane._digest(report), "on": None} if note.get("regrade") == "differs" else None)


def differing(regrade: Mapping[str, Any], key: str) -> List[str]:
    """The questions on which a regrade gave another grade than the run, by `harness_regrade` or by `authors_scorer`."""
    return sorted({str(item) for metric in (regrade.get("metrics") or {}).values() for item in metric.get(key + "_mismatches") or []})


def contradiction(folder: Path, report: Mapping[str, Any]) -> Optional[str]:
    """Why the lane's last regrade of exactly this report found that it is not what its own saved files say, or None.

    The lane removes that note when a regrade ends with grades, so where it lies beside a regrade, the regrade is the older one.
    """
    failed = lane.failed_regrade(folder, report)
    return failed["reason"] if failed and failed["kind"] == lane.REGRADE_CONTRADICTED else None


def ended_for_good(folder: Path) -> Optional[str]:
    """The ending of the run in this folder, if it is one after which the lane cannot continue it. See ENDINGS."""
    path = folder / "report.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return last_outcome(report) if cannot_continue(report) else None


def last_outcome(report: Mapping[str, Any]) -> Optional[str]:
    """How a run ended. A run with escalating limits can stop between two of them, at a budget, after an attempt that finished: its
    report then says what stopped it, and that is how the run ended."""
    stopped = (report.get(lane.ESCALATION) or {}).get("stopped_by") if report.get("state") != "complete" and isinstance(report.get(lane.ESCALATION), dict) else None
    return stopped or (report.get("attempts") or [{}])[-1].get("outcome")


def cannot_continue(report: Mapping[str, Any]) -> bool:
    """Whether a continued run would load the model and end the same way, because the harness holds as finished what cost the run its score.

    One name can mean both, so the benchmark decides. Questions without a grade are asked or graded again by a continued run, but
    not AutomationBench's tasks: those that its reader gave a reason (`no_outcome`) stay as they are.
    """
    outcome, items = last_outcome(report), report.get("items") or []
    if report.get("state") == "complete":
        return False
    if outcome == lane.TOO_MANY_WITHOUT_A_GRADE and automation.owns(items):
        held = sum(bool(item.get("no_outcome")) for item in items)
        most = max(1, int(lane.MOST_WITHOUT_A_GRADE * len(items)))
        if not any(item["status"] == "missing" for item in items):  # nothing is left to ask, so the limit that applied is the last word
            most = min(most, ((report["summary"].get("without_a_grade") or {}).get("limit") or {}).get("items", most))
        return held > most
    return outcome in (*tau2.FINAL, *ONCE_FINAL)


def regraded_before(folder: Path, report: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The regrade that an earlier call left for exactly this report, or None.

    A regrade belongs to a report when it names the report's settings and the digest of the whole report, which holds every
    reply's digest and grade. `run` asks this before it takes a saved regrade for its own, and `component_result` asks it
    for every row, so `run`, `report` and `compare` read a regrade by one rule.

    A finished component is regraded once. A continued run would otherwise grade every finished component again on
    each call, which for SciCode means running its tests in the container again, and a regrade that then failed for
    want of a network would hide the one that had matched.
    """
    saved = folder / "rescore.json"
    if not saved.is_file() or not report.get("identity_sha256"):
        return None
    try:
        earlier = json.loads(saved.read_text(encoding="utf-8"))
    except ValueError:
        return None
    same = earlier.get("identity_sha256") == report["identity_sha256"] and earlier.get("report_sha256") == lane._digest(report)
    return earlier if same and "harness_regrade_identical" in earlier else None


# Adding up ---------------------------------------------------------------------------------------------

def wilson(passed: float, total: int, z: float = 1.959964) -> List[float]:
    if not total:
        return [0.0, 1.0]
    rate, spread = passed / total, z * z / total
    middle, half = (rate + spread / 2) / (1 + spread), z * math.sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
    return [max(0.0, middle - half), min(1.0, middle + half)]


def _beta_fraction(a: float, b: float, x: float) -> float:
    """The continued fraction of the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    value = d
    for m in range(1, 400):
        for top in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + top * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + top / c
            c = c if abs(c) > tiny else tiny
            value *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return value


def _incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0 or x >= 1:
        return 0.0 if x <= 0 else 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return front * _beta_fraction(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * _beta_fraction(b, a, 1 - x) / b


def student_t(degrees: int, alpha: float = 0.05) -> float:
    """How many standard errors a two-sided interval reaches when the error itself is estimated from `degrees` + 1
    groups: 12.71 for 2 groups, 2.57 for 6, 2.09 for 20, and 1.96 for very many. The standard library has no such table."""
    def outside(t: float) -> float:
        return _incomplete_beta(degrees / 2, 0.5, degrees / (degrees + t * t))

    low, high = 0.0, 2.0
    while outside(high) > alpha:
        high *= 2
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if outside(middle) > alpha else (low, middle)
    return (low + high) / 2


def normal_z(alpha: float = 0.05) -> float:
    return NormalDist().inv_cdf(1 - alpha / 2)


def spread_interval(mean: float, error: Optional[float], groups: int, alpha: float = 0.05) -> List[float]:
    """The interval of a mean whose error was measured from the spread of its groups: MRCR's scores, SciCode's problems.

    Student's t, because few groups estimate their own spread badly: with 6 problems the interval reaches 2.57 errors,
    not 1.96. When every group came out the same the spread is zero, yet the score is not known exactly: Wilson's
    interval for that share of that many groups stands in. One group alone says nothing about its spread.
    """
    if error is None or error <= 1e-12:
        return wilson(mean * groups, groups, normal_z(alpha))
    reach = student_t(groups - 1, alpha) * error
    return [max(0.0, mean - reach), min(1.0, mean + reach)]


def replies_of(report: Mapping[str, Any], spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """One row per reply that the harness graded: the points it earned (0 to 1), its length, and the group it belongs to.

    A group is what is drawn when questions are resampled: the question itself, or for SciCode the whole problem,
    because its steps build on each other.
    """
    rows = []
    for item in report["items"]:
        if spec.get("clustered"):  # SciCode: a problem with one reply per step
            for step in item.get("steps") or []:
                rows.append({"group": str(item["item_id"]), "points": float((step.get("scores") or {}).get("passed", 0.0) >= 1.0), "source": step})
        elif "output_tokens" in item:
            value = float((item.get("scores") or {}).get(spec["metric"], 0.0))
            rows.append({"group": str(item["item_id"]), "points": value if spec.get("continuous") else float(value >= 1.0), "source": item})
    for row in rows:
        source = row.pop("source")
        # A conversation is cut off when a reply of the model in it was. The lane's own mark is also set when a limit of turns
        # or messages ended the conversation, which is no cut-off reply and is said apart.
        cut_off = source["replies_cut_off"] > 0 if type(source.get("replies_cut_off")) is int else bool(source.get("hit_token_cap"))
        # What a reply that ran out was doing: with no text outside its thinking it was still thinking. The server keeps the two apart.
        ended_in = None if type(source.get("empty_answer")) is not bool or spec.get("conversations") or spec.get("clustered") else \
            "answer" if not source["empty_answer"] else "thinking" if source.get("reasoning_characters") else "nothing"
        row.update(ended_in=ended_in, tokens=source.get("output_tokens") or 0, cut_off=cut_off, thinking_inside=bool(source.get("inline_think_tag")),
                   note=source.get("grading_note"), graded=source.get("status") == "graded", **reached(source, spec, cut_off), **emptiness(source, spec, cut_off))
    return rows


def without_a_reply(report: Mapping[str, Any], spec: Mapping[str, Any]) -> List[str]:
    """The scheduled questions of which the run saved no reply, or no reply that has a length. Beside a score they earned nothing.

    `replies_of` has no row for them, because nothing about a reply can be said of them. Whoever adds up a score or pairs questions needs them.
    """
    return [] if spec.get("clustered") else [str(item["item_id"]) for item in report["items"] if "output_tokens" not in item]


# What "reached an answer" means for each kind of benchmark, by what the lane records of a reply. Where it records nothing that says
# so, the report has no such figure and says why.
REACHED = {"single": "the reply ended on its own, within the reply limit, and holds an answer outside its thinking: text, or for a request with tools a call",
           "code": "the harness found a program in the reply"}
NOT_REACHED = {"conversations": "a conversation is many replies and has no single answer", "clustered": "the lane does not record whether a step's reply holds a program",
               "agent": "a task is many replies and has no single answer"}


def reached(source: Mapping[str, Any], spec: Mapping[str, Any], cut_off: bool) -> Dict[str, Optional[bool]]:
    """Whether one reply got as far as an answer, and whether it holds no answer at all. Both None where the lane's row cannot say.

    A single reply reached an answer when it ended by itself and says something outside its thinking: a model that is still
    thinking when the limit ends its reply has an empty answer. For programs the harness itself says whether it found one.
    """
    if spec.get("conversations") or spec.get("clustered"):
        return {"reached": None, "nothing": None}
    if spec.get("model_code"):
        found = source.get("code_found")
        return {"reached": found, "nothing": None if found is None else not found} if type(found) in (bool, type(None)) else {"reached": None, "nothing": None}
    if type(source.get("empty_answer")) is not bool:
        return {"reached": None, "nothing": None}
    return {"reached": not cut_off and not source["empty_answer"], "nothing": source["empty_answer"]}


def reply_budget(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Of a component's replies, how many reached an answer and how many ran out of tokens, as counts and as shares of the replies.

    Nothing here is measured anew: it is read from the rows that the score is read from. For a model that thinks before it answers,
    the share that reached an answer says more than the share that was cut off, because a reply cut off in its thinking has no answer at all.
    """
    count = len(rows)
    known = bool(rows) and all(row["reached"] is not None for row in rows)
    kind = next((name for name in NOT_REACHED if spec.get(name)), "code" if spec.get("model_code") else "single")
    ran_out = sum(row["cut_off"] for row in rows)
    return {"replies": count, "reached_an_answer": sum(row["reached"] for row in rows) if known else None,
            "reached_an_answer_share": sum(row["reached"] for row in rows) / count if known else None,
            "reached_an_answer_means": REACHED[kind] if known else None,
            "no_reached_an_answer_because": None if known else NOT_REACHED.get(kind, "the saved run does not record it for every reply" if rows else "there is no reply yet"),
            "ran_out_of_tokens": ran_out, "ran_out_of_tokens_share": ran_out / count if count else None,
            # Replies that hold no answer at all, however they ended. Not the rest of those that reached one: a reply that the limit cut off can hold its answer already.
            "no_answer": sum(row["nothing"] for row in rows) if known else None,
            # Cut off with no answer at all: the reply was still thinking, or for programs held none.
            "ran_out_before_an_answer": sum(row["cut_off"] and row["nothing"] for row in rows) if known else None,
            # The same replies by where the limit found them, for benchmarks whose question is one reply. None for a conversation, which is many.
            **{"ran_out_while_%s" % name: sum(row["cut_off"] and row["ended_in"] == held for row in rows) if rows and all(row["ended_in"] for row in rows) else None
               for name, held in (("thinking", "thinking"), ("answering", "answer"))}}  # one that ran out with no text of either kind is in neither


def ran_out_words(one: Mapping[str, Any]) -> Optional[str]:
    """"GPQA Diamond 12 of 50 (11 still thinking, 1 answering)": how many of a benchmark's replies the reply limit cut off, none included."""
    budget = one.get("reply_budget") or {}
    if not budget.get("replies"):
        return None
    inside = [] if not budget["ran_out_of_tokens"] or budget.get("ran_out_while_thinking") is None else [
        "%d %s" % (budget[key], words) for key, words in (("ran_out_while_thinking", "still thinking"), ("ran_out_while_answering", "answering")) if budget[key]]
    return "%s %d of %d%s%s" % (one["name"], budget["ran_out_of_tokens"], budget["replies"], " conversations" if COMPONENTS[one["component"]].get("conversations") else "", " (%s)" % ", ".join(inside) if inside else "")


def emptiness(source: Mapping[str, Any], spec: Mapping[str, Any], cut_off: bool) -> Dict[str, Any]:
    """Whether a reply is empty or next to empty, from what the lane saved of it: `empty_answer` (no text outside its thinking and no
    call), or at most NEXT_TO_NOTHING tokens. For a conversation, whether it holds such a reply. `empty` is None where that is not recorded.

    `unexplained` is the same without the replies that a limit explains: one that was still thinking when its reply limit or the context
    ended it is empty too, and that is the model's length and no fault. The lane marks a conversation once, not each reply in it. So there
    `short` counts only the replies of few tokens, and one that holds only thinking is seen in the conversation's mark alone.
    """
    if type(source.get("empty_answer")) is not bool:
        return {"empty": None, "unexplained": None, "short": None, "said": None}
    if not spec.get("conversations"):
        tokens = source.get("output_tokens")
        empty = source["empty_answer"] or (type(tokens) is int and tokens <= NEXT_TO_NOTHING)
        return {"empty": empty, "unexplained": empty and not cut_off, "short": None, "said": None}
    lengths = source.get("reply_tokens")
    known = isinstance(lengths, list) and all(type(count) is int for count in lengths)
    short, crowded = sum(count <= NEXT_TO_NOTHING for count in lengths) if known else 0, source.get("replies_cut_by_the_context") or 0
    return {"empty": source["empty_answer"] or short > 0, "unexplained": short > crowded or (source["empty_answer"] and not cut_off and not crowded),
            "short": short if known else None, "said": len(lengths) if known else None}


def empty_replies(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Of a benchmark's replies, or of its conversations, how many are empty, and whether that is so many that the score carries a mark.

    A mark and nothing else: the score, its interval, whether it is counted and whether it is verified stay as they are.
    """
    if not rows or any(row["empty"] is None for row in rows):
        return None
    empty, unexplained = sum(row["empty"] for row in rows), sum(row["unexplained"] for row in rows)
    found = {"unit": "conversation" if spec.get("conversations") else "reply", "of": len(rows), "empty": empty, "explained_by_a_limit": empty - unexplained,
             "unexplained": unexplained, "unexplained_share": unexplained / len(rows), "many": unexplained > EMPTY_MUCH * len(rows), "many_above": EMPTY_MUCH}
    if spec.get("conversations"):  # each reply in them, as far as its length says it
        known = all(row["short"] is not None for row in rows)
        found.update(replies=sum(row["said"] for row in rows) if known else None, replies_of_at_most_2_tokens=sum(row["short"] for row in rows) if known else None)
    return found


def empty_count(found: Mapping[str, Any]) -> str:
    """"21 of 48", or "24 of 36 conversations"."""
    return "%d of %d%s" % (found["unexplained"], found["of"], " conversations" if found["unit"] == "conversation" else "")


def empty_words(counts: Sequence[str]) -> str:
    return "Many empty replies (%s): %s may measure a serving fault, not the model" % (", ".join(counts), "this score" if len(counts) == 1 else "these scores")


def empty_caveat(one: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The mark on a row with many empty replies, in the shape of its other caveats. Nothing for any other row."""
    found = one.get("empty_replies") or {}
    if not found.get("many"):
        return []
    short = ", at least %d of %d replies" % (found["replies_of_at_most_2_tokens"], found["replies"]) if found.get("replies_of_at_most_2_tokens") else ""
    return [{"caveat": MANY_EMPTY, "items": found["unexplained"], "of": found["of"], "words": empty_words([empty_count(found) + short])}]


def share(value: Optional[float]) -> str:
    return "-" if value is None else "%.0f%%" % (100 * value)


def mean_and_error(groups: Mapping[str, Tuple[float, float]]) -> Tuple[float, Optional[float]]:
    """The mean of points over all replies, and its standard error when whole groups are the sample.

    For groups of one reply this is the usual error of a mean. For SciCode it is the ratio estimate over problems.
    One group alone has no error: the answer is None, never a number.
    """
    size = sum(count for _, count in groups.values())
    mean = sum(points for points, _ in groups.values()) / size
    if len(groups) < 2:
        return mean, None
    spread = sum((points - mean * count) ** 2 for points, count in groups.values()) * len(groups) / (len(groups) - 1)
    return mean, math.sqrt(spread) / size


def questions_digest(names: Iterable[Any]) -> str:
    """A digest of the questions that a row was asked, by their ids and in no order: the ids as text, sorted, as the lane digests a list."""
    return lane._digest(sorted(str(name) for name in names))


def by_question(component: str, panel: str, groups: Mapping[str, Tuple[float, int]]) -> Dict[str, Optional[str]]:
    """A row's `passed_by_question`: 1 for each question that passed and 0 for each other one, in the order of the panel's own list, so that two reports of the same
    questions (`items_sha256`) can be paired as `compare` pairs two run folders. A conversation or a task of the harness is one question here, as in the score.

    Null, with the reason, where one character cannot say it: a score in parts, a problem of several steps, whose steps are the replies that the score counts, and
    agent tasks, which `compare` pairs by their names and never in the index."""
    spec = COMPONENTS[component]
    why = "agent_tasks" if spec.get("agent") else "scores_in_parts" if spec.get("continuous") else "problems_of_several_steps" if spec.get("clustered") else None
    if why:
        return {"passed_by_question": None, "passed_by_question_because": why}
    names = [str(name) for name in lane.load_panel(panel)["item_ids"]]
    if set(names) != set(groups):  # its places would be of other questions
        return {"passed_by_question": None, "passed_by_question_because": "not_the_questions_of_its_panel"}
    return {"passed_by_question": "".join("1" if groups[name][0] >= 1.0 else "0" for name in names)}


def scheduled(panel: Mapping[str, Any]) -> int:
    """Replies a panel asks for: its questions, or for SciCode its steps."""
    return sum(panel["steps"]) if "steps" in panel else len(panel["item_ids"])


def floor_of(component: str, panel: str) -> float:
    """What a model scores on this panel without the skill it measures. See COMPONENTS."""
    spec = COMPONENTS[component]
    if spec.get("floor_from_panel"):  # tau2: the tasks that pass when the agent does nothing, counted when the panel was drawn
        pinned = lane.load_panel(panel)
        return pinned[spec["floor_from_panel"]] / scheduled(pinned)
    if spec.get("floor_share_from_panel"):  # GPQA Diamond: the panel file says what guessing scores on it
        return float(lane.load_panel(panel)[spec["floor_share_from_panel"]])
    if "floor_strata" not in spec:
        # Panels of one benchmark can have other floors: MMLU-Pro's questions have 3 to 10 choices, and each panel its own mix.
        return (spec.get("floor_by_panel") or {}).get(panel, spec["floor"])
    strata = lane.load_panel(panel)["strata"]
    return sum(stratum in spec["floor_strata"] for stratum in strata) / len(strata)


def size_of(component: str, panel: str) -> int:
    """What a component's score is a share of: questions, SciCode steps or Terminal-Bench tasks."""
    if COMPONENTS[component].get("agent"):
        return len(agent_tasks_of(component, panel))
    return scheduled(lane.load_panel(panel))


def agent_result(result: Dict[str, Any], report: Mapping[str, Any]) -> Dict[str, Any]:
    """Terminal-Bench: the share of tasks whose own tests passed, out of all scheduled tasks.

    A task that ended without its tests running counts as not passed, as in Harbor's own result. The agent-tasks lane is
    stricter and gives such a run no score at all; here the count of such tasks stands beside the score instead.
    A run that was stopped, or that has tasks left, has no score.
    """
    rows, summary = report["trials"], report["summary"]
    tokens = sorted(row.get("output_tokens") or 0 for row in rows)
    wall = report.get("wall_seconds") or 0
    if COMPONENTS[result["component"]].get("extension"):
        # What a reader of an extension's number has to know of its setting, from the task list that the run was pinned to.
        pins = agent_pins(result["component"])
        result.update(extension=True, benchmark=agent_benchmark(result["component"]), tasks=result["questions"],
                      agent_seconds_per_task=report["identity"]["request"]["limits"].get("agent_seconds_per_task", pins.get("agent_seconds_per_task")),
                      tests_outside_the_guard=agent_tasks.separate_tests(agent_tasks_of(result["component"], result["panel"])))
    result.update(
        state=report["state"], answered=len(rows), reply_limit=report["identity"]["request"]["limits"]["output_tokens_per_reply"], thinking=None,
        cut_off=None, cut_off_and_passed=0, output_tokens=summary.get("output_tokens"), median_tokens=tokens[len(tokens) // 2] if tokens else None,
        generation_seconds=None, wall_seconds=round(wall, 1), slots=1,
        tokens_per_second=round(summary["output_tokens"] / wall, 1) if wall and summary.get("output_tokens") else None,
        passed_within={}, thinking_in_answers=0, empty_answers=None, empty_replies=None, replies_with_thinking=None, harness_notes={}, regrade="graded once",
        sampling={"asked": False, "ran_on": card_sampling.PROCESSOR, "because": card_sampling.NOT_ASKED, "counts_as": batches.AS_THE_PROCESSOR},  # that lane has no such option
        outcome=report.get("stopped_by") or result.get("outcome"),
        without_tests=sum(row["status"] != "graded" for row in rows), out_of_time=summary.get("out_of_time"), turns=summary.get("turns"))
    if report.get("stopped_by") or len({row["task"] for row in rows}) != result["questions"]:
        result["state"] = "incomplete"
        return result
    passed = sum(row.get("passed") is True for row in rows)
    mean, error = mean_and_error({row["task"]: (float(row.get("passed") is True), 1) for row in rows})
    result.update(state="complete", score=mean, error=error, passed=passed, groups=len(rows), interval=wilson(passed, len(rows)), counted=error is not None)
    result["items_sha256"] = questions_digest(row["task"] for row in rows)
    result.update(by_question(result["component"], result["panel"], {}))
    result.update(measured=True, not_verified=unverified(result))
    result["verified"] = not result["not_verified"]
    if result["diagnostic"]:  # the extension's: a number of its own, and never one of the index
        result["counted"] = False
    result["remarks"] = remarks(result)
    return result


# The benchmarks of whole conversations that the lane tells whether to send the model's own earlier reasoning back.
REASONING_HISTORY = ("tau2_retail", "scicode")


def component_result(component: str, panel: str, folder: Path, note: Mapping[str, Any], on_card: Optional[Mapping[str, Any]] = None, tier: Optional[str] = None,
                     setup: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """One row of a report. With the run's `setup`, a saved run of another model file or in another mode has no score here."""
    spec = COMPONENTS[component]
    # The lane's own list decides too: nothing may count a benchmark that it calls a diagnostic, whatever the definition says.
    held = None if spec.get("agent") else lane.DIAGNOSTIC.get(lane.load_panel(panel)["benchmark"])
    result: Dict[str, Any] = {"component": component, "name": spec["name"], "panel": panel, "category": spec["category"], "floor": floor_of(component, panel),
                              "floor_is": spec.get("without_the_skill", definition.GUESSING),  # what scores the floor, in words
                              "questions": size_of(component, panel), "state": "not_run", "score": None, "counted": False,
                              # Measured: the harness graded it and there is a score. Verified is more, see `unverified`.
                              "measured": False, "verified": False, "not_verified": [],
                              "diagnostic": bool(spec.get("diagnostic")) or held is not None, "remarks": [], "machine": None, **note}
    noted = result.pop("regrade_differed", None)  # the run's own record of a regrade that differed, see `noted_difference`
    if spec.get("extension"):
        result.update(extension=True, benchmark=agent_benchmark(component), tasks=result["questions"], why_diagnostic="it is part of the extension, which is reported beside the index")
    elif result["diagnostic"]:
        result["why_diagnostic"] = spec.get("why_diagnostic") or "the public benchmark lane holds it back: %s" % held
    elif spec.get("counted_from") and result["questions"] < spec["counted_from"]:
        # A benchmark that counts only from a number of questions on: this run asks fewer, so it is asked and shown, as a diagnostic is.
        result.update(diagnostic=True, too_few_to_count={"questions": result["questions"], "counted_from": spec["counted_from"]},
                      why_diagnostic="this run asks %d %ss and it counts from %d on" % (result["questions"], unit_of(component), spec["counted_from"]),
                      why_from_there=spec.get("shown_below_that_because") or "fewer say too little")
    path = folder / "report.json"
    if not path.is_file() or UNSETTLED in note:  # what the folder holds stays there, and has no score until its programs could be tested to the end
        return result
    report = json.loads(path.read_text(encoding="utf-8"))
    # The saved run says what it asked. Under another panel's name it would be another measurement with this one's label.
    identity = report.get("identity") or {}
    asked = "%s:%s" % (identity["request"].get("benchmark", agent_tasks.BENCHMARKS[0]), identity["request"]["tasks"]) if spec.get("agent") and "tasks" in (identity.get("request") or {}) \
        else identity.get("panel_id")
    if asked and asked != panel:
        result["problem"] = "its saved run asked %s, and this run asks %s. Ask it again in a new folder" % (asked, panel)
        return result
    if setup is not None:
        recorded = (identity.get("request") or {}) if spec.get("agent") else identity
        result.update(split_model.digest_field(recorded.get("model"), "model_"))
        for what, theirs, ours in (("the model file", split_model.identity_of(recorded.get("model")), split_model.identity_of(setup["model"])), ("the mode", recorded.get("protocol"), setup.get("protocol"))):
            if theirs and theirs != ours:
                result["problem"] = "its saved run asked %s %s, and this run's setup names %s. It is not this run's score" % (what, split_model.shown(theirs), split_model.shown(ours))
                return result
    seen = machines_of(folder, report)
    result.update(machine=seen[0] if seen else None, **({"other_machines": seen[1:]} if len(seen) > 1 else {}))
    if report.get("trials") or any("output_tokens" in item or item.get("steps") for item in report.get("items") or []):  # whatever became of it. Without an answer there is nothing to show
        result.update(server=evidence.server_of(folder, report, level_of(setup or {}), ((setup or {}).get("reasoning") or {}).get("levels") or ()), harness=evidence.harness_of(identity))
    if spec.get("agent"):
        return agent_result(result, report)
    # The lane writes the floor under a tau2 score into its report. The one used here is read from the panel, and the two have to agree.
    counted_floor = report.get(spec.get("floor_from_panel") or "")
    if counted_floor is not None and counted_floor != lane.load_panel(panel)[spec["floor_from_panel"]]:
        result["problem"] = "its saved run says that %s of its tasks pass when nothing is done, and the panel says %s" % (counted_floor, lane.load_panel(panel)[spec["floor_from_panel"]])
        return result
    # Programs that the model wrote count only if they ran in a sandbox. The index asks for nothing else, and a folder from elsewhere does not change that.
    if spec.get("model_code") and identity.get(lcb.FIELD) != lcb.IN_A_SANDBOX:
        result["problem"] = "its saved run did not test the model's programs in a sandbox, and the index counts no other"
        return result
    # What the lane left in the folder decides, if it is the regrade of this very report: `run` takes a saved regrade for its own
    # by the same check. A regrade of another run, or of answers that changed since, says nothing about this score, and neither does
    # an earlier call's note that a regrade matched. A note that it failed or gave other grades stands until such a regrade is there.
    # The lane also leaves a note of a regrade that ended without grades, and of which kind that was, for exactly one report.
    noted = noted or ({"report_sha256": lane._digest(report), "on": None} if result.get("regrade") == "differs" else {})
    second, failed = regraded_before(folder, report), lane.failed_regrade(folder, report)
    doubt = contradiction(folder, report) or (None if second else result.get("regrade_problem"))
    if doubt:
        result.update(regrade=CONTRADICTED, regrade_problem=doubt)
    elif second:
        result.pop("regrade_problem", None)
        result["regrade"] = "differs" if differs(second) else "matches"
        result["regraded_by"] = "the harness and the authors' scorer" if second.get("authors_scorer_identical") is not None else "the harness"
        if result["regrade"] == "differs" and second.get("metrics"):  # on how many questions, by each of the two that graded again, and on which
            other = {key: differing(second, key) for key in ("harness_regrade", "authors_scorer")}
            result["regrade_differs_on"] = {"harness": len(other["harness_regrade"]), "of": second.get("items"),
                                            "authors_scorer": len(other["authors_scorer"]) if second.get("authors_scorer_identical") is not None else None,
                                            "items": sorted({*other["harness_regrade"], *other["authors_scorer"]})}
    elif failed and result.get("regrade") != "differs":
        result["regrade"] = "failed: %s" % failed["reason"]
    elif result.get("regrade") != "differs" and not str(result.get("regrade") or "").startswith("failed"):
        result["regrade"] = ANOTHER_RUN if (folder / "rescore.json").is_file() else None
    earlier = earlier_regrade(folder, report)
    if result["regrade"] == "differs" and runs_programs(report):
        # Programs that the model wrote are run again for a regrade, under time limits. So for them a regrade that differs is made once
        # more by `run`, and does not take the score out: what is said is on which programs the two differed, and how many of those the run's
        # own time limit had stopped. The row always says that programs were run again, also where only a note is left of the regrade.
        found = result.setdefault("regrade_differs_on", {})
        ended = {str(item.get("item_id")): item.get("program_ended") for item in report["items"]}
        found.update(programs=True, regrades=2 if earlier and not earlier.get(SECOND_BEGUN) else 1,
                     stopped_by_the_time_limit_in_the_run=sum(ended.get(name) == "out_of_time" for name in found["items"]) if spec.get("model_code") and found.get("items") else None)
    # Once a regrade of this very report gave other grades, a later one that matches does not take that away. The field is there only then.
    if result["regrade"] != "differs" and (earlier and differs(earlier) or noted.get("report_sha256") == lane._digest(report)):
        result["earlier_regrade_differed_on"] = differs_on(earlier) if earlier and differs(earlier) else noted["on"]
    summary, rows, silent = report["summary"], replies_of(report, spec), without_a_reply(report, spec)
    limit = report["identity"]["limits"]["output_tokens_per_item"]
    # With escalating limits that is the first one: a reply that ran out was asked again with a larger limit, up to the ceiling, and
    # everything the lane says of a question is about its last reply. Without them `ceiling` is None and the limit is the only one.
    rising = identity.get("escalation") if (identity.get("escalation") or {}).get("escalates") else None
    ceiling = rising.get("ceiling_tokens") if rising else None
    tokens = sorted(row["tokens"] for row in rows)
    wall = sum(attempt.get("wall_seconds") or 0 for attempt in report["attempts"])
    notes: Dict[str, int] = {}
    for row in rows:
        if row["note"]:
            notes[row["note"]] = notes.get(row["note"], 0) + 1
    for word, note in ((lane.NEAR_LIMIT, NEAR_LIMIT), (lane.ASKED_AGAIN, ASKED_AGAIN)):
        found = sum((attempt.get("server_logged") or {}).get(word, 0) for attempt in report["attempts"])
        if found:
            notes[note] = found
    result.update(
        state=report["state"], answered=len(rows), reply_limit=limit, reply_ceiling=ceiling,
        reply_limits_asked=batches.limits_path(identity),  # null where the lane asked again and its record does not say with which limits
        reply_limits_count_as=ceiling or limit, thinking=(report.get("thinking") or {}).get("verdict"),
        cut_off=sum(row["cut_off"] for row in rows), cut_off_and_passed=round(sum(row["points"] for row in rows if row["cut_off"]), 1),
        ended=sum(not row["cut_off"] for row in rows), ended_points=round(sum(row["points"] for row in rows if not row["cut_off"]), 1),
        output_tokens=summary.get("output_tokens"), median_tokens=tokens[len(tokens) // 2] if tokens else None,
        generation_seconds=summary.get("generation_seconds"), wall_seconds=round(wall, 1),
        slots=report["identity"].get("concurrency", 1), scoring_version=(identity.get("runner") or {}).get("scoring_version"), lane_sha256=(identity.get("runner") or {}).get("lane_sha256"),
        # A run that asked for the card has the lane's section. Without it a run that asked cannot tell, and one that did not was on the processor.
        sampling=report.get(card_sampling.SECTION) or {"asked": True, "ran_on": card_sampling.UNKNOWN, "because": card_sampling.NO_REPLY} if (
            identity["server"].get(card_sampling.FIELD) if "server" in identity else (on_card or {}).get("asked") and not offers_tools(component, panel)) else {"asked": False, "ran_on": card_sampling.PROCESSOR,
                                                       "because": card_sampling.TOOLS if offers_tools(component, panel) else
                                                       card_sampling.SAMPLER if (on_card or {}).get("because") == card_sampling.SAMPLER else card_sampling.NOT_ASKED},
        tokens_per_second=round(summary["output_tokens"] / wall, 1) if wall and summary.get("output_tokens") else None,
        # What the score would have been under a smaller reply limit: a reply counts only if it ended within the limit.
        # Sums as they are, so that the last step of a run without cut-off replies is the score itself; a display rounds them.
        passed_within={} if spec.get("no_limit_curve") else {
            str(step): round(math.fsum(row["points"] for row in rows if row["tokens"] <= step and not row["cut_off"]), 9) for step in LIMIT_STEPS if step <= (ceiling or limit)},
        thinking_in_answers=sum(row["thinking_inside"] for row in rows), empty_answers=summary.get("empty_answers"), reply_budget=reply_budget(rows, spec),
        empty_replies=empty_replies(rows, spec), replies_with_thinking=summary.get("items_with_reasoning"), harness_notes=notes,
        # BFCL: requests that the server answered with an error and that the harness then asked again.
        failed_attempts=(summary.get("conversations") or {}).get("failed_attempts"))
    # Beside where it ran: which other runs it is matched with. `pool`, `compare` and a Hub go by this.
    result["sampling"] = {**result["sampling"], "counts_as": batches.counts_as(result["sampling"]["ran_on"], ((setup or {}).get("model") or {}).get("sampler_sent"))}
    if queue.queued(identity):  # its time holds other benchmarks' questions, so neither it nor a speed made from it is this benchmark's
        result.update(one_queue={**(report.get(queue.FIELD) or {}), "wall_seconds_with_others": result["wall_seconds"]}, wall_seconds=None, tokens_per_second=None, generation_seconds=None)
    if level_of(setup or {}) in (OFF, NO_THINKING):
        result["asked_to_think"] = False
    if component in REASONING_HISTORY:  # a run from before the lane recorded it sent none
        result["reasoning_history"] = report.get("reasoning_history") or {"sent": "none", "because": None}
    if rising:  # what each limit gave, in the lane's own figures: the score had the run stopped there, and how many replies ran out
        told = report.get("escalation") or {}
        if told.get("wall_seconds") and told.get("output_tokens"):  # the time is all limits' together, so the speed is over every token generated in it
            result.update(wall_seconds=round(told["wall_seconds"], 1), tokens_per_second=round(told["output_tokens"] / told["wall_seconds"], 1))
        result["escalation"] = {
            "limits": list(rising.get("limits") or told.get("limits") or []), "re_asks": told.get("re_asks"), "re_asks_expected": told.get("re_asks_expected"),
            "re_asks_why": told.get("re_asks_why"), "re_asks_checked": told.get("re_asks_checked"), "re_asks_in_words": RE_ASKS.get(told.get("re_asks")),
            "not_ended_at_the_ceiling": told.get("not_ended_at_the_ceiling"), "output_tokens": told.get("output_tokens"),
            "output_tokens_asked_again": told.get("output_tokens_asked_again"),
            # Every token generated and all the time, on every limit: so are the row's time and tokens per second. The row's own tokens are of each question's last reply.
            "wall_seconds": told.get("wall_seconds"), "stopped_by": told.get("stopped_by"),
            "rungs": [{"limit": rung.get("limit"), "state": rung.get("state"), "asked": rung.get("asked"), "ended": rung.get("ended"), "ran_out": rung.get("ran_out"),
                       # How many were asked at once at this limit, and where that was worked out for it, from what: a larger limit needs a larger context for each.
                       "at_once": rung.get("at_once"), **({"at_once_chosen": rung["at_once_chosen"]} if rung.get("at_once_chosen") else {}),
                       "score_up_to_here": next((value.get("rate", value.get("mean")) for name, value in (rung.get("scores_up_to_here") or {}).items() if name == spec["metric"]), None)}
                      for rung in told.get("rungs") or []]}
    if spec.get("needs_customer"):  # a conversation with a customer: who played it, and what the lane saw of both sides
        talks = summary.get("conversations") or {}
        result["customer"] = {"label": (identity.get("customer") or {}).get("label"), "replies_cut_off": (talks.get("customer") or {}).get("replies_cut_off"),
                              "output_tokens": (talks.get("customer") or {}).get("output_tokens")}
        result["conversations"] = {key: talks.get(key) for key in (
            "ended", "replies_dropped", "passed_without_a_tool_call", "passed_on_a_limit", "refused_tool_calls", "tool_calls_not_json",
            "replies_the_server_could_not_read", "replies_cut_by_the_context", "without_an_outcome", "rounds", "replies", "tool_calls",
            "counted_as_not_passed")}
        # How near the conversations came to the context: after the longest request, would a reply of full length still have fitted?
        longest = [item.get("largest_request_tokens") for item in report["items"] if type(item.get("largest_request_tokens")) is int]
        # The context is the one this run had, which an older definition may have named smaller than today's.
        result["conversations"]["longest_request_tokens"] = max(longest) if longest else None
        result["context_tokens"] = (identity.get("server") or {}).get("context_tokens") or spec.get("context")
    if spec.get("model_code"):  # programs that the model wrote: which sandbox tested them, and what the harness noted of them
        result["model_code"] = identity[lcb.FIELD]
        result["sandbox"] = ((identity.get("harness") or {}).get("sandbox") or {}).get("kind")
        result["grade_integrity"] = report.get("grade_integrity")
        result["programs"] = {key: summary.get(key) for key in ("no_code_found", "programs_out_of_time", "programs_without_result")}
    elif spec.get("clustered") and (identity.get("harness") or {}).get("container"):  # SciCode's steps, which its harness tests in Docker and nowhere else
        result["sandbox"] = sandbox.DOCKER
    scores = summary.get("scores")
    # Questions without a grade: how many, of which kind, and whether the lane counted them as not right beside a score. Not of a run
    # that was only stopped, where they are the questions it has not asked yet.
    lost, held = summary.get("without_a_grade"), (result.get("conversations") or {}).get("counted_as_not_passed")
    if lost and (scores or report.get("no_score")):
        result["without_a_grade"] = lost
    if report["state"] != "complete":
        result.update({"no_score": report["no_score"]} if report.get("no_score") else {})
        if result.get("outcome") == last_outcome(report) and ending_in_words(report):
            result["outcome_in_words"] = ending_in_words(report)
        elif result.get("outcome") in ("harness_failed", "server_exited") and ran_out_of_graphics_memory(folder):
            result["outcome_in_words"] = NO_GRAPHICS_MEMORY  # `outcome` keeps the lane's word
        if held:  # the lane's sentence and bound are about a score, and this run has none
            result["conversations"]["counted_as_not_passed"] = {**held, "passed_if_they_had_passed": None, "rate_if_they_had_passed": None, "in_words": None}
    if report["state"] == "complete" and scores:
        score, groups = scores[spec["metric"]], {name: (0.0, 1) for name in silent}
        for row in rows:
            points, count = groups.get(row["group"], (0.0, 0))
            groups[row["group"]] = (points + row["points"], count + 1)
        mean, error = mean_and_error(groups)
        told = score["mean"] if spec.get("continuous") else score["rate"]
        if len(rows) + len(silent) != result["questions"] or abs(mean - told) > 1e-9:  # this command must read a report as the lane wrote it
            result["problem"] = "the report's replies do not add up to its score"
            return result
        # `error` is the standard error where the groups' spread gives one: for a reader, the index takes the interval below.
        result.update(score=mean, error=error, passed=None if spec.get("continuous") else score["passed"], groups=len(groups),
                      problem=None)  # a note from a later call that could not prepare this component does not undo a finished run
        # A benchmark can report a second number. One number counts, as the definition says; the other is carried beside it and shown.
        also = {name: scores[name].get("mean", scores[name].get("rate")) for name in spec.get("also_reported", ()) if name in scores}
        if also:
            result["also_reported"] = also
        if "infergrade_check" in score:  # SciCode: the lane's own hint about steps that passed without a sign of their tests
            result.update(in_doubt=score["infergrade_check"]["in_doubt"], score_without_doubt=score["infergrade_check"]["rate_without_them"],
                          problems_solved=scores["main_problem"]["passed"], tests_out_of_time=sum(item.get("tests_out_of_time") or 0 for item in report["items"]))
        # One interval for one number: this is the interval of the row, and the one the index is put together from.
        if spec.get("continuous") or spec.get("clustered"):
            result["interval"] = list(score.get("interval_95_by_problem") or spread_interval(mean, error, len(groups)))
            result["interval_from"] = "the lane's resampling of whole problems" if score.get("interval_95_by_problem") else \
                "Wilson, no spread among the %d" % len(groups) if error is None or error <= 1e-12 else "Student's t over %d %s" % (len(groups), "problems" if spec.get("clustered") else "scores")
        else:
            result["interval"] = list(score.get("wilson_95") or wilson(score["passed"], len(rows)))
        result["counted"] = error is not None
        # What the score counts as not right without a grade that says so. The score and its interval stay the harness's. The most that
        # the score could have been stands beside them and is not folded into the interval, which is about the choice of questions.
        result["caveats"] = empty_caveat(result) + [dict(one) for one in report.get("caveats") or []]
        if held and held.get("conversations"):
            result["caveats"].append({"caveat": "conversations_counted_as_not_passed", "items": held["conversations"], "of": result["questions"], "words": (
                held.get("in_words") or "%d of %d conversations outgrew a context or came to nothing that can be trusted, and count as not passed" % (
                    held["conversations"], result["questions"])).rstrip(".")})
        if spec.get("model_code"):
            result["caveats"].append(protection_caveat(result))
        if spec.get("reply_ceiling") and not rising and limit != last_limit(component, tier):
            # The definition asks this benchmark with escalating limits, and this run had one fixed limit: --reply-limit named it, the
            # folder is from an earlier definition, or this copy of the lane does not escalate yet. The score is counted, and is another measurement.
            # Not said for the tier's last limit: a run asked once with it is matched with one that reached it by earlier limits.
            result["caveats"].append({"caveat": "reply_limit_not_escalated", "items": result["questions"], "of": result["questions"], "words": (
                "one fixed reply limit of %s tokens, where the definition escalates to %s: another measurement than the definition's" % (
                    format(limit, ","), format(spec["reply_ceiling"], ",")))})
        elif definition.asks_once(DEFINITION, tier) and batches.limits_path(identity) != [spec["reply"]]:  # --reply-limit, or a run of an index that asked again what ran out
            result["caveats"].append({"caveat": "reply_limit_not_the_definitions", "items": result["questions"], "of": result["questions"], "words": (
                "asked with a reply limit of %s tokens, where the definition asks once with %s: another measurement than the definition's" % (
                    batches.limits_words(batches.limits_path(identity)), format(spec["reply"], ",")))})
        if lost or (held and held.get("conversations")):
            bound = ((lost or {}).get("scores_if_all_were_right") or {}).get(spec["metric"]) or {}
            result["score_if_all_right"] = min(1.0, bound.get("rate", bound.get("mean", told)) + (held or {}).get("conversations", 0) / result["questions"])
        result["items_sha256"] = questions_digest(item["item_id"] for item in report["items"])
        result.update(by_question(component, panel, groups))
        result.update(measured=True, not_verified=unverified(result))
        result["verified"] = not result["not_verified"]
        result["remarks"] = remarks(result)
        # Not counted: a regrade that gave other grades for the same answers or found that the report is not what its own saved files
        # say, because then the number itself is in doubt, and a diagnostic. Everything else is said beside a score that stays counted: a regrade that failed, is missing or is of another
        # run, thinking text in answers, and a regrade of programs that differs, which says nothing against the run's own grade.
        if result.get("regrade") == CONTRADICTED or (result.get("regrade") == "differs" and not runs_programs(report)):
            result["disputed"] = True  # a word of its own, because a row can also be out for another reason that `pool` lifts: too few questions
        if result["diagnostic"] or result.get("disputed"):
            result["counted"] = False
    return result


def thinking_words(one: Mapping[str, Any]) -> str:
    """How many answers hold thinking text, with their share: "3 of 300 replies hold thinking text inside the answer (1.0%)"."""
    count, talks = one["thinking_in_answers"], COMPONENTS[one["component"]].get("conversations")
    return "%d of %d %s %s thinking text inside %s (%.1f%%)" % (
        count, one["questions"], unit_of(one["component"]) + "s" if talks else "replies", "holds" if count == 1 else "hold",
        "a reply" if talks else "the answer", 100 * count / one["questions"])


def differs_words(one: Mapping[str, Any]) -> str:
    """A regrade that gave other grades, and on how many questions where the regrade says so."""
    found, unit = one.get("regrade_differs_on") or {}, unit_of(one["component"])
    if not found.get("of"):
        return "the offline regrade gave other grades than the run" + (
            ". The model's programs are run again for a regrade, and the run's own grade stays counted" if found.get("programs") else "")
    by = (["the harness's own regrade on %d" % found["harness"]] if found.get("harness") else []) + (["the authors' scorer on %d" % found["authors_scorer"]] if found.get("authors_scorer") else [])
    words = "the offline regrade gave other grades than the run: %s of %d %ss" % (" and ".join(by) or "on some", found["of"], unit)
    if not found.get("programs"):
        return words
    stopped = found.get("stopped_by_the_time_limit_in_the_run")
    return "%s%s. The model's programs are run again for a regrade, and the run's own grade stays counted%s" % (
        words, ", in two regrades" if found.get("regrades") == 2 else "",
        ". The time limit of their tests had stopped %d of those programs in the run" % stopped if stopped else
        "" if found.get("regrades") == 2 else ". The next `run` grades them once more")


def once_differed_words(one: Mapping[str, Any]) -> str:
    """Of a row whose last regrade did not differ, and an earlier one did."""
    count = one["earlier_regrade_differed_on"]
    return "an earlier offline regrade gave other grades than the run%s%s. Why is not known" % (
        " on %d %s%s" % (count, unit_of(one["component"]), "" if count == 1 else "s") if count else "",
        ", and a later one gave the run's own" if one.get("regrade") == "matches" else "")


def contradicted_words(one: Mapping[str, Any]) -> str:
    return "the offline regrade found that the report is not what its own saved files say: %s" % (one.get("regrade_problem") or "no reason was saved")


def unverified(one: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Why a measured score is not verified: each reason as a word for a program and a sentence for a reader. Empty: it is verified.

    Measured means that the harness graded the replies and the lane reported a score. Verified is more: an offline regrade
    of exactly this report's saved answers gave the same grades (`component_result` reads it) and none before it gave others, no answer is known to
    hold thinking text, which the harness grades as part of the answer, and no prompt is known to have been asked again after a cancellation near the request time limit. A benchmark without an offline regrade is measured
    and never verified. Whether a score is counted in the index is another question, answered in `component_result`.
    """
    regrade, found = one.get("regrade"), []
    if regrade == "graded once":
        found.append(("regrade_not_supported", "this benchmark has no offline regrade: it was graded once, by each task's own tests in its container"))
    elif regrade == "differs":
        found.append(("regrade_differs", differs_words(one)))
    elif regrade == CONTRADICTED:
        found.append(("regrade_contradicted", contradicted_words(one)))
    elif regrade == ANOTHER_RUN:
        found.append(("regrade_of_another_run", "the regrade in its folder is of another run, or of other answers than this report's"))
    elif str(regrade or "").startswith("failed"):
        found.append(("regrade_failed", "the offline regrade %s" % regrade))
    elif regrade != "matches":
        found.append(("regrade_missing", "the offline regrade has not run"))
    if "model_sha256" in one and not one["model_sha256"] and regrade != "graded once":
        found.append(("model_not_recorded", "its saved run does not record which model file it asked"))
    if "earlier_regrade_differed_on" in one:
        found.append((ONCE_DIFFERED, once_differed_words(one)))
    if one.get("thinking_in_answers"):
        found.append(("thinking_in_answers", thinking_words(one)))
    if (one.get("harness_notes") or {}).get(ASKED_AGAIN):  # only where the lane saw the same prompt come back (`cancelled_near_the_limit`), never for a request that was only cancelled
        found.append((TIMEOUT_RETRY, TIMEOUT_RETRY_WORDS))
    return [{"reason": reason, "words": words} for reason, words in found]


def not_verified_words(entries: Iterable[Mapping[str, Any]]) -> str:
    """The reasons of several rows in one line, each row named once: "IFBench: the offline regrade has not run; MRCR: ..."."""
    by_name: Dict[str, List[str]] = {}
    for entry in entries:
        by_name.setdefault(entry["name"], []).append(entry["words"])
    return "; ".join("%s: %s" % (name, ", and ".join(words)) for name, words in by_name.items())


def cut_off_at(one: Mapping[str, Any]) -> str:
    """The reply limit that a row's `cut_off` is about, in tokens: the last one. `reply_limit` is the first, and what ran out there was asked again."""
    return format(one.get("reply_ceiling") or one["reply_limit"], ",")


NEAR_LIMIT = "requests that were cancelled near the request time limit"  # in `harness_notes`, with their number. By itself no word against `verified`
ASKED_AGAIN = "times that the same prompt was asked again after that, at least"


TIMEOUT_RETRY, TIMEOUT_RETRY_WORDS = "request_timeout_retry", "the same prompt was asked again after a cancellation near the request time limit"  # in `not_verified`. The number is in a remark


def asked_again_words(count: int) -> str:
    """A number and fixed words: it leaves the machine as one of the remarks. What was seen, and not why."""
    return "in at least %d case%s the same prompt was asked again after a cancellation near the request time limit" % (count, "" if count == 1 else "s")


def near_limit_words(count: int) -> str:
    return "%d request%s cancelled near the request time limit" % (count, " was" if count == 1 else "s were")


def remarks(one: Mapping[str, Any]) -> List[str]:
    """What a reader has to know before trusting or comparing this score. Each line is a fact of this run."""
    said, questions = [caveat["words"] for caveat in empty_caveat(one)], one["questions"]  # first: such a score may say nothing about the model
    unread = sum(count for note, count in one["harness_notes"].items() if note in ("invalid_response_format", "no_response"))
    if one.get("too_few_to_count"):
        said.append("shown, not counted: %s" % one["why_diagnostic"])
    elif one.get("extension"):
        said.append("part of the extension: its own number, never part of the index")
        if one.get("tests_outside_the_guard"):
            said.append("its tasks' tests ran in a container of their own, which Harbor starts outside the lane's network guard")
        if COMPONENTS[one["component"]].get("published_differs"):
            said.append("not comparable with published scores: %s" % COMPONENTS[one["component"]]["published_differs"])
        elif one.get("agent_seconds_per_task"):
            said.append("the agent had %d minutes a task" % round(one["agent_seconds_per_task"] / 60))
    elif one.get("diagnostic"):
        said.append("a diagnostic, shown and never counted: %s" % one["why_diagnostic"])
    if one["thinking_in_answers"]:  # a caveat at any share: the score is shown and counted, and can be off by that many
        said.append("%s, %s. The score can be off by that many %ss" % (
            thinking_words(one), "so the server did not keep thinking apart from the reply" if COMPONENTS[one["component"]]["category"] == "tool_use"
            else "which the harness then grades as answer", unit_of(one["component"])))
    said += [caveat["words"] for caveat in one.get("caveats") or [] if caveat["caveat"] != MANY_EMPTY]
    if one.get("regrade") == "graded once":
        said.append("graded once, by each task's own tests in its container. There is no offline regrade for agent tasks")
        if one.get("without_tests"):
            said.append("%d of %d tasks ended without their tests running and count as not passed, as in Harbor's own result" % (one["without_tests"], questions))
        if one.get("out_of_time"):
            said.append("%d tasks ran out of their time, which depends on this machine's speed" % one["out_of_time"])
    elif one.get("regrade") == "differs":
        said.append("%s%s" % ("" if (one.get("regrade_differs_on") or {}).get("programs") else "NOT COUNTED: ", differs_words(one)))
    elif one.get("regrade") == CONTRADICTED:
        said.append("NOT COUNTED: %s" % contradicted_words(one))
    elif one.get("regrade") != "matches":
        said.append("%s, so the score rests on the run's own grading alone" % next(why["words"] for why in unverified(one) if why["reason"].startswith("regrade")))
    if "earlier_regrade_differed_on" in one:
        said.append(once_differed_words(one))
    if one["harness_notes"].get(NEAR_LIMIT):
        said.append(near_limit_words(one["harness_notes"][NEAR_LIMIT]))
    if one["harness_notes"].get(ASKED_AGAIN):
        said.append(asked_again_words(one["harness_notes"][ASKED_AGAIN]))
    if one.get("error") is None:
        said.append("NOT COUNTED: one %s alone is too little for an error, so it cannot enter the index" % unit_of(one["component"]))
    if (one.get("cut_off") or 0) > CUT_OFF_MUCH * questions and one.get("reply_limit"):
        ended = ""  # what the replies that were not cut off scored tells how much the limit may hide
        if one.get("ended") and not COMPONENTS[one["component"]].get("conversations") and one.get("passed") is not None:
            ended = "; %g of the %d that ended passed" % (one["ended_points"], one["ended"])
        # A reply that the harness could not read an answer in is often one that was cut off. Where the two counts are equal they are said
        # together, as two counts: the report does not know that they are the same replies.
        said.append("%d of %d %s cut off at %s tokens%s%s, so the limit may decide this score%s" % (
            one["cut_off"], questions, "%ss had a reply" % unit_of(one["component"]) if COMPONENTS[one["component"]].get("conversations") else "replies",
            cut_off_at(one), ", the last limit" if one.get("reply_ceiling") else "",
            " and %d had no readable answer" % unread if unread == one["cut_off"] else "", ended))
        unread = 0 if unread == one["cut_off"] else unread
    if one["component"] == "bfcl_single" and one.get("cut_off_and_passed"):  # however few: each is a point for no answer at all
        said.append("%g replies were cut off before any call and still pass, because their requests want no call. Without them the score is %.1f%%" % (
            one["cut_off_and_passed"], 100 * (one["score"] - one["cut_off_and_passed"] / questions)))
    if one.get("customer"):
        said.append("customer played by %s on the processor. Compare only with runs that had the same customer, not with published numbers" % (
            one["customer"].get("label") or "a second model"))
        talks = one.get("conversations") or {}
        limited = sum(count for ending, count in (talks.get("ended") or {}).items() if ending in ("turn_limit", "message_limit"))
        if limited:
            said.append("%d conversations ended on the limit of turns or messages, not by the customer, and were graded as they stood%s" % (
                limited, ". %d of them passed all the same" % talks["passed_on_a_limit"] if talks.get("passed_on_a_limit") else ""))
        unread, broken = talks.get("replies_the_server_could_not_read") or 0, talks.get("tool_calls_not_json") or 0
        if unread or broken:  # both are the model's own failure: it wrote a call that nothing could read
            said.append("the model wrote %d tool calls that could not be read: %d replies that the server could not read at all, each of which cost the model "
                        "its turn, and %d calls whose arguments were no JSON, which were refused with a message to the model" % (unread + broken, unread, broken))
        longest, context = talks.get("longest_request_tokens"), one.get("context_tokens")
        if longest and context and one.get("reply_limit") and longest + one["reply_limit"] > context:
            said.append("the longest request had %s tokens of the context's %s, so a reply of full length after it would not have fitted" % (format(longest, ","), format(context, ",")))
        if talks.get("passed_without_a_tool_call"):
            said.append("%d conversations passed without any tool call, which the agent did not earn: the task wanted nothing changed" % talks["passed_without_a_tool_call"])
        if one["customer"].get("replies_cut_off"):
            said.append("%d of the customer's replies were cut off at its own limit" % one["customer"]["replies_cut_off"])
        if talks.get("replies_dropped"):
            said.append("%d replies were thrown away by the harness with their turn, which the limit of replies, a reply that the server could not read or an error "
                        "inside a tool had ended; what they had changed in the shop stayed changed" % talks["replies_dropped"])
    if one.get("failed_attempts") and one.get("customer"):  # here the count holds every try without a reply, the client's own repeats too
        said.append("%d tries of requests to the model got no reply. Where a later try was answered, the reply graded here is that later one" % one["failed_attempts"])
    elif one.get("failed_attempts"):
        said.append("%d requests failed at the server and were asked again, most often after a tool call that it could not read. "
                    "A reply graded here can be a later try" % one["failed_attempts"])
    for name, value in (one.get("also_reported") or {}).items():
        said.append("the benchmark's %s is %.1f%%. It is shown here, and %s is the number of this row" % (name, 100 * value, COMPONENTS[one["component"]]["metric"]))
    if one.get("model_code"):
        programs = one.get("programs") or {}
        said.append("programs tested in %s. Compare only with runs that used the same kind of sandbox" % (
            SANDBOXES.get(one.get("sandbox"), "a sandbox that the report does not name")))
        if programs.get("no_code_found"):
            said.append("%d %s held no program and fail%s" % (programs["no_code_found"], "reply" if programs["no_code_found"] == 1 else "replies", "s" if programs["no_code_found"] == 1 else ""))
        if programs.get("programs_out_of_time"):
            said.append("%d program%s hit the time limit of the tests, which depends on this machine's speed" % (
                programs["programs_out_of_time"], "" if programs["programs_out_of_time"] == 1 else "s"))
        if programs.get("programs_without_result"):
            said.append("%d failed programs left no result: the process crashed, was killed or could not be started" % programs["programs_without_result"])
    if one["interval"][0] <= one["floor"] and one["floor"] > 0:
        said.append("not clearly above %s, which scores %.1f%%" % (one.get("floor_is") or definition.GUESSING, 100 * one["floor"]))
    if unread:
        said.append("%d replies had no readable answer and count as wrong" % unread)
    if one.get("in_doubt"):
        said.append("%d passed steps may not have been tested: their code can end the program before the tests run. Without them the score is %.1f%%" % (
            one["in_doubt"], 100 * one["score_without_doubt"]))
    if one.get("tests_out_of_time"):
        said.append("%d steps were stopped by the 5-minute test clock, which depends on this machine's speed" % one["tests_out_of_time"])
    if one.get("replies_with_thinking") == 0 and one.get("asked_to_think", True):
        said.append("no reply shows any thinking, although it was switched on")
    return said


def together(parts: List[Tuple[float, float, Sequence[float]]]) -> Tuple[float, float, float]:
    """A weighted sum of independent scores and its interval, from (weight, score, the score's own interval).

    The distance from each score down to the low end of its interval is weighted, squared and added, and the root is
    the sum's distance down; the same upwards. Intervals that reach further on one side, as Wilson's do near 0 and
    100%, keep that shape, and a sum of one score has that score's interval.
    """
    value = sum(weight * score for weight, score, _ in parts)
    below = math.sqrt(sum((weight * max(0.0, score - interval[0])) ** 2 for weight, score, interval in parts))
    above = math.sqrt(sum((weight * max(0.0, interval[1] - score)) ** 2 for weight, score, interval in parts))
    return value, value - below, value + above


def index_of(results: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """The mean of the measured categories, each the mean of its counted components. A missing component is never a zero.

    Its interval is put together from the intervals of the components' rows and from nothing else. Each component's
    questions are an independent sample, and each reply is one draw of the model.
    """
    counted = [one for one in results if one["counted"]]
    categories: Dict[str, Any] = {}
    for name in CATEGORIES:
        ones = [one for one in counted if one["category"] == name]
        if ones:
            categories[name] = {"exact": 100 * sum(one["score"] for one in ones) / len(ones), "ones": ones, "components": [one["component"] for one in ones]}
    index: Dict[str, Any] = {"index": INDEX, "definition_sha256": DEFINITION["sha256"], "value": None, "interval": None,
                             "components_counted": [one["component"] for one in counted],
                             "components_missing": [one["component"] for one in results if not one["counted"] and not one["diagnostic"]],
                             "diagnostics": [one["component"] for one in results if one["diagnostic"]],
                             "categories_measured": len(categories), "categories": {}, "not_in_this_run": NOT_IN_THIS_RUN,
                             # An index is verified only when every score counted in it is. Without a number there is nothing to verify.
                             "verified": None, "not_verified": [],
                             # Every row of which a regrade ever gave other grades, counted or not.
                             ONCE_DIFFERED: [one["component"] for one in results if "earlier_regrade_differed_on" in one or one.get("regrade") == "differs" or one.get(ONCE_DIFFERED)]}
    if not categories:
        return index
    value, low, high = together([(100 / len(categories) / len(category["ones"]), one["score"], one["interval"])
                                 for category in categories.values() for one in category["ones"]])  # rounded only where it is shown
    index.update(value=round(value, 1), interval=[round(max(0.0, low), 1), round(min(100.0, high), 1)],
                 complete=all(one["counted"] for one in results if not one["diagnostic"]),
                 categories={name: {"value": round(one["exact"], 1), "components": one["components"]} for name, one in categories.items()},
                 verified=all(one.get("verified") for one in counted),
                 not_verified=[{"component": one["component"], "name": one["name"], **why} for one in counted for why in one.get("not_verified") or []])
    return index


def unit_of(component: str) -> str:
    spec = COMPONENTS[component]
    return spec.get("unit") or ("task" if spec.get("agent") else "problem" if spec.get("clustered") else "conversation" if spec.get("conversations") else "question")


# How a run ended, in the lane's word and in words for a reader. Only endings that need explaining are here.
# Where the harness holds what cost the run its score as finished, a continued run would end the same way: such a sentence says so, and the
# run does not start that component again (`cannot_continue`). A test fails when an adapter gains a name that has no sentence here.
CANNOT_CONTINUE = "The lane cannot continue such a run: to ask this benchmark again, remove its folder under runs/"
ENDINGS = {
    # tau2's conversations and AutomationBench's tasks. The first name is both benchmarks' and BFCL's, for the same thing.
    automation.SERVER_FAILED: "the model's server failed on one reply every time it was asked: no connection, a time-out or another error of the server. The same command continues and asks that one again",
    "the_customers_server_kept_failing_on_one_reply": "the customer model's server failed on one reply every time it was asked. The same command continues and asks that conversation again",
    tau2.TOO_MANY: "more conversations came to nothing that can be trusted than a score can stand beside, so nothing was scored: this is not a score of 0%. " + CANNOT_CONTINUE,
    "memory_pressure_critical": "started, stopped at the memory guard, because memory pressure was critical. That does not say that the file cannot run on this machine. The same command continues",
    "customer_server_exited": "the customer model's server went away. The same command continues",
    # Any benchmark's. The lane says how many, and of which kind, in the report's `no_score`: see `ending_in_words`.
    lane.TOO_MANY_WITHOUT_A_GRADE: "more questions have no grade than a score can stand beside, so nothing was scored: this is not a score of 0%",
    "the_grader_could_not_test_a_program": "the grader could not test the model's programs: none of them gave a result, which says something about where they ran and nothing about the model. The same command has the saved replies tested again",
    lane.RECORDED_TWICE: "a question was recorded twice, and a question that is graded twice is a wrong count",
    # Endings of folders from before a single such conversation or task stopped costing a run its score. Of this version's runs only
    # BFCL's end so, by the first name, and would again in the same context. The older folders are still read, and cannot be continued.
    "a_conversation_did_not_fit_the_context": "a conversation grew longer than the model's context: a request was refused as too long, or a reply ended where the context did. " + CANNOT_CONTINUE,
    "a_conversation_did_not_fit_the_customers_context": "a conversation grew longer than the customer model's context. " + CANNOT_CONTINUE,
    "the_customer_ended_a_conversation_before_the_agent_replied": "the customer model ended a conversation before the model was asked anything. " + CANNOT_CONTINUE,
    "a_conversation_ended_without_a_closing_word_or_a_known_limit": "a conversation ended neither by the customer's closing word nor by a limit that the lane set, so its grade says nothing. " + CANNOT_CONTINUE,
    "a_reply_of_the_agent_has_no_known_ending_or_length": "a reply of the model ended in a way the lane does not know, or has no known length. " + CANNOT_CONTINUE,
    "a_reply_of_the_customer_has_no_known_ending_or_length": "a reply of the customer model ended in a way the lane does not know, or has no known length. " + CANNOT_CONTINUE,
    "the_harness_gave_a_conversation_no_single_grade": "the harness gave a conversation no single grade of passed or failed. " + CANNOT_CONTINUE,
    "a_task_did_not_fit_the_context": "a task grew longer than the model's context: a request was refused as too long, or a reply ended where the context did. " + CANNOT_CONTINUE,
    "server_log_does_not_account_for_every_reply": "the server's log does not show every reply of a task, so their lengths are not known. " + CANNOT_CONTINUE,
    "a_task_ended_in_no_known_way": "a task ended in a way the lane does not know, or a reply of it is longer than its limit. " + CANNOT_CONTINUE,
    "the_harness_gave_a_task_no_single_grade": "the harness gave a task no single grade of passed or failed. " + CANNOT_CONTINUE,
}
ONCE_FINAL = (*tau2.OUTGREW, *tau2.OTHER, automation.OUTGREW_THE_CONTEXT, *automation.NO_OUTCOME[2:])  # the last group above


NO_GRAPHICS_MEMORY = "the model's server ran out of graphics memory, by its own log. The same command continues from the saved replies"
# llama-server's own lines: Metal's, CUDA's and those of its buffers. The same words about ordinary memory name the processor's buffer.
_NO_GRAPHICS_MEMORY = re.compile(rb"^(?!.*cpu).*(?:kIOGPUCommandBufferCallbackErrorOutOfMemory|out of memory|failed to allocate)", re.IGNORECASE | re.MULTILINE)


def ran_out_of_graphics_memory(folder: Path) -> bool:
    """Whether the server of this run's last attempt says so in its log. With escalating limits that is the attempt at the limit that was asked last."""
    logs = [path for path in (folder / "private/server.log", *folder.glob(escalate.RUNGS + "/*/private/server.log")) if path.is_file()]
    if not logs:
        return False
    log, start = max(logs, key=lambda path: path.stat().st_mtime), 0
    with contextlib.suppress(OSError, ValueError, LookupError, TypeError, AttributeError):  # without the record the whole log is this attempt's
        start = int(json.loads((log.parent.parent / "run.json").read_text(encoding="utf-8"))["attempts"][-1].get("server_log_start") or 0)
    with log.open("rb") as lines:
        lines.seek(start)
        return any(map(_NO_GRAPHICS_MEMORY.search, lines))


def ending_in_words(report: Mapping[str, Any]) -> Optional[str]:
    """How this run without a score ended, as a sentence, or None where the lane's own word needs no explaining.

    Where the lane itself says why there is no score, with its counts, that is the sentence, and what can be done about it follows.
    """
    outcome = last_outcome(report)
    words = (report.get("no_score") or {}).get("words") or ENDINGS.get(str(outcome))
    if outcome == lane.TOO_MANY_WITHOUT_A_GRADE:
        return "%s. %s" % (words, CANNOT_CONTINUE if cannot_continue(report) else "The same command asks what has no reply and has the saved replies graded again")
    if outcome == lane.RECORDED_TWICE:
        return "%s. If the same command ends so again, remove this benchmark's folder under runs/ to ask it from the start" % words
    return words


def in_words(one: Mapping[str, Any]) -> Optional[str]:
    """How a row's run ended, for a reader."""
    return one.get("outcome_in_words") or ENDINGS.get(str(one.get("outcome")), one.get("outcome"))


def why_not_counted(one: Mapping[str, Any]) -> str:
    """In a few words, why this component is not in the index. Every way out of the index has its own words."""
    if one.get("problem"):
        return str(one["problem"])
    if one["score"] is None:
        return "not run" if one["state"] == "not_run" else "no score: %s" % in_words(one)
    if one.get("too_few_to_count"):
        return "asked and shown: it counts from %d %ss on" % (one["too_few_to_count"]["counted_from"], unit_of(one["component"]))
    if one["diagnostic"]:
        return "a diagnostic"
    if one.get("regrade") == "differs":
        return "the offline regrade gave other grades"
    if one.get("regrade") == CONTRADICTED:
        return "its report is not what its own saved files say"
    if one.get("error") is None:
        return "one %s alone" % unit_of(one["component"])
    return "not counted"


def not_measured(index: Mapping[str, Any], results: List[Mapping[str, Any]], setup: Mapping[str, Any]) -> List[str]:
    """What the index is meant to hold and this run lacks, each with its reason. With any of it, the number is an estimate:
    the mean of the categories that were measured stands in for the whole."""
    left, lacking, why = setup.get("left_out") or {}, [], why_not_counted
    tier, meant = TIERS.get(setup["tier"], {}), expected()
    not_asked = "not part of the %s tier" % tier_shown(setup["tier"])  # a tier may leave a counted component out. The index lacks it all the same

    for name, label in CATEGORIES.items():
        mine = [part for part in COMPONENTS if COMPONENTS[part]["category"] == name and not COMPONENTS[part].get("diagnostic")]
        ran = [one for one in results if one["component"] in mine and not one["counted"]]
        outside = [part for part in mine if part in meant and part not in tier and part not in setup["panels"]]
        if name not in index["categories"]:
            reasons = [left[part] for part in mine if part in left] + ["%s, %s" % (one["name"], why(one)) for one in ran] + NOT_IN_THIS_RUN.get(name, [])
            reasons += [not_asked] if outside and not any(part in tier for part in mine) else []
            lacking.append("%s (%s)" % (label, reasons[0] if reasons else "not in this run"))
        else:
            lacking += ["%s (%s)" % (one["name"], why(one)) for one in ran]
            lacking += ["%s (%s)" % (COMPONENTS[part]["name"], left.get(part, "not in this run")) for part in tier if part in mine and part not in setup["panels"]]
            lacking += ["%s (%s)" % (COMPONENTS[part]["name"], not_asked) for part in outside]
    return lacking


def projection_lacks(results: List[Mapping[str, Any]]) -> Dict[str, List[str]]:
    """For each tier, the components it asks that this run did not, so that no projected figure is taken for the whole tier's time."""
    here = {one["component"] for one in results}
    return {other: [COMPONENTS[name]["name"] for name in panels if name not in here] for other, panels in TIERS.items() if any(name not in here for name in panels)}


def projections(results: List[Mapping[str, Any]], tier: str) -> Dict[str, Any]:
    """Hours the other tiers would take for this model on this machine, at the tokens per question and the speed seen here.

    Only for the components that this run asked: one that another tier adds is in no figure, and `projection_lacks` names it.
    """
    hours: Dict[str, Any] = {}
    for other, panels in TIERS.items():
        total = 0.0
        for one in results:
            if one["component"] not in panels:  # Terminal-Bench belongs to no tier
                continue
            if not one.get("answered") or not one.get("wall_seconds"):
                total = float("nan")
                break
            total += one["wall_seconds"] / one["answered"] * size_of(one["component"], panels[one["component"]])
        if not math.isnan(total) and total > 0:
            hours[other] = round(total / 3600, 2)
    return hours


def percent(value: Optional[float]) -> str:
    return "   -  " if value is None else "%5.1f%%" % (100 * value)


def duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    return "%d min" % round(seconds / 60) if seconds < 5400 else "%.1f h" % (seconds / 3600)


def other_versions(summary: Mapping[str, Any]) -> List[str]:
    """Components that another version of this command asked than the one named as the run's, a line for each version."""
    others: Dict[str, List[str]] = {}
    for one in summary["components"]:
        if one.get("commit") and one["commit"] != summary["setup"]["commit"]:
            others.setdefault(one["commit"], []).append(one["name"])
    return ["%s asked by another version, %s" % (", ".join(names), version) for version, names in others.items()]


def about_the_index(summary: Mapping[str, Any]) -> List[str]:
    """Everything that is true of the index beyond its first lines, in full sentences: for the block "Read before using a score"."""
    index, lines = summary["index"], [words for words in [asked_under_words(summary.get("asked_under"))] if words]
    if index["value"] is None:
        return lines
    if index.get("estimated"):
        lines.append("* Estimated from what was measured. Not measured: %s" % ", ".join(index["not_measured"]))
    if index.get("empty_replies"):
        lines.append("EMPTY REPLIES: %s. Such a reply has no text and no tool call, or at most %d tokens, and no reply limit explains it. It is graded as it is, "
                     "and the score is part of this index" % (", ".join("%s %s" % (one["name"], empty_count(one)) for one in index["empty_replies"]), NEXT_TO_NOTHING))
    if index.get("cut_off_much"):
        lines.append("REPLY LIMIT: %s. %s" % ("; ".join(index["cut_off_much"]), CUT_OFF_WORDS))
    if index.get("thinking_much"):
        lines.append("THINKING TEXT: %s. %s" % ("; ".join(index["thinking_much"]), THINKING_WORDS))
    # Verified is more than measured, and said when it holds. An index that is not is shown as it is, with what lacks it:
    # no mark on the number, which is the asterisk's place and means that the number stands for less than the index.
    if index.get("verified"):
        lines.append(capability_index_html.VERIFIED)
    elif index.get("verified") is False:
        lines.append("Not verified: %s" % not_verified_words(index["not_verified"]))
    lines += list(index["beside"])
    lines.append("Compare only with an index of the same tier and components. Overlapping intervals decide nothing: `compare` pairs the answers.")
    return lines


def extension_lines(summary: Mapping[str, Any]) -> List[str]:
    """The extension's block of a text report: under the index and apart from it, one line for each benchmark with its tasks passed."""
    found = summary.get("extension") or {}
    if not found.get("components") and not found.get("left_out"):
        return []
    lines = ["", "EXTENSION %s Its own numbers, never part of the index and not averaged with each other." % (found.get("question") or "")]
    for one in found.get("components") or []:
        if one["score"] is not None:
            result = "%d of %d tasks passed  (%.1f%%, 95%% interval %.1f to %.1f)" % (one["passed"], one["tasks"], 100 * one["score"], 100 * one["interval"][0], 100 * one["interval"][1])
        else:
            result = "no result: %s (%s of %d tasks done)" % (one.get("problem") or ("not run" if one["state"] == "not_run" else in_words(one)), one.get("answered", 0), one["tasks"])
        lines.append("          %-18s %s   %s%s" % (one["name"], result, one["panel"], " · %s" % duration(one["wall_seconds"]) if one.get("wall_seconds") else ""))
    lines += ["          %-18s not asked: %s" % (COMPONENTS[name]["name"], why) for name, why in (found.get("left_out") or {}).items()]
    return lines


def text_report(summary: Mapping[str, Any]) -> str:
    index, setup = summary["index"], summary["setup"]
    lines = ["InferGrade %s, %s (%s): %s" % (definition.index_words(DEFINITION), definition.state_words(DEFINITION), index["index"], (summary.get("measured_on") or {}).get("words") or "measured on this model file, on this machine"), "",
             "Model     %s  (%s...)%s" % (setup["model"]["label"], split_model.shown(split_model.identity_of(setup["model"])) if split_model.FIELD in setup["model"] else "sha256 %s" % setup["model"]["sha256"][:16], " · quant by %s (%s)" % (
                 capability_index_html.maker_words(setup["model"]), setup["model"]["source"]["repository"]) if (setup["model"].get("source") or {}).get("provider") else ""),
             "Machine%s" % ("s  %d: see each row" % len(setup["machines"]) if setup.get("machines") else "   %s" % (
                 ", ".join("%s" % gpu["name"] for gpu in setup["machine"]["gpus"]) or setup["machine"].get("chip") or setup["machine"]["system"])),
             "Setup     tier %s · %s · seed %s · %s · cards %s · %s%s" % (
                 tier_shown(setup["tier"]), evidence.way_words(setup), setup["seed"], at_once_words(setup), setup["cards"] or "-", setup["runtime"],
                 " · customer %s" % setup["customer"]["label"] if setup.get("customer") else ""),
             "Runner    %s" % (setup["commit"] or "unknown")]
    if summary.get("batch"):
        lines.append("Batch     %d: %s. %s" % (summary["batch"]["number"], "; ".join("%s %ss %d to %d of %d" % (
            COMPONENTS[name]["name"], unit_of(name), one["first_question"], one["last_question"], one["of_questions"]) for name, one in summary["batch"]["components"].items()),
            summary["batch"]["words"]))
    lines += ["          " + line for line in other_versions(summary)]
    lines += ["%-9s %s" % row for row in evidence.setup_rows(setup, name_of)]
    lines += ["Asked     %s" % words for words in [asked_under_words(summary.get("asked_under"))] if words] + [""]
    if index["value"] is None:
        lines.append("INDEX     none: no component is counted (%s)" % "; ".join("%s: %s" % (one["name"], one["why_not_counted"]) for one in summary["components"])
                     if summary["components"] else "INDEX     none: this run asked none of the index's benchmarks")
    else:
        lines.append("INDEX     %.1f%s  (95%% interval %.1f to %.1f)   %s · %s" % (
            index["value"], "*" if index.get("estimated") else " ", index["interval"][0], index["interval"][1],
            "%d question%s" % (index.get("questions") or 0, "" if index.get("questions") == 1 else "s"), index["holds"]))
        # With the number: at most three caveats, the ones a reader needs before the number is used. The rest is said in full under "Read before using a score".
        lines += ["          " + one["words"] for one in index.get("says_first") or []]
        lines.append("          Mean of %d of the index's %d categories, each the mean of its components:" % (index["categories_measured"], len(CATEGORIES)))
        for name, label in CATEGORIES.items():
            if name in index["categories"]:
                one = index["categories"][name]
                missing = [COMPONENTS[part]["name"] for part in COMPONENTS
                           if COMPONENTS[part]["category"] == name and part not in setup["panels"] and not COMPONENTS[part].get("diagnostic")] \
                    + NOT_IN_THIS_RUN.get(name, [])
                lines.append("            %-26s %5.1f   from %s%s" % (label, one["value"], ", ".join(COMPONENTS[part]["name"] for part in one["components"]),
                                                               "   (not in this run: %s)" % ", ".join(missing) if missing else ""))
            else:
                shown = ["%s %s" % (one["name"], percent(one["score"]).strip()) for one in summary["components"]
                         if one["category"] == name and one["diagnostic"] and one["score"] is not None]
                here = [one["name"] for one in summary["components"] if one["category"] == name and not one["diagnostic"]]
                missing = [COMPONENTS[part]["name"] for part in COMPONENTS if COMPONENTS[part]["category"] == name and not COMPONENTS[part].get("diagnostic")] \
                    + NOT_IN_THIS_RUN.get(name, [])
                lines.append("            %-26s     -   not measured (%s)%s" % (
                    label, "no counted score: " + ", ".join(here) if here else ", ".join(missing),
                    ". %s: %s" % ("Shown, not counted in this run" if any(one.get("too_few_to_count") for one in summary["components"] if one["category"] == name)
                                  else "Diagnostic only, not counted", ", ".join(shown)) if shown else ""))
    lines += extension_lines(summary)
    lines += ["", "%-18s %8s %7s %15s %9s %7s  %-31s %9s %8s %8s  %s" % ("component", "answered", "score", "95% interval", "questions", "ran out", "panel", "med.tok", "time", "tok/s", "state")]
    for one in summary["components"]:
        interval = "%4.1f to %4.1f" % (100 * one["interval"][0], 100 * one["interval"][1]) if one.get("interval") else "-"
        state = one["state"] if one["state"] != "complete" else "ok, verified" if one.get("verified") else "ok" if one.get("regrade") == "matches" \
            else "ok, not regraded" if not one.get("regrade") else "ok, regrade %s" % one["regrade"]
        if one.get("regrade") == "graded once" and one["state"] == "complete":
            state = "ok, graded once"
        if one["state"] == "complete" and (one.get("escalation") or {}).get("re_asks_in_words"):  # which of the two an escalated score is, in a few words
            state += " · " + one["escalation"]["re_asks_in_words"]
        if one["state"] == "complete" and not one["counted"]:
            state = "diagnostic, not counted" if one["diagnostic"] else "NOT COUNTED, see below"
        if one["score"] is not None and (one.get("empty_replies") or {}).get("many"):
            state += " · many empty replies"
        if one.get("problem"):
            state = "refused: %s" % one["problem"]
        elif one["state"] == "incomplete":
            state = "no score: %s (%s of %d answered)" % (in_words(one), one.get("answered", 0), one["questions"])
        if setup.get("machines") and one["machine"]:
            state += " · on %s" % capability_index_html.row_machine(one, setup["machines"])
        budget = one.get("reply_budget") or {}
        lines.append("%-18s %8s %7s %15s %9d %7s  %-31s %9s %8s %8s  %s" % (
            one["name"], share(budget.get("reached_an_answer_share")), percent(one["score"]), interval, one["questions"],
            share(budget.get("ran_out_of_tokens_share")), one["panel"], one.get("median_tokens") or "-",
            duration(one.get("wall_seconds")), one.get("tokens_per_second") or "-", state))
    if any(one.get("reply_budget") for one in summary["components"]):
        without = ["%s: %s" % (one["name"], one["reply_budget"]["no_reached_an_answer_because"]) for one in summary["components"]
                   if one.get("reply_budget") and one["reply_budget"]["no_reached_an_answer_because"]]
        lines += ["", "answered: replies that ended on their own with text outside their thinking, or for programs with a program.",
                  "ran out: replies that the reply limit cut off, or for conversations those with such a reply."]
        lines += ["No share that reached an answer for %s." % "; ".join(without)] if without else []
        counted = [words for words in map(ran_out_words, summary["components"]) if words]
        lines += ["Cut off at the reply limit and graded as they stood: %s." % ", ".join(counted)] if counted else []
    lines += evidence.time_lines(summary)
    noted = [("The index", line) for line in index.get("read_before") or []] + [(one["name"], line) for one in summary["components"] for line in one.get("remarks", [])] \
        + [(one["name"], line) for one in (summary.get("extension") or {}).get("components") or [] for line in one.get("remarks", [])]
    if noted:
        lines += ["", "Read before using a score:"] + ["  %-16s %s" % pair for pair in noted]
    climbed = [one for one in summary["components"] if (one.get("escalation") or {}).get("rungs") and one["score"] is not None]
    if climbed:
        lines += ["", "What each reply limit gave: the score had the run stopped after that limit, and the replies that ran out there and were asked again with the next.",
                  "A reply that ran out is asked again from its first token. Asked one at a time throughout, it is the same reply with more room (continued); with several at once",
                  "it is another draw (new draws). `--slots 1` gives the first. A larger limit asks as many at once as the cards hold with its larger context."]
        lines += ["  %-18s %s" % (one["name"], "   ".join("%s: %s%s" % (
            format(rung["limit"], ","), "-" if rung.get("score_up_to_here") is None else "%.1f%%" % (100 * rung["score_up_to_here"]),
            "" if rung.get("ran_out") is None else " (%d of %d ran out%s)" % (rung["ran_out"], rung.get("asked") or 0, ", %d at once" % rung["at_once"] if (rung.get("at_once") or 1) > 1 else ""))
            for rung in one["escalation"]["rungs"]
            if rung.get("state") not in ("not_needed", "not_asked_yet")) + ("   · %s%s" % (one["escalation"]["re_asks_in_words"], ", %s of %s tokens written twice" % (
                format(one["escalation"]["output_tokens_asked_again"], ","), format(one["escalation"]["output_tokens"], ",")) if one["escalation"].get("output_tokens_asked_again") else "")
                if one["escalation"].get("re_asks_in_words") else "")) for one in climbed]
    if any(one.get("passed_within") and one["score"] is not None for one in summary["components"]):
        scored = [one["name"] for one in summary["components"] if one.get("passed_within") and one["score"] is not None and COMPONENTS[one["component"]].get("continuous")]
        lines += ["", "Would a smaller reply limit have changed the score? Points earned by replies that ended within N tokens",
                  "(right answers%s):" % (", or for %s the sum of its scores" % ", ".join(scored) if scored else "")]
    for one in summary["components"]:
        if one.get("passed_within") and one["score"] is not None:  # of a run that broke off, such figures would be of a part
            lines.append("  %-16s %s   (limit used: %s, cut off there: %s, points they earned: %s)" % (
                one["name"], "  ".join("%s: %g" % (step, round(count, 1)) for step, count in one["passed_within"].items()),
                cut_off_at(one), one.get("cut_off"), "%g" % one.get("cut_off_and_passed", 0)))
    if setup.get("machines"):
        lines += ["", capability_index_html.SEVERAL_MACHINES + "."]
    if summary.get("projected_hours"):
        lines += ["", "At the speed and reply lengths seen here, the components of this run would need about: " +
                  ", ".join("%s %.1f h" % (tier_shown(name), hours) for name, hours in summary["projected_hours"].items())]
        lacks = {name: names for name, names in (summary.get("projection_lacks") or {}).items() if name in summary["projected_hours"]}
        if lacks:
            lines.append("Not in those figures, because this run did not ask them: " + "; ".join("%s %s" % (tier_shown(name), ", ".join(names)) for name, names in lacks.items()))
    chosen = [one for one in summary["components"] if (one.get("at_once_chosen") or {}).get("because") == at_once_measured.MEASURED]
    told_of: Dict[str, List[str]] = {}
    for one in chosen:
        why = one["at_once_chosen"]
        told_of.setdefault("%d of at most %d that memory held. %s (tokens a second: %s). %s" % (why["used"], why["measurement"]["ceiling"], why["measurement"].get("words") or "Its fastest number",
                                                                                              at_once_measured.tried_words(why["measurement"]["tried"]), at_once_measured.when_measured(why)), []).append(one["name"])
    if setup.get("slots_given"):
        lines += ["", GIVEN_BY_HAND % setup["slots"]]
    closing = next(filter(None, (closing_words((one["at_once_chosen"].get("measurement") or {}).get("ceiling") or one["at_once_chosen"]["used"], one["at_once_chosen"].get("memory") or {})
                                 for one in summary["components"] if one.get("at_once_chosen"))), None)
    looks = next((why["memory"] for one in summary["components"] for why in [one.get("at_once_chosen") or {}] if "looks_middle" in (why.get("memory") or {})), None)
    if looks:
        lines += ["", "Memory that no program needed, looked at for %d s before the run, beside what is kept for everything else: %.1f to %.1f GB, %.1f in the middle." % (
            looks["looks_seconds"], *(max(0, looks["looks_" + name]) / 1024 for name in ("lowest", "highest", "middle")))]
        if looks.get("decided_by") == escalate.AFTER_THE_LOAD:
            lines[-1] = lines[-1].replace(" before the run,", " after the model was loaded once,")
    exceeded = next(filter(None, map(over_budget, (one.get("at_once_chosen") or {} for one in summary["components"]))), None)
    if exceeded:
        lines += ["", "The memory estimate was exceeded when the run began: %s. A person started it all the same." % exceeded]
    if closing:
        lines += ["", closing.replace(" now.", " when the run began.") + "."]
    if told_of:
        lines += ["", "How many at once was measured on this machine, on the model's server alone. That sets up the run and is no result about the model. The tokens a second are "
                  + at_once_measured.RANKS_ONLY + ":"]
        lines += ["  %s: %s" % (", ".join(names), words) for words, names in told_of.items()]
    noticed: Dict[str, List[str]] = {}
    for one in summary["components"]:
        words = None if one in chosen else at_once_measured.notice(one.get("at_once_chosen") or {})  # those of `chosen` are in the lines above
        if words:
            if one["at_once_chosen"]["because"] == at_once_measured.NO_READING:  # why, for whoever reads it here. What leaves the machine has it in a field of its own
                words = "%s (%s)" % (words, one["at_once_chosen"]["measurement"]["not_measured"])
            noticed.setdefault(words, []).append(one["name"])
    lines += ["", *("How many at once, %s: %s." % (", ".join(names), words) for words, names in noticed.items())] if noticed else []
    unmeasured = {one["at_once_chosen"]["measurement"]["not_measured"]: None for one in summary["components"] if "not_measured" in ((one.get("at_once_chosen") or {}).get("measurement") or {})
                  and one not in chosen and not at_once_measured.notice(one["at_once_chosen"])}  # a report from before a failed measurement left the number to its own rounds, or to 1
    if unmeasured:
        lines += ["", "Which number at once is fastest was not measured (%s), so as many were asked as memory held." % "; ".join(unmeasured)]
    fewer = [one for one in summary["components"] if one not in chosen and not COMPONENTS[one["component"]].get("one_at_a_time") and not COMPONENTS[one["component"]].get("agent")
             and one.get("slots") and one["slots"] < (setup.get("slots") or 1)]
    if fewer and by_this_mac(setup):
        unknown = [one for one in fewer if (one.get("at_once_chosen") or {}).get("because") == escalate.NO_FIGURES]
        held = [one for one in fewer if one not in unknown and (one.get("at_once_chosen") or {}).get("because") not in (escalate.AS_BEGUN, at_once_measured.NO_READING)]
        lines += ["", "Fewer at once than %d, as many as this Mac's free memory held: %s." % (setup["slots"], ", ".join("%s %d" % (one["name"], one["slots"]) for one in held))] if held else []
        lines += ["", "%s: %s." % (MAC_NOT_KNOWN, ", ".join(one["name"] for one in unknown))] if unknown else []
    elif fewer and setup.get("at_once"):
        lines += ["", "Fewer at once than %d, as many as the cards' free memory held: %s." % (setup["slots"], ", ".join("%s %d" % (one["name"], one["slots"]) for one in fewer))]
    elif fewer:
        lines += ["", "Asked fewer at once than the run's %d, because the server could not load the model for more: %s. Scores are untouched, times are longer." % (
            setup["slots"], ", ".join("%s %d" % (one["name"], one["slots"]) for one in fewer))]
    lines += ["", "%s." % started_with_fewer(summary["components"])] if started_with_fewer(summary["components"]) else []
    together_ = [one["name"] for one in summary["components"] if one.get(queue.FIELD)]
    if together_:
        told = summary.get(queue.FIELD) or {}
        lines += ["", "Asked in one queue: %s. Their times overlap, so none has a time or a speed of its own.%s" % (", ".join(together_), " Together %s and %s tokens a second: %s while all %d places were busy, %s after that." % (
            duration(told["whole"]["seconds"]), *(told[part]["tokens_per_second"] or "-" for part in ("whole", "full")), told["places"], told["draining"]["tokens_per_second"] or "-") if told else "")]
    sampled = card_sampling.in_words(summary["components"])
    if sampled:
        lines += ["", "Sampling ran %s." % sampled]
    if batches.reasoning_history_words(summary["components"]):
        lines += ["", "The model's own earlier reasoning was %s." % batches.reasoning_history_words(summary["components"])]
    if setup.get("shared_machine"):
        lines += ["", "This run shared the machine with other work on other cards. Its scores stand, its times and speeds are no timing evidence."]
    lines += ["", ("Experimental. " if DEFINITION["state"] == definition.RELEASED else "A %s. " % DEFINITION["state"]) + "An interval covers the choice of questions and the luck of this one run. The index's interval comes from the rows' intervals alone.",
              "Scores belong to this model file, sampler, reply limits and machine. A cut-off reply counts as the harness graded it."]
    differs = [COMPONENTS[one["component"]]["published_differs"] for one in summary["components"] if COMPONENTS[one["component"]].get("published_differs")]
    lines += ["Not comparable with published numbers%s" % (":" if differs else ".")] + ["  %s%s" % (words, ";" if number < len(differs) - 1 else ".") for number, words in enumerate(differs)]
    lines += ["", STAYS_HERE, ""]
    return "\n".join(lines)


def times_of(output: Path, rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Puts `time_per_task` on each row, and returns every single time by benchmark. A row of several machines has none: it would be an average of their speeds."""
    held = {}
    for one in rows:
        folder, agent = output / "runs" / one["component"], bool(COMPONENTS[one["component"]].get("agent"))
        if one["state"] == "not_run" or one.get("other_machines") or not one.get("answered"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError, lane.HarnessError):  # a time is never worth a report
            found = evidence.task_times(folder, json.loads((folder / "report.json").read_text(encoding="utf-8")), unit_of(one["component"]), agent, one.get("slots"))
            if found:
                held[one["component"]], one["time_per_task"] = found, found["figures"]
    return held


def name_of(component: str) -> str:
    return COMPONENTS[component]["name"] if component in COMPONENTS else component


def build_report(output: Path, setup: Mapping[str, Any], notes: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """What a run folder holds, read with the index definition of this version. Writes nothing."""
    setup = {**as_it_was_made(output, without_an_address(setup)), "tier": tier_here(setup)}  # the same word for a run of this definition
    every = [component_result(component, setup["panels"][component], output / "runs" / component, notes.get(component, {}), setup.get("sampling_on_card"), setup["tier"], setup)
             for component in COMPONENTS if component in setup["panels"]]
    # Each row names the machine that asked it, by its own record. A folder can be continued on another machine: then the setup lists them all.
    machines = {capability_index_html.machine_key(seen): seen for one in every for seen in [one["machine"], *one.get("other_machines", [])] if seen}
    if len(machines) > 1:
        setup = {**setup, "machines": list(machines.values())}
    for one in every:
        if one.get("other_machines"):  # its tokens over its time would be an average of several machines' speeds
            one["tokens_per_second"] = None
    # The extension is no part of the index and of no category's score: its rows stand in a place of their own, whatever became of them.
    listed = next((one for one in MODELS.values() if one["sha256"] == setup["model"].get("sha256")), {})
    setup, spent = evidence.with_what_followed(evidence.of_setup(setup, every), listed), times_of(output, every)
    results, beyond = [one for one in every if not one.get("extension")], [one for one in every if one.get("extension")]
    # As the lane's reports do, this one says at the top what it is: experimental, and not for publishing.
    summary = {"version": VERSION, "experimental": True, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "setup": setup, "asked_under": asked_under(output, setup),
               "index": index_of(results), "components": results, "projected_hours": {} if setup.get("machines") else projections(results, setup["tier"]), "projection_lacks": projection_lacks(results), "time_per_task": None if setup.get("machines") else evidence.of_run(results, spent)}
    # A run can leave out some of its tier: by --components, without Docker, or because it was made before a component existed.
    # Only counted components are parts of the index. Diagnostics are named apart, so that no count of the index holds one.
    tier = TIERS.get(setup["tier"], {})
    counted_in_tier = [name for name in tier if counts(name, tier[name])]
    summary["index"]["tier_also_has"] = [COMPONENTS[name]["name"] for name in counted_in_tier if name not in setup["panels"]]
    # What the index counts and this tier does not ask, by design, or asks too few questions of to count it. A folder from an older
    # definition may hold such a component all the same.
    summary["index"]["tier_leaves_out"] = [COMPONENTS[name]["name"] for name in expected() if (name not in tier and name not in setup["panels"]) or (
        name in tier and too_few(name, tier[name]) and too_few(name, setup["panels"].get(name, tier[name])))]
    here = [name for name in summary["index"]["components_counted"] if name in counted_in_tier]
    asked_for = [COMPONENTS[name]["name"] for name in summary["index"]["components_counted"] if name not in counted_in_tier and name in DEFINITION["on_request"]]
    older = [COMPONENTS[name]["name"] for name in summary["index"]["components_counted"] if name not in counted_in_tier and name not in DEFINITION["on_request"]]
    summary["index"]["holds"] = "no counted component in this run" if not summary["index"]["components_counted"] and not summary["index"]["components_missing"] else \
        "PARTIAL: missing " + ", ".join(summary["index"]["components_missing"]) if not summary["index"].get("complete") else (
        ("all counted components of this tier" if len(here) == len(counted_in_tier) else "%d of the tier's %d counted components. Not in this run: %s" % (
            len(here), len(counted_in_tier), ", ".join(summary["index"]["tier_also_has"])))
        + (". Also counted, on request: %s" % ", ".join(asked_for) if asked_for else "")
        + (". Also counted, though this tier no longer asks it: %s" % ", ".join(older) if older else ""))
    summary["index"]["diagnostics_unfinished"] = ["%s (%s)" % (one["name"], one.get("problem") or ("not run" if one["state"] == "not_run" else in_words(one)))
                                                  for one in results if one["diagnostic"] and (one["state"] != "complete" or one["score"] is None)]
    shown = ["%s %s" % (one["name"], percent(one["score"]).strip()) for one in results if one["diagnostic"] and one["score"] is not None and not one.get("too_few_to_count")]
    short = ["%s %s of %d %ss (it counts from %d on)" % (one["name"], percent(one["score"]).strip(), one["questions"], unit_of(one["component"]), one["too_few_to_count"]["counted_from"])
             for one in results if one.get("too_few_to_count") and one["score"] is not None]
    absent = [COMPONENTS[name]["name"] for name in tier if COMPONENTS[name].get("diagnostic") and name not in setup["panels"]]
    summary["index"]["beside"] = (["Shown beside the index and never counted: %s" % ", ".join(shown)] if shown else []) \
        + (["Shown and not counted in this run: %s" % ", ".join(short)] if short else []) \
        + (["A diagnostic did not finish: %s" % ", ".join(summary["index"]["diagnostics_unfinished"])] if summary["index"]["diagnostics_unfinished"] else []) \
        + (["A diagnostic of this tier is not in this run: %s" % ", ".join(absent)] if absent else [])
    # A counted score in which more than a quarter of the replies were cut off may say how often the model stops in time, and
    # not what its benchmark measures. The row's own remark says so too; this is for a reader who looks at the index alone.
    summary["index"]["cut_off_much"] = ["%d of %d %s cut off at %s tokens%s" % (
        one["cut_off"], one["questions"], "%s %ss had a reply" % (one["name"], unit_of(one["component"])) if COMPONENTS[one["component"]].get("conversations") else "%s replies were" % one["name"],
        cut_off_at(one), ", the last limit" if one.get("reply_ceiling") else "") for one in results if one["counted"] and one.get("reply_limit") and (one.get("cut_off") or 0) > CUT_OFF_MOST * one["questions"]]
    # The same for thinking text inside answers, which no longer takes a score out of the index: where it is in more than a tenth of
    # a counted benchmark's answers, a reader of the index alone is told.
    summary["index"]["thinking_much"] = ["%s: %s" % (one["name"], thinking_words(one)) for one in results
                                         if one["counted"] and (one.get("thinking_in_answers") or 0) > THINKING_MUCH * one["questions"]]
    summary["index"]["not_measured"] = not_measured(summary["index"], results, setup)
    summary["index"]["estimated"] = bool(summary["index"]["not_measured"]) and summary["index"]["value"] is not None
    for one in results:
        if not one["counted"]:
            one["why_not_counted"] = why_not_counted(one)
        if one.get("outcome") in ENDINGS:  # the page prints these words; `outcome` keeps the lane's own
            one["outcome_in_words"] = in_words(one)
    summary["other_versions"] = other_versions(summary)
    if setup.get("batch"):  # a run that asked a batch says which questions these are
        summary["batch"] = batches.described(TIERS, setup["batch"], setup["panels"], DEFINITION.get("batches"), setup.get("round", 1), tier_shown(definition.first_tier(DEFINITION)))
        for one in results:
            one["batch"] = summary["batch"]["components"].get(one["component"])
    held = DEFINITION.get("extension") or {}
    for one in beyond:
        if one.get("outcome") in ENDINGS:
            one["outcome_in_words"] = in_words(one)
        one["why_not_counted"] = "part of the extension"
    if any(one.get(queue.FIELD) for one in results):
        with contextlib.suppress(OSError, ValueError):  # a copy of a run can come without it
            summary[queue.FIELD] = json.loads((output / QUEUE / queue.SPEED).read_text(encoding="utf-8"))
    summary["extension"] = {
        "name": held.get("name"), "question": held.get("question"), "what": held.get("what"), "components": beyond,
        "unfinished": ["%s (%s)" % (one["name"], one.get("problem") or ("not run" if one["state"] == "not_run" else in_words(one))) for one in beyond if one["score"] is None],
        "left_out": {name: why for name, why in (setup.get("left_out") or {}).items() if name in COMPONENTS and COMPONENTS[name].get("extension")}}
    say_who_measured(summary["components"])
    first_things(summary)
    return summary


def first_things(summary: Dict[str, Any]) -> None:
    """What a reader is told with the number, and what waits under "Read before using a score".

    The first line of a report says what was measured: this model file, on this machine. With the index stand its interval, the number of
    questions it rests on, and at most three caveats, in this order of weight: the number is an estimate, many replies came back empty,
    replies never reached an answer, the scores are not verified. Whatever else is true of the index is said further down, in full.
    """
    index, setup, results = summary["index"], summary["setup"], summary["components"]
    where = ", ".join(gpu["name"] for gpu in setup["machine"]["gpus"]) or setup["machine"].get("chip") or setup["machine"]["system"]
    if setup.get("machines"):
        where = "; ".join(capability_index_html.machine_words(seen, setup["machines"]) for seen in setup["machines"])
    summary["measured_on"] = {"model_file": setup["model"].get("file"), **split_model.digest_field(setup["model"], "model_"), "machine": where,
                              "words": "measured on this model file, on %s" % ("%d machines" % len(setup["machines"]) if setup.get("machines") else "this machine")}
    index["questions"] = sum(one["questions"] for one in results if one["counted"])
    # A reply that holds no answer is graded as wrong, whatever the model would have said. One that was cut off in its answer is graded as it stands, and is
    # not among them. Where the lane's rows cannot say
    # whether a reply reached one (conversations), the share with a reply that ran out stands in, from a quarter on as before.
    # For every counted benchmark, with none cut off too: how many replies the limit cut off, and what they were doing.
    index["ran_out"] = [{"component": one["component"], "name": one["name"], "unit": unit_of(one["component"]) if COMPONENTS[one["component"]].get("conversations") else "reply", "of": one["reply_budget"]["replies"],
                         "ran_out": one["reply_budget"]["ran_out_of_tokens"], "still_thinking": one["reply_budget"]["ran_out_while_thinking"], "answering": one["reply_budget"]["ran_out_while_answering"]}
                        for one in results if one["counted"] and (one.get("reply_budget") or {}).get("replies")]
    never = []
    for one in results:
        budget = one.get("reply_budget") or {}
        if not one["counted"] or not budget.get("replies"):
            continue
        if budget.get("no_answer") is not None:
            lacking = budget["no_answer"]
            if lacking:  # every benchmark with one is named. `much` of one is what makes the report say it with the index
                never.append({"component": one["component"], "name": one["name"], "replies": budget["replies"], "never_answered": lacking, "much": lacking > NEVER_ANSWERED_MUCH * budget["replies"]})
        elif (one.get("cut_off") or 0) > CUT_OFF_MOST * one["questions"]:
            never.append({"component": one["component"], "name": one["name"], "replies": one["questions"], "never_answered": None, "ran_out": one["cut_off"], "much": True})
    index["never_answered"] = never
    found = []
    if index.get("estimated"):
        missing = [entry.split(" (")[0] for entry in index["not_measured"]]
        found.append({"caveat": "estimated", "words": "* Estimated: %s %s not measured" % (
            missing[0] if len(missing) == 1 else "%s and %s" % (", ".join(missing[:-1]), missing[-1]), "was" if len(missing) == 1 else "were")})
    # Of counted benchmarks alone: a diagnostic with many empty replies carries the mark on its own row.
    index["empty_replies"] = [{"component": one["component"], "name": one["name"], **one["empty_replies"]} for one in results
                              if one["counted"] and (one.get("empty_replies") or {}).get("many")]
    if index["empty_replies"] and index["value"] is not None:
        found.append({"caveat": MANY_EMPTY, "words": empty_words(["%s %s" % (one["name"], empty_count(one)) for one in index["empty_replies"]])})
    if any(one["much"] for one in never) and index["value"] is not None:
        found.append({"caveat": "never_answered", "words": "Never answered, graded wrong: %s" % ", ".join(
            "%s %d of %d replies" % (one["name"], one["never_answered"], one["replies"]) if one["never_answered"] is not None else
            "%s %d of %d %ss with a reply that ran out" % (one["name"], one["ran_out"], one["replies"], unit_of(one["component"])) for one in never)})
    if index.get("verified") is False:
        found.append({"caveat": "not_verified", "words": "Not verified: %s" % ", ".join(dict.fromkeys(why["name"] for why in index["not_verified"]))})
    index["says_first"], index["says_below"] = found[:MOST_FIRST], [one["caveat"] for one in found[MOST_FIRST:]]
    index["read_before"] = about_the_index(summary)  # the same, and everything else about the index, in full: the text report and the page print it lower down


def asked_under(output: Path, setup: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    """The definition that the run in this folder was asked under, which is not always the one that its report is read with.

    A run records it in its setup (`known_from` is `the_run`). For an older folder the report that lies there names the definition it was
    last read with: the run is of that one or an earlier one (`an_earlier_report`). Without either nothing says it (`nothing`).
    """
    held = setup.get("definition") or {}
    if held.get("index"):
        return {"index": held["index"], "definition_sha256": held.get("sha256"), "known_from": "the_run"}
    try:
        found = json.loads((output / "index-report.json").read_text(encoding="utf-8"))
        if found.get("asked_under"):  # this version has rewritten the report since, and carried on what it knew
            return dict(found["asked_under"])
        return {"index": found["index"]["index"], "definition_sha256": found["index"].get("definition_sha256"), "known_from": "an_earlier_report"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"index": None, "definition_sha256": None, "known_from": "nothing"}


def asked_under_words(found: Optional[Mapping[str, Any]]) -> Optional[str]:
    """One sentence where a run was not asked, or is not known to have been asked, under the definition that it is read with."""
    if not found or found["known_from"] == "the_run" and (found["index"], found["definition_sha256"]) == (INDEX, DEFINITION["sha256"]):
        return None
    if found["index"] is None:
        return "This run does not record which definition it was asked under. It is read here with %s" % INDEX
    return "This run was asked under %s%s and is read here with %s. It is no run of that one" % (
        found["index"], "" if found["known_from"] == "the_run" else " or an earlier definition", INDEX)


def write_report(output: Path, setup: Mapping[str, Any], notes: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    summary = build_report(output, setup, notes)
    write_json_atomic(str(output / "index-report.json"), summary)
    write_text_whole(output / "index-report.txt", text_report(summary))
    try:
        page = capability_index_html.page(summary)
    except Exception as error:  # a fault in the page alone: the other two reports hold every figure, and the benchmarks still to come are worth hours
        with contextlib.suppress(OSError):
            (output / "index-report.html").unlink()  # an earlier page would show earlier figures
        print("index-report.html could not be written (%s: %s). The text and JSON reports hold every figure." % (type(error).__name__, error), file=sys.stderr)
        return summary
    write_text_whole(output / "index-report.html", page)
    return summary


def write_text_whole(path: Path, text: str) -> None:
    """Put a file in its place whole or not at all, as the JSON beside it is written: a run that is stopped while it writes a report
    leaves the earlier one, never half of the new one."""
    partial = path.with_name(".%s.%d.tmp" % (path.name, os.getpid()))
    try:
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    finally:
        with contextlib.suppress(OSError):
            partial.unlink()


# Commands ----------------------------------------------------------------------------------------------

def docker_ready() -> bool:
    return bool(packet.command_output("docker", "info", "--format", "{{.ServerVersion}}").strip())


def chosen(args: argparse.Namespace, say: Callable[[str], None] = lambda line: None, left: Optional[Dict[str, str]] = None, done: Sequence[str] = ()) -> Dict[str, str]:
    """The components of this run. Without --components: all that this machine can run, and a line about any that it cannot."""
    panels = dict(TIERS[args.tier])
    number = getattr(args, "batch", None)
    wanted = [name.strip() for name in args.components.split(",")] if args.components else []
    if number:  # this batch's panel in place of the tier's, for each benchmark that has one (capability_index_batches)
        # A batch run asks the benchmarks of the quick tier. One with batches that the quick tier leaves out, MRCR, is asked when it is named.
        panels, gone = batches.asked(TIERS, number, getattr(args, "batch_held", None), DEFINITION.get("batches"), also=wanted)
        for name, why in gone.items():
            say("%s is not asked in batch %d: %s" % (COMPONENTS[name]["name"], number, why))
        if not panels:
            raise IndexError_("batch %d asks nothing here: %s" % (number, "; ".join("%s: %s" % (COMPONENTS[name]["name"], why) for name, why in gone.items())))
        if left is not None:
            left.update(gone)
    # Agent tasks, by their own options: --terminal-bench TASKS is Terminal-Bench 2.1, and --extension BENCHMARK:TASKS names the benchmark too.
    asked_agents = ([TERMINAL_BENCH + args.terminal_bench] if getattr(args, "terminal_bench", None) else []) + list(getattr(args, "extension", None) or [])
    by_benchmark = {agent_benchmark(name): name for name, spec in COMPONENTS.items() if spec.get("agent")}
    for word in asked_agents:
        benchmark, _, tasks = word.partition(":")
        if benchmark not in by_benchmark or not tasks:
            raise IndexError_("--extension takes BENCHMARK:TASKS, such as %s" % " or ".join(
                "%s:%s" % (name, (DEFINITION.get("extension") or {}).get("components", {}).get(component, {}).get("samples", ["sample_12"])[0]) for name, component in by_benchmark.items()))
        component = by_benchmark[benchmark]
        if component in panels and panels[component] != word and any(other.partition(":")[0] == benchmark and other != word for other in asked_agents):
            raise IndexError_("%s was asked for twice, with other tasks" % COMPONENTS[component]["name"])
        agent_tasks.chosen_tasks(agent_pins(component), tasks)  # refuses an unknown sample or task
        if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
            raise IndexError_(LINUX_ONLY)
        panels[component] = word  # also in place of a sample that a tier of an older definition asks
    # A tier can ask a benchmark that an agent works on. Its task containers are built for Linux on x86_64: elsewhere it is left out, as
    # a benchmark without Docker is, unless it was named.
    elsewhere = [name for name in panels if COMPONENTS[name].get("agent") and name not in done] if (platform.system(), platform.machine()) != ("Linux", "x86_64") else []
    if elsewhere:
        if any(name in wanted for name in elsewhere):
            raise IndexError_(LINUX_ONLY)
        if not wanted:
            say("%s: its task containers are built for Linux on x86_64, and this machine is another" % left_out_words(elsewhere, panels))
            if left is not None:
                left.update({name: "it needs Linux on x86_64 with Docker, and this machine is another" for name in elsewhere})
        panels = {name: panel for name, panel in panels.items() if name not in elsewhere}
    for name, panel in ON_REQUEST.items():  # what has one fixed panel and runs only with its own option
        if getattr(args, flag_of(name), False):
            panels[name] = panel
    for name, one in DEFINITION["on_request"].items():  # what has a choice of panels, which its option names
        size = getattr(args, flag_of(name), None) if "panels" in one else None
        if size and str(size) not in one["panels"]:
            raise IndexError_("%s takes one of: %s" % (one["flag"].split()[0], ", ".join(one["panels"])))
        if size:
            panels[name] = one["panels"][str(size)]
    names = wanted or sorted(panels, key=RUN_ORDER.index)
    flags = {name: one["flag"] for name, one in DEFINITION["on_request"].items()}
    for name, flag in flags.items():
        if name in names and name not in panels:
            raise IndexError_("%s runs only with %s" % (name, flag))
        if name in panels and name not in names:
            raise IndexError_("%s was given, but --components leaves out %s. Name it there too, or drop the flag" % (flag.split()[0], name))
    unknown = [name for name in names if name not in panels]
    if unknown:
        raise IndexError_("unknown component: %s. There are: %s" % (", ".join(unknown), ", ".join(panels)))
    needy = [name for name in names if COMPONENTS[name].get("needs_docker")]
    if needy and not docker_ready():
        new = [name for name in needy if name not in done]  # `done`: finished in this folder by an earlier call, so nothing of it is left out
        stays([name for name in needy if name in done], "Docker is not running here", say)
        if new and (args.components or any(COMPONENTS[name].get("agent") for name in new)):  # named, or asked for with an option of its own
            raise IndexError_("%s need%s Docker, which is not running here" % (" and ".join(COMPONENTS[name]["name"] for name in new), "s" if len(new) == 1 else ""))
        if new:
            say("Docker is not running here, so %s" % left_out_words(new, names))
        names = [name for name in names if name not in needy]
        if left is not None:  # the report says why its index is an estimate
            left.update({name: "Docker is not running here" for name in new})
    return {name: panels[name] for name in names}


def reply_limits(args: argparse.Namespace) -> Dict[str, int]:
    limits, named = {name: spec["reply"] for name, spec in COMPONENTS.items()}, set()
    for entry in args.reply_limit or []:
        name, _, value = entry.partition("=")
        if name not in limits or not value.isdigit() or not 64 <= int(value) <= 65536:
            raise IndexError_("--reply-limit takes COMPONENT=TOKENS, for example ifbench=32768")
        if name in named:  # the last one would win, and nobody would see it
            raise IndexError_("--reply-limit names %s twice" % name)
        named.add(name)
        limits[name] = int(value)
    return limits


def reply_ladders(args: argparse.Namespace) -> Dict[str, List[int]]:
    """For each benchmark whose reply limit escalates: the limits that this run's tier asks it with, in order, as the index's
    definition lists them. One that --reply-limit names has that one fixed limit and is not here."""
    fixed = {entry.partition("=")[0] for entry in args.reply_limit or []}
    found = {name: definition.ladder(DEFINITION, name, args.tier) for name, spec in COMPONENTS.items() if spec.get("reply_ceiling") and name not in fixed}
    return {name: steps for name, steps in found.items() if len(steps) > 1}


def reply_ceilings(args: argparse.Namespace) -> Dict[str, int]:
    """For each benchmark whose reply limit escalates: the last limit of this run's tier."""
    return {name: steps[-1] for name, steps in reply_ladders(args).items()}


def lists_its_limits(tier: str) -> bool:
    """Whether the definition names this tier's reply limits one by one. Otherwise they are the first times the factor, up to the last."""
    return bool((((DEFINITION.get("reply_limits") or {}).get("by_tier") or {}).get(tier) or {}).get("limits"))


def last_limit(component: str, tier: Optional[str]) -> Optional[int]:
    """The last limit that the definition has this tier ask this benchmark with. None where no tier is known."""
    return definition.ladder(DEFINITION, component, tier)[-1] if tier else None


def asks_once_first(component: str, tier: str, kind: str, slots: int, by_memory: Optional[int] = None) -> bool:
    """Whether a run first tries one asking of every question with the tier's last limit: where the definition says so for the
    tier, on NVIDIA cards, with several at once. There a server that cannot hold that many contexts ends while it loads, which
    is how the run finds out. On a Mac such a server loads and pushes the machine into swap, so there only where the memory decides
    (`by_memory`), which works it out first. One at a time, the limits escalate and a re-ask continues the reply, as before."""
    return bool(definition.one_limit(DEFINITION, tier) and (kind == "cuda" or kind == "metal" and by_memory) and slots > 1 and not COMPONENTS[component].get("one_at_a_time") and lane_escalates())


GIVEN_BY_HAND = "How many at once was given for this run (--slots %d). It was not chosen by memory, and which number is fastest was not measured."
MAC_NOT_KNOWN = "This Mac's free memory could not be learned, so one question was asked at a time"


def memory_decides(args: argparse.Namespace, kind: str) -> Optional[int]:
    """The most questions at once where free memory decides how many: that of the NVIDIA cards, or on Apple Silicon this Mac's own, in a tier
    whose definition says so, unless --slots names a number. None otherwise."""
    return definition.most_at_once(DEFINITION, args.tier) if kind in ("cuda", "metal") and not args.slots else None


# What a setup says in these fields where nothing was set or chosen. Versions before 2026-12-29 left the field out then, and earlier ones did not know it.
USUAL = {"customer": None, "terminal_bench_turns": None, "at_once": None, "slots_given": False, queue.FIELD: False, "asked_once": False, "reasoning": None, "batch": None, "round": 1}


def as_begun(setup: Dict[str, Any], before: Mapping[str, Any]) -> None:
    """A folder whose own record lacks such a field stays without it: what a missing field meant then is not said for it now. Only the usual value is taken out, so
    everything that differs is still seen."""
    for name, usual in USUAL.items():
        if name not in before and name in setup and setup[name] == usual:
            del setup[name]
    if "source" not in before["model"] and setup["model"].get("source") is None:
        setup["model"].pop("source", None)
    rising, begun = setup.get("escalation") or {}, before.get("escalation") or {}
    if begun and "one_limit_where_it_fits" not in begun and rising.get("one_limit_where_it_fits") is False:
        del rising["one_limit_where_it_fits"]


def places_needed(given: Optional[int], names: Sequence[str], context: Callable[[str, int], int], limits: Mapping[str, int], ladders: Mapping[str, Sequence[int]]) -> List[Tuple[int, int]]:
    """(how many at once, the context of each) that have to fit before a run that nobody watches begins: one question with the last reply limit, and of a number that was
    asked for (`given`) all of them with the first. `context(name, limit)` is what one question of a benchmark needs."""
    one = max(context(name, (ladders.get(name) or [limits[name]])[-1]) for name in names)
    several = max([context(name, limits[name]) for name in names if not COMPONENTS[name].get("one_at_a_time")], default=0)
    if not given or given < 2 or not several:
        return [(1, one)]
    return [(given, several)] if several == one else [(1, one), (given, several)]


def chosen_by_memory(kind: str, most: int) -> Dict[str, Any]:
    """The setup's `at_once`: whose memory decides, and the most."""
    return {"chosen_by": escalate.BY_THIS_MAC if kind == "metal" else escalate.BY_THE_CARDS, "most": most}


def by_this_mac(setup: Mapping[str, Any]) -> bool:
    return (setup.get("at_once") or {}).get("chosen_by") == escalate.BY_THIS_MAC


# Their requests offer tools, and llama-server reads the calls with a grammar, which its sampler on the card cannot apply.
OFFER_TOOLS = (bfcl.BENCHMARK, bfcl.SINGLE_TURN, *tau2.BENCHMARKS, automation.BENCHMARK)


def offers_tools(component: str, panel: str) -> bool:
    return not COMPONENTS[component].get("agent") and lane.load_panel(panel)["benchmark"] in OFFER_TOOLS


def card_for_sampling(tier: str, kind: str, model: Mapping[str, Any]) -> Dict[str, Any]:
    """Whether a run of this model asks its servers to sample on the graphics card, and why: where the tier's definition says so, on NVIDIA cards."""
    asked, because = definition.samples_on_card(DEFINITION, tier, lane.sampler({"protocol": PROTOCOL, "sampler": model["sampler"]}))
    if kind != "cuda" and because != "the_tier_does_not_ask_for_it":
        asked, because = False, "no_nvidia_card"
    return {"asked": asked, "because": because}


def asks_for_the_card(component: str, panel: str, tier: str, kind: str, model: Mapping[str, Any]) -> bool:
    """The same for one benchmark, which has to be one that could. Whether its server did is read from the server's log."""
    return card_for_sampling(tier, kind, model)["asked"] and not COMPONENTS[component].get("agent") and not offers_tools(component, panel)


def default_slots(kind: str, model: Mapping[str, Any]) -> int:
    """Questions at once when --slots is not given and no memory decides or is known: several on NVIDIA cards, one elsewhere."""
    return several_slots(model) if kind == "cuda" else 1


def several_slots(model: Mapping[str, Any]) -> int:
    """The usual number of several at once. Each one needs its own context, which costs memory beside the weights:
    a file of 16 GB or more leaves room for two on two 24 GB cards. Where memory decides, a quick run asks once with the last limit
    from this many on; with fewer, its smaller first limit lets more be asked at once."""
    size = model.get("bytes") or (Path(model["path"]).expanduser().stat().st_size if model.get("path") and Path(model["path"]).expanduser().is_file() else 0)
    return 2 if size >= 16e9 else 4


def at_once_words(setup: Mapping[str, Any]) -> str:
    """How many questions at once, for a run's setup line: the number, or the most where the cards' memory decided for each benchmark."""
    return "at most %d at once, by %s memory" % (setup["slots"], "this Mac's" if by_this_mac(setup) else "the cards'") if setup.get("at_once") else "%d at once" % setup["slots"]


def batch_folder(args: argparse.Namespace, model: Mapping[str, Any]) -> str:
    """The default folder of a run: one for each tier, one for each batch, and one for each asking of a batch."""
    again = getattr(args, "batch_round", 1) or 1
    own = bool(DEFINITION.get("succeeds"))  # its `standard` is not the candidates', whose folders have no index in their names
    named = INDEX.replace("capability-index", "") + "-" if own else "-"
    return "index-runs/%s%s%s%s" % (model["label"], named + (tier_shown(args.tier).lower() if own else args.tier), "-batch-%d" % args.batch if getattr(args, "batch", None) else "", "-round-%d" % again if again > 1 else "") + (
        "" if (model.get("thinking") or {}).get("asked", HIGHEST) == HIGHEST else "-thinking-%s" % model["thinking"]["level"])


MOST_ROUNDS = 20  # how often `--batch next` begins again at batch 1 with another seed before it says that there is nothing left to ask


def setup_to_ask(args: argparse.Namespace, model: Mapping[str, Any], limits: Mapping[str, int]) -> Dict[str, Any]:
    """The setup of the run that this line asks for, as far as `batches.same_run_setup` reads one. With the server: a run of another build is no batch of this one, as `pool` says too."""
    given = getattr(args, "server_binary", None)
    server = {"runtime": batches.CUSTOM_SERVER, "server_sha256": sha256_of(Path(given).expanduser()) if Path(given).expanduser().is_file() else None} if given else {
        "runtime": RUNTIMES.get(accelerator()), "kv_cache": {"k": "f16", "v": "f16"}}  # an index run names no types, and these are the pinned server's own. Of another server nobody knows them before it runs
    return {**server, "definition": {"index": INDEX, "sha256": DEFINITION["sha256"]}, "model": {"label": model["label"], "sampler": model["sampler"], "sampler_sent": lane.sampler({"protocol": PROTOCOL, "sampler": model["sampler"]})}, "protocol": PROTOCOL, "reply_limits": limits,
            "reply_ladders": reply_ladders(args), "reply_ceilings": reply_ceilings(args), "escalation": {"by_the_lane": lane_escalates()},
            "asked_once": definition.asks_once(DEFINITION, args.tier), **({"reasoning": model["thinking"]} if model.get("thinking") else {}),
            "sampling_on_card": card_for_sampling(args.tier, accelerator(), model), queue.FIELD: bool(getattr(args, "one_queue", False))}


def batch_lines(args: argparse.Namespace, model: Mapping[str, Any], limits: Mapping[str, int], panels: Mapping[str, str], output: Path) -> List[str]:
    """For `plan` of a batch: whether its questions are others than those of the batches before it, by the panels, and which runs beside this one are batches of this setup."""
    if not getattr(args, "batch", None):
        return []
    held, lines, number = batches.plan(TIERS, DEFINITION.get("batches")), [], args.batch
    asks = sum(size_of(name, panel) for name, panel in panels.items() if name in held)
    before = list(range(1, number))
    if before and asks:
        again = 0
        for name, panel in panels.items():
            if name in held:
                known = {str(item) for one in held[name]["batches"][:number - 1] for item in one}
                again += len(known & {str(item) for item in lane.load_panel(panel)["item_ids"]})
        named = "batch 1" if number == 2 else "batches 1 and 2" if number == 3 else "batches 1 to %d" % (number - 1)
        lines.append("Batch %d asks %d other questions than %s" % (number, asks, named) if not again else "Batch %d asks %d questions, of which %s has %d" % (number, asks, named, again))
    mine, counted, others = setup_to_ask(args, model, limits), [], []
    for saved in sorted(output.parent.glob("*/index-run.json")) if output.parent.is_dir() else ():
        if saved.parent.resolve() == output:
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):  # not a run folder that this version reads
            setup = json.loads(saved.read_text(encoding="utf-8"))["setup"]
            if setup["model"]["label"] != model["label"]:
                continue
            setup = evidence.with_cache(saved.parent, setup)
            apart, done = batches.other_setup(mine, setup), finished_here(saved.parent)
            unknown = batches.cache_of_a_run(setup["kv_cache_by_benchmark"])[1]
            has = {name: batches.covers(held[name], panel) or [] for name, panel in setup["panels"].items() if name in held and name in done and name not in unknown}
            numbers, part = sorted({one for found in has.values() for one in found}), [name for name in TIERS[definition.first_tier(DEFINITION)] if name in held and name not in has]
            if apart or not batches.same_run_setup(mine, setup):
                others.append("%s (%s)" % (saved.parent.name, ", ".join(apart) or "other settings"))
            elif not numbers:
                others.append("%s (it finished no whole batch)" % saved.parent.name)
            else:
                counted.append("%s (batch %s%s%s)" % (saved.parent.name, " and ".join(map(str, numbers)), ", asking %d" % setup["round"] if setup.get("round", 1) > 1 else "",
                                                      ", without %s" % ", ".join(COMPONENTS[name]["name"] for name in part) if part else ""))
    lines.append("Finished batches of this setup in %s: %s" % (output.parent, ", ".join(counted) or "none"))
    return lines + (["Not a batch of this setup: %s" % ", ".join(others)] if others else [])


def choose_batch(args: argparse.Namespace, model: Mapping[str, Any], limits: Mapping[str, int], say: Callable[[str], None]) -> None:
    """Turns --batch into a number, and for `next` finds it from the run folders on this machine.

    `next` looks at the folders beside this run's own (index-runs/ unless --output names another place) for finished runs
    of the same model label, sampler, mode and reply limits, and takes the lowest batch of which something is still to be
    asked. What such a run already holds is not asked again. A number asks that batch of every benchmark that has it.
    When every batch is held, `next` begins again at batch 1 with the next seed: the same questions, answered anew.
    """
    try:
        word = batches.parsed(getattr(args, "batch", None))
    except ValueError as error:
        raise IndexError_(str(error)) from None
    args.batch, args.batch_held, args.batch_round = word, None, 1
    if word is None:
        return
    if args.tier != definition.first_tier(DEFINITION):
        raise IndexError_("--batch goes with %s: a batch is a part of each benchmark of that tier's size" % " ".join(definition.tier_arguments(DEFINITION, definition.first_tier(DEFINITION))))
    if word != "next":
        return
    declared = DEFINITION.get("batches")
    named = Path(args.output).resolve() if getattr(args, "output", None) else None
    folders = named.parent if named else Path("index-runs").resolve()
    mine = setup_to_ask(args, model, limits)
    first_seed = getattr(args, "seed", 1)
    for again in range(1, MOST_ROUNDS + 1):
        args.batch = batches.next_number(TIERS, batches.held_here(folders, mine, TIERS, finished_here, skip=named, declared=declared, round_=again, recorded=evidence.with_cache), declared)
        if args.batch is not None:
            args.batch_round = again
            break
        if not declared or "wrap" not in declared:  # a definition from before batches began again: there is nothing left to ask
            break
    if args.batch is None:
        raise IndexError_("every batch that can be asked here is in a finished run of this setup in %s. `pool` reports them together" % folders)
    # A run of this batch that was stopped is continued: what its own folder holds is not a reason to leave anything out.
    args.batch_held = batches.held_here(folders, mine, TIERS, finished_here, skip=named or Path(batch_folder(args, model)).resolve(), declared=declared, round_=args.batch_round, recorded=evidence.with_cache)
    if args.batch_round > 1:
        if hasattr(args, "seed"):
            args.seed = first_seed + args.batch_round - 1
        say("every batch is in a finished run of this setup in %s, so this begins again: batch %d, asking %d, with seed %d" % (
            folders, args.batch, args.batch_round, first_seed + args.batch_round - 1))
    else:
        say("batch %d is the next for this setup, by the finished runs in %s" % (args.batch, folders))


def most_tokens(component: str, panel: str, tier: str) -> Optional[int]:
    """The most output tokens that one benchmark of a tier can write: every reply running to its limit, on every limit that the tier
    asks it with. A conversation is that many replies for each item as the run's own budget counts. None for an agent's tasks, which have no such bound."""
    spec = COMPONENTS[component]
    if spec.get("agent"):
        return None
    return size_of(component, panel) * spec.get("replies_per_item", 1) * sum(definition.ladder(DEFINITION, component, tier))


def earlier_runs(folders: Path, label: str) -> List[Tuple[str, Dict[str, Any]]]:
    """The run folders in `folders` of the model with this label that this version reads: (folder name, its report built again)."""
    found = []
    for saved in sorted(folders.glob("*/index-run.json")) if folders.is_dir() else ():
        try:
            if json.loads(saved.read_text(encoding="utf-8"))["setup"]["model"]["label"] == label:
                found.append((saved.parent.name, read_run(saved.parent)))
        except (IndexError_, OSError, ValueError, KeyError, TypeError):
            continue
    return found


def ran_here(seen: Optional[Mapping[str, Any]], here: Mapping[str, Any]) -> bool:
    """Whether a row's machine, as its server's log named it, is this one (`machine`). False where it cannot be told."""
    if not seen or seen.get("system") not in (None, here["system"]):
        return False
    cards, mine = [card["name"] for card in seen["cards"]], [gpu["name"] for gpu in here["gpus"]]
    return bool(cards) and set(cards) <= set(mine) if mine else bool(here.get("chip")) and here["chip"] in (seen.get("processor"), *cards)


def whole_runs_like_this(args: argparse.Namespace, model: Mapping[str, Any], limits: Mapping[str, int], panels: Mapping[str, str], kind: str, here: Mapping[str, Any], at_once: Optional[int],
                         earlier: Sequence[Tuple[str, Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    """The finished runs that are the best evidence for how long this one takes: the same model file, server build, machine, settings and number at once
    (`at_once`, None where nothing says yet what it will be), over as many questions of each benchmark. Each with its name, its seconds of asking, its tokens, its number at once
    and whether it asked in one queue, which `plan` has no option for."""
    mine, found = setup_to_ask(args, model, limits), []
    for name, summary in earlier:
        setup, rows = summary["setup"], [row for row in summary["components"] if row.get("state")]
        known = split_model.identity_of(model)
        same_file = split_model.identity_of(setup["model"]) == known if known else setup["model"].get("file") == model.get("file")
        if not same_file or not batches.same_run_setup(mine, setup) or setup.get("runtime") != RUNTIMES[kind] \
                or setup.get("machines") or not setup.get("machine") or another_machine(setup["machine"], here):
            continue
        if {row["component"]: row.get("questions") for row in rows} != {component: size_of(component, panel) for component, panel in panels.items()} or any(row["state"] != "complete" for row in rows):
            continue
        numbers = {number for row in rows if not COMPONENTS[row["component"]].get("one_at_a_time") for number in batches.at_once_of(row)}
        if len(numbers) != 1 or at_once and numbers != {at_once}:
            continue
        whole = (summary.get(queue.FIELD) or {}).get("whole") or {}
        by_itself = [row for row in rows if not row.get(queue.FIELD)]  # a benchmark that is never in the queue has its own time
        seconds = [*([whole.get("seconds")] if len(by_itself) < len(rows) else []), *(row.get("wall_seconds") for row in by_itself)]
        tokens = [*([whole.get("output_tokens")] if len(by_itself) < len(rows) else []), *((row.get("escalation") or {}).get("output_tokens") or row.get("output_tokens") for row in by_itself)]
        if all(seconds) and all(tokens):
            found.append({"run": name, "seconds": sum(seconds), "tokens": sum(tokens), "at_once": numbers.pop(), "one_queue": len(by_itself) < len(rows)})
    return found


def like_this_lines(found: Sequence[Mapping[str, Any]]) -> List[str]:
    """The time of the runs like this one, and whose it is: a line for those that asked in one queue and one for the others."""
    return [_like_this([one for one in found if one["one_queue"] is way], way) for way in (True, False) if any(one["one_queue"] is way for one in found)]


def _like_this(found: Sequence[Mapping[str, Any]], one_queue: bool) -> str:
    ranked, tokens = sorted(one["seconds"] for one in found), [one["tokens"] for one in found]
    return "Time: about %s of asking, as %s took: %s tokens, %s at once%s, with the same model file, server build, machine and settings and as many questions. Loading the model, measuring the number at once and testing programs come on top." % (
        " to ".join(dict.fromkeys((duration(ranked[0]), duration(ranked[-1])))), " and ".join(one["run"] for one in found), " to ".join(format(value, ",") for value in sorted({min(tokens), max(tokens)})),
        " or ".join(map(str, sorted({one["at_once"] for one in found}))), ", in one queue" if one_queue else ", one benchmark after another")


def cost_lines(slots: int, folders: Path, label: str, here: Mapping[str, Any], like_this: Sequence[str] = (), earlier: Optional[Sequence[Tuple[str, Mapping[str, Any]]]] = None) -> List[str]:
    """For `plan`: the most that each tier can write, benchmark by benchmark, and what the earlier runs of this model beside this one wrote. The tokens are a ceiling.
    The hours are not: they are those tokens at a speed, and the line says whose. `here` is this machine, whose own speed goes first. `like_this` names the runs of this
    very setup: where there is one, a speed of a run that asked in another way says nothing more."""
    rule = DEFINITION.get("reply_limits") or {}
    speed = rule.get("tokens_a_second") or {}
    alone, several = speed.get("one_at_a_time") or 500, speed.get("several_at_once") or 500
    earlier = earlier_runs(folders, label) if earlier is None else earlier
    # This model's own speed where an earlier run on this machine measured it, for each benchmark: every token of every limit over all the time.
    # Benchmarks that shared one queue have the queue's. Another machine's speed is not this one's, whichever model it was.
    own: Dict[str, List[float]] = {}
    for name, summary in earlier:
        for one in summary["components"] if not like_this or name in like_this else ():
            speed_of = one.get("tokens_per_second") or one.get(queue.FIELD) and ((summary.get(queue.FIELD) or {}).get("whole") or {}).get("tokens_per_second")
            its = summary["setup"].get("machine")
            mine = ran_here(one["machine"], here) if one["machine"] else bool(its) and not summary["setup"].get("machines") and not another_machine(its, here)  # no log names it: the run's own word
            if speed_of and one.get("state") == "complete" and mine:
                own.setdefault(one["component"], []).append(speed_of)
    lines = ["", "The most a tier can write, which is a ceiling and not what to expect: every reply running to its limit%s." % (
                 "" if all(definition.asks_once(DEFINITION, tier) for tier in TIERS) else ", on every limit that the tier asks with"),
             "The hours are what so many tokens take at a speed, and no upper bound. With * it is this model's own speed on this machine (%s), from %s." % (capability_index_html.machine_of(here), ", ".join(like_this) if like_this else "an earlier run beside this one"),
             "Without * it is %d tokens a second one at a time and %d with several at once: %s. This machine may be slower or faster." % (
                 alone, several, "the speed of %s" % speed["measured_on"] if speed.get("measured_on") else "a round figure of no machine"),
             "%-9s %-18s %9s %-30s %13s %6s" % ("tier", "component", "questions", "reply limits", "tokens", "hours, about")]
    for tier, panels in TIERS.items():
        tokens_in_all, hours_in_all, once_tokens, once_hours = 0, 0.0, 0, 0.0
        for component in sorted(panels, key=RUN_ORDER.index):
            spec = COMPONENTS[component]
            try:
                most = most_tokens(component, panels[component], tier)
            except lane.HarnessError:
                most = None
            if most is None:
                continue
            steps = definition.ladder(DEFINITION, component, tier)
            rate = sum(own[component]) / len(own[component]) if component in own else alone if slots < 2 or spec.get("one_at_a_time") else several
            once = most * steps[-1] // sum(steps) if len(steps) > 1 and asks_once_first(component, tier, "cuda", slots) else most
            if not spec.get("conversations"):  # a conversation's figure is its run's budget of replies, which no conversation comes near: shown, and not added
                tokens_in_all, hours_in_all = tokens_in_all + most, hours_in_all + most / rate / 3600
                once_tokens, once_hours = once_tokens + once, once_hours + once / rate / 3600
            lines.append("%-9s %-18s %9d %-30s %13s %5.1f%s" % (tier_shown(tier), spec["name"], size_of(component, panels[component]), ", ".join(format(step, ",") for step in steps) + (
                " a reply" if spec.get("conversations") else ""), format(most, ","), most / rate / 3600, "*" if component in own else ""))
        lines.append("%-9s %-18s %9s %-30s %13s %5.1f" % (tier_shown(tier), "in all", "", "without conversations", format(tokens_in_all, ","), hours_in_all))
        if once_tokens != tokens_in_all:
            lines.append("%-9s %-18s %9s %-30s %13s %5.1f" % (tier_shown(tier), "asked once", "", "where the cards hold the last limit", format(once_tokens, ","), once_hours))
    lines.append("A conversation's figure is the run's budget of replies for it, which is far more than a conversation writes, so it is not added to its tier's total.")
    lines.append("Not in these figures: loading the model%s, testing the programs of a coding benchmark, the second model of a conversation, and agent tasks." % ("" if all(definition.asks_once(DEFINITION, tier) for tier in TIERS) else " for each limit"))
    if not earlier:
        lines.append("No finished run of %s is in %s yet, so nothing here is this model's own figure." % (label, folders))
        return lines
    lines += ["", "What the runs of %s in %s wrote, on every limit together:" % (label, folders),
              "%-28s %-9s %-18s %9s %-24s %11s %8s %9s %s" % ("run", "tier", "component", "questions", "reply limits", "tokens", "minutes", "tokens/s", "not ended at the last limit")]
    for name, summary in earlier:
        for one in summary["components"]:
            if one.get("state") is None or not one.get("reply_limits_asked"):
                continue
            tokens = (one.get("escalation") or {}).get("output_tokens") or one.get("output_tokens")
            lines.append("%-28s %-9s %-18s %9s %-24s %11s %8s %9s %s%s" % (
                name[:28], tier_shown(summary["setup"]["tier"]), one["name"], one.get("questions") or "-", ", ".join(format(step, ",") for step in one["reply_limits_asked"]),
                "-" if tokens is None else format(tokens, ","), "-" if not one.get("wall_seconds") else "%.0f" % (one["wall_seconds"] / 60),
                "-" if not one.get("tokens_per_second") else "%.0f" % one["tokens_per_second"], "-" if one.get("cut_off") is None else one["cut_off"],
                "" if one["state"] == "complete" else "  (not finished)"))
        whole = (summary.get(queue.FIELD) or {}).get("whole") or {}
        if whole.get("seconds"):  # its benchmarks shared the time, so only the whole has one
            lines.append("%-28s %-9s %-18s %9s %-24s %11s %8.0f %9.0f" % (name[:28], tier_shown(summary["setup"]["tier"]), "in one queue", sum(one.get("questions") or 0 for one in summary["components"] if one.get(queue.FIELD)), "all of it",
                                                                        format(whole["output_tokens"], ","), whole["seconds"] / 60, whole["tokens_per_second"]))
    return lines


def time_line(args: argparse.Namespace, panels: Mapping[str, str], model: Mapping[str, Any], kind: str) -> Optional[str]:
    """For `plan`: how long this run may take, as a range from the whole runs that the definition holds, or that no such run says it.

    Those runs asked as many at once as the cards held, so the range is only for a run that will do the same, of the whole tier, with a file of about their size."""
    about = (DEFINITION.get("reply_limits") or {}).get("minutes") or {}
    if not about:
        return None
    minutes = about.get(args.tier)
    if not minutes:
        return "No time estimate: no whole run of the %s tier has been measured." % tier_shown(args.tier)
    place = card_sampling.CARD if card_for_sampling(args.tier, kind, model)["asked"] else card_sampling.PROCESSOR
    runs, size = [one for one in about.get("runs") or [] if one["sampling"] == place], bytes_of(model) / 1e9
    if runs and kind == "cuda" and memory_decides(args, kind) and set(panels) == set(TIERS[args.tier]) and not args.reply_limit and min(one["file_gb"] for one in runs) / 2 <= size <= 2 * max(one["file_gb"] for one in runs) \
            and (packet.on_gpus(model["cards"], escalate.free_gpu_mib) or 0) >= about["at_least_free_mib"]:
        each = [value / one["file_gb"] for one in runs for value in one["minutes"]]  # minutes for each GB of the file
        return "Time: about %d to %d minutes, from %d whole runs of files of %s GB on %s. It depends mostly on how long the model's replies are: with short ones it can be under half the lower figure." % (
            5 * round(size * min(each) / 1.5 / 5), 5 * round(size * max(each) * 1.5 / 5), len(each), " and ".join("%.1f" % one for one in sorted({one["file_gb"] for one in runs})), about["measured_on"])
    return "No time estimate for this run. The whole %s tier takes about %d minutes for %s (%s). It depends mostly on how long a model's replies are, and less on its file." % (tier_shown(args.tier), sum(minutes.values()), about["for"], about["is"])


def workload(tier: str, panels: Mapping[str, str], limits: Mapping[str, int], ladders: Mapping[str, List[int]], batch: Optional[int] = None) -> Dict[str, Any]:
    """What a line asks, as data: the index, the tier by its id and its name, and each benchmark with its panel, its questions and its limits.
    The tier's `arguments` are what a program hands back to select it again. They name the index, so they hold whatever the default is then."""
    rows = [{"component": name, "name": COMPONENTS[name]["name"], "panel": panel, "questions": size_of(name, panel), "counted": counts(name, panel),
             "reply_limits": list(ladders.get(name) or [limits[name]])} for name, panel in panels.items()]
    return {"index": INDEX, "definition_sha256": DEFINITION["sha256"], "state": DEFINITION["state"], "tier": {"id": tier, "name": tier_shown(tier), "arguments": ["--index", INDEX, *definition.tier_arguments(DEFINITION, tier)]}, "batch": batch,
            "benchmarks": rows, "questions": sum(row["questions"] for row in rows), "counted_questions": sum(row["questions"] for row in rows if row["counted"])}


def workload_lines(found: Mapping[str, Any]) -> List[str]:
    """The same in the first lines of `plan` and `run`, so that a log shows which workload was selected, whatever the word on the line was."""
    counted, beside = (", ".join("%s %d" % (row["name"], row["questions"]) for row in found["benchmarks"] if row["counted"] is side) for side in (True, False))
    return ["Index     %s (%s), sha256 %s..." % (found["index"], found["state"], found["definition_sha256"][:16]),
            "Tier      %s, stored as %s%s" % (found["tier"]["name"], found["tier"]["id"], ", batch %d" % found["batch"] if found["batch"] else ""),
            "Asks      %s%s" % ("%s: %d questions that count" % (counted, found["counted_questions"]) if counted else "nothing that counts", ". Beside the index: %s" % beside if beside else ""),
            "To select this %s again: %s" % ("batch" if found["batch"] else "tier", " ".join([*found["tier"]["arguments"], *(["--batch", str(found["batch"])] if found["batch"] else [])]))]


def kept_at_once(fits: int, panels: Mapping[str, str], model: Mapping[str, Any], limits: Mapping[str, int], ladders: Mapping[str, List[int]], kind: str, files: Path, here: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """For `plan`: the number at once that `run` would take from its kept measurement for this model file, server build and machine, where memory holds `fits`. None where
    nothing is kept, or the server is not there yet by which it is kept."""
    several = [name for name in panels if not COMPONENTS[name].get("one_at_a_time") and not COMPONENTS[name].get("agent")]
    request = kept_request(several, panels, model, limits, ladders, kind, files)
    return at_once_measured.kept(request, fits, here, lane.default_cache()) if request else None


def kept_request(several: Sequence[str], panels: Mapping[str, str], model: Mapping[str, Any], limits: Mapping[str, int], ladders: Mapping[str, List[int]], kind: str, files: Path) -> Optional[Dict[str, Any]]:
    """The request that `run` would measure with, without starting or fetching anything. None where nothing can be kept for it."""
    if kind not in MEASURED_ON or not several or not split_model.identity_of(model):
        return None
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
        note, pin = lane._load(files / RUNTIMES[kind] / ".infergrade-unpacked.json"), llama_cpp_builds.archive(kind) or {}
        if note["archive_sha256"] != pin["sha256"]:  # another build was unpacked there, and `run` will not use it
            return None
        found = {"server": str(files / RUNTIMES[kind] / note["server"]), "server_sha256": pin["server_sha256"], "model": str(model.get("path") or files / model["file"]), "model_sha256": model.get("sha256")}
        return request_for(several[0], panels[several[0]], model, found, kind, 1, 1, (ladders.get(several[0]) or [limits[several[0]]])[-1], 1.0)
    return None


def named_number_lines(slots: int, panels: Mapping[str, str], model: Mapping[str, Any], limits: Mapping[str, int], ladders: Mapping[str, List[int]], kind: str, files: Path, here: Mapping[str, Any]) -> List[str]:
    """For `plan`, of a number at once that a person named: what speaks against it, by the memory rule and by the time one reply may take, each only where this
    machine has the figures to judge by. `run` asks with that number all the same."""
    several = [name for name in panels if not COMPONENTS[name].get("one_at_a_time") and not COMPONENTS[name].get("agent")]
    said, fits = plan_memory_lines(max(2, slots), panels, model, limits, ladders) if kind == "metal" else ([], None)
    lines = []
    if said and said[0].startswith(NOT_EVEN_ONE):
        lines.append("WARNING: not even one at a time fits in memory now, by the estimate that Runner goes by. The run starts all the same, and stops if memory becomes critical.")
    elif fits is not None and fits < slots:
        lines.append("WARNING: %d at once does not fit in memory now, by the estimate that Runner goes by: %d would. The run starts all the same, and stops if memory becomes critical." % (slots, fits))
    request = kept_request(several, panels, model, limits, ladders, kind, files)
    late = at_once_measured.time_warning(request, slots, here, lane.default_cache()) if request else None
    return [*lines, *([late + "."] if late else [])]


def kept_number_words(kept: Mapping[str, Any]) -> str:
    return "%s (kept, measured %s)%s" % (
        kept.get("time") or "%d at once is the number that this server wrote fastest with on this machine" % kept["used"], kept["measured"][:10], ". Memory holds more now, so a run first measures %s as well" % " and ".join(map(str, kept["untried"])) if kept["untried"] else "")


def to_download(panels: Mapping[str, str], model: Mapping[str, Any], customer: Optional[Mapping[str, Any]], kind: str, files: Path, cache: Path) -> Tuple[List[str], List[str]]:
    """For `plan`: what `run` would still have to fetch, and the benchmark data among it, by what is on this machine now. The files are known by name and size. `run` checks their digests."""
    def there(one: Mapping[str, Any]) -> bool:
        if one.get(split_model.FIELD):
            parts = one[split_model.FIELD]["parts"]
            return all(path.is_file() and path.stat().st_size == part["size_bytes"] for path, part in zip(split_model.beside(files / one["file"], len(parts)), parts))
        return any(path.is_file() and path.stat().st_size == one["bytes"] for path in (files / name for name in pinned_files._names(one["file"], one["sha256"])))

    missing = ["the model (%.1f GB)" % (model["bytes"] / 1e9)] if not model.get("path") and not there(model) else []
    missing += ["the customer model (%.1f GB)" % (customer["bytes"] / 1e9)] if customer and not there(customer) else []
    pin = runtime_pin(kind)
    missing += [] if there({"file": RUNTIMES[kind] + ".tar.gz", "sha256": pin["sha256"], "bytes": pin["size_bytes"]}) else ["the pinned llama-server"]
    homes, without = {}, []  # type: ignore[var-annotated]
    for harness in sorted({COMPONENTS[name]["harness"] for name in panels}):
        spec = lane.harness_pins(lane.load_pins(), harness)
        homes[harness] = lane.harness_home(spec, cache)
        try:
            lane.verify_prepared(homes[harness], spec, ())
        except (lane.HarnessError, OSError):
            without.append(TOOLS.get(harness, harness))
    missing += ["about 1.2 GB of benchmark tools"] if len(without) == len(homes) else ["the benchmark tools of %s" % " and ".join(without)] if without else []
    data = []
    for name, panel in panels.items():
        pinned = {} if COMPONENTS[name].get("agent") else lane.load_panel(panel)
        size = pinned.get("dataset", {}).get("size_bytes") if "sha256" in pinned.get("dataset", {}) else None
        path = homes[COMPONENTS[name]["harness"]] / "scorers" / pinned["benchmark"] / pinned["dataset"]["file"] if size else None
        if path and not (path.is_file() and path.stat().st_size == size):
            data.append("%s (%s)" % (COMPONENTS[name]["name"], "%d MB" % round(size / 1e6) if size < 1e9 else "%.1f GB" % (size / 1e9)))
    return missing, data


NOT_EVEN_ONE = "Memory: this model does not fit this machine now at this tier"


def plan_memory_lines(most: int, panels: Mapping[str, str], model: Mapping[str, Any], limits: Mapping[str, int], ladders: Mapping[str, List[int]]) -> Tuple[List[str], Optional[int]]:
    """For `plan` on a Mac: how many questions at once fit now, by one look, and how many with other programs closed. A model that was never loaded here has no figures yet.
    With the number that fits, where it is known."""
    look, seen = escalate.mac_look(), None
    several = [name for name in panels if not COMPONENTS[name].get("one_at_a_time") and not COMPONENTS[name].get("agent")]
    if look is None or not several:
        return [], None
    fits: Optional[int] = None
    with contextlib.suppress(OSError, ValueError, TypeError):
        seen = lane._load(lane.default_cache() / at_once_measured.KEPT / (TAKES % split_model.kept_name(model)))
    known = isinstance(seen, dict) and all(type(seen.get(name)) in (int, float) for name in ("cache_mib_per_token", "other_mib", "working_set_mib", "processor_mib"))
    context = max(place_context(name, (ladders.get(name) or [limits[name]])[-1], lane.load_panel(panels[name])) for name in several)
    if not known:
        words = "Memory: %.1f GB can be used now, and other programs hold %.1f GB. How many at once fit is known once this model was loaded here" % (max(0.0, look["free"]) / 1024, look["others"] / 1024)
    else:
        free = max(0.0, min(seen["working_set_mib"], look["free"] - seen["processor_mib"]))
        fits, why = escalate.slots_that_fit(most, context, seen, free)
        closed = escalate.slots_that_fit(most, context, seen, max(0.0, min(seen["working_set_mib"], look["free"] + look["others"] - seen["processor_mib"])))[0]
        words = closing_words(fits, {**why.get("memory", {}), "others_hold_mib": look["others"], "fit_with_others_closed": closed}) or (
            "%s: %s" % (NOT_EVEN_ONE, over_budget(why)) if over_budget(why) else "Memory: %d at once fit%s now" % (fits, "s" if fits == 1 else ""))
        words += ", with %s tokens of context each" % format(context, ",")
    return [words + ".", *(["The largest now: %s" % largest_programs()] if at_a_terminal() else [])], fits


# The model of the job that the worker runs now, for an index that only a job asks under. It is set by `capability_index_job` around the one call of `main` for that job, and by nothing else.
# No file, option or variable sets it: whatever is written down can be copied, and would then say of any run that a job had chosen it.
_JOB: contextvars.ContextVar[Optional[Mapping[str, Any]]] = contextvars.ContextVar("the model of the job that a worker runs", default=None)


@contextlib.contextmanager
def for_a_job(model: Mapping[str, Any]) -> Iterator[None]:
    """For the worker alone: what runs inside is the run of a job for this very model file and sampler. Over on every way out."""
    token = _JOB.set(json.loads(json.dumps(model)))  # a copy: nothing that holds the original can change it
    try:
        yield
    finally:
        _JOB.reset(token)


def model_of(args: argparse.Namespace) -> Dict[str, Any]:
    job = _JOB.get()
    if definition.without_a_maker(DEFINITION) and job is None:  # before the file that the line names is read, and long before anything is fetched
        raise IndexError_(AS_A_JOB % (INDEX, definition.CURRENT))
    model = load_model(args.model, args.sampler, args.sampler_source, args.label, getattr(args, "thinking_levels", None), getattr(args, "thinking_source", None),
                       getattr(args, "model_source", None))
    if definition.without_a_maker(DEFINITION) and (any(model.get(name) != value for name, value in (job or {}).items()) or listed_as(model)
                                                       or file_settings.step_of(model["sampler"]) == file_settings.STEP and not file_settings.cited_from_itself(model, model["sampler"])):
        raise IndexError_(AS_A_JOB % (INDEX, definition.CURRENT))
    return model


# Whether the maker's settings can be established is read from the maker's own pages by the settings rule, and nothing here opens those. So it is never taken from a person's word.
AS_A_JOB = ("%s is asked as a Hub job names it, and not by hand: it is for model files where InferGrade could not establish the maker's settings, which the Hub looks for. "
            "To ask a file by hand, name its sampler with --sampler and --sampler-source under %s")


def set_by_hand(args: argparse.Namespace, setup: Mapping[str, Any], model: Mapping[str, Any], sha256: Optional[str], earlier: Sequence[Mapping[str, Any]] = (), pinned: bool = False) -> List[Dict[str, Any]]:
    """The setup's `overrides`. `model` as it was named, before it was asked to think in some way. `pinned`: the server that a folder began with is one that Runner
    pinned, and named by its path it sets nothing otherwise."""
    python = getattr(args, "python", None)
    return evidence.overrides(
        setup, tier=TIERS[args.tier], own_limits={name: spec["reply"] for name, spec in COMPONENTS.items()},
        rises=[name for name, spec in COMPONENTS.items() if spec.get("reply_ceiling") and len(definition.ladder(DEFINITION, name, args.tier)) > 1],
        agents=[name for name, spec in COMPONENTS.items() if spec.get("agent")], custom_server=bool(getattr(args, "server_binary", None)) and not pinned,
        listed=next((one for one in MODELS.values() if one["sha256"] == sha256), None), model=model,
        turns=setup.get("terminal_bench_turns"), python=evidence.python_said(python_version(python)) if python else None, earlier=earlier)


def by_hand(args: argparse.Namespace, asked: Mapping[str, Any], panels: Mapping[str, str], left: Mapping[str, str], output: Optional[Path] = None) -> List[str]:
    """The same before anything is fetched, a line for each, for `plan` and the first lines of `run`. In a folder that a run began (`output`), with what it asked."""
    model, before, server = model_of(args), {}, getattr(args, "server_binary", None)  # type: ignore[var-annotated]
    with contextlib.suppress(OSError, ValueError, KeyError):
        before = json.loads((output / "index-run.json").read_text(encoding="utf-8"))["setup"] if output else {}
    binary, limits = Path(server).expanduser() if server else None, reply_limits(args)
    digest = sha256_of(binary) if binary and binary.is_file() else ""
    setup = {"panels": {**(before.get("panels") or {}), **panels}, "left_out": {**(before.get("left_out") or {}), **left}, "reply_limits": {name: limits[name] for name in panels}, "reply_ceilings": reply_ceilings(args),
             "reasoning": asked.get("thinking"), "batch": getattr(args, "batch", None), "hours": getattr(args, "hours", None) or evidence.HOURS,
             "server_sha256": digest, "terminal_bench_turns": (getattr(args, "terminal_bench_turns", None) or None) if "terminal_bench" in panels else None}
    given = set_by_hand(args, setup, model, model.get("sha256"), before.get("overrides") or [], bool(digest) and digest == before.get("server_sha256") and before.get("runtime") != batches.CUSTOM_SERVER)
    lines = []
    if definition.without_a_maker(DEFINITION):  # the sampler is the one that this index asks with, where the header turns out to name it
        given, lines = [one for one in given if one["name"] != "sampler"], [
            "The sampler is %s. This run will not count as a reference run." % ("quoted from the file's own header" if file_settings.step_of(model["sampler"]) == file_settings.STEP else
                                                                                 "the defaults of llama.cpp %s, as the job names them" % model["sampler"]["defaults"]["build"])]
    return lines + evidence.by_hand_lines(given, lambda name: COMPONENTS[name]["name"], {name: spec["reply"] for name, spec in COMPONENTS.items()})


def plan(args: argparse.Namespace) -> int:
    model, limits, kind = asked_to_think(model_of(args), getattr(args, "thinking", None)), reply_limits(args), accelerator()
    runtime_pin(kind)  # what `run` would fetch first has to be there
    ceilings, ladders = reply_ceilings(args), reply_ladders(args)
    choose_batch(args, model, limits, print)
    most = memory_decides(args, kind)
    usual = args.slots or default_slots(kind, model)
    slots = most or usual
    output, here = Path(args.output).resolve() if getattr(args, "output", None) else Path(batch_folder(args, model)).resolve(), machine(kind)
    files = Path(args.files).expanduser().resolve() if getattr(args, "files", None) else output.parent / "files"
    # What `run` would ask on this machine. Nothing is built or fetched here, so a container that `run` would build is taken as there.
    left: List[str] = []  # what this machine cannot ask is said further down
    gone: Dict[str, str] = {}  # and by benchmark: what a machine leaves out was not set by hand
    panels = with_a_sandbox(chosen(args, left.append, gone), lane.default_cache(), bool(args.components), left.append, gone)
    panels = with_room_for_the_customer(panels, kind, model, bool(args.components), left.append, gone)
    memory_said, fits = plan_memory_lines(most, panels, model, limits, ladders) if most and kind == "metal" else ([], None)
    kept = kept_at_once(fits or most, panels, model, limits, ladders, kind, files, here) if most else None
    print("%s, tier %s, on %s, %s" % (model["label"], tier_shown(args.tier), kind, (
        "%s. Fewer where memory holds fewer when the run starts" % kept_number_words(kept) if kept else
        "at most %d questions at once: as many as %s free memory holds when the run starts%s" % (
            most, "this Mac's" if kind == "metal" else "the cards'", ", and of those the number that a short measurement then finds fastest" if kind in MEASURED_ON else "")) if most else
                                      "%d question%s at once" % (slots, "" if slots == 1 else "s")))
    selected = workload(args.tier, panels, limits, ladders, getattr(args, "batch", None))
    for line in workload_lines(selected):
        print(line)
    if thinking_line(model):
        print(thinking_line(model))
    for line in [*sampler_lines(model), *by_hand(args, model, panels, gone), *batch_lines(args, model, limits, panels, output)]:
        print(line)
    if getattr(args, "json", None):
        write_json_atomic(args.json, {"version": "infergrade.capability_index_plan.experimental_1", "model": model["label"], **selected, **({"reasoning": model["thinking"]} if model.get("thinking") else {})})
    on_card = card_for_sampling(args.tier, kind, model)
    if on_card["asked"]:
        print("Sampling runs on the graphics card where llama-server can do that, with the same settings. The report says where it ran.")
    elif on_card["because"] == card_sampling.SAMPLER:
        print("Sampling runs on the processor, because this model's sampler has a top-k or a penalty.")
    for line in left:
        print(line)
    earlier = earlier_runs(output.parent, model["label"])
    alike = whole_runs_like_this(args, model, limits, panels, kind, here, (None if kept["untried"] else kept["used"]) if kept else None if most else slots, earlier)
    for line in like_this_lines(alike) if alike else filter(None, [time_line(args, panels, model, kind)]):
        print(line)
    if most and kind == "metal":
        for line in memory_said:
            print(line)
    for line in named_number_lines(args.slots, panels, model, limits, ladders, kind, files, here) if args.slots else ():
        print(line)
    print("%-18s %-31s %9s %16s %s" % ("component", "panel", "questions", "reply limits", "tokens, rough guess"))
    total, guessed = 0, []
    for component, panel in panels.items():
        spec, count = COMPONENTS[component], size_of(component, panel)
        # A conversation and an agent's task are many replies: the guess is for the whole of one, and no single reply's limit bounds it.
        whole = spec.get("agent") or spec.get("conversations")
        guess = count * (spec["tokens_guess"] if whole else min(spec["tokens_guess"], limits[component]))
        total += guess
        if spec.get("tokens_guess_is_a_guess"):  # the definition says where a figure is no measurement, and why
            guessed.append(component)
        limit = ", ".join(format(step, ",") for step in ladders[component]) if component in ladders else format(limits[component], ",")
        print("%-18s %-31s %9d %16s %s%s" % (spec["name"], panel, count, limit, format(guess, ","), "  (a guess)" if component in guessed else ""))
    # Measured on 2026-12-25 over the saved runs that finished: 20 of the quick tier and one of the standard tier, re-asked replies included.
    # They were runs of the candidates. An index that goes on from one calls its tiers by its own names, and says whose runs they were.
    first, larger = (tier_shown(tier) for tier in (definition.first_tier(DEFINITION), definition.larger_tier(DEFINITION)))
    print("\nAbout %s tokens in all by these figures, a rough guess: whole %s runs of thinking models wrote 0.3 to 2.1 times it, and a %s run of a 30B model 2.8 times%s." % (
        format(total, ","), first, larger, ", measured on runs of earlier candidates" if DEFINITION.get("succeeds") else ""))
    for component in panels:
        if COMPONENTS[component].get("diagnostic"):
            print("%s is a diagnostic: shown beside the index, never counted.%s" % (
                COMPONENTS[component]["name"], " Each of its replies reads the whole conversation again." if COMPONENTS[component].get("conversations") else ""))
    rising = [component for component in panels if component in ceilings]
    rule = DEFINITION.get("reply_limits") or {}
    if rising:
        print("Reply limits escalate for %s: a reply that ran out is asked again with the next limit, up to the last." % (
            ", ".join(COMPONENTS[component]["name"] for component in rising)))
        once = [component for component in rising if asks_once_first(component, args.tier, kind, slots, most)]
        if once:
            print("Where %s %d questions at once with the last limit, every question is asked once with it and nothing again." % (
                ("this Mac's free memory holds", several_slots(model)) if kind == "metal" else ("the cards hold", usual)))
        if slots > 1 and any(not COMPONENTS[component].get("one_at_a_time") for component in rising):
            print("This run asks several at once, so a re-ask is a new draw. --slots 1 asks one at a time throughout.")
        else:
            print("This run asks one at a time throughout, so a re-ask continues the reply that ran out, which its report checks.")
        seconds = rule.get("seconds_a_question") or {}
        steps = [(int(step), value) for step, value in seconds.items() if step.isdigit()]
        if steps:
            print("Measured (%s): %s." % (seconds.get("measured_on"), ", ".join("%d seconds a question at %s tokens" % (value, format(step, ",")) for step, value in sorted(steps))))
        if not lane_escalates():
            print("This copy of Runner's benchmark lane does not escalate reply limits yet: a run here asks with the first limit alone, and its report says so beside each score.")
    elif definition.asks_once(DEFINITION, args.tier):
        print("Every question is asked once, with the reply limit above. Where memory holds few places of that size, fewer questions are asked at once, and each is still asked once.")
    for line in cost_lines(slots, output.parent, model["label"], here, [one["run"] for one in alike if one["one_queue"]] or [one["run"] for one in alike], earlier):
        print(line)
    left = [COMPONENTS[name]["name"] for name in definition.left_out_by(DEFINITION, args.tier)]
    if left and not args.components:
        print("The %s tier does not ask %s, which the index counts: its index is an estimate and says so." % (tier_shown(args.tier), ", ".join(left)))
    for component, panel in panels.items():
        if too_few(component, panel):
            print("%s is asked and shown, not counted: it counts from %d %ss on, and this run asks %d. So this run's index has no %s." % (
                COMPONENTS[component]["name"], COMPONENTS[component]["counted_from"], unit_of(component), size_of(component, panel), CATEGORIES[COMPONENTS[component]["category"]].lower()))
    if getattr(args, "batch", None):
        print("This is batch %d%s. `pool` reports the batches of one setup together; a model's index usually narrows with more of them, and never to nothing." % (
            args.batch, "" if getattr(args, "batch_round", 1) == 1 else ", asking %d" % args.batch_round))
    for component, panel in panels.items():
        spec = COMPONENTS[component]
        if spec.get("model_code"):
            where = sandbox.kind()
            print("%s is graded by running the programs that the model writes, one problem at a time, in a sandbox and nowhere else: here %s%s." % (
                spec["name"], SANDBOXES[where], ", which `run` builds first if it is not there (about 1.5 GB)" if where == sandbox.DOCKER else ""))
            if spec.get("test_seconds_guess"):
                print("Testing them is not in the tables above: about %d minutes, by a guess from stand-in answers on another machine." % round(
                    spec["test_seconds_guess"] * size_of(component, panel) / 60))
    customer = MODELS.get(CUSTOMER.get("model", ""))
    for component in panels:
        if COMPONENTS[component].get("needs_customer") and customer:
            print("%s is whole conversations with a customer, one at a time. A second model plays the customer: %s, on the processor with %d threads,"
                  % (COMPONENTS[component]["name"], customer["label"], CUSTOMER["threads"]))
            print("in about %d GB of memory beside the model. Its replies are in no figure above, and waiting for them is not in the hours either." % CUSTOMER["memory_gb"])
    if any(COMPONENTS[component]["harness"] == automation.HARNESS for component in panels):
        print("AutomationBench's tools are an environment of their own, about 0.8 GB more, and need Python 3.13 to be installed.")
    held = DEFINITION.get("extension") or {}
    for component in [name for name in panels if COMPONENTS[name].get("agent")]:
        spec, about = COMPONENTS[component], held.get("components", {}).get(component, {})
        print("%s is not in that estimate: each task runs until it is done or its own time is up, one task at a time. By the tasks' own limits this sample may take up to %.0f hours, "
              "and the run gives it that time." % (spec["name"], agent_seconds(component, panels[component]) / 3600))
        if spec.get("extension"):
            print("%s is part of the extension: %s Its number stands beside the index and is never part of it." % (spec["name"], held.get("question", "")))
        if about.get("pointless_under"):
            print("For a model under %s it is pointless: %s. %s" % (about["pointless_under"], about["why"], held.get("look_first", "")))
        if about.get("not_comparable"):
            print("%s: %s." % (spec["name"], about["not_comparable"][0].upper() + about["not_comparable"][1:]))
    fetched_too = customer and any(COMPONENTS[component].get("needs_customer") for component in panels) and customer["file"] != model.get("file")
    missing, data = to_download(panels, model, customer if fetched_too else None, kind, files, lane.default_cache())
    if missing:
        print("Downloads that a run here still needs: %s." % ", ".join(missing))
    if data:
        print("Benchmark data that is fetched once, on first use: %s." % ", ".join(data))
    if not missing and not data:
        print("Nothing needs downloading: the model, the server, the benchmark tools and their data are here.")
    return 0


TOOLS = {"evalscope": "EvalScope", "inspect": "Inspect", "harbor": "Harbor", "automation": "AutomationBench"}  # the harnesses by the names their makers give them


def python_version(path: str) -> Optional[str]:
    """Which Python a path or a command name is, such as "3.10", or None if it is none that runs."""
    found = shutil.which(path)
    if not found:
        return None
    try:
        done = subprocess.run([found, "-I", "-B", "-c", "import sys;print('%d.%d' % sys.version_info[:2])"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None


def harness_python_problem(harnesses: Iterable[str], requested: Optional[str], cache: Path) -> Optional[str]:
    """Why the benchmark tools cannot be installed with the Python at hand, in words for the person at the terminal, or None.

    The tools are installed once, into an environment of their own, and need a newer Python than this command does:
    stock Ubuntu 22.04 has 3.10. This looks before anything is fetched, so the answer comes in the first second. A harness
    that an earlier call installed needs no Python any more.
    """
    pins = lane.load_pins()
    for name in sorted(harnesses):
        spec = lane.harness_pins(pins, name)
        if (lane.harness_home(spec, cache) / "ready.json").is_file():
            continue
        low, high = tuple(spec["python_min"]), tuple(spec["python_max"])
        wanted = "Python %d.%d to %d.%d" % (low + high) if low != high else "Python %d.%d" % low
        tools = "the benchmark tools (%s)" % TOOLS.get(name, name)
        try:
            found = lane._python_for(spec, requested)
        except lane.HarnessError:
            if requested:
                version = python_version(requested)
                have = "--python %s is %s" % (requested, "Python %s" % version if version else "not a Python that runs")
            else:
                names = ["python%d.%d" % (3, minor) for minor in range(low[1], high[1] + 1)]
                have = "the Python that runs this command is %d.%d and there is no %s on the PATH" % (
                    sys.version_info[0], sys.version_info[1], " or ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names))
            return ("%s need %s to be installed, and %s. Any %s will do, and it need not be the system's python3. Install one and run this again, "
                    "or give the path of one that is there: --python /path/to/python%d.%d" % (tools, wanted, have, wanted, high[0], high[1]))
        # Without uv the environment is made by `python -m venv`, which Debian and Ubuntu ship in a package of its own.
        if not shutil.which("uv") and subprocess.run([found, "-I", "-B", "-c", "import venv, ensurepip"], capture_output=True).returncode != 0:
            version = python_version(found) or "3.x"
            return ("%s would be installed with %s, but that Python cannot make an environment for them: it has no venv or ensurepip module. "
                    "On Debian and Ubuntu that is the package python%s-venv. Install it, or install uv, which this command uses when it is there" % (tools, found, version))
    return None


def prepare(panels: Mapping[str, str], say: Callable[[str], None], cache: Optional[Path] = None, python: Optional[str] = None) -> Dict[str, str]:
    """Install the harnesses, which every component needs, then what single components need on top: only the data of what is asked.

    Returns why a component could not be prepared. Such a component is left without a score, and the others still run.
    `python` is the Python to build the harnesses' environment with, when the lane is not to look for one itself.
    """
    cache, homes, problems = cache or lane.default_cache(), {}, {}
    for harness in sorted({COMPONENTS[name]["harness"] for name in panels}):
        say("preparing %s" % harness)
        mine = [name for name in panels if COMPONENTS[name]["harness"] == harness]
        try:
            homes[harness], held = when_the_lane_is_free(lambda: lane.prepare(cache, python, name=harness, benchmarks=()), say)  # noqa: B023 - called here and now
            if held:  # another run is preparing or asking: this one ends as on a busy machine, and the same command continues it
                raise IndexError_("%s: %s" % (STAYED_BUSY, held))
            if harness == automation.HARNESS:  # as the lane's own `prepare --harness automation`: the benchmark's search index, written once
                automation.prepare(homes[harness])
        except (lane.HarnessError, OSError, subprocess.SubprocessError, urllib.error.URLError) as error:
            # Tools that only benchmarks beside the index need, shown ones and ones on request, are no reason to ask nothing: each of
            # those is left without a score and says why, as when its own preparation fails. Asked for alone, it still ends the run.
            beside = all(COMPONENTS[name].get("diagnostic") or name in DEFINITION["on_request"] for name in mine)
            if not beside or len(mine) == len(panels):
                raise
            for name in mine:
                problems[name] = "could not be prepared: %s" % error
                say("   %s %s" % (COMPONENTS[name]["name"], problems[name]))
    for name, panel in panels.items():
        if name in problems:
            continue
        try:
            if not COMPONENTS[name].get("agent"):
                harness, asked = COMPONENTS[name]["harness"], lane.load_panel(panel)
                own = (panel,) if "sha256" in asked.get("dataset", {}) else ()  # a panel that pins its own data file: MRCR's is about 200 MB
                if own or lane.has_own_data(harness, asked["benchmark"]):
                    say("preparing the data of %s" % panel)
                    _, held = when_the_lane_is_free(lambda: lane.prepare(cache, python, name=harness, panels=own, benchmarks=(asked["benchmark"],)), say)  # noqa: B023 - called here and now
                    if held:
                        raise RuntimeError(held)  # worded below
            if COMPONENTS[name].get("model_code") and sandbox.kind() == sandbox.DOCKER and docker_ready():
                try:  # the container is built once: only where Docker is running and the machine's own sandbox is not to be had
                    sandbox.verified(cache, homes[COMPONENTS[name]["harness"]])
                except lane.HarnessError:
                    say("building the container that %s's programs are tested in, because this machine has no sandbox of its own that can be used: about 1.5 GB, nothing is uploaded" % COMPONENTS[name]["name"])
                    sandbox.prepare(cache, homes[COMPONENTS[name]["harness"]])
            if name == "scicode":
                say("preparing SciCode: 1 GB of test data and its test container")
                scicode.prepare(cache, homes["inspect"])
            if COMPONENTS[name].get("agent"):
                pins = agent_pins(name)
                say("preparing %s: the pinned tasks and the network guard" % COMPONENTS[name]["name"])
                if "bundle" in pins["source"]:  # a release that publishes its task files as one archive, which is checked against the pinned digest of every task
                    say("   its task files are a download of %d MB" % round(pins["source"]["bundle"]["bytes"] / 1e6))
                    agent_tasks.fetch_tasks(homes["harbor"], pins["source"], pins["tasks"])
                else:
                    agent_tasks.fetch_tasks(homes["harbor"], pins["source"])
                with contextlib.suppress(lane.HarnessError, OSError, subprocess.SubprocessError):  # the run fetches it itself if this fails
                    agent_tasks.docker("pull", "-q", "--platform", "linux/amd64", agent_tasks.guard_image(), timeout=600)
        except (lane.HarnessError, OSError, subprocess.SubprocessError, urllib.error.URLError) as error:
            problems[name] = "could not be prepared: %s" % error
            say("   %s %s" % (COMPONENTS[name]["name"], problems[name]))
        except RuntimeError as error:
            if not locked(error):
                raise
            raise IndexError_("%s: %s" % (STAYED_BUSY, error)) from None
    return problems


RUNNING = ".running.lock"  # in the run's folder, held as long as a run works in it. `deliver` sends no folder that is still being written


def run(args: argparse.Namespace) -> int:
    with contextlib.ExitStack() as held:
        return _run(args, held)


def _run(args: argparse.Namespace, held: contextlib.ExitStack) -> int:
    def say(text: str) -> None:
        print(text, flush=True)

    left: Dict[str, str] = {}
    quoted = model_of(args)
    model = asked_to_think(quoted, getattr(args, "thinking", None))
    limits, ceilings, ladders = reply_limits(args), reply_ceilings(args), reply_ladders(args)
    choose_batch(args, model, limits, say)
    output = Path(args.output or batch_folder(args, model)).resolve()
    done = finished_here(output)  # what an earlier call finished here keeps its score, also where this machine could not ask it today
    kind = accelerator()
    refuse_another_server(output, kind, args.server_binary)
    panels = chosen(args, say, left, done)
    lane._check_sampler(model["sampler"])  # before anything is fetched
    panels = with_room_for_the_customer(panels, kind, model, bool(args.components), say, left, bool(args.share_machine), done)
    by_memory, usual = memory_decides(args, kind), args.slots or default_slots(kind, model)
    slots = by_memory or usual  # where memory decides, the most: each benchmark's row says how many it was
    on_mac = bool(by_memory) and kind == "metal"
    enough = several_slots(model) if on_mac else usual  # from this many on, one asking with the last limit is worth it
    cards = card_list(args.cards or model["cards"]) if kind == "cuda" else None
    keeper = _files_of(args, output.parent / "files")  # known from here on, long before the first byte of it is written
    files = keeper.path
    if keeper is not _kept:
        held.enter_context(keeper)
    shared = bool(args.share_machine)
    if shared and kind != "cuda":
        raise IndexError_("--share-machine is for a machine with several NVIDIA cards, one run on each")
    cache = cache_for(cards, shared)
    panels = with_a_sandbox(panels, cache, bool(args.components), say, left, done)
    with_customer = [name for name in panels if COMPONENTS[name].get("needs_customer")]
    unattended = bool(getattr(args, "unattended", False))
    to_ask = [name for name in panels if name not in done and not COMPONENTS[name].get("agent")]
    if unattended and to_ask and kind == "metal":  # nobody is there to stop it: a start that the estimate has no room for is refused, before anything is fetched
        busy = wait_until_free(say, shared)
        if busy:
            raise IndexError_("%s: %s" % (STAYED_BUSY, busy))
        too_much = over_budget_before(model, kind, places_needed(args.slots, to_ask, lambda name, limit: place_context(name, limit, lane.load_panel(panels[name])), limits, ladders))
        if too_much:
            raise IndexError_("%s: %s" % (over_budget_ending(output, panels, too_much), too_much))
    # Before a folder is made or anything is fetched: can the benchmark tools be installed here at all?
    no_python = harness_python_problem({COMPONENTS[name]["harness"] for name in panels}, args.python, cache)
    if no_python:
        raise IndexError_(no_python)
    output.mkdir(parents=True, exist_ok=True)
    held.enter_context(file_lock(output / RUNNING, shared=True))  # shared: it keeps no other run out, and never did
    say("capability index: %s, tier %s, %s, %s -> %s" % (model["label"], tier_shown(args.tier), kind, at_once_words({"slots": slots, "at_once": by_memory and chosen_by_memory(kind, by_memory)}), output))
    for line in [*workload_lines(workload(args.tier, panels, limits, ladders, args.batch)), *filter(None, [thinking_line(model)])]:
        say(line)
    for line in [*sampler_lines(model), *by_hand(args, model, panels, left, output)]:
        say(line)
    agents = [COMPONENTS[name]["name"] for name in panels if COMPONENTS[name].get("agent")]
    if agents and (model.get("thinking") or {}).get("level") not in (None, ON, TEMPLATES_OWN, ALWAYS):  # the agent-tasks lane has no such setting yet
        if model["thinking"]["asked"] != HIGHEST:
            raise IndexError_("%s can only be asked at the template's own default, so it does not go with --thinking %s" % (" and ".join(agents), model["thinking"]["asked"]))
        say("%s: agent tasks are asked at the template's own default, not at the level above" % " and ".join(agents))
    unprepared = prepare(panels, say, cache, python=args.python)
    missing = [name for name in panels if name in unprepared and name not in done]
    if missing:  # said again where the asking begins: the line above it can be far up
        say("NOT ASKED in this run: %s. %s" % (left_out_words(missing, panels), "The same command asks what is missing once it can be prepared"))
        for name in missing:
            say("   %s %s" % (COMPONENTS[name]["name"], unprepared[name]))
        if len(missing) == len(panels):  # before the server and the model are fetched for nothing
            raise IndexError_("nothing that was asked for could be prepared: %s" % "; ".join("%s %s" % (COMPONENTS[name]["name"], unprepared[name]) for name in missing))
    with _fetching_into(keeper):  # two runs started together must not unpack the same server at once
        found = server_files(files, kind, args.server_binary, say)
        found["model"], found["model_sha256"] = model_file(model, files, say)
        if with_customer:  # the same file for every model under test, named by the index's definition
            found["customer_label"] = MODELS[CUSTOMER["model"]]["label"]
            found["customer"], found["customer_sha256"] = model_file(MODELS[CUSTOMER["model"]], files, say)
    manifest = model.get(split_model.FIELD)
    of_the_file = {}
    if definition.without_a_maker(DEFINITION):  # before anything is written or asked: the header of the very file that is asked has to say these settings
        try:
            of_the_file = {file_settings.FIELD: file_settings.of_run(model, Path(found["model"]), manifest["parts"][0]["sha256"] if manifest else found["model_sha256"], lane.sampler({"protocol": PROTOCOL, "sampler": model["sampler"]}),
                                                                     kind, (found["server_sha256"], found.get(LIBRARIES)))}
        except file_settings.NotItsSettings as error:
            raise IndexError_("%s. Nothing was asked" % error) from None
    setup = {"tier": args.tier, "panels": panels, "protocol": PROTOCOL, "seed": args.seed, "slots": slots, "cards": cards,
             "reply_limits": {name: limits[name] for name in panels}, "runtime": found["runtime"], "server_sha256": found["server_sha256"],
             **libraries_in(found),
             "server_expected": {"runtime": RUNTIMES[kind], "archive_sha256": (llama_cpp_builds.archive(kind) or {}).get("sha256"), **{name: found[name] if found.get("server_archive_sha256") else None for name in ("server_sha256", "beside_binary_sha256")}}, "server_archive_sha256": found.get("server_archive_sha256"),
             "model": {"label": model["label"], **({split_model.FIELD: split_model.without_links(manifest)} if manifest else {"sha256": found["model_sha256"]}), "file": without_a_query(Path(found["model"]).name), "sampler": model["sampler"],
                       "sampler_sent": lane.sampler({"protocol": PROTOCOL, "sampler": model["sampler"]}),
                       "size_bytes": sum(path.stat().st_size for path in (split_model.beside(Path(found["model"]), len(manifest["parts"])) if manifest else [Path(found["model"])])),  # measured on what runs
                       "source": source_of(model, Path(found["model"]), found["model_sha256"])},  # null for a local file of which nobody said it, or another address
             "machine": machine(kind), "commit": commit(), "definition": {"index": INDEX, "sha256": DEFINITION["sha256"]}, "shared_machine": shared, "hours": args.hours, "left_out": left,
             # From here on also the usual value is written (USUAL): a reader cannot tell a field that is missing because all was as usual from one that was not recorded.
             "customer": {"label": found["customer_label"], "sha256": found["customer_sha256"], "context_tokens": CUSTOMER["context_tokens"], "threads": CUSTOMER["threads"]} if with_customer else None,
             "terminal_bench_turns": (args.terminal_bench_turns or None) if "terminal_bench" in panels else None,
             "at_once": chosen_by_memory(kind, by_memory) if by_memory else None,
             "slots_given": bool(args.slots),  # by --slots: neither memory nor a measurement had a say
             queue.FIELD: bool(getattr(args, "one_queue", False)),
             "asked_once": definition.asks_once(DEFINITION, args.tier),  # by the tier, whatever the machine holds
             "reasoning": model.get("thinking") or None,
             **of_the_file,
             "sampling_on_card": card_for_sampling(args.tier, kind, model),
             "batch": args.batch or None,
             **({"round": args.batch_round} if args.batch else {})}  # which asking of that batch this is. Without a batch there is none
    rising = {name: ceilings[name] for name in panels if name in ceilings}
    if rising:  # the last limit of each benchmark whose limit escalates, and whether this copy of the lane can do that
        setup["reply_ceilings"] = rising
        setup["reply_ladders"] = {name: ladders[name] for name in rising}  # every limit in order, of which the ceiling is the last
        setup["escalation"] = {"factor": (DEFINITION.get("reply_limits") or {}).get("factor", 2), "by_the_lane": lane_escalates(),
                               # Where the cards hold it, a benchmark is asked once with its last limit and nothing again. Its row says which it was.
                               "one_limit_where_it_fits": bool(definition.one_limit(DEFINITION, args.tier) and lane_escalates())}
        if not lane_escalates():
            say("this copy of Runner's benchmark lane does not escalate reply limits yet: %s asked with the first limit alone, which the report says beside each score" % (
                ", ".join("%s is" % COMPONENTS[name]["name"] for name in rising) if len(rising) == 1 else ", ".join(COMPONENTS[name]["name"] for name in rising) + " are"))
    version, unknown, given_before = VERSION, False, []  # type: ignore[var-annotated]
    named: Optional[str] = NAMED_BY_PATH  # a folder that is begun now. One of an earlier version stays without it
    saved, earlier = output / "index-run.json", None
    if saved.is_file():
        before = json.loads(saved.read_text(encoding="utf-8"))["setup"]
        before["model"] = without_a_key(before["model"])
        earlier = before.get("commit")  # the version of the last call in this folder
        as_begun(setup, before)
        same = ("tier", "seed", "slots", "cards", "server_sha256", "terminal_bench_turns", "hours", "batch", "round", "at_once", queue.FIELD)
        # `sampling_on_card` is not among them: as with how many the cards' memory allows, each benchmark's row says what it was.
        # A folder from before `hours` was saved may continue. Every other key counts also when it is absent. One word for two tiers is no match either.
        changed = [key for key in same if before.get(key) != setup.get(key) and not (key == "hours" and key not in before)]
        changed += ["reasoning effort"] if level_of(before) != level_of(setup) else []
        changed += ["index"] if tier_here(before) != before["tier"] else []
        # A draft changes under one name, and a frozen file could only by mistake. The folder keeps the definition it began under, so its later benchmarks would be another one's under that label.
        changed += ["version of %s" % INDEX] if DEFINITION.get("succeeds") and (before.get("definition") or {}).get("index") == INDEX and before["definition"].get("sha256") != DEFINITION["sha256"] else []
        changed += [key for key in ("sha256", split_model.FIELD, "label", "sampler") if before["model"].get(key) != setup["model"].get(key)]
        changed += ["where its settings are from"] if before.get(file_settings.FIELD) != setup.get(file_settings.FIELD) else []
        changed += ["reply limit of %s" % name for name, limit in setup["reply_limits"].items() if before["reply_limits"].get(name) not in (None, limit)]
        # One fixed limit and limits that escalate are two measurements. A benchmark that this folder has not asked yet may come with either.
        changed += ["escalating reply limits of %s" % name for name in panels if name in before["panels"] and (before.get("reply_ceilings") or {}).get(name) != rising.get(name)]
        changed += ["escalating reply limits"] if before.get("escalation") and setup.get("escalation") and before["escalation"] != setup["escalation"] else []
        # The same first and last limit with other limits between them is another measurement too.
        changed += ["reply limits of %s between its first and its last" % name for name in panels if name in before["panels"] and name in rising
                    and (before.get("reply_ceilings") or {}).get(name) == rising[name] and batches.planned_limits({**before, "escalation": {**(before.get("escalation") or {}), "by_the_lane": True}}, name) != ladders[name]]
        changed += ["panel of %s" % name for name, panel in panels.items() if before["panels"].get(name) not in (None, panel)]
        # Another customer is another benchmark. A call that asks nothing with a customer keeps the folder's record of it.
        changed += ["customer model"] if before.get("customer") and setup.get("customer") and before["customer"] != setup["customer"] else []
        if before.get("definition"):  # a folder is a run of the definition it began under
            setup["definition"] = before["definition"]
        elif any((output / "runs" / name / "run.json").is_file() for name in before["panels"]):
            del setup["definition"]
        if before.get("customer") and not setup.get("customer"):
            setup["customer"] = before["customer"]
        moved = before.get("machine") and another_machine(before["machine"], setup["machine"]) and any(
            (output / "runs" / name / "report.json").is_file() or asked_before(output / "runs" / name) for name in before["panels"])
        made = servers_of(output, before)
        other = another_server(made, found)
        changed += ["llama-server"] if other and "server_sha256" not in changed else []
        if changed:
            raise IndexError_("%s holds a run with another setup (%s). Choose another --output, or the same options as before%s" % (output, ", ".join(changed), ". " + other if other else ""))
        setup["runtime"] = made[0]["runtime"]  # the name that the folder has for this very server
        if moved:
            say("this folder was begun on another machine (%s; this one is %s). Scores do not depend on it; each row names its own machine" % tuple(
                capability_index_html.machine_of(seen) for seen in (before["machine"], setup["machine"])))
        setup["panels"] = {**before["panels"], **panels}
        # What this call leaves out and an earlier call began without finishing has no row any more: it would stand there without a
        # score, with that call's note, and keep the run from ever ending as done. Its saved replies stay, for a machine that can ask it.
        setup["panels"] = {name: panel for name, panel in setup["panels"].items() if name not in left}
        # Why a component was left out stays known when a later call names only some components: until that component is asked
        # or is finished. One that has its score is never left out.
        setup["left_out"] = {name: why for name, why in {**(before.get("left_out") or {}), **left}.items() if name not in panels and name not in done}
        setup["reply_limits"] = {**before["reply_limits"], **setup["reply_limits"]}
        if before.get("reply_ceilings") or rising:
            setup["reply_ceilings"] = {**(before.get("reply_ceilings") or {}), **rising}
            if before.get("reply_ladders") or setup.get("reply_ladders"):
                setup["reply_ladders"] = {**(before.get("reply_ladders") or {}), **(setup.get("reply_ladders") or {})}
            setup["escalation"] = setup.get("escalation") or before.get("escalation")
        begun = any(asked_before(output / "runs" / name) or (output / "runs" / name / "report.json").is_file() for name in before["panels"])
        if "overrides" not in before and begun:  # an earlier version began this folder, and what was set by hand then is not known
            unknown = True
        for name in ("server_expected", "server_archive_sha256") if begun else ():  # of the call that began it: the pin can have moved since, and this server is the same one
            setup.pop(name, None)
            if name in before:
                setup[name] = before[name]
        given_before = before.get("overrides") or []
        named = before.get(NAMED)
    if named:
        setup[NAMED] = named
    if not unknown:
        setup["overrides"] = set_by_hand(args, setup, quoted, found["model_sha256"], given_before, pinned=saved.is_file() and setup["runtime"] != batches.CUSTOM_SERVER)
    notes: Dict[str, Dict[str, Any]] = json.loads(saved.read_text(encoding="utf-8")).get("notes", {}) if saved.is_file() else {}
    notes = {name: note for name, note in notes.items() if name in setup["panels"]}  # a note of what is left out now, such as that the machine was busy, is no row's
    # A folder can be continued after an update. Then each component names the version that asked it last. A component that
    # was asked before versions were noted for each one gets the version of the folder's last call: it was asked by that one or an earlier one.
    for name in setup["panels"]:
        if earlier and (output / "runs" / name / "run.json").is_file() and not notes.get(name, {}).get("commit"):
            notes.setdefault(name, {})["commit"] = earlier
    write_json_atomic(str(saved), {"version": version, "setup": setup, "notes": notes})
    memory: List[Optional[Dict[str, float]]] = []  # what the model's server takes, once it was looked at in this call
    heard = lane._Stop.heard
    started = time.monotonic()
    together_: Dict[str, Dict[str, Any]] = {}
    afresh = [True] if getattr(args, "measure_again", False) else []
    closing_said: List[bool] = []

    def asked_with(context: int) -> int:
        """How many at once this run, in this call or an earlier one, has asked with at this context. By its folders, so that a stop changes nothing. 0 where it has not."""
        most = 0
        for name in setup["panels"]:
            folder = output / "runs" / name
            if COMPONENTS[name].get("one_at_a_time") or COMPONENTS[name].get("agent") or not folder.is_dir():
                continue
            for record in ("run.json", "report.json"):
                with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
                    identity = json.loads((folder / record).read_text(encoding="utf-8"))["identity"]
                    if identity["server"]["context_tokens"] == context and asked_before(folder):
                        most = max(most, identity.get("concurrency", 1))
                        break
        return most

    def as_begun_with(number: int, why: Mapping[str, Any]) -> Dict[str, Any]:
        """The `at_once_chosen` of a benchmark that is asked with the number of an earlier one: that one's, with the figures of now."""
        found = next((note["at_once_chosen"] for note in notes.values() if (note.get("at_once_chosen") or {}).get("used") == number), {"asked": slots, "because": escalate.AS_BEGUN})
        return {**{name: value for name, value in found.items() if name != "capped"}, "used": number, **{name: why[name] for name in ("memory",) if name in why}}

    gate = Gate(kind, cards, memory, unattended, bool(args.slots), say, asked_with)
    held.enter_context(lane.every_start_needs_an_answer())  # from here on no model server starts without the gate's answer for it

    def measured_at(places: int, context: int) -> lane.Go:
        return gate.ask(places, context, trial=True)

    def look_first(request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return look_at_memory(memory, request, cards, say, cache, shared, go=gate.first(model, request["server"]["context_tokens"]))

    def ended_over_budget(error: lane.NoRoom) -> IndexError_:
        """Its notes are saved, and with answers its report, as those of any run that stopped. The same command continues."""
        begun = has_answers(output, panels)
        if begun:
            write_json_atomic(str(saved), {"version": version, "setup": setup, "notes": notes})
            write_report(output, setup, notes)
        return IndexError_("%s: %s. %s" % (over_budget_ending(output, panels, error), error, "What was asked is kept, and the same command continues when there is room" if begun else "Nothing was asked"))

    if unattended and to_ask and kind in ("metal", "cuda"):  # and again by what its server says that it takes, with --slots too, before the first question
        largest = max(to_ask, key=lambda name: request_for(name, panels[name], model, found, kind, 1, args.seed, (ladders.get(name) or [limits[name]])[-1], args.hours)["server"]["context_tokens"])
        asks = request_for(largest, panels[largest], model, found, kind, 1, args.seed, (ladders.get(largest) or [limits[largest]])[-1], args.hours)
        unseen = look_first(asks)
        if unseen:
            if OVER in unseen:
                raise IndexError_("%s: %s" % (over_budget_ending(output, panels, unseen[OVER]), unseen[OVER]))
            if unseen.get("outcome") == "interrupted":
                say("stopped. The same command continues.")
                return 3
            raise IndexError_("%s: %s" % (STAYED_BUSY, unseen["problem"]))
        needs = places_needed(args.slots, to_ask, lambda name, limit: request_for(name, panels[name], model, found, kind, 1, args.seed, limit, args.hours)["server"]["context_tokens"], limits, ladders)
        try:
            for places, context in needs:
                gate.ask(places, context, trial=True)
        except lane.NoRoom as error:
            raise IndexError_("%s: %s" % (over_budget_ending(output, panels, error), error)) from None
    if getattr(args, "one_queue", False):
        def asks_with(component: str, at_once: int, context: Optional[int] = None) -> Dict[str, Any]:
            """What this benchmark asks in one queue: once, with its last limit, and with the context that all benchmarks of the queue share."""
            request = request_for(component, panels[component], model, found, kind, at_once, args.seed, (ladders.get(component) or [limits[component]])[-1], args.hours)
            return {**request, "server": {**request["server"], **({"context_tokens": context} if context else {})}}

        def fit(context: int) -> Tuple[Optional[Dict[str, Any]], int, Optional[Dict[str, Any]]]:
            """(a note where the machine cannot be looked at now, how many at once with this context, why)."""
            if not by_memory:
                return None, slots, None
            unseen = None if memory else look_first(asks_with(able[0], 1))
            if unseen:
                return unseen, 0, None
            held, why = gate.read(slots, context) if on_mac else escalate.first_slots(slots, usual, context, memory[0], packet.on_gpus(cards, escalate.free_gpu_mib))
            floor = gate.floor(context)
            error = gate.against(why, max(1, floor), BEGAN_WITH) if unattended else None
            if error:
                return over_note(error), 0, None
            if floor:
                return None, floor, as_begun_with(floor, why)
            say_what_closing_would_do(held, why, say, closing_said, "")
            return None, held, why

        def fastest(ceiling: int, context: int, why: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
            return fastest_under(kind, ceiling, why, asks_with(able[0], 1, context), setup["machine"], cache, say, afresh, gate=measured_at)

        able, by_themselves = [], {}  # type: ignore[var-annotated]
        for name in panels:
            why_not = None if name in unprepared else one_queue_problem(name, panels[name], args.tier, kind, model, name in ladders)
            if not why_not and name not in unprepared and definition.asks_once(DEFINITION, args.tier) and limits[name] > COMPONENTS[name]["reply"]:
                why_not = "its reply limit was set by hand and needs a larger context than the others have"  # which would be another setup for them
            if why_not:
                by_themselves.setdefault(why_not, []).append(COMPONENTS[name]["name"])
            elif name not in unprepared:
                able.append(name)
        for why_not, names in by_themselves.items():
            say("not in one queue: %s, because %s" % (", ".join(names), why_not))
        # Fewer than the usual several leave the queue only where a smaller first limit could be asked with more at once. A tier with one limit has none.
        together_ = ask_in_one_queue(output, able, asks_with, fit, fastest, enough if by_memory and not definition.asks_once(DEFINITION, args.tier) else 2, cards, say, cache, shared, look_again=on_mac and not unattended, gate=gate)
        too_much = [note.pop(OVER) for note in together_.values() if OVER in note]
        for component, note in together_.items():
            asked_now = note.pop("asked_now")
            differed = noted_difference(output / "runs" / component, notes.get(component, {}))
            asked_by = setup["commit"] if asked_now else notes.get(component, {}).get("commit")
            notes[component] = {**note, **({"regrade_differed": differed} if differed else {}), **({"commit": asked_by} if asked_by else {})}
        if too_much:
            raise ended_over_budget(too_much[0])
        write_json_atomic(str(saved), {"version": version, "setup": setup, "notes": notes})
    # What may still run is said before anything else is started, so a benchmark that left such a program behind comes first.
    for number, (component, panel) in enumerate(sorted(panels.items(), key=lambda one: UNSETTLED not in together_.get(one[0], {})), 1):
        say("[%d of %d] %s, %s" % (number, len(panels), COMPONENTS[component]["name"], panel))
        asked_by = notes.get(component, {}).get("commit")
        if component in together_:
            if UNSETTLED not in notes[component] and lane._Stop.heard == heard:
                notes[component] = graded_again(output / "runs" / component, notes[component], say, cache)
                differed = noted_difference(output / "runs" / component, notes[component])
                notes[component].update({"regrade_differed": differed} if differed else {})
        elif component in unprepared:  # what was asked earlier stays, and so does the version that asked it
            notes[component] = {"outcome": None, "regrade": None, "problem": unprepared[component], **({"commit": asked_by} if asked_by else {}),
                                **{key: value for key, value in notes.get(component, {}).items() if key == "at_once_chosen"}}
        else:
            folder, at_once = output / "runs" / component, slots
            record = folder / "run.json"
            before_call = record.read_bytes() if record.is_file() else None
            if unclear(folder):  # neither continued nor begun again: either could cost the replies that it may hold
                say("   not asked: %s" % kept_words(folder))
                notes[component] = {"outcome": None, "regrade": None, "problem": kept_words(folder), **({"commit": asked_by} if asked_by else {})}
                write_json_atomic(str(saved), {"version": version, "setup": setup, "notes": notes})
                summary = write_report(output, setup, notes)
                continue
            if settled_slots(folder):  # an earlier call found that the cards hold fewer at once
                at_once = min(slots, settled_slots(folder))
            chosen_by = notes.get(component, {}).get("at_once_chosen") if settled_slots(folder) else None
            decides = bool(by_memory) and not settled_slots(folder) and not COMPONENTS[component].get("one_at_a_time") and not COMPONENTS[component].get("agent")
            on_card = asks_for_the_card(component, panel, args.tier, kind, model) if settled_on_card(folder) is None else settled_on_card(folder)  # a folder keeps what it began with
            stopped = None
            if on_mac and not unattended and settled_slots(folder) and component not in finished_here(output) and not ended_for_good(folder) and going_on_with(folder):
                waited = no_room_to_go_on(*going_on_with(folder), say)
                stopped = {"outcome": None, "regrade": None, "problem": waited, "gave_up": True} if waited else None
            if decides and not memory:
                stopped = look_first(request_for(component, panel, model, found, kind, 1, args.seed, limits[component], args.hours))
            ladder = ladders.get(component)

            def fits(limit: int) -> Tuple[int, Dict[str, Any]]:
                """How many of this benchmark's questions the cards or this Mac hold at once with this reply limit, and why."""
                context = request_for(component, panel, model, found, kind, 1, args.seed, limit, args.hours)["server"]["context_tokens"]  # noqa: B023 - called here and now
                return gate.read(slots, context) if on_mac else escalate.first_slots(slots, usual, context, memory[0], packet.on_gpus(cards, escalate.free_gpu_mib))
            # One asking with the tier's last limit, where the definition says so and the cards hold it; otherwise the tier's limits one after another.
            once = bool(ladder) and asks_once_first(component, args.tier, kind, slots, by_memory)
            if once and settled_limits(folder):  # a folder that has asked keeps the limits it began with
                once = settled_limits(folder) == [ladder[-1]]
            elif once and record.is_file() and not asked_before(folder):  # begun and never asked, so it holds no reply: the first try is made again
                remove_unasked(folder)
            if decides and not stopped:
                if record.is_file():  # begun and never asked: it holds no reply, and may name another number
                    remove_unasked(folder)
                if once:
                    at_once, chosen_by = fits(ladder[-1])
                    once = at_once >= enough  # fewer than usual: a smaller first limit lets more be asked at once
                if not once:
                    at_once, chosen_by = fits(limits[component])
                limit = ladder[-1] if once and ladder else limits[component]
                context = request_for(component, panel, model, found, kind, 1, args.seed, limit, args.hours)["server"]["context_tokens"]
                floor = gate.floor(context)
                error = gate.against(chosen_by, max(1, floor), BEGAN_WITH) if unattended else None
                if error:
                    stopped = over_note(error)
                elif floor:  # the number is settled, and a measurement now would only choose another
                    at_once, chosen_by = floor, as_begun_with(floor, chosen_by)
                    say("   %d at once, as this run began" % at_once)
                elif on_mac and chosen_by["because"] == escalate.NO_FIGURES:
                    say("   %s" % MAC_NOT_KNOWN)
                else:
                    say("   %d at once (%s%s)" % (at_once, chosen_by["because"].replace("_", " "), ", by this Mac's free memory" if on_mac else ""))
                    say_what_closing_would_do(at_once, chosen_by, say, closing_said)
                    try:
                        at_once, chosen_by = fastest_under(kind, at_once, chosen_by, request_for(component, panel, model, found, kind, 1, args.seed, limit, args.hours), setup["machine"], cache, say, afresh, gate=measured_at)
                    except lane.HarnessError:  # stopped meanwhile
                        stopped = {"outcome": "interrupted", "regrade": None, "problem": None}
            made_smaller: List[lane.Go] = []

            def clear(request: Dict[str, Any]) -> Tuple[Dict[str, Any], lane.Go]:
                """Right before each start of this benchmark's server: the memory gate's answer for the number at once that it is really started with."""
                places, context = request.get("concurrency", 1), request["server"]["context_tokens"]
                go = gate.ask(places, context, own=bool(settled_slots(folder)), alone=bool(COMPONENTS[component].get("one_at_a_time") or COMPONENTS[component].get("agent")))  # noqa: B023 - called here and now
                if not go.capped:
                    return request, go
                if once and go.at_once < enough:  # noqa: B023
                    raise lane.NoRoom("%d at once fit with the last reply limit" % go.at_once)
                say("   %s" % capped_words(places, go))
                made_smaller[:] = [go]  # noqa: B023
                return {**{key: value for key, value in request.items() if key != "concurrency"}, **({"concurrency": go.at_once} if go.at_once > 1 else {})}, go

            while not stopped:
                request = request_for(component, panel, model, found, kind, at_once, args.seed, ladder[-1] if once else limits[component], args.hours, args.terminal_bench_turns,
                                      args.terminal_bench_free_disk, ceiling=None if once else ceilings.get(component),
                                      ladder=ladder if ladder and not once and lists_its_limits(args.tier) else None, on_card=on_card)
                floor = 0 if args.slots or settled_slots(folder) or COMPONENTS[component].get("one_at_a_time") or COMPONENTS[component].get("agent") else gate.floor(request["server"]["context_tokens"])
                if floor and floor != at_once:  # also where neither memory nor a measurement chose
                    at_once, chosen_by = floor, chosen_by and as_begun_with(floor, chosen_by)
                    continue
                differed = noted_difference(folder, notes.get(component, {}))
                # With several at once on a Mac, a larger limit's number is worked out from its memory again. One at a time stays one.
                asks, more = (run_agent, {}) if COMPONENTS[component].get("agent") else (run_component, {"by_this_macs_memory": True} if on_mac and request.get("concurrency", 1) > 1 else {})
                if more and (chosen_by or {}).get("because") == at_once_measured.MEASURED:  # a larger limit's context gets a measurement of its own
                    more["settle"] = lambda ceiling, why, rung: fastest_under(kind, ceiling, why, rung, setup["machine"], cache, say, afresh, locked=True, gate=measured_at)
                notes[component] = asks(folder, request, cards, say, cache, shared, clear=clear, **more)
                if OVER in notes[component] and once and ladder and not asked_before(folder):  # a smaller first limit needs less, and is no other number at once
                    once = False
                    say("   no room for one asking with %s tokens; asking with %s instead" % (format(ladder[-1], ","), " and then ".join(format(step, ",") for step in ladder)))
                    if record.is_file():
                        remove_unasked(folder)
                    if decides:
                        at_once, chosen_by = fits(limits[component])
                    continue
                if made_smaller:
                    chosen_by, at_once = escalate.capped(chosen_by, at_once, made_smaller[0]), made_smaller[0].at_once
                    made_smaller.clear()
                differed = noted_difference(folder, notes[component]) or differed
                if differed:
                    notes[component]["regrade_differed"] = differed
                if not str(notes[component].get("problem") or "").startswith(NO_ROOM) or asked_before(folder):
                    break
                if floor:  # what this run has asked with is not made smaller where nobody can see it
                    break
                if decides and at_once > (enough if once else 1):  # the estimate was a little high
                    at_once -= 1
                    chosen_by = {**chosen_by, "used": at_once, "because": escalate.COULD_NOT_LOAD}
                    say("   the server could not load the model for %d questions at once; trying %d" % (at_once + 1, at_once))
                    remove_unasked(folder)
                    continue
                if once:  # the cards do not hold that many contexts of the last limit: the first limit needs less, and only what runs out is asked again
                    once = False
                    say("   the server could not load the model for %d questions at once with %s tokens each; asking with %s instead" % (
                        request.get("concurrency", 1), format(ladder[-1], ","), " and then ".join(format(step, ",") for step in ladder)))
                    remove_unasked(folder)
                    if decides:
                        at_once, chosen_by = fits(limits[component])
                    continue
                if request.get("concurrency", 1) < 2 or unattended and args.slots:  # a number that somebody asked for is not lowered where nobody can see it
                    break
                # Most often the cards cannot hold the context of that many questions at once. Fewer need less.
                at_once //= 2
                say("   the server could not load the model for %d questions at once; trying %d" % (request["concurrency"], at_once))
                remove_unasked(folder)  # it holds no reply, and a folder keeps the number it began with
            if stopped:
                notes[component] = {**stopped, **({"at_once_chosen": chosen_by} if chosen_by and OVER not in stopped else {})}  # why it has its number stays known
            elif chosen_by:
                notes[component]["at_once_chosen"] = chosen_by
            if record.is_file() and record.read_bytes() != before_call:
                asked_by = setup["commit"]
            if asked_by:
                notes[component]["commit"] = asked_by
            error = notes[component].pop(OVER, None)
            if error:
                raise ended_over_budget(error)
        write_json_atomic(str(saved), {"version": version, "setup": setup, "notes": notes})
        summary = write_report(output, setup, notes)
        one = next(item for item in (*summary["components"], *summary["extension"]["components"]) if item["component"] == component)
        say("   %s: %s" % (COMPONENTS[component]["name"], "score %s" % percent(one["score"]).strip() if one["score"] is not None
                           else "no score (%s)" % (one.get("problem") or in_words(one))))
        note_reply_speeds(output, component, one, say)
        if UNSETTLED in notes[component]:  # before anything else is started: what may still run takes the time and memory of whatever comes next
            pids = ", ".join(map(str, notes[component][UNSETTLED]))
            say("%s %s, then the same command continues." % (NOTHING_ELSE, "Check and end PID %s first" % pids if pids else "Check first that nothing of it still runs"))
            return 3
        # The signal itself counts too, however the benchmark ended: it may have ended the harness or come after the last question.
        if notes[component].get("outcome") in ("interrupted", "killed") or lane._Stop.heard != heard:
            say("stopped. The same command continues.")
            return 3
        if notes[component].get("gave_up"):
            say("the machine stayed busy, so the run ends here. The same command continues it later.")
            return 2
    say("")
    say(text_report(summary))
    say("%s  (%s in this call)" % (output / "index-report.txt", duration(time.monotonic() - started)))
    # Done when the index is complete. A run of diagnostics alone has no index, and is done when each ran to its end.
    beside = [*summary["components"], *summary["extension"]["components"]]
    only_diagnostics = beside and all(one["diagnostic"] and one["state"] == "complete" for one in beside)
    if not (summary["index"].get("complete") or only_diagnostics):
        return 2
    if summary["index"]["diagnostics_unfinished"]:  # the index does not need it, so the run is done; it is still said
        say("complete; a diagnostic did not finish: %s" % ", ".join(summary["index"]["diagnostics_unfinished"]))
    if summary["extension"]["unfinished"]:  # nor does the index need the extension
        say("complete; of the extension, without a result: %s" % ", ".join(summary["extension"]["unfinished"]))
    return 0


_LOADED = re.compile(rb"load_model: loading model '([^'\n]+)'")


def with_measured_size(output: Path, setup: Mapping[str, Any]) -> Dict[str, Any]:
    """The setup of a folder from before the file's size was recorded, with it: measured on the file that its server's log names, where that is still there with the run's
    digest. As it is otherwise, without a size."""
    model = setup["model"]
    if "size_bytes" in model or not model.get("sha256"):
        return dict(setup)
    for log in sorted(output.rglob("server.log")):
        with contextlib.suppress(OSError):
            with log.open("rb") as handle:
                named = _LOADED.search(handle.read(2 ** 20))
            path = Path(os.fsdecode(named.group(1))) if named else None
            if path and path.is_file() and sha256_of(path) == model["sha256"]:
                return {**setup, "model": {**model, "size_bytes": path.stat().st_size}}
            if path:  # every server of a run loaded the same file
                break
    return dict(setup)


def report(args: argparse.Namespace) -> int:
    output = Path(args.output).resolve()
    saved = output / "index-run.json"
    if not saved.is_file():
        raise IndexError_("there is no index run in %s" % output)
    run_record = json.loads(saved.read_text(encoding="utf-8"))
    print(text_report(write_report(output, with_measured_size(output, run_record["setup"]), run_record.get("notes", {}))))
    return 0


# Comparing models ----------------------------------------------------------------------------------------

def _points(folder: Path, component: str) -> Dict[str, List[float]]:
    """The points of every graded reply, by the group it belongs to: one question, or the steps of one SciCode problem. `folder` can be a report's file, which says
    for most benchmarks which questions passed."""
    if folder.is_file():
        saved = json.loads(folder.read_text(encoding="utf-8"))
        row = next((one for one in [*saved["components"], *(saved.get("extension") or {}).get("components", [])] if one["component"] == component), {})
        marks, names = row.get("passed_by_question"), [] if COMPONENTS[component].get("agent") else lane.load_panel(row["panel"])["item_ids"]
        if not isinstance(marks, str) or len(marks) != len(names) or set(marks) - {"0", "1"} or marks.count("1") != row.get("passed") or row.get("items_sha256") != questions_digest(names):
            raise IndexError_("%s does not say which questions of %s passed, so it cannot be paired. Name the run folder" % (folder, COMPONENTS[component]["name"]))
        return {str(name): [float(mark)] for name, mark in zip(names, marks)}
    report = json.loads((folder / "runs" / component / "report.json").read_text(encoding="utf-8"))
    if COMPONENTS[component].get("agent"):
        return {row["task"]: [float(row.get("passed") is True)] for row in report["trials"]}
    groups: Dict[str, List[float]] = {}
    for row in replies_of(report, COMPONENTS[component]):
        groups.setdefault(row["group"], []).append(row["points"])
    return {**groups, **{name: [0.0] for name in without_a_reply(report, COMPONENTS[component])}}  # nothing earned, as in the run's own score


def paired_interval(component: str, a: Mapping[str, List[float]], b: Mapping[str, List[float]], alpha: float) -> Tuple[float, float, float, str]:
    """First minus second on the same questions of one component: the difference, its interval, and where that is from.

    The intervals are the public benchmark lane's own for paired results (infergrade.paired_difference): the score
    interval for pass or fail, which keeps its width when few or no answers differ, and for SciCode's problems and
    MRCR's scores the resampling of whole groups. Where too few groups differ for resampling, the spread of the
    groups' differences with Student's t stands in, and Wilson's upper end for "none of this many" when none differs.
    """
    changes = {name: [x - y for x, y in zip(a[name], b[name])] for name in a}
    replies = sum(len(group) for group in changes.values())
    mean = math.fsum(value for group in changes.values() for value in group) / replies
    spec = COMPONENTS[component]
    if not spec.get("continuous") and not spec.get("clustered"):
        gains, losses = sum(group[0] > 0 for group in changes.values()), sum(group[0] < 0 for group in changes.values())
        low, high = paired_difference.score_interval(gains, losses, len(changes), alpha)
        return mean, low, high, "the score interval for paired pass or fail"
    try:
        low, high = paired_difference.clustered_interval(changes, alpha)
        return mean, low, high, "resampling whole %s" % ("problems" if spec.get("clustered") else "conversations")
    except paired_difference.TooFewChanges:
        _, error = mean_and_error({name: (math.fsum(group), len(group)) for name, group in changes.items()})
        if error is None or error <= 1e-12:
            # Not one group differed otherwise than the rest. That does not prove that none would: Wilson's upper end
            # for "0 of this many groups" bounds the share that might.
            reach, how = wilson(0, len(changes), normal_z(alpha))[1], "Wilson, no spread among the %d" % len(changes)
        else:
            reach, how = student_t(len(changes) - 1, alpha) * error, "Student's t over %d groups" % len(changes)
        return mean, mean - reach, mean + reach, how


def difference(first: Path, second: Path, components: List[str], alpha: float = 0.05, shared: Optional[Mapping[str, Sequence[str]]] = None) -> Dict[str, Any]:
    """First minus second on the same questions, per component and for the index, with intervals at 1 - alpha.

    Questions are paired, so what both models got right or wrong cancels out. Each question's difference is one
    draw of both models, so its interval holds the choice of questions and the run-to-run luck of both together.
    The index's difference is put together from the components' intervals as the index itself is, see `together`.
    No difference is more than 100 points, so no interval reaches further.
    `shared` names, for a component of which the two runs asked different panels, the questions that both asked: only those are paired.
    """
    parts: Dict[str, Dict[str, Any]] = {}
    for component in components:
        a, b = _points(first, component), _points(second, component)
        if shared and component in shared:
            a, b = ({name: group for name, group in side.items() if name in set(shared[component])} for side in (a, b))
        if not a or {name: len(group) for name, group in a.items()} != {name: len(group) for name, group in b.items()}:
            raise IndexError_("the two runs did not ask the same %s questions" % COMPONENTS[component]["name"])
        mean, low, high, how = paired_interval(component, a, b, alpha)
        sums = {name: (math.fsum(a[name]), math.fsum(b[name])) for name in a}
        parts[component] = {"difference": mean, "low": max(-1.0, low), "high": min(1.0, high), "interval_from": how,
                            "questions": sum(len(group) for group in a.values()), "groups": len(a),
                            "better_for_first": sum(mine > theirs for mine, theirs in sums.values()), "better_for_second": sum(mine < theirs for mine, theirs in sums.values())}
    inside: Dict[str, int] = {}
    for component in parts:
        inside[COMPONENTS[component]["category"]] = inside.get(COMPONENTS[component]["category"], 0) + 1
    value, low, high = together([(100 / len(inside) / inside[COMPONENTS[component]["category"]], part["difference"], (part["low"], part["high"]))
                                 for component, part in parts.items()])
    low, high = max(-100.0, low), min(100.0, high)
    return {"index_difference": round(value, 1), "interval": [round(low, 1), round(high, 1)], "level": 1 - alpha,
            "questions": sum(part["questions"] for part in parts.values()),
            "higher": "first" if low > 0 else "second" if high < 0 else None,
            "verdict": "first is higher" if low > 0 else "second is higher" if high < 0 else "no clear difference",
            # Everything in points, like the difference itself.
            "components": {name: {"difference": round(100 * part["difference"], 1), "interval": [round(100 * part["low"], 1), round(100 * part["high"], 1)],
                                  **{key: part[key] for key in ("interval_from", "questions", "groups", "better_for_first", "better_for_second")}}
                           for name, part in parts.items()}}


def asked_of(component: str, panel: str) -> Dict[str, Optional[str]]:
    """The questions of a panel by their id, each with the digest of the question where the panel records one."""
    if COMPONENTS[component].get("agent"):
        return {task["name"]: None for task in agent_tasks_of(component, panel)}
    pinned = lane.load_panel(panel)
    return dict(zip(map(str, pinned["item_ids"]), pinned.get("item_sha256") or [None] * len(pinned["item_ids"])))


def asked_by_both(component: str, one: str, other: str) -> List[str]:
    """The questions that two panels of one benchmark both ask: the same id, and the same question where the panels record its digest.

    The tiers' panels are mostly parts of one another, and then this is the whole smaller panel. Not always: of IFBench's 30
    and 100 questions, 16 are in both.
    """
    first, second = asked_of(component, one), asked_of(component, other)
    return [name for name, digest in first.items() if name in second and second[name] == digest]


def settings_apart(one: Mapping[str, Any], other: Mapping[str, Any]) -> Dict[str, List[str]]:
    """What else two runs of one model file were asked with that is not the same, in words, by what it is: only what both setups record."""
    def build(setup: Mapping[str, Any]) -> Optional[str]:
        ran = (setup.get("server_build") or {}).get("ran") or {}
        return "%s, sha256 %s..." % (ran.get("build") or ran.get("runtime"), str(ran["server_sha256"])[:8] + "/" + str(ran.get("beside_binary_sha256"))[:8]) if ran.get("server_sha256") else None

    def context(setup: Mapping[str, Any]) -> Optional[str]:
        held = {COMPONENTS[name]["name"]: size for name, size in (setup.get("context_tokens") or {}).items() if name in COMPONENTS and name in one["panels"] and name in other["panels"]}
        return (", ".join("%s %s" % (name, format(size, ",")) for name, size in held.items()) if len(set(held.values())) > 1 else format(next(iter(held.values())), ",")) if held and all(held.values()) else None

    def cache(setup: Mapping[str, Any]) -> Optional[str]:
        if "kv_cache_by_benchmark" not in setup:
            return None
        whole, unknown = batches.cache_of_a_run(setup["kv_cache_by_benchmark"])
        return batches._cache_words(whole) + (", not recorded for %s" % ", ".join(COMPONENTS[name]["name"] for name in unknown if name in COMPONENTS) if unknown else "")
    found = {what: [read(one), read(other)] for what, read in (("context in tokens", context), ("KV cache", cache), ("server build", build), ("seed", lambda setup: str(setup["seed"])))}
    if "server build" not in batches.run_wide_apart(*map(batches.recorded_setup, (one, other))):  # one build has other files on another kind of machine
        del found["server build"]
    return {what: [str(value) for value in pair] for what, pair in found.items() if None not in pair and pair[0] != pair[1]}


def note_words(note: Mapping[str, Any]) -> str:
    """One thing in which two runs of a comparison differ beyond their model, and what the comparison did about it, as a sentence."""
    runs, name, values = "%s and %s" % tuple(note["runs"]), note["name"], note["values"]
    if note["what"] == "panel" and note["done"] == "left_out":
        return "%s is left out of the differences: %s asked panels that share no question (%s and %s)" % (name, runs, *values)
    if note["what"] == "panel":
        return "%s asked other panels of %s (%s and %s): their difference rests on the %d %ss that both asked" % (
            runs, name, *values, note["shared_questions"], unit_of(note["component"]))
    if note["what"] == "at_once":
        return "%s asked other numbers of questions at once (%s; %s). That leaves nothing out" % (runs, *map(batches.at_once_words, values))
    if note["what"] == "server_build":
        return "%s were made with other llama-servers (%s; %s). That can change a reply, and leaves nothing out" % (runs, *values)
    if note["what"] == "reasoning_history" and note["done"] == "noted":
        return "In %s, %s differ in whether the model got its own earlier reasoning back (%s; %s). That can change a score, and leaves nothing out" % (
            name, runs, *(batches.HISTORY_WORDS[value] for value in values))
    if note["what"] == "reasoning" and note["done"] == "noted":
        said, sampler = "%s were asked with other reasoning (%s; %s) on %s" % (runs, *map(level_words, values), name), note["sampler"]
        if sampler:
            return "%s, and with another sampler: %s. The difference is that of the two ways of asking and of the two samplers together, and nothing here tells them apart" % (said, evidence.apart_in_words(sampler))
        return "%s. %s. The difference is also that of the two ways of asking, and that leaves nothing out" % (said, "Whether their sampler is the same is not recorded" if sampler is None else "Their sampler is the same")
    if note["what"] == "sampler":
        return "%s asked one model file with another sampler: %s. The difference is also that of the two samplers" % (runs, evidence.apart_in_words(note["sampler"]))
    if note["what"] == "settings":
        return "%s asked one model file with other settings: %s" % (runs, "; ".join("%s (%s; %s)" % (what, *pair) for what, pair in note["differs_in"].items()))
    if note["what"] == "sampling_place":
        return "%s sampled in other places (%s; %s). With these samplers both count as the processor, and that leaves nothing out" % (runs, *map(batches.by_benchmark, values))
    if note["what"] == "sampling":
        what = ("their replies sampled in ways that are not known to be alike (%s; %s)" if None in note["counts_as"] else
                "their replies sampled in other ways (%s; %s), which can change a score") % tuple(note["shown"])
    elif note["what"] == "reasoning_history":
        what = "one model file asked in two ways (its own earlier reasoning %s, and %s), which is another measurement" % tuple(batches.HISTORY_WORDS[value] for value in values)
    elif note["what"] == "scoring_version":
        what = "other scoring versions (%s and %s)" % tuple("unknown" if value is None else str(value)[:16] for value in values)
    elif note["what"] == "sandbox":
        what = "the model's programs tested in other sandboxes (%s and %s), which is another Python and another clock for the tests' time limit" % tuple(
            SANDBOXES.get(kind, kind or "one that is not recorded") for kind in values)
    elif note["what"] == "reply_limit":
        what = ("reply limits that are not all recorded (%s; %s), so they are not known to be the same" if None in values else
                "other reply limits (%s; %s tokens), which is another measurement") % tuple(map(batches.limits_words, values))
    elif note["what"] == "one_queue":
        what = "it asked in other ways (%s; %s), which are not yet known to give the same scores" % tuple("in one queue with other benchmarks" if value else "by itself" for value in values)
    elif note["what"] == "reasoning":
        what = "reasoning that is not known to be the same (%s; %s)" % tuple(map(level_words, values))
    elif note["what"] == file_settings.FIELD:
        what = "settings that are not from one kind of source: one was asked under %s and the other under %s, and only the one of them asks with settings that are not the maker's" % tuple(map(migrate.short, values))
    elif note["what"] == "terminal_bench_turns":
        what = "another most number of turns (%s and %s), which is another measurement" % tuple("the default" if value is None else value for value in values)
    else:
        what = "other customer models (%s and %s, which differ in %s), which is another benchmark" % (*values, ", ".join(note.get("differs_in") or ["nothing that is recorded"]))
    return "%s %s left out of the differences: %s had %s" % (name, "are" if ", " in name else "is", runs, what)


def notes_in_lines(notes: Sequence[Mapping[str, Any]], names: Sequence[str], made: Mapping[str, Mapping[int, Mapping[str, str]]]) -> List[str]:
    """What the runs of a comparison differ in, one line for each cause. With two runs that is each note's own sentence. With more, a
    sentence for each pair would say one thing many times, so a cause is said once, with the runs that each value holds for.

    `names` are the runs, and `made` has for `at_once`, `reasoning_history`, `sampling_place` and `server_build` what each run did, by benchmark."""
    def who(held: Mapping[int, str]) -> str:
        """"32,768: a, b; 65,536: c", in the order of the runs."""
        return "; ".join("%s: %s" % (value, ", ".join(names[at] for at in sorted(held) if held[at] == value)) for value in dict.fromkeys(held[at] for at in sorted(held)))

    lines: List[str] = []
    for what, done in dict.fromkeys((note["what"], note["done"]) for note in notes):
        same = [note for note in notes if (note["what"], note["done"]) == (what, done)]
        if len({note["at"] for note in same}) == 1 or what in ("customer", "terminal_bench_turns", "sampler", "settings") or (what, done) == ("reasoning", "noted"):
            lines += dict.fromkeys(note["words"] for note in same)
            continue
        if done == "noted":
            told = who({at: batches.by_benchmark(found) for at, found in made[what].items() if found})
            lines.append({"at_once": "The runs asked other numbers of questions at once (%s). That leaves nothing out",
                          "reasoning_history": "In tau2 retail, the runs differ in whether the model got its own earlier reasoning back (%s). That can change a score, and leaves nothing out",
                          "server_build": "The runs were made with other llama-servers (%s). That can change a reply, and leaves nothing out",
                          "sampling_place": "The runs sampled in other places (%s). With these samplers both count as the processor, and that leaves nothing out"}[what] % told)
            continue
        values: Dict[str, Dict[int, str]] = {}  # for each benchmark, what each run that a note names had
        for note in same:
            values.setdefault(note["name"], {}).update(zip(note["at"], note["shown"]))
        alike: Dict[str, List[str]] = {}
        for name, held in values.items():
            alike.setdefault(who(held), []).append(name)
        for told, benchmarks in alike.items():
            if done == "compared_on_shared_questions":
                lines.append("%s: the runs asked other panels (%s). Each difference between two of them rests on the questions that both asked" % (", ".join(benchmarks), told))
            else:
                lines.append("%s: not compared between runs %s (%s)" % (", ".join(benchmarks), {
                    "reply_limit": "with other reply limits, which is another measurement", "scoring_version": "with other scoring versions",
                    "reasoning_history": "of one model file asked with and without its own earlier reasoning, which is another measurement",
                    "sandbox": "that tested the model's programs in other sandboxes", "panel": "whose panels share no question",
                    "one_queue": "of which one asked it in a queue with other benchmarks and one by itself",
                    "reasoning": "whose reasoning is not known to be the same", file_settings.FIELD: "of which some were asked with their maker's settings and some, under another version of the index, were not",
                    "sampling": "whose replies were sampled in other ways, or in ways that are not known to be alike"}[what], told))
    return lines


def read_run(folder: Path) -> Dict[str, Any]:
    """A run folder's report, built again from its saved runs as `report` would build it now. Nothing is written.

    The report file in the folder is not read: it says what the version that wrote it counted, and an index that
    counted other components is another number. A folder that this version cannot read is refused, with the reason.
    `folder` can be such a report's file by itself. It is then taken as it is, where it is of this index and in this version's format.
    """
    if folder.is_file():
        try:
            found = json.loads(folder.read_text(encoding="utf-8"))
            if found["version"] != VERSION or found["index"]["index"] != INDEX:
                raise IndexError_("%s is a report in another format or of another index (%s, %s). Name the run folder" % (folder, found["version"], found["index"]["index"]))
            return found
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise IndexError_("%s is not a report of a capability index run: %s" % (folder, error)) from None
    saved = folder / "index-run.json"
    if not saved.is_file():
        raise IndexError_("there is no index run in %s" % folder)
    try:
        record = json.loads(saved.read_text(encoding="utf-8"))
        setup = record["setup"]
        for key in ("tier", "panels", "seed", "slots"):
            setup[key]
        setup["model"]["label"], setup["machine"]["gpus"]
        setup.setdefault("reply_limits", {})
        return build_report(folder, setup, record.get("notes", {}))
    except KeyError as error:
        why = "its saved run has no %s" % error
    except (TypeError, ValueError, AttributeError, OSError, lane.HarnessError) as error:
        why = str(error) or type(error).__name__
    raise IndexError_("%s cannot be read by this version of the command: %s. Another version made it; ask that model again in a new folder" % (folder, why))


def saved_report_digest(folder: Path) -> Optional[str]:
    try:
        return lane._digest(json.loads((folder if folder.is_file() else folder / "index-report.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def compare(args: argparse.Namespace) -> int:
    folders = [Path(name).resolve() for name in args.runs]
    summaries = [read_run(folder) for folder in folders]
    # Every run against every other, so that the order in which they are named decides nothing. Only another mode is refused: there
    # no question was asked in the same way. Whatever else two runs differ in is noted, as data and as a sentence, with what was
    # done about it: a component is left out of the differences, or compared on the questions that both asked, or compared as it is.
    notes: List[Dict[str, Any]] = []
    between: Dict[Tuple[int, int], Dict[str, List[str]]] = {}  # for a pair of runs, the questions both asked of each component whose panels differ
    labels = run_names(folders, summaries)  # one name for each run, in every line, note and table below
    for (a, (one, mine)), (b, (other, theirs)) in itertools.combinations(enumerate((summary["setup"], summary["components"]) for summary in summaries), 2):
        both = (labels[a], labels[b])
        if one.get("protocol") != other.get("protocol"):
            raise IndexError_("%s and %s differ in their mode (%s and %s), so their scores cannot be set side by side." % (*both, one.get("protocol"), other.get("protocol")))
        same_file = split_model.identity_of(one["model"]) is not None and split_model.identity_of(one["model"]) == split_model.identity_of(other["model"])
        sampler = evidence.sampler_apart(one, other)
        numbers: Tuple[Dict[str, List[int]], Dict[str, List[int]]] = ({}, {})  # how many each run asked at once, by benchmark
        sampled: Tuple[Dict[str, str], Dict[str, str]] = ({}, {})  # and where each sampled, for benchmarks that count as sampled alike in two places
        for name in [name for name in COMPONENTS if name in one["panels"] and name in other["panels"] and not COMPONENTS[name].get("extension")]:
            spec, about = COMPONENTS[name], {"component": name, "name": COMPONENTS[name]["name"], "runs": list(both), "at": (a, b)}
            under = [(batches.asked_by(side) or {}).get("index") for side in (one, other)]
            if (definition.V021 in under) and under[0] != under[1]:  # the same questions, and never the same thing: see the definition's own `never_a_reference`
                notes.append({**about, "what": file_settings.FIELD, "values": [str(name_) for name_ in under], "done": "left_out", "shown": [migrate.short(str(name_)) for name_ in under]})
            # What each run was asked with: its row says it once it has asked, and until then its setup says what it would ask with.
            planned = [batches.planned_limits(side, name) for side in (one, other)]
            asked = [next((row.get("reply_limits_asked") for row in rows if row["component"] == name), None) for rows in (mine, theirs)]
            # Matched by every limit, in order: a run that drew again only what ran out at an earlier one is another measurement than one that asked once.
            # A run that has not asked yet may still do either, so until then only the last limit is held against the other's.
            lasts = [batches.limits_count_as(next((row for row in rows if row["component"] == name), None), steps) for rows, steps in zip((mine, theirs), planned)]
            # A run that asked again what ran out, and does not say with which limits, is matched with nothing, not even another like it.
            # A scored row always has its list, so one without it lost it, whether or not its ceiling is still recorded.
            unknown = [any(row["component"] == name and ((row.get("score") is not None and not row.get("reply_limits_asked")) or (
                row.get("reply_ceiling") and (row.get("reply_limits_asked") or [None])[-1] != row["reply_ceiling"])) for row in rows) for rows in (mine, theirs)]
            if any(unknown) or lasts[0] != lasts[1] or (all(asked) and asked[0] != asked[1]):
                limits = [None if lost else found or steps for lost, found, steps in zip(unknown, asked, planned)]
                notes.append({**about, "what": "reply_limit", "values": limits, "done": "left_out", "shown": list(map(batches.limits_words, limits))})
            if spec.get("agent") and one.get("terminal_bench_turns") != other.get("terminal_bench_turns"):
                notes.append({**about, "what": "terminal_bench_turns", "values": [one.get("terminal_bench_turns"), other.get("terminal_bench_turns")], "done": "left_out"})
            if spec.get("needs_customer") and one.get("customer") != other.get("customer"):  # another customer is another benchmark
                notes.append({**about, "what": "customer", "values": [(side.get("customer") or {}).get("label") for side in (one, other)], "done": "left_out",
                              "differs_in": sorted(key for key in {*(one.get("customer") or {}), *(other.get("customer") or {})}
                                                   if (one.get("customer") or {}).get(key) != (other.get("customer") or {}).get(key))})
            if one["panels"][name] != other["panels"][name]:
                same = asked_by_both(name, one["panels"][name], other["panels"][name])
                between.setdefault((a, b), {})[name] = same
                notes.append({**about, "what": "panel", "values": [one["panels"][name], other["panels"][name]], "shared_questions": len(same), "shown": [one["panels"][name], other["panels"][name]],
                              "done": "compared_on_shared_questions" if same else "left_out"})
            # Where the replies were sampled, how they were graded and where programs were tested, of two rows that have a score. As in a pool,
            # what is not known to be the same is not the same.
            pair = [next((row for row in rows if row["component"] == name and row["score"] is not None), None) for rows in (mine, theirs)]
            if None in pair:
                continue
            places = [(row.get("sampling") or {}).get("ran_on") for row in pair]
            if not batches.sampled_alike(*pair):
                notes.append({**about, "what": "sampling", "values": places, "done": "left_out", "counts_as": [(row.get("sampling") or {}).get("counts_as") for row in pair],
                              "shown": list(map(batches.place_words, pair))})
            elif places[0] != places[1]:
                for held, place in zip(sampled, places):
                    held[COMPONENTS[name]["name"]] = place
            if not batches.queued_alike(*pair, (one, other)):
                ways = ["in one queue with other benchmarks" if row.get(queue.FIELD) else "by itself" for row in pair]
                notes.append({**about, "what": "one_queue", "values": [bool(row.get(queue.FIELD)) for row in pair], "done": "left_out", "shown": ways})
            levels = [level_of(side) for side in (one, other)]
            if levels[0] != levels[1]:
                # Two models have the levels that their makers gave them. One file at two levels is a comparison of the levels, and is said to be one. Where one run does not
                # record its level, nothing tells what such a difference would be of.
                if same_file or None in levels or OFF in levels:
                    notes.append({**about, "what": "reasoning", "values": levels, "done": "left_out" if same_file and None in levels else "noted", "shown": list(map(level_words, levels)), "sampler": sampler})
            graded = [row.get("lane_sha256") if row.get("scoring_version") is None else row["scoring_version"] for row in pair]
            if graded[0] != graded[1]:
                notes.append({**about, "what": "scoring_version", "values": graded, "done": "left_out", "shown": ["unknown" if value is None else str(value)[:16] for value in graded]})
            # Whether the model got its earlier reasoning back depends on the version of Runner that asked it. For one model file that is
            # another measurement. The harness's own default counts as what it comes to.
            sent = [batches.history_sent(row.get("reasoning_history") or {}) for row in pair]
            if name == "tau2_retail" and sent[0] != sent[1]:
                files = [split_model.identity_of(side["model"]) for side in (one, other)]
                notes.append({**about, "what": "reasoning_history", "values": sent, "done": "left_out" if files[0] == files[1] else "noted", "shown": [batches.HISTORY_WORDS[value] for value in sent]})
            kinds = [row.get("sandbox") for row in pair]
            if spec.get("model_code") and (None in kinds or kinds[0] != kinds[1]):  # another sandbox is another Python and another clock
                notes.append({**about, "what": "sandbox", "values": kinds, "programs_out_of_time": [(row.get("programs") or {}).get("programs_out_of_time") for row in pair], "done": "left_out",
                              "shown": [SANDBOXES.get(kind, kind or "one that is not recorded") for kind in kinds]})
            for held, row in zip(numbers, pair):
                held[COMPONENTS[name]["name"]] = batches.at_once_of(row)
        if numbers[0] != numbers[1]:  # no part of what has to be the same, and always said
            apart = [name for name in numbers[0] if numbers[0][name] != numbers[1][name]]
            notes.append({"component": None, "name": None, "runs": list(both), "at": (a, b), "what": "at_once", "values": [{name: held[name] for name in apart} for held in numbers], "done": "noted"})
        made_with = [str(side.get("runtime")) for side in (one, other)]
        if batches.build_of(made_with[0]) != batches.build_of(made_with[1]):
            notes.append({"component": None, "name": None, "runs": list(both), "at": (a, b), "what": "server_build", "values": made_with, "done": "noted"})
        if sampled[0]:
            notes.append({"component": None, "name": None, "runs": list(both), "at": (a, b), "what": "sampling_place", "values": list(sampled), "done": "noted"})
        about_both = {"component": None, "name": None, "runs": list(both), "at": (a, b), "done": "noted"}
        if same_file and sampler and not any(note["what"] == "reasoning" and note["at"] == (a, b) and note["done"] == "noted" for note in notes):  # two models have the samplers that their makers gave them
            notes.append({**about_both, "what": "sampler", "sampler": sampler, "values": [{key: pair[side] for key, pair in sampler.items()} for side in (0, 1)]})
        others = settings_apart(one, other) if same_file else {}
        if any(note["what"] == "server_build" and note["at"] == (a, b) for note in notes):  # it is said already
            others.pop("server build", None)
        if others:
            notes.append({**about_both, "what": "settings", "differs_in": others, "values": [{key: pair[side] for key, pair in others.items()} for side in (0, 1)]})
    for note in notes:  # one line for all benchmarks of which the same is to be said
        alike = [other["name"] for other in notes if all(other[key] == note[key] for key in ("what", "runs", "values", "done"))] if note["what"] in ("sampling", "scoring_version", "reply_limit", "one_queue", "reasoning", file_settings.FIELD) else [note["name"]]
        note["words"] = note_words({**note, "name": ", ".join(alike) if note["name"] else None})
    scored = [{row["name"]: row for row in summary["components"] if row["score"] is not None and not COMPONENTS[row["component"]].get("extension")} for summary in summaries]
    apart = {(note["at"], note["component"]) for note in notes if note["done"] == "left_out"}  # the pairs of runs that do not match on a benchmark
    # Which questions a pair shares is said only where the pair is compared on them.
    on_shared = {note["component"] for note in notes if note["done"] == "compared_on_shared_questions" and (note["at"], note["component"]) not in apart}
    lines = notes_in_lines([note for note in notes if note["done"] != "compared_on_shared_questions" or (note["at"], note["component"]) not in apart], labels, {
        "at_once": {at: {"": "%d" % min(numbers) if len(set(numbers)) == 1 else "%d to %d" % (min(numbers), max(numbers))}
                    for at, numbers in enumerate([number for row in rows.values() for number in batches.at_once_of(row)] for rows in scored) if numbers},
        "reasoning_history": {at: {name: batches.HISTORY_WORDS[batches.history_sent(row["reasoning_history"])] for name, row in rows.items() if row["component"] == "tau2_retail"} for at, rows in enumerate(scored)},
        "server_build": {at: {"": str(summary["setup"].get("runtime"))} for at, summary in enumerate(summaries)},
        "sampling_place": {at: {name: str((row.get("sampling") or {}).get("ran_on")) for name, row in rows.items()} for at, rows in enumerate(scored)}})
    for note in notes:
        note.pop("at")  # these two only for the lines
        note.pop("shown", None)
    left_out = [name for name in COMPONENTS if any(note["component"] == name and note["done"] == "left_out" for note in notes)]
    components = [name for name in COMPONENTS if any(name in summary["setup"]["panels"] for summary in summaries) and not COMPONENTS[name].get("extension")]

    def part(summary: Mapping[str, Any], name: str) -> Dict[str, Any]:
        found = [one for one in summary["components"] if one["component"] == name]
        panel = next(one["setup"]["panels"][name] for one in summaries if name in one["setup"]["panels"])
        # A run without this component still has its place: the category keeps the spokes of a chart in the index's order.
        return found[0] if found else {"component": name, "name": COMPONENTS[name]["name"], "category": COMPONENTS[name]["category"], "panel": panel,
                                       "diagnostic": bool(COMPONENTS[name].get("diagnostic")), "score": None, "counted": False, "state": "not_run",
                                       "questions": 0, "floor": COMPONENTS[name]["floor"] if COMPONENTS[name].get("agent") else floor_of(name, panel)}

    for summary in summaries:
        summary["components"] = [part(summary, name) for name in components]
    rows = [{name: part(summary, name) for name in components} for summary in summaries]
    # Each pair is compared on what both of its runs count and match on. `usable` is what every pair is compared on.
    matched = {(a, b): [name for name in components if rows[a][name]["counted"] and rows[b][name]["counted"] and ((a, b), name) not in apart]
               for a, b in itertools.combinations(range(len(folders)), 2)}
    usable = [name for name in components if all(name in found for found in matched.values())]
    compared = [name for name in components if any(name in found for found in matched.values())]
    alone = [(a, b) for (a, b), found in matched.items() if not found]
    # Where the runs only differ in what they count, each run's index is taken again over what all of them count, so that the column compares like
    # with like. Where a benchmark does not match for some pair, or the pairs are compared on other benchmarks, no such set holds for all: then
    # the column is each run's own index, which describes that run.
    own = bool(left_out) or any(found != usable for found in matched.values()) or not usable
    unlike = not own and any(set(summary["index"]["components_counted"]) != set(usable) for summary in summaries)
    if unlike:
        for summary in summaries:
            summary["index"] = {**index_of([one for one in summary["components"] if one["component"] in usable]), "shared_only": True}
    # What stands with the indexes, and which pairs have no difference at all.
    about_index = [] if not own else [*([NOT_MATCHED if left_out else NO_SHARED] if not compared else []), OWN_INDEX]
    if alone and compared:
        about_index.append("No benchmark matches between %s, so they have no difference below" % "; ".join("%s and %s" % (labels[a], labels[b]) for a, b in alone))
    for summary in summaries:  # an index that lacks a category or a counted component is an estimate, whichever way it was formed
        summary["index"]["estimated"] = summary["index"]["value"] is not None and bool(
            summary["index"].get("estimated") or summary["index"]["categories_measured"] < len(CATEGORIES)
            or set(expected()) - set(summary["index"]["components_counted"]))
    tiers = sorted({str(summary["setup"]["tier"]) for summary in summaries}, key=lambda tier: list(TIERS).index(tier) if tier in TIERS else len(TIERS))
    read = sorted({tier_as_asked(summary) for summary in summaries}) if of_a_draft(summaries) else [tier_shown(tier) for tier in tiers]
    print("Capability index, tier%s %s. Scores in percent with 95%% intervals over the choice of questions.\n" % ("" if len(read) == 1 else "s", " and ".join(read)))
    wide = max([30] + [len(name) for name, summary in zip(labels, summaries) if name != summary["setup"]["model"]["label"]])  # what tells two runs apart is never cut off
    print("%-*s %s%s" % (wide, "model", "%-22s " % "index", "  ".join("%-22s" % COMPONENTS[name]["name"] for name in components)))
    daggers = False
    # A run is verified here when every score that the comparison uses of it is: the ones that some pair of it is compared on.
    uses = [[name for name in components if any(name in found for pair, found in matched.items() if at in pair)] for at in range(len(folders))]
    unsure = [[{"component": one["component"], "name": one["name"], **why} for one in (part(summary, name) for name in used) for why in one.get("not_verified") or
               ([] if one.get("verified") else [{"reason": "unknown", "words": "its report does not say that it is verified"}])] for summary, used in zip(summaries, uses)]
    order = range(len(summaries)) if own else sorted(range(len(summaries)), key=lambda at: -(summaries[at]["index"]["value"] or -1))  # indexes that are not compared are not ranked
    for name_of_run, summary in ((labels[at], summaries[at]) for at in order):
        index = summary["index"]
        cells = []
        for name in components:
            one = part(summary, name)
            daggers = daggers or (one["score"] is not None and not one["counted"])
            cells.append("%-22s" % ("%5.1f (%4.1f to %4.1f)%s" % (100 * one["score"], 100 * one["interval"][0], 100 * one["interval"][1], "" if one["counted"] else " †")
                                    if one["score"] is not None else "no score" if name in summary["setup"]["panels"] else "not asked"))
        shown = "%5.1f%s (%4.1f to %4.1f)%s" % (index["value"], "*" if index.get("estimated") else "", index["interval"][0], index["interval"][1],
                                                "" if index.get("complete") else " PARTIAL") if index["value"] is not None else "none"
        print("%-*s %s%s" % (wide, name_of_run[:wide], "%-22s " % shown, "  ".join(cells)))
    if daggers:
        print("\n† shown, and not counted in that model's index.")
    # Runs that are not verified are compared as any others, and it is said once, here.
    verified_note = None if not compared else capability_index_html.ALL_VERIFIED if not any(unsure) else "Not verified, and compared all the same: %s" % ". ".join(
        "%s: %s" % (name, not_verified_words(found)) for name, found in zip(labels, unsure) if found)
    # Every run's own scores as the table shows them, diagnostics too: such a number may be no measure of the model it stands beside.
    hollow = [[{"component": name, "name": row["name"], **row["empty_replies"]} for name, row in found.items() if row["score"] is not None and (row.get("empty_replies") or {}).get("many")]
              for found in rows]
    marks = ["%s: %s" % (name, empty_words(["%s %s" % (one["name"], empty_count(one)) for one in found])) for name, found in zip(labels, hollow) if found]
    if marks:
        print("\n" + "\n".join("%s." % line for line in marks))
    if verified_note:
        print("\n%s" % verified_note)
    if about_index:
        print("\n" + "\n".join("%s." % line for line in about_index))
    elif unlike:
        print("\nThese runs do not count the same components. The index column is each run's index over the ones that all of them count: %s" % ", ".join(usable))
    elif len(usable) < len(components):
        print("\nDifferences below use only the components that every run counts: %s" % ", ".join(usable))
    if any(summary["index"].get("estimated") for summary in summaries):
        print("\n* %s" % capability_index_html.ESTIMATED)
    # What the runs differ in beyond their model, each with what was done about it. Where two runs asked other panels, the table above
    # is no pair of numbers that a difference below lies between, and that is said before any difference is.
    said = lines
    under: Dict[str, List[str]] = {}
    for name, summary in zip(labels, summaries):
        under.setdefault(asked_under_words(summary["asked_under"]) or "", []).append(name)
    said += ["%s: %s" % (", ".join(names), words if len(names) == 1 else words.replace("This run was", "These runs were").replace("This run does not record which definition it was", "These runs do not record which definition they were")
                         .replace("It is read", "They are read").replace("and is read", "and are read").replace("It is no run", "They are no runs")) for words, names in under.items() if words]
    if on_shared & set(compared):
        said.append(SHARED_ONLY)
    if said:
        print("\n" + "\n".join("%s." % line for line in said))
    # What a run's scores count as not right without a grade that says so is counted so in the differences too.
    beside = [[{"component": name, "name": COMPONENTS[name]["name"], **caveat} for name in used for caveat in part(summary, name).get("caveats") or []] for summary, used in zip(summaries, uses)]
    # A standing limit of a benchmark is the same for every run, so it is said once and not once for each model.
    told = list(dict.fromkeys(("%s: %s" % (caveat["name"], caveat["words"])) if caveat["caveat"] == NOT_PROTECTED else
                              "%s, %s: %s" % (run, caveat["name"], caveat["words"]) for run, found in zip(labels, beside) for caveat in found if caveat["caveat"] != MANY_EMPTY))
    if told:
        print("\n" + "\n".join("%s." % line for line in told))
    # Each pair is a test of its own, and among many tests some come out "higher" by luck alone: with six equally good
    # models about one comparison in three showed at least one. So each interval is widened for the number of pairs.
    # Only pairs that are compared are tests. Which those are follows from how the runs were made, never from their scores.
    pairs = len(matched) - len(alone)
    alpha = FAMILY_ALPHA / max(1, pairs)
    widened = None if pairs < 2 else "%d pairs are tested, so each difference's interval is widened to %s%%, for all %d to hold together at 95%%" % (
        pairs, ("%.2f" % (100 * (1 - alpha))).rstrip("0").rstrip("."), pairs)
    if pairs:
        print("\nDifferences on the same questions (first minus second)%s:" % (", with 95% intervals" if pairs == 1 else ". " + widened))
    result = []
    sides = [pair for pair in matched if matched[pair]]
    for a, b in sides:
        used = matched[a, b]
        fewer = {name: same for name, same in between.get((a, b), {}).items() if name in used}
        found = difference(folders[a], folders[b], used, alpha, fewer)
        pair = {"first": labels[a], "second": labels[b], **found, "pairs_tested": pairs}
        # Of which components this pair's difference is over fewer questions than either run asked, and how many those are.
        pair["shared_questions"] = {name: found["components"][name]["groups"] for name in fewer}
        for name in used:  # where each side's programs were tested, and how many the tests' time limit stopped there
            if COMPONENTS[name].get("model_code"):
                found["components"][name]["sandbox"] = {side: rows[at][name].get("sandbox") for side, at in (("first", a), ("second", b))}
                found["components"][name]["programs_out_of_time"] = {side: (rows[at][name].get("programs") or {}).get("programs_out_of_time") for side, at in (("first", a), ("second", b))}
        pair["sentence"] = "%s is higher" % pair[found["higher"]] if found["higher"] else "no clear difference"
        if found["questions"] < FEW_SHARED:
            pair["caution"] = "this pair rests on %d shared questions. With so few, a handful of answers decides it" % found["questions"]
        # For a program: whether both sides are verified, and what is not. The difference is the same either way.
        doubts = {side: ["%s: %s" % (why["name"], why["words"]) for why in unsure[at] if why["component"] in used] for side, at in (("first", a), ("second", b))}
        pair["verified"] = {"first": not doubts["first"], "second": not doubts["second"], "both": not doubts["first"] and not doubts["second"]}
        pair["not_verified"] = doubts
        pair["caveats"] = {side: [caveat for caveat in beside[at] if caveat["component"] in used] for side, at in (("first", a), ("second", b))}
        pair["report_sha256"] = {"first": saved_report_digest(folders[a]), "second": saved_report_digest(folders[b])}
        result.append(pair)
        print("  %s  vs  %s:  index %+.1f (%+.1f to %+.1f)%s  ->  %s%s" % (
            pair["first"], pair["second"], found["index_difference"], found["interval"][0], found["interval"][1],
            " on the questions both asked" if fewer else "", pair["sentence"], "   (%s)" % pair["caution"] if pair.get("caution") else ""))
        for name, part in found["components"].items():
            unit = unit_of(name) + "s"
            print("      %-16s %+5.1f (%+.1f to %+.1f)   better for the first on %d, for the second on %d, of %d %s%s" % (
                COMPONENTS[name]["name"], part["difference"], part["interval"][0], part["interval"][1], part["better_for_first"], part["better_for_second"],
                part["groups"], unit, " that both asked" if name in fewer else ""))
    beyond = extension_differences(folders, summaries, labels, FAMILY_ALPHA / max(1, len(folders) * (len(folders) - 1) // 2))
    if beyond["lines"]:
        print("\nThe extension, apart from the index and never part of its difference:")
        print("\n".join("  " + line for line in beyond["lines"]))
    print("\nEach interval treats a question as one draw for each model, so it covers the choice of questions and the luck of these runs together.")
    if args.json:
        # Which report each run is, by the digest of its index-report.json as it lies in the folder: the one that a worker sends with a report, made
        # in the same way. None where the folder has none. The scores compared here are read from the run itself, whatever that file says.
        described = [{"run": folder.name, "name": labels[at], "label": summary["setup"]["model"]["label"], **split_model.digest_field(summary["setup"]["model"], "model_"), "report_sha256": saved_report_digest(folder),
                      "asked_under": summary["asked_under"], "many_empty_replies": hollow[at],
                      "index": {key: summary["index"].get(key) for key in ("value", "interval", "estimated", "components_counted")},  # as in the table, see `index_column`
                      "scores": {name: {key: row.get(key) for key in ("score", "interval", "questions", "counted", "reply_limits_asked", "reply_limits_count_as")}
                                 for name, row in rows[at].items() if row["score"] is not None}} for at, (folder, summary) in enumerate(zip(folders, summaries))]
        write_json_atomic(args.json, {"version": VERSION, "experimental": True, "runs": described, "tier": tiers[0] if len(tiers) == 1 else None, "tiers": tiers,
                                      "components_used": usable, "components_left_out": left_out, "index_column": "each_runs_own" if own else "over_components_used",
                                      "notes": notes, "pairs_tested": pairs, "pairs_not_compared": [{"first": labels[a], "second": labels[b]} for a, b in alone],
                                      "level_of_each_interval": 1 - alpha, "all_hold_together_at": 1 - FAMILY_ALPHA,
                                      "all_verified": not any(unsure) if compared else None, "pairs": result, "extension": {"results": beyond["results"], "pairs": beyond["pairs"]}})
    if args.html:
        Path(args.html).write_text(capability_index_html.comparison_page(" and ".join(read), summaries, result, compared, widened, ". ".join(about_index), verified_note, said, told, beyond["lines"], sides, marks, labels), encoding="utf-8")
        print("\n%s" % Path(args.html).resolve())
    return 0


def extension_differences(folders: Sequence[Path], summaries: Sequence[Mapping[str, Any]], names: Sequence[str], alpha: float) -> Dict[str, Any]:
    """The extension of several runs side by side: each run's own results, and for each pair the difference on the tasks that both asked.

    Task by task, with the interval for paired pass or fail, as a counted benchmark's questions are compared. Never part of an index
    difference, and one benchmark's tasks are never set against another's. Runs that gave the agent another number of turns or another
    reply limit are not compared on that benchmark, and the line says so.
    """
    lines, results, pairs = [], [], []
    rows = [{one["component"]: one for one in (summary.get("extension") or {}).get("components") or []} for summary in summaries]
    for name, found in zip(names, rows):
        for one in found.values():
            results.append({"run": name, "component": one["component"], "name": one["name"], "panel": one["panel"], "tasks": one["tasks"], "passed": one.get("passed"),
                            "score": one["score"], "interval": one.get("interval")})
            lines.append("%s, %s: %s (%s)" % (name, one["name"], "%d of %d tasks passed, 95%% interval %.1f to %.1f%%" % (
                one["passed"], one["tasks"], 100 * one["interval"][0], 100 * one["interval"][1]) if one["score"] is not None else "no result", one["panel"]))
    for a, b in itertools.combinations(range(len(summaries)), 2):
        for component in [name for name in rows[a] if name in rows[b]]:
            mine, theirs, about = rows[a][component], rows[b][component], {"first": names[a], "second": names[b], "component": component, "name": COMPONENTS[component]["name"]}
            ours, others = summaries[a]["setup"], summaries[b]["setup"]
            same = asked_by_both(component, mine["panel"], theirs["panel"])
            why = "one of them has no result" if mine["score"] is None or theirs["score"] is None else \
                "the agent had another reply limit or another most number of turns" if (ours["reply_limits"].get(component), ours.get("terminal_bench_turns")) != (
                    others["reply_limits"].get(component), others.get("terminal_bench_turns")) else "they share no task" if not same else None
            if why:
                pairs.append({**about, "compared": False, "why": why})
                lines.append("%s vs %s, %s: not compared, %s" % (names[a], names[b], COMPONENTS[component]["name"], why))
                continue
            first, second = ({task: points for task, points in _points(folder, component).items() if task in set(same)} for folder in (folders[a], folders[b]))
            mean, low, high, how = paired_interval(component, first, second, alpha)
            gains, losses = sum(first[task][0] > second[task][0] for task in first), sum(first[task][0] < second[task][0] for task in first)
            verdict = "%s passed more" % names[a] if low > 0 else "%s passed more" % names[b] if high < 0 else "no clear difference"
            pairs.append({**about, "compared": True, "tasks": len(same), "difference": round(100 * mean, 1), "interval": [round(100 * max(-1.0, low), 1), round(100 * min(1.0, high), 1)],
                          "interval_from": how, "level": 1 - alpha, "only_first_passed": gains, "only_second_passed": losses, "verdict": verdict})
            lines.append("%s vs %s, %s on the %d tasks both asked: %+.1f points (%+.1f to %+.1f), %d passed only by the first, %d only by the second  ->  %s" % (
                names[a], names[b], COMPONENTS[component]["name"], len(same), 100 * mean, 100 * max(-1.0, low), 100 * min(1.0, high), gains, losses, verdict))
    return {"lines": lines, "results": results, "pairs": pairs}


def pool(args: argparse.Namespace) -> int:
    """Several run folders of one setup as one report (capability_index_batches). Reads the folders and writes nothing into them."""
    found = batches.pooled(list(dict.fromkeys(Path(name).resolve() for name in args.runs)), sys.modules[__name__])
    refused = batches.not_pooled(found)
    if args.json:  # with the reasons in `separated`, each benchmark with the runs that it has, and no index that could be read as a pool's
        write_json_atomic(args.json, {**found, "not_pooled": refused, "index": None} if refused else found)
    if refused:
        raise IndexError_(refused)
    print(batches.pooled_text(found), end="")
    return 0 if found["index"]["value"] is not None else 2


@contextlib.contextmanager
def orderly_stop() -> Iterator[None]:
    """SIGTERM ends the command as Ctrl-C does: with "stopped", exit code 3 and everything that was saved.

    While a panel runs, the lane takes both signals itself and stops in order. Between panels, and while this command
    fetches, prepares or waits for a busy machine, nothing took SIGTERM, so the batch's stop, or a `kill`, ended the
    process at once with no word and another exit code. Only in the main thread: Python takes signals nowhere else.
    """
    def stop(*_args: Any) -> None:
        raise KeyboardInterrupt

    mine = threading.current_thread() is threading.main_thread()
    before = signal.signal(signal.SIGTERM, stop) if mine else None
    try:
        yield
    finally:
        if mine:
            signal.signal(signal.SIGTERM, before if before is not None else signal.SIG_DFL)


class _Unsaid(str):
    """The tier of a line that has no --tier. argparse reads a default as if it had been typed, and nobody typed this one."""


def typed_by(found: Mapping[str, Any], named: bool = True) -> Callable[[str], str]:
    """--tier: the tier with the id that the line gives, by the definition that the command line was built for. Where the line did not name
    that index, a word that asked other questions while the index before it was the default is refused (`definition.ambiguous`)."""
    def tier(word: str) -> str:
        if isinstance(word, _Unsaid):
            return str(word)
        unclear = None if named else definition.ambiguous(found, word)
        if unclear:
            raise argparse.ArgumentTypeError(unclear)
        try:
            meant, note = definition.tier_by_id(found, word)
        except definition.DefinitionError as error:
            raise argparse.ArgumentTypeError(str(error)) from None
        if note:
            print(note, file=sys.stderr)
        return meant
    return tier


def named_by(found: Mapping[str, Any]) -> Callable[[str], str]:
    """--tier-name: the tier's id for the name that a person reads."""
    def tier(word: str) -> str:
        try:
            return definition.tier_by_name(found, word)
        except definition.DefinitionError as error:
            raise argparse.ArgumentTypeError(str(error)) from None
    return tier


def tier_option(parser: argparse.ArgumentParser, named: bool = False) -> None:
    """--tier takes a stored id, and --tier-name what a person reads. The second is there only where the index gives its tiers names: under
    a candidate it would say nothing that --tier does not, and a script that used it there could get another tier from a later index.
    `named`: whether the line names the index. An index that goes on from another one takes every word with care where it does not."""
    if DEFINITION.get("succeeds"):
        one_of = parser.add_mutually_exclusive_group()
        one_of.add_argument("--tier", type=typed_by(DEFINITION, named), default=_Unsaid(definition.first_tier(DEFINITION)), metavar="{%s}" % ",".join(TIERS), help="A tier by its stored id.")
        if any(one.get("name") for one in DEFINITION["tiers"].values()):
            one_of.add_argument("--tier-name", dest="tier", type=named_by(DEFINITION), default=argparse.SUPPRESS, metavar="{%s}" % ",".join(tier_shown(tier).lower() for tier in TIERS),
                                help="A tier by the name that reports show, in any case. Default: %s." % tier_shown(definition.first_tier(DEFINITION)))
    else:
        parser.add_argument("--tier", choices=sorted(TIERS), default=definition.first_tier(DEFINITION))


def add_arguments(parser: argparse.ArgumentParser, named: bool = False) -> None:
    """The commands and their options: for this module's own command line, and for `infergrade capability-index`. `named`: whether the
    line names the index that they are of."""
    commands = parser.add_subparsers(dest="index_command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", required=True, help="One of: %s. Or a GGUF file with --sampler and --sampler-source, or a model JSON file." % ", ".join(sorted(MODELS)))
        sub.add_argument("--sampler", metavar="SETTINGS", help="For a GGUF file: what its model card recommends, such as temperature=0.6,top_p=0.95,top_k=20.")
        sub.add_argument("--sampler-source", metavar="URL", help="The model card that names those settings: https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md")
        sub.add_argument("--model-source", metavar="URL", help="For a GGUF file given by its path: where it is from, https://huggingface.co/ORG/REPO/resolve/<40-digit commit>/FILE.gguf. "
                                                               "It is recorded as your statement and not checked here. For public runs, InferGrade may ask Hugging Face about the repository and revision in your report and check the file's digest and size to show its name.")
        sub.add_argument("--label", help="A short name for a GGUF file in reports. Default: from its file name.")
        if DEFINITION.get("reasoning"):
            sub.add_argument("--thinking", metavar="LEVEL", help="How the model is asked to think: highest, the default, is the highest effort that its maker documents. off turns thinking off. "
                                                                 "Or one of its levels, such as low. Runs at different levels are never pooled.")
            sub.add_argument("--thinking-levels", metavar="LEVELS", help="For a model that Runner does not list: the efforts that its maker documents, the lowest first, such as low,high. on for one that has "
                                                                         "only on and off, none for one that does not think. Without it the model is asked at its chat template's default, and the report says so.")
            sub.add_argument("--thinking-source", metavar="URL", help="The maker's page that says so: https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md")
        sub.add_argument("--index", choices=definition.offered(), help="Which index to ask. Default %s, which is the index. The others are an earlier definition and drafts, which can be asked by hand and are not taken as Hub jobs, and %s, which only a Hub job can ask." % (definition.CURRENT, definition.V021))
        sub.set_defaults(options_of=DEFINITION)  # the index that these tiers and options are of, see `command`
        tier_option(sub, named)
        if DEFINITION.get("extras"):
            sub.add_argument("--extras", metavar="LIST", help="Also ask these, beside the index and never in it: %s. NAME=SIZE where one has several sizes." % ", ".join(
                one["component"] for one in DEFINITION["extras"]["choose"]))
        sub.add_argument("--components", help="Comma-separated, to run only some: %s" % ", ".join(COMPONENTS))
        sub.add_argument("--slots", type=int, choices=range(1, 17), metavar="1-16", help="Questions asked at once. Default on NVIDIA cards: as many as their free memory holds, "
                                                                                         "at most 16. On Apple Silicon: as many as this Mac's free memory holds, "
                                                                                         "at most 16. Elsewhere 1.")
        sub.add_argument("--reply-limit", action="append", metavar="COMPONENT=TOKENS", help="One fixed reply limit for one component, in place of the definition's%s. "
                                                                                             "Another measurement." % ("" if definition.asks_once(DEFINITION, definition.first_tier(DEFINITION)) else ", which for most benchmarks escalates"))
        sub.add_argument("--batch", metavar="N", help="With " + " ".join(definition.tier_arguments(DEFINITION, definition.first_tier(DEFINITION))) + ": ask batch N of each benchmark, questions that batches 1 to N-1 did not ask. "
                                                      "Batch 1 is that tier itself. `next` takes the lowest batch that the finished runs of this setup beside this one lack, "
                                                      "and after the last one begins again at batch 1 with the next seed.")
        for component, one in DEFINITION["on_request"].items():  # each benchmark that runs only when asked for, with one panel or a choice of them
            if "panel" in one:
                sub.add_argument(one["flag"], action="store_true", help=one.get("help") or "Also run %s, %s.%s" % (
                    COMPONENTS[component]["name"], one["panel"], " Shown beside the index, never counted." if COMPONENTS[component].get("diagnostic") else ""))
            elif "panels" in one:
                sub.add_argument(one["flag"].split()[0], choices=list(one["panels"]), metavar=one["flag"].split()[1], help=one.get("help") or "Also run %s: %s." % (
                    COMPONENTS[component]["name"], ", ".join(one["panels"])))
        sub.add_argument("--terminal-bench", metavar="TASKS", help=(DEFINITION["on_request"].get("terminal_bench") or {}).get("help") or (
            "Also run Terminal-Bench 2.1: sample_12, sample_30, all, or one task's name. Takes hours. Needs Linux on x86_64 with Docker."))
        sub.add_argument("--extension", action="append", metavar="BENCHMARK:TASKS", help=(DEFINITION["on_request"].get("terminal_bench_4") or {}).get("help") or (
            "Also run agent tasks in a terminal, such as terminal-bench-2.1:sample_12. Takes hours. Needs Linux on x86_64 with Docker."))
        sub.add_argument("--output", help="Folder of this run. Default: index-runs/<model>-<tier>" if name == "run" else
                         "The folder that `run` would use. `plan` reads what the finished runs of this model beside it cost. Default: index-runs/<model>-<tier>")
        if name == "plan":
            sub.add_argument("--json", help="Also write what would be asked to this file: the index, the tier's id and name, and each benchmark's panel, questions and reply limits.")
        sub.add_argument("--files", help="Folder for the model and the server. Default: beside the run folder.%s" % ("" if name == "run" else " `plan` looks there for what need not be downloaded, and fetches nothing."))
        if name == "run":
            sub.add_argument("--cards", help="NVIDIA cards to use, as nvidia-smi numbers them, such as 0 or 0,1. Default: the model's own.")
            sub.add_argument("--seed", type=int, default=1)
            sub.add_argument("--hours", type=float, default=evidence.HOURS, help="Most hours for one component. Default 12.")
            sub.add_argument("--server-binary", help="A llama-server to use in place of the pinned one.")
            sub.add_argument("--python", metavar="PATH", help="A Python 3.11 to 3.13 to install the benchmark tools with (3.12 or 3.13 for Terminal-Bench). "
                                                              "Needed where the system's python3 is older, as on Ubuntu 22.04. Default: one found on the PATH.")
            sub.add_argument("--terminal-bench-turns", type=int, metavar="N", help="Most agent turns for one Terminal-Bench task. Default 100. "
                                                                                "Fewer is another measurement; it is for rehearsals.")
            sub.add_argument("--terminal-bench-free-disk", type=int, default=30, metavar="GB", help="Free disk that Terminal-Bench keeps for task images. Default 30.")
            sub.add_argument("--measure-again", action="store_true", help="Measure again how many questions at once are fastest on this machine, in place of the kept measurement.")
            sub.add_argument("--one-queue", action="store_true", help="Experimental. Ask the benchmarks that take several questions at once in one queue at one server, each question once "
                                                                      "with the tier's last reply limit, so that the server stays busy until the last question. %s" % (
                                                                          "It is the same setup as an ordinary run." if definition.asks_once(DEFINITION, definition.first_tier(DEFINITION)) else "Such a run is not pooled or paired with an ordinary one."))
            sub.add_argument("--unattended", action="store_true", help="For a run that nobody watches, as the worker starts it: where the memory estimate has no room for even one question at a time, "
                                                                       "or for the number that --slots names, nothing more is started, and the same command continues when there is room. Without it such a run starts with a warning.")
            sub.add_argument("--share-machine", action="store_true", help="Start although another index run is using other cards. Give each run its own --cards. "
                                                                          "Times measured this way are no timing evidence.")
    again = commands.add_parser("measure-at-once", help="Measure how fast a model's server is with several requests at once on this machine. A setup measurement: no question is asked.")
    again.add_argument("--model", required=True, help="As for `run`.")
    again.add_argument("--sampler")
    again.add_argument("--sampler-source")
    again.add_argument("--label")
    again.add_argument("--files", required=True, help="Folder with the model and the server, as for `run`.")
    again.add_argument("--server-binary")
    again.add_argument("--context", type=int, default=context_for(32768), help="Context of one question. Default: that of a question with a reply limit of 32,768 tokens.")
    again.add_argument("--ceiling", type=int, choices=range(2, 17), metavar="2-16", help="Default: what this machine's free memory holds. More than that is refused.")
    again.add_argument("--every-number", action="store_true", help="Try each number up to the ceiling, not only those that could plausibly win.")
    again.add_argument("--one-server-each", action="store_true", help="Start a server for each number, in place of one with the ceiling's places.")
    again.add_argument("--tokens", type=int, default=at_once_measured.SETTINGS["tokens"], help="Tokens that each request of a burst writes.")
    again.add_argument("--rounds", type=int, default=at_once_measured.SETTINGS["rounds"], help="Fewest rounds.")
    again.add_argument("--most-rounds", type=int)
    again.add_argument("--seconds", type=int, default=at_once_measured.SETTINGS["seconds"], help="Longest time for all of it.")
    again.add_argument("--json", help="Also write the readings to this file.")
    shown = commands.add_parser("report", help="Write the report of a run folder again, in this version's format, from its saved files. Nothing is asked again.")
    shown.add_argument("--output", required=True)
    sent = commands.add_parser("deliver", help="Send the report of a finished run to the paired Hub.")
    sent.add_argument("--output", required=True, help="Folder of the finished run.")
    sent.add_argument("--api-url", help="Defaults to the paired Hub.")
    sent.add_argument("--yes", action="store_true", help="Send it without asking: index results are public on the Hub once its public index is open.")
    both = commands.add_parser("compare", help="Set the reports of several models side by side, with paired differences.")
    both.add_argument("runs", nargs="+", metavar="RUN", help="Folders of finished index runs with the same tier and limits, or the index-report.json of such runs by themselves.")
    both.add_argument("--json", help="Also write the differences to this file.")
    both.add_argument("--html", help="Also write one page with the models side by side to this file.")
    together_ = commands.add_parser("pool", help="One report over several runs of one setup that asked different batches, each question counted once.")
    together_.add_argument("runs", nargs="+", metavar="RUN", help="Run folders of one model file and setup. The first one says what the setup is.")
    together_.add_argument("--json", help="Also write the pooled report to this file.")
    for sub in (shown, both, together_):
        sub.add_argument("--index", choices=definition.offered(), help="Which index to read the runs with. Default: the one that all of them were asked under, and for runs of several %s." % definition.CURRENT)
    told = commands.add_parser("describe", help="Print the index: its categories, the benchmarks in each, and what every tier asks.")
    told.add_argument("--index", metavar="NAME", help="Any index whose definition is here. Default %s." % definition.CURRENT)
    migrate.add_arguments(commands)


def does_not_fit(asked: int, fits: int, context: int, memory: Mapping[str, Any]) -> str:
    """Why `measure-at-once` refuses a --ceiling, in the memory rule's own figures, and what to ask for instead."""
    smaller = "make each place smaller with a --context below %s" % format(context, ",")
    return "--ceiling %d does not fit in memory now, so no server with that many places was started. With %s tokens of context each they need about %.1f GB with the model, and %.1f GB can be used. %s, or close other programs" % (
        asked, format(context, ","), *escalate.needed_and_usable(asked, memory),
        "This machine holds %d: ask for --ceiling %d, or %s" % (fits, fits, smaller) if fits > 1 else "There is no room for a second place: %s" % smaller)


def measure_at_once(args: argparse.Namespace) -> int:
    """The measurement that `run` makes by itself, by hand and always afresh. With other settings than `run`'s, `run` does not use what it kept."""
    def say(text: str) -> None:
        print(text, flush=True)

    kind, cache, keeper = accelerator(), lane.default_cache(), _files_of(args, Path())
    files = keeper.path
    model = load_model(args.model, args.sampler, args.sampler_source, args.label)
    with keeper, _fetching_into(keeper):
        found = server_files(files, kind, args.server_binary, say)
        found["model"], found["model_sha256"] = model_file(model, files, say)
    panels = TIERS[definition.first_tier(DEFINITION)]
    first = next(name for name, spec in COMPONENTS.items() if name in panels and not spec.get("one_at_a_time") and not spec.get("agent"))
    request = request_for(first, panels[first], model, found, kind, 1, 1, COMPONENTS[first]["reply"], 1.0)
    request = {**request, "server": {**request["server"], "context_tokens": args.context}}
    # Also where a number was given: one that memory does not hold would push a Mac into swap, and readings taken then say nothing.
    memory: List[Optional[Dict[str, float]]] = []
    stopped = look_at_memory(memory, request, None, say, cache, False, go=None)
    if stopped:
        raise IndexError_(stopped["problem"] or "stopped")
    most = 16
    fits, why = escalate.first_slots(most, 1, args.context, memory[0], escalate.free_gpu_mib()) if kind == "cuda" else escalate.mac_slots(most, args.context, memory[0])
    if why["because"] == escalate.NO_FIGURES:
        raise IndexError_("the free memory of this machine could not be learned, so nothing was measured: a server that takes too much would push it into swap")
    say("memory holds %d at once with %s tokens of context each" % (fits, format(args.context, ",")))
    say_what_closing_would_do(fits, why, say, [], "")
    ceiling = args.ceiling or fits
    if ceiling > fits:
        left_out = [count for count in at_once_measured.counts_to_try(ceiling, at_once_measured.EVERY if args.every_number else at_once_measured.POWERS) if count > fits]
        if not args.one_server_each or fits < 2:
            raise IndexError_(does_not_fit(ceiling, fits, args.context, why["memory"]))
        say("left out, because memory does not hold them now: %s at once" % ", ".join(map(str, left_out)))
    seen = at_once_measured.measured(request, ceiling, machine(kind), cache, say, gate=None, afresh=True, settings={
        "counts": at_once_measured.EVERY if args.every_number else at_once_measured.POWERS, "servers": at_once_measured.ONE_EACH if args.one_server_each else at_once_measured.ONE_SERVER,
        "tokens": args.tokens, "rounds": args.rounds, "most_rounds": args.most_rounds or max(args.rounds, at_once_measured.SETTINGS["most_rounds"]), "seconds": args.seconds}, most=fits)
    seen.pop(at_once_measured.AGAIN, None)
    if seen.get("tried"):
        say("tokens a second %s:" % at_once_measured.RANKS_ONLY)
    for one in seen.get("tried", []):
        say("%3d at once  %7.1f tokens a second   %s" % (one["at_once"], one["tokens_per_second"], "  ".join("%.1f" % reading for reading in one["readings"])))
    say("chosen: %d at once. %s. Numbers within %.1f%% of each other count as equal, by the spread of these readings (%.0f s)" % (seen["used"], seen["words"], 100 * seen["told_apart_from"], seen["seconds"])
        if "used" in seen else "not measured: %s" % seen["not_measured"])
    if args.json:
        write_json_atomic(args.json, {**seen, "ceiling": ceiling, "memory": why})
    return 0 if "used" in seen else 2


def deliver(args: argparse.Namespace) -> int:
    from infergrade import capability_index_deliver  # it needs the pairing and the network, which nothing else here does

    return capability_index_deliver.deliver(args, sys.modules[__name__])


def command(args: argparse.Namespace) -> int:
    try:
        if args.index_command == "describe":
            print(definition.described(definition.load(args.index) if args.index else DEFINITION))
            return 0
        if args.index_command == "migrate":
            return migrate.command(args, sys.modules[__name__])
        named = getattr(args, "index", None)
        built_for = getattr(args, "options_of", None)
        if named and built_for and built_for["index"] != named:  # --ind, or --index twice: the tier was read by another index's words
            raise IndexError_("write --index %s once and in full: the tiers and options of the line depend on it" % named)
        if not named and args.index_command in ("report", "deliver", "compare", "pool"):  # runs of one index alone are read with it
            named = definition.reader_of([Path(name) for name in ([args.output] if args.index_command in ("report", "deliver") else args.runs)])
            named = None if named == definition.LAST_CANDIDATE and INDEX != definition.CURRENT else named  # `use` chose a definition for this process
        with working_by(built_for if named and built_for else named), orderly_stop():  # what the line was read by is what it runs by
            add_extras(args)
            return {"plan": plan, "run": run, "report": report, "deliver": deliver, "compare": compare, "pool": pool, "measure-at-once": measure_at_once}[args.index_command](args)
    except (IndexError_, definition.DefinitionError, lane.HarnessError, packet.PacketError) as error:
        print("capability index: %s" % error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped. The same command continues.", file=sys.stderr)
        return 3


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    named = named_index(argv)
    with working_by(named):
        add_arguments(parser, bool(named))
    return command(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
