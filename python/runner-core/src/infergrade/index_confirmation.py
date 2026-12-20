"""Experimental: when evidence that was kept back for a capability index may be used.

The order is fixed: an owner's review of the specification, then its digest with the plan of
claims, then each opening of kept-back evidence, then the runs. This code cannot stop anyone
from starting a model. It refuses to count a run that came too early. See docs/index_components.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import index_components as index
from . import paired_difference as paired
from . import public_harness as lane
from . import public_harness_compare as pair
from .atomic_json import write_json_atomic

REGISTRY_VERSION = "infergrade.index_registry.experimental_v1"
PLAN_VERSION = "infergrade.index_plan.experimental_v1"
RECORD_VERSION = "infergrade.index_record.experimental_v1"
CLAIMS = ("no_loss_beyond_margin", "detects_difference")


# Who and what is kept back -----------------------------------------------------------------------

def check_registry(value: Any) -> Dict[str, Dict[str, Any]]:
    """Families by name. Each is either for the pilot or kept for confirmation, never both."""
    registry = lane._exact(value, "registry", {"registry_version": str, "families": list})
    families = [lane._exact(entry, "family", {"family": str, "use": str, "checkpoints": list}) for entry in registry["families"]]
    if registry["registry_version"] != REGISTRY_VERSION or any(entry["use"] not in ("pilot", "confirmation") for entry in families):
        raise index.RuleError("the registry needs version %s, and a family is for the pilot or for confirmation" % REGISTRY_VERSION)
    if len({entry["family"].casefold() for entry in families}) != len(families):
        raise index.RuleError("a family is listed twice; a pilot family cannot also serve as confirmation")
    models = [lane._exact(model, "checkpoint", {"checkpoint": str, "strong": bool}) for entry in families for model in entry["checkpoints"]]
    if len({model["checkpoint"].casefold() for model in models}) != len(models):
        raise index.RuleError("a checkpoint is listed twice")
    return {entry["family"]: entry for entry in families}


def questions_kept_back(spec: Mapping[str, Any], benchmark: str, items: Sequence[Any]) -> int:
    """How many of these questions no pilot panel has shown yet. A benchmark outside the specification counts as kept back."""
    part = next((part for part in spec["components"] if part["benchmark"] == benchmark), None)
    if part and part["all_questions_seen_in_pilot"]:
        return 0
    seen = {item for panel in (part["panels_seen_in_pilot"] if part else ()) for item in lane.load_panel(panel)["item_ids"]}
    return sum(item not in seen for item in items)


def _use(families: Mapping[str, Mapping[str, Any]], setup: Mapping[str, Any]) -> str:
    family = families.get(setup["family"])
    if not family or not any(model == {"checkpoint": setup["checkpoint"], "strong": setup["strong"]} for model in family["checkpoints"]):
        raise index.RuleError("%s is not in the registry as listed; add it there first" % setup["checkpoint"])
    return family["use"]


def check_pilot(spec: Mapping[str, Any], families: Mapping[str, Mapping[str, Any]], setups: Mapping[str, Mapping[str, Any]], runs: Sequence[index.Run]) -> None:
    """Pilot runs may shape the rules, so they must not touch anything that is kept back."""
    for setup in setups.values():
        if _use(families, setup) != "pilot":
            raise index.RuleError("%s is kept for confirmation and cannot be used in the pilot. If it has run, it is pilot evidence now: move its family in the registry and name another" % setup["checkpoint"])
    for run in runs:
        if questions_kept_back(spec, run.benchmark, run.items):
            raise index.RuleError("panel %s holds questions that are kept back" % run.panel)


# Plan and record ---------------------------------------------------------------------------------

def check_plan(value: Any, spec: Mapping[str, Any], families: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Setups, decisions and claims, all named before any confirmation run. A claim that cannot succeed is refused."""
    plan = lane._exact(value, "plan", {"plan_version": str, "setups": list, "decisions": list, "claims": list})
    if plan["plan_version"] != PLAN_VERSION or not plan["claims"]:
        raise index.RuleError("the plan needs version %s and at least one claim" % PLAN_VERSION)
    setups = index.check_setups(plan["setups"])
    decisions = index.check_decisions(plan["decisions"], setups)
    for setup in setups.values():
        if _use(families, setup) != "confirmation":
            raise index.RuleError("%s is a pilot model and cannot serve as confirmation" % setup["checkpoint"])
    short = ["%d of %d %s" % (len(found), index.rule(spec, "headroom_and_separation", name), name.replace("_", " ")) for name, found in (
        ("checkpoints", {setup["checkpoint"] for setup in setups.values()}), ("families", {setup["family"] for setup in setups.values()}),
        ("strong_checkpoints", {setup["checkpoint"] for setup in setups.values() if setup["strong"]})) if len(found) < index.rule(spec, "headroom_and_separation", name)]
    if short:
        raise index.RuleError("the plan is too small for the gates: " + ", ".join(short))
    parts, alpha, seen = {part["id"]: part for part in index.headline(spec)}, paired.family_alpha(len(plan["claims"]), index.rule(spec, "error_control", "alpha")), set()
    for claim in plan["claims"]:
        lane._exact(claim, "claim", {"component": str, "reference": str, "candidate": str, "says": str, **({"control": str} if claim.get("says") == "no_loss_beyond_margin" else {})})
        decision = next((found for found in decisions if [found.reference, found.candidate] == [claim["reference"], claim["candidate"]]), None)
        key = tuple(claim[name] for name in ("component", "reference", "candidate", "says"))
        if claim["component"] not in parts or claim["says"] not in CLAIMS or not decision or key in seen:
            raise index.RuleError("a claim needs a headline component, a listed decision and one of: %s; and it may appear once" % ", ".join(CLAIMS))
        seen.add(key)
        control = claim.get("control")
        if control is not None and (control in (claim["reference"], claim["candidate"]) or [claim["reference"], control] not in plan["decisions"]
                                    or setups[control]["checkpoint"] != setups[claim["reference"]]["checkpoint"]):
            raise index.RuleError("the control of a claim is a third file of the reference's model, such as a very low-bit one, and [reference, control] is a listed decision")
        items, margin = parts[claim["component"]]["planned_panel"]["items"], index.rule(spec, "margins", "same_checkpoint" if decision.kind == "same_checkpoint" else "cross_model")
        if claim["says"] == "no_loss_beyond_margin" and paired.fewest_items(margin, alpha) > items:
            raise index.RuleError("with %d claims, %s cannot rule out a loss of %g points even if nothing changes: it has %d questions and needs %d" % (
                len(plan["claims"]), claim["component"], 100 * margin, items, paired.fewest_items(margin, alpha)))
    return {**plan, "alpha_per_claim": alpha, "setups": setups, "decisions": decisions}


def record(folder: Path, spec: Mapping[str, Any], registry: Any, plan: Any, now: Optional[float] = None) -> Dict[str, Any]:
    """Write down, once, what the confirmation will be judged by."""
    index.check_spec(spec)
    if spec["state"] != "reviewed":
        raise index.RuleError("the specification is a draft. Nothing can be frozen before the owner has reviewed it and decided its open questions")
    checked = check_plan(plan, spec, check_registry(registry))
    written = {"record_version": RECORD_VERSION, "recorded_unix": time.time() if now is None else now, "spec_sha256": spec["spec_sha256"], "registry_sha256": lane._digest(registry),
               "plan_sha256": lane._digest(plan), "claims": len(plan["claims"]), "alpha_per_claim": checked["alpha_per_claim"]}
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "record.json").exists() or (folder / "openings.jsonl").exists():
        raise index.RuleError("this folder already holds a record; a record is never replaced")
    write_json_atomic(str(folder / "record.json"), written, durable=True)
    return written


def check_record(folder: Path, spec: Mapping[str, Any], registry: Any, plan: Any) -> Dict[str, Any]:
    try:
        written = lane._load(folder / "record.json")
    except (OSError, ValueError):
        raise index.RuleError("no digest of the specification is recorded, so nothing that is kept back may be opened") from None
    index.check_spec(spec)
    for name, digest in (("spec_sha256", spec["spec_sha256"]), ("registry_sha256", lane._digest(registry)), ("plan_sha256", lane._digest(plan))):
        if written.get(name) != digest:
            raise index.RuleError("the %s changed after it was recorded" % {"spec_sha256": "specification", "registry_sha256": "registry", "plan_sha256": "plan"}[name])
    if written["record_version"] != RECORD_VERSION or spec["state"] != "reviewed":
        raise index.RuleError("the record does not belong to a reviewed specification")
    return written


# Openings ----------------------------------------------------------------------------------------

def openings(folder: Path) -> List[Dict[str, Any]]:
    """The log, checked line by line. Each line holds the digest of the one before, so a removed or edited line shows."""
    previous, lines = lane._digest(lane._load(folder / "record.json")), []
    path = folder / "openings.jsonl"
    for text in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        line = json.loads(text)
        if line.get("previous_sha256") != previous:
            raise index.RuleError("the log of openings was changed")
        previous = lane._digest(line)
        lines.append(line)
    return lines


def open_evidence(folder: Path, spec: Mapping[str, Any], registry: Any, plan: Any, kind: str, name: str, why: str, now: Optional[float] = None) -> Dict[str, Any]:
    """Log that a kept-back family, or a benchmark's kept-back questions, will be used from now on."""
    written = check_record(folder, spec, registry, plan)
    families = check_registry(registry)
    if kind == "family" and families.get(name, {}).get("use") != "confirmation":
        raise index.RuleError("%s is not kept for confirmation" % name)
    judges = {*spec["outcomes"].values(), *(benchmark for part in spec["components"] for benchmark in part["checked_by"])}
    if kind == "questions" and name not in judges | {part["benchmark"] for part in spec["components"] if not part["all_questions_seen_in_pilot"]}:
        raise index.RuleError("%s has no questions that are kept back" % name)
    if kind not in ("family", "questions") or not why.strip():
        raise index.RuleError("an opening names a family or a benchmark's questions, and says why")
    with lane.file_lock(folder / ".lock"):
        lines = openings(folder)
        if any((line["kind"], line["name"]) == (kind, name) for line in lines):
            raise index.RuleError("%s is already open" % name)
        line = {"kind": kind, "name": name, "why": why.strip(), "opened_unix": time.time() if now is None else now, "previous_sha256": lane._digest(lines[-1] if lines else written)}
        with open(folder / "openings.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(line, sort_keys=True) + "\n")
            log.flush()
            os.fsync(log.fileno())
    return line


def check_confirmation(folder: Path, spec: Mapping[str, Any], registry: Any, plan: Any, runs: Sequence[index.Run]) -> None:
    """A run counts only if its family and its questions were opened before it started."""
    written, families = check_record(folder, spec, registry, plan), check_registry(registry)
    opened = {(line["kind"], line["name"]): line["opened_unix"] for line in openings(folder)}
    for run in runs:
        if families.get(run.family, {}).get("use") != "confirmation":
            raise index.RuleError("%s is a pilot model and cannot serve as confirmation" % run.checkpoint)
        needed = [("family", run.family)] + ([("questions", run.benchmark)] if questions_kept_back(spec, run.benchmark, run.items) else [])
        for key in needed:
            if key not in opened or not run.started or min(run.started) < max(opened[key], written["recorded_unix"]):
                raise index.RuleError("%s ran on %s before %s was opened, so it is pilot evidence and not a confirmation" % (run.checkpoint, run.panel, key[1]))


def judge(field: index.Field, plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every planned claim at its share of the error budget.

    `as_graded` is the plain result. `result` also needs the same answer however the cut-off replies would
    have ended. "No loss" further needs the control to show a loss, because a blunt panel never finds one.
    """
    parts = {part["id"]: part for part in index.headline(field.spec)}
    return [_judge_claim(field, plan, claim, parts[claim["component"]]) for claim in plan["claims"]]


def _says(claim: Mapping[str, Any], answer: Mapping[str, Any]) -> str:
    if claim["says"] == "detects_difference":
        return {"gain": "holds_as_gain", "loss": "holds_as_loss"}.get(answer["change_detected"], "unresolved")
    return {"no_damage_beyond_margin": "holds", "damage_beyond_margin": "refuted"}.get(answer["verdict"], "unresolved")


def _judge_claim(field: index.Field, plan: Mapping[str, Any], claim: Mapping[str, Any], part: Mapping[str, Any]) -> Dict[str, Any]:
    mode, alpha = field.spec["index_mode"], plan["alpha_per_claim"]
    _, runs, planned = field.lane(part, mode)
    decision = _decision(plan, claim["reference"], claim["candidate"])
    answer = field.answer(runs, decision, alpha) if planned else None
    items = runs[claim["reference"]][0].items if answer else ()
    fresh = questions_kept_back(field.spec, part["benchmark"], items)
    shown = {**claim, "alpha": alpha, "new_model_family": True, "questions": {"asked": len(items), "kept_back": fresh}, "as_graded": None, "because": [],
             "changed_in_repeat": _repeat(runs, part, claim) if answer else None,  # reported, no pass mark
             "component_standing": index.standing(index.gates(field, part, mode))}
    if answer is None:
        return {**shown, "result": "not_run"}
    shown.update({name: answer.get(name) for name in ("difference", "interval", "margin", "budget_label", "cut_off_check")})
    if not answer["ways"]:
        return {**shown, "result": "withheld", "because": [answer["withheld_because"]]}
    ways = [_says(claim, way) for way in answer["ways"]]
    shown["as_graded"], because = ways[0], []
    if len(set(ways)) > 1:
        return {**shown, "result": "depends_on_the_reply_limit", "because": ["counting cut-off replies as lost or as won changes the answer"]}
    if ways[0].startswith("holds"):
        because = ["%s was listed and refused: %s" % (entry["run"], entry["because"]) for entry in field.refused if entry["benchmark"] in (part["benchmark"], None)]
        if "control" in claim:
            because += _control_problem(field, runs, _decision(plan, claim["reference"], claim["control"]), alpha)
        if ways[0] == "holds_as_gain" and decision.kind == "same_checkpoint" and fresh < len(items):
            because.append("an improvement needs questions that were kept back, and only %d of %d were" % (fresh, len(items)))
    return {**shown, "result": "unresolved" if because else ways[0], "because": because}


def _repeat(runs: Mapping[str, List[index.Run]], part: Mapping[str, Any], claim: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """How many answers changed when nothing was changed, or None without a repeat."""
    for setup in (claim["reference"], claim["candidate"]):
        for other in runs[setup][1:]:
            first = runs[setup][0]
            if first.report and other.report and index.repeats_it(first, other):
                return {"setup": setup, "share": pair._answers(first.report["items"], other.report["items"], lane.METRICS[part["benchmark"]][0])["changed_share"]}
    return None


def _decision(plan: Mapping[str, Any], reference: str, candidate: str) -> index.Decision:
    return next(entry for entry in plan["decisions"] if [entry.reference, entry.candidate] == [reference, candidate])


def _control_problem(field: index.Field, runs: Mapping[str, List[index.Run]], decision: index.Decision, alpha: float) -> List[str]:
    """The control has to show a loss by the same rules, or the panel cannot support "no loss"."""
    answer = field.answer(runs, decision, alpha)
    if answer is None:
        return ["the control %s has not run" % decision.candidate]
    if not answer["ways"]:
        return ["the control is withheld: %s" % answer["withheld_because"]]
    lost = [way["change_detected"] == "loss" for way in answer["ways"]]
    return [] if all(lost) else ["the control %s shows a loss only at this reply limit" % decision.candidate if lost[0] else "the control %s shows no loss, so this panel may be too blunt" % decision.candidate]


# Command line ------------------------------------------------------------------------------------

def add_arguments(actions: Any, show: argparse.ArgumentParser) -> None:
    freeze = actions.add_parser("record", help="Record the digest of a reviewed specification and the planned claims. Refuses a draft.")
    unseal = actions.add_parser("open", help="Log that kept-back evidence is used from now on. Refused before `record`.")
    for parser in (show, freeze, unseal):
        parser.add_argument("--registry", required=True, help="File that says which model families are for the pilot and which are kept back.")
        parser.add_argument("--plan", required=parser is not show, help="File with the setups, decisions and claims of the confirmation.")
        parser.add_argument("--ledger", required=parser is not show, help="Folder of the record and the log of openings.")
    unseal.add_argument("--kind", required=True, choices=("family", "questions"))
    unseal.add_argument("--name", required=True, help="The family, or the benchmark whose kept-back questions are used.")
    unseal.add_argument("--why", required=True)


def command(args: argparse.Namespace, spec: Mapping[str, Any]) -> int:
    registry, plan = lane._load(Path(args.registry)), lane._load(Path(args.plan)) if args.plan else None
    if args.index_action == "record":
        print(json.dumps(record(Path(args.ledger), spec, registry, plan), indent=2, sort_keys=True))
        return 0
    if args.index_action == "open":
        print(json.dumps(open_evidence(Path(args.ledger), spec, registry, plan, args.kind, args.name, args.why), indent=2, sort_keys=True))
        return 0
    result = evaluate(spec, registry, lane._load(Path(args.evidence)), Path(args.evidence).resolve().parent, plan, Path(args.ledger) if args.ledger else None)
    if args.output:
        write_json_atomic(args.output, result)
    print("\n".join(index.overview(result)))
    return 0


def evaluate(spec: Mapping[str, Any], registry: Any, evidence: Any, base: Path, plan: Any = None, ledger: Optional[Path] = None) -> Dict[str, Any]:
    """The report for a pilot set, or for a confirmation set whose setups and decisions come from the recorded plan."""
    families = check_registry(registry)
    if evidence.get("purpose") == "confirmation":
        evidence = lane._exact(evidence, "evidence", {"evidence_version": str, "purpose": str, "runs": list})
        if plan is None or ledger is None:
            raise index.RuleError("a confirmation report needs --plan and --ledger")
        check_record(ledger, spec, registry, plan)
        checked: Dict[str, Any] = check_plan(plan, spec, families)
    else:
        evidence = lane._exact(evidence, "evidence", {"evidence_version": str, "purpose": str, "setups": list, "runs": list, "decisions": list})
        setups = index.check_setups(evidence["setups"])
        checked = {"setups": setups, "decisions": index.check_decisions(evidence["decisions"], setups)}
    if evidence["evidence_version"] != index.EVIDENCE_VERSION or evidence["purpose"] not in ("pilot", "confirmation"):
        raise index.RuleError("the evidence file needs version %s and purpose pilot or confirmation" % index.EVIDENCE_VERSION)
    runs, refused = index.read_runs(evidence["runs"], base, checked["setups"])
    confirmed = evidence["purpose"] == "confirmation"
    if confirmed:
        check_confirmation(ledger, spec, registry, plan, runs)  # type: ignore[arg-type]
    else:
        check_pilot(spec, families, checked["setups"], runs)
    field = index.Field(spec, runs, checked["decisions"], refused)
    return {**index.report(field, evidence["purpose"], confirmed), "claims": judge(field, checked) if confirmed else []}
