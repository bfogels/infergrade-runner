"""Experimental: when evidence that was kept back for the index components may be used.

The order is fixed: an owner's review of the specification, then its digest with the plan, then
each opening of kept-back evidence, then the runs. Records and openings share one log per
machine, so a new record cannot make evidence fresh that an earlier one has opened. This code
cannot stop anyone from starting a model. It refuses to count a run that came too early. See
docs/index_components.md.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import index_components as index
from . import paired_difference as paired
from . import public_harness as lane
from . import public_harness_compare as pair
from .atomic_json import write_json_atomic
from .paths import runner_output_root

REGISTRY_VERSION = "infergrade.index_registry.experimental_v1"
PLAN_VERSION = "infergrade.index_plan.experimental_v1"
LOG_VERSION = "infergrade.index_log.experimental_v1"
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


def set_aside(spec: Mapping[str, Any], runs: Sequence[index.Run]) -> Dict[str, str]:
    """Pilot runs may shape the rules, so a run on kept-back questions is named and left out."""
    return {run.folder: "panel %s holds questions that are kept back, and the pilot may not use them" % run.panel for run in runs if questions_kept_back(spec, run.benchmark, run.items)}


def check_pilot(families: Mapping[str, Mapping[str, Any]], setups: Mapping[str, Mapping[str, Any]]) -> None:
    for setup in setups.values():
        if _use(families, setup) != "pilot":
            raise index.RuleError("%s is kept for confirmation and cannot be used in the pilot. If it has run, it is pilot evidence now: move its family in the registry and name another" % setup["checkpoint"])


# Plan and record ---------------------------------------------------------------------------------

def check_plan(value: Any, spec: Mapping[str, Any], families: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Setups, runs, decisions and claims, all named before any confirmation run. A claim that cannot succeed is refused."""
    plan = lane._exact(value, "plan", {"plan_version": str, "setups": list, "runs": list, "decisions": list, "claims": list})
    if plan["plan_version"] != PLAN_VERSION or not plan["claims"]:
        raise index.RuleError("the plan needs version %s and at least one claim" % PLAN_VERSION)
    setups = index.check_setups(plan["setups"])
    decisions = index.check_decisions(plan["decisions"], setups)
    for setup in setups.values():
        if _use(families, setup) != "confirmation":
            raise index.RuleError("%s is a pilot model and cannot serve as confirmation" % setup["checkpoint"])
    parts = {part["id"]: part for part in index.judged_parts(spec)}
    runs = _planned_runs(plan["runs"], spec, setups, parts)
    alpha = paired.family_alpha(len(plan["claims"]), index.rule(spec, "error_control", "alpha"))
    planned, seen = {(run["component"], run["setup"]) for run in runs}, set()
    for claim in plan["claims"]:
        lane._exact(claim, "claim", {"component": str, "reference": str, "candidate": str, "says": str, **({"control": str} if claim.get("says") == "no_loss_beyond_margin" else {})})
        decision = next((found for found in decisions if [found.reference, found.candidate] == [claim["reference"], claim["candidate"]]), None)
        key = tuple(claim[name] for name in ("component", "reference", "candidate", "says"))
        if parts.get(claim["component"], {}).get("status") != "headline" or claim["says"] not in CLAIMS or not decision or key in seen:
            raise index.RuleError("a claim needs a headline component, a listed decision and one of: %s; and it may appear once" % ", ".join(CLAIMS))
        seen.add(key)
        control = claim.get("control")
        if control is not None and (control in (claim["reference"], claim["candidate"]) or [claim["reference"], control] not in plan["decisions"]
                                    or setups[control]["checkpoint"] != setups[claim["reference"]]["checkpoint"]):
            raise index.RuleError("the control of a claim is a third file of the reference's model, such as a very low-bit one, and [reference, control] is a listed decision")
        if any((claim["component"], setup) not in planned for setup in _setups_of(claim)):
            raise index.RuleError("a claim rests on a setup for which the plan has no run of %s" % claim["component"])
        items, margin = parts[claim["component"]]["planned_panel"]["items"], index.rule(spec, "margins", "same_checkpoint" if decision.kind == "same_checkpoint" else "cross_model")
        if claim["says"] == "no_loss_beyond_margin" and paired.fewest_items(margin, alpha) > items:
            raise index.RuleError("with %d claims, %s cannot rule out a loss of %g points even if nothing changes: it has %d questions and needs %d" % (
                len(plan["claims"]), claim["component"], 100 * margin, items, paired.fewest_items(margin, alpha)))
    return {**plan, "alpha_per_claim": alpha, "setups": setups, "decisions": decisions, "runs": runs}


def _setups_of(claim: Mapping[str, Any]) -> List[str]:
    return [claim[name] for name in ("reference", "candidate", "control") if name in claim]


def _planned_runs(values: Sequence[Any], spec: Mapping[str, Any], setups: Mapping[str, Mapping[str, Any]], parts: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    runs = [lane._exact(value, "planned run", {"component": str, "setup": str, "seeds": list, "repeats": int}) for value in values]
    seeds = index.rule(spec, "evidence", "seeds_with_thinking_on") if lane.PROTOCOLS[spec["confirmation_mode"]]["thinking"] else 1
    for run in runs:
        if run["component"] not in parts or run["setup"] not in setups or not parts[run["component"]]["planned_panel"]["panel_id"]:
            raise index.RuleError("a planned run needs a listed setup and a component with a pinned panel")
        if any(type(seed) is not int for seed in run["seeds"]) or len(set(run["seeds"])) != len(run["seeds"]) or len(run["seeds"]) < seeds or run["repeats"] < 0:
            raise index.RuleError("a planned run needs at least %d different seeds here" % seeds)
        if any(not 1 <= seed <= lane.MAX_SEED for seed in run["seeds"]) or (spec["confirmation_mode"] == "paired_v1" and run["seeds"] != [lane.SEED]):
            raise index.RuleError("a planned run must use seeds allowed by %s" % spec["confirmation_mode"])
    if len({(run["component"], run["setup"]) for run in runs}) != len(runs):
        raise index.RuleError("a component and setup are planned twice")
    for component in {run["component"] for run in runs}:
        models = [setups[run["setup"]] for run in runs if run["component"] == component]
        short = ["%d of %d %s" % (len(found), index.rule(spec, "headroom_and_separation", name), name.replace("_", " ")) for name, found in (
            ("checkpoints", {model["checkpoint"] for model in models}), ("families", {model["family"] for model in models}),
            ("strong_checkpoints", {model["checkpoint"] for model in models if model["strong"]})) if len(found) < index.rule(spec, "headroom_and_separation", name)]
        if short:
            raise index.RuleError("the planned runs of %s are too few for its gates: %s" % (component, ", ".join(short)))
    return [{**run, "benchmark": parts[run["component"]]["benchmark"]} for run in runs]


# One log per machine -----------------------------------------------------------------------------

def log_path() -> Path:
    return runner_output_root() / "index-openings.jsonl"


def _check_time(lines: Sequence[Mapping[str, Any]], when: Any) -> None:
    if type(when) not in (int, float) or not 0 < when <= sys.float_info.max or (lines and when < lines[-1]["unix"]):
        raise index.RuleError("the log has an invalid or decreasing time")


def read_log(path: Path) -> List[Dict[str, Any]]:
    """Checked line by line. Each line holds the digest of the one before, so a removed or edited line shows."""
    previous, lines = None, []
    for text in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        line = json.loads(text)
        if line.get("previous_sha256") != previous or line.get("log_version") != LOG_VERSION:
            raise index.RuleError("the log of records and openings was changed")
        _check_time(lines, line.get("unix"))
        previous = lane._digest(line)
        lines.append(line)
    return lines


def _append(path: Path, lines: Sequence[Mapping[str, Any]], entry: Mapping[str, Any], now: Optional[float]) -> Dict[str, Any]:
    line = {"log_version": LOG_VERSION, "unix": time.time() if now is None else now, **entry, "previous_sha256": lane._digest(lines[-1]) if lines else None}
    _check_time(lines, line["unix"])
    with open(path, "a", encoding="utf-8") as log:
        log.write(json.dumps(line, sort_keys=True) + "\n")
        log.flush()
        os.fsync(log.fileno())
    return line


def _planned_parts(spec: Mapping[str, Any], plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    wanted = {run["component"] for run in plan["runs"]}
    return [part for part in index.judged_parts(spec) if part["id"] in wanted]


def _panel_digests(spec: Mapping[str, Any], plan: Mapping[str, Any]) -> Dict[str, str]:
    """Pin resolved definitions, including the questions used to determine freshness."""
    digests = {}
    for part in _planned_parts(spec, plan):
        planned = part["planned_panel"]
        names = {planned["panel_id"], *part["panels_seen_in_pilot"]}
        if part["rerun_panel"]:
            names.add(part["rerun_panel"])
        for name in sorted(names):
            panel = lane.load_panel(name)
            if panel["benchmark"] != part["benchmark"] or (name == planned["panel_id"] and len(panel["item_ids"]) != planned["items"]):
                raise index.RuleError("panel %s does not match the reviewed benchmark or question count" % name)
            digests[name] = lane._digest(panel)
    return digests


def _needs(spec: Mapping[str, Any], plan: Mapping[str, Any]) -> Set[Tuple[str, str]]:
    """Everything kept back that this plan will use, including a named rerun."""
    needed = {("family", setup["family"]) for setup in plan["setups"].values()}
    for part in _planned_parts(spec, plan):
        for name in (part["planned_panel"]["panel_id"], part["rerun_panel"]):
            if name and questions_kept_back(spec, part["benchmark"], lane.load_panel(name)["item_ids"]):
                needed.add(("questions", part["benchmark"]))
    return needed


def record(spec: Mapping[str, Any], registry: Any, plan: Any, now: Optional[float] = None) -> Dict[str, Any]:
    """Write down what the confirmation will be judged by. Evidence opened under any earlier record is seen evidence."""
    index.check_spec(spec)
    if spec["state"] != "reviewed":
        raise index.RuleError("the specification is a draft. Nothing can be frozen before the owner has reviewed it and decided its open questions")
    checked, path = check_plan(plan, spec, check_registry(registry)), log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with lane.file_lock(path.with_suffix(".lock")):
        lines = read_log(path)
        panels = _panel_digests(spec, checked)
        needed = _needs(spec, checked)
        seen = sorted({line["name"] for line in lines if line["kind"] != "record" and (line["kind"], line["name"]) in needed})
        # A new name for a family does not make its models unseen.
        models = {(setup["checkpoint"].casefold(), setup["model_sha256"]) for setup in checked["setups"].values()}
        seen += sorted({line["name"] for line in lines if line["kind"] == "family" for setup in models
                        if setup[0] in line.get("checkpoints", []) or setup[1] in line.get("model_sha256", [])} - set(seen))
        if seen:
            raise index.RuleError("ALREADY SEEN, NOT FRESH: %s was opened under an earlier record. A new record does not make it unseen; keep back something else" % ", ".join(seen))
        return _append(path, lines, {"kind": "record", "spec_sha256": spec["spec_sha256"], "registry_sha256": lane._digest(registry), "plan_sha256": lane._digest(plan),
                                     "panel_digests": panels, "claims": len(plan["claims"]), "alpha_per_claim": checked["alpha_per_claim"], "earlier_records": sum(line["kind"] == "record" for line in lines)}, now)


def check_record(spec: Mapping[str, Any], registry: Any, plan: Any) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], float]]:
    """(the newest record, what was opened under it). It has to be about exactly these files."""
    index.check_spec(spec)
    lines = read_log(log_path())
    places = [place for place, line in enumerate(lines) if line["kind"] == "record"]
    if not places:
        raise index.RuleError("no digest of the specification is recorded, so nothing that is kept back may be opened")
    written = lines[places[-1]]
    for name, digest in (("specification", spec["spec_sha256"]), ("registry", lane._digest(registry)), ("plan", lane._digest(plan))):
        if written[{"specification": "spec"}.get(name, name) + "_sha256"] != digest:
            raise index.RuleError("the %s changed after it was recorded" % name)
    if written.get("panel_digests") != _panel_digests(spec, plan):
        raise index.RuleError("the recorded panel definitions are missing or changed")
    return written, {(line["kind"], line["name"]): line["unix"] for line in lines[places[-1] + 1:]}


def open_evidence(spec: Mapping[str, Any], registry: Any, plan: Any, kind: str, name: str, why: str, now: Optional[float] = None) -> Dict[str, Any]:
    """Log that a kept-back family, or a benchmark's kept-back questions, will be used from now on."""
    if not why.strip():
        raise index.RuleError("an opening says why")
    with lane.file_lock(log_path().with_suffix(".lock")) if log_path().parent.is_dir() else contextlib.nullcontext():
        _, opened = check_record(spec, registry, plan)
        if (kind, name) not in _needs(spec, check_plan(plan, spec, check_registry(registry))):
            raise index.RuleError("the recorded plan does not need %s %s to be opened" % (kind, name))
        if (kind, name) in opened:
            raise index.RuleError("%s is already open" % name)
        entry = {"kind": kind, "name": name, "why": why.strip()}
        if kind == "family":  # so that the same models under another name are still seen
            setups = [setup for setup in check_plan(plan, spec, check_registry(registry))["setups"].values() if setup["family"] == name]
            entry.update(checkpoints=sorted({setup["checkpoint"].casefold() for setup in setups}), model_sha256=sorted({setup["model_sha256"] for setup in setups}))
        return _append(log_path(), read_log(log_path()), entry, now)


def too_early(spec: Mapping[str, Any], opened: Mapping[Tuple[str, str], float], runs: Sequence[index.Run]) -> Dict[str, str]:
    """Runs that started before their family and their questions were opened, by folder."""
    found = {}
    for run in runs:
        needed = [("family", run.family)] + ([("questions", run.benchmark)] if questions_kept_back(spec, run.benchmark, run.items) else [])
        early = [name for kind, name in needed if (kind, name) not in opened or not run.started or min(run.started) < opened[kind, name]]
        if early:
            found[run.folder] = "it ran before %s was opened, so it is pilot evidence and not a confirmation" % " and ".join(early)
    return found


def judge(field: index.Field, plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every planned claim at its share of the error budget.

    `as_graded` is the plain result. `result` also needs the same answer however the cut-off replies would
    have ended. "No loss" further needs the control to show a loss, because a blunt panel never finds one.
    """
    parts = {part["id"]: part for part in index.judged_parts(field.spec)}
    return [_judge_claim(field, plan, claim, parts[claim["component"]]) for claim in plan["claims"]]


def _says(claim: Mapping[str, Any], answer: Mapping[str, Any]) -> str:
    if claim["says"] == "detects_difference":
        return {"gain": "holds_as_gain", "loss": "holds_as_loss"}.get(answer["change_detected"], "unresolved")
    return {"no_damage_beyond_margin": "holds", "damage_beyond_margin": "refuted"}.get(answer["verdict"], "unresolved")


def _judge_claim(field: index.Field, plan: Mapping[str, Any], claim: Mapping[str, Any], part: Mapping[str, Any]) -> Dict[str, Any]:
    mode, alpha = field.spec["confirmation_mode"], plan["alpha_per_claim"]
    _, runs, planned = field.lane(part, mode)
    decision = _decision(plan, claim["reference"], claim["candidate"])
    answer = field.answer(runs, decision, alpha) if planned else None
    items = runs[claim["reference"]][0].items if answer else ()
    fresh = questions_kept_back(field.spec, part["benchmark"], items)
    shown = {**claim, "alpha": alpha, "new_model_family": True, "questions": {"asked": len(items), "kept_back": fresh}, "as_graded": None, "because": [],
             "changed_in_repeat": _repeat(runs, part, claim) if answer else None,  # reported, no pass mark
             "component_standing": index.standing(index.gates(field, part, mode))}
    involved, benchmarks = _setups_of(claim), (part["benchmark"], None)
    because = [entry["because"] for entry in field.missing_runs(part, mode) if entry["setup"] in involved]
    because += ["%s was not counted: %s" % (entry["run"], entry["because"]) for entry in field.refused if entry["benchmark"] in benchmarks and entry["setup"] in (*involved, None)]
    if answer is None:
        return {**shown, "result": "not_run", "because": because}
    shown.update({name: answer.get(name) for name in ("difference", "interval", "margin", "budget_label", "cut_off_check")})
    if not answer["ways"]:
        return {**shown, "result": "withheld", "because": [answer["withheld_because"], *because]}
    ways = [_says(claim, way) for way in answer["ways"]]
    shown["as_graded"] = ways[0]
    if len(set(ways)) > 1:
        return {**shown, "result": "depends_on_the_reply_limit", "because": ["counting cut-off replies as lost or as won changes the answer", *because]}
    if ways[0].startswith("holds"):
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
    freeze = actions.add_parser("record", help="Record the digest of a reviewed specification and the plan. Refuses a draft.")
    unseal = actions.add_parser("open", help="Log that kept-back evidence is used from now on. Refused before `record`.")
    for parser in (show, freeze, unseal):
        parser.add_argument("--registry", required=True, help="File that says which model families are for the pilot and which are kept back.")
        parser.add_argument("--plan", required=parser is not show, help="File with the setups, runs, decisions and claims of the confirmation.")
    unseal.add_argument("--kind", required=True, choices=("family", "questions"))
    unseal.add_argument("--name", required=True, help="The family, or the benchmark whose kept-back questions are used.")
    unseal.add_argument("--why", required=True)


def command(args: argparse.Namespace, spec: Mapping[str, Any]) -> int:
    registry, plan = lane._load(Path(args.registry)), lane._load(Path(args.plan)) if args.plan else None
    if args.index_action != "report":
        done = record(spec, registry, plan) if args.index_action == "record" else open_evidence(spec, registry, plan, args.kind, args.name, args.why)
        print(json.dumps({**done, "log": str(log_path())}, indent=2, sort_keys=True))
        print("%s logged in %s. Keep a copy: without it, or on another machine, nobody can tell what has been seen." % (done["kind"], log_path()), file=sys.stderr)
        return 0
    result = evaluate(spec, registry, lane._load(Path(args.evidence)), Path(args.evidence).resolve().parent, plan)
    if args.output:
        write_json_atomic(args.output, result)
    print("\n".join(index.overview(result)))
    return 0


def evaluate(spec: Mapping[str, Any], registry: Any, evidence: Any, base: Path, plan: Any = None) -> Dict[str, Any]:
    """The report for a pilot folder, or for a confirmation folder that is held against the recorded plan."""
    families, confirmed = check_registry(registry), evidence.get("purpose") == "confirmation"
    evidence = lane._exact(evidence, "evidence", {"evidence_version": str, "purpose": str, "runs_under": str, **({} if confirmed else {"setups": list, "decisions": list})})
    if evidence["evidence_version"] != index.EVIDENCE_VERSION or evidence["purpose"] not in ("pilot", "confirmation"):
        raise index.RuleError("the evidence file needs version %s and purpose pilot or confirmation" % index.EVIDENCE_VERSION)
    opened: Dict[Tuple[str, str], float] = {}
    if confirmed:
        if plan is None:
            raise index.RuleError("a confirmation report needs --plan")
        _, opened = check_record(spec, registry, plan)
        checked = check_plan(plan, spec, families)
    else:
        setups = index.check_setups(evidence["setups"])
        checked = {"setups": setups, "decisions": index.check_decisions(evidence["decisions"], setups)}
        check_pilot(families, setups)
    runs, refused = index.read_runs(base / evidence["runs_under"], checked["setups"])
    out = too_early(spec, opened, runs) if confirmed else set_aside(spec, runs)
    # A pilot run on kept-back questions says nothing against the benchmark, so its gate does not hear of it.
    refused += [{"run": run.folder, "benchmark": run.benchmark if confirmed else "kept back", "setup": run.setup, "because": out[run.folder]} for run in runs if run.folder in out]
    field = index.Field(spec, [run for run in runs if run.folder not in out], checked["decisions"], refused, list(checked["setups"]), checked["runs"] if confirmed else None)
    return {**index.report(field, evidence["purpose"], confirmed), "claims": judge(field, checked) if confirmed else []}
