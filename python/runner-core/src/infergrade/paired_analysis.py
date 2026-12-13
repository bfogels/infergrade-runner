"""Experimental paired lab analysis over two in-memory per-item result sets.

Lab tooling only. Pure functions: no file or archive reading, no CLI, no
network, no exported schema. Both result dictionaries are local, experimental
records outside the Runner contract. See ``docs/paired_analysis.md`` for the method,
the decision rules and how to feed private records.

Three measures are kept separate and never folded into one number:

1. Absolute result per arm, on the full panel denominator.
2. Answer churn: items whose selected option changed, including a wrong
   answer changing to a different wrong answer.
3. Correctness changes: gains, losses and net.

Use describe_paired for observed counts alone. The research-only compare_paired
adds uncalibrated decisions based on correctness changes. It records the
proposed policy thresholds and has no default practical margin.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections import Counter
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

RECORD_TYPE = "infergrade.experimental.paired_analysis.v0"
COUNTS_TYPE = "infergrade.experimental.paired_counts.v0"

STATUSES = ("scored", "invalid_output", "unavailable_option", "missing")
LINEAGES = ("verified", "claimed", "unknown")
OUTCOMES = (
    "withheld_incomplete",
    "insufficient_data",
    "equivalent_within_margin",
    "different_meaningful",
    "different_size_unresolved",
    "unresolved",
)

# Proposed policy values (see docs/paired_analysis.md); pending simulation.
MIN_ITEMS = 100
MARGIN_SAMPLE_FACTOR = 3.0  # with margin m (fraction), insufficient below n = 3 / m
LOW_DISCORDANCE = 5  # below this many discordant items the interval is widened
LOW_DISCORDANCE_HALF_WIDTH = 3.0  # to at least +/- 3 / n
DEFAULT_ALPHA = 0.05
DEFAULT_BOOTSTRAP = 10000
DEFAULT_SEED = 20261213

# Stable refusal codes carried by PairedInputError.reason. Callers map any of
# them to an "incomparable" record; changing or removing one is a reviewed change.
REFUSAL_REASONS = (
    "invalid_observation",
    "grade_mismatch",
    "invalid_arm",
    "missing_run_id",
    "duplicate_item",
    "item_mismatch",
    "empty_panel",
    "same_run",
    "protocol_mismatch",
    "scorer_mismatch",
    "answer_key_mismatch",
)

_OBSERVATION_FIELDS = ("item_id", "status", "selected_option", "correct")
_OPTIONAL_FIELDS = ("expected_option", "available_options")


class PairedInputError(ValueError):
    """Inputs cannot be analysed together. ``reason`` is a stable code."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError("unregistered refusal reason %r" % reason)
        self.reason = reason
        super().__init__("%s: %s" % (reason, detail))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _nonblank(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def normalize_observation(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate one per-item observation and return a normalized copy.

    Fields: ``item_id`` (non-empty string); ``status`` one of ``scored``,
    ``invalid_output`` (no parseable option), ``unavailable_option`` (an option
    outside the ones presented) or ``missing`` (no observation: runtime
    failure or not run); ``selected_option`` (string or null);
    ``correct`` (bool or null). Optional: ``expected_option`` and
    ``available_options``. A scored answer outside ``available_options`` is
    reclassified as ``unavailable_option``. Unknown fields are refused so a
    typo cannot silently drop evidence.
    """
    if not isinstance(raw, Mapping):
        raise PairedInputError("invalid_observation", "an observation must be a mapping")
    if any(not isinstance(key, str) for key in raw):
        raise PairedInputError("invalid_observation", "observation field names must be strings")
    missing = [name for name in _OBSERVATION_FIELDS if name not in raw]
    unknown = sorted(set(raw) - set(_OBSERVATION_FIELDS) - set(_OPTIONAL_FIELDS))
    if missing or unknown:
        raise PairedInputError(
            "invalid_observation",
            "missing fields [%s], unknown fields [%s]" % (", ".join(missing), ", ".join(unknown)),
        )
    obs = {name: raw.get(name) for name in _OBSERVATION_FIELDS + _OPTIONAL_FIELDS}

    def fail(message: str) -> None:
        raise PairedInputError("invalid_observation", message)

    if not _nonblank(obs["item_id"]):
        fail("item_id must be a non-blank string")
    status = obs["status"]
    if status not in STATUSES:
        fail("status must be one of %s" % ", ".join(STATUSES))
    for name in ("selected_option", "expected_option"):
        if obs[name] is not None and not _nonblank(obs[name]):
            fail("%s must be a non-blank string or null" % name)
    available = obs["available_options"]
    if available is not None:
        if not isinstance(available, (list, tuple)) or not available or not all(map(_nonblank, available)):
            fail("available_options must be a non-empty sequence of non-blank strings")
        if len(set(available)) != len(available):
            fail("available_options must not repeat an option")
        if obs["expected_option"] is not None and obs["expected_option"] not in available:
            fail("expected_option must be one of the presented options")
        obs["available_options"] = tuple(available)

    correct = obs["correct"]
    if correct is not None and not isinstance(correct, bool):
        fail("correct must be a boolean or null")
    if status == "scored":
        if not isinstance(correct, bool) or obs["selected_option"] is None:
            fail("a scored observation needs selected_option and correct true/false")
        if available is not None and obs["selected_option"] not in obs["available_options"]:
            if correct:
                fail("an option that was not presented cannot be graded correct")
            obs["status"] = "unavailable_option"
    elif status == "unavailable_option":
        if obs["selected_option"] is None or correct not in (None, False):
            fail("an unavailable option needs selected_option and cannot be correct")
        if available is not None and obs["selected_option"] in obs["available_options"]:
            fail("selected_option was presented, so it is not an unavailable option")
        obs["correct"] = False
    elif status == "invalid_output":
        if obs["selected_option"] is not None or correct not in (None, False):
            fail("an invalid output has no selected option and cannot be correct")
        obs["correct"] = False
    else:
        if obs["selected_option"] is not None or correct is not None:
            fail("a missing observation carries no selection or grade")
    if (
        obs["status"] in ("scored", "unavailable_option")
        and obs["expected_option"] is not None
        and (obs["selected_option"] == obs["expected_option"]) != obs["correct"]
    ):
        raise PairedInputError("grade_mismatch", "grade disagrees with expected_option")
    return obs


def _required_text(value: Any, name: str) -> str:
    if not _nonblank(value):
        raise PairedInputError("invalid_arm", "%s must be a non-blank string" % name)
    return value


def _required_run_id(value: Any) -> str:
    """Every arm names the run (session) it came from; blank ids are refused."""
    if not _nonblank(value):
        raise PairedInputError("missing_run_id", "each arm needs a non-blank run_id naming its run")
    if any(unicodedata.category(c) in ("Cc", "Cf") for c in value.strip()):
        raise PairedInputError("invalid_arm", "run_id cannot contain control or formatting characters")
    return value.strip()


class PairedArm(object):
    """One run (one session) on one panel, under one protocol and scorer."""

    def __init__(
        self,
        observations: Dict[str, Dict[str, Any]],
        *,
        protocol_fingerprint: str,
        scorer_version: str,
        label: Optional[str],
        run_id: Optional[str] = None,
    ) -> None:
        self.observations = observations
        self.protocol_fingerprint = protocol_fingerprint
        self.scorer_version = scorer_version
        self.label = label
        self.run_id = run_id

    @property
    def item_ids(self) -> List[str]:
        return sorted(self.observations)

    @property
    def complete(self) -> bool:
        return all(obs["status"] != "missing" for obs in self.observations.values())

    def absolute(self) -> Dict[str, Any]:
        """Local research result including the arm label and verbatim selected options."""
        selected = Counter(
            obs["selected_option"] for obs in self.observations.values() if obs["selected_option"] is not None
        )
        return {"label": self.label, **self._absolute_counts(), "selected_options": dict(sorted(selected.items()))}

    def _absolute_counts(self) -> Dict[str, Any]:
        """Absolute result on the full panel denominator, without free-form labels.

        Invalid outputs and unavailable options count as incorrect and are also
        reported separately. Accuracy is withheld when any item is missing.

        ``unavailable_option_known`` counts answers known to fall outside the
        options presented (reported by the caller or detected against
        ``available_options``). ``unavailable_option`` is the panel count and is
        null (not assessed) unless every observed scored answer could be
        checked, that is, carries ``available_options``; it is never a zero
        that only reflects missing metadata.
        """
        statuses = Counter(obs["status"] for obs in self.observations.values())
        unassessed = sum(
            1
            for obs in self.observations.values()
            if obs["status"] == "scored" and obs["available_options"] is None
        )
        known_unavailable = statuses["unavailable_option"]
        correct = sum(1 for obs in self.observations.values() if obs["status"] == "scored" and obs["correct"])
        n = len(self.observations)
        complete = self.complete
        accuracy = correct / n if complete else None
        return {
            "denominator": n,
            "correct": correct,
            "incorrect_scored": statuses["scored"] - correct,
            "invalid_output": statuses["invalid_output"],
            "unavailable_option": known_unavailable if unassessed == 0 else None,
            "unavailable_option_known": known_unavailable,
            "unavailable_option_unassessed_items": unassessed,
            "missing": statuses["missing"],
            "complete": complete,
            "accuracy": accuracy,
            "accuracy_points": None if accuracy is None else 100.0 * accuracy,
        }


def build_arm(
    observations: Iterable[Mapping[str, Any]],
    *,
    protocol_fingerprint: str,
    scorer_version: str,
    panel_item_ids: Optional[Iterable[str]] = None,
    label: Optional[str] = None,
    run_id: Optional[str] = None,
) -> PairedArm:
    """Build one arm from the observations of exactly one run.

    ``run_id`` is required and names the run (session) the observations came
    from; a missing or blank id is refused as ``missing_run_id``. Two arms with
    equal ids are refused as ``same_run`` when compared. Identical answers from
    two distinct runs are allowed and stay analysable.

    Duplicate item ids are refused: repeated attempts are separate arms and are
    never pooled as extra items. When ``panel_item_ids`` declares the panel, a
    declared item with no observation becomes ``missing`` (so the comparison is
    withheld rather than shrinking the denominator) and an observation outside
    the panel is refused.
    """
    protocol_fingerprint = _required_text(protocol_fingerprint, "protocol_fingerprint")
    scorer_version = _required_text(scorer_version, "scorer_version")
    run_id = _required_run_id(run_id)
    by_id: Dict[str, Dict[str, Any]] = {}
    for raw in observations:
        obs = normalize_observation(raw)
        if obs["item_id"] in by_id:
            raise PairedInputError(
                "duplicate_item",
                "an item appears more than once in one arm; repeats must be separate arms",
            )
        by_id[obs["item_id"]] = obs
    if panel_item_ids is not None:
        if isinstance(panel_item_ids, (str, bytes)):
            raise PairedInputError("invalid_arm", "panel_item_ids must be a collection of item ids")
        try:
            declared = list(panel_item_ids)
        except TypeError as exc:
            raise PairedInputError("invalid_arm", "panel_item_ids must be iterable") from exc
        if not all(map(_nonblank, declared)):
            raise PairedInputError("invalid_arm", "declared item ids must be non-blank strings")
        if len(set(declared)) != len(declared):
            raise PairedInputError("duplicate_item", "the declared panel lists an item more than once")
        extra = set(by_id) - set(declared)
        if extra:
            raise PairedInputError("item_mismatch", "%d observations fall outside the declared panel" % len(extra))
        for item_id in declared:
            if item_id not in by_id:
                by_id[item_id] = normalize_observation(
                    {"item_id": item_id, "status": "missing", "selected_option": None, "correct": None}
                )
    if not by_id:
        raise PairedInputError("empty_panel", "an arm needs at least one item")
    return PairedArm(
        by_id, protocol_fingerprint=protocol_fingerprint, scorer_version=scorer_version, label=label, run_id=run_id
    )


def panel_fingerprint(item_ids: Iterable[str]) -> str:
    """sha256 over the sorted item ids, for checking replays without listing ids."""
    payload = json.dumps(sorted(item_ids), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_compatible(reference: PairedArm, candidate: PairedArm) -> None:
    """Raise :class:`PairedInputError` unless the two arms can be paired.

    A run is never paired with itself: the same arm object, or two arms with
    the same ``run_id``, is refused as ``same_run``. Both arms must carry a
    non-blank ``run_id`` (``missing_run_id``). Answer content is never used to
    detect a self-pair: distinct runs may give identical answers.
    """
    if reference is candidate:
        raise PairedInputError("same_run", "an arm cannot be paired with itself")
    if _required_run_id(reference.run_id) == _required_run_id(candidate.run_id):
        raise PairedInputError("same_run", "both arms carry the same run_id")
    if reference.protocol_fingerprint != candidate.protocol_fingerprint:
        raise PairedInputError("protocol_mismatch", "protocol fingerprints differ")
    if reference.scorer_version != candidate.scorer_version:
        raise PairedInputError("scorer_mismatch", "scoring versions differ")
    left, right = set(reference.observations), set(candidate.observations)
    if left != right:
        raise PairedInputError(
            "item_mismatch",
            "%d items only in the reference, %d only in the candidate" % (len(left - right), len(right - left)),
        )
    for item_id, ref in reference.observations.items():
        cand = candidate.observations[item_id]
        if ref["status"] == "missing" or cand["status"] == "missing":
            # A missing observation carries no key; the comparison is withheld anyway.
            continue
        for name in ("expected_option", "available_options"):
            if ref[name] != cand[name]:
                # Includes a key present in one arm only: both arms must carry the same key or none.
                raise PairedInputError("answer_key_mismatch", "%s differs on a shared item" % name)
        if (
            ref["selected_option"] is not None
            and ref["selected_option"] == cand["selected_option"]
            and (ref["status"] != cand["status"] or ref["correct"] != cand["correct"])
        ):
            raise PairedInputError("grade_mismatch", "the same option has conflicting grades or availability")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def mcnemar_exact_p(gains: int, losses: int) -> float:
    """Exact two-sided McNemar p-value: binomial test on the discordant items.

    p = min(1, 2 * sum_{k=0}^{min(b, c)} C(b + c, k) / 2^(b + c)), and 1.0 when
    there are no discordant items.
    """
    if gains < 0 or losses < 0:
        raise ValueError("counts must be non-negative")
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1))
    return min(1.0, (2 * tail) / (2**n))


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (Hyndman-Fan type 7) of sorted data."""
    if not sorted_values:
        raise ValueError("quantile of empty data")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be within [0, 1]")
    position = (len(sorted_values) - 1) * q
    lower = int(math.floor(position))
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def paired_bootstrap_interval(
    differences: Sequence[int],
    *,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> Tuple[float, float]:
    """Seeded percentile bootstrap interval for the mean paired difference.

    ``differences`` holds one value per item (candidate correct minus
    reference correct: -1, 0 or +1). Items are resampled with replacement as
    pairs, so both arms move together. Returns percentage points.
    """
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    if not differences:
        raise ValueError("bootstrap of empty data")
    rng = random.Random(seed)
    n = len(differences)
    values = list(differences)
    draws = sorted(100.0 * sum(rng.choices(values, k=n)) / n for _ in range(bootstrap))
    # Use identical interpolation arithmetic at both tails. Computing 1 - q
    # separately can move a strict margin boundary when the arms are swapped.
    tail = alpha / 2.0
    return quantile(draws, tail), -quantile([-x for x in reversed(draws)], tail)


def adjusted_wald_interval(gains: int, losses: int, n: int, *, alpha: float = DEFAULT_ALPHA) -> Tuple[float, float]:
    """Paired Wald interval with 0.5 added to each discordant cell, in points.

    Centred on the observed difference (gains - losses) / n. The added 0.5
    keeps the interval from collapsing to zero width when there is no
    discordance (half-width z / n at b = c = 0).
    """
    if n < 1:
        raise ValueError("n must be positive")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    b, c = gains + 0.5, losses + 0.5
    centre = (gains - losses) / n
    variance = max(0.0, (b + c) - (b - c) ** 2 / n) / (n * n)
    half = z * math.sqrt(variance)
    return 100.0 * (centre - half), 100.0 * (centre + half)


def combined_interval(
    differences: Sequence[int],
    *,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> Dict[str, Any]:
    """The interval used for decisions: the envelope of the bootstrap and the
    adjusted Wald interval, widened to at least +/- 3/n around the observed
    difference when fewer than five items are discordant, clipped to +/-100.
    """
    n = len(differences)
    gains = sum(1 for d in differences if d > 0)
    losses = sum(1 for d in differences if d < 0)
    boot = paired_bootstrap_interval(differences, bootstrap=bootstrap, seed=seed, alpha=alpha)
    wald = adjusted_wald_interval(gains, losses, n, alpha=alpha)
    low, high = min(boot[0], wald[0]), max(boot[1], wald[1])
    widened = False
    if gains + losses < LOW_DISCORDANCE:
        centre = 100.0 * (gains - losses) / n
        floor = 100.0 * LOW_DISCORDANCE_HALF_WIDTH / n
        if low > centre - floor or high < centre + floor:
            widened = True
        low, high = min(low, centre - floor), max(high, centre + floor)
    return {
        "interval_points": [max(-100.0, low), min(100.0, high)],
        "bootstrap_points": list(boot),
        "adjusted_wald_points": list(wald),
        "low_discordance_widened": widened,
    }


def holm_adjusted_p(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order.

    For callers comparing more than one pair: compare each adjusted value with
    alpha. This adjusts detection only. Equivalence uses the two-sided
    1 - alpha interval (each one-sided bound at alpha / 2) and is not adjusted
    for the number of comparisons; that follows the proposed policy and is
    pending simulation.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _detected(bounds: Tuple[float, float], p_value: float, threshold: float) -> bool:
    return p_value < threshold and (bounds[0] > 0.0 or bounds[1] < 0.0)


def classify(
    *,
    complete: bool,
    n: int,
    interval_points: Optional[Tuple[float, float]],
    mcnemar_p: Optional[float],
    margin_points: Optional[float],
    detection_alpha: float,
) -> Tuple[str, Optional[float]]:
    """Apply the decision rules. Returns ``(outcome, unresolved_bound_points)``.

    Order: withheld when any observation is missing; insufficient below
    ``MIN_ITEMS`` items or below 3 / margin items; equivalent only with a
    declared margin and the whole interval strictly inside it; different and
    meaningful with a declared margin, a detected difference and the whole
    interval strictly beyond the margin on one side (an endpoint equal to the
    margin is not beyond it); a detected difference
    (exact McNemar below the detection threshold and the interval excluding
    zero) of unresolved size; otherwise unresolved with the largest absolute
    interval endpoint as the bound.
    """
    if not complete or interval_points is None or mcnemar_p is None:
        return "withheld_incomplete", None
    if n < MIN_ITEMS:
        return "insufficient_data", None
    if margin_points is not None and n < MARGIN_SAMPLE_FACTOR * 100.0 / margin_points:
        return "insufficient_data", None
    low, high = interval_points
    detected = _detected(interval_points, mcnemar_p, detection_alpha)
    if margin_points is not None:
        if -margin_points < low and high < margin_points:
            return "equivalent_within_margin", None
        if detected and (low > margin_points or high < -margin_points):
            return "different_meaningful", None
    if detected:
        return "different_size_unresolved", None
    return "unresolved", max(abs(low), abs(high))


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------


def _churn_and_correctness(
    reference: PairedArm, candidate: PairedArm, focus_option: Optional[str]
) -> Tuple[Dict[str, Any], Dict[str, Any], List[int]]:
    churn = Counter()
    focus = Counter()
    gains = losses = both_correct = 0
    differences: List[int] = []
    for item_id in reference.item_ids:
        ref = reference.observations[item_id]
        cand = candidate.observations[item_id]
        if ref["status"] == "missing" or cand["status"] == "missing":
            churn["abstained_missing"] += 1
            continue
        ref_ok, cand_ok = bool(ref["correct"]), bool(cand["correct"])
        differences.append(int(cand_ok) - int(ref_ok))
        if cand_ok and not ref_ok:
            gains += 1
            state = "gain"
        elif ref_ok and not cand_ok:
            losses += 1
            state = "loss"
        else:
            both_correct += int(ref_ok)
            state = "both_wrong" if not ref_ok else "both_right"
        ref_invalid = ref["status"] == "invalid_output"
        cand_invalid = cand["status"] == "invalid_output"
        if ref_invalid and cand_invalid:
            churn["both_invalid"] += 1
            continue
        if ref_invalid or cand_invalid:
            churn["option_changes"] += 1
            churn["valid_to_invalid" if cand_invalid else "invalid_to_valid"] += 1
            continue
        if ref["selected_option"] == cand["selected_option"]:
            churn["same_option"] += 1
            continue
        churn["option_changes"] += 1
        if state == "both_wrong":
            churn["wrong_to_different_wrong"] += 1
        if focus_option is not None and focus_option in (ref["selected_option"], cand["selected_option"]):
            focus["wrong_to_different_wrong" if state == "both_wrong" else state] += 1
    compared = len(differences)
    churn_block = {
        "items_compared": compared,
        "abstained_missing": churn["abstained_missing"],
        "same_option": churn["same_option"],
        "option_changes": churn["option_changes"],
        "wrong_to_different_wrong": churn["wrong_to_different_wrong"],
        "valid_to_invalid": churn["valid_to_invalid"],
        "invalid_to_valid": churn["invalid_to_valid"],
        "both_invalid": churn["both_invalid"],
        "option_change_rate": churn["option_changes"] / compared if compared else None,
    }
    if focus_option is not None:
        churn_block["focus_option"] = {
            "option": focus_option,
            "gain": focus["gain"],
            "loss": focus["loss"],
            "wrong_to_different_wrong": focus["wrong_to_different_wrong"],
        }
    partial = churn["abstained_missing"] > 0
    churn_block["partial"] = partial
    correctness = {
        "both_correct": both_correct,
        "both_wrong": compared - both_correct - gains - losses,
        "gains": gains,
        "losses": losses,
        "net": gains - losses,
        "discordant": gains + losses,
        "items_compared": compared,
        "partial": partial,
    }
    return churn_block, correctness, differences


def _paired_observations(
    reference: PairedArm, candidate: PairedArm, lineage: str, focus_option: Optional[str]
) -> Tuple[Dict[str, Any], List[int]]:
    check_compatible(reference, candidate)
    if lineage not in LINEAGES:
        raise ValueError("lineage must be one of %s" % ", ".join(LINEAGES))

    n = len(reference.observations)
    complete = reference.complete and candidate.complete
    churn, correctness, differences = _churn_and_correctness(reference, candidate, focus_option)
    return {
        "experimental": True,
        "direction": "candidate_minus_reference",
        "panel": {"items": n, "panel_fingerprint": panel_fingerprint(reference.item_ids)},
        "protocol_fingerprint": reference.protocol_fingerprint,
        "scorer_version": reference.scorer_version,
        "lineage": lineage,
        "run_ids": {"reference": _required_run_id(reference.run_id), "candidate": _required_run_id(candidate.run_id)},
        "complete": complete,
        "answer_churn": churn,
        "correctness_changes": correctness,
        "delta_points": 100.0 * correctness["net"] / n if complete else None,
    }, differences


def describe_paired(
    reference: PairedArm,
    candidate: PairedArm,
    *,
    lineage: str = "unknown",
    focus_option: Optional[str] = None,
) -> Dict[str, Any]:
    """Report aggregate observations without running statistical tests or assigning a verdict.

    Missing items withhold the panel difference. Both-wrong counts include
    unchanged incorrect answers and invalid outputs on observed items.
    The result omits arm labels and selected options. Use public metadata
    for run IDs, protocol, scorer and any explicitly requested focus code.
    """
    if focus_option is not None and not (
        isinstance(focus_option, str) and len(focus_option) == 1 and "A" <= focus_option <= "Z"
    ):
        raise ValueError("focus_option must be a public choice code from A to Z")
    observed, _ = _paired_observations(reference, candidate, lineage, focus_option)
    return {
        "record_type": COUNTS_TYPE,
        **observed,
        "absolute": {"reference": reference._absolute_counts(), "candidate": candidate._absolute_counts()},
    }


def compare_paired(
    reference: PairedArm,
    candidate: PairedArm,
    *,
    margin_points: Optional[float] = None,
    margin_source: Optional[str] = None,
    comparisons: int = 1,
    alpha: float = DEFAULT_ALPHA,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    lineage: str = "unknown",
    focus_option: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare two arms on the same panel, protocol and scorer.

    Direction is candidate minus reference. Raises :class:`PairedInputError`
    on incompatible inputs. ``margin_points`` is the caller's practical margin
    in percentage points and requires ``margin_source``; without it the result
    can never be equivalence or a meaningful difference. ``comparisons`` > 1
    divides the detection threshold only (per-pair Bonferroni, never less
    conservative than Holm); it governs both detection claims,
    ``different_size_unresolved`` and ``different_meaningful``, and is recorded
    as ``detection_adjustment``. Use :func:`holm_adjusted_p` across pairs for
    the step-down version. The equivalence and margin checks use the
    unadjusted 1 - alpha interval.
    ``lineage`` records whether the two files' common source is verified,
    claimed or unknown; it never changes the label.
    """
    observed, differences = _paired_observations(reference, candidate, lineage, focus_option)
    if not (isinstance(alpha, float) and 0.0 < alpha < 0.5):
        raise ValueError("alpha must be a float between 0 and 0.5")
    if isinstance(comparisons, bool) or not isinstance(comparisons, int) or comparisons < 1:
        raise ValueError("comparisons must be a positive integer")
    if margin_points is not None:
        if isinstance(margin_points, bool) or not isinstance(margin_points, (int, float)):
            raise ValueError("margin_points must be a number")
        if not (math.isfinite(margin_points) and 0.0 < margin_points <= 100.0):
            raise ValueError("margin_points must be within (0, 100]")
        if not isinstance(margin_source, str) or not margin_source.strip():
            raise ValueError("a declared margin needs margin_source saying where it came from")
        margin_points = float(margin_points)
    elif margin_source is not None:
        raise ValueError("margin_source given without margin_points")
    n = observed["panel"]["items"]
    complete = observed["complete"]
    correctness = observed["correctness_changes"]
    churn = observed["answer_churn"]
    detection_alpha = alpha / comparisons
    notes: List[str] = []
    interval: Optional[Dict[str, Any]] = None
    p_value: Optional[float] = None
    if complete:
        p_value = mcnemar_exact_p(correctness["gains"], correctness["losses"])
        interval = combined_interval(differences, bootstrap=bootstrap, seed=seed, alpha=alpha)
    else:
        notes.append(
            "Withheld: %d items lack an observation in at least one arm. No interval, test or label "
            "is given and nothing is imputed. Churn and correctness counts cover only the items "
            "observed in both arms (marked partial) and are not a panel result." % churn["abstained_missing"]
        )
    bounds = tuple(interval["interval_points"]) if interval else None
    outcome, bound = classify(
        complete=complete,
        n=n,
        interval_points=bounds,
        mcnemar_p=p_value,
        margin_points=margin_points,
        detection_alpha=detection_alpha,
    )
    if (outcome == "equivalent_within_margin" and bounds is not None and p_value is not None
            and _detected(bounds, p_value, detection_alpha)):
        notes.append("A small difference was detected inside the margin.")
    if margin_points is None and complete:
        notes.append("No practical margin declared: equivalence and meaningful difference are unavailable.")
    if lineage != "verified":
        notes.append("Source lineage is %s: describe any difference as between these two files." % lineage)
    return {
        "record_type": RECORD_TYPE,
        **observed,
        "absolute": {"reference": reference.absolute(), "candidate": candidate.absolute()},
        "interval": interval,
        "mcnemar_exact_p": p_value,
        "detection_alpha": detection_alpha,
        "comparisons": comparisons,
        "detection_adjustment": {
            "method": "bonferroni_per_pair" if comparisons > 1 else "none",
            "comparisons": comparisons,
            "applies_to": ["different_size_unresolved", "different_meaningful"],
            "not_applied_to": ["equivalent_within_margin", "interval_points"],
        },
        "margin_points": margin_points,
        "margin_source": margin_source,
        "outcome": outcome,
        "unresolved_bound_points": bound,
        "policy": {
            "min_items": MIN_ITEMS,
            "margin_sample_factor": MARGIN_SAMPLE_FACTOR,
            "low_discordance": LOW_DISCORDANCE,
            "low_discordance_half_width_over_n": LOW_DISCORDANCE_HALF_WIDTH,
            "alpha": alpha,
            "bootstrap": bootstrap,
            "seed": seed,
            "interval_method": (
                "envelope(paired percentile bootstrap over items, Wald with 0.5 added to each "
                "discordant cell); widened to +/-3/n below 5 discordant items"
            ),
        },
        "notes": notes,
    }
