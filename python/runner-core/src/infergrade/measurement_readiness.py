"""Is this machine ready for this measurement? One pre-launch policy for capability and speed.

Capability and speed need different things from the host.

- Capability asks whether the answers are right. Runner's accounting protects that, not the host: generation is
  deterministic per request, and a request that stalls or fails is excluded as unscored, never marked wrong. Memory
  pressure here is a host-safety question. A warning level is recorded as a host fact and the run proceeds. Critical,
  or an unreadable level on a monitored host, defers before anything more is launched.
- Speed asks how fast it is, so contention changes the number itself. Warning, critical or an unreadable level on a
  monitored host defers the measurement before it starts. One reading after each measurement is recorded only. It
  can mark that measurement's timing as not verified. It never changes, withholds or rescores a result record.

Scope, stated plainly so nothing is over-claimed:

- Callers opt in explicitly (``run_infergrade(..., measurement_readiness=True)``). Only ``infergrade run`` and
  ``run-config`` do, because a deferral there can be continued on the same output with ``--resume``. Listener jobs
  (``start``, ``worker``, ``run-job``), ``benchmark-local`` and any other default caller keep the prior behavior: no
  reading, no deferral and no ``host_readiness`` record.
- Readings are checkpoints taken before work starts, plus one after each speed measurement. Nothing watches the host
  while a model runs and nothing is ever stopped mid-run.
- The only gating signal is the macOS kernel memory pressure level, read by ``speed_bench.capture_machine_state`` and
  classified by ``speed_bench.assess_readiness``, both reused unchanged. Free percentage, swap and power are recorded,
  never gated. There are no numeric thresholds here.
- A deferral launches nothing further and records no result. It is a host state, not a model outcome, and nothing is
  scored for it. Completed work stays on disk for resume.
- A reading cannot tell whether other apps or this run's own model caused the pressure. A reading taken just after
  the capability server stops may still reflect that model.
- A timing marked unverified stays local: ``progress.json`` is not part of an uploaded bundle.
- Non-macOS hosts give ``not_monitored``: recorded, never reported as passed. Simulated runs, container and cloud
  execution, and adapters other than native llama.cpp are outside this slice and are recorded as ``not_monitored``
  with the reason. ``unknown`` never proceeds on a monitored host.
- ``speed_bench`` keeps its own v1 checkpoint policy, including proceeding on an unreadable level. This module does
  not change it. ``speed_policy_agrees_with_speed_bench`` documents the one difference.
"""

from typing import Any, Callable, Dict, List, Optional

from infergrade.speed_bench import EXIT_DEFERRED, PRESSURE_LEVELS, assess_readiness

POLICY_ID = "measurement_readiness_checkpoints_v1"

CAPABILITY = "capability"
SPEED = "speed"
PURPOSES = (CAPABILITY, SPEED)
BEFORE = "before"
AFTER = "after"

# Decisions. Only READY means a normal reading was observed. None of the others is a pass.
READY = "ready"
PROCEED_RECORDED = "proceed_recorded"  # capability at warning: proceeds, recorded as a host fact
NOT_MONITORED = "not_monitored"  # no reading exists for this host or run: proceeds, never a pass
DEFER = "defer"  # nothing more launched, no result recorded, safe to retry
UNVERIFIED = "unverified"  # after a speed measurement: its timing is not verified as uncontended (recorded only)
PROCEEDS = frozenset((READY, PROCEED_RECORDED, NOT_MONITORED))

STATES = ("normal", "warning", "critical", "unknown", "not_monitored")

_BEFORE: Dict[str, Dict[str, str]] = {
    CAPABILITY: {"normal": READY, "warning": PROCEED_RECORDED, "critical": DEFER, "unknown": DEFER,
                 "not_monitored": NOT_MONITORED},
    SPEED: {"normal": READY, "warning": DEFER, "critical": DEFER, "unknown": DEFER,
            "not_monitored": NOT_MONITORED},
}
_AFTER: Dict[str, Dict[str, str]] = {
    SPEED: {"normal": READY, "warning": UNVERIFIED, "critical": UNVERIFIED, "unknown": UNVERIFIED,
            "not_monitored": NOT_MONITORED},
}

MONITORS = (
    "macOS kernel memory pressure level (kern.memorystatus_vm_pressure_level) before resolving the model file, "
    "before the first model load, and before and after each speed measurement",
    "memory free percentage, swap used and power source at each checkpoint (recorded only)",
)
NOT_MONITORED_SCOPE = (
    "pressure while a model is running (checkpoints only, no continuous monitoring)",
    "GPU memory, thermal state, swap growth or other processes",
    "memory pressure on Linux or Windows",
    "simulated runs, container and cloud execution, and adapters other than native llama.cpp",
)


def pressure_state(checkpoint: Any) -> str:
    """normal, warning, critical, unknown or not_monitored. Anything malformed is unknown, never normal."""
    if not isinstance(checkpoint, dict):
        return "unknown"
    pressure = checkpoint.get("pressure")
    if pressure == "normal":
        return "normal"
    if pressure == "not_monitored":
        return "not_monitored"
    if pressure == "elevated" and checkpoint.get("level") in ("warning", "critical"):
        return checkpoint["level"]
    return "unknown"


def decide(checkpoint: Any, purpose: str, when: str = BEFORE) -> Dict[str, str]:
    """The decision for one checkpoint and the measurement it gates. Raises ValueError for an unsupported pair."""
    table = (_BEFORE if when == BEFORE else _AFTER if when == AFTER else {}).get(purpose)
    if table is None:
        raise ValueError("No readiness policy for %s %s a measurement." % (purpose, when))
    state = pressure_state(checkpoint)
    return {"purpose": purpose, "when": when, "pressure_state": state, "decision": table[state],
            "reason": "pressure_%s" % state}


def speed_policy_agrees_with_speed_bench(checkpoint: Any) -> bool:
    """True when this policy and the speed bench's v1 checkpoint make the same launch decision.

    The speed bench defers only on an explicit warning or critical level. This policy also defers on an unreadable
    level. That is the only difference, and it is deliberate: the speed bench's semantics are not changed here.
    """
    bench_defers = isinstance(checkpoint, dict) and checkpoint.get("pressure") == "elevated"
    return bench_defers == (decide(checkpoint, SPEED)["decision"] == DEFER)


class MeasurementDeferred(RuntimeError):
    """A readiness checkpoint deferred the next measurement. Nothing more was launched. Not a model result."""

    exit_code = EXIT_DEFERRED

    def __init__(self, message: str, checkpoint: Dict[str, Any]):
        super().__init__(message)
        self.checkpoint = dict(checkpoint)


_STAGES = {
    "before_artifact_resolution": "before resolving the model file",
    "before_model_load": "before loading the model",
    "before_measurement": "before measuring speed profile %s",
    "after_measurement": "after measuring speed profile %s",
}


def _where(checkpoint: Dict[str, Any]) -> str:
    phrase = _STAGES.get(checkpoint.get("stage"), str(checkpoint.get("stage")))
    return phrase % checkpoint.get("profile") if "%s" in phrase else phrase


_RETRY = ("This reading cannot tell whether other apps or this run's own model caused the pressure. Close "
          "memory-heavy apps and retry when pressure is normal. Resuming the same output reuses completed stages and "
          "checkpointed capability answers when their inputs match.")


def explain(checkpoint: Dict[str, Any], speed_follows: bool = False) -> Optional[str]:
    """A plain message for a checkpoint that is not simply ready. None when there is nothing to say."""
    decision, state, where = checkpoint.get("decision"), checkpoint.get("pressure_state"), _where(checkpoint)
    if decision == READY:
        return None
    if decision == NOT_MONITORED:
        reason = checkpoint.get("not_monitored_reason")
        if reason:
            return None  # outside this slice by design (simulated, container, cloud or fake); recorded in progress
        return ("Memory pressure is not monitored on this platform %s. Host readiness is unverified, not passed."
                % where)
    if decision == PROCEED_RECORDED:
        text = ("macOS reports warning memory pressure %s. Capability proceeds: answers do not depend on timing, "
                "and a request that fails is excluded as unscored, never marked wrong. Timing from this phase is "
                "not speed evidence." % where)
        if speed_follows:
            text += (" Speed profiles are checked again before measurement and are deferred if pressure is still "
                     "elevated.")
        return text
    if decision == UNVERIFIED:
        observed = ("macOS memory pressure could not be read" if state == "unknown"
                    else "macOS reports %s memory pressure" % state)
        return ("%s %s. Its timing is not verified as uncontended. The recorded result is unchanged; this note is "
                "in progress.json." % (observed[0].upper() + observed[1:], where))
    if decision == DEFER:
        if state == "unknown":
            observed = ("macOS memory pressure could not be read, so readiness is unknown, not passed. Check that "
                        "`sysctl -n kern.memorystatus_vm_pressure_level` prints 1, 2 or 4")
        else:
            observed = "macOS reports %s memory pressure" % state
            if checkpoint.get("purpose") == SPEED:
                observed += ", which would slow the timing"
        return ("Deferred %s: %s. Nothing more was launched and nothing was scored. This is a host state, not a "
                "model result. %s" % (where, observed, _RETRY))
    return None


class RunReadiness:
    """Checkpoints for one run attempt, kept with earlier attempts' checkpoints for resume.

    sample: returns a machine-state dict in the shape of ``speed_bench.capture_machine_state``. Pass None with
    ``not_monitored_reason`` when the run is outside this slice; checkpoints are then recorded without sampling.
    """

    def __init__(self, sample: Optional[Callable[[], Any]], not_monitored_reason: Optional[str] = None,
                 prior: Any = None):
        if sample is None and not not_monitored_reason:
            raise ValueError("A run without a sampler needs a not_monitored_reason.")
        self.sample = sample
        self.not_monitored_reason = None if sample is not None else not_monitored_reason
        earlier = prior.get("checkpoints") if isinstance(prior, dict) and prior.get("policy") == POLICY_ID else None
        self.earlier: List[Dict[str, Any]] = [dict(c) for c in earlier or [] if isinstance(c, dict)]
        attempts = [c.get("attempt") for c in self.earlier]
        self.attempt = 1 + max([a for a in attempts if type(a) is int and a > 0] or [0])
        self.checkpoints: List[Dict[str, Any]] = []

    def check(self, stage: str, purpose: str, when: str = BEFORE, **where: Any) -> Dict[str, Any]:
        """Take one reading, classify it, decide, record it and return the checkpoint. Never raises for a sample."""
        if self.sample is None:
            checkpoint: Dict[str, Any] = {"stage": stage, "pressure": "not_monitored",
                                          "not_monitored_reason": self.not_monitored_reason}
        else:
            try:
                state = self.sample()
            except Exception:  # noqa: BLE001 - an unreadable sample is unknown, never a pass or a crash
                state = None
            previous = next((c for c in reversed(self.checkpoints) if "memory_free_percent" in c), None)
            checkpoint = assess_readiness(state, stage, previous)
        checkpoint.update(where)
        checkpoint.update(decide(checkpoint, purpose, when))
        checkpoint["attempt"] = self.attempt
        self.checkpoints.append(checkpoint)
        return checkpoint

    def gate(self, stage: str, purpose: str, when: str = BEFORE, speed_follows: bool = False,
             **where: Any) -> Dict[str, Any]:
        """Check, then raise MeasurementDeferred on a deferral. Returns the checkpoint with any message to show."""
        checkpoint = self.check(stage, purpose, when, **where)
        message = explain(checkpoint, speed_follows=speed_follows and purpose == CAPABILITY)
        if checkpoint["decision"] == DEFER:
            raise MeasurementDeferred(message or "Deferred %s." % _where(checkpoint), checkpoint)
        if checkpoint["decision"] == NOT_MONITORED and len(self.checkpoints) > 1:
            message = None  # said once per attempt; every checkpoint is still recorded
        return dict(checkpoint, message=message) if message else checkpoint

    def to_dict(self) -> Dict[str, Any]:
        return {"policy": POLICY_ID, "checkpoints": self.earlier + self.checkpoints,
                "monitors": list(MONITORS), "not_monitored": list(NOT_MONITORED_SCOPE),
                "pressure_levels": {str(k): v for k, v in sorted(PRESSURE_LEVELS.items())}}
