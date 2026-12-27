"""Deterministic synthetic scheduling verifier for Gate 1 semantic tests.

IMPORTANT: This module verifies scheduling model semantics ONLY (Gate 1).
All synthetic durations passed in unit tests are explicitly HYPOTHETICAL and
do NOT represent empirical clinical timing or validated clinical safety.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Pathway = Literal["GA", "NEURAXIAL"]
RoomState = Literal["READY", "ACTIVE", "RESET", "VERIFY", "NOT_READY"]
RecoveryStatus = Literal[
    "FULL_RECOVERY", "PARTIAL_RECOVERY", "NOT_RECOVERED", "UNKNOWN", "INAPPLICABLE"
]


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    function_id: str  # Normalized baseline clinical function (prevents subtask inflation)
    duration: float  # Hypothetical synthetic minutes
    role: str
    worker_id: str | None = None  # Specific staff member if exclusive
    prerequisites: tuple[str, ...] = ()
    release_time: float = 0.0
    deadline: float | None = None  # Hard clinical deadline (e.g. pre-incision)
    mandatory_safety: bool = False
    is_patient_dependent: bool = True
    requires_recheck_if_changed: bool = False
    recheck_task_id: str | None = None
    recheck_before_task_id: str | None = None  # Intervention that recheck must finish before
    requires_room_ready: bool = False
    requires_rfid: bool = False
    requires_stock: bool = False
    excluded_unvalidated: bool = False


@dataclass(frozen=True)
class ScenarioState:
    scenario_id: str
    t_decision: float = 0.0
    pre_alert_available: bool = False
    admissible_pathway: Pathway = "GA"
    baseline_delivery_time: float = 10.0  # P1 reference T_delivery
    clinical_state_changed_at: float | None = None
    room_state: RoomState = "READY"
    staff_available: dict[str, int] = field(default_factory=dict)
    rfid_operational: bool = True
    stock_available: bool = True
    applicable_functions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScheduledTask:
    task_id: str
    start: float
    end: float
    role: str
    worker_id: str


@dataclass
class EvaluationResult:
    feasible: bool
    violations: list[str]
    t_delivery: float
    delta_t: float
    delay_category: Literal["IMPROVEMENT", "EXACT_ZERO_DELAY", "POSITIVE_DELAY"]
    function_statuses: dict[str, RecoveryStatus]
    recovered_function_count: int
    applicable_function_count: int
    recovery_fraction: float | None
    total_person_minutes: float
    peak_demand_by_role: dict[str, int]
    overloaded_minutes_by_role: dict[str, float]
    max_simultaneous_overlap: int


def evaluate_schedule(
    scenario: ScenarioState,
    tasks: dict[str, TaskSpec],
    schedule: dict[str, ScheduledTask],
    delivery_task_id: str,
    chosen_pathway: Pathway,
    enforce_zero_delay: bool = True,
) -> EvaluationResult:
    """Verify a proposed schedule against all Gate 1 clinical & mathematical hard constraints."""
    violations: list[str] = []
    task_violations: dict[str, list[str]] = {}

    def record_violation(msg: str, *tids: str) -> None:
        violations.append(msg)
        for t in tids:
            task_violations.setdefault(t, []).append(msg)

    # C03: Clinical pathway admissibility — solver cannot alter GA vs neuraxial
    if chosen_pathway != scenario.admissible_pathway:
        record_violation(
            f"C03_PATHWAY_VIOLATION: chosen={chosen_pathway} != admissible={scenario.admissible_pathway}"
        )

    # Check hard-excluded unvalidated procedures (C10)
    for tid in schedule:
        if tid not in tasks:
            record_violation(f"UNKNOWN_TASK: {tid}", tid)
            continue
        if tasks[tid].excluded_unvalidated:
            record_violation(f"C10_EXCLUDED_UNVALIDATED_TASK: {tid}", tid)

    # Mandatory safety tasks must be scheduled and valid (C02)
    for tid, spec in tasks.items():
        if spec.mandatory_safety and tid not in schedule:
            record_violation(f"C02_MANDATORY_SAFETY_OMITTED: {tid}", tid)

    # Individual task timing, duration, causality, readiness, prerequisites, deadlines
    for tid, st in schedule.items():
        if tid not in tasks:
            continue
        spec = tasks[tid]
        # Non-preemptive exact duration check
        if abs((st.end - st.start) - spec.duration) > 1e-9:
            record_violation(
                f"DURATION_MISMATCH: {tid} scheduled={st.end - st.start:.3f} != spec={spec.duration:.3f}",
                tid,
            )
        if st.start < spec.release_time - 1e-9:
            record_violation(
                f"RELEASE_TIME_VIOLATION: {tid} start={st.start} < release={spec.release_time}",
                tid,
            )

        # C07: Non-anticipatory causality in sudden emergency
        if not scenario.pre_alert_available and spec.is_patient_dependent:
            if st.start < scenario.t_decision - 1e-9:
                record_violation(
                    f"C07_CAUSALITY_VIOLATION: {tid} starts at {st.start} before t_decision={scenario.t_decision} without pre-alert",
                    tid,
                )

        # C05: Hard clinical deadline
        if spec.deadline is not None and st.end > spec.deadline + 1e-9:
            record_violation(
                f"C05_DEADLINE_VIOLATION: {tid} ends at {st.end} > deadline={spec.deadline}",
                tid,
            )

        # Prerequisites (C02)
        for pre in spec.prerequisites:
            if pre not in schedule:
                record_violation(f"C02_PREREQUISITE_MISSING: {tid} requires {pre}", tid)
            elif schedule[pre].end > st.start + 1e-9:
                record_violation(
                    f"C02_PREREQUISITE_ORDER: {tid} starts at {st.start} before {pre} ends at {schedule[pre].end}",
                    tid,
                )

        # C08: Readiness state checks
        if spec.requires_room_ready and scenario.room_state != "READY":
            record_violation(f"C08_ROOM_NOT_READY: {tid} requires READY, got {scenario.room_state}", tid)
        if spec.requires_rfid and not scenario.rfid_operational:
            record_violation(f"C08_RFID_FAILED: {tid} requires operational RFID", tid)
        if spec.requires_stock and not scenario.stock_available:
            record_violation(f"C08_STOCK_MISSING: {tid} requires available stock", tid)

        # Role qualification & availability
        if st.role != spec.role:
            record_violation(
                f"C04_ROLE_MISMATCH: {tid} scheduled role={st.role} != required={spec.role}",
                tid,
            )
        if scenario.staff_available.get(st.role, 0) <= 0:
            record_violation(f"C08_STAFF_UNAVAILABLE: role={st.role} capacity=0 for {tid}", tid)

    # C04: Exclusive worker overlap check (same worker cannot execute 2 tasks simultaneously)
    by_worker: dict[str, list[ScheduledTask]] = {}
    for st in schedule.values():
        by_worker.setdefault(st.worker_id, []).append(st)
    for wid, wtasks in by_worker.items():
        wtasks_sorted = sorted(wtasks, key=lambda x: (x.start, x.end))
        for a, b in zip(wtasks_sorted, wtasks_sorted[1:]):
            if a.end > b.start + 1e-9:
                record_violation(
                    f"C04_WORKER_CONFLICT: worker={wid} overlaps {a.task_id}[{a.start},{a.end}] and {b.task_id}[{b.start},{b.end}]",
                    a.task_id,
                    b.task_id,
                )

    # Role capacity & attention/workload proxies across event timepoints
    timepoints = sorted({t for st in schedule.values() for t in (st.start, st.end)})
    peak_demand_by_role: dict[str, int] = {}
    overloaded_minutes_by_role: dict[str, float] = {}
    max_simultaneous_overlap = 0

    for t0, t1 in zip(timepoints, timepoints[1:]):
        if t1 <= t0:
            continue
        mid = 0.5 * (t0 + t1)
        active = [st for st in schedule.values() if st.start <= mid < st.end]
        max_simultaneous_overlap = max(max_simultaneous_overlap, len(active))
        role_counts: dict[str, int] = {}
        for st in active:
            role_counts[st.role] = role_counts.get(st.role, 0) + 1
        for role, cnt in role_counts.items():
            peak_demand_by_role[role] = max(peak_demand_by_role.get(role, 0), cnt)
            cap = scenario.staff_available.get(role, 0)
            if cnt > cap:
                overloaded_minutes_by_role[role] = overloaded_minutes_by_role.get(role, 0.0) + (cnt - cap) * (t1 - t0)
                active_role_tids = [st.task_id for st in active if st.role == role]
                record_violation(
                    f"C04_ROLE_CAPACITY_EXCEEDED: role={role} demand={cnt} > capacity={cap} on [{t0},{t1}]",
                    *active_role_tids,
                )

    total_person_minutes = sum(st.end - st.start for st in schedule.values())

    # Delivery time & DeltaT
    if delivery_task_id not in schedule:
        violations.append(f"DELIVERY_TASK_MISSING: {delivery_task_id}")
        t_delivery = float("inf")
    else:
        t_delivery = schedule[delivery_task_id].end
    delta_t = t_delivery - scenario.baseline_delivery_time

    if abs(delta_t) <= 1e-9:
        delay_category: Literal["IMPROVEMENT", "EXACT_ZERO_DELAY", "POSITIVE_DELAY"] = "EXACT_ZERO_DELAY"
    elif delta_t < 0:
        delay_category = "IMPROVEMENT"
    else:
        delay_category = "POSITIVE_DELAY"
        if enforce_zero_delay:
            violations.append(
                f"C01_POSITIVE_DELAY: DeltaT={delta_t:+.3f} min (T_delivery={t_delivery:.3f} > P1={scenario.baseline_delivery_time:.3f})"
            )

    # Function recovery (C11: non-inflatable; C06: expiry & mandatory recheck)
    func_statuses: dict[str, RecoveryStatus] = {}
    for fid in scenario.applicable_functions:
        ftasks = [spec for spec in tasks.values() if spec.function_id == fid and not spec.excluded_unvalidated]
        if not ftasks:
            func_statuses[fid] = "INAPPLICABLE"
            continue
        scheduled_ftasks = [spec for spec in ftasks if spec.task_id in schedule]
        if not scheduled_ftasks:
            func_statuses[fid] = "NOT_RECOVERED"
            continue

        # Check readiness/expiry/recheck/per-task constraint validity for this function ONLY
        readiness_invalid = False
        recheck_missing = False
        for spec in scheduled_ftasks:
            st = schedule[spec.task_id]
            if (
                (spec.requires_room_ready and scenario.room_state != "READY")
                or (spec.requires_rfid and not scenario.rfid_operational)
                or (spec.requires_stock and not scenario.stock_available)
            ):
                readiness_invalid = True
            if (
                spec.requires_recheck_if_changed
                and scenario.clinical_state_changed_at is not None
                and st.end <= scenario.clinical_state_changed_at
            ):
                rc_id = spec.recheck_task_id
                gate_tid = spec.recheck_before_task_id or delivery_task_id
                if not rc_id or rc_id not in schedule or schedule[rc_id].start < scenario.clinical_state_changed_at - 1e-9:
                    recheck_missing = True
                    record_violation(
                        f"C06_EXPIRED_INFO_NO_RECHECK: {spec.task_id} ended at {st.end} <= change at {scenario.clinical_state_changed_at} without valid recheck {rc_id}",
                        spec.task_id,
                    )
                elif gate_tid in schedule and schedule[rc_id].end > schedule[gate_tid].start + 1e-9:
                    recheck_missing = True
                    record_violation(
                        f"C06_RECHECK_AFTER_INTERVENTION: recheck {rc_id} ends at {schedule[rc_id].end} > {gate_tid} start {schedule[gate_tid].start}",
                        spec.task_id,
                        rc_id,
                    )

        valid_scheduled_ftasks = [
            spec for spec in scheduled_ftasks if not task_violations.get(spec.task_id)
        ]

        if readiness_invalid:
            func_statuses[fid] = "UNKNOWN"
        elif recheck_missing or not valid_scheduled_ftasks:
            func_statuses[fid] = "NOT_RECOVERED"
        elif len(valid_scheduled_ftasks) == len(ftasks):
            func_statuses[fid] = "FULL_RECOVERY"
        else:
            func_statuses[fid] = "PARTIAL_RECOVERY"

    # C11: count each recovered baseline function AT MOST ONCE regardless of subtask count
    recovered_count = sum(1 for st in func_statuses.values() if st == "FULL_RECOVERY")
    applicable_count = sum(1 for st in func_statuses.values() if st != "INAPPLICABLE")
    recovery_fraction = (recovered_count / applicable_count) if applicable_count > 0 else None

    return EvaluationResult(
        feasible=len(violations) == 0,
        violations=violations,
        t_delivery=t_delivery,
        delta_t=delta_t,
        delay_category=delay_category,
        function_statuses=func_statuses,
        recovered_function_count=recovered_count,
        applicable_function_count=applicable_count,
        recovery_fraction=recovery_fraction,
        total_person_minutes=total_person_minutes,
        peak_demand_by_role=peak_demand_by_role,
        overloaded_minutes_by_role=overloaded_minutes_by_role,
        max_simultaneous_overlap=max_simultaneous_overlap,
    )
