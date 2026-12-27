"""Gate 1 synthetic deterministic scheduling unit tests (12 required cases + manual oracle).

ALL DURATIONS IN THIS FILE ARE EXPLICITLY HYPOTHETICAL SYNTHETIC TEST VALUES.
They verify model semantics ONLY and MUST NOT be generalized to clinical patients.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cat1_redesign.scheduler import (
    ScenarioState,
    ScheduledTask,
    TaskSpec,
    evaluate_schedule,
)


def _base_tasks_transfer_and_delivery() -> dict[str, TaskSpec]:
    # HYPOTHETICAL SYNTHETIC DURATIONS: transfer=5.0 min, induction=3.0 min, incision_to_birth=2.0 min -> P1=10.0 min
    return {
        "TRANSFER": TaskSpec("TRANSFER", "F02", 5.0, role="TRANSPORT_ESCORT", mandatory_safety=True),
        "INDUCTION": TaskSpec("INDUCTION", "F13", 3.0, role="ANAESTHETIST", prerequisites=("TRANSFER",), mandatory_safety=True),
        "DELIVERY": TaskSpec("DELIVERY", "F_DELIV", 2.0, role="SURGEON", prerequisites=("INDUCTION",), mandatory_safety=True),
    }


def test_01_parallel_transfer_and_independent_hand_antisepsis_zero_delay() -> None:
    """Case 1: 5-min transfer + independent 3-min surgical hand antisepsis on separate role -> +0 min, +1 recovered function."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["SCRUB"] = TaskSpec("SCRUB", "F03", 3.0, role="SURGEON", is_patient_dependent=False, deadline=8.0)
    tasks["DELIVERY"] = TaskSpec("DELIVERY", "F_DELIV", 2.0, role="SURGEON", prerequisites=("INDUCTION", "SCRUB"), mandatory_safety=True)

    scenario = ScenarioState(
        scenario_id="SYN01_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1},
        applicable_functions=("F03",),
    )
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "SCRUB": ScheduledTask("SCRUB", 0.0, 3.0, "SURGEON", "surgeon_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA")
    assert res.feasible is True
    assert res.delta_t == 0.0
    assert res.delay_category == "EXACT_ZERO_DELAY"
    assert res.recovered_function_count == 1
    assert res.recovery_fraction == 1.0


def test_02_shared_required_resource_prevents_false_concurrency() -> None:
    """Case 2: Same tasks when surgeon MUST escort patient (e.g., manual cord elevation) -> false concurrency rejected."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["TRANSFER"] = TaskSpec("TRANSFER", "F02", 5.0, role="SURGEON", mandatory_safety=True)
    tasks["SCRUB"] = TaskSpec("SCRUB", "F03", 3.0, role="SURGEON", is_patient_dependent=False, deadline=8.0)

    scenario = ScenarioState(
        scenario_id="SYN02_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"ANAESTHETIST": 1, "SURGEON": 1},
        applicable_functions=("F03",),
    )
    # Attempt illegal simultaneous execution by surgeon_1
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "SURGEON", "surgeon_1"),
        "SCRUB": ScheduledTask("SCRUB", 0.0, 3.0, "SURGEON", "surgeon_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA")
    assert res.feasible is False
    assert any("C04_WORKER_CONFLICT" in v for v in res.violations)
    assert res.function_statuses["F03"] == "NOT_RECOVERED"


def test_03_individually_feasible_tasks_fail_jointly_on_single_worker() -> None:
    """Case 3: Two tasks each individually feasible in 5-min window (3 min + 3 min) fail jointly on 1 worker."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["COUNT"] = TaskSpec("COUNT", "F06", 3.0, role="OR_NURSE", is_patient_dependent=False, deadline=5.0)
    tasks["WARM_PREP"] = TaskSpec("WARM_PREP", "F14", 3.0, role="OR_NURSE", is_patient_dependent=False, deadline=5.0)

    scenario = ScenarioState(
        scenario_id="SYN03_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1, "OR_NURSE": 1},
        applicable_functions=("F06", "F14"),
    )
    # Individually feasible: COUNT alone [0,3] fits in [0,5]
    sched_single = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "COUNT": ScheduledTask("COUNT", 0.0, 3.0, "OR_NURSE", "nurse_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res_single = evaluate_schedule(scenario, tasks, sched_single, "DELIVERY", "GA")
    assert res_single.feasible is True and res_single.recovered_function_count == 1

    # Jointly attempted sequentially on single nurse_1: ends at 6.0 > deadline 5.0 -> FAILS
    sched_joint = {
        **sched_single,
        "WARM_PREP": ScheduledTask("WARM_PREP", 3.0, 6.0, "OR_NURSE", "nurse_1"),
    }
    res_joint = evaluate_schedule(scenario, tasks, sched_joint, "DELIVERY", "GA")
    assert res_joint.feasible is False
    assert any("C05_DEADLINE_VIOLATION" in v for v in res_joint.violations)
    # Unrelated deadline violation on F14 must NOT downgrade compliant F06, and violated F14 is NOT_RECOVERED
    assert res_joint.function_statuses["F06"] == "FULL_RECOVERY"
    assert res_joint.function_statuses["F14"] == "NOT_RECOVERED"


def test_04_durations_exceed_slack_reports_positive_delay() -> None:
    """Case 4: When task duration exceeds slack, report positive added delay transparently."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["SCRUB"] = TaskSpec("SCRUB", "F03", 9.0, role="SURGEON", is_patient_dependent=False)
    tasks["DELIVERY"] = TaskSpec("DELIVERY", "F_DELIV", 2.0, role="SURGEON", prerequisites=("INDUCTION", "SCRUB"), mandatory_safety=True)

    scenario = ScenarioState(
        scenario_id="SYN04_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1},
        applicable_functions=("F03",),
    )
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "SCRUB": ScheduledTask("SCRUB", 0.0, 9.0, "SURGEON", "surgeon_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 9.0, 11.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA", enforce_zero_delay=True)
    assert res.feasible is False
    assert res.delta_t == 1.0
    assert res.delay_category == "POSITIVE_DELAY"
    assert any("C01_POSITIVE_DELAY" in v for v in res.violations)


def test_05_pre_incision_deadline_cannot_be_shifted_after_incision() -> None:
    """Case 5: Task with true pre-incision deadline (e.g. time-out) cannot shift after incision."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["TIMEOUT"] = TaskSpec("TIMEOUT", "F05", 0.5, role="OR_NURSE", deadline=8.0)

    scenario = ScenarioState(
        scenario_id="SYN05_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1, "OR_NURSE": 1},
        applicable_functions=("F05",),
    )
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
        "TIMEOUT": ScheduledTask("TIMEOUT", 10.0, 10.5, "OR_NURSE", "nurse_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA")
    assert res.feasible is False
    assert any("C05_DEADLINE_VIOLATION" in v for v in res.violations)


def test_06_early_info_expires_and_requires_mandatory_recheck() -> None:
    """Case 6: Anticipatory info obtained before clinical state change expires -> mandatory final recheck."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["PRE_HANDOVER"] = TaskSpec(
        "PRE_HANDOVER", "F01", 2.0, role="MIDWIFE",
        release_time=-10.0, requires_recheck_if_changed=True,
        recheck_task_id="DELTA_RECHECK", recheck_before_task_id="INDUCTION",
    )
    tasks["DELTA_RECHECK"] = TaskSpec("DELTA_RECHECK", "F01", 0.5, role="MIDWIFE", prerequisites=("PRE_HANDOVER",))

    scenario = ScenarioState(
        scenario_id="SYN06_HYPOTHETICAL",
        t_decision=0.0,
        pre_alert_available=True,
        baseline_delivery_time=10.0,
        clinical_state_changed_at=-1.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1, "MIDWIFE": 1},
        applicable_functions=("F01",),
    )
    # Without recheck -> fails C06
    sched_no_recheck = {
        "PRE_HANDOVER": ScheduledTask("PRE_HANDOVER", -5.0, -3.0, "MIDWIFE", "mw_2"),
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res_fail = evaluate_schedule(scenario, tasks, sched_no_recheck, "DELIVERY", "GA")
    assert res_fail.feasible is False
    assert any("C06_EXPIRED_INFO_NO_RECHECK" in v for v in res_fail.violations)
    assert res_fail.function_statuses["F01"] == "NOT_RECOVERED"

    # Recheck finishing AFTER induction starts (5.5 > 5.0) -> fails C06_RECHECK_AFTER_INTERVENTION
    sched_late_recheck = {
        **sched_no_recheck,
        "DELTA_RECHECK": ScheduledTask("DELTA_RECHECK", 5.0, 5.5, "MIDWIFE", "mw_2"),
    }
    res_late = evaluate_schedule(scenario, tasks, sched_late_recheck, "DELIVERY", "GA")
    assert res_late.feasible is False
    assert any("C06_RECHECK_AFTER_INTERVENTION" in v for v in res_late.violations)
    assert res_late.function_statuses["F01"] == "NOT_RECOVERED"

    # With post-change recheck finishing BEFORE induction starts ([4.5, 5.0] <= 5.0) -> passes and recovers F01
    sched_with_recheck = {
        **sched_no_recheck,
        "DELTA_RECHECK": ScheduledTask("DELTA_RECHECK", 4.5, 5.0, "MIDWIFE", "mw_2"),
    }
    res_ok = evaluate_schedule(scenario, tasks, sched_with_recheck, "DELIVERY", "GA")
    assert res_ok.feasible is True
    assert res_ok.function_statuses["F01"] == "FULL_RECOVERY"


def test_07_sudden_emergency_forbids_fictional_pre_alert_lead_time() -> None:
    """Case 7: Sudden emergency (pre_alert_available=False) rejects patient-dependent task before t_decision."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["PRE_HANDOVER"] = TaskSpec("PRE_HANDOVER", "F01", 2.0, role="MIDWIFE", release_time=-10.0, is_patient_dependent=True)

    scenario = ScenarioState(
        scenario_id="SYN07_HYPOTHETICAL",
        t_decision=0.0,
        pre_alert_available=False,  # Sudden unheralded emergency
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1, "MIDWIFE": 1},
        applicable_functions=("F01",),
    )
    sched = {
        "PRE_HANDOVER": ScheduledTask("PRE_HANDOVER", -5.0, -3.0, "MIDWIFE", "mw_2"),
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA")
    assert res.feasible is False
    assert any("C07_CAUSALITY_VIOLATION" in v for v in res.violations)
    assert res.function_statuses["F01"] == "NOT_RECOVERED"


def test_08_unavailable_staff_occupied_or_rfid_failure_missing_stock() -> None:
    """Case 8: Invalid readiness states (occupied OR, RFID failure, missing stock, missing staff) fail safely -> UNKNOWN."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["RFID_COUNT"] = TaskSpec(
        "RFID_COUNT", "F06", 2.0, role="OR_NURSE", is_patient_dependent=False,
        requires_room_ready=True, requires_rfid=True, requires_stock=True,
    )
    scenario = ScenarioState(
        scenario_id="SYN08_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        room_state="NOT_READY",
        rfid_operational=False,
        stock_available=False,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1, "OR_NURSE": 0},
        applicable_functions=("F06",),
    )
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "RFID_COUNT": ScheduledTask("RFID_COUNT", 0.0, 2.0, "OR_NURSE", "nurse_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA")
    assert res.feasible is False
    assert res.function_statuses["F06"] == "UNKNOWN"
    for code in ("C08_ROOM_NOT_READY", "C08_RFID_FAILED", "C08_STOCK_MISSING", "C08_STAFF_UNAVAILABLE"):
        assert any(code in v for v in res.violations)


def test_09_same_person_time_different_peak_workload_and_overlap() -> None:
    """Case 9: Identical total person-minutes with distinct peak role demand & simultaneous overlap."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["PREP_A"] = TaskSpec("PREP_A", "F06", 2.0, role="OR_NURSE", is_patient_dependent=False)
    tasks["PREP_B"] = TaskSpec("PREP_B", "F14", 2.0, role="OR_NURSE", is_patient_dependent=False)

    scenario = ScenarioState(
        scenario_id="SYN09_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1, "OR_NURSE": 2},
        applicable_functions=("F06", "F14"),
    )
    # Schedule A: staggered (peak OR_NURSE=1, max overlap=2)
    sched_staggered = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "PREP_A": ScheduledTask("PREP_A", 0.0, 2.0, "OR_NURSE", "nurse_1"),
        "PREP_B": ScheduledTask("PREP_B", 2.0, 4.0, "OR_NURSE", "nurse_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    # Schedule B: overlapping (peak OR_NURSE=2, max overlap=3)
    sched_peak = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "PREP_A": ScheduledTask("PREP_A", 0.0, 2.0, "OR_NURSE", "nurse_1"),
        "PREP_B": ScheduledTask("PREP_B", 0.0, 2.0, "OR_NURSE", "nurse_2"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    r_stag = evaluate_schedule(scenario, tasks, sched_staggered, "DELIVERY", "GA")
    r_peak = evaluate_schedule(scenario, tasks, sched_peak, "DELIVERY", "GA")
    assert r_stag.feasible and r_peak.feasible
    assert r_stag.total_person_minutes == r_peak.total_person_minutes == 14.0
    assert r_stag.peak_demand_by_role["OR_NURSE"] == 1
    assert r_peak.peak_demand_by_role["OR_NURSE"] == 2
    assert r_stag.max_simultaneous_overlap < r_peak.max_simultaneous_overlap


def test_10_decomposition_cannot_inflate_recovered_function_count() -> None:
    """Case 10: Splitting F06 into 3 subtasks still counts as at most 1 recovered clinical function."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["F06_SUB1"] = TaskSpec("F06_SUB1", "F06", 1.0, role="OR_NURSE", is_patient_dependent=False)
    tasks["F06_SUB2"] = TaskSpec("F06_SUB2", "F06", 1.0, role="OR_NURSE", prerequisites=("F06_SUB1",), is_patient_dependent=False)
    tasks["F06_SUB3"] = TaskSpec("F06_SUB3", "F06", 1.0, role="OR_NURSE", prerequisites=("F06_SUB2",), is_patient_dependent=False)

    scenario = ScenarioState(
        scenario_id="SYN10_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1, "OR_NURSE": 1},
        applicable_functions=("F06",),
    )
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "F06_SUB1": ScheduledTask("F06_SUB1", 0.0, 1.0, "OR_NURSE", "nurse_1"),
        "F06_SUB2": ScheduledTask("F06_SUB2", 1.0, 2.0, "OR_NURSE", "nurse_1"),
        "F06_SUB3": ScheduledTask("F06_SUB3", 2.0, 3.0, "OR_NURSE", "nurse_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA")
    assert res.feasible is True
    assert res.recovered_function_count == 1  # NOT 3
    assert res.applicable_function_count == 1
    assert res.recovery_fraction == 1.0


def test_11_solver_cannot_switch_clinical_pathway_for_time() -> None:
    """Case 11: Clinical pathway (GA vs neuraxial) cannot be altered purely by solver without clinical admissibility."""
    tasks = _base_tasks_transfer_and_delivery()
    scenario = ScenarioState(
        scenario_id="SYN11_HYPOTHETICAL",
        admissible_pathway="NEURAXIAL",  # e.g., predicted difficult airway where regional is clinically indicated
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1},
        applicable_functions=(),
    )
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", chosen_pathway="GA")
    assert res.feasible is False
    assert any("C03_PATHWAY_VIOLATION" in v for v in res.violations)


def test_12_recovery_never_violates_mandatory_safety_or_delays_urgent_treatment() -> None:
    """Case 12: Recovery cannot bypass mandatory safety prerequisites (e.g., allergy check before antibiotic) or use excluded hypotheses."""
    tasks = _base_tasks_transfer_and_delivery()
    tasks["ALLERGY_CHECK"] = TaskSpec("ALLERGY_CHECK", "F04", 0.5, role="ANAESTHETIST", mandatory_safety=True)
    tasks["ANTIBIOTIC"] = TaskSpec("ANTIBIOTIC", "F11", 1.0, role="ANAESTHETIST", prerequisites=("ALLERGY_CHECK",), deadline=8.0)
    tasks["EXCLUDED_SUPRAPUBIC"] = TaskSpec("EXCLUDED_SUPRAPUBIC", "F09", 1.0, role="SURGEON", excluded_unvalidated=True)

    scenario = ScenarioState(
        scenario_id="SYN12_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        staff_available={"TRANSPORT_ESCORT": 1, "ANAESTHETIST": 1, "SURGEON": 1},
        applicable_functions=("F04", "F11"),
    )
    # Attempt antibiotic WITHOUT mandatory allergy check + include excluded procedure
    sched_bad = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 5.0, "TRANSPORT_ESCORT", "midwife_1"),
        "ANTIBIOTIC": ScheduledTask("ANTIBIOTIC", 4.0, 5.0, "ANAESTHETIST", "anaes_1"),
        "EXCLUDED_SUPRAPUBIC": ScheduledTask("EXCLUDED_SUPRAPUBIC", 5.0, 6.0, "SURGEON", "surgeon_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched_bad, "DELIVERY", "GA")
    assert res.feasible is False
    assert any("C02_MANDATORY_SAFETY_OMITTED" in v for v in res.violations)
    assert any("C02_PREREQUISITE_MISSING" in v for v in res.violations)
    assert any("C10_EXCLUDED_UNVALIDATED_TASK" in v for v in res.violations)


def test_13_nontrivial_joint_zero_delay_bundle_oracle() -> None:
    """Manual worked oracle: Joint recovery of 3 functions (F03 scrub + F04 pre-induction sign-in + F06 two-person initial & closure count) at DeltaT=0."""
    tasks = {
        "TRANSFER": TaskSpec("TRANSFER", "F02", 4.5, role="TRANSPORT_ESCORT", mandatory_safety=True),
        "SCRUB": TaskSpec("SCRUB", "F03", 3.0, role="SURGEON", is_patient_dependent=False, deadline=8.0),
        "INIT_COUNT_SCRUB": TaskSpec("INIT_COUNT_SCRUB", "F06", 3.5, role="SCRUB_NURSE", is_patient_dependent=False, deadline=8.0, requires_room_ready=True),
        "INIT_COUNT_CIRC": TaskSpec("INIT_COUNT_CIRC", "F06", 3.5, role="CIRC_NURSE", is_patient_dependent=False, deadline=8.0, requires_room_ready=True),
        "SIGNIN_POS": TaskSpec("SIGNIN_POS", "F04", 0.5, role="CIRC_NURSE", prerequisites=("TRANSFER",), deadline=5.0, mandatory_safety=True),
        "INDUCTION": TaskSpec("INDUCTION", "F13", 3.0, role="ANAESTHETIST", prerequisites=("TRANSFER", "SIGNIN_POS"), mandatory_safety=True),
        "DELIVERY": TaskSpec("DELIVERY", "F_DELIV", 2.0, role="SURGEON", prerequisites=("INDUCTION", "SCRUB", "INIT_COUNT_SCRUB", "INIT_COUNT_CIRC"), mandatory_safety=True),
        "FINAL_COUNT_SCRUB": TaskSpec("FINAL_COUNT_SCRUB", "F06", 1.5, role="SCRUB_NURSE", prerequisites=("DELIVERY", "INIT_COUNT_SCRUB")),
        "FINAL_COUNT_CIRC": TaskSpec("FINAL_COUNT_CIRC", "F06", 1.5, role="CIRC_NURSE", prerequisites=("DELIVERY", "INIT_COUNT_CIRC")),
    }
    scenario = ScenarioState(
        scenario_id="ORACLE_JOINT_HYPOTHETICAL",
        baseline_delivery_time=10.0,
        room_state="READY",
        staff_available={"TRANSPORT_ESCORT": 1, "SURGEON": 1, "SCRUB_NURSE": 1, "CIRC_NURSE": 1, "ANAESTHETIST": 1},
        applicable_functions=("F03", "F04", "F06"),
    )
    sched = {
        "TRANSFER": ScheduledTask("TRANSFER", 0.0, 4.5, "TRANSPORT_ESCORT", "midwife_1"),
        "SCRUB": ScheduledTask("SCRUB", 0.0, 3.0, "SURGEON", "surgeon_1"),
        "INIT_COUNT_SCRUB": ScheduledTask("INIT_COUNT_SCRUB", 0.0, 3.5, "SCRUB_NURSE", "scrub_1"),
        "INIT_COUNT_CIRC": ScheduledTask("INIT_COUNT_CIRC", 0.0, 3.5, "CIRC_NURSE", "circ_1"),
        "SIGNIN_POS": ScheduledTask("SIGNIN_POS", 4.5, 5.0, "CIRC_NURSE", "circ_1"),
        "INDUCTION": ScheduledTask("INDUCTION", 5.0, 8.0, "ANAESTHETIST", "anaes_1"),
        "DELIVERY": ScheduledTask("DELIVERY", 8.0, 10.0, "SURGEON", "surgeon_1"),
        "FINAL_COUNT_SCRUB": ScheduledTask("FINAL_COUNT_SCRUB", 10.0, 11.5, "SCRUB_NURSE", "scrub_1"),
        "FINAL_COUNT_CIRC": ScheduledTask("FINAL_COUNT_CIRC", 10.0, 11.5, "CIRC_NURSE", "circ_1"),
    }
    res = evaluate_schedule(scenario, tasks, sched, "DELIVERY", "GA")
    assert res.feasible is True
    assert res.delta_t == 0.0
    assert res.recovered_function_count == 3
    assert res.recovery_fraction == 1.0
    assert res.peak_demand_by_role == {"TRANSPORT_ESCORT": 1, "SURGEON": 1, "SCRUB_NURSE": 1, "CIRC_NURSE": 1, "ANAESTHETIST": 1}
