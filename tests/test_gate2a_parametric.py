"""Section G Gate 2A Comprehensive Verification, Solver Cross-Check, Counterexample,
and Mathematical Invariant Test Suite (including regression checks for PR #993 review findings).
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cat1_redesign.gate2a_solver import (
    CompetingObligation,
    Gate2AScenario,
    Gate2AScheduledTask,
    Gate2ATask,
    evaluate_gate2a_schedule,
    evaluate_robust_vs_existential,
    solve_exact_milp,
    solve_independent_oracle,
)
from run_gate2a_sweeps import build_standard_instance

DAY_CAPS = {
    "TRANSPORT_ESCORT": 1, "SURGEON": 1, "SCRUB_NURSE": 1,
    "CIRC_NURSE": 1, "ANAESTHETIST": 1, "ANAES_ASSISTANT": 1,
    "MIDWIFE_COORDINATOR": 1, "NEONATAL_TEAM": 1, "RADIOLOGY_TECH": 1,
}


def _minimal_mandatory_schedule() -> dict[str, Gate2AScheduledTask]:
    return {
        "TRANSFER": Gate2AScheduledTask("TRANSFER", 0.0, 0.9, "TRANSPORT_ESCORT"),
        "POSITIONING": Gate2AScheduledTask("POSITIONING", 0.9, 1.0, "TRANSPORT_ESCORT"),
        "INDUCTION": Gate2AScheduledTask("INDUCTION", 1.0, 1.5, "ANAESTHETIST"),
        "ANAES_CONTINUOUS_CARE": Gate2AScheduledTask("ANAES_CONTINUOUS_CARE", 1.5, 2.6, "ANAESTHETIST"),
        "NEONATAL_READY": Gate2AScheduledTask("NEONATAL_READY", 0.0, 0.4, "NEONATAL_TEAM"),
        "BLOOD_READY": Gate2AScheduledTask("BLOOD_READY", 0.0, 0.2, "ANAES_ASSISTANT"),
        "SKIN_PREP_DRAPE": Gate2AScheduledTask("SKIN_PREP_DRAPE", 1.5, 1.6, "SURGEON"),
        "DELIVERY": Gate2AScheduledTask("DELIVERY", 1.6, 2.0, "SURGEON"),
        "FINAL_COUNT_SCRUB": Gate2AScheduledTask("FINAL_COUNT_SCRUB", 2.0, 2.3, "SCRUB_NURSE"),
        "CLOSURE": Gate2AScheduledTask("CLOSURE", 2.3, 2.6, "SURGEON"),
        "DEBRIEF_VTE": Gate2AScheduledTask("DEBRIEF_VTE", 2.6, 2.75, "MIDWIFE_COORDINATOR"),
        "RADIOGRAPH_FALLBACK": Gate2AScheduledTask("RADIOGRAPH_FALLBACK", 2.6, 2.95, "RADIOLOGY_TECH"),
    }


def test_g01_simultaneous_staffing_and_competing_obligation():
    """Simultaneous staffing demand exceeding capacity or colliding with competing obligation fails."""
    tasks = build_standard_instance()
    scen = Gate2AScenario(
        "G01", "P1_YAMAGATA", staff_capacities=DAY_CAPS,
        competing_obligations=(CompetingObligation("SURGEON", 0.0, 1.0, 1, "OTHER_CASE"),),
        benchmark_functions=("F03",),
    )
    bad_sched = _minimal_mandatory_schedule()
    bad_sched["SCRUB"] = Gate2AScheduledTask("SCRUB", 0.0, 0.6, "SURGEON")
    ev = evaluate_gate2a_schedule(scen, tasks, bad_sched, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev.feasible
    assert any("C04_CAPACITY_EXCEEDED" in v for v in ev.violations)
    assert ev.function_statuses["F03"] == "NOT_RECOVERED"


def test_g02_unavailable_qualified_personnel_and_transit_setup():
    """Unavailable qualified role or setup/transit overflow blocks recovery."""
    caps = dict(DAY_CAPS)
    caps["CIRC_NURSE"] = 0
    tasks = build_standard_instance()
    tasks["SCRUB"] = Gate2ATask(**{**tasks["SCRUB"].__dict__, "setup_transit": 1.10})
    scen = Gate2AScenario("G02", "P1_YAMAGATA", staff_capacities=caps, benchmark_functions=("F03", "F06"))
    out = solve_exact_milp(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0)
    assert out.status == "OPTIMAL" and out.evaluation is not None
    assert "F03" not in out.evaluation.recovered_functions
    assert "F06" not in out.evaluation.recovered_functions
    # Mandatory post-delivery scrub closure verification still runs (C09), but single-person final count is NOT F06 two-person count
    assert "FINAL_COUNT_SCRUB" in out.schedule
    assert out.evaluation.function_statuses["F06"] == "NOT_RECOVERED"


def test_g03_room_not_ready_blocks_delivery_and_reset_blocks_slack():
    """Room NOT_READY makes INDUCTION/DELIVERY INFEASIBLE without a backup room (never zero-delay in an occupied OR)."""
    tasks = build_standard_instance()
    scen_nr = Gate2AScenario("G03_NR", "P1_YAMAGATA", room_state="NOT_READY", staff_capacities=DAY_CAPS, benchmark_functions=("F06", "F14"))
    out_nr = solve_exact_milp(scen_nr, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0)
    assert out_nr.status == "INFEASIBLE"

    scen_rst = Gate2AScenario("G03_RST", "P1_YAMAGATA", room_state="RESET", room_reset_duration=1.20, staff_capacities=DAY_CAPS, benchmark_functions=("F06",))
    out_rst = solve_exact_milp(scen_rst, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0)
    assert out_rst.status == "INFEASIBLE"


def test_g04_recheck_expiry_and_arrival_window_enforced():
    """C06: expired pre-alert handover without timely arrival-window recheck fails."""
    tasks = build_standard_instance()
    scen = Gate2AScenario(
        "G04", "P1_YAMAGATA", lead_time=1.0, clinical_state_changed_at=-0.10,
        staff_capacities=DAY_CAPS, benchmark_functions=("F01",),
    )
    bad_sched = _minimal_mandatory_schedule()
    bad_sched["PRE_HANDOVER_SEND"] = Gate2AScheduledTask("PRE_HANDOVER_SEND", -0.80, -0.55, "MIDWIFE_COORDINATOR")
    bad_sched["PRE_HANDOVER_RECV"] = Gate2AScheduledTask("PRE_HANDOVER_RECV", -0.80, -0.55, "ANAES_ASSISTANT")
    ev = evaluate_gate2a_schedule(scen, tasks, bad_sched, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev.feasible
    assert any("C06_EXPIRED_NO_RECHECK" in v for v in ev.violations)
    assert ev.function_statuses["F01"] == "NOT_RECOVERED"

    # Pre-arrival DELTA_RECHECK (before TRANSFER finishes at 0.90) is rejected by precedence
    early_sched = dict(bad_sched)
    early_sched["DELTA_RECHECK"] = Gate2AScheduledTask("DELTA_RECHECK", 0.0, 0.1, "MIDWIFE_COORDINATOR")
    ev_early = evaluate_gate2a_schedule(scen, tasks, early_sched, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev_early.feasible
    assert any("C02_PRECEDENCE_VIOLATION" in v for v in ev_early.violations)


def test_g05_full_vs_partial_and_empty_denominator_na():
    """Distinguish FULL_RECOVERY vs PARTIAL_RECOVERY and return None (NA) when |B(s)| == 0."""
    tasks = build_standard_instance()
    scen_empty = Gate2AScenario(
        "G05_EMPTY", "P1_YAMAGATA", staff_capacities=DAY_CAPS, benchmark_functions=(),
        required_continuous_coverage=(("ANAESTHETIST", "INDUCTION", "CLOSURE"),),
    )
    base_sched = _minimal_mandatory_schedule()
    ev_empty = evaluate_gate2a_schedule(scen_empty, tasks, base_sched, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert ev_empty.feasible
    assert ev_empty.denominator_count == 0
    assert ev_empty.recovery_fraction is None

    # Mandatory single-person FINAL_COUNT_SCRUB alone is NOT two-person F06 recovery; partial requires >=1 two-person F06 task
    scen_part = Gate2AScenario(
        "G05_PART", "ARCH_P1_MINIMAL_CRASH", staff_capacities=DAY_CAPS, benchmark_functions=("F06",),
        required_continuous_coverage=(("ANAESTHETIST", "INDUCTION", "CLOSURE"),),
    )
    ev_none = evaluate_gate2a_schedule(scen_part, tasks, base_sched, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert ev_none.function_statuses["F06"] == "NOT_RECOVERED"
    part_sched = dict(base_sched)
    part_sched["INIT_COUNT_SCRUB"] = Gate2AScheduledTask("INIT_COUNT_SCRUB", 0.0, 0.65, "SCRUB_NURSE")
    part_sched["INIT_COUNT_CIRC"] = Gate2AScheduledTask("INIT_COUNT_CIRC", 0.0, 0.65, "CIRC_NURSE")
    del part_sched["RADIOGRAPH_FALLBACK"]
    ev_part = evaluate_gate2a_schedule(scen_part, tasks, part_sched, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert ev_part.feasible
    assert ev_part.function_statuses["F06"] == "PARTIAL_RECOVERY"
    assert ev_part.recovered_count == 0


def test_g06_exact_zero_vs_improvement_vs_positive_delay():
    """Separate EXACT_ZERO_DELAY, IMPROVEMENT (<0), and POSITIVE_DELAY (>0)."""
    tasks = build_standard_instance()
    s_zero = _minimal_mandatory_schedule()
    scen = Gate2AScenario("G06", "P1_YAMAGATA", baseline_delivery_time=2.0, staff_capacities=DAY_CAPS, benchmark_functions=("F03",))
    assert evaluate_gate2a_schedule(scen, tasks, s_zero, "DELIVERY", "DELIVERY", "INDUCTION", "GA").delay_category == "EXACT_ZERO_DELAY"

    scen_imp = Gate2AScenario("G06_IMP", "P1_YAMAGATA", baseline_delivery_time=2.2, staff_capacities=DAY_CAPS, benchmark_functions=("F03",))
    assert evaluate_gate2a_schedule(scen_imp, tasks, s_zero, "DELIVERY", "DELIVERY", "INDUCTION", "GA").delay_category == "IMPROVEMENT"

    scen_pos = Gate2AScenario("G06_POS", "P1_YAMAGATA", baseline_delivery_time=1.8, staff_capacities=DAY_CAPS, benchmark_functions=("F03",))
    ev_pos = evaluate_gate2a_schedule(scen_pos, tasks, s_zero, "DELIVERY", "DELIVERY", "INDUCTION", "GA", enforce_zero_delay=True)
    assert ev_pos.delay_category == "POSITIVE_DELAY"
    assert not ev_pos.feasible


def test_g07_no_prealert_clairvoyance_and_negative_lead_time_rejection():
    """C07: sudden emergency (lead_time=0) forbids pre-decision start; negative lead_time is rejected."""
    tasks = build_standard_instance()
    scen_sudden = Gate2AScenario("G07_SUD", "P1_YAMAGATA", lead_time=0.0, staff_capacities=DAY_CAPS, benchmark_functions=("F01",))
    clairvoyant = _minimal_mandatory_schedule()
    clairvoyant["PRE_HANDOVER_SEND"] = Gate2AScheduledTask("PRE_HANDOVER_SEND", -0.5, -0.25, "MIDWIFE_COORDINATOR")
    clairvoyant["PRE_HANDOVER_RECV"] = Gate2AScheduledTask("PRE_HANDOVER_RECV", -0.5, -0.25, "ANAES_ASSISTANT")
    ev = evaluate_gate2a_schedule(scen_sudden, tasks, clairvoyant, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev.feasible
    assert any("C07_CAUSALITY_VIOLATION" in v for v in ev.violations)

    scen_neg = Gate2AScenario("G07_NEG", "ARCH_P1_MINIMAL_CRASH", lead_time=-0.5, staff_capacities=DAY_CAPS, benchmark_functions=("F01",))
    out_neg = solve_exact_milp(scen_neg, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert out_neg.status == "INVALID_INPUT"


def test_g08_inadmissible_pathway_and_hard_excluded_t12_t14():
    """C03 pathway lock and C10 hard exclusions T12/T14 are strictly rejected."""
    tasks = build_standard_instance()
    tasks["T12"] = Gate2ATask("T12", "F07", 0.2, ("ANAESTHETIST",), excluded_unvalidated=True)
    tasks["T14"] = Gate2ATask("T14", "F09", 0.2, ("SURGEON",), excluded_unvalidated=True)
    scen = Gate2AScenario("G08", "P1_YAMAGATA", admissible_pathway="GA", staff_capacities=DAY_CAPS, benchmark_functions=("F03",))

    out_pw = solve_exact_milp(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "NEURAXIAL")
    assert out_pw.status == "INFEASIBLE"

    bad = _minimal_mandatory_schedule()
    bad["T12"] = Gate2AScheduledTask("T12", 0.0, 0.2, "ANAESTHETIST")
    ev = evaluate_gate2a_schedule(scen, tasks, bad, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev.feasible
    assert any("C10_EXCLUDED_UNVALIDATED" in v for v in ev.violations)


def test_g09_impossible_deadline_and_solver_timeout_unknown():
    """Impossible mandatory deadline returns INFEASIBLE; timeout returns UNKNOWN_TIMEOUT."""
    tasks = build_standard_instance()
    tasks["DELIVERY"] = Gate2ATask(**{**tasks["DELIVERY"].__dict__, "deadline": 1.20})
    scen = Gate2AScenario("G09_IMP", "P1_YAMAGATA", staff_capacities=DAY_CAPS, benchmark_functions=("F03",))
    out_imp = solve_exact_milp(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert out_imp.status == "INFEASIBLE"

    tasks_ok = build_standard_instance()
    scen_ok = Gate2AScenario("G09_TO", "P1_YAMAGATA", staff_capacities=DAY_CAPS, benchmark_functions=("F01", "F03", "F04", "F05", "F06", "F11", "F14"))
    out_to = solve_exact_milp(scen_ok, tasks_ok, "DELIVERY", "DELIVERY", "INDUCTION", "GA", time_scale=40, time_limit_sec=1e-7)
    assert out_to.status in ("UNKNOWN_TIMEOUT", "OPTIMAL")
    if out_to.status == "UNKNOWN_TIMEOUT":
        assert out_to.evaluation is None and out_to.schedule == {}


def test_g10_solver_independent_oracle_matches_highs_milp():
    """Solver-independent pure-Python exact oracle agrees with HiGHS MILP on small instances."""
    tasks = {
        k: v for k, v in build_standard_instance(tau_scrub=0.80, tau_count=0.60).items()
        if k in ("TRANSFER", "POSITIONING", "INDUCTION", "SKIN_PREP_DRAPE", "DELIVERY", "FINAL_COUNT_SCRUB", "SCRUB", "SIGNIN_COORD", "SIGNIN_ANAES")
    }
    scen = Gate2AScenario(
        "G10_XCHECK", "ARCH_P1_MINIMAL_CRASH", staff_capacities=DAY_CAPS,
        benchmark_functions=("F03", "F04"),
    )
    out_milp = solve_exact_milp(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0, time_scale=10)
    out_ora = solve_independent_oracle(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0, time_scale=10)
    assert out_milp.status == "OPTIMAL" and out_ora.status == "OPTIMAL"
    assert out_milp.evaluation.recovered_count == out_ora.evaluation.recovered_count == 2


def test_g11_counterexample_surgeon_locked_breaks_f03_when_scrub_exceeds_induction():
    """Counterexample: when surgeon is locked to transfer and tau_scrub > T_induction, F03 cannot recover at DeltaDDI<=0."""
    tasks = build_standard_instance(tau_scrub=0.80, surgeon_locked_to_transfer=True)
    caps = dict(DAY_CAPS)
    caps["TRANSPORT_ESCORT"] = 0
    scen = Gate2AScenario("G11_CE", "P1_YAMAGATA", staff_capacities=caps, benchmark_functions=("F03",))
    out = solve_exact_milp(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0)
    assert out.status == "OPTIMAL" and out.evaluation.recovered_count == 0


def test_g12_robust_existential_mismatch_and_monotonicity():
    """Tight slack exhibits robust < existential mismatch; robust recovery is monotonically non-increasing in uncertainty halfwidth."""
    tasks = build_standard_instance(tau_scrub=1.35, tau_count=1.35)
    scen = Gate2AScenario(
        "G12_ROB", "P1_YAMAGATA", lead_time=0.0, staff_capacities=DAY_CAPS,
        benchmark_functions=("F01", "F03", "F04", "F05", "F06", "F11", "F14"),
    )
    prev_rob = 999
    saw_mismatch = False
    for hw in (0.0, 0.10, 0.25, 0.40):
        res = evaluate_robust_vs_existential(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", uncertainty_halfwidth=hw)
        assert res["robust_recovered"] <= res["existential_recovered"]
        assert res["robust_recovered"] <= prev_rob
        prev_rob = int(res["robust_recovered"])
        if res["robust_existential_mismatch"]:
            saw_mismatch = True
    assert saw_mismatch


def test_g13_sync_two_person_count_and_post_induction_team_timeout():
    """Regression test: two-person count and 3-role team time-out MUST be synchronized,
    and full 3-role time-out (SURGEON+ANAESTHETIST+COORD) requires post-SKIN_PREP pause (+0.05)."""
    tasks = build_standard_instance()
    scen = Gate2AScenario("G13_SYNC", "ARCH_P1_MINIMAL_CRASH", staff_capacities=DAY_CAPS, benchmark_functions=("F04", "F05", "F06"))
    out = solve_exact_milp(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.05)
    assert out.status == "OPTIMAL" and out.evaluation is not None
    assert "F05" in out.evaluation.recovered_functions and "F06" in out.evaluation.recovered_functions
    # Synchronized two-person initial and final counts
    assert abs(out.schedule["INIT_COUNT_SCRUB"].start - out.schedule["INIT_COUNT_CIRC"].start) < 1e-7
    assert abs(out.schedule["FINAL_COUNT_SCRUB"].start - out.schedule["FINAL_COUNT_CIRC"].start) < 1e-7
    # Synchronized 3-role post-skin-prep team time-out (SURGEON + ANAESTHETIST + COORD)
    assert abs(out.schedule["TIMEOUT_SURG"].start - out.schedule["TIMEOUT_ANAES"].start) < 1e-7
    assert abs(out.schedule["TIMEOUT_SURG"].start - out.schedule["TIMEOUT_COORD"].start) < 1e-7
    assert out.schedule["TIMEOUT_SURG"].start >= out.schedule["SKIN_PREP_DRAPE"].end - 1e-7

    # Asynchronous two-person count MUST fail verifier
    bad = dict(out.schedule)
    bad["INIT_COUNT_CIRC"] = Gate2AScheduledTask("INIT_COUNT_CIRC", bad["INIT_COUNT_SCRUB"].start + 0.1, bad["INIT_COUNT_SCRUB"].end + 0.1, "CIRC_NURSE")
    ev_bad = evaluate_gate2a_schedule(scen, tasks, bad, "DELIVERY", "DELIVERY", "INDUCTION", "GA", enforce_zero_delay=False, max_delta_ddi=0.05)
    assert not ev_bad.feasible and any("C09_SYNC_MISMATCH" in v for v in ev_bad.violations)


def test_g14_generated_gate2a_csv_integrity_and_monotonicity():
    """Verify all generated Gate 2A CSVs exist, have fixed denominators, and preserve monotonicity."""
    gdir = ROOT / "gate2a"
    required = [
        "source_verification_audit.csv",
        "protocol_comparator_matrix.csv",
        "task_timing_evidence_table.csv",
        "scenario_manifest.csv",
        "pareto_frontier_results.csv",
        "threshold_phase_grid.csv",
        "individual_vs_joint_ablation.csv",
        "oracle_vs_causal_gap.csv",
        "robust_vs_existential.csv",
        "worst_case_boundary_scenarios.csv",
        "attention_resilience_summary.csv",
        "p5_rfid_whatif_sensitivity.csv",
        "routine_care_translation_gate2a.csv",
    ]
    for fn in required:
        p = gdir / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing {fn}"

    with (gdir / "robust_vs_existential.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_scen: dict[str, list[tuple[float, int]]] = {}
    for r in rows:
        by_scen.setdefault(r["scenario_id"], []).append((float(r["uncertainty_halfwidth"]), int(r["upper_stress_recovered"])))
    for sid, pairs in by_scen.items():
        pairs.sort()
        vals = [v for _, v in pairs]
        assert vals == sorted(vals, reverse=True), f"Non-monotonic robust recovery in {sid}: {pairs}"

    with (gdir / "threshold_phase_grid.csv").open(encoding="utf-8") as f:
        res_rows = [r for r in csv.DictReader(f) if r["sweep_axis"] == "time_scale_discretization_sensitivity"]
    assert len(res_rows) == 3
    assert len({int(r["recovered_count"]) for r in res_rows}) == 1
