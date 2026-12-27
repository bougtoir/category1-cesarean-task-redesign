"""Gate 2A.1 Mechanism-Level Semantic Repair Test Suite.

Covers all 7 verification categories mandated by Gate 2A.1 Section 6:
1. Distinct protocol variants with different retained functions & resulting P1 endpoints.
2. Already-retained functions never double-counted; infeasible baseline -> UNCHANGED_INFEASIBLE; fixed B(s).
3. Actual baseline-derived reserve; identical schedule -> 0.0 delta; exact role-specific time integrals.
4. Handover overhead consumes schedule time; 3-role time-out; continuous monitoring; closure & radiograph fallback.
5. Positive-delay verifier check, invalid input rejection, sequential lexicographic optimality & valid bounds.
6. Information-only Oracle vs Non-Anticipatory Causal Policy on identical lead_time; upper stress counterexample; grid consistency.
7. RFID (p_fail, rho) mathematical activity, provenance matrix integrity, and schedule witness regression.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cat1_redesign.gate2a_solver import (
    CompetingObligation,
    Gate2AScenario,
    Gate2AScheduledTask,
    Gate2ATask,
    compare_attention_vs_matched_baseline,
    compute_role_attention_accounting,
    effective_task_duration,
    evaluate_deterministic_upper_stress_test,
    evaluate_gate2a_schedule,
    evaluate_info_only_oracle_vs_causal,
    solve_exact_milp,
)
from run_gate2a_sweeps import ARCHETYPE_DEFS, _solve_matched_pair, build_ga_archetype_instance

DAY_CAPS = {
    "TRANSPORT_ESCORT": 1, "SURGEON": 1, "SCRUB_NURSE": 1,
    "CIRC_NURSE": 1, "ANAESTHETIST": 1, "ANAES_ASSISTANT": 1,
    "MIDWIFE_COORDINATOR": 1, "NEONATAL_TEAM": 1, "RADIOLOGY_TECH": 1,
}
OFF_CAPS = {
    "TRANSPORT_ESCORT": 1, "SURGEON": 1, "SCRUB_NURSE": 1,
    "CIRC_NURSE": 0, "ANAESTHETIST": 1, "ANAES_ASSISTANT": 0,
    "MIDWIFE_COORDINATOR": 1, "NEONATAL_TEAM": 1, "RADIOLOGY_TECH": 1,
}


def test_g2a1_01_distinct_protocol_archetypes_produce_distinct_p1_endpoints():
    """Two different protocol archetypes have distinct retained tasks and genuinely different P1 delivery endpoints."""
    _, p1_min, _, p4_min, cls_min, _ = _solve_matched_pair("T1_MIN", "ARCH_P1_MINIMAL_CRASH", OFF_CAPS, max_delta_ddi=0.0)
    _, p1_uhs, _, p4_uhs, cls_uhs, _ = _solve_matched_pair("T1_UHS", "ARCH_P1_UHSUSSEX_RED_ABX", OFF_CAPS, max_delta_ddi=0.0)
    assert cls_min == "COMPARABLE_FEASIBLE" and cls_uhs == "COMPARABLE_FEASIBLE"
    assert abs(p1_min.evaluation.t_delivery - 2.00) < 1e-6
    # UHSussex P1 retains mandatory F04+F11 on lean staff (ANAESTHETIST pre-induction prep+admin) -> finishes at 2.15!
    assert abs(p1_uhs.evaluation.t_delivery - 2.15) < 1e-6
    assert abs(p4_uhs.evaluation.delta_ddi - 0.0) < 1e-6


def test_g2a1_02_already_retained_not_double_counted_and_infeasible_baseline_labeled():
    """Already-retained P1 functions are excluded from B(s), and infeasible P1 is UNCHANGED_INFEASIBLE."""
    has_meta = ARCHETYPE_DEFS["ARCH_P1_HAS_CODE_ROUGE"]
    assert set(has_meta["p1_retained_functions"]).isdisjoint(set(has_meta["benchmark_functions"]))
    _, p1_has, _, p4_has, cls_has, _ = _solve_matched_pair("T2_HAS_OFF", "ARCH_P1_HAS_CODE_ROUGE", OFF_CAPS, max_delta_ddi=0.0)
    assert p1_has.status == "INFEASIBLE" and p4_has.status == "INFEASIBLE"
    assert cls_has == "UNCHANGED_INFEASIBLE"


def test_g2a1_03_baseline_derived_reserve_same_schedule_zero_delta_and_exact_integrals():
    """Same schedule yields exact 0.0 reserve delta; role-specific available == used + unused."""
    p1_scen, p1_out, _, _, _, _ = _solve_matched_pair("T3_RES", "ARCH_P1_MINIMAL_CRASH", DAY_CAPS, max_delta_ddi=0.0)
    assert p1_out.status == "OPTIMAL" and p1_out.evaluation is not None
    cmp_same = compare_attention_vs_matched_baseline(
        p1_scen, p1_out.schedule, p1_out.evaluation, p1_out.schedule, p1_out.evaluation
    )
    assert cmp_same["delta_used_person_time"] == 0.0
    assert cmp_same["delta_unused_qualified_capacity"] == 0.0
    assert cmp_same["delta_pre_induction_reserve"] == 0.0
    assert cmp_same["delta_pre_incision_reserve"] == 0.0
    attn = compute_role_attention_accounting(p1_scen, p1_out.schedule, p1_out.evaluation.t_delivery)
    for role in DAY_CAPS:
        assert abs(
            attn.role_available_person_time[role]
            - (attn.role_used_person_time[role] + attn.role_unused_qualified_capacity[role])
        ) < 1e-5


def test_g2a1_04_handover_overhead_consumes_time_and_radiograph_fallback_enforced():
    """Handover overhead consumes participant schedule time; omitting initial count mandates RADIOGRAPH_FALLBACK."""
    tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN", handover_overhead=0.10)
    assert abs(effective_task_duration(tasks["PRE_HANDOVER_SEND"]) - 0.30) < 1e-7
    assert abs(effective_task_duration(tasks["PRE_HANDOVER_RECV"]) - 0.30) < 1e-7
    assert abs(effective_task_duration(tasks["DELTA_RECHECK"]) - 0.15) < 1e-7

    # In P1_BASELINE (initial count omitted), RADIOGRAPH_FALLBACK MUST be scheduled post-CLOSURE
    _, p1_out, _, p4_out, _, _ = _solve_matched_pair("T4_FB", "ARCH_P1_MINIMAL_CRASH", DAY_CAPS, max_delta_ddi=0.0)
    assert "RADIOGRAPH_FALLBACK" in p1_out.schedule
    assert p1_out.schedule["RADIOGRAPH_FALLBACK"].start >= p1_out.schedule["CLOSURE"].end - 1e-7
    # Dropping RADIOGRAPH_FALLBACK from P1_BASELINE must fail verifier
    bad_p1 = dict(p1_out.schedule)
    del bad_p1["RADIOGRAPH_FALLBACK"]
    p1_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P1_BASELINE")
    scen_p1 = Gate2AScenario(
        "T4_BAD", "ARCH_P1_MINIMAL_CRASH", staff_capacities=DAY_CAPS,
        required_continuous_coverage=(("ANAESTHETIST", "INDUCTION", "CLOSURE"),),
    )
    ev_bad = evaluate_gate2a_schedule(scen_p1, p1_tasks, bad_p1, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev_bad.feasible and any("C09_MISSING_COMPENSATING_FALLBACK" in v for v in ev_bad.violations)
    # In P4_REDESIGN with F06 recovered, INIT_COUNT_CIRC runs and RADIOGRAPH_FALLBACK is not needed
    assert "INIT_COUNT_CIRC" in p4_out.schedule and "F06" in p4_out.evaluation.recovered_functions
    # ANAES_CONTINUOUS_CARE MUST cover uninterrupted [INDUCTION.end, CLOSURE.end]
    assert "ANAES_CONTINUOUS_CARE" in p4_out.schedule
    assert abs(p4_out.schedule["ANAES_CONTINUOUS_CARE"].start - p4_out.schedule["INDUCTION"].end) < 1e-7
    assert abs(p4_out.schedule["ANAES_CONTINUOUS_CARE"].end - p4_out.schedule["CLOSURE"].end) < 1e-7


def test_g2a1_05_positive_delay_verifier_invalid_input_and_lexicographic_optimality():
    """Positive-delay runs enforce max_delta_ddi; invalid inputs rejected; sequential lex never trades delay for tie-break."""
    tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
    # Invalid negative lead_time -> INVALID_INPUT
    bad_scen = Gate2AScenario("T5_INV", "ARCH_P1_MINIMAL_CRASH", lead_time=-0.5, staff_capacities=DAY_CAPS)
    out_inv = solve_exact_milp(bad_scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert out_inv.status == "INVALID_INPUT"

    # Broad delay budget (0.50) in DAY_READY must pick exact minimal delay (+0.05 for 7/7, NOT +0.50!)
    scen = Gate2AScenario(
        "T5_LEX", "ARCH_P1_MINIMAL_CRASH", staff_capacities=DAY_CAPS,
        benchmark_functions=ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"],
    )
    out = solve_exact_milp(scen, tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.50)
    assert out.status == "OPTIMAL" and out.evaluation is not None
    assert out.evaluation.recovered_count == 7
    assert abs(out.evaluation.delta_ddi - 0.05) < 1e-6
    assert out.objective_bound is not None and out.objective_bound >= 7.0 - 1e-6

    # Verifier rejects positive-delay schedule exceeding allowed max_delta_ddi
    ev_over = evaluate_gate2a_schedule(
        scen, tasks, out.schedule, "DELIVERY", "DELIVERY", "INDUCTION", "GA",
        enforce_zero_delay=False, max_delta_ddi=0.02,
    )
    assert not ev_over.feasible and any("C01_DELAY_EXCEEDS_BUDGET" in v for v in ev_over.violations)


def test_g2a1_06_info_only_oracle_vs_causal_and_all_tasks_stress_counterexample():
    """Information-only oracle vs causal uses identical physical lead_time; all-tasks inflation exposes nominal failure."""
    b_all = ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"]
    s1 = Gate2AScenario("T6_R1", "ARCH_P1_MINIMAL_CRASH", lead_time=0.0, staff_capacities=DAY_CAPS, benchmark_functions=b_all)
    s2 = Gate2AScenario(
        "T6_R2", "ARCH_P1_MINIMAL_CRASH", lead_time=0.0, staff_capacities=DAY_CAPS,
        competing_obligations=(CompetingObligation("CIRC_NURSE", 0.5, 1.5, 1, "CASE2"),),
        benchmark_functions=b_all,
    )
    t1 = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
    res_info = evaluate_info_only_oracle_vs_causal(s1, t1, s2, t1, 0.50, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert res_info["common_lead_time"] == 0.0
    assert res_info["causal_status"] == "OPTIMAL"
    assert res_info["oracle_total_recovered"] >= res_info["causal_total_recovered"]

    # Counterexample: inflating ALL tasks by +10% breaks nominal zero-delay feasibility
    res_ce = evaluate_deterministic_upper_stress_test(
        s1, t1, "DELIVERY", "DELIVERY", "INDUCTION", "GA", uncertainty_halfwidth=0.10, inflate_all_tasks=True
    )
    assert res_ce["nominal_status"] == "OPTIMAL" and res_ce["upper_stress_status"] == "INFEASIBLE"


def test_g2a1_07_rfid_parameters_active_provenance_and_witnesses_valid():
    """Both p_fail and rho actively affect RFID outputs; provenance, function mapping, and schedule witnesses exist."""
    gdir = ROOT / "gate2a"
    with (gdir / "p5_rfid_whatif_sensitivity.csv").open(encoding="utf-8") as f:
        rfid = list(csv.DictReader(f))
    # For fixed p_fail=0.15 and exc_dur=0.60, increasing rho strictly increases joint failure prob & expected person-time
    sub = [r for r in rfid if float(r["read_failure_rate_p_fail"]) == 0.15 and float(r["exception_resolution_duration"]) == 0.6]
    sub.sort(key=lambda r: float(r["common_cause_correlation_rho"]))
    assert len(sub) == 3
    jprobs = [float(r["joint_correlated_failure_prob_hypothetical"]) for r in sub]
    epts = [float(r["expected_exception_person_time_hypothetical"]) for r in sub]
    assert jprobs[0] < jprobs[1] < jprobs[2]
    assert epts[0] > 0.0 and epts[0] < epts[1] < epts[2]
    assert all(r["fallback_radiograph_triggered_on_fail"] == "True" for r in sub)

    # Provenance & 15-function mapping & schedule witnesses
    with (gdir / "protocol_function_provenance.csv").open(encoding="utf-8") as f:
        prov = list(csv.DictReader(f))
    assert len(prov) == 105  # 7 protocols x 15 functions
    assert any(r["documentary_status"] == "UNKNOWN_NOT_STATED_IN_SOURCE" for r in prov)

    with (gdir / "function_model_mapping.csv").open(encoding="utf-8") as f:
        fmap = list(csv.DictReader(f))
    assert len(fmap) == 15
    assert any(r["function_id"] == "F08" and r["modeled_status"] == "UNMODELED_OUT_OF_GA_SCOPE" for r in fmap)

    witnesses = json.loads((gdir / "schedule_witnesses.json").read_text(encoding="utf-8"))
    assert len(witnesses) >= 20
    # Zero-duration scrub/count must NOT appear in clinical threshold_phase_grid.csv
    with (gdir / "threshold_phase_grid.csv").open(encoding="utf-8") as f:
        grid = list(csv.DictReader(f))
    assert all(float(r["tau_scrub"]) > 0 and float(r["tau_count"]) > 0 for r in grid)
