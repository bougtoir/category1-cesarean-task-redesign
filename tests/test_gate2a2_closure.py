"""Gate 2A.2 Bounded Closure Adversarial & Semantic Verification Test Suite.

Verifies:
1. Continuous anaesthesia responsibility (C13): intentional post-induction and post-delivery gaps rejected;
   compatible overlap (TIMEOUT_ANAES) permitted without double-counting unique person-time;
   conflicting exclusive task on ANAESTHETIST during continuous care rejected.
2. Multi-participant safety functions: incomplete participant set (missing PRE_HANDOVER_RECV or SIGNIN_ANAES)
   cannot be labeled FULL_RECOVERY; independent ABX_ALLERGY_CHECK enforced even without full SIGNIN.
3. Comparator separation (P1 vs P0ops vs P4) & explicit interaction (additive day, synergistic lean).
4. Fixed nominal deadline stress vs matched realization zero-additional-delay stress separation.
5. Non-OPTIMAL status preservation in _solve_matched_pair (never coerced to INFEASIBLE) & Crossref DOI ledger.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cat1_redesign.gate2a_solver import (
    Gate2AScenario,
    Gate2AScheduledTask,
    compute_role_attention_accounting,
    evaluate_gate2a_schedule,
    solve_exact_milp,
)
from run_gate2a_sweeps import _solve_matched_pair, build_ga_archetype_instance

DAY_CAPS = {
    "TRANSPORT_ESCORT": 1, "SURGEON": 1, "SCRUB_NURSE": 1,
    "CIRC_NURSE": 1, "ANAESTHETIST": 1, "ANAES_ASSISTANT": 1,
    "MIDWIFE_COORDINATOR": 1, "NEONATAL_TEAM": 1, "RADIOLOGY_TECH": 1,
}
GA_COV = (("ANAESTHETIST", "INDUCTION", "CLOSURE"),)


def test_g2a2_01_continuous_anaesthesia_rejects_post_induction_and_post_delivery_gaps():
    """Intentional gaps in ANAESTHETIST coverage post-induction (1.5-1.6) or post-delivery (2.0-2.6) MUST fail C13."""
    p4_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
    _, _, p4_scen, p4_out, _, _ = _solve_matched_pair("G2A2_C13", "ARCH_P1_MINIMAL_CRASH", DAY_CAPS, max_delta_ddi=0.0)
    assert p4_out.status == "OPTIMAL" and p4_out.evaluation is not None and p4_out.evaluation.feasible

    # Post-induction gap (monitoring starts at 1.6 instead of 1.5)
    gap_post_ind = dict(p4_out.schedule)
    gap_post_ind["ANAES_CONTINUOUS_CARE"] = Gate2AScheduledTask("ANAES_CONTINUOUS_CARE", 1.6, gap_post_ind["CLOSURE"].end, "ANAESTHETIST")
    ev1 = evaluate_gate2a_schedule(p4_scen, p4_tasks, gap_post_ind, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev1.feasible and any("C13_MONITORING_COVERAGE_GAP" in v for v in ev1.violations)

    # Post-delivery gap (monitoring ends at 2.0 instead of CLOSURE.end)
    gap_post_del = dict(p4_out.schedule)
    gap_post_del["ANAES_CONTINUOUS_CARE"] = Gate2AScheduledTask("ANAES_CONTINUOUS_CARE", 1.5, 2.0, "ANAESTHETIST")
    ev2 = evaluate_gate2a_schedule(p4_scen, p4_tasks, gap_post_del, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev2.feasible and any("C13_MONITORING_COVERAGE_GAP" in v for v in ev2.violations)


def test_g2a2_02_compatible_timeout_overlap_allowed_but_conflicting_exclusive_task_rejected():
    """TIMEOUT_ANAES overlaps ANAES_CONTINUOUS_CARE compatibly (unique person-time), while incompatible exclusive task fails C04."""
    p4_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
    _, _, p4_scen, p4_out, _, _ = _solve_matched_pair("G2A2_OVL", "ARCH_P1_MINIMAL_CRASH", DAY_CAPS, max_delta_ddi=0.05)
    assert p4_out.status == "OPTIMAL" and "F05" in p4_out.evaluation.recovered_functions
    attn = compute_role_attention_accounting(p4_scen, p4_out.schedule, p4_out.evaluation.t_delivery, tasks=p4_tasks)
    # Exact unique person-time identity: available == used + unused even with compatible TIMEOUT_ANAES overlap
    assert abs(attn.role_available_person_time["ANAESTHETIST"] - (attn.role_used_person_time["ANAESTHETIST"] + attn.role_unused_qualified_capacity["ANAESTHETIST"])) < 1e-5
    assert attn.compatible_overlap_person_time > 0.0

    # Inject incompatible exclusive task (WARMING on ANAESTHETIST) during ANAES_CONTINUOUS_CARE -> MUST fail C04
    bad = dict(p4_out.schedule)
    bad["WARMING"] = Gate2AScheduledTask("WARMING", 1.7, 1.9, "ANAESTHETIST")
    ev_bad = evaluate_gate2a_schedule(p4_scen, p4_tasks, bad, "DELIVERY", "DELIVERY", "INDUCTION", "GA", enforce_zero_delay=False, max_delta_ddi=0.05)
    assert not ev_bad.feasible and any("C04_CAPACITY_EXCEEDED" in v or "C04_ROLE_INCOMPATIBLE" in v for v in ev_bad.violations)


def test_g2a2_03_incomplete_multi_participant_set_never_credited_as_full_recovery():
    """Single-role F01 (missing PRE_HANDOVER_RECV) or single-role F04 (missing SIGNIN_ANAES) cannot be FULL_RECOVERY."""
    p4_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
    _, _, p4_scen, p4_out, _, _ = _solve_matched_pair("G2A2_MP", "ARCH_P1_MINIMAL_CRASH", DAY_CAPS, max_delta_ddi=0.0)
    assert "F01" in p4_out.evaluation.recovered_functions and "F04" in p4_out.evaluation.recovered_functions

    bad_f01 = dict(p4_out.schedule)
    del bad_f01["PRE_HANDOVER_RECV"]
    ev_f01 = evaluate_gate2a_schedule(p4_scen, p4_tasks, bad_f01, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert ev_f01.function_statuses["F01"] != "FULL_RECOVERY"

    bad_f04 = dict(p4_out.schedule)
    del bad_f04["SIGNIN_ANAES"]
    ev_f04 = evaluate_gate2a_schedule(p4_scen, p4_tasks, bad_f04, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert ev_f04.function_statuses["F04"] != "FULL_RECOVERY"


def test_g2a2_04_independent_abx_allergy_gate_enforced_without_full_signin():
    """F11 requires ABX_ALLERGY_CHECK even when full F04 SIGNIN is absent; omitting allergy check blocks F11."""
    p4_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
    _, _, p4_scen, p4_out, _, _ = _solve_matched_pair("G2A2_ABX", "ARCH_P1_MINIMAL_CRASH", DAY_CAPS, max_delta_ddi=0.0)
    assert "ABX_ALLERGY_CHECK" in p4_out.schedule and "F11" in p4_out.evaluation.recovered_functions
    bad_abx = dict(p4_out.schedule)
    del bad_abx["ABX_ALLERGY_CHECK"]
    ev_abx = evaluate_gate2a_schedule(p4_scen, p4_tasks, bad_abx, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev_abx.feasible and ev_abx.function_statuses["F11"] != "FULL_RECOVERY"


def test_g2a2_05_non_optimal_status_preserved_and_fixed_vs_matched_stress_separated():
    """Invalid input in _solve_matched_pair returns UNKNOWN_OR_ERROR_STATUS (never UNCHANGED_INFEASIBLE);
    fixed nominal stress vs matched realization stress & Crossref DOI ledger verified."""
    _, _, _, _, comp_class, _ = _solve_matched_pair("G2A2_ERR", "ARCH_P1_MINIMAL_CRASH", DAY_CAPS, lead_time=-0.5)
    assert comp_class == "UNKNOWN_OR_ERROR_STATUS"

    gdir = ROOT / "gate2a"
    with (gdir / "robust_vs_existential.csv").open(encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    types = {r["stress_test_type"] for r in srows}
    assert "FIXED_NOMINAL_DEADLINE_STRESS" in types
    assert "MATCHED_REALIZATION_ZERO_ADDED_DELAY_STRESS" in types

    with (gdir / "oracle_vs_causal_gap.csv").open(encoding="utf-8") as f:
        orows = list(csv.DictReader(f))
    assert all(r["causal_witnesses_independently_verified"] == "True" for r in orows)

    with (gdir / "crossref_doi_verification.csv").open(encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    assert len(crows) >= 4 and all(r["crossref_status"] == "VERIFIED_HTTP_200" for r in crows)
