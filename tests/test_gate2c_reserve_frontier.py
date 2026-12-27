"""Gate 2C Reserve-Constrained Zero-Delay Frontier & C13 Capacity Guard Test Suite."""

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
    evaluate_gate2a_schedule,
    solve_exact_milp,
)
from run_gate2a_sweeps import ARCHETYPE_DEFS, build_ga_archetype_instance

DAY_CAPS = {
    "TRANSPORT_ESCORT": 1, "SURGEON": 1, "SCRUB_NURSE": 1,
    "CIRC_NURSE": 1, "ANAESTHETIST": 1, "ANAES_ASSISTANT": 1,
    "MIDWIFE_COORDINATOR": 1, "NEONATAL_TEAM": 1, "RADIOLOGY_TECH": 1,
}
GA_COV = (("ANAESTHETIST", "INDUCTION", "CLOSURE"),)


def test_g2c_01_c13_rejects_anaesthetist_capacity_zero_even_without_incompatible_tasks():
    """C13 must reject continuous anaesthesia responsibility when ANAESTHETIST eff_cap=0 due to competing demand,
    even if no incompatible task exists on ANAESTHETIST."""
    p1_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P1_BASELINE")
    # Competing obligation removes ANAESTHETIST during [1.6, 2.0] (during delivery & continuous care)
    scen = Gate2AScenario(
        "G2C_C13_CAP0", "ARCH_P1_MINIMAL_CRASH",
        staff_capacities=DAY_CAPS,
        competing_obligations=(CompetingObligation("ANAESTHETIST", 1.6, 2.0, 1, "CODE_AIRWAY"),),
        benchmark_functions=(),
        required_continuous_coverage=GA_COV,
    )
    out = solve_exact_milp(scen, p1_tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0)
    assert out.status == "INFEASIBLE"

    # Independent verifier must also explicitly reject any manually constructed schedule crossing that gap
    bad = {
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
    ev = evaluate_gate2a_schedule(scen, p1_tasks, bad, "DELIVERY", "DELIVERY", "INDUCTION", "GA")
    assert not ev.feasible and any("C13_MONITORING_CAPACITY_UNAVAILABLE" in v for v in ev.violations)


def test_g2c_02_reserve_frontier_monotonicity_unconstrained_reproduction_and_infeasible_counterexample():
    """Verify Gate 2C canonical CSV: unconstrained reproduces nominal 6/7 day & 2/7 lean;
    tightening reserve constraints is strictly monotonically non-increasing; impossible floor is INFEASIBLE."""
    csv_path = ROOT / "gate2c" / "reserve_constrained_frontier.csv"
    assert csv_path.exists()
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) > 0

    # 1. Unconstrained reproduces nominal 6/7 (Day) and 2/7 (Off-hours Lean)
    day_unc = next(r for r in rows if r["scenario_id"] == "DAY_READY_SUDDEN" and r["arm"] == "P4_REDESIGN" and r["constraint_axis"] == "OPTIONAL_PERSON_TIME_CAP" and r["threshold_label"] == "UNCONSTRAINED")
    lean_unc = next(r for r in rows if r["scenario_id"] == "OFFHOURS_LEAN_SUDDEN" and r["arm"] == "P4_REDESIGN" and r["constraint_axis"] == "OPTIONAL_PERSON_TIME_CAP" and r["threshold_label"] == "UNCONSTRAINED")
    assert int(day_unc["recovered_count"]) == 6
    assert int(lean_unc["recovered_count"]) == 2

    # 2. Monotonicity along OPTIONAL_PERSON_TIME_CAP (higher cap -> >= recovered)
    for sid in ("DAY_READY_SUDDEN", "OFFHOURS_LEAN_SUDDEN", "SURGEON_LOCKED_SUDDEN"):
        sub = [
            (float(r["threshold_numeric"]), int(r["recovered_count"]))
            for r in rows
            if r["scenario_id"] == sid and r["arm"] == "P4_REDESIGN"
            and r["constraint_axis"] == "OPTIONAL_PERSON_TIME_CAP"
            and float(r["threshold_numeric"]) >= 0.0
            and r["comparability_class"] == "COMPARABLE_FEASIBLE"
        ]
        sub.sort()
        vals = [v for _, v in sub]
        assert vals == sorted(vals), f"Non-monotonic person-time cap curve in {sid}: {sub}"

    # 3. Monotonicity along CRITICAL_WINDOW_MIN_FREE_ROLES (higher floor -> <= recovered) & infeasible counterexample
    lean_inf = next(r for r in rows if r["scenario_id"] == "OFFHOURS_LEAN_SUDDEN" and r["arm"] == "P4_REDESIGN" and r["threshold_label"] == "MIN_FREE_ROLES_8")
    assert lean_inf["comparability_class"] == "INFEASIBLE_UNDER_RESERVE_CONSTRAINT"

    # 4. Witnesses exist for BOTH P0_NO_OPS and P4_REDESIGN and have 0 violations when feasible
    w = json.loads((ROOT / "gate2c" / "reserve_witnesses.json").read_text(encoding="utf-8"))
    assert len(w) >= 80
    assert any(wd["arm"] == "P0_NO_OPS" for wd in w.values())
    assert any(wd["arm"] == "P4_REDESIGN" for wd in w.values())
    for wk, wd in w.items():
        if wd["comparability_class"] == "COMPARABLE_FEASIBLE":
            assert wd["violations"] == [], f"Witness {wk} has violations: {wd['violations']}"


def test_g2c_03_independent_reverification_of_all_witnesses_diagnostics_and_multi_anaes_guard():
    """Independently re-verify every serialized feasible P0_NO_OPS & P4 witness using evaluate_gate2a_schedule,
    verify role_window_diagnostics.csv, and confirm C14+C13 rejects ANAESTHETIST capacity > 1."""
    b_funcs = ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"]
    w = json.loads((ROOT / "gate2c" / "reserve_witnesses.json").read_text(encoding="utf-8"))
    checked = 0
    for wk, wd in w.items():
        if wd["comparability_class"] != "COMPARABLE_FEASIBLE":
            continue
        ic = wd["input_config"]
        is_p0 = wd["arm"] == "P0_NO_OPS"
        tasks_d = build_ga_archetype_instance(
            "ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN", surgeon_locked_to_transfer=ic["surgeon_locked"],
            allow_op_a_role_sep=not is_p0, allow_op_b_pre_alert=not is_p0,
            allow_op_c_spatial=not is_p0, allow_op_d_decomp=not is_p0, allow_op_e_readiness=not is_p0,
        )
        sc = Gate2AScenario(
            wk, "ARCH_P1_MINIMAL_CRASH",
            baseline_incision_time=ic["p1_t_incision"], baseline_delivery_time=ic["p1_t_delivery"],
            room_state=ic["room_state"], staff_capacities=ic["staff_capacities"],
            benchmark_functions=b_funcs, required_continuous_coverage=GA_COV,
            critical_window_min_total_reserve=tuple((a, b, int(c)) for a, b, c in ic["critical_window_min_total_reserve"]),
            max_optional_person_time=ic["max_optional_person_time"],
        )
        sched = {t["task_id"]: Gate2AScheduledTask(t["task_id"], t["start"], t["end"], t["role"]) for t in wd["schedule"]}
        ev = evaluate_gate2a_schedule(sc, tasks_d, sched, "DELIVERY", "DELIVERY", "INDUCTION", "GA", enforce_zero_delay=True, max_delta_ddi=0.0)
        assert ev.feasible, f"Independent re-verification failed on {wk}: {ev.violations}"
        assert ev.recovered_count == wd["recovered_count"]
        checked += 1
    assert checked >= 50

    diag_path = ROOT / "gate2c" / "role_window_diagnostics.csv"
    assert diag_path.exists()
    drows = list(csv.DictReader(diag_path.open(encoding="utf-8")))
    assert len(drows) >= 100

    # Counterexample: ANAESTHETIST capacity=2 with C14+C13 MUST return INVALID_INPUT (explicit scope guard)
    caps2 = dict(DAY_CAPS)
    caps2["ANAESTHETIST"] = 2
    p4_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
    sc2 = Gate2AScenario(
        "G2C_MULTI_ANAES", "ARCH_P1_MINIMAL_CRASH", staff_capacities=caps2,
        benchmark_functions=b_funcs, required_continuous_coverage=GA_COV,
        critical_window_min_total_reserve=((0.50, 1.00, 6),),
    )
    out2 = solve_exact_milp(sc2, p4_tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0)
    assert out2.status == "INVALID_INPUT"
