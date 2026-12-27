#!/usr/bin/env python3
"""Manuscript-free public reproduction entrypoint.

Runs the full deterministic model computation pipeline:
  1. scripts/build_gate2a1_provenance.py
  2. scripts/run_gate2a_sweeps.py
  3. scripts/run_gate2c_reserve_frontier.py
  4. scripts/generate_gate2a_figures.py

Then exports the exact 5 published figures (Fig 1-5, PNG + deterministic SVG),
6 published tables (Table 1-4, Appendix Table A1-A2 in strict A1->A2 order),
and REPRODUCTION_SUMMARY.json under reproduced/.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G2A = ROOT / "gate2a"
G2C = ROOT / "gate2c"
FIG_SRC = ROOT / "figures"
OUT_ROOT = ROOT / "reproduced"
OUT_FIG = OUT_ROOT / "figures"
OUT_TAB = OUT_ROOT / "tables"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, headers: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def run_step(script_rel: str) -> None:
    cmd = [sys.executable, str(ROOT / script_rel)]
    print(f"[reproduce] Running {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def export_figures_and_tables() -> dict[str, object]:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)

    # 1. Published Figures 1-5 (PNG + deterministic SVG)
    fig_map = [
        ("fig6_hand_antisepsis_and_counterexample", "Fig1_swimlane_witness_and_counterexample"),
        ("fig4_pareto_and_reserve_frontier", "Fig2_2d_frontier_and_capacity_tradeoff"),
        ("fig5_threshold_phase_diagrams", "Fig3_phase_grid_and_archetype_comparison"),
        ("fig8_reserve_constrained_frontier", "Fig4_aggregate_reserve_constrained_frontier"),
        ("fig7_ablation_robustness_and_p5_whatif", "Fig5_ablation_stress_and_p5_sensitivity"),
    ]
    for src_stem, dst_stem in fig_map:
        for ext in (".png", ".svg"):
            shutil.copy2(FIG_SRC / f"{src_stem}{ext}", OUT_FIG / f"{dst_stem}{ext}")

    # 2. Published Tables 1-4 + Appendix Tables A1-A2 (derived directly from solved CSVs)
    comp = load_csv(G2A / "protocol_comparator_matrix.csv")
    abl = load_csv(G2A / "individual_vs_joint_ablation.csv")
    routine = load_csv(G2A / "routine_care_translation_gate2a.csv")
    res_f = load_csv(G2C / "reserve_constrained_frontier.csv")
    diag = load_csv(G2C / "role_window_diagnostics.csv")
    prov = load_csv(G2A / "protocol_function_provenance.csv")
    wit_c14 = json.loads((G2C / "reserve_witnesses.json").read_text(encoding="utf-8"))

    def get_res(sid: str, arm: str, axis: str, tlbl: str) -> dict[str, str]:
        return next(
            r for r in res_f
            if r["scenario_id"] == sid and r["arm"] == arm
            and r["constraint_axis"] == axis and r["threshold_label"] == tlbl
        )

    arch_nice = {
        "ARCH_P1_MINIMAL_CRASH": "Minimal Crash",
        "ARCH_P1_HAS_CODE_ROUGE": "HAS Code Rouge",
        "ARCH_P1_WAITAHA_CONCURRENT": "Waitaha Conc.",
        "ARCH_P1_UHSUSSEX_RED_ABX": "UHSussex/SMFM",
    }
    t1_headers = ["Generic P1 Model", "P1 Ret.", "|B(s)|", "Staffing", "Budget", "Status", "P1 DDI", "P4 DDI", "Comp.", "Function IDs"]
    t1_rows = [
        [
            arch_nice.get(r["archetype_id"], r["archetype_id"]),
            r["p1_retained_mandatory_functions"] if r["p1_retained_mandatory_functions"] else "—",
            r["denominator_B_s_count"],
            "Day (9u)" if "DAY" in r["staffing_pattern"] else "Lean (7u)",
            r["max_delta_ddi_budget"],
            "Feasible" if r["comparability_class"] == "COMPARABLE_FEASIBLE" else "Infeasible",
            r["p1_t_delivery"],
            r["p4_t_delivery"],
            r["incremental_recovered_count"],
            r["recovered_functions"].replace(";", ", ") if r["recovered_functions"] else "—",
        ]
        for r in comp
    ]
    write_csv(OUT_TAB / "Table1_protocol_comparator_matrix.csv", t1_headers, t1_rows)

    abl_nice = {
        "ABL_NONE_P1_CONSTRAINED": "No operators (P0ops)",
        "ABL_OP_A_ROLE_SEP_ONLY": "Op A: Role separation only",
        "ABL_OP_B_PRE_ALERT_ONLY": "Op B: Temporal shift only",
        "ABL_OP_C_SPATIAL_ONLY": "Op C: Spatial relocation only",
        "ABL_OP_D_DECOMP_ONLY": "Op D: Task decomposition only",
        "ABL_OP_E_READINESS_ONLY": "Op E: Preparatory readiness only",
        "ABL_JOINT_ALL_OPS_ZERO_DELAY": "Joint P4 (all operators A–E)",
    }
    t2_headers = ["Staffing (Hyp.)", "Ablation Arm", "Completed", "Gain vs P0ops", "Interaction I", "Completed IDs"]
    t2_rows = [
        [
            "Day (9u)" if "DAY" in r["staffing_pattern"] else "Lean (7u)",
            abl_nice[r["ablation_id"]],
            r["recovered_count"],
            r["incremental_vs_p0ops"],
            r["interaction_vs_sum_single_ops"],
            r["recovered_functions"].replace(";", ", ") if r["recovered_functions"] else "—",
        ]
        for r in abl if r["ablation_id"] in abl_nice
    ]
    write_csv(OUT_TAB / "Table2_p0ops_vs_p4_ablation.csv", t2_headers, t2_rows)

    t3_keys = [
        ("DAY_READY_SUDDEN", "OPTIONAL_PERSON_TIME_CAP", "UNCONSTRAINED"),
        ("DAY_READY_SUDDEN", "OPTIONAL_PERSON_TIME_CAP", "MAX_OPT_PT_2.0"),
        ("DAY_READY_SUDDEN", "OPTIONAL_PERSON_TIME_CAP", "MAX_OPT_PT_1.0"),
        ("DAY_READY_SUDDEN", "OPTIONAL_PERSON_TIME_CAP", "MAX_OPT_PT_0.5"),
        ("DAY_READY_SUDDEN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_7"),
        ("DAY_READY_SUDDEN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_8"),
        ("OFFHOURS_LEAN_SUDDEN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_6"),
        ("OFFHOURS_LEAN_SUDDEN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_7"),
        ("SURGEON_LOCKED_SUDDEN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_7"),
        ("SURGEON_LOCKED_SUDDEN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_8"),
    ]
    t3_headers = ["Scenario (Cap. Units)", "C14 Restriction", "Threshold", "P0ops", "P4", "P4 Completed IDs", "Delta Unused Cap."]
    t3_rows = []
    for sid, axis, tlbl in t3_keys:
        rp0 = get_res(sid, "P0_NO_OPS", axis, tlbl)
        rp4 = get_res(sid, "P4_REDESIGN", axis, tlbl)
        t3_rows.append([
            f"{sid.replace('_SUDDEN','').replace('_',' ').title()} ({rp4['total_staff_headcount']}u)",
            "Opt. PT Cap" if "OPT" in axis else "Agg. Floor Q_min",
            tlbl.replace("UNCONSTRAINED", "Unconstrained").replace("MAX_OPT_PT_", "B_opt <= ").replace("MIN_FREE_ROLES_", "Q_min >= "),
            rp0["recovered_count"] if rp0["comparability_class"] == "COMPARABLE_FEASIBLE" else "Infeasible",
            rp4["recovered_count"] if rp4["comparability_class"] == "COMPARABLE_FEASIBLE" else "Infeasible",
            rp4["recovered_functions"].replace(";", ", ") if rp4["recovered_functions"] else "—",
            rp4["delta_unused_qualified_capacity"] if rp4["delta_unused_qualified_capacity"] else "NA",
        ])
    write_csv(OUT_TAB / "Table3_aggregate_reserve_frontier.csv", t3_headers, t3_rows)

    hyp_map = {
        "RC01": "Pre-transfer structured SBAR handover plus arrival delta-recheck may reduce elective OR handover delays while preserving information currency (untested clinically).",
        "RC02": "Pre-verified lean instrument trays and synchronized initial counting before incision may reduce count-related elective delays without weakening two-person verification (untested clinically).",
        "RC03": "Explicit READY/RESET/NOT_READY OR state tracking and pre-checked sterile stock may prevent avoidable readiness bottlenecks in elective lists (untested clinically).",
        "RC04": "Relocating two-role sign-in to in-OR positioning strictly before induction may streamline routine start-up without corridor distraction (untested clinically).",
        "RC05": "Retain an explicit three-role pre-incision Team Time-Out pause in routine care; do NOT compress or delegate away surgeon participation.",
        "RC06": "Conducting structured debriefing and VTE checks after closure outside the sterile field is a post-closure workflow hypothesis; clinical and turnaround effects are untested.",
    }
    ev_map = {
        "RC01": "Model: zero-delay F01 completion in Day READY despite handover overhead (illustrative grid; empirical effect unknown).",
        "RC02": "Model: zero-delay F06 completion in Day READY without radiograph fallback (illustrative grid; empirical effect unknown).",
        "RC03": "Model: prevents NOT_READY and stockout infeasibility (WC03/WC05); reset maintenance cost not empirically measured.",
        "RC04": "Documentary (Waitaha GLM0040) + model: zero-delay F04 completion before induction (empirical effect unknown).",
        "RC05": "Model: requires explicit +0.05 pause when surgeon has zero slack; verdict: retain explicit stop, do not compress.",
        "RC06": "Model: scheduled strictly after closure (DEBRIEF_VTE [2.60, 2.75]); OR-turnaround and clinical outcomes NOT optimized or measured.",
    }
    t4_headers = ["ID", "Emergency Mechanism", "Testable Routine-Care Hypothesis", "Model/Documentary Scope & Status", "Mandatory Safety Guardrail"]
    t4_rows = [[r["candidate_id"], r["mechanism"], hyp_map[r["candidate_id"]], ev_map[r["candidate_id"]], r["safety_guardrail"]] for r in routine]
    write_csv(OUT_TAB / "Table4_routine_care_translation.csv", t4_headers, t4_rows)

    a1_headers = ["Model Component", "Illustrative Specification (Dimensionless Relative to T_transfer = 1.0)"]
    a1_rows = [
        ["Time grid & horizon", "Uniform tick Delta_t = 0.05; corridor transfer 0.90 + in-OR positioning 0.10 = 1.00; nominal Minimal Crash incision = 1.60, delivery = 2.00, closure end = 2.60."],
        ["Mandatory GA chain", "TRANSFER (0.90) -> POSITIONING (0.10) -> INDUCTION (0.50, ANAESTHETIST) -> SKIN_PREP_DRAPE (0.10, SURGEON) -> DELIVERY (0.40, SURGEON) -> CLOSURE (0.30, SURGEON); plus gap-free ANAES_CONTINUOUS_CARE (C13) through CLOSURE end."],
        ["Candidate functions B(s)", "F01 Handover (send 0.25 + recv 0.25 + delta-recheck 0.10); F03 IFU Scrub (0.80 incl. 0.05 setup); F04 Two-role Sign-In (0.10 pre-induction); F05 Three-role Time-Out (0.05 post-prep); F06 Two-person Counts (init 0.60 + final 0.30; else mandatory radiograph fallback C09); F11 Antibiotics (prep 0.05 + allergy 0.05 + admin 0.10); F14 Warming setup proxy (0.20)."],
        ["Hypothetical staffing units", "Full Day (9 units): 1 each of SURGEON, ANAESTHETIST, SCRUB_NURSE, CIRC_NURSE, ANAES_ASSISTANT, MIDWIFE_COORD, TRANSPORT_ESCORT, NEONATAL_TEAM, ASSISTANT_SURGEON. Lean Off-Hours (7 units): CIRC_NURSE = 0, ANAES_ASSISTANT = 0."],
        ["Hard exclusions & scope", "GA-only pathway lock; F08 (neuraxial) and F09 (catheterization) unmodeled; T12 and T14 hard-excluded (C10); C14+C13 restricted to single-unit continuous-care roles."],
    ]
    write_csv(OUT_TAB / "Appendix_TableA1_model_schema.csv", a1_headers, a1_rows)

    a2_headers = ["Scenario", "C14 Threshold", "Window", "Roles with min q_r = 0", "Unavailable Roles"]
    a2_rows = []
    for scen, tlbl in [
        ("DAY_READY_SUDDEN", "MIN_FREE_ROLES_7"),
        ("DAY_READY_SUDDEN", "MAX_OPT_PT_2.0"),
        ("OFFHOURS_LEAN_SUDDEN", "UNCONSTRAINED"),
        ("SURGEON_LOCKED_SUDDEN", "MIN_FREE_ROLES_7"),
    ]:
        for win in ("NOMINAL_PRE_INDUCTION_0.50_1.00", "NOMINAL_INDUCTION_1.00_1.50"):
            sub = [r for r in diag if r["scenario_id"] == scen and r["arm"] == "P4_REDESIGN" and r["threshold_label"] == tlbl and r["window_name"] == win]
            if not sub:
                continue
            zroles = [r["role"].replace("MIDWIFE_COORDINATOR", "MIDWIFE_COORD") for r in sub if r["role_unavailable_in_window"] == "True" and int(r["role_capacity_units"]) > 0]
            unav = [r["role"].replace("MIDWIFE_COORDINATOR", "MIDWIFE_COORD") for r in sub if int(r["role_capacity_units"]) == 0]
            a2_rows.append([
                scen.replace("_SUDDEN", "").replace("_", " ").title(),
                tlbl.replace("UNCONSTRAINED", "Unconstrained").replace("MIN_FREE_ROLES_", "Q_min >= ").replace("MAX_OPT_PT_", "B_opt <= "),
                "[0.50, 1.00)" if "0.50" in win else "[1.00, 1.50)",
                ", ".join(zroles) if zroles else "—",
                ", ".join(unav) if unav else "—",
            ])
    write_csv(OUT_TAB / "Appendix_TableA2_role_window_diagnostics.csv", a2_headers, a2_rows)

    # 3. Computed numerical summary (no hardcoded outputs)
    prov_counts = dict(Counter(r["documentary_status"] for r in prov))
    n_wit_total = len(wit_c14)
    n_wit_opt = sum(1 for v in wit_c14.values() if v.get("arm_status") == "OPTIMAL" and len(v.get("schedule", {})) > 0)
    n_wit_inf = sum(1 for v in wit_c14.values() if v.get("arm_status") == "INFEASIBLE" and len(v.get("schedule", {})) == 0)

    def abl_cnt(staff_substr: str, aid: str) -> int:
        row = next(r for r in abl if staff_substr in r["staffing_pattern"] and r["ablation_id"] == aid)
        return int(row["recovered_count"])

    summary = {
        "provenance_total": len(prov),
        "provenance_counts": prov_counts,
        "zero_delay_day_p4": abl_cnt("DAY", "ABL_JOINT_ALL_OPS_ZERO_DELAY"),
        "zero_delay_day_p0ops": abl_cnt("DAY", "ABL_NONE_P1_CONSTRAINED"),
        "zero_delay_lean_p4": abl_cnt("LEAN", "ABL_JOINT_ALL_OPS_ZERO_DELAY"),
        "zero_delay_lean_p0ops": abl_cnt("LEAN", "ABL_NONE_P1_CONSTRAINED"),
        "c14_day_q7_p4": int(get_res("DAY_READY_SUDDEN", "P4_REDESIGN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_7")["recovered_count"]),
        "c14_day_q7_p0ops": int(get_res("DAY_READY_SUDDEN", "P0_NO_OPS", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_7")["recovered_count"]),
        "c14_lean_q6_p4": int(get_res("OFFHOURS_LEAN_SUDDEN", "P4_REDESIGN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_6")["recovered_count"]),
        "c14_lean_q6_p0ops": int(get_res("OFFHOURS_LEAN_SUDDEN", "P0_NO_OPS", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_6")["recovered_count"]),
        "c14_lean_q7_p4_status": get_res("OFFHOURS_LEAN_SUDDEN", "P4_REDESIGN", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_7")["arm_status"],
        "c14_lean_q7_p0ops_status": get_res("OFFHOURS_LEAN_SUDDEN", "P0_NO_OPS", "CRITICAL_WINDOW_MIN_FREE_ROLES", "MIN_FREE_ROLES_7")["arm_status"],
        "c14_records_total": n_wit_total,
        "c14_optimal_feasible_schedules": n_wit_opt,
        "c14_infeasible_records": n_wit_inf,
    }
    (OUT_ROOT / "REPRODUCTION_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    run_step("scripts/build_gate2a1_provenance.py")
    run_step("scripts/run_gate2a_sweeps.py")
    run_step("scripts/run_gate2c_reserve_frontier.py")
    run_step("scripts/generate_gate2a_figures.py")
    summary = export_figures_and_tables()
    print("[reproduce] Complete:", json.dumps(summary))


if __name__ == "__main__":
    main()
