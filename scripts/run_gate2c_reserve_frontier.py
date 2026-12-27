#!/usr/bin/env python3
"""Gate 2C Bounded Reserve-Constrained Zero-Delay Frontier Experiment & Figure 8 Generator.

Maps maximum recoverable eligible full functions at exact zero added DDI (DeltaDDI = 0)
against two prespecified experimental reserve constraints across 4 canonical scenarios
(DAY_READY_SUDDEN, OFFHOURS_LEAN_SUDDEN, SURGEON_LOCKED_SUDDEN, DAY_NOTREADY_SUDDEN),
comparing P1_BASELINE, P0_NO_OPS, and P4_REDESIGN under identical matched state/resources.

ALL thresholds are experimental parameters ONLY (no universal clinical minimum established).
ALL parameters are dimensionless hypothetical values relative to T_transfer = 1.0.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cat1_redesign.gate2a_solver import (
    Gate2AScenario,
    compare_attention_vs_matched_baseline,
    solve_exact_milp,
)
from run_gate2a_sweeps import ARCHETYPE_DEFS, _sched_to_witness, build_ga_archetype_instance

GATE2C_DIR = ROOT / "gate2c"
FIG_DIR = ROOT / "figures"
GATE2C_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.3,
    "svg.hashsalt": "cat1_redesign_gate2c_20261227",
})

GA_COV = (("ANAESTHETIST", "INDUCTION", "CLOSURE"),)


def run_reserve_experiment() -> tuple[list[dict[str, object]], dict[str, object]]:
    cfg = yaml.safe_load((ROOT / "config" / "gate2a_config.yaml").read_text(encoding="utf-8"))
    ts = int(cfg["gate2a"]["time_scale_default"])
    b_funcs = ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"]

    scenarios = [
        ("DAY_READY_SUDDEN", dict(cfg["staffing_patterns"]["FULL_DAY_HYPOTHETICAL"]["capacities"]), "READY", False),
        ("OFFHOURS_LEAN_SUDDEN", dict(cfg["staffing_patterns"]["LEAN_OFFHOURS_HYPOTHETICAL"]["capacities"]), "READY", False),
        ("SURGEON_LOCKED_SUDDEN", dict(cfg["staffing_patterns"]["SURGEON_ESCORT_LOCKED_HYPOTHETICAL"]["capacities"]), "READY", True),
        ("DAY_NOTREADY_SUDDEN", dict(cfg["staffing_patterns"]["FULL_DAY_HYPOTHETICAL"]["capacities"]), "NOT_READY", False),
    ]

    # Prespecified experimental thresholds (chosen before solving)
    opt_pt_thresholds: list[float | None] = [None, 3.0, 2.0, 1.0, 0.5, 0.0]
    window_free_thresholds: list[int] = [0, 5, 6, 7, 8]
    # Pre-declared critical windows anchored to nominal arrival/induction clocks:
    # W1 pre-induction [0.50, 1.00], W2 pre-incision [1.00, 1.50]
    CRIT_WINDOWS = ((0.50, 1.00), (1.00, 1.50))

    rows: list[dict[str, object]] = []
    witnesses: dict[str, object] = {}

    for sid, caps, rstate, slock in scenarios:
        tot_headcount = sum(caps.values())
        # Solve matched unconstrained P1 baseline once per scenario
        p1_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P1_BASELINE", surgeon_locked_to_transfer=slock)
        p1_scen = Gate2AScenario(
            f"{sid}_P1", "ARCH_P1_MINIMAL_CRASH", room_state=rstate,  # type: ignore[arg-type]
            staff_capacities=caps, benchmark_functions=(), required_continuous_coverage=GA_COV,
        )
        p1_out = solve_exact_milp(p1_scen, p1_tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=1.2, time_scale=ts)
        p1_ok = p1_out.status in ("OPTIMAL", "OPTIMAL_STAGE2_STAGE3_SUBOPTIMAL") and p1_out.evaluation is not None
        p1_td = p1_out.evaluation.t_delivery if p1_ok else 2.00
        p1_ti = p1_out.evaluation.t_incision if p1_ok else 1.60

        p0_tasks = build_ga_archetype_instance(
            "ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN", surgeon_locked_to_transfer=slock,
            allow_op_a_role_sep=False, allow_op_b_pre_alert=False, allow_op_c_spatial=False,
            allow_op_d_decomp=False, allow_op_e_readiness=False,
        )
        p4_tasks = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN", surgeon_locked_to_transfer=slock)

        def _eval_arm(arm_name: str, tasks_d, constraint_axis: str, thresh_label: str, thresh_val: float, max_opt_pt=None, win_res=()):
            sc = Gate2AScenario(
                f"{sid}_{arm_name}_{constraint_axis}_{thresh_label}", "ARCH_P1_MINIMAL_CRASH",
                baseline_incision_time=p1_ti, baseline_delivery_time=p1_td,
                room_state=rstate,  # type: ignore[arg-type]
                staff_capacities=caps, benchmark_functions=b_funcs,  # type: ignore[arg-type]
                required_continuous_coverage=GA_COV,
                critical_window_min_total_reserve=win_res,
                max_optional_person_time=max_opt_pt,
            )
            out = solve_exact_milp(sc, tasks_d, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0, time_scale=ts)
            ok = out.status in ("OPTIMAL", "OPTIMAL_STAGE2_STAGE3_SUBOPTIMAL") and out.evaluation is not None
            err_st = {"UNKNOWN_TIMEOUT", "INVALID_INPUT", "SOLVER_ERROR", "INVALID_VERIFIER_REJECTED"}
            if p1_out.status in err_st or out.status in err_st:
                ccls = "UNKNOWN_OR_ERROR_STATUS"
            elif (not p1_ok) and (not ok):
                ccls = "UNCHANGED_INFEASIBLE"
            elif p1_ok and (not ok):
                ccls = "INFEASIBLE_UNDER_RESERVE_CONSTRAINT"
            elif (not p1_ok) and ok:
                ccls = "IMPROVED_READINESS_FEASIBLE"
            else:
                ccls = "COMPARABLE_FEASIBLE"

            attn_cmp = compare_attention_vs_matched_baseline(sc, out.schedule, out.evaluation, p1_out.schedule, p1_out.evaluation) if (ccls == "COMPARABLE_FEASIBLE" and p1_ok and ok) else None
            ev = out.evaluation
            rec_cnt = ev.recovered_count if (ccls == "COMPARABLE_FEASIBLE" and ev) else 0
            rec_ids = ";".join(ev.recovered_functions) if (ccls == "COMPARABLE_FEASIBLE" and ev) else ""
            wkey = f"{sid}_{arm_name}_{constraint_axis}_{thresh_label}"
            witnesses[wkey] = {
                "scenario_id": sid, "arm": arm_name, "constraint_axis": constraint_axis,
                "threshold_label": thresh_label, "comparability_class": ccls,
                "input_config": {
                    "room_state": rstate, "surgeon_locked": slock, "staff_capacities": caps,
                    "p1_t_incision": round(p1_ti, 4) if p1_ok else None,
                    "p1_t_delivery": round(p1_td, 4) if p1_ok else None,
                    "max_optional_person_time": max_opt_pt,
                    "critical_window_min_total_reserve": [list(x) for x in win_res],
                },
                "p1_status": p1_out.status, "arm_status": out.status,
                "recovered_count": rec_cnt, "recovered_functions": list(ev.recovered_functions) if (ccls == "COMPARABLE_FEASIBLE" and ev) else [],
                "delta_ddi": round(ev.delta_ddi, 4) if (ccls == "COMPARABLE_FEASIBLE" and ev) else None,
                "objective_bound": out.objective_bound, "mip_gap": out.mip_gap,
                "grid_resolution": out.grid_resolution,
                "violations": ev.violations if ev else [],
                "schedule": _sched_to_witness(out.schedule),
            }
            rows.append({
                "scenario_id": sid,
                "arm": arm_name,
                "total_staff_headcount": tot_headcount,
                "constraint_axis": constraint_axis,
                "threshold_label": thresh_label,
                "threshold_numeric": thresh_val,
                "comparability_class": ccls,
                "p1_status": p1_out.status,
                "arm_status": out.status,
                "p1_t_delivery": round(p1_td, 4) if p1_ok else "NA",
                "arm_t_delivery": round(ev.t_delivery, 4) if (ccls == "COMPARABLE_FEASIBLE" and ev) else "NA",
                "actual_delta_ddi": round(ev.delta_ddi, 4) if (ccls == "COMPARABLE_FEASIBLE" and ev) else "NA",
                "recovered_count": rec_cnt if ccls == "COMPARABLE_FEASIBLE" else "NA",
                "denominator_count": len(b_funcs),
                "recovered_functions": rec_ids,
                "objective_bound": out.objective_bound if out.objective_bound is not None else "NA",
                "mip_gap": out.mip_gap if out.mip_gap is not None else "NA",
                "p4_unique_used_person_time": attn_cmp["p4_used_person_time"] if attn_cmp else "NA",
                "delta_unused_qualified_capacity": attn_cmp["delta_unused_qualified_capacity"] if attn_cmp else "NA",
                "pre_induction_reserve_w05": round(ev.pre_induction_reserve, 4) if (ccls == "COMPARABLE_FEASIBLE" and ev) else "NA",
                "pre_incision_reserve_w05": round(ev.pre_incision_reserve, 4) if (ccls == "COMPARABLE_FEASIBLE" and ev) else "NA",
            })

        # Axis A: Optional person-time budget cap
        for thr in opt_pt_thresholds:
            lbl = "UNCONSTRAINED" if thr is None else f"MAX_OPT_PT_{thr:.1f}"
            tnum = -1.0 if thr is None else float(thr)
            _eval_arm("P0_NO_OPS", p0_tasks, "OPTIONAL_PERSON_TIME_CAP", lbl, tnum, max_opt_pt=thr)
            _eval_arm("P4_REDESIGN", p4_tasks, "OPTIONAL_PERSON_TIME_CAP", lbl, tnum, max_opt_pt=thr)

        # Axis B: Critical-window minimum free qualified roles floor
        for mf in window_free_thresholds:
            lbl = "UNCONSTRAINED" if mf == 0 else f"MIN_FREE_ROLES_{mf}"
            w_con = () if mf == 0 else tuple((w0, w1, mf) for w0, w1 in CRIT_WINDOWS)
            _eval_arm("P0_NO_OPS", p0_tasks, "CRITICAL_WINDOW_MIN_FREE_ROLES", lbl, float(mf), win_res=w_con)
            _eval_arm("P4_REDESIGN", p4_tasks, "CRITICAL_WINDOW_MIN_FREE_ROLES", lbl, float(mf), win_res=w_con)

    with (GATE2C_DIR / "reserve_constrained_frontier.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (GATE2C_DIR / "reserve_witnesses.json").write_text(json.dumps(witnesses, indent=2), encoding="utf-8")

    # Export ex-post per-role/window diagnostic table (NOT per-role optimization or cognitive metric)
    diag_specs = [
        ("DAY_READY_SUDDEN", "UNCONSTRAINED", "CRITICAL_WINDOW_MIN_FREE_ROLES"),
        ("DAY_READY_SUDDEN", "MIN_FREE_ROLES_7", "CRITICAL_WINDOW_MIN_FREE_ROLES"),
        ("OFFHOURS_LEAN_SUDDEN", "UNCONSTRAINED", "CRITICAL_WINDOW_MIN_FREE_ROLES"),
        ("OFFHOURS_LEAN_SUDDEN", "MIN_FREE_ROLES_6", "CRITICAL_WINDOW_MIN_FREE_ROLES"),
        ("SURGEON_LOCKED_SUDDEN", "UNCONSTRAINED", "CRITICAL_WINDOW_MIN_FREE_ROLES"),
    ]
    diag_rows: list[dict[str, object]] = []
    for sid, tlbl, axis in diag_specs:
        for arm_name in ("P0_NO_OPS", "P4_REDESIGN"):
            wd = witnesses.get(f"{sid}_{arm_name}_{axis}_{tlbl}")
            if not wd or wd["comparability_class"] != "COMPARABLE_FEASIBLE":
                continue
            caps_d = wd["input_config"]["staff_capacities"]
            sched_list = wd["schedule"]
            for wname, w0, w1 in (("NOMINAL_PRE_INDUCTION_0.50_1.00", 0.50, 1.00), ("NOMINAL_INDUCTION_1.00_1.50", 1.00, 1.50)):
                for role, cap in caps_d.items():
                    pts = sorted({w0, w1} | {t["start"] for t in sched_list if t["role"] == role and w0 < t["start"] < w1} | {t["end"] for t in sched_list if t["role"] == role and w0 < t["end"] < w1})
                    min_q = cap
                    int_q = 0.0
                    for a, b in zip(pts[:-1], pts[1:]):
                        if b - a <= 1e-9:
                            continue
                        mid = 0.5 * (a + b)
                        busy = min(cap, sum(1 for t in sched_list if t["role"] == role and t["start"] <= mid < t["end"]))
                        q_val = max(0, cap - busy)
                        min_q = min(min_q, q_val)
                        int_q += q_val * (b - a)
                    diag_rows.append({
                        "scenario_id": sid,
                        "arm": arm_name,
                        "threshold_label": tlbl,
                        "window_name": wname,
                        "role": role,
                        "role_capacity_units": cap,
                        "min_residual_q_r": min_q,
                        "integrated_residual_q_r": round(int_q, 4),
                        "role_unavailable_in_window": (min_q == 0),
                        "diagnostic_scope": "EX_POST_WITNESS_DIAGNOSTIC_NOT_PER_ROLE_OPTIMIZED",
                    })
    with (GATE2C_DIR / "role_window_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        w.writerows(diag_rows)
    return rows, witnesses


def make_fig8_reserve_frontier(rows: list[dict[str, object]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Optional person-time cap vs Zero-Delay Recovered Functions (P4 vs P0ops)
    specs = [
        ("DAY_READY_SUDDEN", "P4_REDESIGN", "Day READY — P4 Redesign", "#1f77b4", "o", "-"),
        ("DAY_READY_SUDDEN", "P0_NO_OPS", "Day READY — P0ops (No Decomp)", "#1f77b4", "o", ":"),
        ("SURGEON_LOCKED_SUDDEN", "P4_REDESIGN", "Surgeon-Locked — P4 Redesign", "#ff7f0e", "^", "--"),
        ("OFFHOURS_LEAN_SUDDEN", "P4_REDESIGN", "Off-hours Lean — P4 Redesign", "#d62728", "s", "-"),
    ]
    for sid, arm, lbl, col, mk, ls in specs:
        sub = [
            r for r in rows
            if r["scenario_id"] == sid and r["arm"] == arm
            and r["constraint_axis"] == "OPTIONAL_PERSON_TIME_CAP"
            and r["comparability_class"] == "COMPARABLE_FEASIBLE"
            and float(r["threshold_numeric"]) >= 0.0
        ]
        sub.sort(key=lambda d: float(d["threshold_numeric"]))
        ax1.plot([float(r["threshold_numeric"]) for r in sub], [int(r["recovered_count"]) for r in sub],
                 label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5)
    ax1.set_title("A. Zero-Delay Recovery vs Optional Task Occupancy Cap\n(Exact ΔDDI = 0; Excludes Mandatory & Fallback Tasks)")
    ax1.set_xlabel("Max Optional Task Occupancy Cap (× T_transfer)")
    ax1.set_ylabel("Recovered Eligible Functions (count / 7)")
    ax1.set_ylim(-0.3, 6.8)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.2)

    # Panel B: Pointwise Floor on TOTAL Unused Capacity Units (Fixed Nominal Windows [0.5,1.0] & [1.0,1.5])
    for sid, arm, lbl, col, mk, ls in [
        ("DAY_READY_SUDDEN", "P4_REDESIGN", "Day READY (9 cap. units) — P4", "#1f77b4", "o", "-"),
        ("SURGEON_LOCKED_SUDDEN", "P4_REDESIGN", "Surgeon-Locked (8 cap. units) — P4", "#ff7f0e", "^", "--"),
        ("OFFHOURS_LEAN_SUDDEN", "P4_REDESIGN", "Off-hours Lean (7 cap. units) — P4", "#d62728", "s", "-"),
    ]:
        sub = [
            r for r in rows
            if r["scenario_id"] == sid and r["arm"] == arm
            and r["constraint_axis"] == "CRITICAL_WINDOW_MIN_FREE_ROLES"
            and r["comparability_class"] == "COMPARABLE_FEASIBLE"
        ]
        sub.sort(key=lambda d: float(d["threshold_numeric"]))
        ax2.plot([float(r["threshold_numeric"]) for r in sub], [int(r["recovered_count"]) for r in sub],
                 label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5)
        inf_pts = [
            float(r["threshold_numeric"]) for r in rows
            if r["scenario_id"] == sid and r["arm"] == arm
            and r["constraint_axis"] == "CRITICAL_WINDOW_MIN_FREE_ROLES"
            and r["comparability_class"] == "INFEASIBLE_UNDER_RESERVE_CONSTRAINT"
        ]
        if inf_pts:
            ax2.scatter(inf_pts, [-0.15] * len(inf_pts), marker="x", s=45, color=col, zorder=5)
    ax2.text(6.95, 0.25, "× = Infeasible\n(never plotted as 0)", fontsize=6.8, color="#444444", ha="center")
    ax2.set_title("B. Pointwise Floor on Total Unused Capacity Units\n(Fixed Nominal Windows [0.5,1.0] & [1.0,1.5]; Excl. 1.5–1.6)")
    ax2.set_xlabel("Aggregate Floor Q_min on Total Unused Units (0 = Unconstrained)")
    ax2.set_ylabel("Recovered Eligible Functions (count / 7)")
    ax2.set_ylim(-0.45, 6.8)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.0)

    fig.suptitle(
        "Gate 2C Aggregate Reserve-Constrained Zero-Delay Frontier (GA Only; Structural Proxy — NOT Per-Role or Cognitive)",
        fontsize=9.4, fontweight="bold", y=1.02,
    )
    fig.savefig(FIG_DIR / "fig8_reserve_constrained_frontier.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig8_reserve_constrained_frontier.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    rows, witnesses = run_reserve_experiment()
    make_fig8_reserve_frontier(rows)
    print(f"Gate 2C reserve frontier complete: {len(rows)} rows, {len(witnesses)} witnesses, fig8 PNG+SVG generated")


if __name__ == "__main__":
    main()
