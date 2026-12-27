#!/usr/bin/env python3
"""Generate deterministic Gate 2A.1 figures (PNG + deterministic SVG) directly from gate2a/*.csv and schedule_witnesses.json."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE2A_DIR = ROOT / "gate2a"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.3,
    "svg.hashsalt": "cat1_redesign_gate2a1_20261227",
})


def load_csv(name: str) -> list[dict[str, str]]:
    with (GATE2A_DIR / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def make_fig4_pareto_and_reserve() -> None:
    rows = load_csv("pareto_frontier_results.csv")
    attn_rows = load_csv("attention_resilience_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    groups = [
        ("DAY_READY_SUDDEN_EQRES", "Day READY Sudden (Eq-Res)", "#1f77b4", "o", "-"),
        ("OFFHOURS_LEAN_SUDDEN_EQRES", "Off-hours Lean Sudden (Eq-Res)", "#d62728", "s", "-"),
        ("SURGEON_LOCKED_SUDDEN_EQRES", "Surgeon-Locked Transfer (Eq-Res)", "#ff7f0e", "^", "--"),
        ("ADDITIONAL_RESOURCE_SUDDEN", "Additional Staff (+2, Separate)", "#2ca02c", "P", "-."),
    ]
    for gid, label, col, mk, ls in groups:
        sub = [r for r in rows if r["scenario_group"] == gid and r["solver_status"] == "OPTIMAL"]
        xs = [float(r["actual_delta_ddi"]) for r in sub]
        ys = [int(r["recovered_count"]) for r in sub]
        ax1.plot(xs, ys, label=label, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5)

    ax1.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(0.012, 2.25, "Zero-delay slice\n(ΔDDI = 0)\nFull 3-role F05\nrequires +0.05", fontsize=7.2, color="#222222")
    ax1.set_title("A. 2D Recovery–Delay Frontier (GA Archetype, |B|=7)")
    ax1.set_xlabel("Actual Delivery Delay ΔDDI vs Matched P1 (× T_transfer)")
    ax1.set_ylabel("Incremental Recovered Functions (count / 7)")
    ax1.set_ylim(1.8, 7.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    # Panel B: Matched P1 vs P4 Structural Person-Time & Unused Qualified Capacity (NOT cognitive measurement)
    keep_ids = ["DAY_READY_SUDDEN_EQRES", "DAY_READY_PREALERT_EQRES", "OFFHOURS_LEAN_SUDDEN_EQRES", "SURGEON_LOCKED_SUDDEN_EQRES"]
    short_labels = {
        "DAY_READY_SUDDEN_EQRES": "Day READY\nSudden",
        "DAY_READY_PREALERT_EQRES": "Day READY\nPre-alert",
        "OFFHOURS_LEAN_SUDDEN_EQRES": "Off-hours\nLean",
        "SURGEON_LOCKED_SUDDEN_EQRES": "Surgeon\nLocked",
    }
    sub_a = [next(r for r in attn_rows if r["scenario_group"] == k) for k in keep_ids]
    x = np.arange(len(sub_a))
    d_used = [float(r["delta_used_person_time"]) for r in sub_a]
    d_unused = [float(r["delta_unused_qualified_capacity"]) for r in sub_a]
    w = 0.36
    ax2.bar(x - w / 2, d_used, width=w, color="#1f77b4", label="Δ Productive Person-Time (P4 − P1)")
    ax2.bar(x + w / 2, d_unused, width=w, color="#d62728", alpha=0.82, label="Δ Unused Qualified Capacity (P4 − P1)")
    ax2.axhline(0.0, color="#222222", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_labels[r["scenario_group"]] for r in sub_a], fontsize=7.5)
    ax2.set_title("B. Matched Structural Capacity Tradeoff (P4 − P1)\n(Proxy Only — NOT Validated Cognitive Metric)")
    ax2.set_ylabel("Person-Time Change (× T_transfer)")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.1)

    fig.suptitle(
        "Gate 2A.1 Parametric 2D Frontier & Matched Capacity Tradeoff (GA Archetype Only; Hypothetical Parameters)",
        fontsize=9.8, fontweight="bold", y=1.02,
    )
    save_fig(fig, "fig4_pareto_and_reserve_frontier")


def make_fig5_phase_diagrams() -> None:
    rows = load_csv("threshold_phase_grid.csv")
    comp = load_csv("protocol_comparator_matrix.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Panel A: Positive-only tau_scrub x tau_count heatmap
    ga = [r for r in rows if r["sweep_axis"] == "tau_scrub_x_tau_count_positive_only"]
    xs = sorted({float(r["tau_scrub"]) for r in ga})
    ys = sorted({float(r["tau_count"]) for r in ga})
    mat = np.zeros((len(ys), len(xs)))
    for r in ga:
        xi = xs.index(float(r["tau_scrub"]))
        yi = ys.index(float(r["tau_count"]))
        mat[yi, xi] = int(r["recovered_count"])
    im = axes[0].imshow(mat, origin="lower", aspect="auto", cmap="YlGnBu", vmin=4, vmax=6)
    for yi in range(len(ys)):
        for xi in range(len(xs)):
            axes[0].text(xi, yi, f"{int(mat[yi, xi])}", ha="center", va="center", color="black" if mat[yi, xi] < 5.5 else "white", fontsize=7.2, fontweight="bold")
    axes[0].set_xticks(range(len(xs)))
    axes[0].set_xticklabels([f"{v:.1f}" for v in xs], fontsize=7.3)
    axes[0].set_yticks(range(len(ys)))
    axes[0].set_yticklabels([f"{v:.1f}" for v in ys], fontsize=7.3)
    axes[0].set_xlabel("τ_scrub / T_transfer (positive clinical range only)")
    axes[0].set_ylabel("τ_count / T_transfer (positive clinical range only)")
    axes[0].set_title("A. Zero-Delay Incremental Recovery (|B|=7)\nPositive-Duration Scrub × Initial Count Grid")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: Matched Generic P1 Protocol Archetypes (Day READY vs Off-hours Lean at ΔDDI=0)
    zero_comp = [r for r in comp if float(r["max_delta_ddi_budget"]) == 0.0]
    archs = [
        ("ARCH_P1_MINIMAL_CRASH", "Minimal\nCrash (|B|=7)"),
        ("ARCH_P1_WAITAHA_CONCURRENT", "Waitaha/RHW\n(|B|=6)"),
        ("ARCH_P1_UHSUSSEX_RED_ABX", "UHSussex/SMFM\n(|B|=5)"),
        ("ARCH_P1_HAS_CODE_ROUGE", "HAS Code\nRouge (|B|=5)"),
    ]
    x = np.arange(len(archs))
    day_vals, off_vals = [], []
    off_infeas = []
    for aid, _ in archs:
        drow = next(r for r in zero_comp if r["archetype_id"] == aid and r["staffing_pattern"] == "FULL_DAY_HYPOTHETICAL")
        orow = next(r for r in zero_comp if r["archetype_id"] == aid and r["staffing_pattern"] == "LEAN_OFFHOURS_HYPOTHETICAL")
        day_vals.append(int(drow["incremental_recovered_count"]) if drow["incremental_recovered_count"] != "NA" else 0)
        if orow["comparability_class"] == "UNCHANGED_INFEASIBLE":
            off_vals.append(0)
            off_infeas.append(True)
        else:
            off_vals.append(int(orow["incremental_recovered_count"]))
            off_infeas.append(False)
    w = 0.36
    axes[1].bar(x - w / 2, day_vals, width=w, color="#1f77b4", label="Day Full Staffing (ΔDDI=0)")
    axes[1].bar(x + w / 2, off_vals, width=w, color="#d62728", alpha=0.85, label="Off-hours Lean Staffing (ΔDDI=0)")
    for i, inf in enumerate(off_infeas):
        if inf:
            axes[1].text(x[i] + w / 2, 0.25, "INFEAS\n(P1&P4)", ha="center", va="bottom", fontsize=6.8, color="#b22222", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in archs], fontsize=7.5)
    axes[1].set_ylabel("Incremental Recovered Functions (above P1)")
    axes[1].set_ylim(0, 7.2)
    axes[1].set_title("B. Matched Generic P1 Protocol Archetypes\n(Already-Retained P1 Functions Excluded from B(s))")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=7.2)

    fig.suptitle("Gate 2A.1 Positive-Duration Phase Grid & Matched Generic Archetype Comparison (GA Scope)", fontsize=9.8, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.30)
    save_fig(fig, "fig5_threshold_phase_diagrams")


def make_fig6_hand_antisepsis_and_counterexample() -> None:
    witnesses = json.loads((GATE2A_DIR / "schedule_witnesses.json").read_text(encoding="utf-8"))
    w_ok = {t["task_id"]: t for t in witnesses["PAR_DAY_READY_SUDDEN_EQRES_d0"]["p4_schedule"]}
    w_ce = {t["task_id"]: t for t in witnesses["PAR_SURGEON_LOCKED_SUDDEN_EQRES_d0"]["p4_schedule"]}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 5.6), sharex=True)

    def draw_task(ax, y, tid, sched, label, color, hatch=""):
        if tid not in sched:
            return
        x0, x1 = sched[tid]["start"], sched[tid]["end"]
        rect = patches.Rectangle((x0, y - 0.32), x1 - x0, 0.64, facecolor=color, edgecolor="#222222", linewidth=0.85, hatch=hatch)
        ax.add_patch(rect)
        ax.text((x0 + x1) / 2, y, label, ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")

    # Panel A: Actual solved witness — Day READY Sudden (ΔDDI=0.0, 6/7 recovered)
    scrub_dur = w_ok["SCRUB"]["end"] - w_ok["SCRUB"]["start"]
    need_f03 = max(0.0, scrub_dur - 0.50)
    ax1.set_title("A. Solved Witness: Day READY Sudden (ΔDDI = 0.00, 6/7 Recovered; F03 Scrub Parallel to Corridor Transfer)", loc="left", fontsize=8.8)
    draw_task(ax1, 2, "TRANSFER", w_ok, "Transfer (0.90)", "#4e79a7")
    draw_task(ax1, 2, "POSITIONING", w_ok, "Pos", "#59a14f")
    draw_task(ax1, 1, "SCRUB", w_ok, f"Full IFU Scrub F03 ({scrub_dur:.2f} incl. setup)", "#2ca02c")
    draw_task(ax1, 1, "SKIN_PREP_DRAPE", w_ok, "Prep", "#b07aa1")
    draw_task(ax1, 1, "DELIVERY", w_ok, "Delivery", "#e15759")
    draw_task(ax1, 1, "CLOSURE", w_ok, "Closure", "#9c755f")
    draw_task(ax1, 0, "INDUCTION", w_ok, "GA Induction (0.50)", "#76b7b2")
    draw_task(ax1, 0, "ANAES_CONTINUOUS_CARE", w_ok, "Continuous Anaesthesia Care (F13, gap-free to Closure)", "#499894")
    ax1.axvline(2.0, color="#d62728", linestyle=":", linewidth=1.2)
    ax1.text(2.02, 2.30, "Delivery (2.00, ΔDDI=0)", fontsize=7.2, color="#d62728")
    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels(["Anaesthetist", "Surgeon", "Alt. Escort"])
    ax1.set_ylim(-0.6, 2.65)
    ax1.grid(True, axis="x", alpha=0.25)

    # Panel B: Actual solved witness — Surgeon-Locked Transfer (ΔDDI=0.0, 5/7 recovered, F03 NOT recovered)
    ax2.set_title(f"B. Solved Counterexample: Surgeon Locked to Transfer (ΔDDI = 0.00 → F03 Blocked; +{need_f03:.2f} for F03, +0.35 for F03+F05)", loc="left", fontsize=8.6, color="#b22222")
    draw_task(ax2, 1, "TRANSFER", w_ce, "Surgeon Transfer (0.90)", "#4e79a7")
    draw_task(ax2, 1, "POSITIONING", w_ce, "Pos", "#59a14f")
    draw_task(ax2, 1, "SKIN_PREP_DRAPE", w_ce, "Prep", "#b07aa1")
    draw_task(ax2, 1, "DELIVERY", w_ce, "Delivery", "#e15759")
    draw_task(ax2, 1, "CLOSURE", w_ce, "Closure", "#9c755f")
    draw_task(ax2, 0, "INDUCTION", w_ce, "GA Induction (0.50)", "#76b7b2")
    draw_task(ax2, 0, "ANAES_CONTINUOUS_CARE", w_ce, "Continuous Anaesthesia Care (F13, gap-free to Closure)", "#499894")
    # Show blocked scrub window
    rect_blk = patches.Rectangle((1.0, 1.0 - 0.32), 0.50, 0.64, facecolor="none", edgecolor="#d62728", linestyle="--", linewidth=1.2)
    ax2.add_patch(rect_blk)
    ax2.text(1.25, 1.0, f"0.50 slack <\n{scrub_dur:.2f} scrub\n(F03 blocked)", ha="center", va="center", fontsize=6.6, color="#b22222", fontweight="bold")
    ax2.axvline(2.0, color="#d62728", linestyle=":", linewidth=1.2)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Anaesthetist", "Surgeon\n(Locked)"])
    ax2.set_ylim(-0.6, 1.75)
    ax2.set_xlim(-0.05, 3.05)
    ax2.set_xlabel("Dimensionless Time (× T_transfer; plotted directly from schedule_witnesses.json — NOT empirical minutes)")
    ax2.grid(True, axis="x", alpha=0.25)

    save_fig(fig, "fig6_hand_antisepsis_and_counterexample")


def make_fig7_ablation_robustness_p5() -> None:
    ab = load_csv("individual_vs_joint_ablation.csv")
    rob = load_csv("robust_vs_existential.csv")
    p5 = load_csv("p5_rfid_whatif_sensitivity.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))

    # Panel A: Matched-lead-time Ablation (all lead_time=0.0, READY room, FULL_DAY_HYPOTHETICAL)
    keep = [
        ("ABL_NONE_P1_CONSTRAINED", "No Ops\n(Base)"),
        ("ABL_OP_A_ROLE_SEP_ONLY", "Op A\nRole Sep"),
        ("ABL_OP_C_SPATIAL_ONLY", "Op C\nSpatial"),
        ("ABL_OP_D_DECOMP_ONLY", "Op D\nDecomp"),
        ("ABL_JOINT_ALL_OPS_ZERO_DELAY", "Joint P4\n(Day Δ=0)"),
    ]
    rmap = {r["ablation_id"]: int(r["recovered_count"]) for r in ab if r["staffing_pattern"] == "FULL_DAY_HYPOTHETICAL"}
    off_joint = next(int(r["recovered_count"]) for r in ab if r["ablation_id"] == "ABL_JOINT_ALL_OPS_ZERO_DELAY" and r["staffing_pattern"] == "LEAN_OFFHOURS_HYPOTHETICAL")
    vals = [rmap[cid] for cid, _ in keep] + [off_joint]
    cols = ["#7f7f7f", "#1f77b4", "#1f77b4", "#1f77b4", "#2ca02c", "#d62728"]
    axes[0].bar(range(len(vals)), vals, color=cols, edgecolor="#222222", linewidth=0.7)
    axes[0].set_xticks(range(len(vals)))
    axes[0].set_xticklabels([lbl for _, lbl in keep] + ["Joint P4\n(Off-hrs)"], fontsize=7.0)
    axes[0].set_ylabel("Incremental Recovered Functions (/ 7)")
    axes[0].set_ylim(0, 7.8)
    axes[0].set_title("A. Same-Lead-Time Ablation\n(All lead_time=0.0, READY OR)")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Deterministic Upper-Duration Stress Test (NOT a proven online robust policy)
    tight = [r for r in rob if r["scenario_id"] == "DAY_READY_TIGHT_OPT_ONLY"]
    hws = [float(r["uncertainty_halfwidth"]) * 100 for r in tight]
    axes[1].plot(hws, [int(r["nominal_recovered"]) for r in tight], "b-o", label="Nominal Zero-Delay", linewidth=1.8)
    axes[1].plot(hws, [int(r["upper_stress_recovered"]) for r in tight], "r-s", label="Deterministic Upper-Bound Stress", linewidth=2.0)
    axes[1].fill_between(
        hws,
        [int(r["upper_stress_recovered"]) for r in tight],
        [int(r["nominal_recovered"]) for r in tight],
        color="#ff9896", alpha=0.25, label="Stress Degradation",
    )
    axes[1].set_xlabel("Optional-Task Duration Inflation (+%)")
    axes[1].set_ylabel("Zero-Delay Recovered Functions (/ 7)")
    axes[1].set_ylim(1.4, 6.8)
    axes[1].set_title("B. Deterministic Upper-Duration Stress\n(NOT an Executable Online Robust Policy)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="lower left", fontsize=7.0)

    # Panel C: Secondary Experimental P5 RFID What-If — Active (p_fail, rho) Correlation Sensitivity
    p5_exc = [r for r in p5 if float(r["exception_resolution_duration"]) == 0.6]
    for rho, col, mk in [(0.0, "#1f77b4", "o"), (0.25, "#ff7f0e", "s"), (0.5, "#d62728", "^")]:
        sub = sorted([r for r in p5_exc if float(r["common_cause_correlation_rho"]) == rho], key=lambda d: float(d["read_failure_rate_p_fail"]))
        axes[2].plot(
            [float(r["read_failure_rate_p_fail"]) * 100 for r in sub],
            [float(r["joint_correlated_failure_prob_hypothetical"]) * 100 for r in sub],
            label=f"ρ = {rho:.2f} (hypothetical)", color=col, marker=mk, linewidth=1.8,
        )
    axes[2].set_xlabel("Hypothetical RFID Read Failure Rate p_fail (%)")
    axes[2].set_ylabel("Correlated Joint Failure Prob. (%)")
    axes[2].set_title("C. SECONDARY P5 RFID What-If (τ_exc=0.6×T)\n(Manual Count Mandatory C09; Hypothetical)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="upper left", fontsize=7.0)

    fig.suptitle("Gate 2A.1 Same-Baseline Ablation, Deterministic Upper-Duration Stress Test, and Separated P5 RFID Sensitivity", fontsize=9.8, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.33)
    save_fig(fig, "fig7_ablation_robustness_and_p5_whatif")


def main() -> None:
    make_fig4_pareto_and_reserve()
    make_fig5_phase_diagrams()
    make_fig6_hand_antisepsis_and_counterexample()
    make_fig7_ablation_robustness_p5()
    print("Generated deterministic Gate 2A.1 figures (PNG + SVG): fig4, fig5, fig6, fig7")


if __name__ == "__main__":
    main()
