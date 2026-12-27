"""Public reproducibility parity tests (zero private/manuscript dependencies)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reproduced"


def test_public_01_reproduced_figures_and_tables_present_and_nonempty() -> None:
    figs = sorted(p.name for p in (REP / "figures").iterdir())
    assert figs == [
        "Fig1_swimlane_witness_and_counterexample.png",
        "Fig1_swimlane_witness_and_counterexample.svg",
        "Fig2_2d_frontier_and_capacity_tradeoff.png",
        "Fig2_2d_frontier_and_capacity_tradeoff.svg",
        "Fig3_phase_grid_and_archetype_comparison.png",
        "Fig3_phase_grid_and_archetype_comparison.svg",
        "Fig4_aggregate_reserve_constrained_frontier.png",
        "Fig4_aggregate_reserve_constrained_frontier.svg",
        "Fig5_ablation_stress_and_p5_sensitivity.png",
        "Fig5_ablation_stress_and_p5_sensitivity.svg",
    ]
    for f in figs:
        assert (REP / "figures" / f).stat().st_size > 1000

    tabs = sorted(p.name for p in (REP / "tables").iterdir())
    assert tabs == [
        "Appendix_TableA1_model_schema.csv",
        "Appendix_TableA2_role_window_diagnostics.csv",
        "Table1_protocol_comparator_matrix.csv",
        "Table2_p0ops_vs_p4_ablation.csv",
        "Table3_aggregate_reserve_frontier.csv",
        "Table4_routine_care_translation.csv",
    ]
    for t in tabs:
        rows = list(csv.DictReader((REP / "tables" / t).open(encoding="utf-8")))
        assert len(rows) > 0
        for r in rows:
            for v in r.values():
                assert v is not None and v.strip() != ""


def test_public_02_canonical_numerical_parity() -> None:
    s = json.loads((REP / "REPRODUCTION_SUMMARY.json").read_text(encoding="utf-8"))
    assert s["provenance_total"] == 105
    pc = s["provenance_counts"]
    assert pc["UNKNOWN_NOT_STATED_IN_SOURCE"] == 76
    assert pc["DOCUMENTED_RETAINED"] == 11
    assert pc["DOCUMENTED_ABBREVIATED"] == 9
    assert pc["DOCUMENTED_RELOCATED_CONCURRENT"] == 4
    assert pc["DOCUMENTED_OMITTED"] == 3
    assert pc["CONDITIONALLY_DEFERRED"] == 2

    assert s["zero_delay_day_p4"] == 6 and s["zero_delay_day_p0ops"] == 2
    assert s["zero_delay_lean_p4"] == 2 and s["zero_delay_lean_p0ops"] == 0
    assert s["c14_day_q7_p4"] == 4 and s["c14_day_q7_p0ops"] == 1
    assert s["c14_lean_q6_p4"] == 0 and s["c14_lean_q6_p0ops"] == 0
    assert s["c14_lean_q7_p4_status"] == "INFEASIBLE"
    assert s["c14_lean_q7_p0ops_status"] == "INFEASIBLE"
    assert s["c14_records_total"] == 88
    assert s["c14_optimal_feasible_schedules"] == 60
    assert s["c14_infeasible_records"] == 28
