"""Integrity tests for Gate 0 and Gate 1 machine-readable CSV tables."""

from __future__ import annotations

import csv
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _read_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_gate0_tables_nonempty_and_consistent() -> None:
    search = _read_csv("gate0/search_log.csv")
    screen = _read_csv("gate0/screening_log.csv")
    registry = _read_csv("gate0/source_registry.csv")
    pairs = _read_csv("gate0/protocol_pairs.csv")
    ev = _read_csv("gate0/evidence_map.csv")
    nov = _read_csv("gate0/novelty_matrix.csv")

    assert len(search) >= 12
    assert len(screen) >= 200
    assert len(registry) >= 25
    assert len(pairs) >= 7
    assert len(ev) >= 12
    assert len(nov) >= 6

    # Verify Antoine Beclere provenance rule respected
    ab = [r for r in registry if r["source_id"] == "SRC09C"]
    assert len(ab) == 1
    assert ab[0]["retrieval_status"] == "NOT_LOCATED_WITH_VERIFIED_PROVENANCE"

    # Verify SMFM reaffirmation status recorded
    smfm = [r for r in registry if r["source_id"] == "SRC02"]
    assert len(smfm) == 1
    assert "Reaffirmed 2025" in smfm[0]["version_date"]


def test_gate1_task_atlas_matches_schema_and_excludes_unvalidated() -> None:
    schema = yaml.safe_load((ROOT / "gate1/task_atlas_schema.yaml").read_text(encoding="utf-8"))
    expected_cols = [f["name"] for f in schema["fields"]]
    atlas = _read_csv("gate1/task_atlas.csv")
    assert len(atlas) >= 18
    assert list(atlas[0].keys()) == expected_cols

    # Verify no blank required cells
    for row in atlas:
        for col in expected_cols:
            assert row[col].strip() != "", f"Blank cell in {row['task_id']}.{col}"

    # Verify T12 (pre-transfer back prep/LA patch) and T14 (suprapubic puncture) are hard-excluded
    by_id = {r["task_id"]: r for r in atlas}
    assert by_id["T12"]["evidence_grade_status"] == "EXCLUDED_UNVALIDATED_HYPOTHESIS"
    assert by_id["T14"]["evidence_grade_status"] == "EXCLUDED_UNVALIDATED_HYPOTHESIS"
    assert by_id["T12"]["routine_care_transfer_potential"] == "NONE_DO_NOT_EXPORT"
    assert by_id["T14"]["routine_care_transfer_potential"] == "NONE_DO_NOT_EXPORT"


def test_gate1_crosswalk_and_matrices_nonempty() -> None:
    reg_ids = {r["source_id"] for r in _read_csv("gate0/source_registry.csv")}
    atlas = _read_csv("gate1/task_atlas.csv")
    by_id = {r["task_id"]: r for r in atlas}
    task_ids = set(by_id.keys())

    cw = _read_csv("gate1/protocol_task_crosswalk.csv")
    assert len(cw) >= 10
    for row in cw:
        for sid in row["source_id"].split(";"):
            if "-" not in sid:
                assert sid in reg_ids, f"Unknown source_id {sid} in crosswalk"
        for tid in row["task_id"].split(";"):
            assert tid in task_ids, f"Unknown task_id {tid} in crosswalk"

    # Verify foreign-key integrity: every baseline_function_id in task_atlas exists in omission_recovery_matrix
    omission = _read_csv("gate1/omission_recovery_matrix.csv")
    func_ids = {r["baseline_function_id"] for r in omission}
    for row in atlas:
        assert row["baseline_function_id"] in func_ids, (
            f"Broken FK: {row['task_id']}.baseline_function_id={row['baseline_function_id']} not in omission_recovery_matrix"
        )

    # Verify dependency phase-order consistency (prerequisite earliest start <= dependent latest completion)
    def _phase_num(ph: str) -> int:
        return int(ph.replace("PH", "")) if ph.startswith("PH") else 99

    for row in atlas:
        deps = row["subtask_or_dependency_ids"]
        if deps in ("NONE", "EXCLUDED"):
            continue
        dep_latest = _phase_num(row["latest_clinically_acceptable_completion"])
        for pre_id in deps.split(";"):
            assert pre_id in by_id, f"Unknown prerequisite {pre_id} in {row['task_id']}"
            pre_earliest = _phase_num(by_id[pre_id]["earliest_feasible_start"])
            assert pre_earliest <= dep_latest, (
                f"Impossible dependency order: {row['task_id']} (latest {row['latest_clinically_acceptable_completion']}) "
                f"depends on {pre_id} (earliest {by_id[pre_id]['earliest_feasible_start']})"
            )

    assert len(omission) >= 15
    assert len(_read_csv("gate1/constraint_matrix.csv")) >= 12
    assert len(_read_csv("gate1/candidate_redesigns.csv")) >= 10
    assert len(_read_csv("gate1/quantitative_data_feasibility.csv")) >= 6
    assert len(_read_csv("gate1/routine_transfer_matrix.csv")) >= 5
