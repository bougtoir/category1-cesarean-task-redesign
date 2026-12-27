# Category-1 Caesarean Delivery Task-Network Feasibility Model — Reproducibility Package

## Scope and Disclaimer

This repository provides the computational reproducibility code, synthetic dimensionless configurations, independent schedule verifier, automated tests, and table/figure generation scripts for a bounded general-anaesthesia (GA) task-network scheduling model of category-1 caesarean delivery.

- **Synthetic and dimensionless model:** All task durations, capacity units, and reserve thresholds are illustrative dimensionless constructs normalized to transfer time (`T_transfer = 1.0`), not empirical clinical measurements or hospital staffing recommendations.
- **Not clinical validation or clinical guidance:** This code does not analyze patient data, does not establish clinical safety equivalence or clinical outcome benefit, and is **not** a validated clinical protocol or clinical instruction.
- **Explicit exclusions:** Neuraxial anaesthesia (`F08`) and bladder catheterization (`F09`) lie outside the GA-only model denominator. Unvalidated high-risk hypotheses (`T12`, `T14`) are hard-excluded (`C10`).
- **Third-party guidelines:** Protected third-party institutional protocol PDFs are not redistributed; `gate0/source_registry.csv` records public URLs, versions, retrieval dates, and access limitations only.

## Environment and Installation

Tested on Linux (Ubuntu) with Python 3.10.12 and the pinned dependencies in `requirements.txt`:

```bash
python3 -m pip install -r requirements.txt
```

## Full Reproduction (Numbers, Tables 1–4, Appendix Tables A1–A2, Figures 1–5)

Run the end-to-end deterministic solver, independent schedule verifier, table builder, and figure generator from the repository root:

```bash
make -f Makefile.reproduce reproduce
```

Equivalently, without `make`:

```bash
python3 scripts/reproduce_public_tables_and_figures.py
```

This command executes:
1. `scripts/build_gate2a1_provenance.py` — rebuilds the 105-record documentary provenance ledger (`gate2a/protocol_function_provenance.csv`).
2. `scripts/run_gate2a_sweeps.py` — solves the sequential three-stage lexicographic HiGHS MILP and runs independent pure-Python verification for all Gate 2A scenarios, generic `P1` archetypes, `P0ops` vs `P4` ablations, stress tests, and secondary `P5` sensitivity (`gate2a/*.csv`, `gate2a/schedule_witnesses.json`).
3. `scripts/run_gate2c_reserve_frontier.py` — solves and independently verifies all 88 `C14` reserve-constrained scenario–arm–threshold records and ex-post per-role diagnostics (`gate2c/reserve_constrained_frontier.csv`, `gate2c/reserve_witnesses.json`, `gate2c/role_window_diagnostics.csv`).
4. `scripts/generate_gate2a_figures.py` — renders all programmatic PNG (300 dpi) and deterministic SVG figures.
5. Exports the exact published table and figure set under `reproduced/`:
   - `reproduced/figures/Fig1_swimlane_witness_and_counterexample.{png,svg}`
   - `reproduced/figures/Fig2_2d_frontier_and_capacity_tradeoff.{png,svg}`
   - `reproduced/figures/Fig3_phase_grid_and_archetype_comparison.{png,svg}`
   - `reproduced/figures/Fig4_aggregate_reserve_constrained_frontier.{png,svg}`
   - `reproduced/figures/Fig5_ablation_stress_and_p5_sensitivity.{png,svg}`
   - `reproduced/tables/Table1_protocol_comparator_matrix.csv`
   - `reproduced/tables/Table2_p0ops_vs_p4_ablation.csv`
   - `reproduced/tables/Table3_aggregate_reserve_frontier.csv`
   - `reproduced/tables/Table4_routine_care_translation.csv`
   - `reproduced/tables/Appendix_TableA1_model_schema.csv`
   - `reproduced/tables/Appendix_TableA2_role_window_diagnostics.csv`
   - `reproduced/REPRODUCTION_SUMMARY.json`

## Automated Verification Tests

Run the full public computational and integrity test suite:

```bash
make -f Makefile.reproduce test
```

or directly:

```bash
python3 -m pytest -v tests/
```

## License

- Author-written code (`src/`, `scripts/`, `tests/`, `Makefile.reproduce`, `requirements.txt`): **MIT License**.
- Synthetic configurations, structured provenance tables, generated figures/tables, and documentation: **CC-BY-4.0**.
- Third-party institutional documents referenced in `gate0/source_registry.csv` are not relicensed or redistributed. See `LICENSE` for details.
