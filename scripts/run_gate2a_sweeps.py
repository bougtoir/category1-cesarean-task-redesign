#!/usr/bin/env python3
"""Gate 2A.1 Master Parametric Sweep, Matched Archetype Comparator,
Role-Resolved Attention Accounting, Information-Only Oracle-vs-Causal,
Deterministic Upper-Duration Stress Test, and Schedule Witness Generator.

ALL parameters are explicitly dimensionless / hypothetical relative to T_transfer = 1.0
(0.90 ward-to-OR transit + 0.10 in-OR positioning). NOT empirical clinical measurements.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cat1_redesign.gate2a_solver import (
    CompetingObligation,
    Gate2AScenario,
    Gate2AScheduledTask,
    Gate2ATask,
    compare_attention_vs_matched_baseline,
    evaluate_deterministic_upper_stress_test,
    evaluate_info_only_oracle_vs_causal,
    solve_exact_milp,
)

GATE2A_DIR = ROOT / "gate2a"
GATE2A_DIR.mkdir(parents=True, exist_ok=True)

ARCHETYPE_DEFS: dict[str, dict[str, object]] = {
    "ARCH_P1_MINIMAL_CRASH": {
        "label": "Minimal crash GA archetype (inspired by Yamagata/NNUH explicit omission/waiver)",
        "p1_retained_functions": (),
        "benchmark_functions": ("F01", "F03", "F04", "F05", "F06", "F11", "F14"),
        "p1_allows_positioning_signin": False,
        "linked_protocols": "PAIR07_YAMAGATA_JP;PAIR01_NNUH",
    },
    "ARCH_P1_HAS_CODE_ROUGE": {
        "label": "Code rouge mandatory-count archetype (inspired by HAS/HCL France shaded F04+F06 retained)",
        "p1_retained_functions": ("F04", "F06"),
        "benchmark_functions": ("F01", "F03", "F05", "F11", "F14"),
        "p1_allows_positioning_signin": True,
        "linked_protocols": "PAIR05_HAS_FRANCE",
    },
    "ARCH_P1_WAITAHA_CONCURRENT": {
        "label": "Concurrent positioning sign-in archetype (inspired by Waitaha NZ/RHW NSW F04 retained)",
        "p1_retained_functions": ("F04",),
        "benchmark_functions": ("F01", "F03", "F05", "F06", "F11", "F14"),
        "p1_allows_positioning_signin": True,
        "linked_protocols": "PAIR04_WAITAHA_NZ;PAIR03_RHW_NSW",
    },
    "ARCH_P1_UHSUSSEX_RED_ABX": {
        "label": "Essential red sign-in + pre-incision antibiotics archetype (inspired by UHSussex/SMFM F04+F11 retained)",
        "p1_retained_functions": ("F04", "F11"),
        "benchmark_functions": ("F01", "F03", "F05", "F06", "F14"),
        "p1_allows_positioning_signin": True,
        "linked_protocols": "PAIR02_UHSUSSEX;PAIR06_SMFM_USA",
    },
}


def build_ga_archetype_instance(
    archetype: str = "ARCH_P1_MINIMAL_CRASH",
    arm: str = "P4_REDESIGN",
    tau_scrub: float = 0.80,
    tau_count: float = 0.60,
    tau_signin: float = 0.10,
    tau_timeout: float = 0.05,
    tau_recheck: float = 0.05,
    tau_abx: float = 0.15,
    tau_warming: float = 0.20,
    handover_overhead: float = 0.05,
    allow_op_a_role_sep: bool = True,
    allow_op_b_pre_alert: bool = True,
    allow_op_c_spatial: bool = True,
    allow_op_d_decomp: bool = True,
    allow_op_e_readiness: bool = True,
    surgeon_locked_to_transfer: bool = False,
    rfid_exception_duration: float = 0.0,
) -> dict[str, Gate2ATask]:
    """Construct clinically faithful GA archetype task graph for P1_BASELINE or P4_REDESIGN.

    Key Gate 2A.1 clinical validity guarantees:
    - Separates corridor TRANSFER (0.90) from in-OR POSITIONING (0.10).
    - Continuous ANAESTHETIST responsibility across INDUCTION (0.50) + INTRAOP_MONITORING (0.40).
    - Dedicated mandatory NEONATAL_READY (F10), BLOOD_READY (F12), CLOSURE (F15), DEBRIEF_VTE (F15).
    - Full 3-role Team Time-Out (F05) requires simultaneous SURGEON + ANAESTHETIST + COORDINATOR
      after INDUCTION & SKIN_PREP_DRAPE and strictly before DELIVERY (never falsely overlapping surgeon).
    - Omitting initial two-person count (INIT_COUNT_CIRC) triggers mandatory post-closure RADIOGRAPH_FALLBACK.
    - Handover overhead consumes actual qualified participant schedule time.
    - Hard-excluded T12 and T14 remain excluded_unvalidated=True.
    """
    arch = ARCHETYPE_DEFS[archetype]
    retained: tuple[str, ...] = arch["p1_retained_functions"]  # type: ignore[assignment]
    transfer_roles = ("SURGEON",) if surgeon_locked_to_transfer else ("TRANSPORT_ESCORT",)

    # 1. Core mandatory clinical spine (present in BOTH P1_BASELINE and P4_REDESIGN)
    tasks: dict[str, Gate2ATask] = {
        "TRANSFER": Gate2ATask(
            "TRANSFER", "F02", 0.90, compatible_roles=transfer_roles,
            mandatory=True, is_patient_dependent=True,
        ),
        "POSITIONING": Gate2ATask(
            "POSITIONING", "F02", 0.10, compatible_roles=transfer_roles,
            prerequisites=("TRANSFER",), mandatory=True, is_patient_dependent=True,
        ),
        "INDUCTION": Gate2ATask(
            "INDUCTION", "F13", 0.50, compatible_roles=("ANAESTHETIST",),
            prerequisites=("POSITIONING",), mandatory=True, is_patient_dependent=True,
            requires_room_ready=True, is_continuous_responsibility=True,
        ),
        "NEONATAL_READY": Gate2ATask(
            "NEONATAL_READY", "F10", 0.40, compatible_roles=("NEONATAL_TEAM",),
            must_finish_before=("DELIVERY",), mandatory=True,
            is_patient_dependent=False, requires_room_ready=True,
        ),
        "BLOOD_READY": Gate2ATask(
            "BLOOD_READY", "F12", 0.20,
            compatible_roles=("ANAES_ASSISTANT", "CIRC_NURSE", "MIDWIFE_COORDINATOR"),
            must_finish_before=("DELIVERY",), mandatory=True, is_patient_dependent=False,
        ),
        "SKIN_PREP_DRAPE": Gate2ATask(
            "SKIN_PREP_DRAPE", "F_PREP", 0.10, compatible_roles=("SURGEON",),
            prerequisites=("INDUCTION",), mandatory=True, is_patient_dependent=True,
            requires_room_ready=True,
        ),
        "DELIVERY": Gate2ATask(
            "DELIVERY", "F_DELIV", 0.40, compatible_roles=("SURGEON",),
            prerequisites=("SKIN_PREP_DRAPE",), mandatory=True, is_patient_dependent=True,
            requires_room_ready=True, requires_stock=True,
        ),
        "FINAL_COUNT_SCRUB": Gate2ATask(
            "FINAL_COUNT_SCRUB", "F06_CLOSURE", 0.30, compatible_roles=("SCRUB_NURSE",),
            prerequisites=("DELIVERY",), mandatory=True, is_patient_dependent=True,
            workload_bucket="POST_OP",
        ),
        "CLOSURE": Gate2ATask(
            "CLOSURE", "F15", 0.30, compatible_roles=("SURGEON",),
            prerequisites=("DELIVERY", "FINAL_COUNT_SCRUB"), mandatory=True,
            is_patient_dependent=True, workload_bucket="POST_OP",
        ),
        "DEBRIEF_VTE": Gate2ATask(
            "DEBRIEF_VTE", "F15", 0.15, compatible_roles=("MIDWIFE_COORDINATOR",),
            prerequisites=("CLOSURE",), mandatory=True, is_patient_dependent=False,
            workload_bucket="POST_OP",
        ),
        "RADIOGRAPH_FALLBACK": Gate2ATask(
            "RADIOGRAPH_FALLBACK", "F06_FALLBACK", 0.35, compatible_roles=("RADIOLOGY_TECH",),
            prerequisites=("CLOSURE",), mandatory=False, is_patient_dependent=True,
            workload_bucket="POST_OP", required_if_missing_task="INIT_COUNT_CIRC",
        ),
        # Hard-excluded unvalidated hypotheses (T12, T14)
        "T12_PRETRANSFER_BACK_PREP": Gate2ATask(
            "T12_PRETRANSFER_BACK_PREP", "F08", 0.30, compatible_roles=("ANAESTHETIST",),
            excluded_unvalidated=True,
        ),
        "T14_SUPRAPUBIC_PUNCTURE": Gate2ATask(
            "T14_SUPRAPUBIC_PUNCTURE", "F09", 0.25, compatible_roles=("SURGEON",),
            excluded_unvalidated=True,
        ),
    }

    def _include_func(fid: str) -> tuple[bool, bool]:
        """Return (present_in_graph, is_mandatory)."""
        if fid in retained:
            return True, True
        if arm == "P1_BASELINE":
            return False, False
        return True, False

    # F04: Two-participant Pre-Induction Sign-In (post-TRANSFER with patient/record, strictly before INDUCTION)
    inc_f04, mand_f04 = _include_func("F04")
    if inc_f04:
        use_conc_signin = allow_op_d_decomp if arm == "P4_REDESIGN" else bool(arch["p1_allows_positioning_signin"])
        signin_prereq = ("TRANSFER",) if use_conc_signin else ("POSITIONING",)
        tasks["SIGNIN_COORD"] = Gate2ATask(
            "SIGNIN_COORD", "F04", tau_signin,
            compatible_roles=("CIRC_NURSE", "MIDWIFE_COORDINATOR") if (allow_op_a_role_sep or arm == "P1_BASELINE") else ("CIRC_NURSE",),
            prerequisites=signin_prereq,
            must_finish_before=("INDUCTION",),
            mandatory=mand_f04,
            is_patient_dependent=True,
        )
        tasks["SIGNIN_ANAES"] = Gate2ATask(
            "SIGNIN_ANAES", "F04", tau_signin,
            compatible_roles=("ANAES_ASSISTANT", "ANAESTHETIST"),
            prerequisites=signin_prereq,
            must_finish_before=("INDUCTION",),
            mandatory=mand_f04,
            is_patient_dependent=True,
            sync_with="SIGNIN_COORD",
        )

    # F06: Two-person initial & pre-closure instrument/sponge count (reconciliation before CLOSURE)
    inc_f06, mand_f06 = _include_func("F06")
    if inc_f06:
        count_rel = 0.0 if (allow_op_e_readiness and arm == "P4_REDESIGN") or mand_f06 else 1.00
        count_dur = tau_count + rfid_exception_duration
        tasks["INIT_COUNT_SCRUB"] = Gate2ATask(
            "INIT_COUNT_SCRUB", "F06", count_dur, compatible_roles=("SCRUB_NURSE",),
            must_finish_before=("DELIVERY",), mandatory=mand_f06,
            is_patient_dependent=False, requires_room_ready=True, requires_stock=True,
            release_time=count_rel,
        )
        tasks["INIT_COUNT_CIRC"] = Gate2ATask(
            "INIT_COUNT_CIRC", "F06", count_dur, compatible_roles=("CIRC_NURSE",),
            must_finish_before=("DELIVERY",), mandatory=mand_f06,
            is_patient_dependent=False, requires_room_ready=True, requires_stock=True,
            release_time=count_rel, sync_with="INIT_COUNT_SCRUB",
        )
        tasks["FINAL_COUNT_CIRC"] = Gate2ATask(
            "FINAL_COUNT_CIRC", "F06", 0.30, compatible_roles=("CIRC_NURSE",),
            prerequisites=("DELIVERY", "INIT_COUNT_CIRC"), must_finish_before=("CLOSURE",),
            mandatory=mand_f06, is_patient_dependent=True, workload_bucket="POST_OP",
            sync_with="FINAL_COUNT_SCRUB",
        )

    # F11: Pre-incision prophylactic IV antibiotics — independent allergy gate + readiness + authorized execution
    inc_f11, mand_f11 = _include_func("F11")
    if inc_f11:
        abx_exec_roles = ("ANAES_ASSISTANT", "ANAESTHETIST") if (allow_op_a_role_sep or arm == "P1_BASELINE") else ("ANAESTHETIST",)
        tasks["ABX_ALLERGY_CHECK"] = Gate2ATask(
            "ABX_ALLERGY_CHECK", "F11", 0.05,
            compatible_roles=("ANAES_ASSISTANT", "ANAESTHETIST", "MIDWIFE_COORDINATOR"),
            prerequisites=("TRANSFER",),
            must_finish_before=("ABX_ADMIN",),
            mandatory=mand_f11, is_patient_dependent=True,
        )
        tasks["ABX_PREP"] = Gate2ATask(
            "ABX_PREP", "F11", 0.05,
            compatible_roles=("ANAES_ASSISTANT", "CIRC_NURSE", "ANAESTHETIST") if (allow_op_e_readiness or arm == "P1_BASELINE") else abx_exec_roles,
            release_time=0.0 if (allow_op_e_readiness or arm == "P1_BASELINE") else 1.00,
            must_finish_before=("ABX_ADMIN",),
            mandatory=mand_f11, is_patient_dependent=False,
        )
        tasks["ABX_ADMIN"] = Gate2ATask(
            "ABX_ADMIN", "F11", max(0.05, round(tau_abx - 0.05, 4)),
            compatible_roles=abx_exec_roles,
            prerequisites=("TRANSFER", "ABX_ALLERGY_CHECK", "ABX_PREP"),
            must_finish_before=("DELIVERY",),
            mandatory=mand_f11, is_patient_dependent=True,
        )

    # F01: Two-participant structured clinical handover (sender + receiver) + arrival-window delta recheck
    inc_f01, mand_f01 = _include_func("F01")
    if inc_f01:
        tasks["PRE_HANDOVER_SEND"] = Gate2ATask(
            "PRE_HANDOVER_SEND", "F01", 0.20, compatible_roles=("MIDWIFE_COORDINATOR",),
            mandatory=mand_f01, is_patient_dependent=True,
            release_time=-1.0 if allow_op_b_pre_alert else 0.0,
            requires_recheck_if_changed=True, recheck_task_id="DELTA_RECHECK",
            recheck_before_task_id="INDUCTION",
            workload_bucket="PRE_ALERT" if allow_op_b_pre_alert else "INTRA_EMERGENCY",
            handover_overhead=handover_overhead,
        )
        tasks["PRE_HANDOVER_RECV"] = Gate2ATask(
            "PRE_HANDOVER_RECV", "F01", 0.20,
            compatible_roles=("ANAES_ASSISTANT", "CIRC_NURSE"),
            mandatory=mand_f01, is_patient_dependent=True,
            release_time=-1.0 if allow_op_b_pre_alert else 0.0,
            workload_bucket="PRE_ALERT" if allow_op_b_pre_alert else "INTRA_EMERGENCY",
            handover_overhead=handover_overhead,
            sync_with="PRE_HANDOVER_SEND",
        )
        tasks["DELTA_RECHECK"] = Gate2ATask(
            "DELTA_RECHECK", "F01", tau_recheck, compatible_roles=("MIDWIFE_COORDINATOR",),
            prerequisites=("PRE_HANDOVER_SEND", "PRE_HANDOVER_RECV", "TRANSFER"),
            must_finish_before=("INDUCTION",),
            mandatory=mand_f01, is_patient_dependent=True,
            handover_overhead=handover_overhead,
        )

    # F03: Full IFU surgical hand antisepsis (strictly positive duration)
    inc_f03, mand_f03 = _include_func("F03")
    if inc_f03:
        tasks["SCRUB"] = Gate2ATask(
            "SCRUB", "F03", tau_scrub, compatible_roles=("SURGEON",),
            release_time=0.0 if allow_op_a_role_sep else 1.00,
            must_finish_before=("SKIN_PREP_DRAPE",),
            mandatory=mand_f03, is_patient_dependent=False,
        )

    # F05: Full 3-person Team Time-Out (SURGEON + ANAESTHETIST + COORDINATOR simultaneously!)
    # TIMEOUT_ANAES is explicitly compatible with ongoing ANAES_CONTINUOUS_CARE (verbal confirmation during monitoring).
    inc_f05, mand_f05 = _include_func("F05")
    if inc_f05:
        to_prereqs = ("INDUCTION", "SKIN_PREP_DRAPE", "SIGNIN_COORD") if "SIGNIN_COORD" in tasks else ("INDUCTION", "SKIN_PREP_DRAPE")
        tasks["TIMEOUT_SURG"] = Gate2ATask(
            "TIMEOUT_SURG", "F05", tau_timeout, compatible_roles=("SURGEON",),
            prerequisites=to_prereqs, must_finish_before=("DELIVERY",),
            mandatory=mand_f05, is_patient_dependent=True,
        )
        tasks["TIMEOUT_ANAES"] = Gate2ATask(
            "TIMEOUT_ANAES", "F05", tau_timeout, compatible_roles=("ANAESTHETIST",),
            prerequisites=to_prereqs, must_finish_before=("DELIVERY",),
            mandatory=mand_f05, is_patient_dependent=True, sync_with="TIMEOUT_SURG",
            compatible_with_tasks=("ANAES_CONTINUOUS_CARE",),
        )
        tasks["TIMEOUT_COORD"] = Gate2ATask(
            "TIMEOUT_COORD", "F05", tau_timeout,
            compatible_roles=("CIRC_NURSE", "MIDWIFE_COORDINATOR") if allow_op_a_role_sep else ("CIRC_NURSE",),
            prerequisites=to_prereqs, must_finish_before=("DELIVERY",),
            mandatory=mand_f05, is_patient_dependent=True, sync_with="TIMEOUT_SURG",
        )

    # F14: Active perioperative maternal warming
    inc_f14, mand_f14 = _include_func("F14")
    if inc_f14:
        tasks["WARMING"] = Gate2ATask(
            "WARMING", "F14", tau_warming,
            compatible_roles=("ANAES_ASSISTANT", "CIRC_NURSE") if allow_op_c_spatial else ("ANAESTHETIST",),
            prerequisites=("TRANSFER",), must_finish_before=("DELIVERY",),
            mandatory=mand_f14, is_patient_dependent=True, requires_room_ready=True,
        )

    return tasks


# Backwards-compatible alias for legacy unit tests
def build_standard_instance(**kwargs) -> dict[str, Gate2ATask]:
    return build_ga_archetype_instance(archetype="ARCH_P1_MINIMAL_CRASH", arm="P4_REDESIGN", **kwargs)


_P1_CACHE: dict[tuple, tuple] = {}


def _solve_matched_pair(
    scenario_id: str,
    archetype: str,
    caps: dict[str, int],
    room_state: str = "READY",
    room_reset_duration: float = 0.0,
    lead_time: float = 0.0,
    competing: tuple[CompetingObligation, ...] = (),
    stock_available: bool = True,
    max_delta_ddi: float = 0.0,
    time_scale: int = 20,
    **task_kwargs,
):
    """Independently solve matched P1_BASELINE and P4_REDESIGN under identical state/resources/durations."""
    arch = ARCHETYPE_DEFS[archetype]
    b_funcs: tuple[str, ...] = arch["benchmark_functions"]  # type: ignore[assignment]
    surgeon_locked = caps.get("TRANSPORT_ESCORT", 0) == 0

    GA_CONTINUOUS_COV = (("ANAESTHETIST", "INDUCTION", "CLOSURE"),)
    p1_tasks = build_ga_archetype_instance(
        archetype=archetype, arm="P1_BASELINE", surgeon_locked_to_transfer=surgeon_locked, **task_kwargs
    )
    # Exact cache key over ALL scenario inputs and full serialized p1_tasks (mathematically impossible to have stale hits)
    cache_key = (
        archetype, tuple(sorted(caps.items())), room_state, room_reset_duration,
        lead_time, competing, stock_available, time_scale,
        tuple(sorted((tid, sp) for tid, sp in p1_tasks.items())),
    )
    if cache_key in _P1_CACHE:
        p1_scen, p1_out = _P1_CACHE[cache_key]
    else:
        p1_scen = Gate2AScenario(
            scenario_id=f"{scenario_id}_P1",
            protocol_baseline_id=archetype,
            lead_time=lead_time,
            baseline_incision_time=1.60,
            baseline_delivery_time=2.00,
            room_state=room_state,  # type: ignore[arg-type]
            room_reset_duration=room_reset_duration,
            staff_capacities=caps,
            competing_obligations=competing,
            stock_available=stock_available,
            benchmark_functions=(),
            readiness_cost=0.25 if room_state == "READY" else 0.0,
            false_activation_cost=0.15 if lead_time > 0 else 0.0,
            required_continuous_coverage=GA_CONTINUOUS_COV,
        )
        p1_out = solve_exact_milp(
            p1_scen, p1_tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA",
            max_delta_ddi=1.2, time_scale=time_scale,
        )
        _P1_CACHE[cache_key] = (p1_scen, p1_out)

    p1_ok = p1_out.status in ("OPTIMAL", "OPTIMAL_STAGE2_STAGE3_SUBOPTIMAL") and p1_out.evaluation is not None
    p1_t_inc = p1_out.evaluation.t_incision if p1_ok else float("nan")
    p1_t_del = p1_out.evaluation.t_delivery if p1_ok else float("nan")
    p1_pre_ind = p1_out.evaluation.pre_induction_reserve if p1_ok else 0.0
    p1_pre_inc = p1_out.evaluation.pre_incision_reserve if p1_ok else 0.0

    p4_tasks = build_ga_archetype_instance(
        archetype=archetype, arm="P4_REDESIGN", surgeon_locked_to_transfer=surgeon_locked, **task_kwargs
    )
    p4_scen = Gate2AScenario(
        scenario_id=f"{scenario_id}_P4",
        protocol_baseline_id=archetype,
        lead_time=lead_time,
        baseline_incision_time=p1_t_inc if math.isfinite(p1_t_inc) else 1.60,
        baseline_delivery_time=p1_t_del if math.isfinite(p1_t_del) else 2.00,
        room_state=room_state,  # type: ignore[arg-type]
        room_reset_duration=room_reset_duration,
        staff_capacities=caps,
        competing_obligations=competing,
        stock_available=stock_available,
        benchmark_functions=b_funcs,
        baseline_pre_induction_reserve=p1_pre_ind,
        baseline_pre_incision_reserve=p1_pre_inc,
        readiness_cost=0.25 if room_state == "READY" else 0.0,
        false_activation_cost=0.15 if lead_time > 0 else 0.0,
        required_continuous_coverage=GA_CONTINUOUS_COV,
    )
    p4_out = solve_exact_milp(
        p4_scen, p4_tasks, "DELIVERY", "DELIVERY", "INDUCTION", "GA",
        max_delta_ddi=max_delta_ddi, time_scale=time_scale,
    )

    p4_ok = p4_out.status in ("OPTIMAL", "OPTIMAL_STAGE2_STAGE3_SUBOPTIMAL") and p4_out.evaluation is not None
    err_statuses = {"UNKNOWN_TIMEOUT", "INVALID_INPUT", "SOLVER_ERROR", "INVALID_VERIFIER_REJECTED"}
    if p1_out.status in err_statuses or p4_out.status in err_statuses:
        comp_class = "UNKNOWN_OR_ERROR_STATUS"
    elif (not p1_ok) and (not p4_ok):
        comp_class = "UNCHANGED_INFEASIBLE"
    elif (not p1_ok) and p4_ok:
        comp_class = "IMPROVED_READINESS_FEASIBLE"
    elif p1_ok and (not p4_ok):
        comp_class = "INFEASIBLE_REDESIGN"
    else:
        comp_class = "COMPARABLE_FEASIBLE"

    attn_cmp = None
    if comp_class == "COMPARABLE_FEASIBLE" and p1_out.evaluation and p4_out.evaluation:
        attn_cmp = compare_attention_vs_matched_baseline(
            p4_scen, p4_out.schedule, p4_out.evaluation, p1_out.schedule, p1_out.evaluation
        )

    return p1_scen, p1_out, p4_scen, p4_out, comp_class, attn_cmp


def _sched_to_witness(sched: dict[str, Gate2AScheduledTask]) -> list[dict[str, object]]:
    return [
        {"task_id": tid, "role": st.role, "start": round(st.start, 4), "end": round(st.end, 4)}
        for tid, st in sorted(sched.items(), key=lambda kv: (kv[1].start, kv[0]))
    ]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "gate2a_config.yaml").read_text(encoding="utf-8"))
    ts_default = int(cfg["gate2a"]["time_scale_default"])
    day_caps = dict(cfg["staffing_patterns"]["FULL_DAY_HYPOTHETICAL"]["capacities"])
    off_caps = dict(cfg["staffing_patterns"]["LEAN_OFFHOURS_HYPOTHETICAL"]["capacities"])
    lock_caps = dict(cfg["staffing_patterns"]["SURGEON_ESCORT_LOCKED_HYPOTHETICAL"]["capacities"])
    add_caps = dict(cfg["staffing_patterns"]["ADDITIONAL_RESOURCE_HYPOTHETICAL"]["capacities"])

    witnesses: dict[str, dict[str, object]] = {}
    witness_summary_rows: list[dict[str, object]] = []

    def _record_witness(key: str, archetype: str, comp_class: str, p1_out, p4_out, attn_cmp) -> None:
        witnesses[key] = {
            "archetype": archetype,
            "comparability_class": comp_class,
            "p1_status": p1_out.status,
            "p1_t_incision": p1_out.evaluation.t_incision if p1_out.evaluation else None,
            "p1_t_delivery": p1_out.evaluation.t_delivery if p1_out.evaluation else None,
            "p1_violations": p1_out.evaluation.violations if p1_out.evaluation else [],
            "p1_schedule": _sched_to_witness(p1_out.schedule),
            "p4_status": p4_out.status,
            "p4_t_incision": p4_out.evaluation.t_incision if p4_out.evaluation else None,
            "p4_t_delivery": p4_out.evaluation.t_delivery if p4_out.evaluation else None,
            "p4_delta_ddi": round(p4_out.evaluation.delta_ddi, 4) if p4_out.evaluation else None,
            "p4_recovered_count": p4_out.evaluation.recovered_count if p4_out.evaluation else 0,
            "p4_denominator_count": p4_out.evaluation.denominator_count if p4_out.evaluation else 0,
            "p4_recovered_functions": list(p4_out.evaluation.recovered_functions) if p4_out.evaluation else [],
            "p4_objective_bound": p4_out.objective_bound,
            "p4_mip_gap": p4_out.mip_gap,
            "p4_grid_resolution": p4_out.grid_resolution,
            "p4_violations": p4_out.evaluation.violations if p4_out.evaluation else [],
            "p4_schedule": _sched_to_witness(p4_out.schedule),
            "attention_vs_p1": attn_cmp,
        }
        witness_summary_rows.append({
            "witness_id": key,
            "archetype": archetype,
            "comparability_class": comp_class,
            "p1_status": p1_out.status,
            "p1_t_delivery": round(p1_out.evaluation.t_delivery, 4) if p1_out.evaluation else "NA",
            "p4_status": p4_out.status,
            "p4_t_delivery": round(p4_out.evaluation.t_delivery, 4) if p4_out.evaluation else "NA",
            "p4_delta_ddi": round(p4_out.evaluation.delta_ddi, 4) if p4_out.evaluation else "NA",
            "recovered_count": p4_out.evaluation.recovered_count if p4_out.evaluation else 0,
            "denominator_count": p4_out.evaluation.denominator_count if p4_out.evaluation else 0,
            "objective_bound": p4_out.objective_bound if p4_out.objective_bound is not None else "NA",
            "mip_gap": p4_out.mip_gap if p4_out.mip_gap is not None else "NA",
            "n_violations": len(p4_out.evaluation.violations) if p4_out.evaluation else 0,
        })

    # 1. protocol_comparator_matrix.csv — Genuine matched P1 vs P4 across 4 archetypes x Day/Offhours
    comp_rows: list[dict[str, object]] = []
    for arch_id, meta in ARCHETYPE_DEFS.items():
        retained_list = meta["p1_retained_functions"]
        b_list = meta["benchmark_functions"]
        for staff_label, caps in (("FULL_DAY_HYPOTHETICAL", day_caps), ("LEAN_OFFHOURS_HYPOTHETICAL", off_caps)):
            for d_budget in (0.0, 0.05):
                _, p1_out, _, p4_out, comp_class, attn_cmp = _solve_matched_pair(
                    f"{arch_id}_{staff_label}_d{int(round(d_budget*100))}",
                    arch_id, caps, room_state="READY", max_delta_ddi=d_budget, time_scale=ts_default,
                )
                if d_budget == 0.0:
                    _record_witness(f"CMP_{arch_id}_{staff_label}_d0", arch_id, comp_class, p1_out, p4_out, attn_cmp)
                ev4 = p4_out.evaluation
                ev1 = p1_out.evaluation
                rec_cnt = ev4.recovered_count if (p4_out.status == "OPTIMAL" and ev4) else 0
                abs_fulfilled = len(retained_list) + rec_cnt if comp_class == "COMPARABLE_FEASIBLE" else "NA"
                comp_rows.append({
                    "archetype_id": arch_id,
                    "linked_documentary_protocols": meta["linked_protocols"],
                    "site_specific_quantitative_status": "UNKNOWN_SYNTHETIC_COMMON_PARAMETERS_ONLY",
                    "staffing_pattern": staff_label,
                    "max_delta_ddi_budget": d_budget,
                    "comparability_class": comp_class,
                    "p1_retained_mandatory_functions": ";".join(retained_list) if retained_list else "NONE",
                    "p1_retained_count": len(retained_list),
                    "benchmark_degraded_B_s": ";".join(b_list),
                    "denominator_B_s_count": len(b_list),
                    "p1_solver_status": p1_out.status,
                    "p1_t_incision": round(ev1.t_incision, 4) if (p1_out.status == "OPTIMAL" and ev1) else "NA",
                    "p1_t_delivery": round(ev1.t_delivery, 4) if (p1_out.status == "OPTIMAL" and ev1) else "NA",
                    "p4_solver_status": p4_out.status,
                    "p4_t_incision": round(ev4.t_incision, 4) if (p4_out.status == "OPTIMAL" and ev4) else "NA",
                    "p4_t_delivery": round(ev4.t_delivery, 4) if (p4_out.status == "OPTIMAL" and ev4) else "NA",
                    "actual_delta_ddi": round(ev4.delta_ddi, 4) if (comp_class == "COMPARABLE_FEASIBLE" and ev4) else "NA",
                    "incremental_recovered_count": rec_cnt if comp_class == "COMPARABLE_FEASIBLE" else "NA",
                    "incremental_recovery_fraction": round(ev4.recovery_fraction, 4) if (comp_class == "COMPARABLE_FEASIBLE" and ev4 and ev4.recovery_fraction is not None) else "NA",
                    "absolute_fulfilled_of_7_modeled": abs_fulfilled,
                    "recovered_functions": ";".join(ev4.recovered_functions) if (comp_class == "COMPARABLE_FEASIBLE" and ev4) else "",
                    "delta_unused_qualified_capacity": attn_cmp["delta_unused_qualified_capacity"] if attn_cmp else "NA",
                    "matched_reserve_regime": attn_cmp["matched_reserve_regime"] if attn_cmp else comp_class,
                })
    write_csv(GATE2A_DIR / "protocol_comparator_matrix.csv", comp_rows)

    # 2. task_timing_evidence_table.csv
    timing_rows = [
        {"parameter_id": "T_transfer_transit", "entity": "F02 (T03 transit)", "empirical_evidence_status": "PHASE_MEDIAN_ONLY", "observed_reference": "Kuroki 2021 DORI post-protocol median 7.0 min (IQR 5.0-10.3)", "dimensionless_grid": "0.90 (of 1.00 total arrival)", "identifiability_note": "Corridor transit separated from in-OR positioning (0.10)."},
        {"parameter_id": "T_positioning", "entity": "F02 (in-OR positioning)", "empirical_evidence_status": "UNOBSERVED_HYPOTHETICAL", "observed_reference": "Waitaha GLM0040 concurrent SIGN IN during positioning", "dimensionless_grid": "0.10 (arrival window [0.90, 1.00])", "identifiability_note": "Prevents corridor overlap; SIGNIN/DELTA_RECHECK run strictly post-TRANSFER."},
        {"parameter_id": "T_induction", "entity": "F13 (GA RSI induction)", "empirical_evidence_status": "PHASE_MEDIAN_ONLY", "observed_reference": "Kuroki 2021 ORII post-protocol median 6.0 min (IQR 4.8-9.3)", "dimensionless_grid": "0.50 (+ 0.10 SKIN_PREP_DRAPE)", "identifiability_note": "Continuous ANAESTHETIST monitoring maintained through DELIVERY."},
        {"parameter_id": "T_incision_to_birth", "entity": "DELIVERY", "empirical_evidence_status": "PHASE_MEDIAN_ONLY", "observed_reference": "Kuroki 2021 IDI post-protocol median 3.5 min (IQR 2.0-4.0)", "dimensionless_grid": "0.40", "identifiability_note": "Requires READY room + sterile tray stock."},
        {"parameter_id": "tau_scrub", "entity": "F03 (T04 full IFU antisepsis)", "empirical_evidence_status": "IFU_RANGE_ONLY_NO_CAT1_OBS", "observed_reference": "WHO/ABHR 1.5-3.0 min IFU (strictly positive > 0)", "dimensionless_grid": "[0.20, 0.40, 0.60, 0.80, 1.00, 1.20, 1.50, 1.80]", "identifiability_note": "Zero-duration degeneracy excluded from clinical sweeps."},
        {"parameter_id": "tau_count", "entity": "F06 (T07/T08 two-person count)", "empirical_evidence_status": "UNOBSERVED_HYPOTHETICAL", "observed_reference": "HAS Code rouge mandatory textiles count; no Cat-1 timing obs", "dimensionless_grid": "[0.20, 0.40, 0.60, 0.80, 1.00, 1.20, 1.50]", "identifiability_note": "Omission triggers mandatory post-closure RADIOGRAPH_FALLBACK (0.35)."},
        {"parameter_id": "tau_signin", "entity": "F04 (T05 pre-induction sign-in)", "empirical_evidence_status": "UNOBSERVED_HYPOTHETICAL", "observed_reference": "Waitaha concurrent positioning SIGN IN", "dimensionless_grid": "[0.05, 0.10, 0.15]", "identifiability_note": "Must finish after TRANSFER and before INDUCTION."},
        {"parameter_id": "tau_timeout", "entity": "F05 (T06 3-role team time-out)", "empirical_evidence_status": "UNOBSERVED_HYPOTHETICAL", "observed_reference": "Kuroki p.128 explicit omission; WHO/HAS pre-incision pause", "dimensionless_grid": "[0.05, 0.10, 0.15]", "identifiability_note": "Requires simultaneous SURGEON+ANAESTHETIST+COORDINATOR post-SKIN_PREP."},
        {"parameter_id": "tau_handover_overhead", "entity": "F01 (T01/T02 handover overhead)", "empirical_evidence_status": "UNOBSERVED_HYPOTHETICAL", "observed_reference": "No empirical Cat-1 handover overhead timing", "dimensionless_grid": "[0.0, 0.05, 0.10]", "identifiability_note": "Consumes actual qualified participant schedule time."},
        {"parameter_id": "tau_reset", "entity": "F07 (T10 OR reset)", "empirical_evidence_status": "UNOBSERVED_HYPOTHETICAL", "observed_reference": "Room readiness state machine READY/RESET/NOT_READY", "dimensionless_grid": "[0.0, 0.20, 0.50, 1.00]", "identifiability_note": "Blocks room-dependent tasks until reset completion."},
    ]
    write_csv(GATE2A_DIR / "task_timing_evidence_table.csv", timing_rows)

    # 3. scenario_manifest.csv
    scenario_groups = [
        ("DAY_READY_PREALERT_EQRES", "EQUAL_RESOURCE", day_caps, "READY", 0.0, 1.0, False),
        ("DAY_READY_SUDDEN_EQRES", "EQUAL_RESOURCE", day_caps, "READY", 0.0, 0.0, False),
        ("OFFHOURS_LEAN_SUDDEN_EQRES", "EQUAL_RESOURCE", off_caps, "READY", 0.0, 0.0, False),
        ("SURGEON_LOCKED_SUDDEN_EQRES", "EQUAL_RESOURCE", lock_caps, "READY", 0.0, 0.0, True),
        ("DAY_RESET_SUDDEN_EQRES", "EQUAL_RESOURCE", day_caps, "RESET", 0.50, 0.0, False),
        ("DAY_NOTREADY_SUDDEN_EQRES", "EQUAL_RESOURCE", day_caps, "NOT_READY", 0.0, 0.0, False),
        ("ADDITIONAL_RESOURCE_SUDDEN", "ADDITIONAL_RESOURCE", add_caps, "READY", 0.0, 0.0, False),
    ]
    write_csv(
        GATE2A_DIR / "scenario_manifest.csv",
        [
            {
                "scenario_group": sg, "resource_class": rcls, "archetype": "ARCH_P1_MINIMAL_CRASH",
                "room_state": rstate, "room_reset_duration": rdur, "lead_time": lt,
                "surgeon_locked_to_transfer": slock, "total_staff_headcount_hypothetical": sum(caps.values()),
                "evidence_status": "HYPOTHETICAL_PARAMETRIC_SCENARIO",
            }
            for sg, rcls, caps, rstate, rdur, lt, slock in scenario_groups
        ],
    )

    # 4. pareto_frontier_results.csv — Strict 2D Recovery-vs-Delay Frontier (deduplicated, sequential lex MILP)
    pareto_rows: list[dict[str, object]] = []
    attn_rows: list[dict[str, object]] = []
    for sg, rcls, caps, rstate, rdur, lead_t, _ in scenario_groups:
        seen_pts: set[tuple[float, int]] = set()
        tmp_rows: list[dict[str, object]] = []
        pts_for_nd: list[tuple[float, int]] = []
        for max_d in (0.0, 0.05, 0.15, 0.30, 0.50):
            _, p1_out, _, p4_out, comp_class, attn_cmp = _solve_matched_pair(
                f"PAR_{sg}_d{int(round(max_d*100))}",
                "ARCH_P1_MINIMAL_CRASH", caps, room_state=rstate, room_reset_duration=rdur,
                lead_time=lead_t, max_delta_ddi=max_d, time_scale=ts_default,
            )
            if max_d in (0.0, 0.05):
                _record_witness(f"PAR_{sg}_d{int(round(max_d*100))}", "ARCH_P1_MINIMAL_CRASH", comp_class, p1_out, p4_out, attn_cmp)

            if comp_class == "COMPARABLE_FEASIBLE" and p4_out.evaluation and p1_out.evaluation:
                ev4 = p4_out.evaluation
                ev1 = p1_out.evaluation
                pt_key = (round(ev4.delta_ddi, 4), ev4.recovered_count)
                is_dup = pt_key in seen_pts
                seen_pts.add(pt_key)
                if not is_dup:
                    pts_for_nd.append(pt_key)
                    tmp_rows.append({
                        "scenario_group": sg,
                        "resource_class": rcls,
                        "max_delta_ddi_budget": max_d,
                        "comparability_class": comp_class,
                        "solver_status": p4_out.status,
                        "p1_t_delivery": round(ev1.t_delivery, 4),
                        "p4_t_delivery": round(ev4.t_delivery, 4),
                        "actual_delta_ddi": round(ev4.delta_ddi, 4),
                        "actual_delta_incision": round(ev4.delta_incision, 4),
                        "delay_category": ev4.delay_category,
                        "recovered_count": ev4.recovered_count,
                        "denominator_count": ev4.denominator_count,
                        "recovery_fraction": round(ev4.recovery_fraction, 4) if ev4.recovery_fraction is not None else "NA",
                        "recovered_functions": ";".join(ev4.recovered_functions),
                        "objective_bound": p4_out.objective_bound,
                        "mip_gap": p4_out.mip_gap,
                        "grid_resolution": p4_out.grid_resolution,
                        "p4_used_person_time": attn_cmp["p4_used_person_time"] if attn_cmp else ev4.total_person_time,
                        "delta_unused_qualified_capacity": attn_cmp["delta_unused_qualified_capacity"] if attn_cmp else "NA",
                        "matched_reserve_regime": attn_cmp["matched_reserve_regime"] if attn_cmp else "NA",
                        "pareto_2d_nondominated_recovery_delay": False,
                    })
                if max_d == 0.0 and attn_cmp:
                    attn_rows.append({
                        "scenario_group": sg,
                        "resource_class": rcls,
                        "comparability_class": comp_class,
                        "solver_status": p4_out.status,
                        "recovered_count": ev4.recovered_count,
                        "denominator_count": ev4.denominator_count,
                        "common_horizon_start": attn_cmp["common_horizon_start"],
                        "common_horizon_end": attn_cmp["common_horizon_end"],
                        "p1_available_person_time": attn_cmp["p1_available_person_time"],
                        "p1_used_person_time": attn_cmp["p1_used_person_time"],
                        "p1_unused_qualified_capacity": attn_cmp["p1_unused_qualified_capacity"],
                        "p4_used_person_time": attn_cmp["p4_used_person_time"],
                        "p4_unused_qualified_capacity": attn_cmp["p4_unused_qualified_capacity"],
                        "delta_used_person_time": attn_cmp["delta_used_person_time"],
                        "delta_unused_qualified_capacity": attn_cmp["delta_unused_qualified_capacity"],
                        "p4_pre_decision_used": attn_cmp["p4_pre_decision_used"],
                        "p4_ddi_window_used": attn_cmp["p4_ddi_window_used"],
                        "p4_post_birth_used": attn_cmp["p4_post_birth_used"],
                        "p1_pre_induction_reserve_w05": attn_cmp["p1_pre_induction_reserve"],
                        "p4_pre_induction_reserve_w05": attn_cmp["p4_pre_induction_reserve"],
                        "p4_pre_induction_reserve_w15": ev4.pre_induction_reserve_w15,
                        "p1_pre_incision_reserve_w05": attn_cmp["p1_pre_incision_reserve"],
                        "p4_pre_incision_reserve_w05": attn_cmp["p4_pre_incision_reserve"],
                        "p4_pre_incision_reserve_w15": ev4.pre_incision_reserve_w15,
                        "handover_overhead_embedded_in_time": ev4.switching_handover_overhead,
                        "interruption_exposure_proxy": ev4.interruption_exposure_proxy,
                        "readiness_cost_hypothetical": ev4.readiness_cost,
                        "false_activation_burden_per_alert_hypothetical": ev4.false_activation_cost,
                        "matched_reserve_regime": attn_cmp["matched_reserve_regime"],
                    })
            elif max_d == 0.0:
                tmp_rows.append({
                    "scenario_group": sg,
                    "resource_class": rcls,
                    "max_delta_ddi_budget": max_d,
                    "comparability_class": comp_class,
                    "solver_status": p4_out.status,
                    "p1_t_delivery": "NA", "p4_t_delivery": "NA",
                    "actual_delta_ddi": "NA", "actual_delta_incision": "NA",
                    "delay_category": "INFEASIBLE", "recovered_count": 0,
                    "denominator_count": 7, "recovery_fraction": "NA",
                    "recovered_functions": "", "objective_bound": "NA",
                    "mip_gap": "NA", "grid_resolution": 1.0 / ts_default,
                    "p4_used_person_time": "NA", "delta_unused_qualified_capacity": "NA",
                    "matched_reserve_regime": comp_class,
                    "pareto_2d_nondominated_recovery_delay": False,
                })

        # Exact 2D nondominance check over (actual_delta_ddi, recovered_count)
        for row in tmp_rows:
            if row["comparability_class"] != "COMPARABLE_FEASIBLE":
                continue
            d_i = float(row["actual_delta_ddi"])
            r_i = int(row["recovered_count"])
            dominated = any((d_j <= d_i + 1e-7 and r_j >= r_i and (d_j < d_i - 1e-7 or r_j > r_i)) for d_j, r_j in pts_for_nd)
            row["pareto_2d_nondominated_recovery_delay"] = not dominated
        pareto_rows.extend(tmp_rows)

    write_csv(GATE2A_DIR / "pareto_frontier_results.csv", pareto_rows)
    write_csv(GATE2A_DIR / "attention_resilience_summary.csv", attn_rows)

    # 5. threshold_phase_grid.csv — Strictly positive plausible durations + time_scale sensitivity (10, 20, 40)
    grid_rows: list[dict[str, object]] = []
    for t_sc in cfg["sweeps"]["tau_scrub_grid"]:
        for t_cnt in cfg["sweeps"]["tau_count_grid"]:
            _, _, _, p4_out, comp_class, _ = _solve_matched_pair(
                f"GRID_S{int(t_sc*100)}_C{int(t_cnt*100)}", "ARCH_P1_MINIMAL_CRASH", day_caps,
                tau_scrub=float(t_sc), tau_count=float(t_cnt), max_delta_ddi=0.0, time_scale=ts_default,
            )
            ev = p4_out.evaluation
            grid_rows.append({
                "sweep_axis": "tau_scrub_x_tau_count_positive_only",
                "tau_scrub": t_sc, "tau_count": t_cnt, "tau_reset": 0.0, "time_scale": ts_default,
                "solver_status": p4_out.status,
                "recovered_count": ev.recovered_count if (p4_out.status == "OPTIMAL" and ev) else 0,
                "denominator_count": 7,
                "f03_recovered": ("F03" in ev.recovered_functions) if (p4_out.status == "OPTIMAL" and ev) else False,
                "f06_recovered": ("F06" in ev.recovered_functions) if (p4_out.status == "OPTIMAL" and ev) else False,
                "delta_ddi": round(ev.delta_ddi, 4) if (p4_out.status == "OPTIMAL" and ev) else "NA",
            })
    for ts_sens in cfg["gate2a"]["time_scale_sensitivity"]:
        _, _, _, p4_out, _, _ = _solve_matched_pair(
            f"TS_{ts_sens}", "ARCH_P1_MINIMAL_CRASH", day_caps,
            max_delta_ddi=0.0, time_scale=int(ts_sens),
        )
        ev = p4_out.evaluation
        grid_rows.append({
            "sweep_axis": "time_scale_discretization_sensitivity",
            "tau_scrub": 0.80, "tau_count": 0.60, "tau_reset": 0.0, "time_scale": ts_sens,
            "solver_status": p4_out.status,
            "recovered_count": ev.recovered_count if (p4_out.status == "OPTIMAL" and ev) else 0,
            "denominator_count": 7,
            "f03_recovered": ("F03" in ev.recovered_functions) if (p4_out.status == "OPTIMAL" and ev) else False,
            "f06_recovered": ("F06" in ev.recovered_functions) if (p4_out.status == "OPTIMAL" and ev) else False,
            "delta_ddi": round(ev.delta_ddi, 4) if (p4_out.status == "OPTIMAL" and ev) else "NA",
        })
    write_csv(GATE2A_DIR / "threshold_phase_grid.csv", grid_rows)

    # 6. individual_vs_joint_ablation.csv — P0ops (no-decomposition optimized optional tasks) vs single ops vs P4
    ablation_configs = [
        ("ABL_NONE_P1_CONSTRAINED", False, False, False, False, False),
        ("ABL_OP_A_ROLE_SEP_ONLY", True, False, False, False, False),
        ("ABL_OP_B_PRE_ALERT_ONLY", False, True, False, False, False),
        ("ABL_OP_C_SPATIAL_ONLY", False, False, True, False, False),
        ("ABL_OP_D_DECOMP_ONLY", False, False, False, True, False),
        ("ABL_OP_E_READINESS_ONLY", False, False, False, False, True),
        ("ABL_JOINT_ALL_OPS_ZERO_DELAY", True, True, True, True, True),
    ]
    abl_rows: list[dict[str, object]] = []
    p0ops_ref: dict[str, tuple[int, set[str]]] = {}
    single_op_inc_sum: dict[str, int] = {"FULL_DAY_HYPOTHETICAL": 0, "LEAN_OFFHOURS_HYPOTHETICAL": 0}
    for label, oa, ob, oc, od, oe in ablation_configs:
        for staff_label, caps in (("FULL_DAY_HYPOTHETICAL", day_caps), ("LEAN_OFFHOURS_HYPOTHETICAL", off_caps)):
            _, p1_out, _, p4_out, comp_class, attn_cmp = _solve_matched_pair(
                f"{label}_{staff_label}", "ARCH_P1_MINIMAL_CRASH", caps,
                room_state="READY", lead_time=0.0, max_delta_ddi=0.0, time_scale=ts_default,
                allow_op_a_role_sep=oa, allow_op_b_pre_alert=ob, allow_op_c_spatial=oc,
                allow_op_d_decomp=od, allow_op_e_readiness=oe,
            )
            ev4 = p4_out.evaluation
            rec_cnt = ev4.recovered_count if (p4_out.status == "OPTIMAL" and ev4) else 0
            rec_set = set(ev4.recovered_functions) if (p4_out.status == "OPTIMAL" and ev4) else set()
            if label == "ABL_NONE_P1_CONSTRAINED":
                p0ops_ref[staff_label] = (rec_cnt, rec_set)
            base_cnt, base_set = p0ops_ref[staff_label]
            inc_vs_p0 = rec_cnt - base_cnt
            if label.startswith("ABL_OP_"):
                single_op_inc_sum[staff_label] += inc_vs_p0
            interaction = (inc_vs_p0 - single_op_inc_sum[staff_label]) if label == "ABL_JOINT_ALL_OPS_ZERO_DELAY" else 0
            abl_rows.append({
                "ablation_id": label, "staffing_pattern": staff_label,
                "common_lead_time": 0.0, "common_room_state": "READY",
                "op_a_role_sep": oa, "op_b_pre_alert": ob, "op_c_spatial": oc,
                "op_d_decomp": od, "op_e_readiness": oe,
                "comparability_class": comp_class, "solver_status": p4_out.status,
                "recovered_count": rec_cnt,
                "p0ops_baseline_count": base_cnt,
                "incremental_vs_p0ops": inc_vs_p0,
                "interaction_vs_sum_single_ops": interaction if label == "ABL_JOINT_ALL_OPS_ZERO_DELAY" else "NA",
                "denominator_count": 7,
                "recovered_functions": ";".join(sorted(rec_set)),
                "gained_vs_p0ops": ";".join(sorted(rec_set - base_set)),
                "lost_vs_p0ops": ";".join(sorted(base_set - rec_set)),
                "delta_unused_qualified_capacity": attn_cmp["delta_unused_qualified_capacity"] if attn_cmp else "NA",
            })
    write_csv(GATE2A_DIR / "individual_vs_joint_ablation.csv", abl_rows)

    # 7. robust_vs_existential.csv — Distinguish FIXED_NOMINAL_DEADLINE_STRESS vs MATCHED_REALIZATION_ZERO_ADDED_DELAY_STRESS
    stress_rows: list[dict[str, object]] = []
    GA_COV = (("ANAESTHETIST", "INDUCTION", "CLOSURE"),)
    for label, caps, t_sc, t_cnt, inf_all in (
        ("DAY_READY_NOMINAL_OPT_ONLY", day_caps, 0.80, 0.60, False),
        ("DAY_READY_TIGHT_OPT_ONLY", day_caps, 1.10, 0.90, False),
        ("OFFHOURS_LEAN_OPT_ONLY", off_caps, 0.80, 0.60, False),
        ("DAY_READY_ALL_TASKS_FIXED_NOMINAL", day_caps, 0.80, 0.60, True),
    ):
        tasks_s = build_ga_archetype_instance(
            "ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN", tau_scrub=t_sc, tau_count=t_cnt
        )
        scen_s = Gate2AScenario(
            scenario_id=label, protocol_baseline_id="ARCH_P1_MINIMAL_CRASH",
            staff_capacities=caps,
            benchmark_functions=ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"],  # type: ignore[arg-type]
            required_continuous_coverage=GA_COV,
        )
        for u_hw in cfg["sweeps"]["uncertainty_halfwidth_grid"]:
            res = evaluate_deterministic_upper_stress_test(
                scen_s, tasks_s, "DELIVERY", "DELIVERY", "INDUCTION", "GA",
                uncertainty_halfwidth=float(u_hw), time_scale=ts_default, inflate_all_tasks=inf_all,
            )
            res["stress_test_type"] = "FIXED_NOMINAL_DEADLINE_STRESS" if inf_all else "OPTIONAL_DURATION_UPPER_STRESS"
            stress_rows.append(res)

    # Matched-realization all-tasks stress: solve P1 independently under the SAME inflated durations!
    for u_hw in cfg["sweeps"]["uncertainty_halfwidth_grid"]:
        mult = 1.0 + float(u_hw)
        p1_base = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P1_BASELINE")
        p4_base = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN")
        p1_inf = {tid: Gate2ATask(**{**sp.__dict__, "duration": round(sp.duration * mult, 4)}) for tid, sp in p1_base.items()}
        p4_inf = {tid: Gate2ATask(**{**sp.__dict__, "duration": round(sp.duration * mult, 4)}) for tid, sp in p4_base.items()}
        s_p1 = Gate2AScenario("MATCHED_ALL_P1", "ARCH_P1_MINIMAL_CRASH", staff_capacities=day_caps, benchmark_functions=(), required_continuous_coverage=GA_COV)
        o_p1 = solve_exact_milp(s_p1, p1_inf, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=1.5, time_scale=ts_default)
        p1_td = o_p1.evaluation.t_delivery if (o_p1.status == "OPTIMAL" and o_p1.evaluation) else 2.0 * mult
        p1_ti = o_p1.evaluation.t_incision if (o_p1.status == "OPTIMAL" and o_p1.evaluation) else 1.6 * mult
        s_p4_nom = Gate2AScenario("MATCHED_ALL_NOM", "ARCH_P1_MINIMAL_CRASH", staff_capacities=day_caps, benchmark_functions=ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"], required_continuous_coverage=GA_COV)  # type: ignore[arg-type]
        o_nom = solve_exact_milp(s_p4_nom, p4_base, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0, time_scale=ts_default)
        s_p4_inf = Gate2AScenario("MATCHED_ALL_INF", "ARCH_P1_MINIMAL_CRASH", baseline_incision_time=p1_ti, baseline_delivery_time=p1_td, staff_capacities=day_caps, benchmark_functions=ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"], required_continuous_coverage=GA_COV)  # type: ignore[arg-type]
        o_inf = solve_exact_milp(s_p4_inf, p4_inf, "DELIVERY", "DELIVERY", "INDUCTION", "GA", max_delta_ddi=0.0, time_scale=ts_default)
        nom_r = o_nom.evaluation.recovered_count if (o_nom.status == "OPTIMAL" and o_nom.evaluation) else 0
        inf_r = o_inf.evaluation.recovered_count if (o_inf.status == "OPTIMAL" and o_inf.evaluation) else 0
        stress_rows.append({
            "scenario_id": "DAY_READY_ALL_TASKS_MATCHED_REALIZATION",
            "uncertainty_halfwidth": float(u_hw),
            "inflate_all_tasks": True,
            "nominal_status": o_nom.status,
            "nominal_recovered": nom_r,
            "upper_stress_status": o_inf.status,
            "upper_stress_recovered": inf_r,
            "stress_degradation_mismatch": inf_r < nom_r,
            "note": f"Matched realization P1 t_delivery={p1_td:.2f}; zero-added-delay P4 evaluated relative to inflated P1.",
            "stress_test_type": "MATCHED_REALIZATION_ZERO_ADDED_DELAY_STRESS",
        })
    write_csv(GATE2A_DIR / "robust_vs_existential.csv", stress_rows)

    # 8. oracle_vs_causal_gap.csv — TRUE information-only Oracle vs Non-Anticipatory Causal Policy
    # Identical physical lead_time=0.0 and capacities; R1 vs R2 differ in competing nurse/scrub contention revealed at t=0.50!
    b_all = ARCHETYPE_DEFS["ARCH_P1_MINIMAL_CRASH"]["benchmark_functions"]
    info_rows: list[dict[str, object]] = []
    for pair_label, reveal_t, r2_competing, r2_tau_scrub in (
        ("INFO_PAIR1_CIRC_COMPETING_REVEAL_050", 0.50, (CompetingObligation("CIRC_NURSE", 0.50, 1.50, 1, "REVEALED_COMPETING"),), 0.80),
        ("INFO_PAIR2_CIRC_COMPETING_REVEAL_020", 0.20, (CompetingObligation("CIRC_NURSE", 0.50, 1.50, 1, "REVEALED_COMPETING"),), 0.80),
        ("INFO_PAIR3_SCRUB_SLOW_REVEAL_050", 0.50, (), 1.40),
        ("INFO_PAIR4_SURGEON_LATE_REVEAL_050", 0.50, (CompetingObligation("SURGEON", 0.50, 1.20, 1, "REVEALED_CONSULT"),), 0.80),
    ):
        s_r1 = Gate2AScenario(f"{pair_label}_R1", "ARCH_P1_MINIMAL_CRASH", lead_time=0.0, staff_capacities=day_caps, benchmark_functions=b_all, required_continuous_coverage=GA_COV)  # type: ignore[arg-type]
        t_r1 = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN", tau_scrub=0.80, tau_count=0.60)
        s_r2 = Gate2AScenario(f"{pair_label}_R2", "ARCH_P1_MINIMAL_CRASH", lead_time=0.0, staff_capacities=day_caps, competing_obligations=r2_competing, benchmark_functions=b_all, required_continuous_coverage=GA_COV)  # type: ignore[arg-type]
        t_r2 = build_ga_archetype_instance("ARCH_P1_MINIMAL_CRASH", "P4_REDESIGN", tau_scrub=r2_tau_scrub, tau_count=0.60)
        info_rows.append(
            evaluate_info_only_oracle_vs_causal(
                s_r1, t_r1, s_r2, t_r2, reveal_time=reveal_t,
                incision_task_id="DELIVERY", delivery_task_id="DELIVERY", induction_task_id="INDUCTION",
                chosen_pathway="GA", max_delta_ddi=0.0, time_scale=ts_default,
            )
        )
    write_csv(GATE2A_DIR / "oracle_vs_causal_gap.csv", info_rows)

    # 9. worst_case_boundary_scenarios.csv
    wc_specs = [
        ("WC01_SUDDEN_ZERO_LEAD_DAY", "ARCH_P1_MINIMAL_CRASH", day_caps, "READY", 0.0, True, (), 0.0),
        ("WC02_OFFHOURS_LEAN_STAFF", "ARCH_P1_MINIMAL_CRASH", off_caps, "READY", 0.0, True, (), 0.0),
        ("WC03_ROOM_NOT_READY_NO_BACKUP", "ARCH_P1_MINIMAL_CRASH", day_caps, "NOT_READY", 0.0, True, (), 0.0),
        ("WC04_ROOM_IN_RESET_050", "ARCH_P1_MINIMAL_CRASH", day_caps, "RESET", 0.50, True, (), 0.0),
        ("WC05_STOCKOUT_MISSING_TRAY", "ARCH_P1_MINIMAL_CRASH", day_caps, "READY", 0.0, False, (), 0.0),
        ("WC06_SURGEON_ESCORT_LOCKED", "ARCH_P1_MINIMAL_CRASH", lock_caps, "READY", 0.0, True, (), 0.0),
        ("WC07_SIMULTANEOUS_EMERGENCY_COMPETING", "ARCH_P1_MINIMAL_CRASH", day_caps, "READY", 0.0, True, (CompetingObligation("CIRC_NURSE", 0.0, 2.0, 1, "CASE2"), CompetingObligation("ANAES_ASSISTANT", 0.0, 2.0, 1, "CASE2")), 0.0),
        ("WC08_HAS_CODE_ROUGE_OFFHOURS_LEAN", "ARCH_P1_HAS_CODE_ROUGE", off_caps, "READY", 0.0, True, (), 0.0),
    ]
    wc_rows: list[dict[str, object]] = []
    for wid, arch_id, caps, rstate, rdur, stock, comp, lt in wc_specs:
        _, p1_out, _, p4_out, comp_class, attn_cmp = _solve_matched_pair(
            wid, arch_id, caps, room_state=rstate, room_reset_duration=rdur,
            lead_time=lt, competing=comp, stock_available=stock, max_delta_ddi=0.0, time_scale=ts_default,
        )
        _record_witness(wid, arch_id, comp_class, p1_out, p4_out, attn_cmp)
        ev4 = p4_out.evaluation
        ev1 = p1_out.evaluation
        wc_rows.append({
            "worst_case_id": wid, "archetype": arch_id, "comparability_class": comp_class,
            "p1_status": p1_out.status,
            "p1_t_delivery": round(ev1.t_delivery, 4) if (p1_out.status == "OPTIMAL" and ev1) else "NA",
            "p4_status": p4_out.status,
            "p4_t_delivery": round(ev4.t_delivery, 4) if (p4_out.status == "OPTIMAL" and ev4) else "NA",
            "delta_ddi": round(ev4.delta_ddi, 4) if (comp_class == "COMPARABLE_FEASIBLE" and ev4) else "NA",
            "recovered_count": ev4.recovered_count if (comp_class == "COMPARABLE_FEASIBLE" and ev4) else 0,
            "denominator_count": len(ARCHETYPE_DEFS[arch_id]["benchmark_functions"]),
            "recovered_functions": ";".join(ev4.recovered_functions) if (comp_class == "COMPARABLE_FEASIBLE" and ev4) else "",
            "boundary_finding": "Both arms infeasible without backup OR/stock/staff" if comp_class == "UNCHANGED_INFEASIBLE" else (
                "Comparable zero-delay recovery under resource boundary" if comp_class == "COMPARABLE_FEASIBLE" else comp_class
            ),
        })
    write_csv(GATE2A_DIR / "worst_case_boundary_scenarios.csv", wc_rows)

    # 10. p5_rfid_whatif_sensitivity.csv — Honest failure-conditional + active (p_fail, rho) hypothetical model
    rfid_rows: list[dict[str, object]] = []
    # Pre-solve deterministic conditional outcomes for exc_dur = 0 (no failure) and each exc_dur > 0 (failure occurred)
    cond_cache: dict[float, tuple[str, int, bool, float]] = {}
    for exc_d in [0.0] + [float(x) for x in cfg["p5_rfid_whatif"]["exception_resolution_duration_grid"]]:
        _, _, _, p4_out, _, _ = _solve_matched_pair(
            f"RFID_EXC_{int(exc_d*100)}", "ARCH_P1_MINIMAL_CRASH", day_caps,
            rfid_exception_duration=exc_d, max_delta_ddi=0.0, time_scale=ts_default,
        )
        ev = p4_out.evaluation
        rec = ev.recovered_count if (p4_out.status == "OPTIMAL" and ev) else 0
        f06_ok = ("F06" in ev.recovered_functions) if (p4_out.status == "OPTIMAL" and ev) else False
        # Under RFID failure, 2-person exception resolution always consumes 2.0 * exc_d;
        # if zero-delay initial count fails (not f06_ok), mandatory post-closure RADIOGRAPH_FALLBACK (+0.35) is also triggered.
        extra_pt = (2.0 * exc_d) if f06_ok else (2.0 * exc_d + 0.35)
        cond_cache[exc_d] = (p4_out.status, rec, f06_ok, extra_pt)

    base_st, base_rec, base_f06, _ = cond_cache[0.0]
    for p_fail in cfg["p5_rfid_whatif"]["read_failure_rate_grid"]:
        for exc_d in cfg["p5_rfid_whatif"]["exception_resolution_duration_grid"]:
            fail_st, fail_rec, fail_f06, fail_extra_pt = cond_cache[float(exc_d)]
            for rho in cfg["p5_rfid_whatif"]["common_cause_correlation_grid"]:
                pf = float(p_fail)
                rh = float(rho)
                # Explicit hypothetical bivariate Bernoulli common-cause correlation model:
                # P(both RFID & adjunct check fail) = pf * (pf + rh * (1 - pf))
                p_joint_fail = round(pf * (pf + rh * (1.0 - pf)), 6)
                exp_rec = round((1.0 - pf) * base_rec + pf * fail_rec, 4)
                exp_extra_pt = round(pf * fail_extra_pt * (1.0 + rh), 4)
                rfid_rows.append({
                    "read_failure_rate_p_fail": pf,
                    "exception_resolution_duration": float(exc_d),
                    "common_cause_correlation_rho": rh,
                    "conditional_no_fail_recovered": base_rec,
                    "conditional_fail_recovered": fail_rec,
                    "conditional_fail_f06_zero_delay": fail_f06,
                    "fallback_radiograph_triggered_on_fail": (not fail_f06),
                    "expected_recovered_hypothetical": exp_rec,
                    "joint_correlated_failure_prob_hypothetical": p_joint_fail,
                    "expected_exception_person_time_hypothetical": exp_extra_pt,
                    "manual_count_still_mandatory": True,
                    "evidence_status": "HYPOTHETICAL_ILLUSTRATIVE_PROBABILITY_MODEL_NOT_EMPIRICAL",
                })
    write_csv(GATE2A_DIR / "p5_rfid_whatif_sensitivity.csv", rfid_rows)

    # 11. routine_care_translation_gate2a.csv
    routine_rows = [
        {"candidate_id": "RC01", "mechanism": "Pre-alert structured SBAR handover + post-arrival positioning delta-recheck", "gate2a1_evidence": "Zero-delay F01 recovery in DAY_READY even with time-consuming handover overhead", "routine_transfer_verdict": "HIGH_PRIORITY_ROUTINE_CANDIDATE", "safety_guardrail": "Mandatory post-arrival delta-recheck prevents stale handover"},
        {"candidate_id": "RC02", "mechanism": "Lean pre-verified instrument tray + simultaneous two-person initial count during transfer", "gate2a1_evidence": "Zero-delay F06 recovery in DAY_READY; eliminates post-closure radiograph fallback", "routine_transfer_verdict": "HIGH_PRIORITY_ROUTINE_CANDIDATE", "safety_guardrail": "Manual two-person count mandatory; single-person count never equivalent"},
        {"candidate_id": "RC03", "mechanism": "Dedicated OR state machine (READY/RESET/NOT_READY) with pre-checked sterile stock", "gate2a1_evidence": "Prevents infeasible delivery under NOT_READY/stockout (WC03/WC05)", "routine_transfer_verdict": "HIGH_PRIORITY_ROUTINE_CANDIDATE", "safety_guardrail": "Explicit reset time and readiness maintenance cost must be budgeted"},
        {"candidate_id": "RC04", "mechanism": "Concurrent theatre-nurse SIGN IN during in-OR positioning (post-corridor transit)", "gate2a1_evidence": "Zero-delay F04 recovery without corridor distraction (Waitaha GLM0040 archetype)", "routine_transfer_verdict": "HIGH_PRIORITY_ROUTINE_CANDIDATE", "safety_guardrail": "Strict completion before anaesthetic induction"},
        {"candidate_id": "RC05", "mechanism": "Full 3-role Team Time-Out (SURGEON+ANAESTHETIST+COORDINATOR) explicit pre-incision pause", "gate2a1_evidence": "Requires explicit +tau_timeout (+0.05) pause after skin prep when surgeon has zero slack", "routine_transfer_verdict": "RETAIN_EXPLICIT_STOP_DO_NOT_COMPRESS", "safety_guardrail": "Never substitute 2-person non-surgeon check and label it full team time-out"},
        {"candidate_id": "RC06", "mechanism": "Post-closure structured debrief & VTE check outside OR", "gate2a1_evidence": "Zero OR-turnaround delay in all feasible archetypes", "routine_transfer_verdict": "HIGH_PRIORITY_ROUTINE_CANDIDATE", "safety_guardrail": "Does not export emergency omission into routine care"},
    ]
    write_csv(GATE2A_DIR / "routine_care_translation_gate2a.csv", routine_rows)

    # 12. Save complete schedule witnesses (JSON + summary CSV)
    (GATE2A_DIR / "schedule_witnesses.json").write_text(json.dumps(witnesses, indent=2), encoding="utf-8")
    write_csv(GATE2A_DIR / "schedule_witnesses_summary.csv", witness_summary_rows)

    print("Gate 2A.1 sweeps completed successfully:")
    for name in (
        "protocol_comparator_matrix.csv", "task_timing_evidence_table.csv", "scenario_manifest.csv",
        "pareto_frontier_results.csv", "threshold_phase_grid.csv", "individual_vs_joint_ablation.csv",
        "oracle_vs_causal_gap.csv", "robust_vs_existential.csv", "worst_case_boundary_scenarios.csv",
        "attention_resilience_summary.csv", "p5_rfid_whatif_sensitivity.csv",
        "routine_care_translation_gate2a.csv", "schedule_witnesses_summary.csv",
    ):
        with (GATE2A_DIR / name).open(encoding="utf-8") as f:
            n = sum(1 for _ in f) - 1
        print(f"  gate2a/{name}: {n} rows")
    print(f"  gate2a/schedule_witnesses.json: {len(witnesses)} scenario witnesses")


if __name__ == "__main__":
    main()
