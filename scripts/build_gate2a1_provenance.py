#!/usr/bin/env python3
"""Generate Gate 2A.1 machine-readable protocol/function provenance and 15-function model mapping tables.

Strictly separates documented primary-source statements from UNKNOWN (unmentioned) items.
Never treats checklist absence as documented nonperformance.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE2A_DIR = ROOT / "gate2a"


def build_protocol_function_provenance() -> list[dict[str, str]]:
    """Map all 7 paired documentary protocols (PAIR01-PAIR07) x 15 functions (F01-F15)."""
    # Default every cell to UNKNOWN_NOT_STATED_IN_SOURCE unless directly verified in primary text.
    protocols = [
        ("PAIR01_NNUH", "Norfolk and Norwich University Hospitals NHS FT", "UK", "SRC05", "pp. 8-9 (Sec 2.7-2.8)", "ARCH_P1_MINIMAL_CRASH", "UNKNOWN_UNOBSERVED_TIMING_AND_STAFFING"),
        ("PAIR02_UHSUSSEX", "University Hospitals Sussex NHS FT", "UK", "SRC06", "pp. 12-15, 26-29 (Sec 13.1, 15.0, App 2a)", "ARCH_P1_UHSUSSEX_RED_ABX", "UNKNOWN_UNOBSERVED_TIMING_AND_STAFFING"),
        ("PAIR03_RHW_NSW", "Royal Hospital for Women (SESLHD, NSW)", "Australia", "SRC07", "pp. 2-4 (Elective vs Cat 1)", "ARCH_P1_WAITAHA_CONCURRENT", "UNKNOWN_UNOBSERVED_TIMING_AND_STAFFING"),
        ("PAIR04_WAITAHA_NZ", "Health NZ Waitaha Canterbury (Christchurch Women's)", "New Zealand", "SRC08", "pp. 2, 4, 8, 16-18 (GLM0040 v10)", "ARCH_P1_WAITAHA_CONCURRENT", "UNKNOWN_UNOBSERVED_TIMING_AND_STAFFING"),
        ("PAIR05_HAS_FRANCE", "HAS / Hospices Civils de Lyon (HCL)", "France", "SRC09A;SRC09B", "p. 1 (Checklist & Mode d'emploi v2011-00)", "ARCH_P1_HAS_CODE_ROUGE", "UNKNOWN_UNOBSERVED_TIMING_AND_STAFFING"),
        ("PAIR06_SMFM_USA", "Society for Maternal-Fetal Medicine (SMFM)", "USA", "SRC02", "Special Statement 2021 (Reaffirmed 2025); DOI 10.1016/j.ajog.2021.07.011", "ARCH_P1_UHSUSSEX_RED_ABX", "UNKNOWN_FULL_TEXT_PAYWALLED_AND_UNOBSERVED_TIMING"),
        ("PAIR07_YAMAGATA_JP", "Yamagata University Hospital (Kuroki et al. 2021)", "Japan", "SRC10", "JJSCA 2021;41(2):127-133, pp. 128-130", "ARCH_P1_MINIMAL_CRASH", "UNKNOWN_ATOMIC_DURATIONS_PHASE_MEDIANS_ONLY"),
    ]

    # Only entries directly verified from saved primary documents (never inferred from checklist absence).
    verified_cells: dict[tuple[str, str], tuple[str, str]] = {
        # PAIR01 NNUH
        ("PAIR01_NNUH", "F01"): ("DOCUMENTED_OMITTED", "Pre-transfer pre-op checklist explicitly waived ('unless cat 1'), SRC05 pp. 8-9."),
        ("PAIR01_NNUH", "F02"): ("DOCUMENTED_RETAINED", "Immediate transfer to theatre under 30-min Cat-1 DDI target, SRC05 p. 8."),
        ("PAIR01_NNUH", "F04"): ("DOCUMENTED_ABBREVIATED", "WHO Surgical Safety Checklist shortened version for Cat-1, SRC05 p. 9."),
        ("PAIR01_NNUH", "F05"): ("DOCUMENTED_ABBREVIATED", "Shortened WHO checklist applied to Cat-1 pre-incision pause, SRC05 p. 9."),
        ("PAIR01_NNUH", "F08"): ("DOCUMENTED_RETAINED", "Obstetric/anaesthetic discussion of regional suitability preserved where safe, SRC05 p. 9."),
        # PAIR02 UHSussex
        ("PAIR02_UHSUSSEX", "F02"): ("DOCUMENTED_RETAINED", "Immediate transfer to theatre for Cat-1, SRC06 Sec 13.1."),
        ("PAIR02_UHSUSSEX", "F04"): ("DOCUMENTED_ABBREVIATED", "CAT 1 essential questions (in red) retained on Maternity WHO checklist, SRC06 App 2a."),
        ("PAIR02_UHSUSSEX", "F05"): ("DOCUMENTED_ABBREVIATED", "CAT 1 essential red questions replace full routine WHO pause, SRC06 App 2a."),
        ("PAIR02_UHSUSSEX", "F09"): ("DOCUMENTED_RELOCATED_CONCURRENT", "Urinary catheterisation relocated to theatre for Cat-1, SRC06 Sec 13.1."),
        ("PAIR02_UHSUSSEX", "F11"): ("DOCUMENTED_RETAINED", "Prophylactic IV antibiotics before skin incision 'whenever it is safe to do so', SRC06 Sec 15.0."),
        # PAIR03 RHW NSW
        ("PAIR03_RHW_NSW", "F01"): ("DOCUMENTED_RELOCATED_CONCURRENT", "Theatre checklist and anaesthetic review relocated to anaesthetic bay, SRC07 pp. 2-4."),
        ("PAIR03_RHW_NSW", "F02"): ("DOCUMENTED_RETAINED", "Immediate transfer on current ward bed without stopping at 'red line', SRC07 p. 2."),
        ("PAIR03_RHW_NSW", "F04"): ("DOCUMENTED_RELOCATED_CONCURRENT", "Pre-op/theatre checklist relocated to anaesthetic bay; urgency revisited on arrival, SRC07 pp. 2-4."),
        # PAIR04 Waitaha NZ
        ("PAIR04_WAITAHA_NZ", "F01"): ("DOCUMENTED_ABBREVIATED", "Remove non-essential pre-transfer steps delaying transfer, SRC08 GLM0040 p. 4."),
        ("PAIR04_WAITAHA_NZ", "F02"): ("DOCUMENTED_RETAINED", "Immediate transfer to Birthing Suite Theatre 26/27 without fixed numeric DDI target, SRC08 pp. 2, 4."),
        ("PAIR04_WAITAHA_NZ", "F04"): ("DOCUMENTED_RELOCATED_CONCURRENT", "SIGN IN led concurrently by theatre nurse during patient positioning, SRC08 p. 8."),
        ("PAIR04_WAITAHA_NZ", "F07"): ("DOCUMENTED_RETAINED", "Dedicated theatre allocation with multi-room fallback (Theatre 26/27), SRC08 pp. 16-18."),
        ("PAIR04_WAITAHA_NZ", "F13"): ("CONDITIONALLY_DEFERRED", "Intraoperative CTG may be omitted if delivery is inevitable and would delay delivery (maternal monitoring retained), SRC08 p. 8."),
        # PAIR05 HAS / HCL France
        ("PAIR05_HAS_FRANCE", "F04"): ("DOCUMENTED_RETAINED", "Code rouge shaded mandatory pre-induction items (identity, obstetric info, allergy/airway/bleeding risk), SRC09A p. 1."),
        ("PAIR05_HAS_FRANCE", "F05"): ("DOCUMENTED_ABBREVIATED", "Ultimate pre-incision cross-check shaded mandatory; unshaded routine items conditionally omitted, SRC09A p. 1."),
        ("PAIR05_HAS_FRANCE", "F06"): ("DOCUMENTED_RETAINED", "Initial textile/instrument count explicitly shaded mandatory even in Code rouge, SRC09A p. 1."),
        ("PAIR05_HAS_FRANCE", "F10"): ("CONDITIONALLY_DEFERRED", "Mode d'emploi: paediatrician absence must not delay urgent delivery, SRC09B p. 1."),
        # PAIR06 SMFM USA
        ("PAIR06_SMFM_USA", "F04"): ("DOCUMENTED_ABBREVIATED", "Abbreviated emergency CD checklist replaces standard pre-OR + sign-in when no time (HTML summary; full PDF paywalled), SRC02."),
        ("PAIR06_SMFM_USA", "F05"): ("DOCUMENTED_ABBREVIATED", "Abbreviated emergency time-out for maternal+neonatal teams (HTML summary; full PDF paywalled), SRC02."),
        # PAIR07 Yamagata JP
        ("PAIR07_YAMAGATA_JP", "F02"): ("DOCUMENTED_RETAINED", "Standardized emergency ward-to-OR transfer (post-protocol DORI median 7.0 min), SRC10 p. 129."),
        ("PAIR07_YAMAGATA_JP", "F04"): ("DOCUMENTED_ABBREVIATED", "Sign-in reduced to verbal patient name confirmation only, SRC10 p. 128."),
        ("PAIR07_YAMAGATA_JP", "F05"): ("DOCUMENTED_OMITTED", "Surgical time-out explicitly declared unnecessary ('不要と明記'), SRC10 p. 128."),
        ("PAIR07_YAMAGATA_JP", "F07"): ("DOCUMENTED_RETAINED", "Fixed dedicated off-hours OR with pre-staged Airway Scope, SRC10 pp. 128-129."),
        ("PAIR07_YAMAGATA_JP", "F08"): ("DOCUMENTED_OMITTED", "Grade-A protocol mandates standardized RSI GA (no neuraxial pathway option), SRC10 p. 128."),
    }

    all_funcs = [f"F{i:02d}" for i in range(1, 16)]
    rows: list[dict[str, str]] = []
    for pid, inst, region, sid, loc, arch, site_quant in protocols:
        for fid in all_funcs:
            status, basis = verified_cells.get(
                (pid, fid),
                ("UNKNOWN_NOT_STATED_IN_SOURCE", f"Not explicitly stated as retained or omitted in verified passages of {sid}; absence is NOT treated as omission."),
            )
            rows.append({
                "protocol_id": pid,
                "institution_or_body": inst,
                "region": region,
                "source_id": sid,
                "source_locator": loc,
                "function_id": fid,
                "documentary_status": status,
                "evidence_basis": basis,
                "closest_generic_archetype": arch,
                "site_specific_quantitative_status": site_quant,
            })
    return rows


def build_function_model_mapping() -> list[dict[str, str]]:
    """Explicit 15-function (F01-F15) mapping to Gate 2A.1 GA task graph, roles, prerequisites, and verifier."""
    return [
        {
            "function_id": "F01", "function_name": "Structured clinical handover & risk communication",
            "mapped_atlas_tasks": "T01;T02", "modeled_graph_tasks": "PRE_HANDOVER;DELTA_RECHECK",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Pre-alert/transfer + post-arrival positioning before INDUCTION",
            "qualified_roles": "MIDWIFE_COORDINATOR", "prerequisites": "PRE_HANDOVER -> TRANSFER -> DELTA_RECHECK -> INDUCTION",
            "verifier_check": "C06_RECHECK_TIMING + C09_FULL_FUNCTION_BOTH_TASKS", "modeled_status": "MODELED_RECOVERABLE",
            "scope_note": "Full recovery requires both PRE_HANDOVER and post-arrival DELTA_RECHECK (handover overhead consumes participant time).",
        },
        {
            "function_id": "F02", "function_name": "Safe emergency patient transfer to OR",
            "mapped_atlas_tasks": "T03", "modeled_graph_tasks": "TRANSFER;POSITIONING",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "0.00 to 1.00 (0.90 transit + 0.10 in-OR positioning)",
            "qualified_roles": "TRANSPORT_ESCORT (or SURGEON if escort-locked)", "prerequisites": "None (starts at t_decision=0)",
            "verifier_check": "C01_MANDATORY_CRITICAL_PATH + C07_ROLE_QUALIFICATION", "modeled_status": "MODELED_CORE_MANDATORY",
            "scope_note": "Cannot be omitted; separates corridor transit (0.90) from in-OR positioning/monitor hookup (0.10).",
        },
        {
            "function_id": "F03", "function_name": "Full manufacturer-specified surgical hand antisepsis",
            "mapped_atlas_tasks": "T04", "modeled_graph_tasks": "SCRUB",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Must finish before SKIN_PREP_DRAPE (positive IFU duration > 0)",
            "qualified_roles": "SURGEON", "prerequisites": "Must finish before SKIN_PREP_DRAPE",
            "verifier_check": "C05_IFU_POSITIVE_DURATION + C03_PRE_INCISION_GATE", "modeled_status": "MODELED_RECOVERABLE",
            "scope_note": "Zero-duration scrub excluded as degeneracy; abbreviated rub is NOT_RECOVERED.",
        },
        {
            "function_id": "F04", "function_name": "Pre-induction sign-in safety verification",
            "mapped_atlas_tasks": "T05", "modeled_graph_tasks": "SIGNIN",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Post-transit during POSITIONING, strictly before INDUCTION",
            "qualified_roles": "CIRC_NURSE;MIDWIFE_COORDINATOR", "prerequisites": "TRANSFER -> SIGNIN -> INDUCTION",
            "verifier_check": "C03_PRE_INDUCTION_GATE + C07_ROLE_QUALIFICATION", "modeled_status": "MODELED_RECOVERABLE_OR_P1_RETAINED",
            "scope_note": "Mandatory in both arms for archetypes where P1 retains sign-in (HAS/Waitaha/UHSussex).",
        },
        {
            "function_id": "F05", "function_name": "Pre-incision surgical time-out gate",
            "mapped_atlas_tasks": "T06", "modeled_graph_tasks": "TIMEOUT_SURG;TIMEOUT_ANAES;TIMEOUT_COORD",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Post-INDUCTION & post-SKIN_PREP_DRAPE, strictly before DELIVERY",
            "qualified_roles": "SURGEON + ANAESTHETIST + (CIRC_NURSE or MIDWIFE_COORDINATOR)", "prerequisites": "INDUCTION;SKIN_PREP_DRAPE;SIGNIN -> synchronized 3-role TIMEOUT -> DELIVERY",
            "verifier_check": "C09_SYNC_THREE_ROLE_PARTICIPATION + C03_PRE_INCISION_GATE", "modeled_status": "MODELED_RECOVERABLE",
            "scope_note": "Full recovery requires simultaneous SURGEON+ANAESTHETIST+COORDINATOR clearance; coordinator+anaesthetist without surgeon is explicitly partial/not full.",
        },
        {
            "function_id": "F06", "function_name": "Baseline surgical instrument/sharp/sponge count & closure reconciliation",
            "mapped_atlas_tasks": "T07;T08;T09", "modeled_graph_tasks": "INIT_COUNT_SCRUB;INIT_COUNT_CIRC;FINAL_COUNT_SCRUB;FINAL_COUNT_CIRC;RADIOGRAPH_FALLBACK",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Initial two-person count pre-DELIVERY; final two-person count post-DELIVERY before CLOSURE; radiograph fallback if initial count omitted",
            "qualified_roles": "SCRUB_NURSE + CIRC_NURSE (+ RADIOLOGY_TECH for fallback)", "prerequisites": "Room READY + sterile stock; synced two-person start; fallback mandatory if initial count omitted",
            "verifier_check": "C09_TWO_PERSON_SYNC + C09_CLOSURE_COUNT_AND_FALLBACK", "modeled_status": "MODELED_RECOVERABLE_OR_P1_RETAINED",
            "scope_note": "Single-person final count is NEVER equivalent to two-person count; omitting initial count triggers mandatory post-closure RADIOGRAPH_FALLBACK.",
        },
        {
            "function_id": "F07", "function_name": "Verified OR & anaesthetic equipment readiness",
            "mapped_atlas_tasks": "T10", "modeled_graph_tasks": "ROOM_RESET (when RESET); requires_room_ready gate on INDUCTION/SKIN_PREP/DELIVERY/INIT_COUNT",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Before INDUCTION and sterile setup",
            "qualified_roles": "CIRC_NURSE;ANAES_ASSISTANT", "prerequisites": "Room state READY or RESET complete",
            "verifier_check": "C08_ROOM_READY_AND_STOCK_GATE", "modeled_status": "MODELED_CORE_MANDATORY",
            "scope_note": "NOT_READY or missing sterile tray makes zero-delay delivery INFEASIBLE without backup OR.",
        },
        {
            "function_id": "F08", "function_name": "Preserved neuraxial assessment & clinical option value",
            "mapped_atlas_tasks": "T11;T12(EXCLUDED)", "modeled_graph_tasks": "UNMODELED_NEURAXIAL_SCOPE",
            "applicable_pathway": "NEURAXIAL_ONLY_UNMODELED", "timing_window": "NA (GA archetype only)",
            "qualified_roles": "ANAESTHETIST", "prerequisites": "T12 hard-excluded",
            "verifier_check": "C11_PATHWAY_LOCK + C12_T12_HARD_EXCLUDED", "modeled_status": "UNMODELED_OUT_OF_GA_SCOPE",
            "scope_note": "Main Gate 2A.1 model is strictly GA archetype; F08 option value is explicitly unmodeled and excluded from GA denominator.",
        },
        {
            "function_id": "F09", "function_name": "Pre-incision bladder decompression & intraoperative protection",
            "mapped_atlas_tasks": "T13;T14(EXCLUDED)", "modeled_graph_tasks": "UNMODELED_BLADDER_PATHWAY",
            "applicable_pathway": "CLINICALLY_CONDITIONAL_UNMODELED", "timing_window": "NA (unmodeled in GA skeleton)",
            "qualified_roles": "SURGEON;MIDWIFE_COORDINATOR", "prerequisites": "T14 hard-excluded",
            "verifier_check": "C12_T14_HARD_EXCLUDED", "modeled_status": "UNMODELED_OUT_OF_GA_SCOPE",
            "scope_note": "Excluded from GA denominator to avoid claiming recovery via proxy; T14 remains hard-excluded.",
        },
        {
            "function_id": "F10", "function_name": "Neonatal team pre-alert & resuscitation readiness",
            "mapped_atlas_tasks": "T15", "modeled_graph_tasks": "NEONATAL_READY",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Completed before DELIVERY (parallel activation)",
            "qualified_roles": "NEONATAL_TEAM", "prerequisites": "Requires room READY; must finish before DELIVERY",
            "verifier_check": "C01_MANDATORY_NEONATAL_READINESS", "modeled_status": "MODELED_CORE_MANDATORY",
            "scope_note": "Modeled as dedicated qualified neonatal readiness task before birth without delaying maternal incision.",
        },
        {
            "function_id": "F11", "function_name": "Pre-incision prophylactic IV antibiotic administration",
            "mapped_atlas_tasks": "T16", "modeled_graph_tasks": "ANTIBIOTICS",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "After SIGNIN allergy check, before DELIVERY",
            "qualified_roles": "ANAES_ASSISTANT;ANAESTHETIST", "prerequisites": "SIGNIN -> ANTIBIOTICS -> DELIVERY",
            "verifier_check": "C03_PRE_INCISION_GATE + C07_ROLE_QUALIFICATION", "modeled_status": "MODELED_RECOVERABLE_OR_P1_RETAINED",
            "scope_note": "Requires verified allergy check (SIGNIN) before administration.",
        },
        {
            "function_id": "F12", "function_name": "Blood group/save verification & haemorrhage readiness",
            "mapped_atlas_tasks": "T17", "modeled_graph_tasks": "BLOOD_READY",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Before DELIVERY",
            "qualified_roles": "ANAES_ASSISTANT;CIRC_NURSE;MIDWIFE_COORDINATOR", "prerequisites": "Must finish before DELIVERY",
            "verifier_check": "C01_MANDATORY_HAEMORRHAGE_READINESS", "modeled_status": "MODELED_CORE_MANDATORY",
            "scope_note": "Mandatory blood G&S / emergency O-negative readiness gate before delivery.",
        },
        {
            "function_id": "F13", "function_name": "Continuous maternal monitoring & intrauterine resuscitation",
            "mapped_atlas_tasks": "T18", "modeled_graph_tasks": "INDUCTION;INTRAOP_MONITORING",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Uninterrupted from arrival through INDUCTION, DELIVERY, and CLOSURE",
            "qualified_roles": "ANAESTHETIST", "prerequisites": "TRANSFER + POSITIONING -> INDUCTION -> INTRAOP_MONITORING (through CLOSURE)",
            "verifier_check": "C01_CONTINUOUS_ANAESTHESIA_MONITORING", "modeled_status": "MODELED_CORE_MANDATORY",
            "scope_note": "Continuous qualified anaesthetic responsibility from arrival through closure; never tradeable.",
        },
        {
            "function_id": "F14", "function_name": "Active perioperative maternal warming",
            "mapped_atlas_tasks": "T19", "modeled_graph_tasks": "WARMING",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Post-arrival (after TRANSFER) before DELIVERY",
            "qualified_roles": "ANAES_ASSISTANT;CIRC_NURSE", "prerequisites": "TRANSFER -> WARMING -> DELIVERY; requires room READY",
            "verifier_check": "C03_PRE_INCISION_GATE + C08_ROOM_READY", "modeled_status": "MODELED_RECOVERABLE",
            "scope_note": "Secondary safety function; uses spare assistant/circulator capacity.",
        },
        {
            "function_id": "F15", "function_name": "Post-birth VTE thromboprophylaxis, documentation & debrief",
            "mapped_atlas_tasks": "T20", "modeled_graph_tasks": "CLOSURE;DEBRIEF_VTE",
            "applicable_pathway": "GA_ARCHETYPE", "timing_window": "Post-DELIVERY closure and post-closure outside OR",
            "qualified_roles": "SURGEON (CLOSURE); MIDWIFE_COORDINATOR (DEBRIEF_VTE)", "prerequisites": "DELIVERY + FINAL_COUNT_SCRUB -> CLOSURE -> DEBRIEF_VTE",
            "verifier_check": "C01_POST_BIRTH_CLOSURE_GATE", "modeled_status": "MODELED_CORE_MANDATORY",
            "scope_note": "Explicit CLOSURE event follows delivery and mandatory count; debrief occurs outside OR.",
        },
    ]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    prov = build_protocol_function_provenance()
    write_csv(GATE2A_DIR / "protocol_function_provenance.csv", prov)
    fmap = build_function_model_mapping()
    write_csv(GATE2A_DIR / "function_model_mapping.csv", fmap)
    print(f"Wrote gate2a/protocol_function_provenance.csv ({len(prov)} rows)")
    print(f"Wrote gate2a/function_model_mapping.csv ({len(fmap)} rows)")


if __name__ == "__main__":
    main()
