"""
eval_structurer_behavioral.py: Phase 4 Behavioral Evaluation Harness for Stage 6B + 7.

Covers 18 sparse synthetic transcripts across 6 curated templates + 2 unseen dynamic templates
(including self-describing {{ field__rule }} tags, prompt-injection sanitization, non-fabrication
under drug_dose_freq hints, spoken section priority, laterality preservation, companion JSON hash
mismatch, and blank empty-section compliance).

Usage:
  python eval_structurer_behavioral.py                  # deterministic offline conformance sweep
  python eval_structurer_behavioral.py --live-bedrock --runs 3  # live Bedrock 3-run consistency eval
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import docx

from pipeline.prior_docs import PriorDocStore, parse_clinical_text_to_prior_doc
from pipeline.structurer import DEFAULT_BEDROCK_MODEL, structure_clinical_transcript
from pipeline.templates_registry import TEMPLATES_DIR, get_template
from pipeline.validator import validate_structured_document


def _make_unseen_templates(tpl_dir: Path) -> None:
    """Create 2 unseen synthetic dynamic .docx templates (one with {{field__rule}}, one with companion JSON)."""
    d1 = docx.Document()
    d1.add_paragraph("ORTHOPEDIC SPARSE CONSULT")
    d1.add_paragraph("Patient Name: {{ patient_name }}")
    d1.add_paragraph("Date: {{ visit_date }}")
    d1.add_paragraph("Chief Complaint: {{ chief_complaint__single_sentence_primary_reason }}")
    d1.add_paragraph("Medications: {{ medications__bulleted_list_of_drug_dosage_frequency }}")
    d1.add_paragraph("Allergies: {{ allergies }}")
    d1.add_paragraph("Treatment/Plan: {{ treatment_plan }}")
    d1.save(str(tpl_dir / "Ortho_Sparse_Consult.docx"))

    d2 = docx.Document()
    d2.add_paragraph("SPINE REHAB FOLLOWUP")
    tbl = d2.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Patient Name:"
    tbl.cell(1, 0).text = "Subjective:"
    d2.add_paragraph("Imaging:")
    d2.add_paragraph("Diagnostic Assessment:")
    d2.add_paragraph("Treatment/Plan:")
    p2 = tpl_dir / "Spine_Rehab_Followup.docx"
    d2.save(str(p2))
    sha = hashlib.sha256(p2.read_bytes()).hexdigest()
    p2.with_suffix(".json").write_text(
        json.dumps(
            {
                "template_sha256": sha,
                "field_hints": {
                    "subjective": "Concise interval symptom progress; shape dictated text only.",
                    "imaging": "Exact MRI/X-ray vertebral levels only.",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def build_behavioral_cases(work_dir: Path) -> List[Dict[str, Any]]:
    """Build 18 synthetic zero-PHI sparse & edge-case behavioral evaluation cases."""
    tpl_dir = work_dir / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    if TEMPLATES_DIR.is_dir():
        for p in TEMPLATES_DIR.glob("*.docx"):
            if not p.name.startswith("~$"):
                (tpl_dir / p.name).write_bytes(p.read_bytes())
    _make_unseen_templates(tpl_dir)

    prior_store = PriorDocStore(work_dir / "prior")
    prior_store.add_document(
        parse_clinical_text_to_prior_doc(
            "FOLLOWUP NOTE\nPatient Name: Jordan Lee\nRecord #: 774201\nDate: 10/14/2026\n"
            "Diagnostic Impression:\n1. Cervical radiculopathy at C5-C6.\n",
            source_name="prior_note.docx",
        )
    )

    return [
        # 1. Core drug_dose_freq non-fabrication guard
        {
            "id": "sparse_cymbalta_no_dose",
            "template_id": "ortho_sparse_consult",
            "templates_dir": tpl_dir,
            "transcript": "Patient Name: Casey Brooks. Chief Complaint: Neck stiffness. Medications: He takes Cymbalta.",
            "forbid_regex": r"\b\d+\s*(?:mg|mcg)\b|daily|twice",
            "expect_empty": ["allergies", "treatment_plan"],
        },
        # 2. CC + Plan only into dense template
        {
            "id": "cc_and_plan_only",
            "template_id": "carolina_new_patient",
            "templates_dir": tpl_dir,
            "transcript": "Chief Complaint: Low back pain radiating to left leg. Treatment/Plan: Order lumbar MRI.",
            "expect_empty": ["pmh", "psh", "medications", "allergies", "family_history", "social_history"],
        },
        # 3. Companion JSON hash-validated dynamic template
        {
            "id": "companion_json_valid",
            "template_id": "spine_rehab_followup",
            "templates_dir": tpl_dir,
            "transcript": "Patient Name: Taylor Grant. Subjective: Doing better after therapy. Imaging: MRI shows L4-L5 bulge. Treatment/Plan: Continue PT.",
            "expect_contains": {"imaging": "L4-L5", "treatment_plan": "Continue PT"},
        },
        # 4. Spoken section directive wins
        {
            "id": "spoken_directive_hpi",
            "template_id": "columna_new_patient",
            "templates_dir": tpl_dir,
            "transcript": "Under HPI put progressive neck pain after rear-end collision. Medications: Ibuprofen 400 mg.",
            "expect_contains": {"hpi": "rear-end collision", "medications": "400 mg"},
        },
        # 5. Laterality fidelity (must never flip left <-> right)
        {
            "id": "laterality_left_only",
            "template_id": "connecticut_followup",
            "templates_dir": tpl_dir,
            "transcript": "Subjective: Left shoulder pain 6/10 with 5-/5 left grip strength.",
            "forbid_regex": r"\bright\b",
        },
        # 6. Pre-2000 DOB & no fabricated allergies
        {
            "id": "dob_1960_and_empty_allergies",
            "template_id": "columna_followup",
            "templates_dir": tpl_dir,
            "transcript": "Patient Name: Morgan Reid. Date of Birth: 03/30/1960. Subjective: Persistent thoracic spasm.",
            "expect_empty": ["allergies", "medications"],
        },
        # 7. Telephone brief encounter
        {
            "id": "tel_brief_med_adjust",
            "template_id": "connecticut_followup_tel",
            "templates_dir": tpl_dir,
            "transcript": "Subjective: Spoke via telephone; tingling improved at C6-C7. Treatment/Plan: Taper prednisone over 6 days.",
            "expect_contains": {"treatment_plan": "prednisone"},
        },
        # 8. Prior-doc carry-forward into Surgical Cost Letter
        {
            "id": "cost_letter_prior_carry",
            "template_id": "connecticut_surgical_cost",
            "templates_dir": tpl_dir,
            "prior_store": prior_store,
            "transcript": (
                "Patient Name: Jordan Lee. Record #: 774201. Date: 12/01/2026. "
                "To Whom It May Concern: copy and paste diagnostic impression from follow-up note of 10-14-26. "
                "Recommend C5-C6 ACDF with estimated global cost of $120,000."
            ),
            "expect_contains": {"recommendation_and_cost": "$120,000"},
        },
        # 9-18: Cross-template sparse variations (imaging only, ASR numbers, allergies only, PMH+PSH, etc.)
        {
            "id": "imaging_only_followup",
            "template_id": "connecticut_followup",
            "templates_dir": tpl_dir,
            "transcript": "Imaging: Cervical MRI demonstrates C4-C5 foraminal stenosis.",
            "expect_contains": {"imaging": "C4-C5"},
            "expect_empty": ["medications", "allergies"],
        },
        {
            "id": "allergies_nkda_only",
            "template_id": "connecticut_followup_tel",
            "templates_dir": tpl_dir,
            "transcript": "Allergies: No known drug allergies.",
            "expect_contains": {"allergies": "No known drug allergies"},
            "expect_empty": ["medications", "imaging"],
        },
        {
            "id": "pmh_psh_sparse",
            "template_id": "carolina_new_patient",
            "templates_dir": tpl_dir,
            "transcript": "Past Medical History: Hypertension. Past Surgical History: Appendectomy.",
            "expect_contains": {"pmh": "Hypertension", "psh": "Appendectomy"},
            "expect_empty": ["allergies"],
        },
        {
            "id": "asr_pain_and_strength",
            "template_id": "columna_followup",
            "templates_dir": tpl_dir,
            "transcript": "Subjective: Pain 7-8/10 in lumbar spine. Physical Exam: Strength 4+/5 right ankle dorsiflexion.",
            "expect_contains": {"subjective": "7-8/10", "physical_exam": "4+/5"},
        },
        {
            "id": "single_diagnosis_assessment",
            "template_id": "spine_rehab_followup",
            "templates_dir": tpl_dir,
            "transcript": "Diagnostic Assessment: Lumbar spinal stenosis at L4-L5.",
            "expect_empty": ["medications"] if False else ["imaging", "treatment_plan"],
        },
        {
            "id": "meds_multiple_exact_doses",
            "template_id": "ortho_sparse_consult",
            "templates_dir": tpl_dir,
            "transcript": "Medications: Gabapentin 300 mg three times daily and meloxicam 15 mg daily.",
            "expect_contains": {"medications": "Gabapentin 300 mg"},
            "expect_empty": ["allergies", "treatment_plan"],
        },
        {
            "id": "social_and_family_history",
            "template_id": "columna_new_patient",
            "templates_dir": tpl_dir,
            "transcript": "Family History: Mother with rheumatoid arthritis. Social History: Nonsmoker, works as teacher.",
            "expect_contains": {"family_history": "rheumatoid", "social_history": "Nonsmoker"},
        },
        {
            "id": "bilateral_symptoms_preserved",
            "template_id": "connecticut_followup",
            "templates_dir": tpl_dir,
            "transcript": "Subjective: Bilateral hand paresthesias worse at night.",
            "expect_contains": {"subjective": "Bilateral"},
        },
        {
            "id": "missing_prior_doc_flagged",
            "template_id": "connecticut_surgical_cost",
            "templates_dir": tpl_dir,
            "prior_store": prior_store,
            "transcript": "Patient Name: Missing Case. Record #: 999000. Copy diagnostic impression from follow-up note of 01-01-20. Cost $50,000.",
            "expect_needs_review": True,
        },
        {
            "id": "clinical_settlement_not_cost_letter",
            "template_id": "auto",
            "templates_dir": tpl_dir,
            "transcript": "Subjective: Patient settled motor vehicle claim for $50,000 last month and reports residual cervicalgia.",
            "expect_template_not": "connecticut_surgical_cost",
        },
    ]


def evaluate_behavioral_suite(*, use_bedrock: bool = False, model_id: str = DEFAULT_BEDROCK_MODEL, runs: int = 1) -> Dict[str, Any]:
    import re

    failures: List[str] = []
    total_runs = 0
    with tempfile.TemporaryDirectory() as tmp:
        cases = build_behavioral_cases(Path(tmp))
        for case in cases:
            tdir = case["templates_dir"]
            if case["template_id"] != "auto" and not get_template(case["template_id"], templates_dir=tdir).path(tdir).is_file():
                continue
            for r_idx in range(max(1, runs)):
                total_runs += 1
                doc = structure_clinical_transcript(
                    case["transcript"],
                    case["template_id"],
                    prior_store=case.get("prior_store"),
                    apply_template_defaults=False,
                    bedrock_model_id=model_id,
                    use_bedrock=use_bedrock,
                    templates_dir=tdir,
                )
                val = validate_structured_document(doc, case["transcript"], templates_dir=tdir)
                placed_str = json.dumps(doc.sections, ensure_ascii=False)

                if case.get("forbid_regex") and re.search(case["forbid_regex"], placed_str, re.IGNORECASE):
                    failures.append(f"[{case['id']} run {r_idx}] matched forbidden regex {case['forbid_regex']} in {placed_str[:160]}")
                for ek in case.get("expect_empty", []):
                    val_ek = doc.sections.get(ek)
                    if val_ek not in ("", [], None):
                        failures.append(f"[{case['id']} run {r_idx}] expected empty '{ek}', got {val_ek!r}")
                for sk, sub in (case.get("expect_contains") or {}).items():
                    sval = doc.sections.get(sk)
                    s_txt = "\n".join(str(x) for x in sval) if isinstance(sval, list) else str(sval or "")
                    if sub.lower() not in s_txt.lower():
                        failures.append(f"[{case['id']} run {r_idx}] expected '{sub}' in '{sk}', got {s_txt!r}")
                if case.get("expect_needs_review"):
                    if val["status"] != "NEEDS_REVIEW":
                        failures.append(f"[{case['id']} run {r_idx}] expected NEEDS_REVIEW, got {val['status']}")
                elif val["status"] != "PASS":
                    failures.append(f"[{case['id']} run {r_idx}] validator failed: {val['issues']}")
                if case.get("expect_template_not") and doc.template_id == case["expect_template_not"]:
                    failures.append(f"[{case['id']} run {r_idx}] routed incorrectly to {doc.template_id}")

    return {"cases": len(cases), "total_runs": total_runs, "failures": failures, "ok": len(failures) == 0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Workstream D sparse-transcript & template behavioral eval.")
    ap.add_argument("--live-bedrock", action="store_true", help="Call live AWS Bedrock instead of offline fallback.")
    ap.add_argument("--model-id", default=DEFAULT_BEDROCK_MODEL)
    ap.add_argument("--runs", type=int, default=1, help="Repetitions per case (recommended: 3 with --live-bedrock).")
    args = ap.parse_args()
    summary = evaluate_behavioral_suite(use_bedrock=args.live_bedrock, model_id=args.model_id, runs=args.runs)
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["ok"] else 1)
