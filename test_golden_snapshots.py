"""Phase 1 Golden Snapshots: freeze baseline Stages 2-7 & rendering outputs before hardening changes."""
import io

import docx

from pipeline.docx_renderer import render_docx_bytes, render_txt
from pipeline.prior_docs import PriorDocStore, parse_clinical_text_to_prior_doc
from pipeline.runner import run_text_stages_2_to_5
from pipeline.structurer import structure_clinical_transcript
from pipeline.templates_registry import TEMPLATES_DIR
from pipeline.validator import validate_structured_document


def test_golden_stages_2_to_5_snapshot():
    raw = (
        "J A N E  D O E  12 01 2026  H P I: "
        "Patient rates neck pain six to seven out of ten period "
        "She takes Cymbalta and rosa vastatin period "
        "Strength is five minus over five on left shoulder flexion at C2, C3, C4 and L4 S1 period "
        "Estimated global cost is one hundred eighty thousand dollars period "
        "Thanks for watching."
    )
    from pipeline.runner import process_asr_segments

    segs = [
        {"index": 0, "start_sec": 0.0, "end_sec": 12.0, "raw": raw},
        {"index": 1, "start_sec": 12.5, "end_sec": 14.0, "raw": "Thanks for watching."},
    ]
    res = process_asr_segments(segs)
    ct = res["clean_text"]
    assert "6-7/10." in ct
    assert "rosuvastatin." in ct
    assert "5-/5 on left shoulder flexion at C2-C3-C4 and L4-S1." in ct
    assert "$180,000." in ct
    assert "Thanks for watching" not in ct
    actions = {a["action"] for a in res["audit_log"]}
    assert "replaced" in actions
    assert "dropped" in actions


def test_golden_clinical_note_and_cost_letter_snapshot(tmp_path):
    store = PriorDocStore(tmp_path / "prior")
    prior_note = (
        "FOLLOWUP NOTE\n"
        "Patient Name:  Jordan Carter\n"
        "Record #:  554102\n"
        "Date:  11/10/2026\n"
        "Diagnostic Impression:\n"
        "1. Cervical disc disruption at C4-C5.\n"
    )
    store.add_document(parse_clinical_text_to_prior_doc(prior_note, source_name="prior.docx"))

    cost_dictation = (
        "SURGICAL COST LETTER\n"
        "Patient Name: Jordan Carter\n"
        "Record #: 554102\n"
        "Date: 12/01/2026\n"
        "To Whom It May Concern: The above-referenced patient is under my care for the following condition: "
        "copy and paste diagnostic impression from the follow-up note of 11-10-26. "
        "Recommend C4-C5 cervical arthroplasty with global estimated cost of $95,000."
    )
    doc_cost = structure_clinical_transcript(
        cost_dictation,
        "connecticut_surgical_cost",
        prior_store=store,
        use_bedrock=False,
        templates_dir=TEMPLATES_DIR,
    )
    assert doc_cost.header["patient_name"] == "Jordan Carter"
    assert doc_cost.header["record_number"] == "554102"
    assert doc_cost.provenance["conditions"] == "PRIOR_DOC"
    assert any("C4-C5" in c for c in doc_cost.sections["conditions"])
    assert "$95,000" in doc_cost.sections["recommendation_and_cost"]
    val_cost = validate_structured_document(doc_cost, cost_dictation, templates_dir=TEMPLATES_DIR)
    assert val_cost["status"] == "PASS", val_cost

    cost_bytes = render_docx_bytes(doc_cost, doctor_id="DC-22089", templates_dir=TEMPLATES_DIR)
    cost_docx = docx.Document(io.BytesIO(cost_bytes))
    cost_txt = "\n".join(p.text for p in cost_docx.paragraphs)
    assert "Jordan Carter" in cost_txt
    assert "C4-C5 cervical arthroplasty" in cost_txt

    note_dictation = (
        "Patient Name: Jordan Carter\n"
        "Record #: 554102\n"
        "Date: 12/01/2026\n"
        "Subjective: Left cervical pain rated 6-7/10 radiating to the left trapezius.\n"
        "Medications: Gabapentin 300 mg nightly.\n"
        "Allergies: No known drug allergies.\n"
        "Treatment/Plan: Continue gabapentin and return in 4 weeks."
    )
    doc_note = structure_clinical_transcript(
        note_dictation,
        "connecticut_followup_tel",
        apply_template_defaults=False,
        use_bedrock=False,
        templates_dir=TEMPLATES_DIR,
    )
    assert doc_note.sections["medications"] == "Gabapentin 300 mg nightly."
    assert doc_note.sections["allergies"] == "No known drug allergies."
    assert "return in 4 weeks" in doc_note.sections["treatment_plan"]
    val_note = validate_structured_document(doc_note, note_dictation, templates_dir=TEMPLATES_DIR)
    assert val_note["status"] == "PASS", val_note
    rendered_note = render_txt(doc_note, doctor_id="DC-22380", templates_dir=TEMPLATES_DIR)
    assert "Medications:  Gabapentin 300 mg nightly." in rendered_note
    assert "Jason M. Highsmith, M.D., FACS" in rendered_note
