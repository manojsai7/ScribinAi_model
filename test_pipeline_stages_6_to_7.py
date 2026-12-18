"""Tests for Stages 6-7: PriorDocStore, PHI redaction, Bedrock/fallback structurer, faithfulness validator, and .docx rendering."""
import io
from pathlib import Path

import docx

from pipeline.docx_renderer import render_docx_bytes, render_txt
from pipeline.prior_docs import PriorDocStore, parse_clinical_text_to_prior_doc
from pipeline.structurer import extract_and_redact_phi, structure_clinical_transcript
from pipeline.templates_registry import TEMPLATES_DIR
from pipeline.validator import validate_structured_document


def test_phi_redaction_and_prior_doc_resolution(tmp_path):
    store = PriorDocStore(tmp_path / "prior")
    prior_note = (
        "FOLLOWUP NOTE\n"
        "Patient Name:  Aaron Johnson\n"
        "Record #:  232965\n"
        "Date:  11/19/2026\n"
        "Date of Birth:  10/11/1984\n"
        "Date of Injury:  06/26/2025\n"
        "Diagnostic Impression:\n"
        "1. Status post left L4-S1 microdiscectomy with laminotomy performed on 04/07/2026.\n"
        "2. Cervical disc disruptions at C3-4 and C5-6.\n"
    )
    store.add_document(parse_clinical_text_to_prior_doc(prior_note, source_name="prior.docx"))

    dictation = (
        "SURGICAL COST LETTER\n"
        "Patient Name: Aaron Johnson\n"
        "Record #: 232965\n"
        "Date: 12/04/2026\n"
        "To Whom It May Concern: The above-referenced patient is under my care for the following condition: "
        "copy and paste diagnostic impression from the follow-up note of 11-19-26. "
        "In order to optimize the condition for neck an option will be to proceed maximal discectomy and "
        "arthroplasty at C3-C4 and C5-C6. Global estimated cost of surgery is approximately $180,000."
    )
    redacted, meta, repl = extract_and_redact_phi(dictation)
    assert "Aaron Johnson" not in redacted
    assert "232965" not in redacted
    assert meta["record_number"] == "232965"
    assert "[PATIENT_NAME]" in redacted and "[RECORD_ID]" in redacted

    doc = structure_clinical_transcript(
        dictation,
        "connecticut_surgical_cost",
        prior_store=store,
        use_bedrock=False,
    )
    assert doc.provenance["conditions"] == "PRIOR_DOC"
    assert any("L4-S1 microdiscectomy" in c for c in doc.sections["conditions"])

    val = validate_structured_document(doc, dictation)
    assert val["status"] == "PASS", val

    # Render .docx and confirm Roush signature + ZERO leaked sample patient names
    raw_bytes = render_docx_bytes(doc, doctor_id="DC-22089", templates_dir=TEMPLATES_DIR)
    rendered = docx.Document(io.BytesIO(raw_bytes))
    full_txt = "\n".join(p.text for p in rendered.paragraphs)
    assert "Aaron Johnson" in full_txt
    assert "232965" in full_txt
    assert "$180,000" in full_txt
    assert "Thomas F. Roush, M.D." in full_txt
    assert "Jason M. Highsmith" not in full_txt
    assert "Francisco" not in full_txt and "Christopher" not in full_txt


def test_testing_1_template_fit_provenance_and_ros_toggle():
    t1_path = Path(r"D:\Downloads\testing_1.docx")
    if not t1_path.is_file():
        return
    d = docx.Document(str(t1_path))
    txt = "\n".join(p.text for p in d.paragraphs if p.text.strip())

    # 1. With template defaults enabled
    doc = structure_clinical_transcript(
        txt,
        "connecticut_followup_tel",
        apply_template_defaults=True,
        use_bedrock=False,
    )
    val = validate_structured_document(doc, txt)
    assert val["sentence_coverage_pct"] >= 85.0
    assert doc.sections["imaging"]
    assert "C4-5" in doc.sections["imaging"]
    assert doc.ros_provenance["Head"] == "TEMPLATE_DEFAULT"

    raw_bytes = render_docx_bytes(doc, doctor_id="DC-22380", templates_dir=TEMPLATES_DIR)
    out_doc = docx.Document(io.BytesIO(raw_bytes))
    out_txt = "\n".join(p.text for p in out_doc.paragraphs)
    hdr_txt = "\n".join(p.text for s in out_doc.sections for p in s.header.paragraphs)
    assert "Testing" in out_txt and "Testing" in hdr_txt
    assert "Bonnie" not in hdr_txt and "Hilda" not in hdr_txt
    assert "Imaging:" in out_txt
    assert "Jason M. Highsmith, M.D., FACS" in out_txt

    # 2. With template defaults disabled (strict dictated-only safety mode)
    doc_strict = structure_clinical_transcript(
        txt,
        "connecticut_followup_tel",
        apply_template_defaults=False,
        use_bedrock=False,
    )
    assert "Constitutional" in doc_strict.ros
    assert "Head" not in doc_strict.ros
    txt_strict = render_txt(doc_strict, doctor_id="DC-22380")
    assert "Head:" not in txt_strict

    doc_no_ros = structure_clinical_transcript(
        "Subjective: Left neck pain 6/10.",
        "connecticut_followup_tel",
        apply_template_defaults=False,
        use_bedrock=False,
    )
    assert not doc_no_ros.ros
    assert "Review of Systems:" not in render_txt(doc_no_ros, doctor_id="DC-22380")


def test_validator_catches_hallucinated_values_and_laterality():
    clean_transcript = "Subjective: Left neck pain 6-7/10. Medications: Ibuprofen 400 mg."
    doc = structure_clinical_transcript(
        clean_transcript,
        "connecticut_followup_tel",
        use_bedrock=False,
    )
    # Inject ungrounded drug, flipped laterality, and fake pain score
    doc.sections["subjective"] = "Right neck pain 9/10."
    doc.sections["medications"] = "ketoprofen 100 mg"
    doc.provenance["subjective"] = "DICTATED"
    doc.provenance["medications"] = "DICTATED"

    val = validate_structured_document(doc, clean_transcript)
    assert val["status"] == "NEEDS_REVIEW"
    codes = {iss["code"] for iss in val["issues"]}
    assert "ungrounded_clinical_value" in codes
    assert "ungrounded_laterality" in codes
    assert "ungrounded_medication" in codes
