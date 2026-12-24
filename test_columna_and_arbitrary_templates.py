"""
test_columna_and_arbitrary_templates.py: Self-contained M4 regression suite.

Covers:
  1. Columna Future Treatment Letter (Liberation Serif 12pt, 8-58 blank spacers collapsed,
     Dear Mr. <LastName>:, normal prose paragraphs not List Bullet, TFR/pmt preserved under
     both DC-22089 and GENERAL, 4-part slash date guard, zero Imaging hijack, PASS).
  2. All 6 existing templates/*.docx end-to-end + <w:smartTag>TFR</w:smartTag>/pmt preservation
     under GENERAL and DC-22089 + non-bold ROS heading preservation.
  3. Arbitrary .docx templates: horizontal/multi-column/vertical stacked/inline Label:\\n____ tables,
     colonless Heading 1/2 & bold colonless headings, {{tag__hint}} placeholders, <w:sdt>/<w:ins>/
     non-PAGE <w:fldSimple> stripping vs header/footer PAGE/NUMPAGES preservation.
  4. Mocked Bedrock converse E2E test verifying ZERO raw 18 Safe Harbor identifiers in outbound
     payload while rendered .docx retains 100% rehydrated values and preserved formatting.
  5. app.py integration: sanitized HTTPException error details + session cleanup + PhiAuditLogger
     zero-PHI verification.
"""
from __future__ import annotations

import io
import json
import re
import sys
import types
import zipfile
from dataclasses import replace as dc_replace
from pathlib import Path

import docx
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Pt, RGBColor
from fastapi.testclient import TestClient

import app as web_app
import pipeline.structurer as st_mod
from pipeline.docx_renderer import render_docx_bytes, render_txt
from pipeline.phi_vault import PhiAuditLogger, PhiVault
from pipeline.structurer import structure_clinical_transcript
from pipeline.templates_registry import TEMPLATES_DIR, discover_templates, get_template, para_full_text, scrub_docx_template_bytes
from pipeline.validator import validate_structured_document


def _add_liberation_para(doc_obj, text: str, *, bold: bool = False, size_pt: int = 12, font_name: str = "Liberation Serif"):
    p = doc_obj.add_paragraph()
    if text:
        r = p.add_run(text)
        r.bold = bold
        r.font.name = font_name
        r.font.size = Pt(size_pt)
    return p


def _build_columna_future_treatment_docx(path: Path, *, spacer_count: int = 10) -> None:
    d = docx.Document()
    _add_liberation_para(d, "Patient Name:", bold=True)
    _add_liberation_para(d, "Record #:", bold=True)
    _add_liberation_para(d, "Date:", bold=True)
    _add_liberation_para(d, "Date of Birth:", bold=True)
    _add_liberation_para(d, "Date of Injury:", bold=True)
    _add_liberation_para(d, "")
    _add_liberation_para(d, "Dear Mr.", bold=False)
    _add_liberation_para(d, "")

    _add_liberation_para(d, "Below is your summary of your history in my office:", bold=True)
    for _ in range(spacer_count):
        _add_liberation_para(d, "")

    _add_liberation_para(d, "Final Diagnoses:", bold=True)
    for _ in range(spacer_count):
        _add_liberation_para(d, "")

    _add_liberation_para(d, "Below is your estimated future treatment:", bold=True)
    for _ in range(spacer_count):
        _add_liberation_para(d, "")

    _add_liberation_para(d, "Thomas F. Roush, M.D.", bold=False)
    _add_liberation_para(d, "Spine Surgeon", bold=False)

    # Embed <w:smartTag>TFR</w:smartTag>/pmt matching real Columna XML
    p_sig = d.add_paragraph()
    smart_xml = (
        f'<w:smartTag {nsdecls("w")} w:uri="urn:schemas-microsoft-com:office:smarttags" w:element="country-region">'
        '<w:r><w:rPr><w:rFonts w:ascii="Liberation Serif" w:hAnsi="Liberation Serif"/><w:sz w:val="24"/></w:rPr>'
        '<w:t>TFR</w:t></w:r></w:smartTag>'
    )
    p_sig._p.append(parse_xml(smart_xml))
    r_pmt = p_sig.add_run("/pmt")
    r_pmt.font.name = "Liberation Serif"
    r_pmt.font.size = Pt(12)

    _add_liberation_para(d, "Dictated but not proofread", bold=False)
    d.save(str(path))


def test_columna_future_treatment_letter_end_to_end(tmp_path):
    tpl_dir = tmp_path / "tpls"
    tpl_dir.mkdir()
    _build_columna_future_treatment_docx(tpl_dir / "Columna_Future_Treatment_Letter.docx", spacer_count=12)

    transcript = (
        "Patient Name: Mateo Vargas. Record #: 558812. Date: 11/18/2026. "
        "Date of Birth: 04/12/1979. Date of Injury: 02/10/2025. "
        "Dear Mr. Vargas: "
        "Below is your summary of your history in my office:\n"
        "You initially presented with persistent cervicalgia and left arm radiculopathy at C5-C6 following a motor vehicle collision.\n\n"
        "Conservative measures including physical therapy and epidural injections provided only temporary relief of your 7/10 neck pain.\n"
        "Final Diagnoses:\n"
        "1. Cervical disc disruption at C5-C6 with left C6 radiculopathy.\n"
        "2. Lumbar myofascial sprain at L4-L5.\n"
        "Below is your estimated future treatment:\n"
        "You have reached maximum medical improvement from conservative care and carry a 7% permanent impairment rating.\n\n"
        "Future medical care includes C5-C6 anterior cervical discectomy and fusion with an estimated global cost of $145,000 and light-duty work restrictions.\n"
        "Thomas F. Roush, M.D.\n"
        "Spine Surgeon\n"
        "TFR/pmt\n"
        "Dictated but not proofread"
    )

    for doc_id in ("DC-22089", "GENERAL"):
        structured = structure_clinical_transcript(
            transcript,
            "columna_future_treatment_letter",
            doctor_id=doc_id,
            apply_template_defaults=False,
            use_bedrock=False,
            templates_dir=tpl_dir,
        )
        assert structured.template_id == "columna_future_treatment_letter"
        assert structured.header["visit_date"] == "11/18/2026"
        assert structured.sections["salutation"] == "Dear Mr. Vargas:"
        assert "imaging" not in structured.sections

        val = validate_structured_document(structured, transcript, templates_dir=tpl_dir)
        assert val["status"] == "PASS", val
        assert val["sentence_coverage_pct"] >= 98.0

        docx_bytes = render_docx_bytes(structured, doctor_id=doc_id, templates_dir=tpl_dir)
        out_doc = docx.Document(io.BytesIO(docx_bytes))
        paras_text = [para_full_text(p).strip() for p in out_doc.paragraphs]
        joined = "\n".join(paras_text)

        # Header & single valid date
        assert "Patient Name:  Mateo Vargas" in joined
        assert "Date:  11/18/2026" in joined
        assert not re.search(r"\b\d{1,2}/\d{1,2}/\d{1,2}/\d{2,4}\b", joined)

        # Salutation completed cleanly and NOT duplicated at bottom
        sal_hits = [p for p in paras_text if "Dear Mr. Vargas" in p]
        assert len(sal_hits) == 1
        assert "Salutation:" not in joined

        # Zero Imaging hijack
        assert "Imaging:" not in joined

        # Signature & TFR/pmt preserved (smartTag unwrapped so p.text also has TFR/pmt) and Liberation Serif 12pt retained
        assert "Thomas F. Roush, M.D." in joined
        assert "Spine Surgeon" in joined
        assert "MD/pmt" not in joined
        sig_p = next(p for p in out_doc.paragraphs if "TFR/pmt" in p.text)
        assert sig_p.text.strip() == "TFR/pmt"
        assert sig_p.runs[0].font.name == "Liberation Serif"
        assert sig_p.runs[0].font.size == Pt(12)

        # Body sections populated below headings as normal prose (NOT List Bullet), retaining Liberation Serif 12pt
        hist_idx = next(i for i, p in enumerate(out_doc.paragraphs) if "Below is your summary of your history in my office:" in p.text)
        assert out_doc.paragraphs[hist_idx].text.strip() == "Below is your summary of your history in my office:"
        body_p = out_doc.paragraphs[hist_idx + 1]
        assert "initially presented" in body_p.text
        assert body_p.style.name != "List Bullet"
        assert body_p.runs[0].bold is False
        assert body_p.runs[0].font.name == "Liberation Serif"
        assert body_p.runs[0].font.size == Pt(12)

        # Blank spacer bloat collapsed: max consecutive blank paragraphs <= 1
        max_consec_blanks = 0
        cur_blanks = 0
        for p in out_doc.paragraphs:
            if not p.text.strip():
                cur_blanks += 1
                max_consec_blanks = max(max_consec_blanks, cur_blanks)
            else:
                cur_blanks = 0
        assert max_consec_blanks <= 1

        # render_txt consistency
        txt = render_txt(structured, doctor_id=doc_id, templates_dir=tpl_dir)
        assert "Dear Mr. Vargas:" in txt
        assert "Salutation:" not in txt
        assert "Below is your summary of your history in my office:" in txt

    # Malformed 4-part slash date must NEVER be emitted silently as valid
    bad_date_tx = transcript.replace("Date: 11/18/2026.", "Date: 10/01/17/2026.")
    bad_doc = structure_clinical_transcript(
        bad_date_tx,
        "columna_future_treatment_letter",
        doctor_id="DC-22089",
        use_bedrock=False,
        templates_dir=tpl_dir,
    )
    assert "10/01/17/2026" not in (bad_doc.header.get("visit_date") or "")
    bad_val = validate_structured_document(bad_doc, bad_date_tx, templates_dir=tpl_dir)
    assert bad_val["status"] == "NEEDS_REVIEW"
    assert any(i["code"] == "malformed_header_date" for i in bad_val["issues"])


def test_all_six_real_templates_end_to_end_and_columna_tfr_preservation():
    cases = [
        (
            "connecticut_followup_tel",
            "DC-22380",
            "Patient Name: Jordan Avery. Record #: 401122. Date: 11/20/2026. "
            "Subjective: Spoke via telephone; neck pain improved at 4/10. "
            "Medications: Gabapentin 300 mg nightly. Allergies: NKDA. "
            "Treatment/Plan: Follow up in 4 weeks.",
            "JMH/pmt",
        ),
        (
            "connecticut_followup",
            "GENERAL",
            "Patient Name: Jordan Avery. Record #: 401122. Date: 11/20/2026. "
            "Subjective: Left shoulder pain 5/10. "
            "Physical Examination: Strength 5/5 throughout. "
            "Treatment/Plan: Continue physical therapy.",
            "JMH/pmt",
        ),
        (
            "carolina_new_patient",
            "DC-22380",
            "Patient Name: Jordan Avery. Record #: 401122. Date: 11/20/2026. "
            "Chief Complaint: Neck and left arm pain. "
            "History of Present Illness: Pain began 3 weeks ago after lifting. "
            "Medications: Ibuprofen 400 mg as needed. "
            "Treatment/Plan: Order cervical MRI.",
            "JMH/pmt",
        ),
        (
            "connecticut_surgical_cost",
            "DC-22089",
            "Patient Name: Jordan Avery. Record #: 401122. Date: 11/20/2026. "
            "To Whom It May Concern: Cervical disc disruption at C5-C6. "
            "Recommend C5-C6 arthroplasty with estimated global cost of $110,000.",
            "TFR/pmt",
        ),
        (
            "columna_followup",
            "GENERAL",
            "Patient Name: Jordan Avery. Record #: 401122. Date: 11/20/2026. "
            "Subjective: Neck stiffness rated 6/10. "
            "Diagnostic Impression: Cervical disc disruption at C4-C5. "
            "Treatment/Plan: Continue home exercise program.",
            "TFR/pmt",
        ),
        (
            "columna_new_patient",
            "DC-22089",
            "Patient Name: Jordan Avery. Record #: 401122. Date: 11/20/2026. "
            "Chief Complaint: Low back pain. "
            "History of Present Illness: Pain radiating into left leg for 2 months. "
            "Diagnostic Impression: Lumbar disc herniation at L4-L5. "
            "Treatment/Plan: Physical therapy for 6 weeks.",
            "TFR/pmt",
        ),
    ]

    for tid, doc_id, tx, expected_initials in cases:
        structured = structure_clinical_transcript(
            tx,
            tid,
            doctor_id=doc_id,
            apply_template_defaults=True,
            use_bedrock=False,
            templates_dir=TEMPLATES_DIR,
        )
        val = validate_structured_document(structured, tx, templates_dir=TEMPLATES_DIR)
        assert val["status"] == "PASS", f"{tid}: {val}"

        out_bytes = render_docx_bytes(structured, doctor_id=doc_id, templates_dir=TEMPLATES_DIR)
        out_doc = docx.Document(io.BytesIO(out_bytes))
        joined = "\n".join(p.text for p in out_doc.paragraphs)
        assert expected_initials in joined, f"{tid} ({doc_id}) missing {expected_initials}"
        if tid.startswith("columna_"):
            assert "MD/pmt" not in joined
            assert "Thomas F. Roush, M.D." in joined
            sig_p = next(p for p in out_doc.paragraphs if "TFR/pmt" in p.text)
            assert sig_p.runs[0].font.name == "Liberation Serif"
            assert sig_p.runs[0].font.size == Pt(12)

        # Verify non-bold ROS items remain non-bold (not forced bold by _set_label_value_para)
        if tid in ("connecticut_followup", "columna_followup"):
            ros_name = "Constitutional:" if tid == "connecticut_followup" else "General:"
            ros_p = next(p for p in out_doc.paragraphs if p.text.startswith(ros_name))
            assert ros_p.runs[0].bold is not True


def test_arbitrary_tables_colonless_headings_placeholders_and_xml_wrappers(tmp_path):
    tpl_dir = tmp_path / "arb_tpls"
    tpl_dir.mkdir()

    # 1. Table-based template: horizontal pair-wise + 2-row multi-col + vertical stacked + inline "Label:\n____"
    t_doc = docx.Document()
    p_hdr = t_doc.sections[0].header.paragraphs[0]
    p_hdr.text = "Page "
    p_hdr._p.append(parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple>'))

    # Stale <w:sdt>, <w:ins>, and non-PAGE <w:fldSimple> on header date line
    p_dt = t_doc.add_paragraph()
    r_dt = p_dt.add_run("Date:")
    r_dt.bold = True
    r_dt.font.name = "Arial"
    r_dt.font.size = Pt(11)
    p_dt._p.append(parse_xml(f'<w:sdt {nsdecls("w")}><w:sdtContent><w:r><w:t>01/01/1999</w:t></w:r></w:sdtContent></w:sdt>'))
    p_dt._p.append(parse_xml(f'<w:ins {nsdecls("w")} w:id="1" w:author="x"><w:r><w:t>02/02/2000</w:t></w:r></w:ins>'))
    p_dt._p.append(parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr=" DATE "><w:r><w:t>03/03/2001</w:t></w:r></w:fldSimple>'))

    # Table 0: 2-row multi-col horizontal + inline "Label:\n____"
    tbl0 = t_doc.add_table(rows=2, cols=4)
    tbl0.cell(0, 0).text = "Patient Name:"
    tbl0.cell(0, 2).text = "Record #:"
    tbl0.cell(1, 0).text = "Work Status:\n____"
    tbl0.cell(1, 1).text = "Allergies:"
    tbl0.cell(1, 2).text = "____"

    # Table 1: Vertical stacked Row 0 -> Row 1 with styled header & empty-run / placeholder target cells
    tbl1 = t_doc.add_table(rows=2, cols=2)
    r_v1 = tbl1.cell(0, 0).paragraphs[0].add_run("Chief Complaint")
    r_v1.bold = True
    r_v1.font.name = "Georgia"
    r_v1.font.size = Pt(11)
    r_v2 = tbl1.cell(0, 1).paragraphs[0].add_run("Treatment/Plan")
    r_v2.bold = True
    r_v2.font.name = "Georgia"
    r_v2.font.size = Pt(11)
    tbl1.cell(1, 1).text = "<Insert plan>"

    raw_buf = io.BytesIO()
    t_doc.save(raw_buf)
    scrubbed, _ = scrub_docx_template_bytes(raw_buf.getvalue())
    (tpl_dir / "Table_Layout_Consult.docx").write_bytes(scrubbed)

    tx_tbl = (
        "Patient Name: Clara Vance. Record #: 712345. Date: 12/05/2026. "
        "Work Status: Light duty, no lifting over 15 lbs. "
        "Allergies: No known drug allergies. "
        "Chief Complaint: Persistent lumbar pain at L4-L5. "
        "Treatment/Plan: Start physical therapy twice weekly."
    )
    doc_tbl = structure_clinical_transcript(tx_tbl, "table_layout_consult", use_bedrock=False, templates_dir=tpl_dir)
    val_tbl = validate_structured_document(doc_tbl, tx_tbl, templates_dir=tpl_dir)
    assert val_tbl["status"] == "PASS", val_tbl

    rendered_tbl_bytes = render_docx_bytes(doc_tbl, doctor_id="GENERAL", templates_dir=tpl_dir)
    out_tbl = docx.Document(io.BytesIO(rendered_tbl_bytes))

    # Stale wrapper dates stripped while PAGE fldSimple preserved in header
    date_line = next(p.text for p in out_tbl.paragraphs if p.text.startswith("Date:"))
    assert "12/05/2026" in date_line
    assert "1999" not in date_line and "2000" not in date_line and "2001" not in date_line
    hdr_xml = out_tbl.sections[0].header._element.xml
    assert "PAGE" in hdr_xml

    ot0 = out_tbl.tables[0]
    assert ot0.cell(0, 1).text == "Clara Vance"
    assert ot0.cell(0, 3).text == "712345"
    assert "Light duty" in ot0.cell(1, 0).text and "____" not in ot0.cell(1, 0).text
    assert "No known drug allergies" in ot0.cell(1, 2).text

    ot1 = out_tbl.tables[1]
    assert "lumbar pain" in ot1.cell(1, 0).text
    assert ot1.cell(1, 0).paragraphs[0].runs[0].font.name == "Georgia"
    assert ot1.cell(1, 0).paragraphs[0].runs[0].bold is False
    assert "physical therapy" in ot1.cell(1, 1).text and "<Insert plan>" not in ot1.cell(1, 1).text

    # 2. Colonless Heading 1 / Heading 2 & bold colonless headings + non-bold heading + {{tag__hint}}
    h_doc = docx.Document()
    _add_liberation_para(h_doc, "Patient Name:", bold=True, font_name="Times New Roman")
    h1 = h_doc.add_paragraph("Chief Complaint", style="Heading 1")
    for r in h1.runs:
        r.font.name = "Times New Roman"
    _add_liberation_para(h_doc, "History of Present Illness", bold=True, font_name="Times New Roman")
    _add_liberation_para(h_doc, "[Insert interval history]", bold=False, font_name="Times New Roman")
    _add_liberation_para(h_doc, "Work Restrictions:", bold=False, font_name="Times New Roman")
    _add_liberation_para(h_doc, "Medications: {{ medications__bulleted_list_of_drug_dose }}", bold=True, font_name="Times New Roman")
    _add_liberation_para(h_doc, "Final Diagnoses", bold=True, font_name="Times New Roman")
    _add_liberation_para(h_doc, "<Insert diagnosis>", bold=False, font_name="Times New Roman")
    h_doc.save(str(tpl_dir / "Colonless_And_Tags.docx"))

    tx_h = (
        "Patient Name: Leo Bennett.\n"
        "Chief Complaint: Right knee pain.\n"
        "History of Present Illness:\n"
        "Pain started after a fall 3 weeks ago.\n\n"
        "Swelling worsened with stairs.\n"
        "Work Restrictions: Sedentary work only.\n"
        "Medications: Ibuprofen 400 mg.\n"
        "Final Diagnoses:\n"
        "1. Right knee medial meniscus tear.\n"
    )
    doc_h = structure_clinical_transcript(tx_h, "colonless_and_tags", use_bedrock=False, templates_dir=tpl_dir)
    val_h = validate_structured_document(doc_h, tx_h, templates_dir=tpl_dir)
    assert val_h["status"] == "PASS", val_h

    out_h = docx.Document(io.BytesIO(render_docx_bytes(doc_h, doctor_id="GENERAL", templates_dir=tpl_dir)))
    h_texts = [p.text for p in out_h.paragraphs if p.text.strip()]
    # Colonless headings stay colonless!
    assert "Chief Complaint" in h_texts and "Chief Complaint:" not in h_texts
    assert "History of Present Illness" in h_texts and "History of Present Illness:" not in h_texts
    assert "Final Diagnoses" in h_texts and "Final Diagnoses:" not in h_texts
    assert "<Insert diagnosis>" not in "\n".join(h_texts)
    assert "[Insert interval history]" not in "\n".join(h_texts)

    # Inserted body paragraphs under Heading 1 and HPI are normal body (not Heading 1, not List Bullet)
    cc_i = h_texts.index("Chief Complaint")
    assert "Right knee pain" in h_texts[cc_i + 1]
    cc_body_p = next(p for p in out_h.paragraphs if "Right knee pain" in p.text)
    assert cc_body_p.style.name not in ("Heading 1", "List Bullet")
    assert cc_body_p.runs[0].font.name == "Times New Roman"

    # Non-bold template heading Work Restrictions: stays non-bold
    wr_p = next(p for p in out_h.paragraphs if p.text.startswith("Work Restrictions:"))
    assert wr_p.runs[0].bold is not True

    # 3. "To Whom This May Concern:" in both cost-letter and clinical-note letter rendering
    cost_tpl = docx.Document()
    cost_tpl.add_paragraph("SURGICAL COST LETTER")
    cost_tpl.add_paragraph("Patient Name:")
    cost_tpl.add_paragraph("To Whom This May Concern:")
    cost_tpl.add_paragraph("STALE BODY LINE TO CLEAR")
    cost_tpl.add_paragraph("Thomas F. Roush, M.D.")
    cost_tpl.save(str(tpl_dir / "Custom_This_Concern_Cost.docx"))

    cost_tx = (
        "Patient Name: Clara Vance. To Whom This May Concern: Cervical disc disruption at C5-C6. "
        "Recommend C5-C6 arthroplasty with estimated global cost of $95,000."
    )
    cost_doc = structure_clinical_transcript(cost_tx, "custom_this_concern_cost", use_bedrock=False, templates_dir=tpl_dir)
    cost_out = docx.Document(io.BytesIO(render_docx_bytes(cost_doc, doctor_id="DC-22089", templates_dir=tpl_dir)))
    cost_txt = "\n".join(p.text for p in cost_out.paragraphs)
    assert "STALE BODY LINE TO CLEAR" not in cost_txt
    assert "$95,000" in cost_txt
    assert any(p.text.strip().startswith("To Whom") for p in cost_out.paragraphs)

    note_concern_tpl = docx.Document()
    note_concern_tpl.add_paragraph("Patient Name:")
    note_concern_tpl.add_paragraph("To Whom This May Concern:")
    note_concern_tpl.add_paragraph("Below is your summary of your history in my office:")
    note_concern_tpl.add_paragraph("Thomas F. Roush, M.D.")
    note_concern_tpl.save(str(tpl_dir / "Note_This_Concern.docx"))

    nc_tx = (
        "Patient Name: Clara Vance. To Whom This May Concern: "
        "Below is your summary of your history in my office: Patient had progressive cervicalgia."
    )
    nc_doc = structure_clinical_transcript(nc_tx, "note_this_concern", use_bedrock=False, templates_dir=tpl_dir)
    nc_out = docx.Document(io.BytesIO(render_docx_bytes(nc_doc, doctor_id="DC-22089", templates_dir=tpl_dir)))
    nc_paras = [p.text.strip() for p in nc_out.paragraphs if p.text.strip()]
    assert any("To Whom" in p for p in nc_paras)
    assert "Salutation:" not in "\n".join(nc_paras)
    assert "progressive cervicalgia" in "\n".join(nc_paras)


def test_mocked_bedrock_converse_zero_phi_and_rehydrated_docx(tmp_path, monkeypatch):
    tpl_dir = tmp_path / "hipaa_tpls"
    tpl_dir.mkdir()
    _build_columna_future_treatment_docx(tpl_dir / "Columna_Future_Treatment_Letter.docx", spacer_count=6)

    outbound_payloads = []

    class FakeClient:
        def converse(self, **kwargs):
            outbound_payloads.append(json.dumps(kwargs, default=str))
            return {
                "output": {
                    "message": {
                        "content": [
                            {
                                "toolUse": {
                                    "input": {
                                        "header_fields": {"visit_date": "[VISIT_DATE]", "dob": "[DOB]", "doi": "[DOI]"},
                                        "sections": {
                                            "salutation": "Dear Mr. [PATIENT_SURNAME]:",
                                            "below_is_your_summary_of_your_history_in_my_office": (
                                                "Evaluated at [ORG_1] in [LOC_1] [ZIP_1] ([PHONE_1], [EMAIL_1]) "
                                                "after consultation with [PERSON_1] on [DATE_1]. "
                                                "Records show [AGE_90_PLUS_1] patient residing at [ADDRESS_1] "
                                                "with SSN [SSN_1], plan [ID_1], account [ID_2], license [ID_3], "
                                                "VIN [ID_4], device [ID_5], claim [ID_6], fax [FAX_1], "
                                                "portal [URL_1], IP [IP_1], biometric [BIOMETRIC_1], photo [ID_7]."
                                            ),
                                            "final_diagnoses": ["Cervical disc disruption at C5-C6."],
                                            "below_is_your_estimated_future_treatment": "Recommend C5-C6 arthroplasty at $135,000.",
                                        },
                                        "extra_sections": [],
                                        "ros_overrides": {},
                                        "ros_keep_defaults": False,
                                        "contextual_repairs": [],
                                        "provenance": {
                                            "salutation": "DICTATED",
                                            "below_is_your_summary_of_your_history_in_my_office": "DICTATED",
                                            "final_diagnoses": "DICTATED",
                                            "below_is_your_estimated_future_treatment": "DICTATED",
                                        },
                                    }
                                }
                            }
                        ]
                    }
                },
                "usage": {"inputTokens": 200, "outputTokens": 120},
                "stopReason": "tool_use",
            }

    class FakeSession:
        def __init__(self, **kw):
            pass

        def client(self, *a, **kw):
            return FakeClient()

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.Session = FakeSession
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    phi_secrets = [
        "Mateo", "Vargas", "991122", "11/18/2026", "04/12/1929", "02/10/2025",
        "742 Evergreen Terrace", "Orlando", "32801", "Mercy Spine Hospital",
        "407-555-0199", "407-555-0188", "mvargas@example.org", "123-45-6789",
        "POL998877", "ACC554433", "DL987654", "1HGCM82633A123456",
        "SN88776655", "CLM445566", "https://portal.example.org/chart", "192.168.10.42",
        "BIO778899", "face_9911.jpg", "Dr. Helena Carter", "97-year-old", "August 14, 2024",
    ]
    transcript = (
        "Patient Name: Mateo Vargas. Record #: 991122. Date: 11/18/2026. "
        "Date of Birth: 04/12/1929. Date of Injury: 02/10/2025. "
        "Dear Mr. Vargas: "
        "Below is your summary of your history in my office: "
        "Evaluated at Mercy Spine Hospital in Orlando, FL 32801 (407-555-0199, mvargas@example.org) "
        "after consultation with Dr. Helena Carter on August 14, 2024. "
        "Records show 97-year-old patient residing at 742 Evergreen Terrace "
        "with SSN 123-45-6789, Policy # POL998877, Account # ACC554433, License # DL987654, "
        "VIN 1HGCM82633A123456, Serial # SN88776655, Claim # CLM445566, Fax: 407-555-0188, "
        "portal https://portal.example.org/chart, IP 192.168.10.42, "
        "biometric ID BIO778899, photo ID face_9911.jpg. "
        "Final Diagnoses: Cervical disc disruption at C5-C6. "
        "Below is your estimated future treatment: Recommend C5-C6 arthroplasty at $135,000."
    )

    audit = PhiAuditLogger(log_path=tmp_path / "audit.jsonl")
    vault = PhiVault(audit_logger=audit)
    sid = vault.create_session()
    try:
        doc = structure_clinical_transcript(
            transcript,
            "columna_future_treatment_letter",
            doctor_id="DC-22089",
            use_bedrock=True,
            auto_repair=False,
            templates_dir=tpl_dir,
            phi_vault=vault,
            phi_session_id=sid,
        )
    finally:
        vault.purge_session(sid)

    assert outbound_payloads, "Expected mocked Bedrock converse call"
    outbound_blob = "\n".join(outbound_payloads)
    for secret in phi_secrets:
        assert secret not in outbound_blob, f"Raw PHI leaked to Bedrock: {secret!r}"

    # Verify audit log has ZERO raw PHI
    audit_blob = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    for secret in phi_secrets:
        assert secret not in audit_blob, f"Raw PHI leaked to PhiAuditLogger: {secret!r}"

    # Verify rendered .docx has 100% rehydrated clinical & patient values + preserved Liberation Serif + TFR/pmt
    out_bytes = render_docx_bytes(doc, doctor_id="DC-22089", templates_dir=tpl_dir)
    out_doc = docx.Document(io.BytesIO(out_bytes))
    full_txt = "\n".join(p.text for p in out_doc.paragraphs)
    for expected in ("Mateo Vargas", "991122", "Dear Mr. Vargas:", "Mercy Spine Hospital", "123-45-6789", "$135,000", "TFR/pmt"):
        assert expected in full_txt


def test_app_sanitized_http_exception_and_session_audit_cleanup(tmp_path, monkeypatch):
    audit_path = tmp_path / "app_phi_audit.jsonl"
    test_audit = PhiAuditLogger(log_path=audit_path)
    test_vault = PhiVault(default_ttl_sec=3600.0, audit_logger=test_audit)

    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))
    monkeypatch.setattr(web_app, "phi_audit_logger", test_audit)
    monkeypatch.setattr(web_app, "phi_vault", test_vault)

    # 1. Force an unexpected error containing raw PHI -> HTTPException detail must be sanitized!
    def boom_with_phi(*args, **kwargs):
        raise RuntimeError(
            "Renderer crashed for Mateo Vargas (SSN 123-45-6789, phone 407-555-0199, email mvargas@example.org)"
        )

    monkeypatch.setattr(web_app, "render_docx_bytes", boom_with_phi)
    client = TestClient(web_app.app)
    r_err = client.post(
        "/api/generate-document",
        json={
            "transcript": "Patient Name: Mateo Vargas. Subjective: Neck pain. Treatment/Plan: Rest.",
            "patient_meta": {"patient_name": "Mateo Vargas", "record_number": "991122"},
            "template_id": "connecticut_followup_tel",
            "doctor_id": "DC-22089",
            "use_bedrock": False,
        },
    )
    assert r_err.status_code == 500
    detail = r_err.json()["detail"]
    for raw_phi in ("Mateo Vargas", "123-45-6789", "407-555-0199", "mvargas@example.org"):
        assert raw_phi not in detail

    # 2. Session cleanup + DELETE /api/session-artifacts record purge events in PhiAuditLogger with zero PHI
    (tmp_path / "gen").mkdir(parents=True, exist_ok=True)
    stale_f = tmp_path / "gen" / "doc_expired99.docx"
    stale_f.write_bytes(b"stale")
    import os
    import time
    old_ts = time.time() - 7200
    os.utime(stale_f, (old_ts, old_ts))

    cleaned = web_app._cleanup_expired_session_artifacts()
    assert cleaned["generated"] == 1

    r_del = client.delete("/api/session-artifacts")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "cleared"

    entries = test_audit.get_entries()
    events = {e["event"] for e in entries}
    assert "SESSION_CREATE" in events
    assert "PURGE_EXPIRED" in events
    assert "PURGE_EXPLICIT" in events
    audit_txt = audit_path.read_text(encoding="utf-8")
    for raw_phi in ("Mateo Vargas", "991122", "123-45-6789", "407-555-0199", "mvargas@example.org"):
        assert raw_phi not in audit_txt


def test_table_cell_salutation_end_to_end_and_placeholder_and_empty_salutation(tmp_path):
    tpl_dir = tmp_path / "tbl_sal_tpls"
    tpl_dir.mkdir()

    # 1. Arbitrary letter template with "Dear Mr." salutation inside a formatted table cell (plus extra cell paragraph)
    d = docx.Document()
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Patient Name:"
    tbl.cell(0, 1).text = "____"
    sal_cell = tbl.cell(1, 0)
    r_sal = sal_cell.paragraphs[0].add_run("Dear Mr.")
    r_sal.font.name = "Georgia"
    r_sal.font.size = Pt(11)
    r_sal.italic = True
    sal_cell.add_paragraph("extra spacer line inside cell")
    tbl.cell(1, 1).text = "Date:"

    _add_liberation_para(d, "Below is your summary of your history in my office:", bold=True)
    _add_liberation_para(d, "")
    _add_liberation_para(d, "Final Diagnoses:", bold=True)
    _add_liberation_para(d, "")
    _add_liberation_para(d, "Thomas F. Roush, M.D.", bold=False)
    d.save(str(tpl_dir / "Table_Salutation_Letter.docx"))

    spec = get_template("table_salutation_letter", templates_dir=tpl_dir)
    sal_slot = spec.slot_map()["salutation"]
    assert sal_slot.slot_type == "salutation"
    assert sal_slot.table_index == 0
    assert sal_slot.row_index == 1
    assert sal_slot.col_index == 0

    tx = (
        "Patient Name: Mateo Vargas. Date: 11/18/2026. "
        "Dear Mr. Vargas: "
        "Below is your summary of your history in my office: "
        "Patient continues to improve following cervical epidural injection. "
        "Final Diagnoses: "
        "1. Cervical disc displacement at C5-C6."
    )
    structured = structure_clinical_transcript(
        tx,
        "table_salutation_letter",
        doctor_id="DC-22089",
        use_bedrock=False,
        templates_dir=tpl_dir,
    )
    assert structured.sections["salutation"] == "Dear Mr. Vargas:"

    val = validate_structured_document(structured, tx, templates_dir=tpl_dir)
    assert val["status"] == "PASS", val

    out_bytes = render_docx_bytes(structured, doctor_id="DC-22089", templates_dir=tpl_dir)
    out_doc = docx.Document(io.BytesIO(out_bytes))
    out_cell = out_doc.tables[0].rows[1].cells[0]
    assert out_cell.text.strip() == "Dear Mr. Vargas:"
    assert "Dear Mr.:" not in out_cell.text
    assert "Salutation:" not in out_cell.text
    assert len(out_cell.paragraphs) == 1
    assert out_cell.paragraphs[0].runs[0].font.name == "Georgia"
    assert out_cell.paragraphs[0].runs[0].font.size == Pt(11)
    assert out_cell.paragraphs[0].runs[0].italic is True
    assert "11/18/2026" in out_doc.tables[0].rows[1].cells[1].text

    # Empty salutation leaves plain "Dear Mr." table cell text untouched gracefully
    empty_sal_doc = dc_replace(structured, sections={**structured.sections, "salutation": ""})
    empty_out = docx.Document(io.BytesIO(render_docx_bytes(empty_sal_doc, doctor_id="DC-22089", templates_dir=tpl_dir)))
    assert empty_out.tables[0].rows[1].cells[0].paragraphs[0].text.strip() == "Dear Mr."

    # 2. {{salutation}} placeholder inside a table cell preserves formatting cleanly
    d_ph = docx.Document()
    tbl_ph = d_ph.add_table(rows=1, cols=2)
    r_ph = tbl_ph.cell(0, 0).paragraphs[0].add_run("{{salutation}}")
    r_ph.font.name = "Georgia"
    r_ph.font.size = Pt(11)
    r_ph.bold = True
    tbl_ph.cell(0, 1).text = "Patient Name:"
    _add_liberation_para(d_ph, "Below is your summary of your history in my office:", bold=True)
    _add_liberation_para(d_ph, "")
    d_ph.save(str(tpl_dir / "Table_Placeholder_Salutation.docx"))

    ph_structured = structure_clinical_transcript(
        "Patient Name: Mateo Vargas. Dear Mr. Vargas: Below is your summary of your history in my office: Doing well.",
        "table_placeholder_salutation",
        doctor_id="DC-22089",
        use_bedrock=False,
        templates_dir=tpl_dir,
    )
    ph_val = validate_structured_document(
        ph_structured,
        "Patient Name: Mateo Vargas. Dear Mr. Vargas: Below is your summary of your history in my office: Doing well.",
        templates_dir=tpl_dir,
    )
    assert ph_val["status"] == "PASS", ph_val
    ph_out = docx.Document(io.BytesIO(render_docx_bytes(ph_structured, doctor_id="DC-22089", templates_dir=tpl_dir)))
    ph_cell = ph_out.tables[0].rows[0].cells[0]
    assert ph_cell.text.strip() == "Dear Mr. Vargas:"
    assert ph_cell.paragraphs[0].runs[0].font.name == "Georgia"
    assert ph_cell.paragraphs[0].runs[0].font.size == Pt(11)
    assert ph_cell.paragraphs[0].runs[0].bold is True
