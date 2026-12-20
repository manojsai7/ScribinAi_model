"""Self-contained unit tests for Milestone M2: template introspection, selection, XML scrubbing, and date guards."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import docx
from docx.shared import Pt

from pipeline.normalize import normalize_header_date
from pipeline.templates_registry import (
    DOCTOR_SIGNATURES,
    TEMPLATES_DIR,
    discover_templates,
    get_doctor_signature,
    introspect_docx_template,
    para_full_text,
    scrub_docx_template_bytes,
    select_best_template,
)
from postprocess import format_dates_mdyy, postprocess_prediction


def _save_docx(doc: docx.Document, path: Path) -> Path:
    doc.save(str(path))
    return path


def _inject_xml_into_docx(src_bytes: bytes, doc_replacements: dict[str, str], extra_files: dict[str, str] | None = None) -> bytes:
    src = io.BytesIO(src_bytes)
    dst = io.BytesIO()
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename in doc_replacements:
                data = doc_replacements[item.filename].encode("utf-8")
            zout.writestr(item, data)
        if extra_files:
            for fn, content in extra_files.items():
                zout.writestr(fn, content.encode("utf-8"))
    return dst.getvalue()


def test_curated_templates_introspect_and_preserve_tfr_smarttag():
    reg = discover_templates(TEMPLATES_DIR)
    expected_headings = {
        "connecticut_followup_tel": "Diagnostic Assessment",
        "connecticut_followup": "Diagnostic Assessment",
        "carolina_new_patient": "Diagnostic Assessment",
        "connecticut_surgical_cost": "Conditions",
        "columna_followup": "Diagnostic Impression",
        "columna_new_patient": "Diagnostic Impression",
    }
    for tid, exp_heading in expected_headings.items():
        assert tid in reg
        spec = reg[tid]
        assert spec.assessment_heading == exp_heading
        assert spec.path(TEMPLATES_DIR).is_file()

    # Verify TFR/pmt smartTag readability and preservation under scrub_docx_template_bytes
    for fname in ("Followup Note template - Columna.docx", "New Patient Evaluation Template - Columna.docx"):
        fpath = TEMPLATES_DIR / fname
        d = docx.Document(str(fpath))
        tfr_paras = [para_full_text(p).strip() for p in d.paragraphs if "TFR/pmt" in para_full_text(p)]
        assert tfr_paras, f"Expected TFR/pmt smartTag text in {fname}"

        scrubbed, notes = scrub_docx_template_bytes(fpath.read_bytes())
        d2 = docx.Document(io.BytesIO(scrubbed))
        tfr_paras_after = [para_full_text(p).strip() for p in d2.paragraphs if "TFR/pmt" in para_full_text(p)]
        assert tfr_paras_after == tfr_paras


def test_scrub_clears_header_sdt_and_ins_dates_while_keeping_smarttag_tfr():
    base = docx.Document()
    hdr = base.sections[0].header
    hdr.paragraphs[0].text = "HDR_DATE_MARKER"
    base.add_paragraph("Date: DOC_DATE_MARKER")
    base.add_paragraph("SIG_MARKER")
    base.add_paragraph("HPI: MRI performed on 04/07/2026 showed improvement.")
    buf = io.BytesIO()
    base.save(buf)

    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        hdr_xml = zf.read("word/header1.xml").decode("utf-8")

    doc_xml = doc_xml.replace(
        "<w:t>Date: DOC_DATE_MARKER</w:t>",
        '<w:t xml:space="preserve">Date: </w:t></w:r>'
        '<w:sdt><w:sdtContent><w:r><w:t>10/01/2025</w:t></w:r></w:sdtContent></w:sdt>'
        '<w:r><w:t></w:t>',
    ).replace(
        "<w:r><w:t>SIG_MARKER</w:t></w:r>",
        '<w:smartTag w:element="country-region"><w:r><w:t>TFR</w:t></w:r></w:smartTag><w:r><w:t>/pmt</w:t></w:r>',
    )
    # Also wrap body MRI date in <w:ins> to prove body clinical dates are NOT scrubbed
    doc_xml = doc_xml.replace(
        "<w:r><w:t>HPI: MRI performed on 04/07/2026 showed improvement.</w:t></w:r>",
        '<w:ins w:id="9"><w:r><w:t>HPI: MRI performed on 04/07/2026 showed improvement.</w:t></w:r></w:ins>',
    )
    hdr_xml = hdr_xml.replace(
        "<w:t>HDR_DATE_MARKER</w:t>",
        '<w:t>Date: </w:t></w:r><w:ins w:id="2"><w:r><w:t>08/26/2025</w:t></w:r></w:ins><w:r><w:t></w:t>',
    )

    mutated = _inject_xml_into_docx(
        buf.getvalue(),
        {"word/document.xml": doc_xml, "word/header1.xml": hdr_xml},
    )
    scrubbed, notes = scrub_docx_template_bytes(mutated)
    assert any("SDT/ins date" in n for n in notes)

    out_doc = docx.Document(io.BytesIO(scrubbed))
    all_body = "\n".join(para_full_text(p) for p in out_doc.paragraphs)
    all_hdr = "\n".join(para_full_text(p) for p in out_doc.sections[0].header.paragraphs)
    assert "10/01/2025" not in all_body
    assert "08/26/2025" not in all_hdr
    assert "TFR/pmt" in all_body
    assert "04/07/2026" in all_body


def test_columna_future_treatment_letter_introspection_and_no_spurious_imaging(tmp_path):
    d = docx.Document()
    d.add_paragraph("Patient Name:")
    d.add_paragraph("Record #:")
    d.add_paragraph("Date:")
    d.add_paragraph("Date of Birth:")
    d.add_paragraph("Date of Injury:")
    d.add_paragraph("Dear Mr.")
    d.add_paragraph("Below is your summary of your history in my office:")
    d.add_paragraph("Final Diagnoses:")
    d.add_paragraph("Below is your estimated future treatment:")
    d.add_paragraph("Thomas F. Roush, M.D.")
    d.add_paragraph("Spine Surgeon")
    d.add_paragraph("TFR/pmt")
    d.add_paragraph("Dictated but not proofread")

    tpl_path = _save_docx(d, tmp_path / "Columna_Future_Treatment_Letter.docx")
    spec = introspect_docx_template(tpl_path)

    assert spec.kind == "clinical_note"
    assert spec.default_doctor_id == "DC-22089"
    assert spec.assessment_heading == "Final Diagnoses"
    assert "imaging" not in spec.sections
    assert "imaging" not in spec.slot_map()

    slots = spec.slot_map()
    assert "salutation" in slots
    assert slots["salutation"].slot_type == "salutation"
    assert "below_is_your_summary_of_your_history_in_my_office" in slots
    assert "diagnostic_assessment" in slots
    assert slots["diagnostic_assessment"].is_list is True
    assert "below_is_your_estimated_future_treatment" in slots

    # Even a longer variant (>50 chars) must be discovered cleanly
    d_long = docx.Document()
    d_long.add_paragraph("To Whom It May Concern:")
    d_long.add_paragraph("Below is the summary of your medical history in my office:")
    d_long.add_paragraph("Final Diagnoses:")
    d_long.add_paragraph("Below is your estimated future treatment:")
    spec_long = introspect_docx_template(_save_docx(d_long, tmp_path / "Long_Heading_Letter.docx"))
    assert spec_long.kind == "clinical_note"
    assert "salutation" in spec_long.sections
    assert "below_is_the_summary_of_your_medical_history_in_my_office" in spec_long.sections
    assert "diagnostic_assessment" in spec_long.sections
    assert "below_is_your_estimated_future_treatment" in spec_long.sections
    assert "imaging" not in spec_long.sections

    # "To Whom This May Concern:" variant: salutation slot when body headings follow, cost_letter otherwise
    d_twtmc_letter = docx.Document()
    d_twtmc_letter.add_paragraph("To Whom This May Concern:")
    d_twtmc_letter.add_paragraph("Below is your summary of your history in my office:")
    d_twtmc_letter.add_paragraph("Final Diagnoses:")
    d_twtmc_letter.add_paragraph("Below is your estimated future treatment:")
    spec_twtmc_letter = introspect_docx_template(_save_docx(d_twtmc_letter, tmp_path / "TWTMC_Letter.docx"))
    assert spec_twtmc_letter.kind == "clinical_note"
    assert "salutation" in spec_twtmc_letter.sections
    assert spec_twtmc_letter.slot_map()["salutation"].slot_type == "salutation"
    assert "imaging" not in spec_twtmc_letter.sections

    d_twtmc_cost = docx.Document()
    d_twtmc_cost.add_paragraph("To Whom This May Concern:")
    d_twtmc_cost.add_paragraph("Thomas F. Roush, M.D.")
    spec_twtmc_cost = introspect_docx_template(_save_docx(d_twtmc_cost, tmp_path / "TWTMC_Cost.docx"))
    assert spec_twtmc_cost.kind == "cost_letter"
    assert "salutation" in spec_twtmc_cost.sections
    assert "conditions" in spec_twtmc_cost.sections


def test_select_best_template_no_cost_letter_or_followup_hijack(tmp_path):
    # Copy curated templates + add a Future Treatment Letter template into tmp_path
    for p in TEMPLATES_DIR.glob("*.docx"):
        if not p.name.startswith("~$"):
            (tmp_path / p.name).write_bytes(p.read_bytes())

    ftl = docx.Document()
    ftl.add_paragraph("Patient Name:")
    ftl.add_paragraph("Date:")
    ftl.add_paragraph("Dear Mr.")
    ftl.add_paragraph("Below is your summary of your history in my office:")
    ftl.add_paragraph("Final Diagnoses:")
    ftl.add_paragraph("Below is your estimated future treatment:")
    ftl.add_paragraph("Thomas F. Roush, M.D.")
    _save_docx(ftl, tmp_path / "Columna_Future_Treatment_Letter.docx")

    ftl_transcript = (
        "Patient Name: Jordan Carter. Record #: 230379. Date: 10/17/2026. "
        "Dear Mr. Carter: Below is your summary of your history in my office: "
        "Patient was seen in follow-up for cervical pain. "
        "Final Diagnoses: Cervical disc disruption at C4-C5. "
        "Below is your estimated future treatment: Patient is at MMI. "
        "The estimated cost of future cervical discectomy is $180,000."
    )

    # 1. With Future Treatment Letter template present, must pick it (not surgical cost, not columna_followup)
    chosen = select_best_template(ftl_transcript, doctor_id="DC-22089", templates_dir=tmp_path)
    assert chosen == "columna_future_treatment_letter"

    # 2. Even against ONLY curated templates, must NOT hijack to connecticut_surgical_cost
    chosen_curated = select_best_template(ftl_transcript, doctor_id="DC-22089", templates_dir=TEMPLATES_DIR)
    assert chosen_curated != "connecticut_surgical_cost"

    # 3. Future Treatment Letter opening with "To Whom It May Concern:" or "To Whom This May Concern:"
    #    must still route to the Future Treatment Letter template rather than connecticut_surgical_cost
    for sal_phrase in ("To Whom It May Concern:", "To Whom This May Concern:"):
        twimc_ftl_transcript = (
            f"Patient Name: Jordan Carter. Record #: 230379. Date: 10/17/2026. {sal_phrase} "
            "Below is your summary of your history in my office: Patient was seen in follow-up. "
            "Final Diagnoses: Cervical disc disruption at C4-C5. "
            "Below is your estimated future treatment: Estimated cost of surgery is $180,000."
        )
        assert select_best_template(twimc_ftl_transcript, doctor_id="DC-22089", templates_dir=tmp_path) == "columna_future_treatment_letter"
        assert select_best_template(twimc_ftl_transcript, doctor_id="DC-22089", templates_dir=TEMPLATES_DIR) != "connecticut_surgical_cost"

    # 4. Genuine surgical cost letter still picks connecticut_surgical_cost (for both It/This variants)
    for sal_phrase in ("To Whom It May Concern:", "To Whom This May Concern:"):
        cost_transcript = (
            f"SURGICAL COST LETTER\n{sal_phrase} Patient is under my care for C4-5 disc herniation. "
            "Global estimated cost of surgery is approximately $180,000."
        )
        assert select_best_template(cost_transcript, doctor_id="DC-22089", templates_dir=tmp_path) == "connecticut_surgical_cost"


def test_get_doctor_signature_keeps_general_non_destructive():
    sig_gen = get_doctor_signature("GENERAL", template_id="columna_followup", templates_dir=TEMPLATES_DIR)
    assert sig_gen == DOCTOR_SIGNATURES["GENERAL"]
    assert sig_gen.doctor_id == "GENERAL"


def test_arbitrary_docx_layouts_headings_vertical_and_inline_tables(tmp_path):
    d = docx.Document()
    d.add_paragraph("CLINICAL EVALUATION FORM")

    # Heading 1 / Heading 2 colonless headings (up to 12 words) + style-bold custom style
    h1 = d.add_paragraph("History of Present Illness")
    h1.style = "Heading 1"
    h2 = d.add_paragraph("Estimated Future Treatment and Rehabilitation Plan")
    h2.style = "Heading 2"

    bold_style = d.styles.add_style("CustomBoldHdr", docx.enum.style.WD_STYLE_TYPE.PARAGRAPH)
    bold_style.font.bold = True
    bold_style.font.size = Pt(11)
    p_custom = d.add_paragraph("Work Restrictions and Functional Capacity")
    p_custom.style = bold_style

    # Long labeled heading with parentheses and period (<= 14 words, <= 140 chars)
    d.add_paragraph("U.S. Orthopedic Impairment Rating (AMA 6th Ed.):")

    # Negative guard: multi-sentence prose with colon & long non-heading bold sentence must NOT become slots
    d.add_paragraph("First sentence ends here. Second sentence label: value should not be a slot.")
    p_prose = d.add_paragraph()
    p_prose.add_run("The patient was seen today for ").bold = False
    p_prose.add_run("severe").bold = True
    p_prose.add_run(" neck pain without radiation.")

    # Vertical / stacked 1-column table
    vtbl = d.add_table(rows=4, cols=1)
    vtbl.cell(0, 0).text = "Chief Complaint:"
    vtbl.cell(1, 0).text = ""
    vtbl.cell(2, 0).text = "Final Diagnoses:"
    vtbl.cell(3, 0).text = "____"

    # Horizontal 2-column table + inline "Label:\n____" cell + {{tag__hint}}
    htbl = d.add_table(rows=2, cols=2)
    htbl.cell(0, 0).text = "Patient Name:"
    htbl.cell(0, 1).text = ""
    htbl.cell(1, 0).text = "Allergies:\n____"
    htbl.cell(1, 1).text = "Medications: {{ medications__bulleted_list }}"

    spec = introspect_docx_template(_save_docx(d, tmp_path / "Arbitrary_Layout.docx"))
    slots = spec.slot_map()

    assert "hpi" in slots
    assert "estimated_future_treatment_and_rehabilitation_plan" in slots
    assert "work_restrictions_and_functional_capacity" in slots
    assert "u_s_orthopedic_impairment_rating_ama_6th_ed" in slots
    assert "chief_complaint" in slots
    assert slots["chief_complaint"].slot_type == "table_cell"
    assert slots["chief_complaint"].row_index == 1 and slots["chief_complaint"].col_index == 0
    assert "diagnostic_assessment" in slots
    assert spec.assessment_heading == "Final Diagnoses"
    assert slots["diagnostic_assessment"].row_index == 3 and slots["diagnostic_assessment"].col_index == 0
    assert "allergies" in slots and slots["allergies"].slot_type == "table_cell"
    assert "medications" in slots and slots["medications"].format_hint == "bulleted list"
    assert "patient_name" in spec.header_fields

    # Ensure multi-sentence prose & inline bold-word prose did NOT leak into slots
    assert not any("first_sentence" in k or "value_should" in k or "severe" in k for k in slots)


def test_date_guards_normalize_header_date_and_postprocess_format_dates():
    # 1. Malformed 4-part slash/dash dates rejected by normalize_header_date
    for bad in ("10/01/17/2026", "9/20/20/20", "10-01-17-2026", "02/30/2026", "13/01/2026", "02/29/2025", "10/01", "", "N/A"):
        norm, ok = normalize_header_date(bad)
        assert ok is False, f"Expected {bad!r} to be rejected, got {(norm, ok)}"
        assert norm == bad.strip()

    # 2. Valid calendar dates normalized cleanly
    assert normalize_header_date("10-17-2026") == ("10/17/2026", True)
    assert normalize_header_date("1/5/2026") == ("01/05/2026", True)
    assert normalize_header_date("02/29/2024") == ("02/29/2024", True)
    assert normalize_header_date("November 3, 2026") == ("11/03/2026", True)
    assert normalize_header_date("03/30/60", prefer_past=True) == ("03/30/1960", True)
    assert normalize_header_date("11/19/26", prefer_past=False) == ("11/19/2026", True)

    # 3. postprocess.format_dates_mdyy & postprocess_prediction NEVER mutate 4-part slash dates
    assert format_dates_mdyy("Date: 10/01/17/2026") == "Date: 10/01/17/2026"
    assert format_dates_mdyy("Date: 9/20/20/20") == "Date: 9/20/20/20"
    assert format_dates_mdyy("Date: 10-01-17-2026") == "Date: 10-01-17-2026"
    assert postprocess_prediction("Patient Name: John Doe Date: 10/01/17/2026") == "Patient Name: John Doe Date: 10/01/17/2026"

    # 4. Normal 3-part dates still format identically
    assert format_dates_mdyy("Date: 11/03/2026 and November 3, 2026") == "Date: 11/3/26 and 11/3/26"
    assert format_dates_mdyy("DOB: 03/30/1960") == "DOB: 3/30/60"
