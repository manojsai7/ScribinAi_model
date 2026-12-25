"""Tests for Stages 6-7: PriorDocStore, PHI redaction, Bedrock/fallback structurer, faithfulness validator, and .docx rendering."""
import copy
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


def test_dynamic_table_template_auto_match_and_roush_signature(tmp_path):
    from pipeline.templates_registry import discover_templates

    # 1. Build a brand-new arbitrary clinic .docx template containing column tables + custom fields + placeholder
    tpl = docx.Document()
    tpl.add_paragraph("WORKERS COMP CONSULTATION")
    t_hdr = tpl.add_table(rows=2, cols=4)
    t_hdr.cell(0, 0).text = "Patient Name:"
    t_hdr.cell(0, 2).text = "Record #:"
    t_hdr.cell(1, 0).text = "Date:"
    t_hdr.cell(1, 2).text = "Work Status:"

    t_body = tpl.add_table(rows=2, cols=2)
    t_body.cell(0, 0).text = "Chief Complaint:"
    t_body.cell(1, 0).text = "Diagnostic Impression:"

    tpl.add_paragraph("Treatment/Plan:  {{Treatment/Plan}}")
    tpl_path = tmp_path / "Workers_Comp_Consult.docx"
    tpl.save(str(tpl_path))

    reg = discover_templates(tmp_path)
    assert "workers_comp_consult" in reg
    spec = reg["workers_comp_consult"]
    assert "work_status" in spec.sections
    assert "chief_complaint" in spec.sections

    transcript = (
        "Patient Name is Atanel Beaubrun, Medicare 237836. "
        "Chief Complaint: Persistent neck pain at C3-C4. "
        "Work Status: Modified duty with no lifting over 10 pounds. "
        "Diagnostic Impression: Cervical disc disruption C3-4. "
        "Treatment/Plan: Recommend cervical epidural steroid injection."
    )
    doc = structure_clinical_transcript(
        transcript,
        "workers_comp_consult",
        patient_meta={"visit_date": "11/25/2026"},
        use_bedrock=False,
        templates_dir=tmp_path,
    )
    assert doc.header["patient_name"] == "Atanel Beaubrun"
    assert doc.header["record_number"] == "237836"
    assert "Atanel Beaubrun" not in str(doc.sections.get("chief_complaint", ""))
    val = validate_structured_document(doc, transcript, templates_dir=tmp_path)
    assert val["status"] == "PASS", val

    out_bytes = render_docx_bytes(doc, doctor_id="DC-22089_clean_v2", templates_dir=tmp_path)
    out_doc = docx.Document(io.BytesIO(out_bytes))
    assert out_doc.tables[0].cell(0, 1).text == "Atanel Beaubrun"
    assert out_doc.tables[0].cell(0, 3).text == "237836"
    assert "Modified duty" in out_doc.tables[0].cell(1, 3).text
    assert "C3-C4" in out_doc.tables[1].cell(0, 1).text
    assert "Cervical disc disruption" in out_doc.tables[1].cell(1, 1).text
    assert "epidural steroid injection" in "\n".join(p.text for p in out_doc.paragraphs)

    # 2. Explicit Columna New Patient Evaluation for DC-22089_clean_v2 + stamps Roush signature
    auto_doc = structure_clinical_transcript(
        "Patient Name is Atanel Bobrun, Medicare 237836. Chief Complaint: Neck pain. "
        "History of Present Illness: 45-year-old male after prior ACDF. "
        "Family History is noncontributory. Social History: Nonsmoker. "
        "Physical Examination: Trachea is midline. Diagnostic Impression: C3-4 disc disruption.",
        "columna_new_patient",
        doctor_id="DC-22089_clean_v2",
        use_bedrock=False,
        templates_dir=TEMPLATES_DIR,
    )
    assert auto_doc.template_id == "columna_new_patient"
    rendered_roush = render_txt(auto_doc, doctor_id="DC-22089_clean_v2", templates_dir=TEMPLATES_DIR)
    assert "Thomas F. Roush, M.D." in rendered_roush
    assert "TFR/pmt" in rendered_roush
    assert "Jason M. Highsmith" not in rendered_roush


def test_tel_template_smarttag_date_removed_and_bedrock_self_repair(monkeypatch):
    import zipfile
    import pipeline.structurer as st_mod

    # Verify scrubbed header1.xml on Connecticut Telephone Note has zero stale 08/26/2025
    with zipfile.ZipFile(TEMPLATES_DIR / "CONNECTICUT FOLLOWUP TELEPHONE NOTE.docx") as z:
        assert "08/26/2025" not in z.read("word/header1.xml").decode("utf-8", "ignore")

    # Mock Bedrock dropping HPI on attempt 1, then placing all sentences cleanly on repair attempt 2
    calls = []

    def fake_invoke(model_id, sys_p, usr_p, tool_cfg, **kw):
        calls.append(usr_p)
        if len(calls) == 1:
            return {
                "header_fields": {"visit_date": "11/25/2026"},
                "sections": {"subjective": "Patient returns for cervical followup."},
                "ros_overrides": {},
                "ros_keep_defaults": False,
                "provenance": {"subjective": "DICTATED"},
            }, {"input_tokens": 200, "output_tokens": 80, "latency_sec": 0.4, "estimated_cost_usd": 0.0006, "stop_reason": "tool_use"}
        return {
            "header_fields": {"visit_date": "11/25/2026"},
            "sections": {
                "subjective": "Patient returns for cervical followup.",
                "medications": "Takes Cymbalta 60 mg daily.",
                "treatment_plan": "Proceed with bilateral C7-T3 radiofrequency ablation.",
            },
            "ros_overrides": {},
            "ros_keep_defaults": False,
            "provenance": {"subjective": "DICTATED", "medications": "DICTATED", "treatment_plan": "DICTATED"},
        }, {"input_tokens": 240, "output_tokens": 110, "latency_sec": 0.5, "estimated_cost_usd": 0.0008, "stop_reason": "tool_use"}

    monkeypatch.setattr(st_mod, "_invoke_bedrock", fake_invoke)
    transcript = "Subjective: Patient returns for cervical followup. Medications: Takes Cymbalta 60 mg daily. Treatment/Plan: Proceed with bilateral C7-T3 radiofrequency ablation."
    doc = structure_clinical_transcript(transcript, "connecticut_followup_tel", apply_template_defaults=False, use_bedrock=True)
    assert len(calls) == 2
    assert doc.usage.get("repair_pass") is True
    assert doc.header["visit_date"] == "11/25/2026"
    val = validate_structured_document(doc, transcript)
    assert val["status"] == "PASS", val
    assert val["sentence_coverage_pct"] == 100.0


def test_columna_signature_page_dirty_end_patient_label_and_dc22248_guard(tmp_path):
    import zipfile
    from pipeline.templates_registry import get_doctor_signature

    assert get_doctor_signature("DC-22248").name_line == ""

    doc = structure_clinical_transcript(
        "Patient Name: Atanel Beaubrun. Date: 11/25/2026. "
        "HPI: Patient presents for routine cervical followup after epidural steroid injection. "
        "Treatment/Plan: Continue physical therapy and follow up in 4 weeks.",
        "columna_followup",
        apply_template_defaults=True,
        use_bedrock=False,
        templates_dir=TEMPLATES_DIR,
    )
    out_bytes = render_docx_bytes(doc, doctor_id="DC-22089_clean_v2", templates_dir=TEMPLATES_DIR)
    rendered = docx.Document(io.BytesIO(out_bytes))
    all_paras = "\n".join(p.text for p in rendered.paragraphs)
    assert "Thomas F. Roush, M.D." in all_paras
    assert "TFR/pmt" in all_paras

    # Word PAGE field refresh flags must be set for multi-page patient/date headers
    with zipfile.ZipFile(io.BytesIO(out_bytes)) as zf:
        settings_xml = zf.read("word/settings.xml").decode("utf-8", "ignore")
        assert "updateFields" in settings_xml
        has_dirty = any(
            'w:dirty="true"' in zf.read(n).decode("utf-8", "ignore")
            for n in zf.namelist()
            if n.startswith("word/") and n.endswith(".xml")
        )
        assert has_dirty

    # Custom multi-specialty template with trailing blank paragraphs + footer Patient Name vs Physician Name
    tpl = docx.Document()
    tpl.add_paragraph("DERMATOLOGY PROCEDURE NOTE")
    tpl.add_paragraph("Patient Name:")
    tpl.add_paragraph("HPI:")
    tpl.add_paragraph("Treatment/Plan:")
    for _ in range(18):
        tpl.add_paragraph("")
    tpl.add_paragraph("Physician Name:")
    tpl.add_paragraph("Patient Name:")
    (tmp_path / "Derm_Note.docx").parent.mkdir(parents=True, exist_ok=True)
    tpl.save(str(tmp_path / "Derm_Note.docx"))

    st = structure_clinical_transcript(
        "Rhea, last name Shervan, today's date 11-19-2026. "
        "HPI: Patient received Xeomin treatment to glabella and lateral canthal rhytides. "
        "Review of Systems: Constitutional: Denies fever. HEENT: Normal. "
        "Treatment/Plan: Follow up in 3 months.",
        "derm_note",
        apply_template_defaults=False,
        use_bedrock=False,
        templates_dir=tmp_path,
    )
    assert st.header["patient_name"] == "Rhea Shervan"
    assert st.header["visit_date"] == "11/19/2026"
    # "Xeomin treatment" inside HPI must NOT falsely trigger early Treatment/Plan split!
    assert "Xeomin treatment" in st.sections.get("hpi", "")
    assert "3 months" in st.sections.get("treatment_plan", "")

    derm_bytes = render_docx_bytes(st, doctor_id="DC-22248", templates_dir=tmp_path)
    derm_doc = docx.Document(io.BytesIO(derm_bytes))
    derm_paras = [p.text for p in derm_doc.paragraphs if p.text.strip()]
    assert any("Physician Name:" in p and "Rhea" not in p for p in derm_paras)
    assert sum("Patient Name:" in p and "Rhea Shervan" in p for p in derm_paras) >= 2


def test_pricing_table_contextual_repairs_and_extra_sections_validation(monkeypatch, tmp_path):
    import pipeline.structurer as st_mod
    from pipeline.structurer import MODEL_PRICE_PER_1M

    assert MODEL_PRICE_PER_1M["us.anthropic.claude-haiku-4-5-20251001-v1:0"] == (1.10, 5.50)
    assert MODEL_PRICE_PER_1M["us.anthropic.claude-haiku-5-5"] == (0.11, 0.55)
    assert MODEL_PRICE_PER_1M["us.amazon.nova-2-lite-v1:0"] == (0.33, 2.75)

    # Extra section + flagged contextual repair -> PASS; unflagged contextual edit -> NEEDS_REVIEW
    def fake_flagged(model_id, sys_p, usr_p, tool_cfg, **kw):
        return {
            "header_fields": {"patient_name": "Alex Rivera", "visit_date": "12/01/2026"},
            "sections": {
                "subjective": "Patient reports worsening neck pain for two weeks.",
                "treatment_plan": "Start gabapentin 300 mg nightly.",
            },
            "extra_sections": [{"heading": "Return Precautions", "content": "Seek urgent care for progressive weakness."}],
            "contextual_repairs": [
                {"original": "neck painting", "replacement": "neck pain", "span_reason": "low_conf_asr"}
            ],
            "ros_overrides": {},
            "ros_keep_defaults": False,
            "provenance": {"subjective": "DICTATED", "treatment_plan": "DICTATED"},
        }, {"input_tokens": 150, "output_tokens": 75, "latency_sec": 0.3, "estimated_cost_usd": 0.0005, "stop_reason": "tool_use"}

    monkeypatch.setattr(st_mod, "_invoke_bedrock", fake_flagged)
    transcript = (
        "Patient Name: Alex Rivera. Date: 12/01/2026. "
        "Subjective: Patient reports worsening neck painting for two weeks. "
        "Treatment/Plan: Start gabapentin 300 mg nightly. "
        "Return Precautions: Seek urgent care for progressive weakness."
    )
    flagged_spans = [{"text": "neck painting", "start_sec": 3.0, "end_sec": 4.2, "min_prob": 0.32}]
    doc_ok = structure_clinical_transcript(
        transcript,
        "connecticut_followup_tel",
        apply_template_defaults=False,
        use_bedrock=True,
        low_conf_spans=flagged_spans,
        asr_review_flags=[{"stage": "stage2", "original": "neck painting", "action": "flagged"}],
    )
    val_ok = validate_structured_document(doc_ok, transcript, low_conf_spans=flagged_spans)
    assert val_ok["status"] == "PASS", val_ok
    assert val_ok["issues"] == [], val_ok
    assert "progressive weakness" in render_txt(doc_ok, doctor_id="DC-22089")

    # Verify unresolved bedrock_fallback_used flag forces NEEDS_REVIEW with explicit issue (never empty issues)
    doc_flagged = copy.deepcopy(doc_ok)
    doc_flagged.flags.append({
        "stage": "structurer",
        "action": "flagged",
        "reason": "bedrock_fallback_used",
        "original": "schema validation fallback",
    })
    val_flagged = validate_structured_document(doc_flagged, transcript, low_conf_spans=flagged_spans)
    assert val_flagged["status"] == "NEEDS_REVIEW"
    assert any(i["code"] == "bedrock_fallback_used" for i in val_flagged["issues"]), val_flagged

    # Verify garbled spine level token (e.g., L4-F1) is flagged as NEEDS_REVIEW, while L4-S1 is clean
    doc_spine_bad = copy.deepcopy(doc_ok)
    doc_spine_bad.sections["subjective"] = "Bilateral lumbar pain radiating to L4-F1."
    val_spine_bad = validate_structured_document(doc_spine_bad, "Bilateral lumbar pain radiating to L4-F1.")
    assert val_spine_bad["status"] == "NEEDS_REVIEW"
    assert any(i["code"] == "malformed_spine_chain" and i["value"] == "L4-F1" for i in val_spine_bad["issues"]), val_spine_bad

    doc_spine_ok = copy.deepcopy(doc_ok)
    doc_spine_ok.sections["subjective"] = "Bilateral lumbar pain radiating to L4-S1."
    val_spine_ok = validate_structured_document(doc_spine_ok, "Bilateral lumbar pain radiating to L4-S1.")
    assert not any(i["code"] == "malformed_spine_chain" for i in val_spine_ok["issues"]), val_spine_ok

    # Now verify unflagged contextual repair (no upstream flags and no low_conf_spans) -> NEEDS_REVIEW!
    doc_unflagged = structure_clinical_transcript(
        transcript,
        "connecticut_followup_tel",
        apply_template_defaults=False,
        use_bedrock=True,
        low_conf_spans=[],
        asr_review_flags=[],
    )
    val_unflagged = validate_structured_document(doc_unflagged, transcript, low_conf_spans=[])
    assert val_unflagged["status"] == "NEEDS_REVIEW"
    assert any(i["code"] == "unflagged_contextual_edit" for i in val_unflagged["issues"])


def test_unseen_cardiology_note_fits_arbitrary_template_zero_overfit(tmp_path):
    # Generalization proof: completely unseen specialty, unseen clinician, unseen patient, arbitrary template layout
    tpl = docx.Document()
    tpl.add_paragraph("CARDIOLOGY FOLLOWUP CONSULT")
    tbl = tpl.add_table(rows=2, cols=4)
    tbl.cell(0, 0).text = "Patient Name:"
    tbl.cell(0, 2).text = "Record #:"
    tbl.cell(1, 0).text = "Date:"
    tbl.cell(1, 2).text = "Ejection Fraction:"
    tpl.add_paragraph("History of Present Illness:")
    tpl.add_paragraph("Medications:")
    tpl.add_paragraph("Treatment/Plan:")
    tpl.save(str(tmp_path / "Cardiology_Consult.docx"))

    transcript = (
        "Patient Name: Elena Rostova, Record # 881204, Date: 12/05/2026. "
        "Ejection Fraction: 55%. "
        "History of Present Illness: 62-year-old female here for atrial fibrillation followup with no chest pain or syncope. "
        "Medications: Apixaban 5 mg twice daily and metoprolol succinate 50 mg daily. "
        "Treatment/Plan: Continue current anticoagulation and repeat EKG in 6 months."
    )
    doc = structure_clinical_transcript(
        transcript,
        "cardiology_consult",
        use_bedrock=False,
        apply_template_defaults=False,
        templates_dir=tmp_path,
    )
    val = validate_structured_document(doc, transcript, templates_dir=tmp_path)
    assert val["status"] == "PASS", val
    assert val["sentence_coverage_pct"] == 100.0
    out_docx = docx.Document(io.BytesIO(render_docx_bytes(doc, doctor_id="DC-99999", templates_dir=tmp_path)))
    assert out_docx.tables[0].cell(0, 1).text == "Elena Rostova"
    assert out_docx.tables[0].cell(0, 3).text == "881204"
    assert "55%" in out_docx.tables[0].cell(1, 3).text
    body_txt = "\n".join(p.text for p in out_docx.paragraphs)
    assert "Apixaban 5 mg" in body_txt
    assert "Thomas F. Roush" not in body_txt
    assert "Jason M. Highsmith" not in body_txt


def test_invoke_bedrock_omits_or_retries_deprecated_temperature(monkeypatch):
    import sys
    import types
    import pipeline.structurer as st_mod

    seen_cfgs = []

    class FakeClient:
        def converse(self, **kwargs):
            seen_cfgs.append(dict(kwargs.get("inferenceConfig") or {}))
            if kwargs["modelId"] == "future.claude-next" and "temperature" in (kwargs.get("inferenceConfig") or {}):
                raise ValueError("ValidationException: `temperature` is deprecated for this model.")
            return {
                "output": {"message": {"content": [{"toolUse": {"input": {"header_fields": {}, "sections": {}, "ros_overrides": {}, "provenance": {}}}}]}},
                "usage": {"inputTokens": 100, "outputTokens": 50},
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

    # Claude Haiku 5.5 must omit temperature on first try
    _, u55 = st_mod._invoke_bedrock("us.anthropic.claude-haiku-5-5", "sys", "usr", {"tools": []})
    assert "temperature" not in seen_cfgs[0]
    assert u55["estimated_cost_usd"] > 0

    # Any future model rejecting temperature auto-retries cleanly without temperature
    st_mod._invoke_bedrock("future.claude-next", "sys", "usr", {"tools": []})
    assert "temperature" in seen_cfgs[1]
    assert "temperature" not in seen_cfgs[2]


def test_salutation_gender_contradiction_fixed_for_female_patient():
    from pipeline.structurer import _complete_salutation_value
    from pipeline.templates_registry import TemplateFieldSlot, TemplateSpec

    spec = TemplateSpec(
        template_id="synthetic_eval_letter",
        display_name="New Patient Evaluation",
        filename="synthetic_eval_letter.docx",
        title="New Patient Evaluation",
        kind="clinical_note",
        sections=["salutation", "subjective", "plan"],
        field_slots=[TemplateFieldSlot(key="salutation", label="Dear Mr.:")],
    )
    transcript = "46-year-old female evaluated today for neck and low back pain. She reports pain radiates down her left arm."
    # Already-populated wrong salutation
    assert _complete_salutation_value(spec, "Dear Mr. Gonzalez:", {"patient_name": "Sandra Gonzalez"}, transcript) == "Dear Ms. Gonzalez:"
    # Empty salutation using patient_name + gender cues
    assert _complete_salutation_value(spec, "", {"patient_name": "Sandra Gonzalez"}, transcript) == "Dear Ms. Gonzalez:"
    # Ambiguous transcript preserves template/surname extraction without crashing
    assert _complete_salutation_value(spec, "", {"patient_name": "Jordan De La Cruz"}, "Followup visit today.") == "Dear Mr. De La Cruz:"


def test_validator_flags_clinical_safety_anomalies_and_missing_diagnoses():
    from pipeline.structurer import StructuredDocument

    transcript = (
        "46-year-old female evaluated for neck pain. She denies headaches. "
        "Allergies: The patient has drug allergies. "
        "Strength is 1/2/5 throughout. "
        "MRI shows disc bulge at C3-C4-C4-C5-C6-C6-C7 and L4-5/4. "
        "Plan includes rectal steroid injections. "
        "Final Diagnoses: cervical disc displacement and lumbar radiculopathy."
    )
    doc = StructuredDocument(
        template_id="columna_new_patient",
        title="New Patient Evaluation",
        header={"patient_name": "Sandra Gonzalez"},
        sections={
            "salutation": "Dear Mr. Gonzalez:",
            "subjective": "46-year-old female evaluated for neck pain. She denies headaches.",
            "allergies": "The patient has drug allergies.",
            "physical_exam": "Strength is 1/2/5 throughout. MRI shows disc bulge at C3-C4-C4-C5-C6-C6-C7 and L4-5/4.",
            "plan": "Plan includes rectal steroid injections.",
            "diagnostic_assessment": [],
        },
        ros={},
        provenance={},
        ros_provenance={},
    )
    res = validate_structured_document(doc, transcript)
    assert res["status"] == "NEEDS_REVIEW"
    codes = {i["code"] for i in res["issues"]}
    assert "malformed_spine_chain" in codes
    assert "invalid_strength_fraction" in codes
    assert "allergy_negation_review" in codes
    assert "asr_artifact_review" in codes
    assert "missing_final_diagnoses" in codes
    assert "salutation_gender_conflict" in codes


def test_surgical_cost_letter_continuation_header_and_conditions():
    tx_cost = (
        "Patient Name: Alex Rivera. Record #: 554499. Date: 12/20/2026. "
        "Date of Birth: 04/12/1982. Date of Injury: 09/15/2025. "
        "To Whom It May Concern: The patient is under my care for lumbar disc disruption L4-L5 and cervical radiculopathy C5-C6. "
        "I recommend L4-L5 microdiscectomy with decompression. The estimated surgical cost is $75,000.\n\n"
        "Please contact our office for scheduling."
    )
    doc_s = structure_clinical_transcript(tx_cost, "connecticut_surgical_cost", use_bedrock=False, doctor_id="DC-22089")
    out_docx = docx.Document(io.BytesIO(render_docx_bytes(doc_s, doctor_id="DC-22089")))

    # Page-2+ running header auto-populated with dynamic Word PAGE field
    hdr_lines = [p.text for p in out_docx.sections[0].header.paragraphs if p.text.strip()]
    assert any("Patient Name:  Alex Rivera" in ln for ln in hdr_lines)
    assert any("Record #:  554499" in ln for ln in hdr_lines)
    assert any("Date:  12/20/2026" in ln for ln in hdr_lines)
    assert "PAGE" in out_docx.sections[0].header._element.xml

    # Conditions extracted cleanly & multi-paragraph recommendation preserved
    body_lines = [p.text for p in out_docx.paragraphs if p.text.strip()]
    assert any("lumbar disc disruption L4-L5" in ln for ln in body_lines)
    assert any("$75,000" in ln for ln in body_lines)
    assert any("Please contact our office for scheduling." == ln for ln in body_lines)


def test_bedrock_model_options_order_and_sonnet_nova_temperature(monkeypatch):
    import sys
    import types
    from fastapi.testclient import TestClient
    import app as web_app
    import pipeline.structurer as st_mod

    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "false")
    client = TestClient(web_app.app)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    models = r_h.json()["bedrock_models"]
    ids = [m["id"] for m in models]

    assert ids == ["us.anthropic.claude-sonnet-5-5"]
    assert st_mod.DEFAULT_BEDROCK_MODEL == "us.anthropic.claude-haiku-5-5"
    assert all(not mid.startswith("global.") for mid in ids)

    # Verify pricing entries exist for both new top models
    assert "us.anthropic.claude-sonnet-5-5" in st_mod.MODEL_PRICE_PER_1M
    assert "us.amazon.nova-pro-v1:0" in st_mod.MODEL_PRICE_PER_1M

    seen_cfgs = []

    class FakeClient:
        def converse(self, **kwargs):
            seen_cfgs.append((kwargs["modelId"], dict(kwargs.get("inferenceConfig") or {})))
            return {
                "output": {"message": {"content": [{"toolUse": {"input": {"sections": {}}}}]}},
                "usage": {"inputTokens": 100, "outputTokens": 50},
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

    _, u_sonnet = st_mod._invoke_bedrock("us.anthropic.claude-sonnet-5-5", "sys", "usr", {"tools": []})
    _, u_nova = st_mod._invoke_bedrock("us.amazon.nova-pro-v1:0", "sys", "usr", {"tools": []})

    assert "temperature" not in seen_cfgs[0][1]
    assert seen_cfgs[1][1].get("temperature") == 0.0
    assert u_sonnet["estimated_cost_usd"] > 0
    assert u_nova["estimated_cost_usd"] > 0


def test_filename_metadata_overrides_asr_header_without_mutating_transcript():
    from pipeline.normalize import parse_audio_filename_metadata

    fn = "DC-22380_ALEXIE-FONSECA_237450_F_42_07-31-1984_05-18-2026_11-16-2026_ONS001__2026-12-02T134653Z_.m4a"
    fn_meta = parse_audio_filename_metadata(fn)
    patient_meta = {k: v for k, v in fn_meta.items() if k != "doctor_id"}

    # Simulated noisy ASR transcript with misspelled name & wrong date
    noisy_tx = "Patient Name: Alexis Vonseka. Record #: 999999. Date: 01/01/2020. Chief Complaint: Neck pain."
    doc = structure_clinical_transcript(
        noisy_tx,
        "connecticut_followup_tel",
        patient_meta=patient_meta,
        use_bedrock=False,
        templates_dir=TEMPLATES_DIR,
    )
    assert doc.header["patient_name"] == "Alexie Fonseca"
    assert doc.header["record_number"] == "237450"
    assert doc.header["visit_date"] == "12/02/2026"
    assert doc.header["dob"] == "07/31/1984"
    assert doc.header["doi"] == "05/18/2026"
    rendered = render_txt(doc, doctor_id="DC-22380", templates_dir=TEMPLATES_DIR)
    assert "Alexie Fonseca" in rendered
    assert "237450" in rendered
    assert "12/02/2026" in rendered
    assert "07/31/1984" in rendered
    assert "05/18/2026" in rendered


def test_subheading_guidance_negative_boundaries_and_non_canonical_slots():
    import pipeline.structurer as st_mod
    from pipeline.templates_registry import TemplateFieldSlot, TemplateSpec

    spec = TemplateSpec(
        template_id="custom_ortho_eval",
        display_name="Custom Ortho Eval",
        title="CUSTOM ORTHO EVAL",
        filename="custom.docx",
        kind="soap",
        default_doctor_id="GENERAL",
        assessment_heading="Diagnostic Impression",
        header_fields={"patient_name": "Patient Name:", "visit_date": "Date:"},
        sections=[
            "chief_complaint", "hpi", "pmh", "psh", "medications",
            "physical_exam", "imaging", "diagnostic_assessment",
            "work_status", "future_medical_care", "causation",
            "impairment_rating", "follow_up", "treatment_plan",
        ],
        field_slots=[
            TemplateFieldSlot(key="medications", label="Medications:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="psh", label="Past Surgical History:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="physical_exam", label="Physical Exam:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="imaging", label="Imaging:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="work_status", label="Work Status:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="future_medical_care", label="Future Medical Care:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="causation", label="Causation:", slot_type="text", is_list=False, format_hint="State mechanism clearly."),
            TemplateFieldSlot(key="impairment_rating", label="Impairment Rating:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="follow_up", label="Follow-Up:", slot_type="text", is_list=False),
            TemplateFieldSlot(key="treatment_plan", label="Treatment/Plan:", slot_type="text", is_list=False),
        ],
        ros_defaults={},
    )
    tool_cfg = st_mod._build_tool_schema(spec)
    sec_props = tool_cfg["tools"][0]["toolSpec"]["inputSchema"]["json"]["properties"]["sections"]["properties"]

    assert "newly prescribed" in sec_props["medications"]["description"].lower()
    assert "future surgery" in sec_props["psh"]["description"].lower()
    assert "mri/x-ray/ct" in sec_props["physical_exam"]["description"].lower()
    assert "bedside exam" in sec_props["imaging"]["description"].lower()
    assert "light/modified duty" in sec_props["work_status"]["description"].lower()
    assert "dollar figures" in sec_props["future_medical_care"]["description"].lower()
    assert "never infer causation" in sec_props["causation"]["description"].lower()
    assert "state mechanism clearly." in sec_props["causation"]["description"].lower()
    assert "percentage" in sec_props["impairment_rating"]["description"].lower()
    tp_desc = sec_props["treatment_plan"]["description"]
    assert "Work Status/Restrictions" in tp_desc
    assert "Follow-Up" in tp_desc
    assert "Future Medical Care" in tp_desc

    sys_p, _ = st_mod._build_prompts(spec, "Subjective: neck pain.", [], False)
    assert "do not duplicate the same sentence across two slots" in sys_p.lower()


