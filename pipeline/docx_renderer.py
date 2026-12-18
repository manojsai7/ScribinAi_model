"""
pipeline/docx_renderer.py: Stage 7B template-faithful .docx & .txt generator.

Clones the scrubbed .docx template from templates/, preserves margins, letterhead, Page fields,
and bold section labels, populates body + page-2+ running headers, updates ROS overrides, inserts
Imaging dynamically before Diagnostic Assessment/Impression if dictated, formats Surgical Cost
Letters, and binds the selected doctor's signature block.
"""
from __future__ import annotations

import io
import re
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import docx
from docx.oxml import OxmlElement

from pipeline.structurer import StructuredDocument
from pipeline.templates_registry import (
    TEMPLATES_DIR,
    DoctorSignature,
    TemplateSpec,
    get_doctor_signature,
    get_template,
)


def _set_label_value_para(para, label: str, value: str, *, sep: str = "  ") -> None:
    """Write '<bold label><value>' cleanly while preserving paragraph font style."""
    if not para.runs:
        r_lbl = para.add_run(label)
        r_lbl.bold = True
        if value:
            r_val = para.add_run(f"{sep}{value}")
            r_val.bold = False
        return

    # Capture font settings from run 0
    f0 = para.runs[0].font
    font_name = f0.name
    font_size = f0.size

    para.runs[0].text = label
    para.runs[0].bold = True
    for r in para.runs[1:]:
        r.text = ""

    if value:
        if len(para.runs) > 1:
            r_val = para.runs[1]
            r_val.text = f"{sep}{value}"
            r_val.bold = False
        else:
            r_val = para.add_run(f"{sep}{value}")
            r_val.bold = False
            if font_name:
                r_val.font.name = font_name
            if font_size:
                r_val.font.size = font_size
    elif len(para.runs) > 1:
        para.runs[1].text = sep


def _insert_para_before(anchor_para, label: Optional[str], value: str, *, bold_label: bool = True):
    """Insert a new paragraph directly before anchor_para using XML element copy."""
    new_p = OxmlElement("w:p")
    # Preserve paragraph spacing properties if anchor has them
    pPr = anchor_para._p.pPr
    if pPr is not None:
        new_p.append(deepcopy(pPr))
    anchor_para._p.addprevious(new_p)
    wrapped = docx.text.paragraph.Paragraph(new_p, anchor_para._parent)
    if label:
        r_lbl = wrapped.add_run(label)
        r_lbl.bold = bold_label
        if value:
            r_val = wrapped.add_run(f"  {value}")
            r_val.bold = False
    elif value:
        wrapped.add_run(value)
    return wrapped


def _remove_para(para) -> None:
    el = para._p
    if el.getparent() is not None:
        el.getparent().remove(el)


def _populate_headers(doc: docx.Document, header: Dict[str, str]) -> None:
    """Populate body header fields AND page-2+ running headers while preserving letterhead & PAGE fields."""
    hdr_values = {
        "Patient Name:": header.get("patient_name", ""),
        "Record #:": header.get("record_number", ""),
        "Date:": header.get("visit_date", ""),
        "Date of Birth:": header.get("dob", ""),
        "Date of Injury:": header.get("doi", ""),
    }
    for sec in doc.sections:
        for hdr_obj in (sec.header, sec.even_page_header):
            for hp in hdr_obj.paragraphs:
                t = hp.text.strip()
                for lbl, val in hdr_values.items():
                    if t.startswith(lbl):
                        _set_label_value_para(hp, lbl, val)
                        break

    for bp in doc.paragraphs[:12]:
        t = bp.text.strip()
        for lbl, val in hdr_values.items():
            if t.startswith(lbl):
                _set_label_value_para(bp, lbl, val)
                break


def _update_signature_block(doc: docx.Document, sig: DoctorSignature) -> None:
    """Update doctor name, credential, initials, and proofread footer lines in-place."""
    for p in doc.paragraphs[-12:]:
        t = p.text.strip()
        if re.match(r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith)", t, re.I):
            p.text = sig.name_line
        elif re.match(r"^(?:Spine\s+Surgeon|Board\s+Certified\s+in\s+Neurological\s+Surgery)", t, re.I):
            p.text = sig.credential_line
        elif re.match(r"^(?:[A-Z]{2,5})?/pmt$", t, re.I):
            p.text = sig.dictation_initials
        elif re.match(r"^Dictated\s+but\s+not\s+proof\s*read\.?$", t, re.I):
            p.text = sig.proofread_line


def _render_clinical_note(doc: docx.Document, spec: TemplateSpec, structured: StructuredDocument) -> None:
    secs = structured.sections
    ros_map = structured.ros

    # Map paragraph prefixes in template to section keys
    label_targets: List[Tuple[re.Pattern[str], str, str]] = [
        (re.compile(r"^Chief\s+Complaint\s*:", re.I), "Chief Complaint:", "chief_complaint"),
        (re.compile(r"^History\s+of\s+Present\s+Illness\s*:", re.I), "History of Present Illness:", "hpi"),
        (re.compile(r"^Subjective\s*:", re.I), "Subjective:", "subjective"),
        (re.compile(r"^Family\s+History\s*:", re.I), "Family History:", "family_history"),
        (re.compile(r"^Social\s+History\s*:", re.I), "Social History:", "social_history"),
        (re.compile(r"^Past\s+Medical\s+History\s*:", re.I), "Past Medical History:", "pmh"),
        (re.compile(r"^Past\s+Surgical\s+History\s*:", re.I), "Past Surgical History:", "psh"),
        (re.compile(r"^Medications\s*:", re.I), "Medications:", "medications"),
        (re.compile(r"^Allergies\s*:", re.I), "Allergies:", "allergies"),
        (re.compile(r"^Physical\s+Examination\s*:", re.I), "Physical Examination:", "physical_exam"),
        (re.compile(r"^Treatment/Plan\s*:", re.I), "Treatment/Plan:", "treatment_plan"),
    ]

    ros_keys_lower = {k.lower(): k for k in spec.ros_defaults.keys()}
    assess_para = None
    ros_heading_para = None
    ros_to_remove: List[object] = []

    for p in list(doc.paragraphs):
        t = p.text.strip()
        if not t:
            continue

        # 1. ROS heading & subsystems
        if re.match(r"^Review\s+of\s+Systems\s*:", t, re.I):
            ros_heading_para = p
            continue

        matched_ros = False
        for kl, orig_k in ros_keys_lower.items():
            if t.lower().startswith(f"{kl}:"):
                matched_ros = True
                if orig_k in ros_map:
                    _set_label_value_para(p, f"{orig_k}:", ros_map[orig_k])
                else:
                    ros_to_remove.append(p)
                break
        if matched_ros:
            continue

        # 2. Diagnostic Assessment / Impression heading
        if re.match(r"^Diagnostic\s+(?:Assessment|Impression)\s*:", t, re.I):
            assess_para = p
            _set_label_value_para(p, f"{spec.assessment_heading}:", "")
            continue

        # 3. Standard single-paragraph sections
        for rx, lbl, sk in label_targets:
            if rx.match(t):
                val = str(secs.get(sk, "") or "").strip()
                if sk == "physical_exam" and not val and structured.provenance.get(sk) == "NOT_DICTATED":
                    _set_label_value_para(p, lbl, "")
                else:
                    _set_label_value_para(p, lbl, val)
                break

    for rp in ros_to_remove:
        _remove_para(rp)
    if ros_heading_para is not None and not ros_map:
        _remove_para(ros_heading_para)

    # Insert Imaging dynamically right before Diagnostic Assessment/Impression if dictated
    imaging_txt = str(secs.get("imaging", "") or "").strip()
    if imaging_txt and assess_para is not None:
        _insert_para_before(assess_para, "Imaging:", imaging_txt, bold_label=True)

    # Populate Diagnostic Assessment / Impression lines right after the heading
    diag_items: List[str] = secs.get("diagnostic_assessment") or []
    if assess_para is not None and diag_items:
        # Find next non-empty paragraph after assess_para (typically Treatment/Plan:) as insertion anchor
        paras = list(doc.paragraphs)
        idx = next((i for i, pp in enumerate(paras) if pp._p is assess_para._p), None)
        anchor = None
        if idx is not None:
            for cand in paras[idx + 1:]:
                if cand.text.strip():
                    anchor = cand
                    break
        if anchor is not None:
            for item in diag_items:
                _insert_para_before(anchor, None, item, bold_label=False)


def _render_cost_letter(doc: docx.Document, structured: StructuredDocument) -> None:
    secs = structured.sections
    salutation = str(secs.get("salutation") or "To Whom It May Concern:").strip()
    intro = str(secs.get("intro_line") or "The above-referenced patient is under my care for the following condition:").strip()
    conditions: List[str] = secs.get("conditions") or []
    rec = str(secs.get("recommendation_and_cost") or "").strip()
    closing = str(secs.get("closing_line") or "If you have any other questions, please feel free to contact my office.").strip()

    paras = list(doc.paragraphs)
    sal_para = next((p for p in paras if p.text.strip().lower().startswith("to whom")), None)
    sig_anchor = next((p for p in paras if re.match(r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith)", p.text.strip(), re.I)), None)

    if sal_para is not None:
        sal_para.text = salutation
    anchor = sig_anchor or (paras[-1] if paras else None)
    if anchor is not None:
        if intro:
            _insert_para_before(anchor, None, intro, bold_label=False)
        for cond in conditions:
            _insert_para_before(anchor, None, cond, bold_label=False)
        if rec:
            _insert_para_before(anchor, None, rec, bold_label=False)
        if closing:
            _insert_para_before(anchor, None, closing, bold_label=False)


def render_txt(structured: StructuredDocument, doctor_id: str) -> str:
    """Render clean plain-text representation matching the generated .docx."""
    spec = get_template(structured.template_id)
    sig = get_doctor_signature(doctor_id, structured.template_id)
    h = structured.header
    lines = [
        spec.title,
        f"Patient Name:  {h.get('patient_name', '')}".rstrip(),
        f"Record #:  {h.get('record_number', '')}".rstrip(),
        f"Date:  {h.get('visit_date', '')}".rstrip(),
        f"Date of Birth:  {h.get('dob', '')}".rstrip(),
        f"Date of Injury:  {h.get('doi', '')}".rstrip(),
    ]
    secs = structured.sections
    if spec.kind == "cost_letter":
        lines.append(str(secs.get("salutation", "To Whom It May Concern:")))
        lines.append(str(secs.get("intro_line", "")))
        lines.extend(secs.get("conditions") or [])
        if secs.get("recommendation_and_cost"):
            lines.append(str(secs["recommendation_and_cost"]))
        if secs.get("closing_line"):
            lines.append(str(secs["closing_line"]))
    else:
        label_map = {
            "chief_complaint": "Chief Complaint",
            "hpi": "History of Present Illness",
            "subjective": "Subjective",
            "family_history": "Family History",
            "social_history": "Social History",
            "pmh": "Past Medical History",
            "psh": "Past Surgical History",
            "medications": "Medications",
            "allergies": "Allergies",
            "physical_exam": "Physical Examination",
            "imaging": "Imaging",
            "treatment_plan": "Treatment/Plan",
        }
        for sk in spec.sections:
            if sk == "ros":
                if structured.ros:
                    lines.append("Review of Systems:")
                    for rk, rv in structured.ros.items():
                        lines.append(f"{rk}:  {rv}")
            elif sk == "diagnostic_assessment":
                items = secs.get("diagnostic_assessment") or []
                lines.append(f"{spec.assessment_heading}:")
                lines.extend(items)
            else:
                val = str(secs.get(sk, "") or "").strip()
                if sk == "imaging" and not val:
                    continue
                lbl = label_map.get(sk, sk.replace("_", " ").title())
                lines.append(f"{lbl}:  {val}".rstrip())

    lines.append(sig.name_line)
    if sig.credential_line:
        lines.append(sig.credential_line)
    lines.append(sig.dictation_initials)
    lines.append(sig.proofread_line)
    return "\n".join(ln for ln in lines if ln is not None) + "\n"


def render_docx_bytes(
    structured: StructuredDocument,
    *,
    doctor_id: str = "DC-22089",
    templates_dir: Path = TEMPLATES_DIR,
) -> bytes:
    """Render StructuredDocument into a template-faithful .docx byte buffer."""
    spec = get_template(structured.template_id)
    tpl_path = spec.path(templates_dir)
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Template .docx not found at {tpl_path}")

    doc = docx.Document(str(tpl_path))
    _populate_headers(doc, structured.header)
    if spec.kind == "cost_letter":
        _render_cost_letter(doc, structured)
    else:
        _render_clinical_note(doc, spec, structured)

    sig = get_doctor_signature(doctor_id, structured.template_id)
    _update_signature_block(doc, sig)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
