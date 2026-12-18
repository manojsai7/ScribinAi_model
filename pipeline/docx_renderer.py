"""
pipeline/docx_renderer.py: Stage 7B universal template-faithful .docx & .txt generator.

Clones ANY .docx template from templates/ (both curated clinic forms and newly uploaded/custom
clinic templates), preserves margins, letterhead, Page fields, fonts, and bold section labels,
safely unwraps Word <w:smartTag> date traps, populates body paragraphs + Word table column fields
+ page-2+ running headers, updates ROS overrides, inserts Imaging dynamically before Diagnostic
Assessment/Impression if dictated, formats Surgical Cost Letters, and binds doctor signatures.
"""
from __future__ import annotations

import io
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
from docx.oxml import OxmlElement

from pipeline.structurer import StructuredDocument
from pipeline.templates_registry import (
    TEMPLATES_DIR,
    DoctorSignature,
    TemplateFieldSlot,
    TemplateSpec,
    canonical_header_key,
    canonical_section_key,
    cell_full_text,
    get_doctor_signature,
    get_template,
    para_full_text,
)


def _strip_inline_xml_wrappers(para) -> None:
    """Remove <w:smartTag> / <w:customXml> child wrappers from a paragraph before rewriting text."""
    p_el = para._p
    for child in list(p_el):
        if child.tag.endswith("}smartTag") or child.tag.endswith("}customXml"):
            p_el.remove(child)


def _capture_first_font(para) -> Tuple[Optional[str], Optional[object]]:
    if para.runs:
        f0 = para.runs[0].font
        return f0.name, f0.size
    return None, None


def _set_label_value_para(para, label: str, value: str, *, sep: str = "  ") -> None:
    """Write '<bold label><sep><value>' cleanly while stripping stale smartTags and preserving style."""
    font_name, font_size = _capture_first_font(para)
    _strip_inline_xml_wrappers(para)

    if not para.runs:
        r_lbl = para.add_run(label)
        r_lbl.bold = True
        if font_name:
            r_lbl.font.name = font_name
        if font_size:
            r_lbl.font.size = font_size
        if value:
            r_val = para.add_run(f"{sep}{value}")
            r_val.bold = False
            if font_name:
                r_val.font.name = font_name
            if font_size:
                r_val.font.size = font_size
        return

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


def _set_plain_para_text(para, value: str) -> None:
    """Replace paragraph text cleanly while preserving run-0 font metadata."""
    font_name, font_size = _capture_first_font(para)
    _strip_inline_xml_wrappers(para)
    if not para.runs:
        r = para.add_run(value)
        if font_name:
            r.font.name = font_name
        if font_size:
            r.font.size = font_size
        return
    para.runs[0].text = value
    for r in para.runs[1:]:
        r.text = ""


def _set_cell_value(cell, label: str, value: str, *, is_list: bool = False, items: Optional[List[str]] = None) -> None:
    """Populate a Word table cell cleanly (inline 'Label:  value' OR value-only adjacent column)."""
    cur = cell_full_text(cell).strip()
    lbl_clean = label.rstrip(":").strip()
    has_inline_label = bool(re.match(rf"^{re.escape(lbl_clean)}\s*:", cur, re.IGNORECASE))

    first_p = cell.paragraphs[0]
    for extra_p in list(cell.paragraphs[1:]):
        _remove_para(extra_p)

    if is_list and items:
        if has_inline_label:
            _set_label_value_para(first_p, f"{lbl_clean}:", "")
            for it in items:
                np = cell.add_paragraph(it)
                if np.runs:
                    np.runs[0].bold = False
        else:
            _set_plain_para_text(first_p, items[0])
            for it in items[1:]:
                np = cell.add_paragraph(it)
                if np.runs:
                    np.runs[0].bold = False
        return

    if has_inline_label:
        _set_label_value_para(first_p, f"{lbl_clean}:", value)
    else:
        _set_plain_para_text(first_p, value)


def _insert_para_before(anchor_para, label: Optional[str], value: str, *, bold_label: bool = True):
    """Insert a new paragraph directly before anchor_para using XML element copy."""
    new_p = OxmlElement("w:p")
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


def _insert_para_after(anchor_para, label: Optional[str], value: str, *, bold_label: bool = True):
    """Insert a new paragraph directly after anchor_para using XML element copy."""
    new_p = OxmlElement("w:p")
    pPr = anchor_para._p.pPr
    if pPr is not None:
        new_p.append(deepcopy(pPr))
    anchor_para._p.addnext(new_p)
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


def _mark_page_fields_dirty(doc: docx.Document) -> None:
    """Mark XML PAGE fields dirty and enable w:updateFields so Word recalculates stale cached page numbers."""
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    dirty_attr = f"{{{w_ns}}}dirty"
    fld_type_attr = f"{{{w_ns}}}fldCharType"
    for sec in doc.sections:
        for hdr_ftr in (
            sec.first_page_header, sec.header, sec.even_page_header,
            sec.first_page_footer, sec.footer, sec.even_page_footer,
        ):
            for el in hdr_ftr._element.iter():
                if el.tag == f"{{{w_ns}}}fldChar" and el.get(fld_type_attr) == "begin":
                    el.set(dirty_attr, "true")

    settings_el = doc.settings.element
    upd = next((c for c in settings_el if c.tag == f"{{{w_ns}}}updateFields"), None)
    if upd is None:
        upd = OxmlElement("w:updateFields")
        settings_el.append(upd)
    upd.set(f"{{{w_ns}}}val", "true")


def _remove_para(para) -> None:
    el = para._p
    if el.getparent() is not None:
        el.getparent().remove(el)


def _build_header_label_map(spec: TemplateSpec, header: Dict[str, str]) -> Dict[str, str]:
    """Map canonical & raw header labels ('Patient Name:', 'MRN:', 'Claim #:', ...) -> value."""
    out: Dict[str, str] = {}
    defaults = {
        "patient_name": "Patient Name:",
        "record_number": "Record #:",
        "visit_date": "Date:",
        "dob": "Date of Birth:",
        "doi": "Date of Injury:",
    }
    combined_fields = {**defaults, **(spec.header_fields or {})}
    for key, lbl in combined_fields.items():
        val = str(header.get(key, "") or "").strip()
        out[lbl] = val
    for k, v in header.items():
        if k not in combined_fields:
            lbl = k.replace("_", " ").title() + ":"
            out[lbl] = str(v or "").strip()
    return out


def _replace_placeholders_in_para(para, mapping: Dict[str, str]) -> bool:
    txt = para_full_text(para)
    if "{{" not in txt and "[[" not in txt:
        return False
    changed = False

    def _sub(m: re.Match[str]) -> str:
        nonlocal changed
        raw_name = (m.group(1) or m.group(2) or "").strip()
        hk = canonical_header_key(raw_name)
        sk = canonical_section_key(raw_name)
        if hk in mapping:
            changed = True
            return mapping[hk]
        if sk in mapping:
            changed = True
            return mapping[sk]
        return m.group(0)

    new_txt = re.sub(r"\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\]", _sub, txt)
    if changed:
        _set_plain_para_text(para, new_txt)
    return changed


def _match_header_label(txt: str, label_map: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """Match 'Label:' prefix cleanly without confusing 'Physician Name:' with patient 'Name:'."""
    m = re.match(r"^([A-Za-z0-9 #/]+?:)\s*(.*)$", txt.strip())
    if not m:
        return None
    raw_lbl = m.group(1).strip()
    if re.match(r"^(?:physician|doctor|provider)\s+name\s*:$", raw_lbl, re.IGNORECASE):
        return None
    for lbl, val in label_map.items():
        if raw_lbl.lower() == lbl.lower() or canonical_header_key(raw_lbl) == canonical_header_key(lbl):
            return raw_lbl, val
    return None


def _populate_headers(doc: docx.Document, spec: TemplateSpec, header: Dict[str, str]) -> None:
    """Populate ALL header/end-of-doc metadata fields, table cells, headers, and footers."""
    label_map = _build_header_label_map(spec, header)
    header_vals_by_key = {k: str(v or "").strip() for k, v in header.items()}

    def _process_para(p) -> None:
        t = para_full_text(p).strip()
        if not t:
            return
        _replace_placeholders_in_para(p, header_vals_by_key)
        t = para_full_text(p).strip()
        hit = _match_header_label(t, label_map)
        if hit is not None:
            raw_lbl, val = hit
            # Never erase pre-filled label only if it matches a header token cleanly
            _set_label_value_para(p, raw_lbl, val)

    for sec in doc.sections:
        for hf_obj in (
            sec.first_page_header, sec.header, sec.even_page_header,
            sec.first_page_footer, sec.footer, sec.even_page_footer,
        ):
            for hp in hf_obj.paragraphs:
                _process_para(hp)
            for tbl in hf_obj.tables:
                for row in tbl.rows:
                    for cell in row.cells:
                        for cp in cell.paragraphs:
                            _process_para(cp)

    for bp in doc.paragraphs:
        _process_para(bp)

    for tbl in doc.tables:
        for row in tbl.rows:
            seen_tc = set()
            cells = []
            for cell in row.cells:
                if id(cell._tc) not in seen_tc:
                    seen_tc.add(id(cell._tc))
                    cells.append(cell)
            for j, cell in enumerate(cells):
                for cp in cell.paragraphs:
                    _replace_placeholders_in_para(cp, header_vals_by_key)
                ct = cell_full_text(cell).strip()
                hit = _match_header_label(ct, label_map)
                if hit is not None:
                    raw_lbl, val = hit
                    if j + 1 < len(cells):
                        nxt_txt = cell_full_text(cells[j + 1]).strip()
                        if not nxt_txt or re.fullmatch(r"[_\-\s./]+", nxt_txt) or "{{" in nxt_txt or "[[" in nxt_txt:
                            _set_cell_value(cells[j + 1], raw_lbl, val)
                            continue
                    _set_cell_value(cell, raw_lbl, val)


def _update_signature_block(doc: docx.Document, sig: DoctorSignature) -> None:
    """Update doctor name, credentials, initials, proofread & generic signature placeholders across all non-empty tail paragraphs, tables & footers."""
    sig_placeholders = {
        "doctor_name": sig.name_line,
        "provider": sig.name_line,
        "physician": sig.name_line,
        "credentials": sig.credential_line,
        "dictation_initials": sig.dictation_initials,
        "proofread_line": sig.proofread_line,
    }
    label_provider_re = re.compile(
        r"^(Dictated\s+by|Physician(?:\s+Name)?|Provider|Attending(?:\s+Physician)?|Electronically\s+signed\s+by)\s*:",
        re.IGNORECASE,
    )
    known_doc_name_re = re.compile(
        r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Attending\s+Physician\b|.+,\s*(?:M\.?D\.?|D\.?O\.?|PA-C|NP)\b)",
        re.IGNORECASE,
    )

    def _apply_sig_para(p) -> None:
        t = para_full_text(p).strip()
        if not t:
            return
        _replace_placeholders_in_para(p, sig_placeholders)
        t = para_full_text(p).strip()
        lm = label_provider_re.match(t)
        if lm and sig.name_line:
            _set_label_value_para(p, f"{lm.group(1)}:", sig.name_line)
        elif known_doc_name_re.match(t) and sig.name_line:
            _set_plain_para_text(p, sig.name_line)
        elif re.match(r"^(?:Spine\s+Surgeon|Board\s+Certified\s+in\s+Neurological\s+Surgery)$", t, re.I) and sig.credential_line:
            _set_plain_para_text(p, sig.credential_line)
        elif re.match(r"^(?:[A-Z]{2,5})?/pmt$", t, re.I) and sig.dictation_initials:
            _set_plain_para_text(p, sig.dictation_initials)
        elif re.match(r"^Dictated\s+but\s+not\s+proof\s*read\.?$", t, re.I) and sig.proofread_line:
            _set_plain_para_text(p, sig.proofread_line)

    non_empty_tail = [p for p in doc.paragraphs if para_full_text(p).strip()][-15:]
    for p in non_empty_tail:
        _apply_sig_para(p)
    for tbl in doc.tables[-2:]:
        for row in tbl.rows:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    _apply_sig_para(cp)
    for sec in doc.sections:
        for ftr in (sec.first_page_footer, sec.footer, sec.even_page_footer):
            for fp in ftr.paragraphs:
                _apply_sig_para(fp)


def _render_clinical_note(doc: docx.Document, spec: TemplateSpec, structured: StructuredDocument) -> None:
    secs = structured.sections
    ros_map = structured.ros
    slots = list(spec.field_slots)
    slot_by_key = {s.key: s for s in slots}

    flat_sec_map: Dict[str, str] = {}
    for sk, sv in secs.items():
        if isinstance(sv, list):
            flat_sec_map[sk] = "\n".join(str(x) for x in sv if str(x).strip())
        else:
            flat_sec_map[sk] = str(sv or "").strip()

    # Build dynamic label regex -> (display_label, section_key, slot) across ALL template slots
    built_targets: List[Tuple[re.Pattern[str], str, str, Optional[TemplateFieldSlot]]] = [
        (re.compile(r"^Chief\s+Complaint\s*:", re.I), "Chief Complaint:", "chief_complaint", slot_by_key.get("chief_complaint")),
        (re.compile(r"^(?:History\s+of\s+Present\s+Illness|HPI|Hx)\s*:", re.I), "History of Present Illness:", "hpi", slot_by_key.get("hpi")),
        (re.compile(r"^Subjective\s*:", re.I), "Subjective:", "subjective", slot_by_key.get("subjective")),
        (re.compile(r"^Family\s+History\s*:", re.I), "Family History:", "family_history", slot_by_key.get("family_history")),
        (re.compile(r"^Social\s+History\s*:", re.I), "Social History:", "social_history", slot_by_key.get("social_history")),
        (re.compile(r"^Past\s+Medical\s+History\s*:", re.I), "Past Medical History:", "pmh", slot_by_key.get("pmh")),
        (re.compile(r"^Past\s+Surgical\s+History\s*:", re.I), "Past Surgical History:", "psh", slot_by_key.get("psh")),
        (re.compile(r"^Medications?\s*:", re.I), "Medications:", "medications", slot_by_key.get("medications")),
        (re.compile(r"^Allergies\s*:", re.I), "Allergies:", "allergies", slot_by_key.get("allergies")),
        (re.compile(r"^Physical\s+Examinations?\s*:", re.I), "Physical Examination:", "physical_exam", slot_by_key.get("physical_exam")),
        (re.compile(r"^(?:Imaging|Radiology(?:\s+Data|\s+Review)?)\s*:", re.I), "Imaging:", "imaging", slot_by_key.get("imaging")),
        (re.compile(r"^Treatment\s*/?\s*Plan\s*:", re.I), "Treatment/Plan:", "treatment_plan", slot_by_key.get("treatment_plan")),
    ]
    # Also match dynamic slot exact label (e.g., "HPI:", "CC:", "OV:", "Imp:") using template's exact heading!
    for sl in slots:
        if sl.key == "diagnostic_assessment":
            continue
        lbl_core = sl.label.rstrip(":").strip()
        if not lbl_core:
            continue
        built_targets = [
            (
                re.compile(rf"^{re.escape(lbl_core)}\s*:\s*", re.I),
                f"{lbl_core}:",
                sl.key,
                sl,
            )
            if (bt[2] == sl.key and not bt[0].match(f"{lbl_core}:"))
            else bt
            for bt in built_targets
        ]
        if not any(bt[2] == sl.key for bt in built_targets):
            built_targets.append((
                re.compile(rf"^{re.escape(lbl_core)}\s*:?$", re.I),
                f"{lbl_core}:",
                sl.key,
                sl,
            ))
            built_targets.append((
                re.compile(rf"^{re.escape(lbl_core)}\s*:\s*", re.I),
                f"{lbl_core}:",
                sl.key,
                sl,
            ))

    ros_keys_lower = {k.lower(): k for k in spec.ros_defaults.keys()}
    assess_para = None
    plan_para = None
    sig_start_para = None
    ros_heading_para = None
    ros_to_remove: List[object] = []
    rendered_keys = set()
    rendered_imaging_in_slot = False
    rendered_assess_in_table = False

    # 1. Populate Word Table column/cell slots dynamically
    for sl in slots:
        if sl.slot_type == "table_cell" and sl.table_index is not None and sl.row_index is not None and sl.col_index is not None:
            if sl.table_index < len(doc.tables):
                tbl = doc.tables[sl.table_index]
                if sl.row_index < len(tbl.rows) and sl.col_index < len(tbl.rows[sl.row_index].cells):
                    cell = tbl.rows[sl.row_index].cells[sl.col_index]
                    rendered_keys.add(sl.key)
                    if sl.is_list:
                        items = secs.get(sl.key) or []
                        if not isinstance(items, list):
                            items = [ln.strip() for ln in str(items).splitlines() if ln.strip()]
                        _set_cell_value(cell, sl.label, "", is_list=True, items=items)
                        if sl.key == "diagnostic_assessment":
                            rendered_assess_in_table = True
                    else:
                        val = flat_sec_map.get(sl.key, "")
                        _set_cell_value(cell, sl.label, val)
                        if sl.key == "imaging" and val:
                            rendered_imaging_in_slot = True

    # Also update {{placeholder}} markers inside any table cell
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    if _replace_placeholders_in_para(cp, flat_sec_map):
                        for pm_k in flat_sec_map:
                            rendered_keys.add(pm_k)

    # 2. Populate Paragraphs in body
    for p in list(doc.paragraphs):
        if _replace_placeholders_in_para(p, flat_sec_map):
            for pm_k in flat_sec_map:
                rendered_keys.add(pm_k)
        t = para_full_text(p).strip()
        if not t:
            continue

        if sig_start_para is None and re.match(
            r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Dictated\s+by|Physician|Provider|[A-Z]{2,5}/pmt|Dictated\s+but)",
            t,
            re.I,
        ):
            sig_start_para = p

        # ROS heading & subsystems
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

        # Diagnostic Assessment / Impression heading
        if re.match(r"^Diagnostic\s+(?:Assessment|Impression)\s*:?$", t, re.I) or re.match(r"^Diagnostic\s+(?:Assessment|Impression)\s*:", t, re.I):
            assess_para = p
            rendered_keys.add("diagnostic_assessment")
            _set_label_value_para(p, f"{spec.assessment_heading}:", "")
            continue

        # Standard or dynamically discovered section paragraphs
        for rx, lbl, sk, sl in built_targets:
            if rx.match(t):
                rendered_keys.add(sk)
                if sk == "treatment_plan":
                    plan_para = p
                if sl is not None and sl.is_list:
                    items = secs.get(sk) or []
                    if not isinstance(items, list):
                        items = [ln.strip() for ln in str(items).splitlines() if ln.strip()]
                    _set_label_value_para(p, lbl, "  ".join(items))
                else:
                    val = flat_sec_map.get(sk, "")
                    keep_prefilled = getattr(structured, "apply_template_defaults", True)
                    if sk == "physical_exam" and not val and structured.provenance.get(sk) == "NOT_DICTATED":
                        if not keep_prefilled:
                            _set_label_value_para(p, lbl, "")
                    else:
                        _set_label_value_para(p, lbl, val)
                    if sk == "imaging":
                        rendered_imaging_in_slot = True
                break

    for rp in ros_to_remove:
        _remove_para(rp)
    if ros_heading_para is not None and not ros_map:
        _remove_para(ros_heading_para)

    fallback_anchor = assess_para or plan_para or sig_start_para

    # Render any dictated clinical sections / extra_sections missing a pre-existing template heading cleanly
    label_pretty = {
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
        "treatment_plan": "Treatment/Plan",
    }
    for sk, val in flat_sec_map.items():
        if sk in rendered_keys or sk in ("imaging", "diagnostic_assessment", "extra_sections") or not val:
            continue
        pretty = label_pretty.get(sk, sk.replace("_", " ").title())
        if fallback_anchor is not None:
            _insert_para_before(fallback_anchor, f"{pretty}:", val, bold_label=True)
        else:
            p_new = doc.add_paragraph()
            _set_label_value_para(p_new, f"{pretty}:", val)

    for extra_item in (secs.get("extra_sections") or []):
        if isinstance(extra_item, dict):
            h_lbl = str(extra_item.get("heading") or "").strip().rstrip(":")
            h_val = str(extra_item.get("content") or "").strip()
            if h_lbl and h_val:
                if fallback_anchor is not None:
                    _insert_para_before(fallback_anchor, f"{h_lbl}:", h_val, bold_label=True)
                else:
                    p_new = doc.add_paragraph()
                    _set_label_value_para(p_new, f"{h_lbl}:", h_val)

    # Insert Imaging dynamically before Diagnostic Assessment/Impression (or Plan/Signature) if not in fixed slot
    imaging_txt = flat_sec_map.get("imaging", "")
    if imaging_txt and not rendered_imaging_in_slot:
        if fallback_anchor is not None:
            _insert_para_before(fallback_anchor, "Imaging:", imaging_txt, bold_label=True)
        else:
            p_new = doc.add_paragraph()
            _set_label_value_para(p_new, "Imaging:", imaging_txt)

    # Populate Diagnostic Assessment / Impression lines right after the heading (append if at document end)
    diag_items: List[str] = secs.get("diagnostic_assessment") or []
    if assess_para is not None and diag_items and not rendered_assess_in_table:
        paras = list(doc.paragraphs)
        idx = next((i for i, pp in enumerate(paras) if pp._p is assess_para._p), None)
        anchor = None
        if idx is not None:
            for cand in paras[idx + 1:]:
                if para_full_text(cand).strip():
                    anchor = cand
                    break
        if anchor is not None:
            for item in diag_items:
                _insert_para_before(anchor, None, item, bold_label=False)
        else:
            prev_p = assess_para
            for item in diag_items:
                prev_p = _insert_para_after(prev_p, None, item, bold_label=False)


def _render_cost_letter(doc: docx.Document, structured: StructuredDocument) -> None:
    secs = structured.sections
    salutation = str(secs.get("salutation") or "To Whom It May Concern:").strip()
    intro = str(secs.get("intro_line") or "The above-referenced patient is under my care for the following condition:").strip()
    conditions: List[str] = secs.get("conditions") or []
    rec = str(secs.get("recommendation_and_cost") or "").strip()
    closing = str(secs.get("closing_line") or "If you have any other questions, please feel free to contact my office.").strip()

    paras = list(doc.paragraphs)
    sal_para = next((p for p in paras if para_full_text(p).strip().lower().startswith("to whom")), None)
    sig_anchor = next((p for p in paras if re.match(r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith)", para_full_text(p).strip(), re.I)), None)

    if sal_para is not None:
        _set_plain_para_text(sal_para, salutation)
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


def render_txt(
    structured: StructuredDocument,
    doctor_id: str,
    *,
    templates_dir: Path = TEMPLATES_DIR,
) -> str:
    """Render clean plain-text representation matching ANY curated or dynamic template."""
    dict_prov = structured.header.get("dictating_provider") or ""
    spec = get_template(structured.template_id, templates_dir=templates_dir)
    sig = get_doctor_signature(doctor_id, structured.template_id, templates_dir=templates_dir, dictating_provider=dict_prov)
    h = structured.header
    lines = [spec.title]

    hdr_defaults = spec.header_fields or {
        "patient_name": "Patient Name:",
        "record_number": "Record #:",
        "visit_date": "Date:",
        "dob": "Date of Birth:",
        "doi": "Date of Injury:",
    }
    for hk, h_lbl in hdr_defaults.items():
        lbl_clean = h_lbl.rstrip(":").strip()
        lines.append(f"{lbl_clean}:  {h.get(hk, '')}".rstrip())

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
        default_labels = {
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
        slot_labels = {s.key: s.label.rstrip(":").strip() for s in spec.field_slots}
        slot_objs = spec.slot_map()
        for sk in spec.sections:
            if sk == "ros":
                if structured.ros:
                    lines.append("Review of Systems:")
                    for rk, rv in structured.ros.items():
                        lines.append(f"{rk}:  {rv}")
            elif sk == "diagnostic_assessment":
                items = secs.get("diagnostic_assessment") or []
                lines.append(f"{spec.assessment_heading}:")
                lines.extend(items if isinstance(items, list) else [str(items)])
            else:
                sl = slot_objs.get(sk)
                lbl = default_labels.get(sk) or slot_labels.get(sk) or sk.replace("_", " ").title()
                raw_val = secs.get(sk)
                if sl and sl.is_list and isinstance(raw_val, list):
                    lines.append(f"{lbl}:")
                    lines.extend(str(x) for x in raw_val if str(x).strip())
                else:
                    val = str(raw_val or "").strip()
                    if sk == "imaging" and not val:
                        continue
                    lines.append(f"{lbl}:  {val}".rstrip())

        for extra_item in (secs.get("extra_sections") or []):
            if isinstance(extra_item, dict):
                h_lbl = str(extra_item.get("heading") or "").strip().rstrip(":")
                h_val = str(extra_item.get("content") or "").strip()
                if h_lbl and h_val:
                    lines.append(f"{h_lbl}:  {h_val}")

    if sig.name_line:
        lines.append(sig.name_line)
    if sig.credential_line:
        lines.append(sig.credential_line)
    if sig.dictation_initials:
        lines.append(sig.dictation_initials)
    if sig.proofread_line:
        lines.append(sig.proofread_line)
    return "\n".join(ln for ln in lines if ln is not None) + "\n"


def render_docx_bytes(
    structured: StructuredDocument,
    *,
    doctor_id: str = "DC-22089",
    templates_dir: Path = TEMPLATES_DIR,
) -> bytes:
    """Render StructuredDocument into a template-faithful .docx byte buffer."""
    spec = get_template(structured.template_id, templates_dir=templates_dir)
    tpl_path = spec.path(templates_dir)
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Template .docx not found at {tpl_path}")

    dict_prov = structured.header.get("dictating_provider") or ""
    doc = docx.Document(str(tpl_path))
    _mark_page_fields_dirty(doc)
    _populate_headers(doc, spec, structured.header)
    if spec.kind == "cost_letter":
        _render_cost_letter(doc, structured)
    else:
        _render_clinical_note(doc, spec, structured)

    sig = get_doctor_signature(doctor_id, structured.template_id, templates_dir=templates_dir, dictating_provider=dict_prov)
    _update_signature_block(doc, sig)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
