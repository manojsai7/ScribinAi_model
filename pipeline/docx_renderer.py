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
from typing import Any, Dict, List, Optional, Set, Tuple

import docx
from docx.oxml import OxmlElement

from pipeline.structurer import StructuredDocument
from pipeline.templates_registry import (
    DOCTOR_SIGNATURES,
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
    parse_placeholder_tag,
)


_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_PAGE_FIELD_INSTR_RE = re.compile(r"\b(?:PAGE|NUMPAGES)\b", re.IGNORECASE)
_SALUTATION_PARA_RE = re.compile(
    r"^(Dear\s+(?:Mr\.?|Ms\.?|Mrs\.?|Mx\.?|Dr\.?|Sir/Madam|Patient|Mr\./Ms\.)[^:]*[:.]?|To\s+Whom\s+(?:It|This)\s+May\s+Concern\s*:?)$",
    re.IGNORECASE,
)


def _is_page_fld_simple(el) -> bool:
    if not el.tag.endswith("}fldSimple"):
        return False
    instr = el.get(f"{{{_W_NS}}}instr") or el.get("instr") or ""
    return bool(_PAGE_FIELD_INSTR_RE.search(instr))


def _strip_inline_xml_wrappers(para) -> None:
    """Remove <w:smartTag>/<w:customXml>/<w:sdt>/<w:ins>/non-page <w:fldSimple> wrappers before rewriting text."""
    p_el = para._p
    for child in list(p_el):
        tag = child.tag
        if (
            tag.endswith("}smartTag")
            or tag.endswith("}customXml")
            or tag.endswith("}sdt")
            or tag.endswith("}ins")
        ):
            p_el.remove(child)
        elif tag.endswith("}fldSimple") and not _is_page_fld_simple(child):
            p_el.remove(child)


def _first_non_none(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def _extract_para_rpr(para) -> Optional[OxmlElement]:
    """Capture a deep copy of <w:rPr> from the first meaningful run (including wrapped runs) or pPr/rPr."""
    p_el = para._p
    first_any_rpr = None
    for el in p_el.iter():
        if el.tag.endswith("}r"):
            rpr = next((c for c in el if c.tag.endswith("}rPr")), None)
            if rpr is not None:
                if first_any_rpr is None:
                    first_any_rpr = rpr
                txt = "".join((t.text or "") for t in el if t.tag.endswith("}t"))
                if txt.strip():
                    return deepcopy(rpr)
    if first_any_rpr is not None:
        return deepcopy(first_any_rpr)
    pPr = p_el.pPr
    if pPr is not None:
        p_rpr = next((c for c in pPr if c.tag.endswith("}rPr")), None)
        if p_rpr is not None:
            return deepcopy(p_rpr)
    return None


def _extract_para_run_bold_state(para) -> Tuple[bool, Optional[bool]]:
    """Return (had_runs, orig_bold_state) inspecting direct and wrapped <w:r> elements."""
    had_runs = False
    first_bold: Optional[bool] = None
    for el in para._p.iter():
        if el.tag.endswith("}r"):
            txt = "".join((t.text or "") for t in el if t.tag.endswith("}t"))
            rpr = next((c for c in el if c.tag.endswith("}rPr")), None)
            b_state: Optional[bool] = None
            if rpr is not None:
                b_el = next((c for c in rpr if c.tag.endswith("}b")), None)
                if b_el is not None:
                    val_attr = b_el.get(f"{{{_W_NS}}}val") or b_el.get("val")
                    b_state = (val_attr is None) or (str(val_attr).lower() not in ("0", "false", "off"))
            if not had_runs:
                had_runs = True
                first_bold = b_state
            if txt.strip():
                return True, b_state
    return had_runs, first_bold


def _extract_cell_rpr(cell) -> Optional[OxmlElement]:
    for p in cell.paragraphs:
        rpr = _extract_para_rpr(p)
        if rpr is not None:
            return rpr
    return None


def _find_adjacent_header_rpr(tbl, row_idx: int, col_idx: int) -> Optional[OxmlElement]:
    if row_idx < len(tbl.rows) and col_idx > 0 and col_idx - 1 < len(tbl.rows[row_idx].cells):
        rpr = _extract_cell_rpr(tbl.rows[row_idx].cells[col_idx - 1])
        if rpr is not None:
            return rpr
    if row_idx > 0 and col_idx < len(tbl.rows[row_idx - 1].cells):
        rpr = _extract_cell_rpr(tbl.rows[row_idx - 1].cells[col_idx])
        if rpr is not None:
            return rpr
    return None


def _is_heading_style_name(style_name: Optional[str]) -> bool:
    return bool(style_name and re.match(r"^(?:Heading\s*\d+|Title|Subtitle)$", style_name.strip(), re.IGNORECASE))


def _extract_doc_body_rpr(doc: docx.Document) -> Optional[OxmlElement]:
    """Find representative body run <w:rPr> (preferring non-bold, non-heading runs) for inserted narrative lines."""
    fallback_rpr: Optional[OxmlElement] = None
    for p in doc.paragraphs:
        t = para_full_text(p).strip()
        sname = getattr(getattr(p, "style", None), "name", None)
        rpr = _extract_para_rpr(p)
        if rpr is None:
            continue
        if fallback_rpr is None and not _is_heading_style_name(sname):
            fallback_rpr = rpr
        if not t:
            continue
        _, b_state = _extract_para_run_bold_state(p)
        if not _is_heading_style_name(sname) and b_state is not True:
            return rpr
    if fallback_rpr is not None:
        return fallback_rpr
    for p in doc.paragraphs:
        rpr = _extract_para_rpr(p)
        if rpr is not None:
            return rpr
    return None


def _find_sibling_rpr(anchor_para) -> Optional[OxmlElement]:
    p_el = anchor_para._p
    parent = p_el.getparent()
    if parent is None:
        return None
    children = [ch for ch in parent if ch.tag.endswith("}p")]
    try:
        idx = children.index(p_el)
    except ValueError:
        return None
    for offset in range(1, 8):
        for cand_idx in (idx + offset, idx - offset):
            if 0 <= cand_idx < len(children):
                wrapped = docx.text.paragraph.Paragraph(children[cand_idx], anchor_para._parent)
                sname = getattr(getattr(wrapped, "style", None), "name", None)
                rpr = _extract_para_rpr(wrapped)
                if rpr is not None and not _is_heading_style_name(sname):
                    return rpr
    return None


def _apply_rpr_to_run(run, rpr: Optional[OxmlElement], *, bold: Optional[bool] = None) -> None:
    if rpr is not None:
        cloned = deepcopy(rpr)
        for child in list(cloned):
            if child.tag.endswith("}vanish") or (
                bold is not None and (child.tag.endswith("}b") or child.tag.endswith("}bCs"))
            ):
                cloned.remove(child)
        existing = next((c for c in run._r if c.tag.endswith("}rPr")), None)
        if existing is not None:
            run._r.remove(existing)
        run._r.insert(0, cloned)
    if bold is not None:
        run.bold = bold


def _capture_first_font(para) -> Tuple[Optional[str], Optional[object]]:
    if para.runs:
        f0 = para.runs[0].font
        return f0.name, f0.size
    return None, None


def _set_label_value_para(
    para,
    label: str,
    value: str,
    *,
    sep: str = "  ",
    bold_label: Optional[bool] = None,
    fallback_rpr: Optional[OxmlElement] = None,
) -> None:
    """Write '<label><sep><value>' cleanly while stripping wrappers and preserving original font & heading bolding."""
    orig_rpr = _first_non_none(_extract_para_rpr(para), fallback_rpr)
    had_runs, orig_bold = _extract_para_run_bold_state(para)
    eff_bold = bold_label if bold_label is not None else (orig_bold if had_runs else True)
    _strip_inline_xml_wrappers(para)

    if not para.runs:
        r_lbl = para.add_run(label)
        _apply_rpr_to_run(r_lbl, orig_rpr, bold=eff_bold)
        if value:
            r_val = para.add_run(f"{sep}{value}")
            _apply_rpr_to_run(r_val, orig_rpr, bold=False)
        return

    para.runs[0].text = label
    if bold_label is not None:
        para.runs[0].bold = bold_label
    elif had_runs and orig_bold is not None:
        para.runs[0].bold = orig_bold
    for r in para.runs[1:]:
        r.text = ""

    if value:
        if len(para.runs) > 1:
            r_val = para.runs[1]
            r_val.text = f"{sep}{value}"
            if r_val._r.rPr is None and orig_rpr is not None:
                _apply_rpr_to_run(r_val, orig_rpr, bold=False)
            else:
                r_val.bold = False
        else:
            r_val = para.add_run(f"{sep}{value}")
            _apply_rpr_to_run(r_val, orig_rpr, bold=False)
    elif len(para.runs) > 1:
        para.runs[1].text = ""


def _set_plain_para_text(
    para,
    value: str,
    *,
    fallback_rpr: Optional[OxmlElement] = None,
    force_bold: Optional[bool] = None,
) -> None:
    """Replace paragraph text cleanly while preserving run-0 / wrapped / fallback font metadata."""
    orig_rpr = _first_non_none(_extract_para_rpr(para), fallback_rpr)
    had_runs, orig_bold = _extract_para_run_bold_state(para)
    _strip_inline_xml_wrappers(para)
    if not para.runs:
        r = para.add_run(value)
        eff_bold = force_bold if force_bold is not None else (orig_bold if had_runs else False)
        _apply_rpr_to_run(r, orig_rpr, bold=eff_bold)
        return
    para.runs[0].text = value
    if para.runs[0]._r.rPr is None and orig_rpr is not None:
        _apply_rpr_to_run(para.runs[0], orig_rpr, bold=force_bold)
    elif force_bold is not None:
        para.runs[0].bold = force_bold
    for r in para.runs[1:]:
        r.text = ""


def _add_list_item_para(
    cell_or_anchor,
    text: str,
    *,
    before_anchor: bool = False,
    after_anchor: bool = False,
    body_rpr: Optional[OxmlElement] = None,
):
    """Create a styled list paragraph (List Bullet if in document styles) preserving body rPr."""
    clean = re.sub(r"^(?:•|\-|\*)\s+", "", (text or "").strip()).strip()
    if before_anchor:
        p = _insert_para_before(cell_or_anchor, None, clean, bold_label=False, body_rpr=body_rpr)
        try:
            p.style = "List Bullet"
        except Exception:
            pass
        return p
    if after_anchor:
        p = _insert_para_after(cell_or_anchor, None, clean, bold_label=False, body_rpr=body_rpr)
        try:
            p.style = "List Bullet"
        except Exception:
            pass
        return p
    np = cell_or_anchor.add_paragraph(clean)
    if np.runs:
        _apply_rpr_to_run(np.runs[0], body_rpr, bold=False)
    try:
        np.style = "List Bullet"
    except Exception:
        pass
    return np


def _add_cell_body_para(cell, text: str, *, body_rpr: Optional[OxmlElement] = None):
    """Add a normal body paragraph to a table cell (or List Bullet only if explicitly bulleted)."""
    if re.match(r"^(?:•|\-|\*)\s+", (text or "").strip()):
        return _add_list_item_para(cell, text, body_rpr=body_rpr)
    np = cell.add_paragraph(text)
    if np.runs:
        _apply_rpr_to_run(np.runs[0], body_rpr, bold=False)
    return np


def _set_cell_value(
    cell,
    label: str,
    value: str,
    *,
    is_list: bool = False,
    items: Optional[List[str]] = None,
    fallback_rpr: Optional[OxmlElement] = None,
) -> None:
    """Populate a Word table cell cleanly (inline 'Label:  value' OR value-only adjacent/stacked cell)."""
    cur = cell_full_text(cell).strip()
    lbl_clean = label.rstrip(":").strip()
    has_inline_label = bool(lbl_clean and re.match(rf"^{re.escape(lbl_clean)}\s*:", cur, re.IGNORECASE))

    cell_rpr = _first_non_none(_extract_cell_rpr(cell), fallback_rpr)
    first_p = cell.paragraphs[0]
    for extra_p in list(cell.paragraphs[1:]):
        _remove_para(extra_p)

    clean_items = [str(x).strip() for x in (items or []) if str(x).strip()]
    if is_list:
        if has_inline_label:
            _set_label_value_para(first_p, f"{lbl_clean}:", "", fallback_rpr=cell_rpr)
            for it in clean_items:
                _add_list_item_para(cell, it, body_rpr=cell_rpr)
        elif clean_items:
            _set_plain_para_text(first_p, re.sub(r"^(?:•|\-|\*)\s+", "", clean_items[0]), fallback_rpr=cell_rpr, force_bold=False)
            try:
                first_p.style = "List Bullet"
            except Exception:
                pass
            for it in clean_items[1:]:
                _add_list_item_para(cell, it, body_rpr=cell_rpr)
        else:
            _set_plain_para_text(first_p, "", fallback_rpr=cell_rpr, force_bold=False)
        return

    lines = [ln.strip() for ln in (value or "").splitlines() if ln.strip()]
    if len(lines) > 1:
        if has_inline_label:
            _set_label_value_para(first_p, f"{lbl_clean}:", "", fallback_rpr=cell_rpr)
            for ln in lines:
                _add_cell_body_para(cell, ln, body_rpr=cell_rpr)
        else:
            _set_plain_para_text(first_p, lines[0], fallback_rpr=cell_rpr, force_bold=False)
            for ln in lines[1:]:
                _add_cell_body_para(cell, ln, body_rpr=cell_rpr)
        return

    if has_inline_label:
        _set_label_value_para(first_p, f"{lbl_clean}:", value, fallback_rpr=cell_rpr)
    else:
        _set_plain_para_text(first_p, value, fallback_rpr=cell_rpr, force_bold=False)


def _clone_body_ppr(anchor_para, *, is_body_line: bool) -> Optional[OxmlElement]:
    pPr = anchor_para._p.pPr
    if pPr is None:
        return None
    cloned = deepcopy(pPr)
    if is_body_line:
        sname = getattr(getattr(anchor_para, "style", None), "name", None) or ""
        p_style_el = next((c for c in cloned if c.tag.endswith("}pStyle")), None)
        p_style_val = (p_style_el.get(f"{{{_W_NS}}}val") or p_style_el.get("val") or "") if p_style_el is not None else ""
        if _is_heading_style_name(sname) or _is_heading_style_name(p_style_val) or "list" in p_style_val.lower() or "list" in sname.lower():
            for child in list(cloned):
                if child.tag.endswith("}pStyle") or child.tag.endswith("}numPr") or child.tag.endswith("}keepNext") or child.tag.endswith("}outlineLvl"):
                    cloned.remove(child)
        rpr_el = next((c for c in cloned if c.tag.endswith("}rPr")), None)
        if rpr_el is not None:
            for ch in list(rpr_el):
                if ch.tag.endswith("}b") or ch.tag.endswith("}bCs"):
                    rpr_el.remove(ch)
    return cloned


def _insert_para_before(
    anchor_para,
    label: Optional[str],
    value: str,
    *,
    bold_label: bool = True,
    body_rpr: Optional[OxmlElement] = None,
):
    """Insert a new paragraph directly before anchor_para preserving body rPr."""
    new_p = OxmlElement("w:p")
    is_body_line = (label is None and not bold_label)
    pPr = _clone_body_ppr(anchor_para, is_body_line=is_body_line)
    if pPr is not None:
        new_p.append(pPr)
    anchor_para._p.addprevious(new_p)
    wrapped = docx.text.paragraph.Paragraph(new_p, anchor_para._parent)

    anchor_sname = getattr(getattr(anchor_para, "style", None), "name", None)
    _, anchor_bold = _extract_para_run_bold_state(anchor_para)
    if is_body_line and (_is_heading_style_name(anchor_sname) or anchor_bold is True):
        eff_rpr = _first_non_none(body_rpr, _find_sibling_rpr(anchor_para), _extract_para_rpr(anchor_para))
    else:
        eff_rpr = _first_non_none(_extract_para_rpr(anchor_para), body_rpr, _find_sibling_rpr(anchor_para))

    if label:
        r_lbl = wrapped.add_run(label)
        _apply_rpr_to_run(r_lbl, eff_rpr, bold=bold_label)
        if value:
            r_val = wrapped.add_run(f"  {value}")
            _apply_rpr_to_run(r_val, eff_rpr, bold=False)
    elif value:
        r_val = wrapped.add_run(value)
        _apply_rpr_to_run(r_val, eff_rpr, bold=False)
    return wrapped


def _insert_para_after(
    anchor_para,
    label: Optional[str],
    value: str,
    *,
    bold_label: bool = True,
    body_rpr: Optional[OxmlElement] = None,
):
    """Insert a new paragraph directly after anchor_para preserving body rPr."""
    new_p = OxmlElement("w:p")
    is_body_line = (label is None and not bold_label)
    pPr = _clone_body_ppr(anchor_para, is_body_line=is_body_line)
    if pPr is not None:
        new_p.append(pPr)
    anchor_para._p.addnext(new_p)
    wrapped = docx.text.paragraph.Paragraph(new_p, anchor_para._parent)

    anchor_sname = getattr(getattr(anchor_para, "style", None), "name", None)
    _, anchor_bold = _extract_para_run_bold_state(anchor_para)
    if is_body_line and (_is_heading_style_name(anchor_sname) or anchor_bold is True):
        eff_rpr = _first_non_none(body_rpr, _find_sibling_rpr(anchor_para), _extract_para_rpr(anchor_para))
    else:
        eff_rpr = _first_non_none(_extract_para_rpr(anchor_para), body_rpr, _find_sibling_rpr(anchor_para))

    if label:
        r_lbl = wrapped.add_run(label)
        _apply_rpr_to_run(r_lbl, eff_rpr, bold=bold_label)
        if value:
            r_val = wrapped.add_run(f"  {value}")
            _apply_rpr_to_run(r_val, eff_rpr, bold=False)
    elif value:
        r_val = wrapped.add_run(value)
        _apply_rpr_to_run(r_val, eff_rpr, bold=False)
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


def _replace_placeholders_in_para(para, mapping: Dict[str, str]) -> Set[str]:
    """Replace {{tag}} / [[tag]] placeholders (including run-split tags like {{ chief_ / complaint }}) while preserving surrounding run styles."""
    replaced: Set[str] = set()
    full_txt = para_full_text(para)
    if "{{" not in full_txt and "[[" not in full_txt:
        return replaced

    def _resolve_match(raw_tag: str) -> Optional[Tuple[str, str]]:
        field_name, _ = parse_placeholder_tag(raw_tag)
        hk = canonical_header_key(field_name)
        sk = canonical_section_key(field_name)
        if hk in mapping:
            return hk, mapping[hk]
        if sk in mapping:
            return sk, mapping[sk]
        return None

    run_texts = [r.text or "" for r in para.runs]
    if para.runs and "".join(run_texts) == full_txt:
        matches = list(re.finditer(r"\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\]", full_txt))
        if not matches:
            return replaced
        # Replace from right to left so earlier character spans remain exact across runs
        for m in reversed(matches):
            raw_inner = (m.group(1) or m.group(2) or "").strip()
            res = _resolve_match(raw_inner)
            if res is None:
                continue
            r_key, r_val = res
            replaced.add(r_key)
            start_pos, end_pos = m.span()
            pos = 0
            started = False
            for r in para.runs:
                rt = r.text or ""
                r_start = pos
                r_end = pos + len(rt)
                pos = r_end
                if r_end <= start_pos or r_start >= end_pos:
                    continue
                if not started:
                    started = True
                    prefix = rt[: max(0, start_pos - r_start)]
                    suffix = rt[max(0, end_pos - r_start) :] if r_end >= end_pos else ""
                    r.text = prefix + r_val + suffix
                elif r_end >= end_pos:
                    r.text = rt[max(0, end_pos - r_start) :]
                else:
                    r.text = ""
        return replaced

    def _sub(m: re.Match[str]) -> str:
        raw_inner = (m.group(1) or m.group(2) or "").strip()
        res = _resolve_match(raw_inner)
        if res is not None:
            replaced.add(res[0])
            return res[1]
        return m.group(0)

    new_txt = re.sub(r"\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\]", _sub, full_txt)
    if replaced:
        _set_plain_para_text(para, new_txt)
    return replaced


def _is_placeholder_only_text(txt: str) -> bool:
    s = (txt or "").strip()
    if not s:
        return False
    return bool(
        re.fullmatch(r"[_\-./\s]+", s)
        or re.fullmatch(r"\[[^\]]{1,80}\]", s)
        or re.fullmatch(r"<[^<>]{1,80}>", s)
    )


def _match_header_label(txt: str, label_map: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """Match 'Label:' prefix cleanly (including 'Label:\\n____') without confusing 'Physician Name:' with patient 'Name:'."""
    m = re.match(r"^([A-Za-z0-9 #/]+?:)\s*(.*)$", txt.strip(), re.DOTALL)
    if not m:
        return None
    raw_lbl = m.group(1).strip()
    if re.match(r"^(?:physician|doctor|provider)\s+name\s*:$", raw_lbl, re.IGNORECASE):
        return None
    for lbl, val in label_map.items():
        if raw_lbl.lower() == lbl.lower() or canonical_header_key(raw_lbl) == canonical_header_key(lbl):
            return raw_lbl, val
    return None


def _append_word_page_field(para, *, rpr: Optional[OxmlElement] = None) -> None:
    """Append a real dynamic Word PAGE field ('Page <PAGE>') into a header paragraph."""
    from docx.shared import RGBColor

    r_lbl = para.add_run("Page ")
    _apply_rpr_to_run(r_lbl, rpr, bold=False)
    r_lbl.font.color.rgb = RGBColor(0x7F, 0x7F, 0x7F)

    r_begin = para.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(f"{{{_W_NS}}}fldCharType", "begin")
    r_begin._r.append(fld_begin)

    r_instr = para.add_run()
    instr = OxmlElement("w:instrText")
    instr.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    instr.text = " PAGE "
    r_instr._r.append(instr)

    r_sep = para.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(f"{{{_W_NS}}}fldCharType", "separate")
    r_sep._r.append(fld_sep)

    r_num = para.add_run("2")
    _apply_rpr_to_run(r_num, rpr, bold=False)
    r_num.font.color.rgb = RGBColor(0x7F, 0x7F, 0x7F)

    r_end = para.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(f"{{{_W_NS}}}fldCharType", "end")
    r_end._r.append(fld_end)


def _ensure_continuation_header(sec, header: Dict[str, str], *, fallback_rpr: Optional[OxmlElement] = None) -> None:
    """Populate missing Page-2+ continuation header (e.g. Surgical Cost Letter) with Patient Name / Record # / Date / Page."""
    if not getattr(sec, "different_first_page_header_footer", False):
        return
    hdr = sec.header
    has_text = any(para_full_text(p).strip() for p in hdr.paragraphs) or bool(hdr.tables)
    if has_text:
        return
    from docx.shared import RGBColor

    hdr.is_linked_to_previous = False
    lines = (
        ("Patient Name:", str(header.get("patient_name") or "").strip()),
        ("Record #:", str(header.get("record_number") or "").strip()),
        ("Date:", str(header.get("visit_date") or "").strip()),
    )
    first_p = hdr.paragraphs[0] if hdr.paragraphs else hdr.add_paragraph()
    for i, (lbl, val) in enumerate(lines):
        p = first_p if i == 0 else hdr.add_paragraph()
        p.paragraph_format.space_before = 0
        p.paragraph_format.space_after = 0
        r_lbl = p.add_run(lbl)
        _apply_rpr_to_run(r_lbl, fallback_rpr, bold=False)
        r_lbl.font.color.rgb = RGBColor(0x7F, 0x7F, 0x7F)
        if val:
            r_val = p.add_run(f"  {val}")
            _apply_rpr_to_run(r_val, fallback_rpr, bold=False)
            r_val.font.color.rgb = RGBColor(0x7F, 0x7F, 0x7F)
    p_pg = hdr.add_paragraph()
    p_pg.paragraph_format.space_before = 0
    p_pg.paragraph_format.space_after = 0
    _append_word_page_field(p_pg, rpr=fallback_rpr)


def _populate_headers(doc: docx.Document, spec: TemplateSpec, header: Dict[str, str]) -> None:
    """Populate ALL header/end-of-doc metadata fields, table cells (horizontal, stacked, inline), headers, and footers."""
    label_map = _build_header_label_map(spec, header)
    header_vals_by_key = {k: str(v or "").strip() for k, v in header.items()}
    doc_body_rpr = _extract_doc_body_rpr(doc)

    def _process_para(p) -> None:
        t = para_full_text(p).strip()
        if not t:
            return
        _replace_placeholders_in_para(p, header_vals_by_key)
        t = para_full_text(p).strip()
        hit = _match_header_label(t, label_map)
        if hit is not None:
            raw_lbl, val = hit
            _set_label_value_para(p, raw_lbl, val)

    for sec in doc.sections:
        _ensure_continuation_header(sec, header, fallback_rpr=doc_body_rpr)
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

    def _is_fillable_cell_txt(txt: str) -> bool:
        s = (txt or "").strip()
        return (not s) or _is_placeholder_only_text(s) or ("{{" in s) or ("[[" in s)

    for tbl in doc.tables:
        consumed_hdr_cells: Set[Tuple[int, int]] = set()
        row_cells_cache: List[List[Tuple[int, object]]] = []
        for row in tbl.rows:
            seen_tc = set()
            unique_cells: List[Tuple[int, object]] = []
            for ci, cell in enumerate(row.cells):
                if id(cell._tc) not in seen_tc:
                    seen_tc.add(id(cell._tc))
                    unique_cells.append((ci, cell))
            row_cells_cache.append(unique_cells)

        for r_idx, cells in enumerate(row_cells_cache):
            for j, (ci, cell) in enumerate(cells):
                if (r_idx, ci) in consumed_hdr_cells:
                    continue
                for cp in cell.paragraphs:
                    _replace_placeholders_in_para(cp, header_vals_by_key)
                ct = cell_full_text(cell).strip()
                hit = _match_header_label(ct, label_map)
                if hit is not None:
                    raw_lbl, val = hit
                    lbl_rpr = _extract_cell_rpr(cell)
                    if j + 1 < len(cells):
                        nxt_ci, nxt_cell = cells[j + 1]
                        nxt_txt = cell_full_text(nxt_cell).strip()
                        if _is_fillable_cell_txt(nxt_txt):
                            consumed_hdr_cells.add((r_idx, nxt_ci))
                            _set_cell_value(nxt_cell, raw_lbl, val, fallback_rpr=lbl_rpr)
                            continue
                    # Vertical / stacked header table layout: Row r label -> Row r+1 value cell
                    if r_idx + 1 < len(row_cells_cache) and len(row_cells_cache[r_idx + 1]) == len(cells):
                        below_ci, below_cell = row_cells_cache[r_idx + 1][j]
                        below_txt = cell_full_text(below_cell).strip()
                        if _is_fillable_cell_txt(below_txt):
                            consumed_hdr_cells.add((r_idx + 1, below_ci))
                            _set_cell_value(below_cell, raw_lbl, val, fallback_rpr=lbl_rpr)
                            continue
                    _set_cell_value(cell, raw_lbl, val, fallback_rpr=lbl_rpr)


def _known_doctor_name_re() -> re.Pattern[str]:
    names = []
    for sig in DOCTOR_SIGNATURES.values():
        if sig.name_line:
            base = sig.name_line.split(",")[0].strip()
            if base:
                names.append(re.escape(base))
    joined = "|".join(sorted(set(names), key=len, reverse=True))
    prefix = f"{joined}|" if joined else ""
    return re.compile(
        rf"^(?:{prefix}Attending\s+Physician\b|.+,\s*(?:M\.?D\.?|D\.?O\.?|PA-C|NP|FACS)\b)",
        re.IGNORECASE,
    )


def _update_signature_block(doc: docx.Document, sig: DoctorSignature) -> None:
    """Update doctor name, credentials, initials & placeholders; preserve existing clinician/initials under generic GENERAL."""
    is_generic_general = (sig.doctor_id == "GENERAL" and not sig.name_line)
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
    known_doc_name_re = _known_doctor_name_re()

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
            if is_generic_general:
                if re.fullmatch(r"/pmt", t, re.I):
                    _set_plain_para_text(p, sig.dictation_initials)
                else:
                    # Preserve embedded template initials (e.g. TFR/pmt, JMH/pmt, JS/pmt) and unwrap <w:smartTag> cleanly
                    _set_plain_para_text(p, t)
            else:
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


def _collapse_following_blanks_and_placeholders(doc: docx.Document, heading_para, removed_p_ids: Set[int]) -> Tuple[int, bool]:
    """Remove placeholder-only lines and excess consecutive blank spacers (>1) immediately after heading_para."""
    paras = list(doc.paragraphs)
    idx = next((i for i, pp in enumerate(paras) if pp._p is heading_para._p), None)
    if idx is None:
        return 0, False

    following_blanks: List[object] = []
    following_placeholders: List[object] = []
    next_real_p = None
    for cand in paras[idx + 1:]:
        ct = para_full_text(cand).strip()
        if not ct:
            following_blanks.append(cand)
        elif _is_placeholder_only_text(ct):
            following_placeholders.append(cand)
        else:
            next_real_p = cand
            break

    for ph_p in following_placeholders:
        removed_p_ids.add(id(ph_p._p))
        _remove_para(ph_p)

    # Retain at most 1 blank spacer line before next_real_p (or 0 if at EOF)
    to_remove_blanks = following_blanks[:-1] if (next_real_p is not None and following_blanks) else following_blanks
    for bp in to_remove_blanks:
        removed_p_ids.add(id(bp._p))
        _remove_para(bp)

    return len(following_blanks), bool(following_placeholders)


def _render_clinical_note(doc: docx.Document, spec: TemplateSpec, structured: StructuredDocument) -> None:
    secs = structured.sections
    ros_map = structured.ros
    slots = list(spec.field_slots)
    slot_by_key = {s.key: s for s in slots}
    doc_body_rpr = _extract_doc_body_rpr(doc)

    flat_sec_map: Dict[str, str] = {}
    for sk, sv in secs.items():
        if isinstance(sv, list):
            flat_sec_map[sk] = "\n".join(str(x) for x in sv if str(x).strip())
        else:
            flat_sec_map[sk] = str(sv or "").strip()

    # Build dynamic label regex -> (display_label_core, section_key, slot) matching BOTH colon & colonless headings
    built_targets: List[Tuple[re.Pattern[str], str, str, Optional[TemplateFieldSlot]]] = [
        (re.compile(r"^Chief\s+Complaint\s*(?::.*|$)$", re.I), "Chief Complaint", "chief_complaint", slot_by_key.get("chief_complaint")),
        (re.compile(r"^(?:History\s+of\s+Present\s+Illness|HPI|Hx)\s*(?::.*|$)$", re.I), "History of Present Illness", "hpi", slot_by_key.get("hpi")),
        (re.compile(r"^Subjective\s*(?::.*|$)$", re.I), "Subjective", "subjective", slot_by_key.get("subjective")),
        (re.compile(r"^Family\s+History\s*(?::.*|$)$", re.I), "Family History", "family_history", slot_by_key.get("family_history")),
        (re.compile(r"^Social\s+History\s*(?::.*|$)$", re.I), "Social History", "social_history", slot_by_key.get("social_history")),
        (re.compile(r"^Past\s+Medical\s+History\s*(?::.*|$)$", re.I), "Past Medical History", "pmh", slot_by_key.get("pmh")),
        (re.compile(r"^Past\s+Surgical\s+History\s*(?::.*|$)$", re.I), "Past Surgical History", "psh", slot_by_key.get("psh")),
        (re.compile(r"^Medications?\s*(?::.*|$)$", re.I), "Medications", "medications", slot_by_key.get("medications")),
        (re.compile(r"^Allergies\s*(?::.*|$)$", re.I), "Allergies", "allergies", slot_by_key.get("allergies")),
        (re.compile(r"^Physical\s+Examinations?\s*(?::.*|$)$", re.I), "Physical Examination", "physical_exam", slot_by_key.get("physical_exam")),
        (re.compile(r"^(?:Imaging|Radiology(?:\s+Data|\s+Review)?)\s*(?::.*|$)$", re.I), "Imaging", "imaging", slot_by_key.get("imaging")),
        (re.compile(r"^Treatment\s*/?\s*Plan\s*(?::.*|$)$", re.I), "Treatment/Plan", "treatment_plan", slot_by_key.get("treatment_plan")),
    ]
    # Also match dynamic slot exact label (colon & colonless) preserving the template's exact heading text!
    for sl in slots:
        if sl.key in ("diagnostic_assessment", "salutation"):
            continue
        lbl_core = sl.label.rstrip(":").strip()
        if not lbl_core:
            continue
        lbl_rx = re.compile(rf"^{re.escape(lbl_core)}\s*(?::.*|$)$", re.I)
        replaced_existing = False
        new_targets: List[Tuple[re.Pattern[str], str, str, Optional[TemplateFieldSlot]]] = []
        for bt in built_targets:
            if bt[2] == sl.key:
                replaced_existing = True
                if not bt[0].match(lbl_core) or not bt[0].match(f"{lbl_core}:"):
                    new_targets.append((lbl_rx, lbl_core, sl.key, sl))
                else:
                    new_targets.append((bt[0], lbl_core, sl.key, sl))
            else:
                new_targets.append(bt)
        built_targets = new_targets
        if not replaced_existing:
            built_targets.append((lbl_rx, lbl_core, sl.key, sl))

    assess_pats = [r"Diagnostic\s+(?:Assessment|Impression)", r"Final\s+Diagnos(?:es|is)"]
    assess_cfg_core = (spec.assessment_heading or "").rstrip(":").strip()
    if assess_cfg_core and not any(re.fullmatch(p, assess_cfg_core, re.I) for p in assess_pats):
        assess_pats.append(re.escape(assess_cfg_core))
    assess_rx = re.compile(rf"^(?:{'|'.join(assess_pats)})\s*(?::.*|$)$", re.I)
    assess_colon_rx = re.compile(rf"^(?:{'|'.join(assess_pats)})\s*:", re.I)

    ros_keys_lower = {k.lower(): k for k in spec.ros_defaults.keys()}
    assess_para = None
    plan_para = None
    sig_start_para = None
    ros_heading_para = None
    ros_to_remove: List[object] = []
    removed_p_ids: Set[int] = set()
    rendered_keys = set()
    rendered_imaging_in_slot = False
    rendered_assess_in_table = False

    # 1. Populate Word Table column/cell slots dynamically (horizontal, stacked, inline, and table salutations)
    for sl in slots:
        if sl.table_index is not None and sl.row_index is not None and sl.col_index is not None:
            if sl.table_index < len(doc.tables):
                tbl = doc.tables[sl.table_index]
                if sl.row_index < len(tbl.rows) and sl.col_index < len(tbl.rows[sl.row_index].cells):
                    cell = tbl.rows[sl.row_index].cells[sl.col_index]
                    adj_rpr = _first_non_none(_find_adjacent_header_rpr(tbl, sl.row_index, sl.col_index), doc_body_rpr)
                    if sl.slot_type == "salutation":
                        rendered_keys.add(sl.key)
                        sal_val = flat_sec_map.get(sl.key, "").strip()
                        if sal_val:
                            cell_rpr = _first_non_none(_extract_cell_rpr(cell), adj_rpr)
                            if cell.paragraphs:
                                for extra_p in list(cell.paragraphs[1:]):
                                    _remove_para(extra_p)
                                _set_plain_para_text(cell.paragraphs[0], sal_val, fallback_rpr=cell_rpr)
                            else:
                                p0 = cell.add_paragraph(sal_val)
                                if p0.runs:
                                    _apply_rpr_to_run(p0.runs[0], cell_rpr)
                    elif sl.slot_type == "table_cell":
                        rendered_keys.add(sl.key)
                        if sl.is_list:
                            items = secs.get(sl.key) or []
                            if not isinstance(items, list):
                                items = [ln.strip() for ln in str(items).splitlines() if ln.strip()]
                            _set_cell_value(cell, sl.label, "", is_list=True, items=items, fallback_rpr=adj_rpr)
                            if sl.key == "diagnostic_assessment":
                                rendered_assess_in_table = True
                        else:
                            val = flat_sec_map.get(sl.key, "")
                            if (
                                sl.key == "salutation"
                                and sl.placeholder
                                and val
                                and any("{{" in para_full_text(cp) or "[[" in para_full_text(cp) for cp in cell.paragraphs)
                            ):
                                for cp in cell.paragraphs:
                                    _replace_placeholders_in_para(cp, flat_sec_map)
                            else:
                                _set_cell_value(cell, sl.label, val, fallback_rpr=adj_rpr)
                            if sl.key == "imaging" and val:
                                rendered_imaging_in_slot = True

    # Also update {{placeholder}} markers inside any table cell
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    rep_keys = _replace_placeholders_in_para(cp, flat_sec_map)
                    rendered_keys.update(rep_keys)

    sig_re = _known_doctor_name_re()
    sal_slot = slot_by_key.get("salutation")

    # 2. Populate Paragraphs in body
    for p in list(doc.paragraphs):
        if id(p._p) in removed_p_ids:
            continue
        rep_keys = _replace_placeholders_in_para(p, flat_sec_map)
        rendered_keys.update(rep_keys)
        t = para_full_text(p).strip()
        if not t:
            continue

        if sig_start_para is None and (
            sig_re.match(t)
            or re.match(r"^(?:Dictated\s+by|Physician|Provider|[A-Z]{2,5}/pmt|Dictated\s+but|Sincerely\s*,?|Electronically\s+signed|Signature\s*:)", t, re.I)
        ):
            sig_start_para = p

        # Salutation slot ('Dear Mr.', 'Dear Ms.', 'Dear Mrs.', 'Dear Dr.', etc.)
        if "salutation" not in rendered_keys and (
            _SALUTATION_PARA_RE.match(t)
            or (sal_slot is not None and sal_slot.label.strip() and t.lower() == sal_slot.label.strip().lower())
        ):
            rendered_keys.add("salutation")
            sal_val = flat_sec_map.get("salutation", "").strip()
            if sal_val:
                _set_plain_para_text(p, sal_val, fallback_rpr=doc_body_rpr)
            _collapse_following_blanks_and_placeholders(doc, p, removed_p_ids)
            continue

        # ROS heading & subsystems
        if re.match(r"^Review\s+of\s+Systems\s*:", t, re.I):
            ros_heading_para = p
            continue

        matched_ros = False
        for kl, orig_k in ros_keys_lower.items():
            if t.lower().startswith(f"{kl}:"):
                matched_ros = True
                if orig_k in ros_map:
                    _set_label_value_para(p, f"{orig_k}:", ros_map[orig_k], fallback_rpr=doc_body_rpr)
                else:
                    ros_to_remove.append(p)
                break
        if matched_ros:
            continue

        # Diagnostic Assessment / Diagnostic Impression / Final Diagnoses heading (colon & colonless)
        if assess_rx.match(t):
            assess_para = p
            rendered_keys.add("diagnostic_assessment")
            had_colon = bool(assess_colon_rx.match(t))
            lbl_core = assess_cfg_core or "Diagnostic Assessment"
            _set_label_value_para(p, f"{lbl_core}:" if had_colon else lbl_core, "", fallback_rpr=doc_body_rpr)
            _collapse_following_blanks_and_placeholders(doc, p, removed_p_ids)
            continue

        # Standard or dynamically discovered section paragraphs
        for rx, lbl_core, sk, sl in built_targets:
            if sk in rendered_keys:
                continue
            if rx.match(t):
                rendered_keys.add(sk)
                if sk == "treatment_plan":
                    plan_para = p

                m_colon = re.match(r"^([^:\n]{1,140}):\s*(.*)$", t, re.S)
                had_colon = bool(m_colon)
                inline_rest = m_colon.group(2).strip() if m_colon else ""
                inline_is_placeholder = _is_placeholder_only_text(inline_rest)
                lbl = f"{lbl_core}:" if had_colon else lbl_core

                n_blanks, had_ph_below = _collapse_following_blanks_and_placeholders(doc, p, removed_p_ids)

                if sl is not None and sl.is_list:
                    items = secs.get(sk) or []
                    if not isinstance(items, list):
                        items = [ln.strip() for ln in str(items).splitlines() if ln.strip()]
                    else:
                        items = [str(x).strip() for x in items if str(x).strip()]
                    if len(items) > 1 or any(re.match(r"^(?:•|\-|\*)\s+", it) for it in items) or not had_colon or n_blanks >= 2 or had_ph_below or inline_is_placeholder:
                        _set_label_value_para(p, lbl, "", fallback_rpr=doc_body_rpr)
                        prev_lp = p
                        for it in items:
                            prev_lp = _add_list_item_para(prev_lp, it, after_anchor=True, body_rpr=doc_body_rpr)
                    else:
                        _set_label_value_para(p, lbl, items[0] if items else "", fallback_rpr=doc_body_rpr)
                else:
                    val = flat_sec_map.get(sk, "")
                    lines = [ln.strip() for ln in val.splitlines() if ln.strip()]
                    keep_prefilled = getattr(structured, "apply_template_defaults", True)
                    if sk == "physical_exam" and not val and structured.provenance.get(sk) == "NOT_DICTATED":
                        if not keep_prefilled:
                            _set_label_value_para(p, lbl, "", fallback_rpr=doc_body_rpr)
                    else:
                        place_below = bool(lines) and (
                            (not had_colon)
                            or len(lines) > 1
                            or len(val) >= 160
                            or n_blanks >= 3
                            or had_ph_below
                            or (n_blanks >= 2 and len(lbl_core.split()) >= 4)
                        )
                        if place_below:
                            _set_label_value_para(p, lbl, "", fallback_rpr=doc_body_rpr)
                            prev_lp = p
                            for ln in lines:
                                if re.match(r"^(?:•|\-|\*)\s+", ln):
                                    prev_lp = _add_list_item_para(prev_lp, ln, after_anchor=True, body_rpr=doc_body_rpr)
                                else:
                                    prev_lp = _insert_para_after(prev_lp, None, ln, bold_label=False, body_rpr=doc_body_rpr)
                        else:
                            _set_label_value_para(p, lbl, val, fallback_rpr=doc_body_rpr)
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
        if sk in rendered_keys or sk in ("imaging", "diagnostic_assessment", "extra_sections", "salutation") or not val:
            continue
        pretty = label_pretty.get(sk, sk.replace("_", " ").title())
        lines = [ln.strip() for ln in val.splitlines() if ln.strip()]
        if len(lines) > 1:
            if fallback_anchor is not None:
                hp = _insert_para_before(fallback_anchor, f"{pretty}:", "", bold_label=True, body_rpr=doc_body_rpr)
                for ln in lines:
                    _insert_para_before(fallback_anchor, None, ln, bold_label=False, body_rpr=doc_body_rpr)
            else:
                p_new = doc.add_paragraph()
                _set_label_value_para(p_new, f"{pretty}:", "", bold_label=True, fallback_rpr=doc_body_rpr)
                prev_lp = p_new
                for ln in lines:
                    prev_lp = _insert_para_after(prev_lp, None, ln, bold_label=False, body_rpr=doc_body_rpr)
        elif fallback_anchor is not None:
            _insert_para_before(fallback_anchor, f"{pretty}:", val, bold_label=True, body_rpr=doc_body_rpr)
        else:
            p_new = doc.add_paragraph()
            _set_label_value_para(p_new, f"{pretty}:", val, bold_label=True, fallback_rpr=doc_body_rpr)

    for extra_item in (secs.get("extra_sections") or []):
        if isinstance(extra_item, dict):
            h_lbl = str(extra_item.get("heading") or "").strip().rstrip(":")
            h_val = str(extra_item.get("content") or "").strip()
            if h_lbl and h_val:
                if fallback_anchor is not None:
                    _insert_para_before(fallback_anchor, f"{h_lbl}:", h_val, bold_label=True, body_rpr=doc_body_rpr)
                else:
                    p_new = doc.add_paragraph()
                    _set_label_value_para(p_new, f"{h_lbl}:", h_val, bold_label=True, fallback_rpr=doc_body_rpr)

    # Insert Imaging dynamically before Diagnostic Assessment/Impression (or Plan/Signature) if not in fixed slot
    imaging_txt = flat_sec_map.get("imaging", "")
    if imaging_txt and not rendered_imaging_in_slot:
        if fallback_anchor is not None:
            _insert_para_before(fallback_anchor, "Imaging:", imaging_txt, bold_label=True, body_rpr=doc_body_rpr)
        else:
            p_new = doc.add_paragraph()
            _set_label_value_para(p_new, "Imaging:", imaging_txt, bold_label=True, fallback_rpr=doc_body_rpr)

    # Populate Diagnostic Assessment / Impression / Final Diagnoses lines right after the heading
    diag_items: List[str] = secs.get("diagnostic_assessment") or []
    if assess_para is not None and diag_items and not rendered_assess_in_table:
        prev_p = assess_para
        for item in diag_items:
            prev_p = _insert_para_after(prev_p, None, item, bold_label=False, body_rpr=doc_body_rpr)


def _render_cost_letter(doc: docx.Document, structured: StructuredDocument) -> None:
    secs = structured.sections
    salutation = str(secs.get("salutation") or "To Whom It May Concern:").strip()
    intro = str(secs.get("intro_line") or "The above-referenced patient is under my care for the following condition:").strip()
    conditions: List[str] = [str(c).strip() for c in (secs.get("conditions") or []) if str(c).strip()]
    rec = str(secs.get("recommendation_and_cost") or "").strip()
    closing = str(secs.get("closing_line") or "If you have any other questions, please feel free to contact my office.").strip()
    doc_body_rpr = _extract_doc_body_rpr(doc)

    paras = list(doc.paragraphs)
    sal_idx = next(
        (
            i for i, p in enumerate(paras)
            if para_full_text(p).strip().lower().startswith(("to whom it may concern", "to whom this may concern"))
        ),
        None,
    )
    sig_re = _known_doctor_name_re()
    sig_idx = next(
        (
            i for i, p in enumerate(paras)
            if (sal_idx is None or i > sal_idx) and (sig_re.match(para_full_text(p).strip()) or re.match(r"^(?:Dictated\s+by|Physician|Provider|Sincerely)\b", para_full_text(p).strip(), re.I))
        ),
        None,
    )
    sal_para = paras[sal_idx] if sal_idx is not None else None
    sig_anchor = paras[sig_idx] if sig_idx is not None else None

    if sal_para is not None:
        _set_plain_para_text(sal_para, salutation, fallback_rpr=doc_body_rpr)

    # Clear pre-existing template placeholder/sample body paragraphs between salutation and signature anchor
    if sal_idx is not None and sig_idx is not None and sig_idx > sal_idx + 1:
        for stale_p in paras[sal_idx + 1 : sig_idx]:
            if para_full_text(stale_p).strip():
                _remove_para(stale_p)

    anchor = sig_anchor or (paras[-1] if paras else None)
    if anchor is not None:
        if intro:
            _insert_para_before(anchor, None, intro, bold_label=False, body_rpr=doc_body_rpr)
        for cond in conditions:
            _insert_para_before(anchor, None, cond, bold_label=False, body_rpr=doc_body_rpr)
        if rec:
            for rec_p in [rp.strip() for rp in re.split(r"\n+", rec) if rp.strip()]:
                _insert_para_before(anchor, None, rec_p, bold_label=False, body_rpr=doc_body_rpr)
        if closing:
            _insert_para_before(anchor, None, closing, bold_label=False, body_rpr=doc_body_rpr)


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
            elif sk == "salutation":
                sal_val = str(secs.get("salutation") or "").strip()
                if sal_val:
                    lines.append(sal_val)
            elif sk == "diagnostic_assessment":
                items = secs.get("diagnostic_assessment") or []
                lines.append(f"{spec.assessment_heading}:")
                lines.extend(items if isinstance(items, list) else [str(items)])
            else:
                sl = slot_objs.get(sk)
                lbl = slot_labels.get(sk) or default_labels.get(sk) or sk.replace("_", " ").title()
                raw_val = secs.get(sk)
                if sl and sl.is_list and isinstance(raw_val, list):
                    lines.append(f"{lbl}:")
                    lines.extend(str(x) for x in raw_val if str(x).strip())
                else:
                    val = str(raw_val or "").strip()
                    if sk == "imaging" and not val:
                        continue
                    if "\n" in val:
                        lines.append(f"{lbl}:")
                        lines.append(val)
                    else:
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
