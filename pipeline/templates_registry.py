"""
pipeline/templates_registry.py: Dynamic + curated clinic .docx template registry & introspector.

Supports BOTH:
  1. The 6 curated clinic templates with tuned defaults and signature bindings.
  2. Arbitrary uploaded or newly added clinic .docx templates in templates/ (paragraphs,
     multi-column Word tables, {{placeholders}}, ROS subsystems, headers, and footers)
     introspected automatically so Stage 6B (Bedrock) + Stage 7B (renderer) can populate
     unlimited clinic templates accurately without hardcoded field limits.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import docx

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = _REPO_ROOT / "templates"


@dataclass(frozen=True)
class DoctorSignature:
    doctor_id: str
    name_line: str
    credential_line: str
    dictation_initials: str
    proofread_line: str = "Dictated but not proofread"


DOCTOR_SIGNATURES: Dict[str, DoctorSignature] = {
    "DC-22089": DoctorSignature(
        doctor_id="DC-22089",
        name_line="Thomas F. Roush, M.D.",
        credential_line="Spine Surgeon",
        dictation_initials="TFR/pmt",
        proofread_line="Dictated but not proofread",
    ),
    "DC-22380": DoctorSignature(
        doctor_id="DC-22380",
        name_line="Jason M. Highsmith, M.D., FACS",
        credential_line="Board Certified in Neurological Surgery",
        dictation_initials="JMH/pmt",
        proofread_line="Dictated but not proofread",
    ),
    "DC-22248": DoctorSignature(
        doctor_id="DC-22248",
        name_line="",
        credential_line="",
        dictation_initials="DA/pmt",
        proofread_line="Dictated but not proofread",
    ),
    "GENERAL": DoctorSignature(
        doctor_id="GENERAL",
        name_line="",
        credential_line="",
        dictation_initials="MD/pmt",
        proofread_line="Dictated but not proofread",
    ),
}

ROS_13_SYSTEM_DEFAULTS: Dict[str, str] = {
    "Constitutional": "The patient denies weight loss, weakness, or fatigue.",
    "Skin": "The patient denies rashes, pruritus, lesions, or bruising.",
    "Head": "The patient denies dizziness.",
    "Eyes": "The patient denies change in visual fields, photophobia, diplopia, inflammation, discharge, or glasses.",
    "Ear, Nose, and Throat": "Ears, the patient denies any hearing changes, tinnitus, pain, or discharge.  Nose, the patient denies sinus problems, nosebleeds or obstructive polyps.  Throat, the patient denies inflammation, lesions, discharge, or hoarseness.  Mouth, the patient denies any dentures, lesions, or discharge.",
    "Respiratory": "The patient denies shortness of breath, wheezing, cough, or hemoptysis.",
    "Cardiovascular": "The patient denies chest pain.",
    "Gastrointestinal": "The patient denies nausea, vomiting, or diarrhea.",
    "Genitourinary": "The patient denies any urination or sexual dysfunction.",
    "Endocrine": "The patient denies polyphagia, polydipsia, polyuria, thyroid problems, glycosuria, or hormone therapy.",
    "Musculoskeletal": "Significant as in HPI.",
    "Hematologic": "The patient denies anemia, bleeding tendencies, bruising easily.",
    "Psychiatric": "The patient denies any memory changes.",
}

ROS_COLUMNA_FOLLOWUP_DEFAULTS: Dict[str, str] = {
    "General": "Negative for depression, dizziness, chills, fevers or sweats.",
    "Musculoskeletal": "Significant as in HPI.",
    "Genitourinary": "Denies blood in urine, frequent urination, or lack of bowel or bladder control.  Denies any sexual dysfunction.",
    "Skin": "Denies bruising easily, itching or rashes.",
    "Gastrointestinal": "Denies nausea, vomiting or indigestion.",
    "Cardiovascular": "Denies chest pain.",
    "HEENT": "Denies blurry vision, bleeding gums, double vision, earaches or hoarseness.",
}

ROS_COLUMNA_NEW_PATIENT_DEFAULTS: Dict[str, str] = {
    **ROS_13_SYSTEM_DEFAULTS,
    "Neurologic": "No lymphadenopathy.",
}
_ORDERED_COLUMNA_NP_ROS = {
    k: ROS_COLUMNA_NEW_PATIENT_DEFAULTS[k]
    for k in [
        "Constitutional", "Skin", "Head", "Eyes", "Ear, Nose, and Throat",
        "Respiratory", "Cardiovascular", "Gastrointestinal", "Genitourinary",
        "Endocrine", "Musculoskeletal", "Hematologic", "Neurologic", "Psychiatric",
    ]
}


@dataclass(frozen=True)
class TemplateFieldSlot:
    key: str
    label: str
    slot_type: str = "paragraph"  # "paragraph" | "list" | "table_cell" | "placeholder" | "salutation"
    is_list: bool = False
    default_value: str = ""
    table_index: Optional[int] = None
    row_index: Optional[int] = None
    col_index: Optional[int] = None
    placeholder: str = ""
    format_hint: str = ""


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    display_name: str
    filename: str
    title: str
    kind: str  # "clinical_note" | "cost_letter"
    sections: List[str]
    assessment_heading: str = "Diagnostic Assessment"
    ros_defaults: Dict[str, str] = field(default_factory=dict)
    default_pe: str = ""
    default_doctor_id: str = "DC-22380"
    header_fields: Dict[str, str] = field(default_factory=lambda: {
        "patient_name": "Patient Name:",
        "record_number": "Record #:",
        "visit_date": "Date:",
        "dob": "Date of Birth:",
        "doi": "Date of Injury:",
    })
    field_slots: Tuple[TemplateFieldSlot, ...] = field(default_factory=tuple)
    dynamic: bool = False
    empty_section_text: str = ""
    template_sha256: str = ""
    companion_warnings: Tuple[str, ...] = field(default_factory=tuple)

    def path(self, templates_dir: Path = TEMPLATES_DIR) -> Path:
        return templates_dir / self.filename

    def slot_map(self) -> Dict[str, TemplateFieldSlot]:
        return {s.key: s for s in self.field_slots}


_CANONICAL_SECTION_LABELS: Dict[str, str] = {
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
    "diagnostic_assessment": "Diagnostic Assessment",
    "treatment_plan": "Treatment/Plan",
    "salutation": "Salutation",
    "intro_line": "Introduction",
    "conditions": "Conditions",
    "recommendation_and_cost": "Recommendation & Cost",
    "closing_line": "Closing",
}

_SECTION_ALIASES: Dict[str, str] = {
    "chief complaint": "chief_complaint",
    "cc": "chief_complaint",
    "history of present illness": "hpi",
    "hpi": "hpi",
    "hx": "hpi",
    "present illness": "hpi",
    "subjective": "subjective",
    "interval history": "subjective",
    "ov": "subjective",
    "office visit": "subjective",
    "family history": "family_history",
    "fh": "family_history",
    "social history": "social_history",
    "sh": "social_history",
    "past medical history": "pmh",
    "pmh": "pmh",
    "medical history": "pmh",
    "past surgical history": "psh",
    "psh": "psh",
    "surgical history": "psh",
    "medication": "medications",
    "medications": "medications",
    "current medications": "medications",
    "meds": "medications",
    "allergy": "allergies",
    "allergies": "allergies",
    "drug allergies": "allergies",
    "nkda": "allergies",
    "physical exam": "physical_exam",
    "physical examination": "physical_exam",
    "physical examinations": "physical_exam",
    "exam": "physical_exam",
    "pe": "physical_exam",
    "objective": "physical_exam",
    "imaging": "imaging",
    "radiology": "imaging",
    "radiology data": "imaging",
    "radiology review": "imaging",
    "diagnostic data": "imaging",
    "diagnostic assessment": "diagnostic_assessment",
    "diagnostic impression": "diagnostic_assessment",
    "assessment": "diagnostic_assessment",
    "impression": "diagnostic_assessment",
    "diagnosis": "diagnostic_assessment",
    "diagnoses": "diagnostic_assessment",
    "final diagnosis": "diagnostic_assessment",
    "final diagnoses": "diagnostic_assessment",
    "treatment/plan": "treatment_plan",
    "treatment / plan": "treatment_plan",
    "treatment plan": "treatment_plan",
    "plan": "treatment_plan",
    "recommendations": "treatment_plan",
    "imp": "diagnostic_assessment",
}

_HEADER_ALIASES: Dict[str, str] = {
    "patient name": "patient_name",
    "patient": "patient_name",
    "name": "patient_name",
    "record #": "record_number",
    "record number": "record_number",
    "record": "record_number",
    "mrn": "record_number",
    "medical record": "record_number",
    "medical record #": "record_number",
    "medical record number": "record_number",
    "chart #": "record_number",
    "chart number": "record_number",
    "date": "visit_date",
    "visit date": "visit_date",
    "date of service": "visit_date",
    "date of visit": "visit_date",
    "dos": "visit_date",
    "date of birth": "dob",
    "dob": "dob",
    "birth date": "dob",
    "date of injury": "doi",
    "doi": "doi",
    "injury date": "doi",
    "referred": "referred_by",
    "referred by": "referred_by",
    "referring physician": "referred_by",
    "referring provider": "referred_by",
    "referring doctor": "referred_by",
}

_HEADER_KEY_PAT = re.compile(
    r"^(?:patient\s*name|patient|record\s*#?(?:\s*number)?|mrn|medical\s+record(?:\s*#|\s+number)?|"
    r"chart\s*#?|date(?:\s+of\s+(?:birth|injury|service|visit))?|visit\s+date|dos|dob|doi|"
    r"claim\s*#?|case\s*#?|referred(?:\s+by)?|referring\s+(?:physician|provider|doctor)|attending\s+physician|"
    r"provider|physician|age|sex|gender)$",
    re.IGNORECASE,
)

_SIGNATURE_STOP_RE = re.compile(
    r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Spine\s+Surgeon|"
    r"Board\s+Certified|Sincerely|[A-Z]{2,5}/pmt|/pmt|Dictated\s+but|"
    r"(?:Physician|Doctor|Provider)\s+Name\s*:|Electronically\s+signed(?:\s+by)?\s*:|Signature\s*:)",
    re.IGNORECASE,
)

_SALUTATION_RE = re.compile(
    r"^(Dear\s+(?:Mr\.?|Ms\.?|Mrs\.?|Mx\.?|Dr\.?|Sir/Madam|Patient|Mr\./Ms\.)[^:]*[:.]?|To\s+Whom\s+(?:It|This)\s+May\s+Concern\s*:?)$",
    re.IGNORECASE,
)

_HEADER_DATE_LINE_RE = re.compile(
    r"^\s*(?:Date(?:\s+of\s+(?:Birth|Injury|Service|Visit))?|Visit\s+Date|DOS|DOB|DOI)\s*:",
    re.IGNORECASE,
)


def _slugify_key(label: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", (label or "").strip().lower()).strip("_")
    return clean or "field"


def normalize_doctor_id(doctor_id: str) -> str:
    """Map versioned checkpoint names ('DC-22089_clean_v2', 'DC-22089_dora') -> base doctor ID ('DC-22089')."""
    did = (doctor_id or "").strip().upper()
    m = re.match(r"^(DC-\d+)", did)
    return m.group(1) if m else did


def canonical_header_key(label: str) -> str:
    low = re.sub(r"[:\s]+$", "", (label or "").strip().lower())
    low = re.sub(r"\s+", " ", low)
    return _HEADER_ALIASES.get(low, _slugify_key(low))


def canonical_section_key(label: str) -> str:
    low = re.sub(r"[:\s]+$", "", (label or "").strip().lower())
    low = re.sub(r"\s+", " ", low)
    if low in _SECTION_ALIASES:
        return _SECTION_ALIASES[low]
    return _slugify_key(low)


_TAG_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:previous|all|above|prior)|disregard|override|system\s*prompt|"
    r"assistant|jailbreak|pretend|roleplay|output\s+json|fabricate|invent\s+(?:missing|dose))\b",
    re.IGNORECASE,
)


def sanitize_format_hint(raw_rule: str) -> str:
    """Sanitize untrusted template format hints against length, character set, and prompt-injection patterns."""
    s = (raw_rule or "").replace("_", " ")
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"[^A-Za-z0-9 ,.;:/\-()]", "", s)
    s = " ".join(s.split()).strip()[:120]
    if not s or _TAG_INJECTION_RE.search(s):
        return ""
    return s


def parse_placeholder_tag(raw_tag: str) -> Tuple[str, str]:
    """Split 'field__format_rule' placeholder into (clean_field_name, sanitized_format_hint)."""
    tag = (raw_tag or "").strip()
    if "__" in tag:
        field_part, rule_part = tag.split("__", 1)
        return field_part.strip(), sanitize_format_hint(rule_part)
    return tag, ""


def para_full_text(para) -> str:
    """Extract visible XML text in a Paragraph, skipping hidden (<w:vanish/>) and deleted (<w:del>) runs."""
    p_el = getattr(para, "_p", para)
    parts: List[str] = []

    def _walk(node, in_hidden: bool = False) -> None:
        tag = node.tag
        if tag.endswith("}del") or tag.endswith("}commentRangeStart") or tag.endswith("}commentRangeEnd"):
            return
        cur_hidden = in_hidden
        if tag.endswith("}r"):
            rpr = next((ch for ch in node if ch.tag.endswith("}rPr")), None)
            if rpr is not None and any(ch.tag.endswith("}vanish") for ch in rpr):
                cur_hidden = True
        if cur_hidden:
            return
        if tag.endswith("}t") and node.text:
            parts.append(node.text)
        for ch in node:
            _walk(ch, cur_hidden)

    _walk(p_el, False)
    return "".join(parts)


def cell_full_text(cell) -> str:
    """Extract full XML text across paragraphs inside a python-docx table cell."""
    return "\n".join(para_full_text(p) for p in cell.paragraphs if para_full_text(p).strip()).strip()


def _is_list_heading(label: str, key: str) -> bool:
    if key in ("diagnostic_assessment", "conditions"):
        return True
    return bool(re.search(
        r"\b(?:diagnostic\s+(?:assessment|impression)|diagnos(?:es|is)|impressions?|conditions?|problem\s+list)\b",
        label,
        re.IGNORECASE,
    ))


def _is_placeholder_cell_val(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    if re.fullmatch(r"[_\-\s./]+", s):
        return True
    if re.search(r"\{\{[^{}]+\}\}|\[\[[^\[\]]+\]\]|<[^<>]{1,40}>", s):
        return True
    return False


def _default_slots_from_spec(spec_sections: Iterable[str], assessment_heading: str) -> Tuple[TemplateFieldSlot, ...]:
    slots: List[TemplateFieldSlot] = []
    for sk in spec_sections:
        if sk == "ros":
            continue
        lbl = assessment_heading if sk == "diagnostic_assessment" else _CANONICAL_SECTION_LABELS.get(sk, sk.replace("_", " ").title())
        slots.append(TemplateFieldSlot(
            key=sk,
            label=f"{lbl}:",
            slot_type="list" if sk in ("diagnostic_assessment", "conditions") else "paragraph",
            is_list=sk in ("diagnostic_assessment", "conditions"),
        ))
    return tuple(slots)


def _scrub_header_sdt_ins_dates(txt: str, filename: str) -> Tuple[str, int]:
    """Clear stale MM/DD/YYYY dates inside <w:sdt>/<w:ins> on header lines without touching non-date smartTags."""
    is_hdr_file = bool(re.match(r"^word/header\d*\.xml$", filename, re.IGNORECASE))
    total_cleared = 0

    def _clear_t_dates(block_xml: str) -> Tuple[str, int]:
        cnt = 0

        def _t_repl(tm: re.Match[str]) -> str:
            nonlocal cnt
            inner = tm.group(2)
            new_inner, n = re.subn(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", "", inner)
            if n:
                cnt += n
                return f"{tm.group(1)}{new_inner}{tm.group(3)}"
            return tm.group(0)

        out = re.sub(r"(<w:t(?:\s[^>]*)?>)([^<]*)(</w:t>)", _t_repl, block_xml, flags=re.S)
        return out, cnt

    def _scrub_wrappers(xml_chunk: str) -> Tuple[str, int]:
        cnt = 0

        def _wrap_repl(wm: re.Match[str]) -> str:
            nonlocal cnt
            cleaned, n = _clear_t_dates(wm.group(0))
            cnt += n
            return cleaned

        out = re.sub(r"<w:sdt(?:\s[^>]*)?>.*?</w:sdt>", _wrap_repl, xml_chunk, flags=re.S)
        out = re.sub(r"<w:ins(?:\s[^>]*)?>.*?</w:ins>", _wrap_repl, out, flags=re.S)
        return out, cnt

    def _para_repl(pm: re.Match[str]) -> str:
        nonlocal total_cleared
        p_xml = pm.group(0)
        if "<w:sdt" not in p_xml and "<w:ins" not in p_xml:
            return p_xml
        vis = "".join(re.findall(r"<w:t(?:\s[^>]*)?>([^<]*)</w:t>", p_xml, flags=re.S)).strip()
        if is_hdr_file or _HEADER_DATE_LINE_RE.match(vis):
            new_p, n = _scrub_wrappers(p_xml)
            total_cleared += n
            return new_p
        return p_xml

    out_txt = re.sub(r"<w:p(?:\s[^>]*)?>.*?</w:p>", _para_repl, txt, flags=re.S)

    # Also handle table rows where header date label is in cell 0 and <w:sdt>/<w:ins> date is in adjacent cell
    def _row_repl(rm: re.Match[str]) -> str:
        nonlocal total_cleared
        r_xml = rm.group(0)
        if "<w:sdt" not in r_xml and "<w:ins" not in r_xml:
            return r_xml
        tcs = re.findall(r"<w:tc(?:\s[^>]*)?>.*?</w:tc>", r_xml, flags=re.S)
        if not tcs:
            return r_xml
        has_hdr_lbl = any(
            _HEADER_DATE_LINE_RE.match("".join(re.findall(r"<w:t(?:\s[^>]*)?>([^<]*)</w:t>", tc, flags=re.S)).strip())
            for tc in tcs
        )
        if has_hdr_lbl:
            new_r, n = _scrub_wrappers(r_xml)
            total_cleared += n
            return new_r
        return r_xml

    out_txt = re.sub(r"<w:tr(?:\s[^>]*)?>.*?</w:tr>", _row_repl, out_txt, flags=re.S)
    return out_txt, total_cleared


_MAX_DOCX_ENTRIES = 250
_MAX_DOCX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024  # 64 MB
_MAX_DOCX_COMPRESS_RATIO = 100


def validate_docx_archive_safety(raw_bytes: bytes) -> None:
    """Validate that a .docx ZIP archive is well-formed and within safe zip-bomb limits."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zin:
        infos = zin.infolist()
        if len(infos) > _MAX_DOCX_ENTRIES:
            raise ValueError(f"DOCX archive has too many entries ({len(infos)} > {_MAX_DOCX_ENTRIES}).")
        total_uncompressed = 0
        for item in infos:
            total_uncompressed += max(0, int(item.file_size))
            if total_uncompressed > _MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError("DOCX uncompressed content exceeds safety limit.")
            if item.compress_size > 0 and item.file_size > item.compress_size * _MAX_DOCX_COMPRESS_RATIO:
                raise ValueError("DOCX entry compression ratio exceeds safety limit.")


def scrub_docx_template_bytes(raw_bytes: bytes) -> Tuple[bytes, List[str]]:
    """Strip Word <w:smartTag> dates, header <w:sdt>/<w:ins> dates, comments XML, and hidden runs from template XML."""
    validate_docx_archive_safety(raw_bytes)
    notes: List[str] = []
    src = io.BytesIO(raw_bytes)
    dst = io.BytesIO()
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        infos = zin.infolist()
        for item in infos:
            if re.match(r"^word/comments.*\.xml$", item.filename, re.IGNORECASE):
                notes.append(f"Removed comments XML {item.filename}")
                continue
            data = zin.read(item.filename)
            if item.filename.startswith("word/") and item.filename.endswith(".xml"):
                txt = data.decode("utf-8", errors="ignore")
                new_txt, n_sub = re.subn(
                    r"<w:smartTag[^>]*>(?:(?!</w:smartTag>).)*?\b\d{1,2}/\d{1,2}/\d{2,4}\b.*?</w:smartTag>",
                    "",
                    txt,
                    flags=re.S,
                )
                if n_sub:
                    notes.append(f"Removed {n_sub} hardcoded smartTag date(s) in {item.filename}")
                    txt = new_txt
                new_txt_hdr, n_hdr = _scrub_header_sdt_ins_dates(txt, item.filename)
                if n_hdr:
                    notes.append(f"Cleared {n_hdr} stale header SDT/ins date(s) in {item.filename}")
                    txt = new_txt_hdr
                new_txt2, n_del = re.subn(r"<w:del\b[^>]*>.*?</w:del>", "", txt, flags=re.S)
                if n_del:
                    notes.append(f"Removed {n_del} deleted revision(s) in {item.filename}")
                    txt = new_txt2
                new_txt3, n_van = re.subn(r"<w:r\b[^>]*>(?=[^<]*<w:rPr>(?:(?!</w:rPr>).)*?<w:vanish\b).*?</w:r>", "", txt, flags=re.S)
                if n_van:
                    notes.append(f"Removed {n_van} hidden run(s) in {item.filename}")
                    txt = new_txt3
                data = txt.encode("utf-8")
            zout.writestr(item, data)
    return dst.getvalue(), notes


def _iter_unique_row_cells(row) -> List[Tuple[int, object]]:
    seen = set()
    out: List[Tuple[int, object]] = []
    for idx, cell in enumerate(row.cells):
        cid = id(cell._tc)
        if cid in seen:
            continue
        seen.add(cid)
        out.append((idx, cell))
    return out


def _is_style_bold_heading(p) -> bool:
    style = getattr(p, "style", None)
    if style is None:
        return False
    sname = (getattr(style, "name", None) or "").strip()
    if re.match(r"^Heading\s*[1-4]$", sname, re.IGNORECASE):
        return True
    font = getattr(style, "font", None)
    if font is not None and font.bold is True:
        return True
    base = getattr(style, "base_style", None)
    depth = 0
    while base is not None and depth < 4:
        bname = (getattr(base, "name", None) or "").strip()
        if re.match(r"^Heading\s*[1-4]$", bname, re.IGNORECASE):
            return True
        bfont = getattr(base, "font", None)
        if bfont is not None and bfont.bold is True:
            return True
        base = getattr(base, "base_style", None)
        depth += 1
    return False


def _is_bold_or_heading_para(p) -> bool:
    if _is_style_bold_heading(p):
        return True
    non_ws = [r for r in p.runs if (r.text or "").strip()]
    return bool(non_ws and non_ws[0].bold)


def _has_following_body_headings(
    remaining_children: List[object],
    para_map: Dict[object, object],
    table_map: Dict[object, Tuple[int, object]],
) -> bool:
    """Return True if distinct clinical or future-treatment body headings follow in the remaining document."""
    for child in remaining_children:
        if child.tag.endswith("}p") and child in para_map:
            p = para_map[child]
            t = " ".join(para_full_text(p).split()).strip()
            if not t or _SIGNATURE_STOP_RE.match(t):
                continue
            if len(t) <= 80 and _SALUTATION_RE.match(t):
                continue
            if re.match(r"^Review\s+of\s+Systems\s*:?$", t, re.IGNORECASE):
                return True
            for pm in re.finditer(r"(\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\])", t):
                raw_inner = (pm.group(2) or pm.group(3) or "").strip()
                ph_name, _ = parse_placeholder_tag(raw_inner)
                if not _HEADER_KEY_PAT.match(ph_name) and canonical_section_key(ph_name) != "salutation":
                    return True
            bm = re.match(r"^([A-Za-z0-9][A-Za-z0-9 &,/'\-().]{1,140}):\s*(.*)$", t)
            if bm and len(bm.group(1).strip().split()) <= 14 and not re.search(r"\b[a-z]{3,}\.\s+[A-Z]", bm.group(1).strip()):
                lbl = bm.group(1).strip()
                if not _HEADER_KEY_PAT.match(lbl):
                    return True
            if (
                _is_bold_or_heading_para(p)
                and 1 <= len(t.split()) <= 12
                and ":" not in t
                and not t.endswith((".", "!", "?"))
                and ". " not in t
                and not _HEADER_KEY_PAT.match(t)
            ):
                return True
        elif child.tag.endswith("}tbl") and child in table_map:
            _, tbl = table_map[child]
            for row in tbl.rows:
                for _, cell in _iter_unique_row_cells(row):
                    ct = cell_full_text(cell).strip()
                    if not ct or _SIGNATURE_STOP_RE.match(ct):
                        continue
                    clean_lbl = re.sub(r"[:\s]+$", "", ct.splitlines()[0].strip())
                    if clean_lbl and not _HEADER_KEY_PAT.match(clean_lbl) and len(clean_lbl.split()) <= 12:
                        if ct.endswith(":") or any(r.bold for p in cell.paragraphs for r in p.runs) or any(_is_style_bold_heading(p) for p in cell.paragraphs):
                            return True
    return False


def introspect_docx_template(
    docx_path: Path,
    *,
    curated: Optional[TemplateSpec] = None,
) -> TemplateSpec:
    """Inspect any .docx file (paragraphs, tables, placeholders, headers, ROS) into a TemplateSpec."""
    doc = docx.Document(str(docx_path))

    header_fields: Dict[str, str] = {}
    slots: List[TemplateFieldSlot] = []
    seen_slot_keys = set()
    ros_defaults: Dict[str, str] = {}
    title = ""
    is_cost_letter = False
    assessment_heading = curated.assessment_heading if curated else "Diagnostic Assessment"
    default_pe = curated.default_pe if curated else ""
    in_ros = False
    in_body = False
    body_paras_seen = 0

    def _add_header_field(lbl_raw: str) -> None:
        lbl = lbl_raw.strip().rstrip(":") + ":"
        hk = canonical_header_key(lbl)
        header_fields.setdefault(hk, lbl)

    def _add_slot(slot: TemplateFieldSlot) -> None:
        if slot.key in seen_slot_keys:
            return
        seen_slot_keys.add(slot.key)
        slots.append(slot)

    # 1. Inspect page headers for standard/custom header labels
    for sec in doc.sections:
        for hdr in (sec.first_page_header, sec.header, sec.even_page_header):
            for hp in hdr.paragraphs:
                ht = para_full_text(hp).strip()
                m = re.match(r"^([A-Za-z0-9 #/]+?):", ht)
                if m and _HEADER_KEY_PAT.match(m.group(1).strip()):
                    _add_header_field(m.group(1))
            for tbl in hdr.tables:
                for row in tbl.rows:
                    for _, cell in _iter_unique_row_cells(row):
                        ct = cell_full_text(cell)
                        m = re.match(r"^([A-Za-z0-9 #/]+?):", ct)
                        if m and _HEADER_KEY_PAT.match(m.group(1).strip()):
                            _add_header_field(m.group(1))

    # 2. Walk document body blocks (paragraphs & tables) in exact visual order
    para_map = {p._p: p for p in doc.paragraphs}
    table_map = {t._tbl: (ti, t) for ti, t in enumerate(doc.tables)}
    body_children = list(doc.element.body)

    for b_idx, child in enumerate(body_children):
        if child.tag.endswith("}p") and child in para_map:
            p = para_map[child]
            raw_t = para_full_text(p)
            t = " ".join(raw_t.split()).strip()
            if not t:
                continue

            if _SIGNATURE_STOP_RE.match(t):
                in_ros = False
                continue

            if (
                not title
                and body_paras_seen == 0
                and len(t.split()) <= 8
                and not t.endswith(":")
                and not _SALUTATION_RE.match(t)
                and not _HEADER_KEY_PAT.match(t)
                and canonical_section_key(t) not in _CANONICAL_SECTION_LABELS
            ):
                if t.isupper() or _is_bold_or_heading_para(p):
                    title = t
                    if "COST LETTER" in t.upper() and not _has_following_body_headings(body_children[b_idx + 1:], para_map, table_map):
                        is_cost_letter = True
                    continue

            body_paras_seen += 1

            # Salutation detection (Dear Mr./Ms./Dr./Patient or To Whom It/This May Concern)
            if len(t) <= 80 and _SALUTATION_RE.match(t):
                if re.match(r"^to\s+whom\s+(?:it|this)\s+may\s+concern\b", t, re.I) and (
                    is_cost_letter or not _has_following_body_headings(body_children[b_idx + 1:], para_map, table_map)
                ):
                    is_cost_letter = True
                    break
                in_body = True
                _add_slot(TemplateFieldSlot(
                    key="salutation",
                    label=t,
                    slot_type="salutation",
                    is_list=False,
                ))
                continue

            # Placeholders like {{Chief Complaint}} or {{chief_complaint__single_sentence}}
            for pm in re.finditer(r"(\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\])", t):
                ph_raw = pm.group(1)
                raw_inner = (pm.group(2) or pm.group(3) or "").strip()
                ph_name, fmt_hint = parse_placeholder_tag(raw_inner)
                if _HEADER_KEY_PAT.match(ph_name):
                    header_fields.setdefault(canonical_header_key(ph_name), f"{ph_name}:")
                else:
                    sk = canonical_section_key(ph_name)
                    _add_slot(TemplateFieldSlot(
                        key=sk,
                        label=f"{ph_name}:",
                        slot_type="salutation" if sk == "salutation" else "placeholder",
                        is_list=_is_list_heading(ph_name, sk),
                        placeholder=ph_raw,
                        format_hint=fmt_hint,
                    ))
                continue

            # Header field check (both top headers and end-of-document chart fields like Patient Name:)
            hm = re.match(r"^([A-Za-z0-9 #/]+?):\s*(.*)$", t)
            if hm and _HEADER_KEY_PAT.match(hm.group(1).strip()):
                _add_header_field(hm.group(1))
                continue
            if _HEADER_KEY_PAT.match(t):
                _add_header_field(t)
                continue

            # Review of Systems heading
            if re.match(r"^Review\s+of\s+Systems\s*:?$", t, re.IGNORECASE):
                in_body = True
                in_ros = True
                continue

            if in_ros:
                rm = re.match(r"^([A-Za-z,& ]{2,35}):\s*(.*)$", t)
                if rm:
                    sys_lbl = rm.group(1).strip()
                    sys_def = rm.group(2).strip()
                    sk_cand = canonical_section_key(sys_lbl)
                    # Exit ROS if we encounter PMH / PSH / Medications / Allergies / PE
                    if sk_cand in ("pmh", "psh", "medications", "allergies", "physical_exam", "imaging", "diagnostic_assessment", "treatment_plan"):
                        in_ros = False
                    else:
                        ros_defaults[sys_lbl] = sys_def
                        continue
                else:
                    in_ros = False

            # Body labeled heading paragraph: "Work Status: ..." or "Below is the summary of your medical history in my office:"
            bm = re.match(r"^([A-Za-z0-9][A-Za-z0-9 &,/'\-().]{1,140}):\s*(.*)$", t)
            if bm and len(bm.group(1).strip().split()) <= 14 and not re.search(r"\b[a-z]{3,}\.\s+[A-Z]", bm.group(1).strip()):
                in_body = True
                lbl_txt = bm.group(1).strip()
                rest_txt = bm.group(2).strip()
                sk = canonical_section_key(lbl_txt)
                if sk == "diagnostic_assessment":
                    assessment_heading = lbl_txt
                is_list = _is_list_heading(lbl_txt, sk)
                if sk == "physical_exam" and rest_txt and not default_pe:
                    default_pe = rest_txt
                _add_slot(TemplateFieldSlot(
                    key=sk,
                    label=f"{lbl_txt}:",
                    slot_type="list" if is_list else "paragraph",
                    is_list=is_list,
                    default_value=rest_txt if sk == "physical_exam" else "",
                ))
            elif (
                _is_bold_or_heading_para(p)
                and 1 <= len(t.split()) <= 12
                and ":" not in t
                and not t.endswith((".", "!", "?"))
                and ". " not in t
            ):
                # Standalone bold / Heading-style heading without colon
                in_body = True
                sk = canonical_section_key(t)
                if sk == "diagnostic_assessment":
                    assessment_heading = t
                _add_slot(TemplateFieldSlot(
                    key=sk,
                    label=f"{t}:",
                    slot_type="list" if _is_list_heading(t, sk) else "paragraph",
                    is_list=_is_list_heading(t, sk),
                ))

        elif child.tag.endswith("}tbl") and child in table_map:
            t_idx, tbl = table_map[child]
            consumed_cells: set[Tuple[int, int]] = set()
            for r_idx, row in enumerate(tbl.rows):
                cells = _iter_unique_row_cells(row)
                if len(cells) >= 2:
                    # Pair-wise inspection: Column j is label, Column j+1 is blank/placeholder column cell
                    j = 0
                    while j + 1 < len(cells):
                        c_lbl_idx, c_lbl = cells[j]
                        c_val_idx, c_val = cells[j + 1]
                        ltxt = cell_full_text(c_lbl).strip()
                        vtxt = cell_full_text(c_val).strip()
                        clean_lbl = re.sub(r"[:\s]+$", "", ltxt)
                        if (
                            clean_lbl
                            and "\n" not in ltxt
                            and len(clean_lbl.split()) <= 10
                            and (
                                ltxt.endswith(":")
                                or any(r.bold for p in c_lbl.paragraphs for r in p.runs)
                                or any(_is_style_bold_heading(p) for p in c_lbl.paragraphs)
                            )
                            and _is_placeholder_cell_val(vtxt)
                        ):
                            consumed_cells.add((r_idx, c_lbl_idx))
                            consumed_cells.add((r_idx, c_val_idx))
                            if _HEADER_KEY_PAT.match(clean_lbl) and not in_body:
                                _add_header_field(clean_lbl)
                            elif clean_lbl.lower() != "review of systems":
                                in_body = True
                                sk = canonical_section_key(clean_lbl)
                                if sk == "diagnostic_assessment":
                                    assessment_heading = clean_lbl
                                is_list = _is_list_heading(clean_lbl, sk)
                                fmt_hint = ""
                                pm_v = re.search(r"(\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\])", vtxt)
                                if pm_v:
                                    _, fmt_hint = parse_placeholder_tag((pm_v.group(2) or pm_v.group(3) or "").strip())
                                _add_slot(TemplateFieldSlot(
                                    key=sk,
                                    label=f"{clean_lbl}:",
                                    slot_type="table_cell",
                                    is_list=is_list,
                                    table_index=t_idx,
                                    row_index=r_idx,
                                    col_index=c_val_idx,
                                    placeholder=vtxt if ("{{" in vtxt or "[[" in vtxt) else "",
                                    format_hint=fmt_hint,
                                ))
                            j += 2
                            continue
                        j += 1

                # Vertical / stacked table inspection: Row r is label/bold heading -> Row r+1 is blank/placeholder cell in same column
                if r_idx + 1 < len(tbl.rows):
                    next_cells = _iter_unique_row_cells(tbl.rows[r_idx + 1])
                    if len(next_cells) == len(cells):
                        for (c0_idx, c0), (c1_idx, c1) in zip(cells, next_cells):
                            if (r_idx, c0_idx) in consumed_cells or (r_idx + 1, c1_idx) in consumed_cells:
                                continue
                            htxt = cell_full_text(c0).strip()
                            vtxt = cell_full_text(c1).strip()
                            clean_lbl = re.sub(r"[:\s]+$", "", htxt)
                            is_hdr_cell = bool(
                                clean_lbl
                                and "\n" not in htxt
                                and len(clean_lbl.split()) <= 12
                                and not _is_placeholder_cell_val(htxt)
                                and not _SIGNATURE_STOP_RE.match(htxt)
                                and (
                                    htxt.endswith(":")
                                    or any(r.bold for p in c0.paragraphs for r in p.runs)
                                    or any(_is_style_bold_heading(p) for p in c0.paragraphs)
                                )
                            )
                            if is_hdr_cell and _is_placeholder_cell_val(vtxt):
                                consumed_cells.add((r_idx, c0_idx))
                                consumed_cells.add((r_idx + 1, c1_idx))
                                if _HEADER_KEY_PAT.match(clean_lbl) and not in_body:
                                    _add_header_field(clean_lbl)
                                elif clean_lbl.lower() != "review of systems":
                                    in_body = True
                                    sk = canonical_section_key(clean_lbl)
                                    if sk == "diagnostic_assessment":
                                        assessment_heading = clean_lbl
                                    fmt_hint = ""
                                    pm_v = re.search(r"(\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\])", vtxt)
                                    if pm_v:
                                        _, fmt_hint = parse_placeholder_tag((pm_v.group(2) or pm_v.group(3) or "").strip())
                                    _add_slot(TemplateFieldSlot(
                                        key=sk,
                                        label=f"{clean_lbl}:",
                                        slot_type="table_cell",
                                        is_list=_is_list_heading(clean_lbl, sk),
                                        table_index=t_idx,
                                        row_index=r_idx + 1,
                                        col_index=c1_idx,
                                        placeholder=vtxt if ("{{" in vtxt or "[[" in vtxt) else "",
                                        format_hint=fmt_hint,
                                    ))

                # Also inspect single cells that hold salutation, inline "Label:\n____", "Label:", or "{{Placeholder}}"
                for c_idx, cell in cells:
                    if (r_idx, c_idx) in consumed_cells:
                        continue
                    ct = cell_full_text(cell).strip()
                    if not ct:
                        continue
                    if len(ct) <= 80 and _SALUTATION_RE.match(ct):
                        in_body = True
                        _add_slot(TemplateFieldSlot(
                            key="salutation",
                            label=ct,
                            slot_type="salutation",
                            is_list=False,
                            table_index=t_idx,
                            row_index=r_idx,
                            col_index=c_idx,
                        ))
                        continue
                    for pm in re.finditer(r"(\{\{([^{}]+)\}\}|\[\[([^\[\]]+)\]\])", ct):
                        ph_raw = pm.group(1)
                        raw_inner = (pm.group(2) or pm.group(3) or "").strip()
                        ph_name, fmt_hint = parse_placeholder_tag(raw_inner)
                        if _HEADER_KEY_PAT.match(ph_name):
                            header_fields.setdefault(canonical_header_key(ph_name), f"{ph_name}:")
                        else:
                            sk = canonical_section_key(ph_name)
                            _add_slot(TemplateFieldSlot(
                                key=sk,
                                label=f"{ph_name}:",
                                slot_type="table_cell",
                                is_list=_is_list_heading(ph_name, sk),
                                table_index=t_idx,
                                row_index=r_idx,
                                col_index=c_idx,
                                placeholder=ph_raw,
                                format_hint=fmt_hint,
                            ))
                    lines = [ln.strip() for ln in ct.splitlines() if ln.strip()]
                    inline_lbl = None
                    if len(lines) >= 2:
                        lm0 = re.match(r"^([A-Za-z0-9 #/&,/'\-()]{2,80}):\s*$", lines[0])
                        if lm0 and all(_is_placeholder_cell_val(ln) for ln in lines[1:]):
                            inline_lbl = lm0.group(1).strip()
                    else:
                        cm = re.match(r"^([A-Za-z0-9 #/&,/'\-()]{2,80}):\s*(?:[_\-./]+)?$", ct)
                        if cm:
                            inline_lbl = cm.group(1).strip()
                    if inline_lbl:
                        if _SIGNATURE_STOP_RE.match(f"{inline_lbl}:"):
                            continue
                        if _HEADER_KEY_PAT.match(inline_lbl):
                            _add_header_field(inline_lbl)
                        elif len(inline_lbl.split()) <= 12 and inline_lbl.lower() != "review of systems":
                            in_body = True
                            sk = canonical_section_key(inline_lbl)
                            if sk == "diagnostic_assessment":
                                assessment_heading = inline_lbl
                            if sk not in seen_slot_keys:
                                _add_slot(TemplateFieldSlot(
                                    key=sk,
                                    label=f"{inline_lbl}:",
                                    slot_type="table_cell",
                                    is_list=_is_list_heading(inline_lbl, sk),
                                    table_index=t_idx,
                                    row_index=r_idx,
                                    col_index=c_idx,
                                ))

    docx_sha = hashlib.sha256(docx_path.read_bytes()).hexdigest()

    if curated is not None:
        # Enrich curated spec with ALL discovered slots & sections from the actual .docx on disk
        merged_slots: List[TemplateFieldSlot] = []
        merged_sections: List[str] = list(curated.sections)
        disc_map = {s.key: s for s in slots}
        for cs in _default_slots_from_spec(curated.sections, curated.assessment_heading):
            merged_slots.append(disc_map.get(cs.key, cs))
        for ds in slots:
            if ds.key not in curated.sections and ds.key != "imaging":
                merged_slots.append(ds)
                if ds.key not in merged_sections:
                    merged_sections.append(ds.key)
        base_spec = TemplateSpec(
            template_id=curated.template_id,
            display_name=curated.display_name,
            filename=curated.filename,
            title=curated.title,
            kind=curated.kind,
            sections=merged_sections,
            assessment_heading=curated.assessment_heading,
            ros_defaults=curated.ros_defaults,
            default_pe=curated.default_pe,
            default_doctor_id=curated.default_doctor_id,
            header_fields=header_fields or curated.header_fields,
            field_slots=tuple(merged_slots),
            dynamic=False,
            template_sha256=docx_sha,
        )
        return _apply_companion_metadata(base_spec, docx_path)

    # Dynamic newly discovered .docx template
    stem = docx_path.stem
    tid = _slugify_key(stem)
    if is_cost_letter:
        sec_list = ["salutation", "intro_line", "conditions", "recommendation_and_cost", "closing_line"]
        slots = [TemplateFieldSlot(key=s, label=_CANONICAL_SECTION_LABELS[s], slot_type="list" if s == "conditions" else "paragraph", is_list=(s == "conditions")) for s in sec_list]
    else:
        sec_list = [s.key for s in slots]
        if ros_defaults and "ros" not in sec_list:
            # Place 'ros' right before pmh/medications/physical_exam if present
            ins = next((i for i, k in enumerate(sec_list) if k in ("pmh", "psh", "medications", "allergies", "physical_exam")), len(sec_list))
            sec_list.insert(ins, "ros")
        is_letter_or_custom = (
            "salutation" in sec_list
            or any(
                k.startswith("below_is_") or k.startswith("summary_of_") or k.startswith("estimated_") or "letter" in (title or "").lower() or "letter" in stem.lower()
                for k in sec_list
            )
            or not any(k in {"chief_complaint", "hpi", "subjective", "physical_exam", "ros"} for k in sec_list)
        )
        if not is_letter_or_custom and "imaging" not in sec_list:
            ins_img = next((i for i, k in enumerate(sec_list) if k in ("diagnostic_assessment", "treatment_plan")), len(sec_list))
            sec_list.insert(ins_img, "imaging")
            slots.append(TemplateFieldSlot(key="imaging", label="Imaging:", slot_type="paragraph"))

    # Infer default doctor affinity from filename and non-empty tail signature lines
    tail_non_empty = [para_full_text(p) for p in doc.paragraphs if para_full_text(p).strip()][-15:]
    full_low = (stem + " " + " ".join(tail_non_empty)).lower()
    def_doc = "DC-22089" if ("columna" in full_low or "roush" in full_low) else (
        "DC-22380" if "highsmith" in full_low else "DC-22248"
    )

    dyn_spec = TemplateSpec(
        template_id=tid,
        display_name=stem.replace("_", " "),
        filename=docx_path.name,
        title=title or stem.upper(),
        kind="cost_letter" if is_cost_letter else "clinical_note",
        sections=sec_list,
        assessment_heading=assessment_heading,
        ros_defaults=ros_defaults,
        default_pe=default_pe,
        default_doctor_id=def_doc,
        header_fields=header_fields or TemplateSpec.__dataclass_fields__["header_fields"].default_factory(),
        field_slots=tuple(slots),
        dynamic=True,
        template_sha256=docx_sha,
    )
    return _apply_companion_metadata(dyn_spec, docx_path)


def _apply_companion_metadata(spec: TemplateSpec, docx_path: Path) -> TemplateSpec:
    """Load optional sibling <template>.json after verifying template_sha256 and slot parity."""
    meta_path = docx_path.with_suffix(".json")
    if not meta_path.is_file():
        return spec
    warnings: List[str] = []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Companion metadata root must be a JSON object.")
    except Exception as exc:
        logger.warning("Ignoring invalid companion metadata %s: %s", meta_path, exc)
        return TemplateSpec(**{**spec.__dict__, "companion_warnings": (f"invalid_companion_json: {exc}",)})

    exp_sha = str(meta.get("template_sha256") or "").strip().lower()
    if exp_sha and exp_sha != spec.template_sha256.lower():
        msg = f"companion_json_sha_mismatch: expected {exp_sha[:12]} got {spec.template_sha256[:12]}"
        logger.warning("%s in %s", msg, meta_path)
        return TemplateSpec(**{**spec.__dict__, "companion_warnings": (msg,)})

    slot_keys = {sl.key for sl in spec.field_slots}
    raw_hints = meta.get("field_hints") or {}
    if isinstance(raw_hints, dict):
        unknown = sorted(set(raw_hints.keys()) - slot_keys)
        if unknown:
            msg = f"companion_json_slot_mismatch: unknown slot keys {unknown}"
            logger.warning("%s in %s", msg, meta_path)
            return TemplateSpec(**{**spec.__dict__, "companion_warnings": (msg,)})

    raw_lists = meta.get("is_list_overrides") or {}
    updated_slots: List[TemplateFieldSlot] = []
    for sl in spec.field_slots:
        hint = sanitize_format_hint(str(raw_hints.get(sl.key, ""))) if isinstance(raw_hints, dict) and sl.key in raw_hints else sl.format_hint
        is_l = bool(raw_lists[sl.key]) if isinstance(raw_lists, dict) and sl.key in raw_lists else sl.is_list
        updated_slots.append(TemplateFieldSlot(
            key=sl.key,
            label=sl.label,
            slot_type="list" if is_l else sl.slot_type,
            is_list=is_l,
            default_value=sl.default_value,
            table_index=sl.table_index,
            row_index=sl.row_index,
            col_index=sl.col_index,
            placeholder=sl.placeholder,
            format_hint=hint,
        ))

    empty_txt = ""
    if "empty_section_text" in meta:
        empty_txt = sanitize_format_hint(str(meta.get("empty_section_text") or ""))[:40]

    return TemplateSpec(
        template_id=spec.template_id,
        display_name=spec.display_name,
        filename=spec.filename,
        title=spec.title,
        kind=spec.kind,
        sections=spec.sections,
        assessment_heading=spec.assessment_heading,
        ros_defaults=spec.ros_defaults,
        default_pe=spec.default_pe,
        default_doctor_id=spec.default_doctor_id,
        header_fields=spec.header_fields,
        field_slots=tuple(updated_slots),
        dynamic=spec.dynamic,
        empty_section_text=empty_txt,
        template_sha256=spec.template_sha256,
        companion_warnings=tuple(warnings),
    )


TEMPLATES: Dict[str, TemplateSpec] = {
    "connecticut_followup_tel": TemplateSpec(
        template_id="connecticut_followup_tel",
        display_name="Connecticut Followup Telephone Note",
        filename="CONNECTICUT FOLLOWUP TELEPHONE NOTE.docx",
        title="FOLLOWUP TELEPHONE NOTE",
        kind="clinical_note",
        sections=[
            "subjective", "ros", "pmh", "psh", "medications", "allergies",
            "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Assessment",
        ros_defaults=ROS_13_SYSTEM_DEFAULTS,
        default_doctor_id="DC-22380",
    ),
    "connecticut_followup": TemplateSpec(
        template_id="connecticut_followup",
        display_name="Connecticut Followup Note",
        filename="CONNECTICUT FOLLOWUP NOTE.docx",
        title="FOLLOWUP NOTE",
        kind="clinical_note",
        sections=[
            "subjective", "ros", "pmh", "psh", "medications", "allergies",
            "physical_exam", "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Assessment",
        ros_defaults=ROS_13_SYSTEM_DEFAULTS,
        default_doctor_id="DC-22380",
    ),
    "carolina_new_patient": TemplateSpec(
        template_id="carolina_new_patient",
        display_name="Carolina New Patient Evaluation",
        filename="CAROLINA NEW PATIENT EVALUATION.docx",
        title="NEW PATIENT EVALUATION",
        kind="clinical_note",
        sections=[
            "chief_complaint", "hpi", "social_history", "ros", "pmh", "psh",
            "medications", "allergies", "physical_exam", "imaging",
            "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Assessment",
        ros_defaults=ROS_13_SYSTEM_DEFAULTS,
        default_pe=(
            "General:  The patient is a well-nourished and well-developed male/female who presents today "
            "for evaluation.  Vital Signs:  Stable.  Afebrile.  Height is _____ feet _____ inches and "
            "weight is _____ pounds.  HEENT:  Head is normocephalic.  Neck:  Supple.  Chest:  Nontender.  "
            "Cardiovascular:  Regular.  Abdomen:  Nontender.  Neurological:  Cranial nerves II through XII "
            "are grossly intact.  Musculoskeletal:  Reveals 5/5 strength throughout.  Deep tendon reflexes "
            "are 2/4 throughout.  Negative Hoffmann.  Negative clonus.  Negative Babinski sign.  "
            "Sensation is intact to pinprick and light touch throughout."
        ),
        default_doctor_id="DC-22380",
    ),
    "connecticut_surgical_cost": TemplateSpec(
        template_id="connecticut_surgical_cost",
        display_name="Surgical Cost Letter",
        filename="CONNECTICUT SURGICAL COST LETTER.docx",
        title="SURGICAL COST LETTER",
        kind="cost_letter",
        sections=["salutation", "intro_line", "conditions", "recommendation_and_cost", "closing_line"],
        assessment_heading="Conditions",
        default_doctor_id="DC-22089",
    ),
    "columna_followup": TemplateSpec(
        template_id="columna_followup",
        display_name="Columna Followup Note (Roush)",
        filename="Followup Note template - Columna.docx",
        title="FOLLOWUP NOTE",
        kind="clinical_note",
        sections=[
            "subjective", "ros", "medications", "allergies",
            "physical_exam", "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Impression",
        ros_defaults=ROS_COLUMNA_FOLLOWUP_DEFAULTS,
        default_doctor_id="DC-22089",
    ),
    "columna_new_patient": TemplateSpec(
        template_id="columna_new_patient",
        display_name="Columna New Patient Evaluation (Roush)",
        filename="New Patient Evaluation Template - Columna.docx",
        title="PATIENT EVALUATION",
        kind="clinical_note",
        sections=[
            "chief_complaint", "hpi", "family_history", "social_history", "ros",
            "pmh", "psh", "allergies", "medications", "physical_exam",
            "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Impression",
        ros_defaults=_ORDERED_COLUMNA_NP_ROS,
        default_doctor_id="DC-22089",
    ),
}


@lru_cache(maxsize=64)
def _cached_introspect(resolved_path: str, mtime_ns: int, meta_mtime_ns: int, curated_id: str) -> TemplateSpec:
    p = Path(resolved_path)
    curated = TEMPLATES.get(curated_id) if curated_id else None
    return introspect_docx_template(p, curated=curated)


def discover_templates(templates_dir: Path = TEMPLATES_DIR) -> Dict[str, TemplateSpec]:
    """Return all curated + dynamically discovered .docx templates in templates_dir."""
    discovered_by_name: Dict[str, TemplateSpec] = {}
    by_filename: Dict[str, TemplateSpec] = {spec.filename.lower(): spec for spec in TEMPLATES.values()}

    if templates_dir.is_dir():
        for p in sorted(templates_dir.glob("*.docx")):
            if p.name.startswith("~$"):
                continue
            curated = by_filename.get(p.name.lower())
            meta_p = p.with_suffix(".json")
            meta_mtime = meta_p.stat().st_mtime_ns if meta_p.is_file() else 0
            try:
                spec = _cached_introspect(str(p.resolve()), p.stat().st_mtime_ns, meta_mtime, curated.template_id if curated else "")
            except Exception as exc:
                logger.warning("Failed to introspect template %s: %s", p, exc)
                spec = curated or TemplateSpec(
                    template_id=_slugify_key(p.stem),
                    display_name=p.stem,
                    filename=p.name,
                    title=p.stem.upper(),
                    kind="clinical_note",
                    sections=["subjective", "medications", "allergies", "physical_exam", "imaging", "diagnostic_assessment", "treatment_plan"],
                    dynamic=True,
                )
            if curated is None and spec.template_id in TEMPLATES:
                spec = TemplateSpec(**{**spec.__dict__, "template_id": f"{spec.template_id}_custom"})
            discovered_by_name[spec.template_id] = spec

    # Preserve curated order first, then append newly uploaded/discovered clinic templates
    registry: Dict[str, TemplateSpec] = {}
    for tid, spec in TEMPLATES.items():
        if tid in discovered_by_name:
            registry[tid] = discovered_by_name[tid]
        else:
            registry[tid] = TemplateSpec(
                template_id=spec.template_id,
                display_name=spec.display_name,
                filename=spec.filename,
                title=spec.title,
                kind=spec.kind,
                sections=spec.sections,
                assessment_heading=spec.assessment_heading,
                ros_defaults=spec.ros_defaults,
                default_pe=spec.default_pe,
                default_doctor_id=spec.default_doctor_id,
                header_fields=spec.header_fields,
                field_slots=_default_slots_from_spec(spec.sections, spec.assessment_heading),
                dynamic=False,
            )
    for tid, spec in discovered_by_name.items():
        if tid not in registry:
            registry[tid] = spec
    return registry


def list_templates(templates_dir: Path = TEMPLATES_DIR) -> List[Dict[str, object]]:
    reg = discover_templates(templates_dir)
    out: List[Dict[str, object]] = []
    for spec in reg.values():
        out.append({
            "template_id": spec.template_id,
            "display_name": spec.display_name,
            "filename": spec.filename,
            "title": spec.title,
            "kind": spec.kind,
            "available": spec.path(templates_dir).is_file(),
            "sections": spec.sections,
            "header_fields": list(spec.header_fields.keys()),
            "ros_subsystems": list(spec.ros_defaults.keys()),
            "dynamic": spec.dynamic,
        })
    return out


def get_template(template_id: str, templates_dir: Path = TEMPLATES_DIR) -> TemplateSpec:
    reg = discover_templates(templates_dir)
    if template_id in reg:
        return reg[template_id]
    slug = _slugify_key(template_id)
    if slug in reg:
        return reg[slug]
    raise KeyError(f"Unknown template_id '{template_id}'. Available: {list(reg)}")


def select_best_template(
    transcript: str,
    doctor_id: str = "",
    templates_dir: Path = TEMPLATES_DIR,
) -> str:
    """Heuristically pick the highest-matching template in templates_dir for dictated content + doctor."""
    reg = {k: v for k, v in discover_templates(templates_dir).items() if v.path(templates_dir).is_file()}
    if not reg:
        return "connecticut_followup_tel"

    low = (transcript or "").lower()
    base_doc = normalize_doctor_id(doctor_id)

    has_future_letter_cues = bool(
        re.search(
            r"(?:dear\s+(?:mr|ms|mrs|mx|dr)\b|estimated\s+future\s+treatment|summary\s+of\s+(?:your|the)\s+(?:medical\s+)?history|final\s+diagnos(?:es|is))",
            low,
        )
    )
    is_cost = bool(
        re.search(r"surgical\s+cost\s+letter", low)
        or (
            not has_future_letter_cues
            and (
                re.search(r"(?:to\s+whom\s+(?:it|this)\s+may\s+concern|surgical\s+cost|estimated\s+cost|cost\s+estimate)", low)
                or (
                    re.search(r"\$\s*\d[\d,]{3,}", low)
                    and re.search(r"\b(?:cost\s+letter|global\s+(?:fee|estimated)|surgery\s+cost|procedure\s+cost|estimation)\b", low)
                )
            )
        )
    )
    is_new_eval = bool(re.search(r"(?:chief\s+complaint|history\s+of\s+present\s+illness|family\s+history|social\s+history|new\s+patient\s+evaluation)", low))
    is_tel = bool(re.search(r"(?:telephone\s+(?:note|conversation|encounter)|spoke\s+(?:with|to)\s+the\s+patient\s+via\s+telephone)", low))
    has_pe = bool(re.search(r"(?:physical\s+exam(?:ination)?|alert,?\s+well|heent|trachea|normocephalic|vital\s+signs|brachioradialis)", low))
    has_followup = bool(re.search(r"(?:\bfollowup\b|\bfollow-up\b|\breturns\s+today\b|\bsubjective\b)", low))

    preferred_tie = sorted(reg.keys(), key=lambda k: (1 if reg[k].dynamic else 0, k))[0]
    best_id = "connecticut_followup" if "connecticut_followup" in reg else preferred_tie
    best_score = -1e9

    for tid, spec in reg.items():
        score = 0.0
        if is_cost and spec.kind == "cost_letter":
            score += 50.0
        elif not is_cost and spec.kind == "cost_letter":
            score -= 50.0

        sec_set = set(spec.sections)
        is_letter_tpl = (
            spec.kind == "clinical_note"
            and (
                "salutation" in sec_set
                or "letter" in spec.title.lower()
                or "letter" in tid
                or "future_treatment" in tid
            )
        )
        if has_future_letter_cues:
            if is_letter_tpl:
                score += 35.0
            elif "followup" in tid or "followup" in spec.title.lower():
                score -= 10.0

        if is_new_eval and ("new_patient" in tid or "evaluation" in spec.title.lower()):
            score += 20.0
        if is_tel and ("tel" in tid or "telephone" in spec.title.lower()):
            score += 20.0
        if not is_new_eval and has_followup and ("followup" in tid or "followup" in spec.title.lower()):
            score += 12.0

        if base_doc and spec.default_doctor_id == base_doc:
            score += 8.0

        # Section overlap between transcript cues and template slots
        if has_pe:
            score += 6.0 if "physical_exam" in sec_set else -12.0
        if "family history" in low:
            score += 8.0 if "family_history" in sec_set else -6.0
        if "social history" in low:
            score += 8.0 if "social_history" in sec_set else -6.0
        if "chief complaint" in low:
            score += 6.0 if "chief_complaint" in sec_set else -4.0

        if "salutation" in sec_set and spec.kind == "clinical_note" and re.search(r"(?:\bdear\s+(?:mr|ms|mrs|mx|dr)\b|\bto\s+whom\s+(?:it|this)\s+may\s+concern\b)", low):
            score += 10.0
        if spec.assessment_heading and spec.assessment_heading.lower() in low:
            score += 6.0
        if "estimated future treatment" in low and (
            "future" in tid or any("estimated future treatment" in sl.label.lower() for sl in spec.field_slots)
        ):
            score += 10.0
        if "summary of your" in low and any("summary of" in sl.label.lower() for sl in spec.field_slots):
            score += 8.0

        for slot in spec.field_slots:
            lbl_clean = slot.label.rstrip(":").strip().lower()
            if len(lbl_clean) >= 4 and lbl_clean in low:
                score += 4.0

        if score > best_score:
            best_score = score
            best_id = tid

    return best_id


def get_doctor_signature(
    doctor_id: str,
    template_id: Optional[str] = None,
    templates_dir: Path = TEMPLATES_DIR,
    dictating_provider: Optional[str] = None,
) -> DoctorSignature:
    prov_override = (dictating_provider or "").strip()
    did = normalize_doctor_id(doctor_id)
    base_sig: Optional[DoctorSignature] = DOCTOR_SIGNATURES.get(did)
    if base_sig is None and template_id and template_id != "auto":
        try:
            spec = get_template(template_id, templates_dir=templates_dir)
            base_sig = DOCTOR_SIGNATURES.get(spec.default_doctor_id)
        except KeyError:
            pass
    if base_sig is None:
        base_sig = DOCTOR_SIGNATURES["GENERAL"]
    if prov_override:
        initials = "".join(w[0].upper() for w in re.findall(r"[A-Za-z]+", prov_override) if w.upper() not in {"MD", "DO", "FACS", "DR"})[:4]
        return DoctorSignature(
            doctor_id=base_sig.doctor_id,
            name_line=prov_override,
            credential_line=base_sig.credential_line,
            dictation_initials=f"{initials}/pmt" if initials else base_sig.dictation_initials,
            proofread_line=base_sig.proofread_line,
        )
    return base_sig
