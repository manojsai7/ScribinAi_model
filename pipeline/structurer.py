"""
pipeline/structurer.py: Stage 6B PHI-minimized AWS Bedrock template placement, verification & fallback.

Responsibilities:
  1. Extracts & redacts opening patient identity headers (colon 'Patient Name:', spoken
     'Patient Name is ..., Medicare <ID>', or '<First>, last name <Last>, today's date <Date>')
     before calling AWS Bedrock and re-hydrates them locally afterwards.
  2. Dynamically builds strict JSON tool-use schemas from ANY curated or uploaded .docx TemplateSpec,
     supporting arbitrary columns/tables, dynamic 'extra_sections', ROS synonym mapping, and
     confidence-gated 'contextual_repairs' traced back to Stage 1-5 low-confidence spans.
  3. Fixes ROS/Plan boundary transitions and avoids over-consuming clinical prose on unpunctuated headers.
  4. Tracks exact US/Global Bedrock regional billing (MODEL_PRICE_PER_1M) and runs a 1-step Stage 7
     closed-loop verification check when coverage < 98%.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pipeline.prior_docs import PriorDocStore, resolve_prior_references
from pipeline.templates_registry import (
    TEMPLATES_DIR,
    TemplateFieldSlot,
    TemplateSpec,
    canonical_section_key,
    get_template,
    select_best_template,
)

DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-haiku-5-5"

# US regional (+10% inference profile premium verified via AWS Cost Explorer) & Global rates per 1M tokens
MODEL_PRICE_PER_1M: Dict[str, Tuple[float, float]] = {
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": (1.10, 5.50),
    "global.anthropic.claude-haiku-4-5-20251001-v1:0": (1.00, 5.00),
    "us.anthropic.claude-haiku-5-5": (0.11, 0.55),
    "global.anthropic.claude-haiku-5-5": (0.10, 0.50),
    "us.amazon.nova-2-lite-v1:0": (0.33, 2.75),
    "global.amazon.nova-2-lite-v1:0": (0.30, 2.50),
    "us.amazon.nova-lite-v1:0": (0.06, 0.24),
    "us.amazon.nova-micro-v1:0": (0.035, 0.14),
}

_ROS_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "general": ("constitutional",),
    "constitutional": ("general",),
    "heent": ("head", "eyes", "ear, nose, and throat"),
    "neuro": ("neurologic",),
    "neurologic": ("neuro",),
    "gi": ("gastrointestinal",),
    "gastrointestinal": ("gi",),
    "gu": ("genitourinary",),
    "genitourinary": ("gu",),
    "cv": ("cardiovascular",),
    "cardiovascular": ("cv",),
    "msk": ("musculoskeletal",),
    "musculoskeletal": ("msk",),
    "psych": ("psychiatric",),
    "psychiatric": ("psych",),
}

_HEADER_EXTRACTION_RE: Dict[str, Tuple[re.Pattern[str], ...]] = {
    "patient_name": (
        re.compile(r"\bPatient\s+Name\s*:\s*([^\n]+?)(?=\s+(?:Record\s*#|MRN|Date(?:\s+of\s+(?:Birth|Injury))?\s*:|$)|[.\n]|$)", re.I),
        re.compile(
            r"\bPatient\s+Name\s+(?:is\s+)?([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){1,3}?)"
            r"(?=\s*(?:,|\.|;|\n|\b(?:is\s+a|was|has|presents|Medical\s+Record|Medicare|Record\s*#|Record\s+Number|MRN|Date(?:\s+of)?|DOB|DOI|Chief\s+Complaint)\b))",
            re.I,
        ),
        re.compile(
            r"^\s*([A-Z][A-Za-z'\-]+),?\s+last\s+name\s+([A-Z][A-Za-z'\-]+)\b",
            re.I,
        ),
        re.compile(
            r"^\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){1,3})\s*[.,;]?\s+"
            r"(?:Medical\s+Record|Record\s*#|MRN|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
            re.I,
        ),
    ),
    "record_number": (
        re.compile(r"\b(?:Medical\s+)?Record\s*(?:#|Number|No\.?)?\s*:\s*([A-Za-z0-9\-]{2,})", re.I),
        re.compile(r"\b(?:Medical\s+Record(?:\s*(?:#|Number|is))?|Record\s*(?:#|Number(?:\s+is)?|is)|MRN\s*(?:#|is)?|Medicare\s*(?:#|Number|is)?)\s*(\d{4,12})\b", re.I),
    ),
    "visit_date": (
        re.compile(r"(?<!of\s)\bDate\s*(?::|\bis\b)\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
        re.compile(r"\btoday'?s\s+date(?:\s+is)?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
        re.compile(r"(?<!of\s)\b(?:Visit\s+Date|Date\s+of\s+(?:Service|Visit))(?:\s*(?::|\bis\b))?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
    ),
    "dob": (
        re.compile(r"\b(?:Date\s+of\s+Birth|DOB)\s*(?::|\bis\b)\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
    ),
    "doi": (
        re.compile(r"\b(?:Date\s+of\s+Injury|DOI)\s*(?::|\bis\b)\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
    ),
    "referred_by": (
        re.compile(r"\bReferred(?:\s+by)?(?:\s*:\s*|\s+put\s+)([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3})(?=[,.;\n]|$)", re.I),
    ),
}

_LEADING_TITLE_RE = re.compile(
    r"^(?:FOLLOWUP(?:\s+TELEPHONE|\s+TELEHEALTH)?\s+NOTE|NEW\s+PATIENT\s+EVALUATION|PATIENT\s+EVALUATION|SURGICAL\s+COST\s+LETTER)\s*",
    re.IGNORECASE,
)
_LEADING_HEADER_FIELDS_RE = re.compile(
    r"^(?:"
    r"Patient\s+Name\s*(?::|\bis\b)\s*(?:(?!(?:Medical\s+Record|Record\s*#?|Medicare|MRN|Date(?:\s+of)?|DOB|DOI|Chief\s+Complaint|Subjective|History|is\s+a\b|was\b|has\b|presents\b|reports\b|returns\b|under\b|PMH\b|MED\b|PSH\b|HX\b|PE\b)\b|[.\n]).)+[.,;]?\s*"
    r"|(?:(?:\[PATIENT_NAME\]|[A-Z][A-Za-z'\-]+),?\s+(?:last\s+name\s+(?:\[PATIENT_NAME\]|[A-Z][A-Za-z'\-]+)[.,;]?\s*)?(?:today'?s\s+date(?:\s+is)?\s*\S+[.,;]?\s*)(?:OV\s*:\s*)?(?:REFERRED\s*:\s*[^.\n,]+[,.\s]*)?)"
    r"|(?:Medical\s+Record|Record\s+Number|Record\s*#?|MRN|Medicare)\s*(?:#|Number|No\.?|is)?\s*:?\s*(?:\[RECORD_ID\]|[A-Za-z0-9\-]{3,})[.,;]?\s*"
    r"|(?:Visit\s+Date|Date(?:\s+of\s+(?:Birth|Injury|Service|Visit))?|DOB|DOI)(?:\s*(?::|\bis\b))?\s*(?:\[DOB\]|\[DOI\]|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})[.,;]?\s*"
    r"|(?:OV\s*:\s*|(?:Referred(?:\s+by)?\s*:\s*(?:(?!(?:PMH|MED|PSH|HX|PE|Chief|History)\b|[.,;\n]).)+[.,;]?\s*))"
    r")+",
    re.IGNORECASE,
)


def strip_header_preamble(text: str) -> str:
    """Strip leading document title and colon/spoken chart identity fields cleanly without over-consuming clinical prose."""
    out = (text or "").lstrip()
    out = _LEADING_TITLE_RE.sub("", out, count=1).lstrip()
    out = _LEADING_HEADER_FIELDS_RE.sub("", out, count=1).lstrip()
    return out


@dataclass
class StructuredDocument:
    template_id: str
    title: str
    header: Dict[str, str]
    sections: Dict[str, Any]
    ros: Dict[str, str]
    provenance: Dict[str, str]
    ros_provenance: Dict[str, str]
    prior_doc_resolutions: List[dict] = field(default_factory=list)
    flags: List[dict] = field(default_factory=list)
    model_id: str = "offline_fallback"
    usage: Dict[str, Any] = field(default_factory=dict)
    apply_template_defaults: bool = True
    contextual_repairs: List[dict] = field(default_factory=list)
    bedrock_error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "template_id": self.template_id,
            "title": self.title,
            "header": self.header,
            "sections": self.sections,
            "ros": self.ros,
            "provenance": self.provenance,
            "ros_provenance": self.ros_provenance,
            "prior_doc_resolutions": self.prior_doc_resolutions,
            "flags": self.flags,
            "model_id": self.model_id,
            "usage": self.usage,
            "apply_template_defaults": self.apply_template_defaults,
            "contextual_repairs": self.contextual_repairs,
            "bedrock_error": self.bedrock_error,
        }


def extract_and_redact_phi(
    text: str,
    patient_meta: Optional[Dict[str, str]] = None,
) -> Tuple[str, Dict[str, str], Dict[str, str]]:
    """Extract header metadata (colon or spoken) and replace PII with neutral placeholders before Bedrock."""
    meta: Dict[str, str] = {
        "patient_name": "",
        "record_number": "",
        "visit_date": "",
        "dob": "",
        "doi": "",
        "referred_by": "",
    }
    asr_found: Dict[str, str] = {}
    for k, patterns in _HEADER_EXTRACTION_RE.items():
        for pat in patterns:
            m = pat.search(text or "")
            if m:
                if k == "patient_name" and m.lastindex and m.lastindex >= 2:
                    raw_nm = f"{m.group(1).strip()} {m.group(2).strip()}"
                else:
                    raw_nm = m.group(1).strip().rstrip(".,;")
                if k == "patient_name":
                    bad_words = {"the", "patient", "this", "is", "was", "has", "had", "reports", "returns", "comes"}
                    if any(w.lower() in bad_words for w in raw_nm.split()):
                        continue
                asr_found[k] = raw_nm
                break

    for k in meta:
        if patient_meta and patient_meta.get(k):
            meta[k] = str(patient_meta[k]).strip()
        elif asr_found.get(k):
            val = asr_found[k]
            if k in ("visit_date", "dob", "doi"):
                val = re.sub(r"(\d{1,2})-(\d{1,2})-(\d{2,4})", r"\1/\2/\3", val)
            meta[k] = val

    if patient_meta:
        for k, v in patient_meta.items():
            if k not in meta and str(v or "").strip():
                meta[k] = str(v).strip()

    redacted = text or ""
    repl_map: Dict[str, str] = {}

    def _mask(key: str, ph: str, word_boundary: bool = False) -> None:
        nonlocal redacted
        auth_val = meta.get(key, "")
        asr_val = asr_found.get(key, "")
        if auth_val:
            repl_map[ph] = auth_val
        elif asr_val:
            repl_map[ph] = asr_val
        for raw_v in (auth_val, asr_val):
            if not raw_v:
                continue
            pat = rf"\b{re.escape(raw_v)}\b" if word_boundary else re.escape(raw_v)
            redacted = re.sub(pat, ph, redacted, flags=re.IGNORECASE)

    _mask("patient_name", "[PATIENT_NAME]", word_boundary=False)
    _mask("record_number", "[RECORD_ID]", word_boundary=True)
    _mask("dob", "[DOB]", word_boundary=False)
    _mask("doi", "[DOI]", word_boundary=False)

    return redacted, meta, repl_map


def _rehydrate_value(val: Any, repl_map: Dict[str, str]) -> Any:
    if isinstance(val, str):
        out = val
        for ph, orig in repl_map.items():
            out = out.replace(ph, orig)
        return out
    if isinstance(val, list):
        return [_rehydrate_value(v, repl_map) for v in val]
    if isinstance(val, dict):
        return {k: _rehydrate_value(v, repl_map) for k, v in val.items()}
    return val


def _build_tool_schema(spec: TemplateSpec) -> dict:
    """Dynamically construct strict Converse JSON tool schema from ANY curated or uploaded TemplateSpec."""
    extra_sec_prop = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "heading": {"type": "string", "description": "Section title, e.g. Past Medical History, Physical Examination, Referred"},
                "content": {"type": "string", "description": "Exact dictated content belonging to this extra section"},
            },
            "required": ["heading", "content"],
        },
        "description": "Dictated sections absent from TARGET TEMPLATE slots so NO clinical content is dropped.",
    }
    repair_prop = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "original": {"type": "string", "description": "Exact span/word from LOW_CONFIDENCE_SPANS or ASR_REVIEW_FLAGS"},
                "replacement": {"type": "string", "description": "Clinically accurate replacement in context"},
                "span_reason": {"type": "string", "description": "Reason/flag name from LOW_CONFIDENCE_SPANS/ASR_REVIEW_FLAGS or 'oov_context'"},
            },
            "required": ["original", "replacement", "span_reason"],
        },
        "description": "ONLY phonetic/real-word ASR errors grounded inside LOW_CONFIDENCE_SPANS or ASR_REVIEW_FLAGS. Return [] if none.",
    }
    hdr_props = {hk: {"type": "string"} for hk in (spec.header_fields or {})}
    hdr_props.setdefault("patient_name", {"type": "string"})
    hdr_props.setdefault("record_number", {"type": "string"})
    hdr_props.setdefault("visit_date", {"type": "string"})
    hdr_props.setdefault("referred_by", {"type": "string"})
    hdr_props.setdefault("dictating_provider", {"type": "string", "description": "Name of dictating/signing physician if explicitly dictated, else ''."})

    if spec.kind == "cost_letter":
        slot_extras = {
            sl.key: {"type": "array" if sl.is_list else "string", **({"items": {"type": "string"}} if sl.is_list else {})}
            for sl in spec.field_slots
            if sl.key not in ("salutation", "intro_line", "conditions", "recommendation_and_cost", "closing_line")
        }
        props = {
            "header_fields": {"type": "object", "properties": hdr_props},
            "salutation": {"type": "string"},
            "intro_line": {"type": "string"},
            "conditions": {"type": "array", "items": {"type": "string"}},
            "recommendation_and_cost": {"type": "string"},
            "closing_line": {"type": "string"},
            **slot_extras,
            "extra_sections": extra_sec_prop,
            "contextual_repairs": repair_prop,
            "provenance": {"type": "object", "additionalProperties": {"type": "string"}},
        }
        req = ["salutation", "intro_line", "conditions", "recommendation_and_cost", "closing_line", "contextual_repairs"]
    else:
        slots = list(spec.field_slots)
        slot_by_key = {s.key: s for s in slots}
        sec_props: Dict[str, Any] = {}
        for sk in spec.sections:
            if sk == "ros":
                continue
            sl: Optional[TemplateFieldSlot] = slot_by_key.get(sk)
            is_list = (sk == "diagnostic_assessment") or (sl is not None and sl.is_list)
            lbl = sl.label.rstrip(":") if sl else sk.replace("_", " ").title()
            if is_list:
                sec_props[sk] = {"type": "array", "items": {"type": "string"}, "description": f"Ordered items for '{lbl}' (one diagnosis/item per element)."}
            else:
                sec_props[sk] = {"type": "string", "description": f"Dictated content for template column/field '{lbl}'."}
        if "imaging" not in sec_props:
            sec_props["imaging"] = {"type": "string", "description": "Radiology/MRI/CT findings if dictated (rendered before Diagnostic Assessment/Impression)."}

        props = {
            "header_fields": {"type": "object", "properties": hdr_props},
            "sections": {"type": "object", "properties": sec_props},
            "extra_sections": extra_sec_prop,
            "ros_overrides": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": f"Only ROS subsystems explicitly dictated/modified. Valid keys: {list(spec.ros_defaults.keys())}",
            },
            "ros_keep_defaults": {"type": "boolean", "description": "True if template ROS defaults/macro should apply for untouched subsystems"},
            "contextual_repairs": repair_prop,
            "provenance": {"type": "object", "additionalProperties": {"type": "string"}},
        }
        req = ["sections", "extra_sections", "ros_overrides", "ros_keep_defaults", "contextual_repairs"]

    return {
        "tools": [
            {
                "toolSpec": {
                    "name": "emit_structured_document",
                    "description": "Emit structured clinical document JSON strictly grounded in the cleaned transcript and prior-doc context.",
                    "inputSchema": {"json": {"type": "object", "properties": props, "required": req}},
                }
            }
        ],
        "toolChoice": {"tool": {"name": "emit_structured_document"}},
    }


def _build_prompts(
    spec: TemplateSpec,
    redacted_transcript: str,
    prior_resolved: List[dict],
    apply_template_defaults: bool,
    low_conf_spans: Optional[List[dict]] = None,
    asr_review_flags: Optional[List[dict]] = None,
) -> Tuple[str, str]:
    system_prompt = (
        "You are a precision clinical documentation structurer.\n"
        "RULES:\n"
        "1. Map EVERY dictated clinical sentence into the exact matching column/field of the TARGET TEMPLATE; if a dictated section does not exist on the target template, place it in 'extra_sections' so NOTHING is dropped.\n"
        "2. ONLY place facts present in CLEANED TRANSCRIPT or RESOLVED PRIOR DOCUMENT SNIPPETS.\n"
        "3. NEVER invent facts, and NEVER alter numbers, pain scores, doses, dates, or laterality unless repairing an explicitly listed token inside LOW_CONFIDENCE_SPANS / ASR_REVIEW_FLAGS (and log every repair in 'contextual_repairs').\n"
        "4. Normalize any residual spoken punctuation cues ('parentheses ... in parentheses' -> '(...)', 'forward slash'/'slash' -> '/', spoken 'periods' -> '.', 'number one / two' -> clean items) and remove dictation commands ('under PMH put', 'next paragraph', 'Same dictation').\n"
        "5. Extract spoken header metadata (visit_date, dob, doi, referred_by, dictating_provider, plus placeholders [PATIENT_NAME]/[RECORD_ID] if spoken) into 'header_fields' rather than clinical body paragraphs.\n"
        "6. Always call emit_structured_document with valid JSON."
    )
    field_guide = [
        f"  - {sl.key} ({'list' if sl.is_list else sl.slot_type}): \"{sl.label}\""
        for sl in spec.field_slots
    ]
    prior_block = json.dumps(prior_resolved, indent=2, ensure_ascii=False) if prior_resolved else "None"
    ros_info = json.dumps(spec.ros_defaults, indent=2, ensure_ascii=False) if spec.ros_defaults else "{}"
    flagged_info = json.dumps(
        {
            "low_conf_spans": (low_conf_spans or [])[:25],
            "asr_review_flags": (asr_review_flags or [])[:25],
        },
        indent=2,
        ensure_ascii=False,
    )

    user_prompt = (
        f"TARGET TEMPLATE: {spec.display_name} ({spec.title}, kind={spec.kind})\n"
        f"HEADER FIELDS: {json.dumps(spec.header_fields, ensure_ascii=False)}\n"
        "BODY FIELD / COLUMN MAP:\n" + ("\n".join(field_guide) if field_guide else f"  sections={spec.sections}") + "\n"
        f"TEMPLATE ROS DEFAULTS ENABLED: {apply_template_defaults}\n"
        f"ROS SUBSYSTEMS & DEFAULTS:\n{ros_info}\n\n"
        f"RESOLVED PRIOR DOCUMENT SNIPPETS:\n{prior_block}\n\n"
        f"LOW_CONFIDENCE_SPANS & ASR_REVIEW_FLAGS (eligible for contextual_repairs):\n{flagged_info}\n\n"
        f"CLEANED TRANSCRIPT:\n{redacted_transcript}\n\n"
        "Instructions:\n"
        "- Do NOT copy the opening '[PATIENT_NAME]' / 'Record [RECORD_ID]' / 'Medicare [RECORD_ID]' greeting into Subjective or Chief Complaint.\n"
        "- For 'header_fields': return '' (empty string) for any header field NOT explicitly stated in CLEANED TRANSCRIPT; NEVER write '<UNKNOWN>', 'N/A', 'None', or repeat the field label name.\n"
        "- Place EVERY clinical sentence from CLEANED TRANSCRIPT into its matching template field (or 'extra_sections' if absent from template).\n"
        "- Convert residual spoken formatting cues ('parentheses X in parentheses', 'slash', 'periods', 'number one') cleanly while preserving exact medical meaning.\n"
        "- For Review of Systems: put ONLY explicitly dictated/modified subsystems in 'ros_overrides'. Leave untouched subsystems out."
    )
    return system_prompt, user_prompt


def _fallback_structure(
    spec: TemplateSpec,
    redacted_transcript: str,
    prior_resolved: List[dict],
    apply_template_defaults: bool,
) -> dict:
    """Deterministic zero-cost placement fallback when Bedrock is disabled/unavailable."""
    body = strip_header_preamble(redacted_transcript) or redacted_transcript.strip()

    if spec.kind == "cost_letter":
        conditions: List[str] = []
        for item in prior_resolved:
            if item.get("section_key") in ("diagnostic_assessment", "full_note") and item.get("content"):
                for ln in str(item["content"]).splitlines():
                    ln_s = ln.strip()
                    if ln_s and not ln_s.lower().startswith("diagnostic"):
                        conditions.append(ln_s)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
        rec_parts = [
            s for s in sents
            if not re.search(r"^(?:to\s+whom|surgical\s+cost|copy\s+(?:and\s+paste)?|if\s+you\s+have\s+any\s+questions)", s, re.I)
        ]
        if not conditions:
            conditions = [s for s in rec_parts if re.search(r"\b(?:disruption|radicular|radiculopathy|pain|impingement|spondylolisthesis|sprain|herniation)\b", s, re.I) and "$" not in s][:6]
            rec_parts = [s for s in rec_parts if s not in conditions]
        return {
            "header_fields": {},
            "salutation": "To Whom It May Concern:",
            "intro_line": "The above-referenced patient is under my care for the following condition:",
            "conditions": conditions,
            "recommendation_and_cost": "  ".join(rec_parts),
            "closing_line": "If you have any other questions, please feel free to contact my office.",
            "extra_sections": [],
            "contextual_repairs": [],
            "provenance": {
                "conditions": "PRIOR_DOC" if prior_resolved else "DICTATED",
                "recommendation_and_cost": "DICTATED",
            },
        }

    slot_by_key = {s.key: s for s in spec.field_slots}
    sections: Dict[str, Any] = {}
    for sk in spec.sections:
        if sk == "ros":
            continue
        sl = slot_by_key.get(sk)
        is_list = (sk == "diagnostic_assessment") or (sl is not None and sl.is_list)
        sections[sk] = [] if is_list else ""
    provenance: Dict[str, str] = {}
    ros_overrides: Dict[str, str] = {}

    heading_map: Dict[str, str] = {
        "chief complaint": "chief_complaint",
        "cc": "chief_complaint",
        "history of present illness": "hpi",
        "hpi": "hpi",
        "hx": "hpi",
        "subjective": "subjective",
        "ov": "subjective",
        "family history": "family_history",
        "social history": "social_history",
        "past medical history": "pmh",
        "pmh": "pmh",
        "past surgical history": "psh",
        "psh": "psh",
        "medications": "medications",
        "med": "medications",
        "meds": "medications",
        "allergies": "allergies",
        "allg": "allergies",
        "physical examination": "physical_exam",
        "physical exam": "physical_exam",
        "pe": "physical_exam",
        "imaging": "imaging",
        "radiology": "imaging",
        "radiology data": "imaging",
        "diagnostic assessment": "diagnostic_assessment",
        "diagnostic impression": "diagnostic_assessment",
        "diagnostic and compression": "diagnostic_assessment",
        "impression": "diagnostic_assessment",
        "imp": "diagnostic_assessment",
        "treatment/plan": "treatment_plan",
        "treatment plan": "treatment_plan",
        "plan": "treatment_plan",
    }
    for sl in spec.field_slots:
        heading_map.setdefault(sl.label.rstrip(":").strip().lower(), sl.key)

    for item in prior_resolved:
        for k, v in (item.get("sections") or {}).items():
            if k in sections and v:
                sections[k] = [ln.strip() for ln in v.splitlines() if ln.strip()] if isinstance(sections[k], list) else v
                provenance[k] = "PRIOR_DOC"

    cur_sec = (
        "chief_complaint" if "chief_complaint" in sections
        else ("subjective" if "subjective" in sections else ("hpi" if "hpi" in sections else next(iter(sections), "subjective")))
    )
    ros_sub_lower = {k.lower(): k for k in spec.ros_defaults.keys()}
    in_ros = False

    short_aliases = sorted(
        (re.escape(k) for k in heading_map if len(k) <= 4 or k == "plan"),
        key=len,
        reverse=True,
    )
    long_headings = sorted(
        (re.escape(k) for k in heading_map if len(k) > 4 and k != "plan"),
        key=len,
        reverse=True,
    )
    short_pat = (
        rf"(?:{'|'.join(short_aliases)})\b\s*(?::|\bis\b|\bnumber\s+(?:one|1)\b|,|\s-\s)"
        if short_aliases
        else r"(?!x)x"
    )
    long_pat = (
        rf"(?:{'|'.join(long_headings)})\b(?:\s*(?::|\bis\b|\bof\b|\binclude[s]?\b|\bnumber\s+(?:one|1)\b|,|\.)|\s+|$)"
        if long_headings
        else r"(?!x)x"
    )
    spoken_hdr_re = re.compile(
        rf"^({short_pat}|{long_pat})\s*(.*)$",
        re.IGNORECASE,
    )

    for chunk in re.split(r"\n+|(?<=[.!?])\s+", body):
        c = chunk.strip()
        if not c:
            continue
        if re.match(r"^(?:copy\s+(?:and\s+paste)?|from\s+(?:the\s+)?(?:previous|earlier)\s+(?:document|doc|note)|this\s+should\s+be\s+a\s+systems\s+macro)", c, re.I):
            continue
        if re.match(r"^Review\s+of\s+Systems\s*:?$", c, re.I):
            in_ros = True
            continue

        hm = re.match(r"^([A-Za-z0-9 &,/'\-]{2,42}):\s*(.*)$", c)
        if hm:
            hdr_key_l = hm.group(1).strip().lower()
            if hdr_key_l in ros_sub_lower:
                orig_ros_k = ros_sub_lower[hdr_key_l]
                ros_val = hm.group(2).strip()
                if ros_val and ros_val != spec.ros_defaults.get(orig_ros_k):
                    ros_overrides[orig_ros_k] = ros_val
                in_ros = True
                continue
            mapped = heading_map.get(hdr_key_l) or canonical_section_key(hdr_key_l)
            in_ros = False
            if mapped in sections:
                cur_sec = mapped
            elif mapped in heading_map.values():
                # Dynamically route to mapped key so extra_sections/renderer can preserve un-slotted sections
                sections.setdefault(mapped, [] if mapped == "diagnostic_assessment" else "")
                cur_sec = mapped
            c = hm.group(2).strip()
            if not c:
                continue

        # Reset ROS mode cleanly when a clinical section heading or clinical prose appears
        sm = spoken_hdr_re.match(c)
        if sm:
            mapped = heading_map.get(sm.group(1).strip().lower())
            if mapped:
                in_ros = False
                if mapped not in sections:
                    sections.setdefault(mapped, [] if mapped == "diagnostic_assessment" else "")
                cur_sec = mapped
                tail = sm.group(2).strip()
                if not tail:
                    continue
                if mapped not in ("pmh", "psh", "medications", "allergies"):
                    c = tail

        if in_ros:
            # Never swallow ordinary non-ROS sentences if no ROS_Subsystem: prefix matched
            in_ros = False

        if re.search(r"\b(?:allergic|allergies|adverse\s+reaction)\b", c, re.I) and "allergies" in sections:
            cur_sec = "allergies"
        elif re.search(r"\b(?:takes?|taking|medications?|ibuprofen|tylenol|rosuvastatin|cymbalta|celebrex|robaxin|diclofenac|percocet|lisinopril)\b", c, re.I) and "medications" in sections and not re.search(r"\badvised\b|\bprescrib", c, re.I):
            cur_sec = "medications"
        elif re.search(r"\b(?:MRI|CT\s+myelogram|x-?ray|radiograph|lordosis|disc\s+height)\b", c, re.I) and "imaging" in sections:
            cur_sec = "imaging"
        elif re.search(r"^(?:Treatment\s*/?\s*Plan\b|Plan\s*[:.]|Number\s+one\b)|(?:\b(?:candidate\s+for|would\s+like\s+to\s+(?:continue|proceed)|schedule\s+(?:the\s+)?procedure|return\s+to\s+(?:the\s+)?office|recommend(?:ed|s|ing)?|follow\s+up\s+in)\b)", c, re.I) and "treatment_plan" in sections:
            cur_sec = "treatment_plan"
        elif re.search(r"\b(?:past\s+medical\s+history)\b", c, re.I) and "pmh" in sections:
            cur_sec = "pmh"
        elif re.search(r"\b(?:past\s+surgical\s+history)\b", c, re.I) and "psh" in sections:
            cur_sec = "psh"
        elif re.search(r"\b(?:PE\s*:|HEENT|PERRLA|EOMI|normocephalic|trachea\s+is\s+midline)\b", c, re.I):
            sections.setdefault("physical_exam", "")
            cur_sec = "physical_exam"

        if isinstance(sections.get(cur_sec), list):
            sections[cur_sec].append(c)
        else:
            sections[cur_sec] = (sections[cur_sec] + "  " + c).strip() if sections.get(cur_sec) else c
        provenance.setdefault(cur_sec, "DICTATED")

    if "chief_complaint" in sections and "hpi" in sections and isinstance(sections["chief_complaint"], str):
        cc_sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", sections["chief_complaint"]) if x.strip()]
        if len(cc_sents) > 1 and not sections["hpi"]:
            sections["chief_complaint"] = cc_sents[0]
            sections["hpi"] = "  ".join(cc_sents[1:])
            provenance["hpi"] = "DICTATED"

    return {
        "header_fields": {},
        "sections": sections,
        "extra_sections": [],
        "ros_overrides": ros_overrides,
        "ros_keep_defaults": apply_template_defaults,
        "contextual_repairs": [],
        "provenance": provenance,
    }


def _invoke_bedrock(
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    tool_cfg: dict,
    region_name: str = "us-east-1",
    profile_name: Optional[str] = None,
) -> Tuple[dict, dict]:
    import boto3

    sess = boto3.Session(profile_name=profile_name, region_name=region_name) if profile_name else boto3.Session(region_name=region_name)
    client = sess.client("bedrock-runtime", region_name=region_name)

    inf_cfg: Dict[str, Any] = {"maxTokens": 3072}
    if "haiku-5" not in model_id.lower() and "claude-5" not in model_id.lower():
        inf_cfg["temperature"] = 0.0

    t0 = time.time()
    try:
        resp = client.converse(
            modelId=model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            toolConfig=tool_cfg,
            inferenceConfig=inf_cfg,
        )
    except Exception as exc:
        if "temperature" in inf_cfg and "temperature" in str(exc).lower():
            inf_cfg.pop("temperature", None)
            resp = client.converse(
                modelId=model_id,
                system=[{"text": system_prompt}],
                messages=[{"role": "user", "content": [{"text": user_prompt}]}],
                toolConfig=tool_cfg,
                inferenceConfig=inf_cfg,
            )
        else:
            raise
    latency_sec = round(time.time() - t0, 3)

    content = resp.get("output", {}).get("message", {}).get("content", [])
    tool_input = None
    for block in content:
        if "toolUse" in block:
            tool_input = block["toolUse"].get("input")
            break
    if not isinstance(tool_input, dict):
        raise ValueError(f"Bedrock model {model_id} did not return structured toolUse JSON: {content}")

    usage_raw = resp.get("usage", {})
    in_tok = int(usage_raw.get("inputTokens", 0))
    out_tok = int(usage_raw.get("outputTokens", 0))
    p_in, p_out = MODEL_PRICE_PER_1M.get(model_id, (0.0, 0.0))
    cost_usd = round((in_tok * p_in + out_tok * p_out) / 1_000_000.0, 6)
    usage = {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_sec": latency_sec,
        "estimated_cost_usd": cost_usd,
        "stop_reason": resp.get("stopReason"),
    }
    return tool_input, usage


def _assemble_structured_doc(
    spec: TemplateSpec,
    structured: dict,
    base_header: Dict[str, str],
    prior_resolved: List[dict],
    flags: List[dict],
    apply_template_defaults: bool,
    model_used: str,
    usage: Dict[str, Any],
    *,
    bedrock_error: Optional[str] = None,
) -> StructuredDocument:
    """Assemble StructuredDocument uniformly with ROS synonym mapping, extra_sections & contextual_repairs."""
    merged_header = dict(base_header)
    llm_hdr = structured.get("header_fields") or {}
    if isinstance(llm_hdr, dict):
        hdr_label_lows = {v.rstrip(":").strip().lower() for v in (spec.header_fields or {}).values()}
        hdr_label_lows |= {"patient name", "record #", "date", "date of birth", "date of injury", "dob", "doi", "referred by", "dictating provider"}
        for hk, hv in llm_hdr.items():
            sval = str(hv or "").strip()
            low_val = sval.rstrip(":").strip().lower()
            if (
                sval
                and not re.fullmatch(r"\[(?:PATIENT_NAME|RECORD_ID|DOB|DOI)\]", sval)
                and not re.fullmatch(r"<?(?:unknown|n/?a|none|not\s+dictated|not\s+mentioned|unspecified)>?", low_val, re.I)
                and low_val not in hdr_label_lows
            ):
                if not merged_header.get(hk):
                    merged_header[hk] = sval

    ctx_repairs = structured.get("contextual_repairs") or []
    if not isinstance(ctx_repairs, list):
        ctx_repairs = []

    raw_extra = structured.get("extra_sections")
    norm_extra: List[dict] = []
    if isinstance(raw_extra, dict):
        norm_extra = [
            {"heading": str(k).strip(), "content": str(v).strip()}
            for k, v in raw_extra.items()
            if str(k).strip() and str(v).strip()
        ]
    elif isinstance(raw_extra, list):
        norm_extra = [
            {"heading": str(it.get("heading") or "").strip(), "content": str(it.get("content") or "").strip()}
            for it in raw_extra
            if isinstance(it, dict) and str(it.get("heading") or "").strip() and str(it.get("content") or "").strip()
        ]

    if spec.kind == "cost_letter":
        sec_map: Dict[str, Any] = {
            "salutation": structured.get("salutation") or "To Whom It May Concern:",
            "intro_line": structured.get("intro_line") or "The above-referenced patient is under my care for the following condition:",
            "conditions": structured.get("conditions") or [],
            "recommendation_and_cost": structured.get("recommendation_and_cost") or "",
            "closing_line": structured.get("closing_line") or "If you have any other questions, please feel free to contact my office.",
        }
        if norm_extra:
            sec_map["extra_sections"] = norm_extra
        prov = {k: str((structured.get("provenance") or {}).get(k, "DICTATED")) for k in sec_map}
        return StructuredDocument(
            template_id=spec.template_id,
            title=spec.title,
            header=merged_header,
            sections=sec_map,
            ros={},
            provenance=prov,
            ros_provenance={},
            prior_doc_resolutions=prior_resolved,
            flags=flags,
            model_id=model_used,
            usage=usage,
            apply_template_defaults=apply_template_defaults,
            contextual_repairs=ctx_repairs,
            bedrock_error=bedrock_error,
        )

    slot_by_key = {s.key: s for s in spec.field_slots}
    raw_secs = structured.get("sections", {}) or {}
    ros_overrides = structured.get("ros_overrides", {}) or {}
    keep_defaults = apply_template_defaults and bool(structured.get("ros_keep_defaults", True))

    final_secs: Dict[str, Any] = {}
    prov: Dict[str, str] = {}
    raw_prov = structured.get("provenance", {}) or {}

    keys_to_fill = list(spec.sections)
    for extra_k, extra_v in raw_secs.items():
        if extra_k != "ros" and extra_k not in keys_to_fill and extra_v:
            keys_to_fill.append(extra_k)

    for sk in keys_to_fill:
        if sk == "ros":
            continue
        sl = slot_by_key.get(sk)
        is_list = (sk == "diagnostic_assessment") or (sl is not None and sl.is_list)
        val = raw_secs.get(sk)
        if is_list:
            items = val if isinstance(val, list) else ([ln.strip() for ln in str(val or "").splitlines() if ln.strip()] if val else [])
            final_secs[sk] = items
            prov[sk] = raw_prov.get(sk, "DICTATED" if items else "NOT_DICTATED")
        else:
            sval = str(val or "").strip()
            if not sval and sk == "physical_exam" and keep_defaults and spec.default_pe:
                sval = spec.default_pe
                prov[sk] = "TEMPLATE_DEFAULT"
            else:
                prov[sk] = raw_prov.get(sk, "DICTATED" if sval else "NOT_DICTATED")
            final_secs[sk] = sval

    if norm_extra:
        final_secs["extra_sections"] = norm_extra
        prov["extra_sections"] = "DICTATED"

    ros_out: Dict[str, str] = {}
    ros_prov: Dict[str, str] = {}
    ovr_lower = {k.strip().lower(): str(v).strip() for k, v in ros_overrides.items() if str(v).strip()}
    for sys_name, default_line in spec.ros_defaults.items():
        sl = sys_name.lower()
        val_found = ovr_lower.get(sl)
        if not val_found:
            for syn in _ROS_SYNONYMS.get(sl, ()):
                if syn in ovr_lower:
                    val_found = ovr_lower[syn]
                    break
        if val_found:
            ros_out[sys_name] = val_found
            ros_prov[sys_name] = "DICTATED"
        elif keep_defaults:
            ros_out[sys_name] = default_line
            ros_prov[sys_name] = "TEMPLATE_DEFAULT"
    prov["ros"] = (
        "DICTATED" if any(v == "DICTATED" for v in ros_prov.values())
        else ("TEMPLATE_DEFAULT" if ros_out else "NOT_DICTATED")
    )

    return StructuredDocument(
        template_id=spec.template_id,
        title=spec.title,
        header=merged_header,
        sections=final_secs,
        ros=ros_out,
        provenance=prov,
        ros_provenance=ros_prov,
        prior_doc_resolutions=prior_resolved,
        flags=flags,
        model_id=model_used,
        usage=usage,
        apply_template_defaults=apply_template_defaults,
        contextual_repairs=ctx_repairs,
        bedrock_error=bedrock_error,
    )


def _merge_usage(u1: dict, u2: dict) -> dict:
    return {
        "input_tokens": int(u1.get("input_tokens", 0)) + int(u2.get("input_tokens", 0)),
        "output_tokens": int(u1.get("output_tokens", 0)) + int(u2.get("output_tokens", 0)),
        "latency_sec": round(float(u1.get("latency_sec", 0.0)) + float(u2.get("latency_sec", 0.0)), 3),
        "estimated_cost_usd": round(float(u1.get("estimated_cost_usd", 0.0)) + float(u2.get("estimated_cost_usd", 0.0)), 6),
        "stop_reason": u2.get("stop_reason") or u1.get("stop_reason"),
        "retries": int(u1.get("retries", 0)),
        "repair_pass": True,
    }


def structure_clinical_transcript(
    cleaned_transcript: str,
    template_id: str,
    *,
    patient_meta: Optional[Dict[str, str]] = None,
    prior_store: Optional[PriorDocStore] = None,
    explicit_prior_doc_id: Optional[str] = None,
    apply_template_defaults: bool = True,
    bedrock_model_id: Optional[str] = DEFAULT_BEDROCK_MODEL,
    use_bedrock: bool = True,
    region_name: str = "us-east-1",
    profile_name: Optional[str] = None,
    doctor_id: str = "",
    templates_dir: Path = TEMPLATES_DIR,
    auto_repair: bool = True,
    low_conf_spans: Optional[List[dict]] = None,
    asr_review_flags: Optional[List[dict]] = None,
) -> StructuredDocument:
    """Run Stage 6A (prior-doc resolution) + Stage 6B (PHI-minimized Bedrock structuring, contextual repair & verify)."""
    resolved_tpl_id = (
        select_best_template(cleaned_transcript, doctor_id=doctor_id, templates_dir=templates_dir)
        if template_id == "auto"
        else template_id
    )
    spec = get_template(resolved_tpl_id, templates_dir=templates_dir)
    redacted_text, header_meta, repl_map = extract_and_redact_phi(cleaned_transcript, patient_meta=patient_meta)

    prior_res: Dict[str, Any] = {"macros": [], "references": [], "resolved": [], "flags": []}
    if prior_store is not None:
        prior_res = resolve_prior_references(
            cleaned_transcript,
            prior_store,
            record_number=header_meta.get("record_number") or None,
            patient_name=header_meta.get("patient_name") or None,
            explicit_doc_id=explicit_prior_doc_id,
        )

    reverse_repl = {orig: ph for ph, orig in repl_map.items()}
    redacted_prior = _rehydrate_value(prior_res["resolved"], reverse_repl)

    model_used = "offline_fallback"
    usage: Dict[str, Any] = {}
    flags = list(prior_res["flags"])
    for af in (asr_review_flags or []):
        if isinstance(af, dict):
            flags.append(dict(af))
    raw_structured: Optional[dict] = None
    bedrock_err: Optional[str] = None

    if use_bedrock and bedrock_model_id and bedrock_model_id != "offline_fallback":
        sys_p, usr_p = _build_prompts(
            spec, redacted_text, redacted_prior, apply_template_defaults,
            low_conf_spans=low_conf_spans, asr_review_flags=asr_review_flags,
        )
        tool_cfg = _build_tool_schema(spec)
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                raw_structured, usage = _invoke_bedrock(
                    bedrock_model_id,
                    sys_p,
                    usr_p,
                    tool_cfg,
                    region_name=region_name,
                    profile_name=profile_name,
                )
                usage["retries"] = attempt
                model_used = bedrock_model_id
                break
            except Exception as exc:
                last_exc = exc
        if raw_structured is None:
            bedrock_err = str(last_exc)
            flags.append({
                "stage": "structurer",
                "action": "flagged",
                "reason": "bedrock_fallback_used",
                "original": bedrock_err,
            })

    if raw_structured is None:
        raw_structured = _fallback_structure(spec, redacted_text, redacted_prior, apply_template_defaults)
        hydrated = _rehydrate_value(raw_structured, repl_map)
        return _assemble_structured_doc(
            spec, hydrated, header_meta, prior_res["resolved"], flags, apply_template_defaults,
            model_used, usage, bedrock_error=bedrock_err,
        )

    cand_doc = _assemble_structured_doc(
        spec, _rehydrate_value(raw_structured, repl_map),
        header_meta, prior_res["resolved"], flags, apply_template_defaults,
        model_used, usage,
    )

    if auto_repair and model_used != "offline_fallback":
        from pipeline.validator import validate_structured_document

        val = validate_structured_document(
            cand_doc, cleaned_transcript, templates_dir=templates_dir, low_conf_spans=low_conf_spans
        )
        uncovered = val.get("uncovered_sentences") or []
        issues = val.get("issues") or []
        if (uncovered and val.get("sentence_coverage_pct", 100.0) < 98.0) or issues:
            redacted_uncovered = _rehydrate_value(uncovered, reverse_repl)
            redacted_issues = _rehydrate_value(issues, reverse_repl)
            repair_prompt = (
                usr_p
                + "\n\nVERIFICATION REPAIR NEEDED:\n"
                + f"Previous candidate JSON had sentence_coverage={val.get('sentence_coverage_pct')}%.\n"
                + f"UNCOVERED TRANSCRIPT SENTENCES TO PLACE WITHOUT ALTERING WORDS:\n{json.dumps(redacted_uncovered, indent=2)}\n"
                + f"ISSUES TO FIX WITHOUT INVENTING FACTS:\n{json.dumps(redacted_issues, indent=2)}\n"
                + f"PREVIOUS JSON:\n{json.dumps(raw_structured, ensure_ascii=False)}\n"
                + "Return the complete corrected document via emit_structured_document placing ALL uncovered dictated sentences into the appropriate template fields (or 'extra_sections')."
            )
            try:
                repaired_raw, u2 = _invoke_bedrock(
                    model_used, sys_p, repair_prompt, tool_cfg,
                    region_name=region_name, profile_name=profile_name,
                )
                rep_doc = _assemble_structured_doc(
                    spec, _rehydrate_value(repaired_raw, repl_map),
                    header_meta, prior_res["resolved"], flags, apply_template_defaults, model_used,
                    _merge_usage(usage, u2),
                )
                rep_val = validate_structured_document(
                    rep_doc, cleaned_transcript, templates_dir=templates_dir, low_conf_spans=low_conf_spans
                )
                if (
                    rep_val.get("sentence_coverage_pct", 0.0) >= val.get("sentence_coverage_pct", 0.0)
                    and len(rep_val.get("issues", [])) <= len(issues)
                ):
                    return rep_doc
                cand_doc.usage = _merge_usage(usage, u2)
            except Exception:
                pass

    return cand_doc
