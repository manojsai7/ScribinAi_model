"""
pipeline/validator.py: Stage 7A clinical faithfulness, contextual-repair & schema validator.

Verifies that structured output from Stage 6B is strictly faithful to the cleaned transcript
(and explicitly resolved prior-document snippets) across ANY curated or dynamically uploaded template:
  1. Clinical values (pain scores, strength grades, spine levels, currency, dates, doses)
     appearing in DICTATED / PRIOR_DOC fields must appear in the grounding text (unless
     explicitly covered by a flagged low-confidence contextual repair).
  2. Laterality (left / right / bilateral) in DICTATED fields must appear in grounding text.
  3. Medication names from medical_lexicon.json in structured fields must appear in grounding text.
  4. Strict contextual_repairs grounding invariant: every contextual repair emitted by Bedrock MUST
     map to an explicit upstream low-confidence span or review flag; unflagged edits to clinical values
     mark status="NEEDS_REVIEW".
  5. Content sentences from cleaned_transcript must land in output sections (default >= 95% coverage).
  6. Schema conformance check against TemplateSpec.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from pipeline.lexicon import DEFAULT_LEXICON_PATH, load_medical_lexicon
from pipeline.structurer import StructuredDocument, strip_header_preamble
from pipeline.templates_registry import TEMPLATES_DIR, get_template

_SCORE_OR_DOSE_RE = re.compile(
    r"\b(?:\d+(?:-\d+)?/10|[0-5][+-]?/5|\$[\d,]+(?:\.\d{2})?|\d+(?:\.\d+)?\s*(?:mg|mcg|ml|cc|units?|degrees?))\b",
    re.IGNORECASE,
)
_SPINE_CODE_RE = re.compile(r"\b[CTLS]\d+(?:-[CTLS]?\d+)+\b", re.IGNORECASE)
_LATERALITY_RE = re.compile(r"\b(?:left|right|bilateral(?:ly)?)\b", re.IGNORECASE)

_NAV_ONLY_RE = re.compile(
    r"^(?:(?:FOLLOWUP(?:\s+TELEPHONE)?\s+NOTE|NEW\s+PATIENT\s+EVALUATION|PATIENT\s+EVALUATION|SURGICAL\s+COST\s+LETTER)|"
    r"(?:Patient\s+Name|Record\s*#|Medical\s+Record|Medicare\s+\d+|Visit\s+Date|Date(?:\s+of\s+(?:Birth|Injury|Service))?|"
    r"To\s+Whom\s+It\s+May\s+Concern|Sincerely|Same\s+dictation)\b|"
    r"(?:copy\s+(?:and\s+paste)?|from\s+(?:the\s+)?(?:previous|earlier)|this\s+should\s+be\s+a\s+systems\s+macro)|"
    r"If\s+you\s+have\s+any\s+(?:other\s+)?questions)",
    re.IGNORECASE,
)


def _norm_grounding(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _value_in_grounding(token: str, grounding_low: str) -> bool:
    tl = token.lower().strip()
    if tl in grounding_low:
        return True
    if tl.startswith("$") and tl.replace(",", "") in grounding_low.replace(",", ""):
        return True
    m = _SPINE_CODE_RE.fullmatch(tl)
    if m:
        parts = tl.split("-")
        if len(parts) == 2 and parts[0][0] == parts[1][0]:
            short = f"{parts[0]}-{parts[1][1:]}"
            if short in grounding_low:
                return True
        if " to ".join(parts) in grounding_low or " through ".join(parts) in grounding_low:
            return True
    return False


def validate_structured_document(
    doc: StructuredDocument,
    cleaned_transcript: str,
    *,
    lexicon_path: Path | str = DEFAULT_LEXICON_PATH,
    min_sentence_coverage: float = 0.95,
    templates_dir: Path = TEMPLATES_DIR,
    low_conf_spans: List[dict] | None = None,
) -> Dict[str, Any]:
    """Validate faithfulness, entity grounding, contextual repairs, sentence coverage, and schema compliance."""
    spec = get_template(doc.template_id, templates_dir=templates_dir)
    issues: List[Dict[str, Any]] = []

    # Collect authorized upstream flagged/low-confidence tokens for contextual_repairs verification
    flagged_tokens_low: Set[str] = set()
    for f in (doc.flags or []):
        orig = str(f.get("original") or "").strip().lower()
        if orig:
            flagged_tokens_low.add(orig)
            flagged_tokens_low.update(re.findall(r"[a-z0-9'\-/]+", orig))
    for sp in (low_conf_spans or []):
        w = str(sp.get("word") or sp.get("text") or sp.get("original") or "").strip().lower()
        if w:
            flagged_tokens_low.add(w)
            flagged_tokens_low.update(re.findall(r"[a-z0-9'\-/]+", w))

    # Contextual repair audit invariant: reject unflagged clinical edits
    approved_repair_repls: Set[str] = set()
    approved_repair_origs: Set[str] = set()
    for cr in (getattr(doc, "contextual_repairs", None) or []):
        if not isinstance(cr, dict):
            continue
        orig = str(cr.get("original") or "").strip()
        rep = str(cr.get("replacement") or cr.get("repaired") or "").strip()
        if not orig or not rep or orig.lower() == rep.lower():
            continue
        orig_toks = set(re.findall(r"[a-z0-9'\-/]+", orig.lower()))
        has_flag_backing = (orig.lower() in flagged_tokens_low) or bool(orig_toks & flagged_tokens_low)
        edits_clinical_number_or_lat = bool(
            _SCORE_OR_DOSE_RE.search(orig) or _SCORE_OR_DOSE_RE.search(rep)
            or _SPINE_CODE_RE.search(orig) or _SPINE_CODE_RE.search(rep)
            or _LATERALITY_RE.search(orig) or _LATERALITY_RE.search(rep)
        )
        if not has_flag_backing or (edits_clinical_number_or_lat and not has_flag_backing):
            issues.append({
                "code": "unflagged_contextual_edit",
                "field": "contextual_repairs",
                "value": f"{orig} -> {rep}",
                "message": f"Bedrock repaired unflagged token '{orig}' -> '{rep}' without upstream low-confidence/ASR flag backing.",
            })
        else:
            approved_repair_repls.add(rep.lower())
            approved_repair_origs.add(orig.lower())
            approved_repair_origs.update(re.findall(r"[a-z0-9'\-/]+", orig.lower()))

    prior_texts = [str(r.get("content", "")) for r in doc.prior_doc_resolutions]
    grounding_raw = "\n".join([cleaned_transcript, *prior_texts, *sorted(approved_repair_repls)])
    grounding_low = _norm_grounding(grounding_raw)

    # Collect ONLY model-placed (non-TEMPLATE_DEFAULT, non-CHART_META) text for fidelity validation
    placed_texts: List[Tuple[str, str]] = []
    for k, v in doc.sections.items():
        if k == "extra_sections":
            for it in (v or []):
                if isinstance(it, dict):
                    h = str(it.get("heading") or "").strip()
                    c = str(it.get("content") or "").strip()
                    if h and c:
                        placed_texts.append((f"extra.{h}", c))
            continue
        if doc.provenance.get(k) in ("TEMPLATE_DEFAULT", "CHART_META", "NOT_DICTATED"):
            continue
        txt = "\n".join(str(x) for x in v) if isinstance(v, list) else str(v or "")
        if txt.strip():
            placed_texts.append((k, txt))
    for sys_k, sys_v in doc.ros.items():
        if doc.ros_provenance.get(sys_k) == "DICTATED" and sys_v.strip():
            placed_texts.append((f"ros.{sys_k}", sys_v))

    checked_values = 0
    for field_name, txt in placed_texts:
        for m in _SCORE_OR_DOSE_RE.finditer(txt):
            checked_values += 1
            val = m.group(0)
            if not _value_in_grounding(val, grounding_low):
                issues.append({
                    "code": "ungrounded_clinical_value",
                    "field": field_name,
                    "value": val,
                    "message": f"Value '{val}' in '{field_name}' was not found in transcript or prior docs.",
                })

        for m in _SPINE_CODE_RE.finditer(txt):
            checked_values += 1
            val = m.group(0)
            if not _value_in_grounding(val, grounding_low):
                issues.append({
                    "code": "ungrounded_spine_level",
                    "field": field_name,
                    "value": val,
                    "message": f"Spine level '{val}' in '{field_name}' was not found in transcript or prior docs.",
                })

        if field_name not in ("salutation", "intro_line", "closing_line"):
            for lat in set(m.group(0).lower() for m in _LATERALITY_RE.finditer(txt)):
                if not re.search(rf"\b{re.escape(lat)}\b", grounding_low):
                    issues.append({
                        "code": "ungrounded_laterality",
                        "field": field_name,
                        "value": lat,
                        "message": f"Laterality '{lat}' in '{field_name}' was not found in transcript or prior docs.",
                    })

    # Medication / drug grounding check
    lex = load_medical_lexicon(str(lexicon_path))
    single_terms = lex.get("single_terms", {})
    drug_suffix_re = re.compile(r"\b[a-z]{4,}(?:statin|prazole|sartan|olol|cillin|mycin|cycline|profen|codone|morphone|pam|lam|pril|dipine|xaban|triptan|mab|nib)\b", re.I)
    for field_name, txt in placed_texts:
        if field_name in ("medications", "allergies", "treatment_plan"):
            flagged_drugs = set()
            for m in drug_suffix_re.finditer(txt):
                drug = m.group(0).lower()
                if drug not in grounding_low and drug not in flagged_drugs:
                    flagged_drugs.add(drug)
                    issues.append({
                        "code": "ungrounded_medication",
                        "field": field_name,
                        "value": m.group(0),
                        "message": f"Medication '{m.group(0)}' in '{field_name}' was not in transcript or prior docs.",
                    })
            for tok in re.findall(r"\b[A-Za-z]{5,}\b", txt):
                tl = tok.lower()
                if tl in single_terms and tl not in grounding_low and tl not in flagged_drugs and field_name in ("medications", "allergies"):
                    flagged_drugs.add(tl)
                    issues.append({
                        "code": "ungrounded_medication",
                        "field": field_name,
                        "value": tok,
                        "message": f"Clinical item '{tok}' in '{field_name}' was not in transcript or prior docs.",
                    })

    # Sentence coverage check: include header metadata, extra section headings, and rendered template labels
    header_joined = " ".join(str(v) for v in (doc.header or {}).values() if v)
    template_labels_joined = " ".join(sl.label for sl in spec.field_slots if sl.key in doc.sections and doc.sections.get(sl.key))
    extra_headings = " ".join(str(it.get("heading") or "") for it in (doc.sections.get("extra_sections") or []) if isinstance(it, dict))
    combined_out_low = _norm_grounding(" ".join([header_joined, template_labels_joined, extra_headings, *(t for _, t in placed_texts)]))
    out_words = set(re.findall(r"[a-z0-9]+", combined_out_low))

    body_only = strip_header_preamble(cleaned_transcript)

    content_sents: List[str] = []
    for raw_s in re.split(r"(?<=[.!?])\s+|\n+", body_only):
        s = raw_s.strip()
        if not s or _NAV_ONLY_RE.match(s):
            continue
        s_clean = re.sub(r"^[A-Za-z/ ]{3,35}:\s*", "", s).strip()
        s_clean = re.sub(
            r"^(?:Chief\s+Complaint|History\s+of\s+Present\s+Illness|Family\s+History|Social\s+History|"
            r"Past\s+Medical\s+History|Past\s+Surgical\s+History|Physical\s+Exam(?:ination)?|"
            r"Diagnostic\s+(?:Assessment|Impression)|Treatment\s*/?\s*Plan)\s+(?:is|of|include[s]?)\s+",
            "",
            s_clean,
            flags=re.IGNORECASE,
        ).strip()
        toks = [t for t in re.findall(r"[a-z0-9]+", s_clean.lower()) if len(t) >= 3]
        if len(toks) >= 3:
            content_sents.append(s_clean)

    covered = 0
    uncovered_sents: List[str] = []
    for s in content_sents:
        toks = [t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) >= 3]
        hit = sum(1 for t in toks if t in out_words) / max(len(toks), 1)
        if hit >= 0.50:
            covered += 1
        else:
            uncovered_sents.append(s)

    coverage_pct = round(100.0 * covered / len(content_sents), 1) if content_sents else 100.0
    if uncovered_sents and (coverage_pct < min_sentence_coverage * 100.0):
        issues.append({
            "code": "dropped_transcript_sentences",
            "field": "coverage",
            "value": f"{len(uncovered_sents)} sentence(s)",
            "message": f"Transcript sentence(s) missing from output: {uncovered_sents[:2]}",
        })

    expected_keys = set(spec.sections) - {"ros"}
    missing_keys = [k for k in expected_keys if k not in doc.sections]
    if missing_keys:
        issues.append({
            "code": "schema_missing_sections",
            "field": "schema",
            "value": str(missing_keys),
            "message": f"Structured output missing template keys: {missing_keys}",
        })

    has_unresolved_flags = any(
        f.get("action") == "flagged"
        and str(f.get("original") or "").strip().lower() not in approved_repair_origs
        for f in doc.flags
    )
    status = "NEEDS_REVIEW" if (issues or has_unresolved_flags) else "PASS"

    return {
        "status": status,
        "issues": issues,
        "checked_values": checked_values,
        "sentence_coverage_pct": coverage_pct,
        "uncovered_sentences": uncovered_sents,
    }
