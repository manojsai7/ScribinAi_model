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
from pipeline.normalize import normalize_header_date
from pipeline.phi_vault import PhiAuditLogger, PhiVault
from pipeline.structurer import StructuredDocument, strip_header_preamble
from pipeline.templates_registry import TEMPLATES_DIR, canonical_section_key, get_template

_TOKEN_SCANNER = PhiVault(audit_logger=PhiAuditLogger(enable_file=False))

_SCORE_OR_DOSE_RE = re.compile(
    r"\b(?:\d+(?:-\d+)?/10|[0-5][+-]?/5|\$[\d,]+(?:\.\d{2})?|\d+(?:\.\d+)?\s*(?:mg|mcg|ml|cc|units?|iu|meq|degrees?))\b",
    re.IGNORECASE,
)
_SPINE_CODE_RE = re.compile(r"\b[CTLS]\d+(?:-[CTLS]?\d+)+\b", re.IGNORECASE)
_LATERALITY_RE = re.compile(r"\b(?:left|right|bilateral(?:ly)?)\b", re.IGNORECASE)

_NAV_ONLY_RE = re.compile(
    r"^(?:(?:FOLLOWUP(?:\s+TELEPHONE)?\s+NOTE|NEW\s+PATIENT\s+EVALUATION|PATIENT\s+EVALUATION|SURGICAL\s+COST\s+LETTER)|"
    r"(?:Patient\s+Name|Record\s*#|Medical\s+Record|Medicare\s+\d+|Visit\s+Date|Date(?:\s+of\s+(?:Birth|Injury|Service))?|"
    r"To\s+Whom\s+(?:It|This)\s+May\s+Concern|Sincerely|Same\s+dictation|"
    r"Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Spine\s+Surgeon|Board\s+Certified|[A-Z]{2,5}/pmt|Dictated\s+but\s+not\s+proof\s*read)\b|"
    r"Dear\s+(?:(?:Mr|Ms|Mrs|Mx|Dr)\.?(?:\s+[A-Za-z0-9_.\[\]'\-]+){0,4}|\[(?:PERSON_\d+|PATIENT_NAME|PATIENT_SURNAME)\])\s*:?$|"
    r"(?:Final\s+Diagnos(?:es|is)|Below\s+is\s+(?:the|your)\s+[^\n:]{5,120}|Work\s+restrictions)\s*:?$|"
    r"(?:\[(?:PATIENT_NAME|PATIENT_SURNAME|RECORD_ID|VISIT_DATE|DOB|DOI|PERSON_\d+|DATE_\d+|ID_\d+)\])|"
    r"(?:copy\s+(?:and\s+paste)?|from\s+(?:the\s+)?(?:previous|earlier)|this\s+should\s+be\s+a\s+systems\s+macro)|"
    r"If\s+you\s+have\s+any\s+(?:other\s+)?questions)",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> List[str]:
    """Split text on newlines and sentence boundaries without splitting on honorifics, degrees, initials, or list numbers."""
    out: List[str] = []
    for raw_line in (text or "").splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", ln) if p.strip()]
        idx = 0
        while idx < len(parts):
            cur = parts[idx]
            while idx + 1 < len(parts) and (
                re.fullmatch(r"\d{1,2}\.", cur)
                or re.search(r"(?:^|\s)(?:Mr|Mrs|Ms|Mx|Dr|Prof|St|vs|approx|No|P\.\s*O)\.$", cur, re.I)
                or re.search(r"(?:^|\s)(?:[A-Z]|M\.D|D\.O|Ph\.D|Jr|Sr)\.$", cur)
            ):
                idx += 1
                cur = f"{cur} {parts[idx]}"
            out.append(cur)
            idx += 1
    return out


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

    for cw in (getattr(spec, "companion_warnings", ()) or ()):
        issues.append({
            "code": "companion_metadata_mismatch",
            "field": "template_metadata",
            "value": str(cw),
            "message": f"Companion template JSON failed verification: {cw}",
        })

    # 0a. Header date validation (reject 4-part slash dates & invalid calendar dates)
    for dk in ("visit_date", "dob", "doi"):
        raw_d = str((doc.header or {}).get(dk) or "").strip()
        if raw_d:
            _, d_ok = normalize_header_date(raw_d, prefer_past=(dk == "dob"))
            if not d_ok:
                issues.append({
                    "code": "malformed_header_date",
                    "field": f"header.{dk}",
                    "value": raw_d,
                    "message": f"Header date '{dk}' has malformed or invalid calendar date '{raw_d}'.",
                })
    for fl in (doc.flags or []):
        if fl.get("reason") == "malformed_header_date":
            fk = str(fl.get("field") or "visit_date")
            if not any(i.get("code") == "malformed_header_date" and i.get("field") == f"header.{fk}" for i in issues):
                issues.append({
                    "code": "malformed_header_date",
                    "field": f"header.{fk}",
                    "value": str(fl.get("original") or fk),
                    "message": f"Header date '{fk}' was malformed or invalid.",
                })

    # 0b. Salutation completeness validation when template defines a salutation slot
    sal_slot = spec.slot_map().get("salutation")
    has_sal_slot = (sal_slot is not None) or ("salutation" in spec.sections)
    if has_sal_slot and spec.kind != "cost_letter":
        sal_val = str((doc.sections or {}).get("salutation") or "").strip()
        if (
            not sal_val
            or (
                not sal_val.lower().startswith(("to whom it may concern", "to whom this may concern"))
                and bool(re.fullmatch(r"Dear\s*(?:(?:Mr|Ms|Mrs|Mx|Dr)\.?)?\s*:?", sal_val, re.I))
            )
        ):
            issues.append({
                "code": "incomplete_salutation",
                "field": "salutation",
                "value": sal_val,
                "message": f"Template requires a salutation but got incomplete value {sal_val!r}.",
            })

    # 0c. Unrehydrated PHI vault placeholder detection (fail-closed)
    unrehydrated = _TOKEN_SCANNER.find_unrehydrated_tokens({
        "header": doc.header,
        "sections": doc.sections,
        "ros": doc.ros,
        "extra_sections": getattr(doc, "extra_sections", None) or (doc.sections or {}).get("extra_sections"),
    })
    if unrehydrated:
        issues.append({
            "code": "unrehydrated_phi_token",
            "field": "phi_rehydration",
            "value": ", ".join(unrehydrated),
            "message": f"Unrehydrated PHI token(s) remained in document: {unrehydrated}",
        })

    # Collect authorized upstream flagged/low-confidence tokens for contextual_repairs verification
    flagged_tokens_low: Set[str] = set()
    for f in (doc.flags or []):
        orig = str(f.get("original") or "").strip().lower().strip(".,;:!?")
        if orig:
            flagged_tokens_low.add(orig)
            flagged_tokens_low.update(re.findall(r"[a-z0-9'\-/]+", orig))
    for sp in (low_conf_spans or []):
        w = str(sp.get("word") or sp.get("text") or sp.get("original") or "").strip().lower().strip(".,;:!?")
        if w:
            flagged_tokens_low.add(w)
            flagged_tokens_low.update(re.findall(r"[a-z0-9'\-/]+", w))

    # Contextual repair audit invariant: reject unflagged clinical edits (stricter for numbers/doses/laterality)
    approved_repair_repls: Set[str] = set()
    approved_repair_origs: Set[str] = set()
    for cr in (getattr(doc, "contextual_repairs", None) or []):
        if not isinstance(cr, dict):
            continue
        orig = str(cr.get("original") or "").strip()
        rep = str(cr.get("replacement") or cr.get("repaired") or "").strip()
        if not orig or not rep or orig.lower() == rep.lower():
            continue
        orig_clean = orig.lower().strip(".,;:!?")
        orig_toks = set(re.findall(r"[a-z0-9'\-/]+", orig_clean))
        has_flag_backing = (orig_clean in flagged_tokens_low) or bool(orig_toks & flagged_tokens_low)
        edits_clinical_number_or_lat = bool(
            _SCORE_OR_DOSE_RE.search(orig) or _SCORE_OR_DOSE_RE.search(rep)
            or _SPINE_CODE_RE.search(orig) or _SPINE_CODE_RE.search(rep)
            or _LATERALITY_RE.search(orig) or _LATERALITY_RE.search(rep)
        )
        strict_clinical_backing = (orig_clean in flagged_tokens_low) or (bool(orig_toks) and orig_toks.issubset(flagged_tokens_low))
        if not has_flag_backing or (edits_clinical_number_or_lat and not strict_clinical_backing):
            issues.append({
                "code": "unflagged_contextual_edit",
                "field": "contextual_repairs",
                "value": f"{orig} -> {rep}",
                "message": (
                    f"Bedrock repaired {'clinical value/laterality ' if edits_clinical_number_or_lat else ''}"
                    f"'{orig}' -> '{rep}' without explicit matching low-confidence/ASR flag backing."
                ),
            })
        else:
            approved_repair_repls.add(rep.lower())
            approved_repair_origs.add(orig_clean)
            approved_repair_origs.update(orig_toks)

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
        if doc.provenance.get(k) in ("TEMPLATE_DEFAULT", "TEMPLATE_EMPTY_POLICY", "CHART_META", "NOT_DICTATED"):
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
                if not re.search(rf"\b{re.escape(drug)}\b", grounding_low) and drug not in flagged_drugs:
                    flagged_drugs.add(drug)
                    issues.append({
                        "code": "ungrounded_medication",
                        "field": field_name,
                        "value": m.group(0),
                        "message": f"Medication '{m.group(0)}' in '{field_name}' was not in transcript or prior docs.",
                    })
            for tok in re.findall(r"\b[A-Za-z]{5,}\b", txt):
                tl = tok.lower()
                if tl in single_terms and not re.search(rf"\b{re.escape(tl)}\b", grounding_low) and tl not in flagged_drugs and field_name in ("medications", "allergies"):
                    flagged_drugs.add(tl)
                    issues.append({
                        "code": "ungrounded_medication",
                        "field": field_name,
                        "value": tok,
                        "message": f"Clinical item '{tok}' in '{field_name}' was not in transcript or prior docs.",
                    })

    # Spoken-section placement cross-check: e.g. 'under HPI put ...' -> target slot must contain those tokens
    for raw_ln in _split_sentences(cleaned_transcript or ""):
        dm = re.match(
            r"^(?:under|in)\s+(?:the\s+)?(HPI|History\s+of\s+Present\s+Illness|Chief\s+Complaint|Subjective|PMH|"
            r"Past\s+Medical\s+History|PSH|Past\s+Surgical\s+History|Medications?|Allergies|Physical\s+Exam(?:ination)?|"
            r"Imaging|Diagnostic\s+(?:Assessment|Impression)|Final\s+Diagnos(?:es|is)|Treatment\s*/?\s*Plan|Plan|Work\s+restrictions)\s+(?:put|place|add)\s+(.+)$",
            raw_ln.strip(),
            re.IGNORECASE,
        )
        if dm:
            sec_k = canonical_section_key(dm.group(1))
            clause_toks = [t for t in re.findall(r"[a-z0-9]+", dm.group(2).lower()) if len(t) >= 4]
            if sec_k in doc.sections and len(clause_toks) >= 2:
                sec_val = doc.sections.get(sec_k)
                sec_txt = "\n".join(str(x) for x in sec_val) if isinstance(sec_val, list) else str(sec_val or "")
                sec_words = set(re.findall(r"[a-z0-9]+", sec_txt.lower()))
                overlap = sum(1 for t in clause_toks if t in sec_words) / len(clause_toks)
                if overlap < 0.50:
                    issues.append({
                        "code": "spoken_section_mismatch",
                        "field": sec_k,
                        "value": dm.group(2).strip()[:80],
                        "message": f"Spoken directive placed '{dm.group(1)}' content elsewhere instead of '{sec_k}'.",
                    })

    # Sentence coverage check: include header metadata, extra section headings, and rendered template labels
    header_joined = " ".join(str(v) for v in (doc.header or {}).values() if v)
    template_labels_joined = " ".join(sl.label for sl in spec.field_slots if sl.key in doc.sections and doc.sections.get(sl.key))
    extra_headings = " ".join(str(it.get("heading") or "") for it in (doc.sections.get("extra_sections") or []) if isinstance(it, dict))
    combined_out_low = _norm_grounding(" ".join([header_joined, template_labels_joined, extra_headings, *(t for _, t in placed_texts)]))
    out_words = set(re.findall(r"[a-z0-9]+", combined_out_low))

    body_only = strip_header_preamble(cleaned_transcript)

    content_sents: List[str] = []
    for raw_s in _split_sentences(body_only):
        s = raw_s.strip()
        if not s or _NAV_ONLY_RE.match(s):
            continue
        s_clean = re.sub(
            r"^(?:Dear\s+(?:(?:Mr|Ms|Mrs|Mx|Dr)\.?(?:\s+[A-Za-z0-9_.\[\]'\-]+){1,4}|\[(?:PERSON_\d+|PATIENT_NAME|PATIENT_SURNAME)\])\s*[:,]?|To\s+Whom\s+(?:It|This)\s+May\s+Concern\s*[:,]?)\s*",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        s_clean = re.sub(
            r"^(?:Below\s+is\s+(?:the|your)\s+[^\n:]{5,120}|Final\s+Diagnos(?:es|is)|Work\s+restrictions|[A-Za-z0-9 &,/'\-().]{3,120}):\s*",
            "",
            s_clean,
            flags=re.IGNORECASE,
        ).strip()
        s_clean = re.sub(
            r"^(?:Chief\s+Complaint|History\s+of\s+Present\s+Illness|Family\s+History|Social\s+History|"
            r"Past\s+Medical\s+History|Past\s+Surgical\s+History|Physical\s+Exam(?:ination)?|"
            r"Diagnostic\s+(?:Assessment|Impression)|Final\s+Diagnos(?:es|is)|"
            r"Below\s+is\s+(?:the|your)\s+[^\n:]{5,120}|Work\s+restrictions|Treatment\s*/?\s*Plan)\s+(?:is|of|include[s]?)\s+",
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

    # Clinical safety anomaly guards (flag NEEDS_REVIEW; never guess/silently rewrite)
    all_placed_joined = "\n".join(t for _, t in placed_texts)
    # 1. Repeated / malformed spine level chains (e.g., C3-C4-C4-C5, C6-C6, L4-5/4, L4-F1)
    for m_sp in re.finditer(
        r"\b([CTLS]\d+)-\1\b|\b[CTLS]\d+-\d+/\d+\b|\b[CTLS][1-9]-[ABDEFGHJKMNPQRUVWXYZ][1-9]\b",
        all_placed_joined,
        re.I,
    ):
        issues.append({
            "code": "malformed_spine_chain",
            "field": "spine_levels",
            "value": m_sp.group(0),
            "message": f"Malformed or repeated spine level '{m_sp.group(0)}' requires clinician review.",
        })
    # 2. Impossible motor strength fractions (e.g., 1/2/5)
    for m_st in re.finditer(r"\b[0-5]/[0-5]/5\b", all_placed_joined):
        issues.append({
            "code": "invalid_strength_fraction",
            "field": "physical_exam",
            "value": m_st.group(0),
            "message": f"Invalid strength grading '{m_st.group(0)}' requires clinician review.",
        })
    # 3. Allergy negation flip / unnamed drug allergy guard (NKDA flipped to 'drug allergies' or garbled 'endocrine allergy')
    alg_val = str(doc.sections.get("allergies") or "").strip()
    if alg_val and doc.provenance.get("allergies") not in ("TEMPLATE_DEFAULT", "TEMPLATE_EMPTY_POLICY", "NOT_DICTATED"):
        alg_low = alg_val.lower()
        has_neg = bool(re.search(r"\b(?:no|none|denies|negative|nkda|nka)\b", alg_low))
        if (not has_neg and re.fullmatch(r"(?:the\s+patient\s+has\s+)?(?:known\s+)?drug\s+allerg(?:y|ies)\.?|drug\s+allerg(?:y|ies)\.?", alg_low)) or re.search(
            r"\b(?:endocrine\s+allerg|drug\s+addicts?)\b", alg_low
        ):
            issues.append({
                "code": "allergy_negation_review",
                "field": "allergies",
                "value": alg_val[:80],
                "message": "Allergies line appears to contain a negation flip or garbled allergen; verify against audio.",
            })
    # 4. Known high-risk ASR garble/dictation artifacts
    for m_art in re.finditer(
        r"\b(?:rectal\s+steroid|nexline|via\s+systems\s+macro|initiative\s+of\s+systems|beating\s+orcs|take\s+over\s+to\s+us\s+today|post-?coop\s+steroid|prostate\s+cervical|persorality)\b",
        all_placed_joined,
        re.I,
    ):
        issues.append({
            "code": "asr_artifact_review",
            "field": "transcript_quality",
            "value": m_art.group(0),
            "message": f"Suspicious ASR artifact '{m_art.group(0)}' detected; verify against audio.",
        })
    # 5. Empty Final Diagnoses / Diagnostic Assessment when transcript clearly contains diagnoses
    if "diagnostic_assessment" in expected_keys:
        diag_val = doc.sections.get("diagnostic_assessment")
        diag_empty = not diag_val or (isinstance(diag_val, list) and not any(str(x).strip() for x in diag_val))
        if diag_empty and re.search(
            r"\b(?:final\s+diagnos(?:es|is)|diagnostic\s+(?:assessment|impression)|disc\s+disruption|radiculopathy|herniation|spondylolisthesis)\b",
            cleaned_transcript or "",
            re.I,
        ):
            issues.append({
                "code": "missing_final_diagnoses",
                "field": "diagnostic_assessment",
                "value": "",
                "message": "Diagnoses appear in transcript but Diagnostic Assessment / Final Diagnoses is empty.",
            })
    # 6. Salutation gender contradiction check
    sal_val = str(doc.sections.get("salutation") or "").strip()
    if sal_val:
        tx_low = (cleaned_transcript or "").lower()
        is_fem_tx = bool(re.search(r"\byear[- ]old\b.{0,25}\bfemale\b|\b(?:female|woman)\s+patient\b", tx_low))
        is_male_tx = bool(re.search(r"\byear[- ]old\b.{0,25}\bmale\b|\b(?:male|gentleman)\s+patient\b", tx_low))
        if (is_fem_tx and re.match(r"^Dear\s+Mr\.?\b", sal_val, re.I)) or (is_male_tx and re.match(r"^Dear\s+(?:Ms|Mrs)\.?\b", sal_val, re.I)):
            issues.append({
                "code": "salutation_gender_conflict",
                "field": "salutation",
                "value": sal_val,
                "message": f"Salutation '{sal_val}' conflicts with stated patient sex in transcript.",
            })

    unresolved_flags = [
        f for f in doc.flags
        if f.get("action") == "flagged"
        and str(f.get("original") or "").strip().lower() not in approved_repair_origs
    ]
    for uf in unresolved_flags:
        if uf.get("reason") == "bedrock_fallback_used":
            issues.append({
                "code": "bedrock_fallback_used",
                "field": "structurer",
                "value": str(uf.get("original") or "")[:120],
                "message": "Bedrock structured output fell back to rule-based extraction; verify document against transcript.",
            })
    has_unresolved_flags = bool(unresolved_flags)
    status = "NEEDS_REVIEW" if (issues or has_unresolved_flags) else "PASS"

    return {
        "status": status,
        "issues": issues,
        "checked_values": checked_values,
        "sentence_coverage_pct": coverage_pct,
        "uncovered_sentences": uncovered_sents,
    }
