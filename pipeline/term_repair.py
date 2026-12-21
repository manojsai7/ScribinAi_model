"""
pipeline/term_repair.py: HIPAA Minimum-Necessary, context-aware medical-term reviewer via AWS Bedrock.

Design guarantees:
  1. Minimum Necessary + Bounded Context Window: NEVER sends the full clinical note. Extracts
     ONLY sentences containing candidate medical-term flags plus an optional bounded
     `context_window` (default: 1 previous and 1 next sentence for context disambiguation).
  2. Local 18-Identifier De-identification + Fail-Closed Residual PHI Check: Every outgoing
     sentence is scrubbed locally via PhiVault (plus optional local Presidio hook when
     SCRIBIN_PHI_USE_PRESIDIO=true). If residual phone/email/SSN remains, Bedrock is NOT called.
  3. Suggest-Only Default (`mode="suggest"`): Leaves `original_transcript` and `repaired_text`
     unchanged by default and returns structured proposals in `suggestions[]` for clinician review.
     LLM self-reported confidence is NOT treated as calibrated proof.
  4. Strict Clinical Safety Gate: Any proposed edit touching an unflagged token, [PHI] token,
     digit, dose, pain/strength score, currency, laterality, spine level, or antonym is REJECTED.
  5. Explicit Abstention: `disposition` supports `propose_change`, `no_change`, and `uncertain`.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pipeline.lexicon import (
    DEFAULT_LEXICON_PATH,
    PROTECTED_CLINICAL_WORDS,
    _in_same_antonym_group,
    load_medical_lexicon,
)
from pipeline.phi_vault import PhiAuditLogger, PhiVault, VAULT_TOKEN_RE, detect_residual_phi
from pipeline.structurer import DEFAULT_BEDROCK_MODEL, _invoke_bedrock

_PROTECTED_CLINICAL_VALUE_RE = re.compile(
    r"(?:\b\d+(?:-\d+)?/10\b|\b[0-5][+-]?/5\b|\$[\d,]+(?:\.\d{2})?|"
    r"\b[CTLS]\d+(?:-[CTLS]?\d+)+\b|"
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|cc|units?|iu|meq|degrees?)\b|"
    r"\b(?:left|right|bilateral(?:ly)?|unilateral(?:ly)?)\b|\d+)",
    re.IGNORECASE,
)

# Review-only context-sensitive collision triggers (NEVER auto-replaced silently)
_CONTEXT_TRIGGER_CANDIDATES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("brachialis", ("reflex", "reflexes", "biceps", "triceps", "deep tendon"), "brachioradialis"),
    ("label repair", ("shoulder", "labrum", "arthroscopy", "slap", "tear"), "labral repair"),
    ("rectal steroid", ("lumbar", "cervical", "epidural", "spine", "injection"), "lumbar epidural steroid"),
    ("prostate cervical", ("disc", "spine", "cervical", "mri", "radiculopathy"), "cervical disc disruption"),
)

VALID_MODES = ("suggest", "auto_conservative")
VALID_DISPOSITIONS = ("propose_change", "no_change", "uncertain")


def _split_sentences(text: str) -> List[str]:
    """Split text on newlines and sentence boundaries without splitting on titles, abbreviations, initials, or list numbers."""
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
                or re.search(r"(?:^|\s)(?:Mr|Mrs|Ms|Mx|Dr|Prof|St|vs|approx|No|P\.\s*O|e\.g|i\.e)\.$", cur, re.I)
                or re.search(r"(?:^|\s)(?:[A-Z]|M\.D|D\.O|Ph\.D|Jr|Sr)\.$", cur)
            ):
                idx += 1
                cur = f"{cur} {parts[idx]}"
            out.append(cur)
            idx += 1
    return out


def _detect_context_trigger_candidates(text: str) -> List[dict]:
    """Detect known real-word collision triggers using surrounding clinical context (review-only)."""
    out: List[dict] = []
    t_low = (text or "").lower()
    for trigger, ctx_words, hint in _CONTEXT_TRIGGER_CANDIDATES:
        if re.search(rf"(?<!\w){re.escape(trigger)}(?!\w)", t_low):
            if any(cw in t_low for cw in ctx_words):
                out.append({
                    "term": trigger,
                    "reason": "context_collision_trigger",
                    "candidates": [hint],
                })
    return out


def _collect_flagged_terms(
    low_conf_spans: Optional[List[dict]],
    asr_review_flags: Optional[List[dict]],
    *,
    cleaned_transcript: str = "",
    enable_context_triggers: bool = True,
) -> Tuple[List[dict], Set[str]]:
    """Normalize flagged spans/terms from Whisper word confidence, Stage 5 lexicon flags, & context triggers."""
    items: List[dict] = []
    allowed_tokens_low: Set[str] = set()
    seen: Set[str] = set()

    def _add_item(term: str, reason: str, candidates: List[str], confidence: Any = None) -> None:
        t = term.strip().strip(".,;:!?")
        if not t or len(t) < 2:
            return
        tl = t.lower()
        if _PROTECTED_CLINICAL_VALUE_RE.search(t):
            return
        if tl not in seen:
            seen.add(tl)
            rec: Dict[str, Any] = {
                "term": t,
                "reason": reason,
                "candidates": [str(c) for c in candidates[:5] if str(c).strip()],
            }
            if confidence is not None:
                rec["confidence"] = confidence
            items.append(rec)
        allowed_tokens_low.add(tl)
        allowed_tokens_low.update(re.findall(r"[a-z0-9'\-/]+", tl))

    for fl in (asr_review_flags or ()):
        if not isinstance(fl, dict):
            continue
        if fl.get("action") not in ("flagged", None):
            continue
        orig = str(fl.get("original") or "")
        cands = (fl.get("details") or {}).get("candidates") or []
        _add_item(orig, str(fl.get("reason") or "asr_flag"), [str(c) for c in cands])

    for sp in (low_conf_spans or ()):
        if not isinstance(sp, dict):
            continue
        w = str(sp.get("word") or sp.get("text") or sp.get("original") or "")
        _add_item(w, "low_conf_asr", [], confidence=sp.get("confidence"))

    if enable_context_triggers and cleaned_transcript:
        for trig in _detect_context_trigger_candidates(cleaned_transcript):
            _add_item(trig["term"], trig["reason"], trig["candidates"])

    return items, allowed_tokens_low


def _extract_flagged_sentences(
    text: str,
    flagged_terms: List[dict],
    *,
    context_window: int = 1,
) -> Tuple[List[str], List[Tuple[int, str, str, str, List[dict]]]]:
    """Return (all_sentences, [(sent_idx, prev_sent, target_sent, next_sent, matching_flags)])."""
    raw_sents = _split_sentences(text or "")
    if not raw_sents or not flagged_terms:
        return raw_sents, []
    cw = max(0, min(2, int(context_window)))
    selected: List[Tuple[int, str, str, str, List[dict]]] = []
    for idx, sc in enumerate(raw_sents):
        s_low = sc.lower()
        hits = []
        for ft in flagged_terms:
            tl = ft["term"].lower()
            tl_pat = r"[ \t]+".join(re.escape(p) for p in tl.split()) if " " in tl else re.escape(tl)
            if re.search(rf"(?<!\w){tl_pat}(?!\w)", s_low):
                hits.append(ft)
        if hits:
            prev_s = " ".join(raw_sents[max(0, idx - cw):idx]) if cw > 0 else ""
            next_s = " ".join(raw_sents[idx + 1:min(len(raw_sents), idx + 1 + cw)]) if cw > 0 else ""
            selected.append((idx, prev_s, sc, next_s, hits))
    return raw_sents, selected


def _build_repair_tool_config() -> dict:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": "emit_term_repairs",
                    "description": "Review explicitly flagged medical-term candidates in context. Valid dispositions: propose_change, no_change, uncertain.",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "repairs": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "sentence_index": {"type": "integer"},
                                            "original": {"type": "string"},
                                            "proposed_term": {"type": "string"},
                                            "replacement": {"type": "string"},
                                            "disposition": {
                                                "type": "string",
                                                "enum": list(VALID_DISPOSITIONS),
                                            },
                                            "rationale": {"type": "string"},
                                            "confidence": {"type": "number"},
                                            "reason": {"type": "string"},
                                        },
                                        "required": ["sentence_index", "original", "proposed_term", "disposition", "rationale", "confidence"],
                                    },
                                }
                            },
                            "required": ["repairs"],
                        }
                    },
                }
            }
        ],
        "toolChoice": {"tool": {"name": "emit_term_repairs"}},
    }


def _reject_reason_for_edit(
    orig: str,
    rep: str,
    allowed_tokens_low: Set[str],
    confidence: float,
    min_confidence: float,
    *,
    require_in_lexicon: bool = False,
    lex_vocab_low: Optional[Set[str]] = None,
) -> Optional[str]:
    if not orig or not rep:
        return "empty_edit"
    if orig.lower() == rep.lower():
        return "noop_edit"
    if VAULT_TOKEN_RE.search(orig) or VAULT_TOKEN_RE.search(rep):
        return "touches_phi_token"
    if _PROTECTED_CLINICAL_VALUE_RE.search(orig) or _PROTECTED_CLINICAL_VALUE_RE.search(rep):
        return "touches_protected_clinical_value"
    orig_words = re.findall(r"[a-z]+", orig.lower())
    rep_words = re.findall(r"[a-z]+", rep.lower())
    if len(orig_words) == 1 and orig_words[0] in PROTECTED_CLINICAL_WORDS:
        return "touches_protected_clinical_value"
    if len(orig_words) > 1:
        for ow in orig_words:
            if ow in PROTECTED_CLINICAL_WORDS and ow not in rep_words:
                return "touches_protected_clinical_value"
        if len(orig_words) == len(rep_words):
            for ow, rw in zip(orig_words, rep_words):
                if _in_same_antonym_group(ow, rw) and ow != rw:
                    return "touches_protected_clinical_value"
    orig_clean = orig.lower().strip(".,;:!?")
    orig_toks = set(re.findall(r"[a-z0-9'\-/]+", orig_clean))
    if orig_clean not in allowed_tokens_low and not (orig_toks and orig_toks.issubset(allowed_tokens_low)):
        return "unflagged_token_rejected"
    if require_in_lexicon and lex_vocab_low is not None:
        if rep.lower().strip(".,;:!?") not in lex_vocab_low:
            return "proposed_term_not_in_lexicon"
    if confidence < min_confidence:
        return "below_confidence_threshold"
    return None


def repair_flagged_medical_terms(
    cleaned_transcript: str,
    *,
    low_conf_spans: Optional[List[dict]] = None,
    asr_review_flags: Optional[List[dict]] = None,
    patient_meta: Optional[Dict[str, str]] = None,
    phi_vault: Optional[PhiVault] = None,
    bedrock_model_id: str = DEFAULT_BEDROCK_MODEL,
    region_name: str = "us-east-1",
    profile_name: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    min_confidence: float = 0.85,
    lexicon_path: Path | str = DEFAULT_LEXICON_PATH,
    require_baa_ack: bool = False,
    mode: str = "suggest",
    context_window: int = 1,
    enable_context_triggers: bool = True,
) -> Dict[str, Any]:
    """Run HIPAA Minimum-Necessary, context-aware medical-term review via AWS Bedrock."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Expected one of {VALID_MODES}.")
    if require_baa_ack and os.environ.get("SCRIBIN_AWS_BAA_CONFIRMED", "").strip().lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            "AWS BAA confirmation required: set SCRIBIN_AWS_BAA_CONFIRMED=true before calling external Bedrock APIs."
        )

    flagged_terms, allowed_tokens_low = _collect_flagged_terms(
        low_conf_spans,
        asr_review_flags,
        cleaned_transcript=cleaned_transcript or "",
        enable_context_triggers=enable_context_triggers,
    )
    all_sents, flagged_sents = _extract_flagged_sentences(
        cleaned_transcript,
        flagged_terms,
        context_window=context_window,
    )
    if not flagged_sents:
        return {
            "original_transcript": cleaned_transcript,
            "repaired_text": cleaned_transcript,
            "mode": mode,
            "suggestions": [],
            "applied_repairs": [],
            "rejected_repairs": [],
            "abstained_reviews": [],
            "sent_sentence_count": 0,
            "total_sentence_count": len(all_sents),
            "usage": {},
            "model_id": "none_needed",
            "status": "NO_FLAGGED_SPANS",
        }

    vault = phi_vault if phi_vault is not None else PhiVault(audit_logger=PhiAuditLogger())
    sid = vault.create_session()
    try:
        # Warm PhiVault session on full transcript + patient_meta so cross-sentence names are tracked
        vault.redact_text(sid, cleaned_transcript or "", patient_meta=patient_meta)

        lex_data = load_medical_lexicon(str(lexicon_path))
        lex_single_raw = lex_data.get("single_terms", {})
        lex_phrases_raw = lex_data.get("multi_phrases", {})
        lex_terms_low: Set[str] = {str(k).lower() for k in lex_single_raw}
        lex_vocab_low: Set[str] = set(lex_terms_low) | {str(p).lower() for p in lex_phrases_raw}

        redacted_payload_items: List[dict] = []
        residual_phi: Set[str] = set()
        for sent_idx, prev_txt, target_txt, next_txt, hits in flagged_sents:
            red_prev, _, _ = vault.redact_text(sid, prev_txt) if prev_txt else ("", {}, {})
            red_target, _, _ = vault.redact_text(sid, target_txt)
            red_next, _, _ = vault.redact_text(sid, next_txt) if next_txt else ("", {}, {})
            for chunk in (red_prev, red_target, red_next):
                residual_phi.update(detect_residual_phi(chunk))

            hit_payload = []
            for h in hits:
                cands = [c for c in h.get("candidates", ()) if c.lower() in lex_vocab_low or len(c) >= 4]
                hit_payload.append({
                    "term": vault.redact_value(sid, h["term"]),
                    "reason": h["reason"],
                    "lexicon_candidates": cands[:5],
                })
            redacted_payload_items.append({
                "sentence_index": sent_idx,
                "previous_context": red_prev,
                "redacted_sentence": red_target,
                "next_context": red_next,
                "flagged_terms": hit_payload,
            })

        # Fail-closed guard: never call Bedrock if obvious residual PHI remains
        if residual_phi:
            vault.audit_logger.log_event(
                "BEDROCK_BLOCKED_PHI",
                sid,
                meta={"reason": "phi_residual_detected", "status": "NEEDS_REVIEW"},
            )
            return {
                "original_transcript": cleaned_transcript,
                "repaired_text": cleaned_transcript,
                "mode": mode,
                "suggestions": [],
                "applied_repairs": [],
                "rejected_repairs": [],
                "abstained_reviews": [],
                "phi_residual_categories": sorted(residual_phi),
                "sent_sentence_count": 0,
                "total_sentence_count": len(all_sents),
                "usage": {},
                "model_id": "blocked_residual_phi",
                "status": "NEEDS_REVIEW",
            }

        sys_prompt = (
            "You are a US clinical medical-terminology reviewer.\n"
            "STRICT RULES:\n"
            "1. Review ONLY tokens listed inside each item's 'flagged_terms', using 'previous_context', 'redacted_sentence', and 'next_context' solely for disambiguation.\n"
            "2. NEVER edit unflagged words, numbers, doses, pain/strength scores, dates, spine levels (C3-4, L4-S1), laterality (left/right/bilateral), or [PHI] tokens.\n"
            "3. 'no_change' and 'uncertain' are valid, encouraged outcomes when a term is already valid or clinically ambiguous (e.g., two plausible surgical procedures). Do NOT guess.\n"
            "4. For every reviewed term, provide a brief context-grounded 'rationale' referencing only cues in the provided text.\n"
            "5. Always call emit_term_repairs."
        )
        user_prompt = (
            "Review ONLY these de-identified flagged sentences and surrounding context windows:\n"
            + json.dumps(redacted_payload_items, indent=2, ensure_ascii=False)
        )

        vault.audit_logger.log_event(
            "BEDROCK_REQUEST",
            sid,
            meta={
                "model_id": bedrock_model_id,
                "region": region_name,
                "template_id": "term_repair_min_necessary",
                "mode": mode,
                "token_count": len(redacted_payload_items),
            },
        )
        raw_out, usage = _invoke_bedrock(
            bedrock_model_id,
            sys_prompt,
            user_prompt,
            _build_repair_tool_config(),
            region_name=region_name,
            profile_name=profile_name,
            max_tokens=1024,
            endpoint_url=endpoint_url,
        )

        repaired_text = cleaned_transcript
        suggestions: List[dict] = []
        applied: List[dict] = []
        rejected: List[dict] = []
        abstained: List[dict] = []
        proposals = raw_out.get("repairs") if isinstance(raw_out, dict) else []
        if not isinstance(proposals, list):
            proposals = []

        for prop in proposals:
            if not isinstance(prop, dict):
                continue
            orig = str(prop.get("original") or "").strip()
            rep = str(prop.get("proposed_term") or prop.get("replacement") or "").strip()
            disposition = str(prop.get("disposition") or "propose_change").strip().lower()
            if disposition not in VALID_DISPOSITIONS:
                disposition = "uncertain"
            conf = float(prop.get("confidence", 0.0) or 0.0)
            rationale = str(prop.get("rationale") or prop.get("reason") or "context_medical_term").strip()
            sent_idx_val = prop.get("sentence_index")

            if disposition in ("no_change", "uncertain"):
                abstained.append({
                    "sentence_index": sent_idx_val,
                    "original": orig,
                    "proposed_term": rep,
                    "disposition": disposition,
                    "confidence": conf,
                    "rationale": rationale,
                })
                continue

            rej = _reject_reason_for_edit(
                orig,
                rep,
                allowed_tokens_low,
                conf,
                min_confidence,
                require_in_lexicon=(mode == "auto_conservative"),
                lex_vocab_low=lex_vocab_low,
            )
            if rej:
                rejected.append({
                    "sentence_index": sent_idx_val,
                    "original": orig,
                    "replacement": rep,
                    "proposed_term": rep,
                    "disposition": disposition,
                    "confidence": conf,
                    "reason": rej,
                    "rationale": rationale,
                })
                continue

            entry = {
                "sentence_index": sent_idx_val,
                "original": orig,
                "replacement": rep,
                "proposed_term": rep,
                "disposition": disposition,
                "confidence": conf,
                "reason": rationale,
                "rationale": rationale,
            }

            if mode == "suggest":
                suggestions.append(entry)
                continue

            # mode == "auto_conservative"
            rx_pat = r"[ \t]+".join(re.escape(p) for p in orig.split()) if " " in orig else re.escape(orig)
            rx = re.compile(rf"(?<!\w){rx_pat}(?!\w)")
            new_txt, n_sub = rx.subn(rep, repaired_text, count=1)
            if n_sub:
                repaired_text = new_txt
                applied.append(entry)
            else:
                rejected.append({
                    **entry,
                    "reason": "original_not_found_exact",
                })

        status = "NEEDS_REVIEW" if (rejected or suggestions or abstained) else "PASS"
        return {
            "original_transcript": cleaned_transcript,
            "repaired_text": repaired_text,
            "mode": mode,
            "suggestions": suggestions,
            "applied_repairs": applied,
            "rejected_repairs": rejected,
            "abstained_reviews": abstained,
            "sent_sentence_count": len(flagged_sents),
            "total_sentence_count": len(all_sents),
            "usage": usage,
            "model_id": bedrock_model_id,
            "status": status,
        }
    finally:
        vault.purge_session(sid)
