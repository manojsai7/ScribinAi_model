"""
pipeline/term_repair.py: HIPAA Minimum-Necessary flagged-span medical-term repair via AWS Bedrock.

Design guarantees:
  1. Minimum Necessary: NEVER sends the full clinical note for medical-term repair. Only the
     individual sentences containing Stage 5 'flagged' terms or Whisper 'low_conf_spans' are
     extracted and sent.
  2. Local 18-Identifier De-identification: Every extracted sentence is scrubbed locally via
     PhiVault before calling AWS Bedrock (US-region allowlist + TLS 1.2+ + optional VPC PrivateLink
     endpoint via SCRIBIN_BEDROCK_ENDPOINT_URL).
  3. Strict Clinical Safety Gate: Any proposed edit that (a) touches a token NOT in the explicit
     flagged/low-confidence set, (b) alters digits, doses, pain/strength scores, currency,
     laterality, or spine levels, or (c) touches a [PHI] vault token is REJECTED and logged for
     human review instead of applied.
  4. Zero-PHI Audit & Ephemeral Purge: Logs only token/category counts via PhiAuditLogger and
     purges the ephemeral PhiVault session inside finally:.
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
from pipeline.phi_vault import PhiAuditLogger, PhiVault, VAULT_TOKEN_RE
from pipeline.structurer import DEFAULT_BEDROCK_MODEL, _invoke_bedrock

_PROTECTED_CLINICAL_VALUE_RE = re.compile(
    r"(?:\b\d+(?:-\d+)?/10\b|\b[0-5][+-]?/5\b|\$[\d,]+(?:\.\d{2})?|"
    r"\b[CTLS]\d+(?:-[CTLS]?\d+)+\b|"
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|cc|units?|iu|meq|degrees?)\b|"
    r"\b(?:left|right|bilateral(?:ly)?|unilateral(?:ly)?)\b|\d+)",
    re.IGNORECASE,
)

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


def _collect_flagged_terms(
    low_conf_spans: Optional[List[dict]],
    asr_review_flags: Optional[List[dict]],
) -> Tuple[List[dict], Set[str]]:
    """Normalize flagged spans/terms from Whisper word confidence & Stage 5 lexicon flags."""
    items: List[dict] = []
    allowed_tokens_low: Set[str] = set()
    seen: Set[str] = set()

    for fl in (asr_review_flags or ()):
        if not isinstance(fl, dict):
            continue
        if fl.get("action") not in ("flagged", None):
            continue
        orig = str(fl.get("original") or "").strip().strip(".,;:!?")
        if not orig or len(orig) < 2:
            continue
        ol = orig.lower()
        cands = (fl.get("details") or {}).get("candidates") or []
        if ol not in seen:
            seen.add(ol)
            items.append({
                "term": orig,
                "reason": str(fl.get("reason") or "asr_flag"),
                "candidates": [str(c) for c in cands[:5] if str(c).strip()],
            })
        allowed_tokens_low.add(ol)
        allowed_tokens_low.update(re.findall(r"[a-z0-9'\-/]+", ol))

    for sp in (low_conf_spans or ()):
        if not isinstance(sp, dict):
            continue
        w = str(sp.get("word") or sp.get("text") or sp.get("original") or "").strip().strip(".,;:!?")
        if not w or len(w) < 2:
            continue
        wl = w.lower()
        if _PROTECTED_CLINICAL_VALUE_RE.search(w):
            # Never auto-rewrite numeric/dose/spine/laterality tokens via LLM
            continue
        if wl not in seen:
            seen.add(wl)
            items.append({
                "term": w,
                "reason": "low_conf_asr",
                "candidates": [],
                "confidence": sp.get("confidence"),
            })
        allowed_tokens_low.add(wl)
        allowed_tokens_low.update(re.findall(r"[a-z0-9'\-/]+", wl))

    return items, allowed_tokens_low


def _extract_flagged_sentences(text: str, flagged_terms: List[dict]) -> List[Tuple[int, str, List[dict]]]:
    """Return ONLY [(sent_idx, sentence_text, matching_flag_items)] containing flagged terms."""
    if not text or not flagged_terms:
        return []
    raw_sents = _split_sentences(text)
    selected: List[Tuple[int, str, List[dict]]] = []
    for idx, sc in enumerate(raw_sents):
        s_low = sc.lower()
        hits = []
        for ft in flagged_terms:
            tl = ft["term"].lower()
            tl_pat = r"[ \t]+".join(re.escape(p) for p in tl.split()) if " " in tl else re.escape(tl)
            if re.search(rf"(?<!\w){tl_pat}(?!\w)", s_low):
                hits.append(ft)
        if hits:
            selected.append((idx, sc, hits))
    return selected


def _build_repair_tool_config() -> dict:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": "emit_term_repairs",
                    "description": "Return strictly grounded medical-term spelling/transcription repairs ONLY for explicitly flagged spans.",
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
                                            "replacement": {"type": "string"},
                                            "confidence": {"type": "number"},
                                            "reason": {"type": "string"},
                                        },
                                        "required": ["sentence_index", "original", "replacement", "confidence", "reason"],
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
) -> Dict[str, Any]:
    """Run HIPAA Minimum-Necessary flagged-span medical-term repair via AWS Bedrock."""
    if require_baa_ack and os.environ.get("SCRIBIN_AWS_BAA_CONFIRMED", "").strip().lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            "AWS BAA confirmation required: set SCRIBIN_AWS_BAA_CONFIRMED=true before calling external Bedrock APIs."
        )

    flagged_terms, allowed_tokens_low = _collect_flagged_terms(low_conf_spans, asr_review_flags)
    flagged_sents = _extract_flagged_sentences(cleaned_transcript, flagged_terms)
    if not flagged_sents:
        return {
            "repaired_text": cleaned_transcript,
            "applied_repairs": [],
            "rejected_repairs": [],
            "sent_sentence_count": 0,
            "total_sentence_count": len(_split_sentences(cleaned_transcript or "")),
            "usage": {},
            "model_id": "none_needed",
            "status": "NO_FLAGGED_SPANS",
        }

    vault = phi_vault if phi_vault is not None else PhiVault(audit_logger=PhiAuditLogger())
    sid = vault.create_session()
    try:
        # Warm PhiVault session on full transcript + patient_meta so cross-sentence surnames/clinicians are always tracked
        vault.redact_text(sid, cleaned_transcript or "", patient_meta=patient_meta)

        redacted_payload_items: List[dict] = []
        lex_terms = load_medical_lexicon(str(lexicon_path)).get("single_terms", {})
        for sent_idx, sent_txt, hits in flagged_sents:
            red_sent, _, _ = vault.redact_text(sid, sent_txt)
            # Only pass safe lexicon candidates (never send arbitrary raw tokens beyond flagged hits)
            hit_payload = []
            for h in hits:
                cands = [c for c in h.get("candidates", ()) if c.lower() in lex_terms or len(c) >= 4]
                hit_payload.append({
                    "term": vault.redact_value(sid, h["term"]),
                    "reason": h["reason"],
                    "lexicon_candidates": cands[:5],
                })
            redacted_payload_items.append({
                "sentence_index": sent_idx,
                "redacted_sentence": red_sent,
                "flagged_terms": hit_payload,
            })

        sys_prompt = (
            "You are a US clinical medical-terminology verifier.\n"
            "STRICT RULES:\n"
            "1. Propose repairs ONLY for tokens listed inside each item's 'flagged_terms'.\n"
            "2. NEVER edit unflagged words, numbers, doses, pain/strength scores, dates, spine levels (C3-4, L4-S1), laterality (left/right/bilateral), or [PHI] tokens.\n"
            "3. If a flagged term is clinically ambiguous (e.g. could be two different surgical procedures) or already valid, omit it or return confidence < 0.80 so it stays flagged for human review.\n"
            "4. Always call emit_term_repairs."
        )
        user_prompt = (
            "Inspect ONLY these de-identified flagged sentences and propose high-confidence medical-term spelling/ASR repairs:\n"
            + json.dumps(redacted_payload_items, indent=2, ensure_ascii=False)
        )

        vault.audit_logger.log_event(
            "BEDROCK_REQUEST",
            sid,
            meta={
                "model_id": bedrock_model_id,
                "region": region_name,
                "template_id": "term_repair_min_necessary",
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
        applied: List[dict] = []
        rejected: List[dict] = []
        proposals = raw_out.get("repairs") if isinstance(raw_out, dict) else []
        if not isinstance(proposals, list):
            proposals = []

        for prop in proposals:
            if not isinstance(prop, dict):
                continue
            orig = str(prop.get("original") or "").strip()
            rep = str(prop.get("replacement") or "").strip()
            conf = float(prop.get("confidence", 0.0) or 0.0)
            reason = str(prop.get("reason") or "context_medical_term")
            rej = _reject_reason_for_edit(orig, rep, allowed_tokens_low, conf, min_confidence)
            if rej:
                rejected.append({
                    "original": orig,
                    "replacement": rep,
                    "confidence": conf,
                    "reason": rej,
                })
                continue

            rx_pat = r"[ \t]+".join(re.escape(p) for p in orig.split()) if " " in orig else re.escape(orig)
            rx = re.compile(rf"(?<!\w){rx_pat}(?!\w)")
            new_txt, n_sub = rx.subn(rep, repaired_text, count=1)
            if n_sub:
                repaired_text = new_txt
                applied.append({
                    "original": orig,
                    "replacement": rep,
                    "confidence": conf,
                    "reason": reason,
                })
            else:
                rejected.append({
                    "original": orig,
                    "replacement": rep,
                    "confidence": conf,
                    "reason": "original_not_found_exact",
                })

        total_sents = len(_split_sentences(cleaned_transcript or ""))
        return {
            "repaired_text": repaired_text,
            "applied_repairs": applied,
            "rejected_repairs": rejected,
            "sent_sentence_count": len(flagged_sents),
            "total_sentence_count": total_sents,
            "usage": usage,
            "model_id": bedrock_model_id,
            "status": "NEEDS_REVIEW" if rejected else "PASS",
        }
    finally:
        vault.purge_session(sid)
