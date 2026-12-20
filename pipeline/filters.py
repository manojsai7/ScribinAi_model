"""
pipeline/filters.py: Stage 2 audit-logged structural & hallucination filters.

Removes or flags:
  - Whisper ghost outro phrases ("thanks for watching", "please subscribe", etc.)
  - Cyclic n-gram repetition loops (>= 3 consecutive repeated phrases)
  - Non-English / foreign-script text (logged, never silently deleted)
  - Very-low-confidence garbage segments
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from pipeline import AuditEntry, WordToken
from pipeline.english_guard import has_foreign_script, strip_foreign_script_tokens

GHOST_EXACT_PHRASES = {
    "thank you",
    "thank you.",
    "thank you very much",
    "thank you very much.",
    "thanks for watching",
    "thanks for watching.",
    "thank you for watching",
    "thank you for watching.",
    "please subscribe",
    "please subscribe.",
    "like and subscribe",
    "bye",
    "bye.",
    "bye-bye.",
    "you",
    "you.",
}

_GHOST_INLINE_RE = re.compile(
    r"(?:\b(?:thanks|thank\s+you)\s+for\s+watching\b[.,!?\s]*|"
    r"\bplease\s+subscribe\b[.,!?\s]*|"
    r"\blike\s+and\s+subscribe\b[.,!?\s]*|"
    r"\bsubtitles\s+by\s+\S+[.,!?\s]*)",
    re.IGNORECASE,
)

# Matches 1-6 word loops repeated >= 3 times consecutively (with optional commas or "and")
_LOOP_RE = re.compile(
    r"\b([A-Za-z0-9'/\-]+(?:\s+[A-Za-z0-9'/\-]+){0,5})(?:[,\s]+(?:and\s+)?\1){2,}\b",
    re.IGNORECASE,
)


_GHOST_NORM_PHRASES = {re.sub(r"[^\w\s]", "", p).strip() for p in GHOST_EXACT_PHRASES}


def _sync_words_to_text(text: str, words: List[WordToken]) -> List[WordToken]:
    """Keep cur_words synchronized in order when inline ghost phrases or loops mutate text."""
    if not words or not text:
        return []
    toks = [re.sub(r"[^\w']", "", t.lower()) for t in text.split()]
    out: List[WordToken] = []
    wi = 0
    for tk in toks:
        if not tk:
            continue
        for probe in range(wi, len(words)):
            wk = re.sub(r"[^\w']", "", words[probe].word.lower())
            if wk == tk or (len(wk) >= 3 and wk in tk):
                out.append(words[probe])
                wi = probe + 1
                break
    return out


def _collapse_loops(text: str) -> Tuple[str, List[str]]:
    loops: List[str] = []

    def _repl(m: re.Match[str]) -> str:
        loops.append(m.group(0))
        return m.group(1)

    cleaned = _LOOP_RE.sub(_repl, text)
    return " ".join(cleaned.split()).strip(), loops


def filter_segment(
    text: str,
    *,
    words: Optional[Sequence[WordToken]] = None,
    segment_index: int = 0,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    min_avg_prob: float = 0.20,
) -> Tuple[str, List[WordToken], List[AuditEntry]]:
    """Apply Stage 2 structural & hallucination filters on one segment, returning (text, words, audit_log)."""
    audit: List[AuditEntry] = []
    cur = " ".join((text or "").split()).strip()
    cur_words = list(words or [])
    avg_prob = (
        round(sum(w.prob for w in cur_words) / len(cur_words), 3) if cur_words else None
    )

    if not cur:
        return "", [], audit

    # 1. Foreign-script / non-ASCII garbage detection
    if has_foreign_script(cur):
        stripped = strip_foreign_script_tokens(cur)
        if not stripped:
            audit.append(AuditEntry(
                stage="filter",
                action="dropped",
                reason="non_english_segment",
                original=cur,
                segment_index=segment_index,
                start_sec=start_sec,
                end_sec=end_sec,
                confidence=avg_prob,
            ))
            return "", [], audit
        audit.append(AuditEntry(
            stage="filter",
            action="replaced",
            reason="stripped_foreign_script_tokens",
            original=cur,
            replacement=stripped,
            segment_index=segment_index,
            start_sec=start_sec,
            end_sec=end_sec,
            confidence=avg_prob,
        ))
        cur = stripped
        cur_words = [w for w in cur_words if not has_foreign_script(w.word)]

    # 2. Exact ghost phrase segment (e.g. trailing silence hallucination, ignoring punctuation)
    cur_norm = re.sub(r"[^\w\s]", "", cur.lower()).strip()
    if cur.lower() in GHOST_EXACT_PHRASES or cur_norm in _GHOST_NORM_PHRASES:
        audit.append(AuditEntry(
            stage="filter",
            action="dropped",
            reason="whisper_ghost_phrase",
            original=cur,
            segment_index=segment_index,
            start_sec=start_sec,
            end_sec=end_sec,
            confidence=avg_prob,
        ))
        return "", [], audit

    # 3. Inline YouTube/Whisper outro hallucinations
    if _GHOST_INLINE_RE.search(cur):
        stripped = " ".join(_GHOST_INLINE_RE.sub(" ", cur).split()).strip()
        audit.append(AuditEntry(
            stage="filter",
            action="dropped" if not stripped else "replaced",
            reason="whisper_ghost_inline",
            original=cur,
            replacement=stripped,
            segment_index=segment_index,
            start_sec=start_sec,
            end_sec=end_sec,
            confidence=avg_prob,
        ))
        cur = stripped
        cur_words = _sync_words_to_text(cur, cur_words)
        if not cur:
            return "", [], audit

    # 4. Cyclic repetition loops (>=3 repeats)
    de_looped, found_loops = _collapse_loops(cur)
    if found_loops:
        audit.append(AuditEntry(
            stage="filter",
            action="replaced",
            reason="repetition_loop_collapsed",
            original="; ".join(found_loops),
            replacement=de_looped,
            segment_index=segment_index,
            start_sec=start_sec,
            end_sec=end_sec,
            confidence=avg_prob,
        ))
        cur = de_looped
        cur_words = _sync_words_to_text(cur, cur_words)

    # 5. Very low acoustic confidence check (protect numeric/date/dosage tokens from dropping)
    if avg_prob is not None and avg_prob < min_avg_prob:
        has_clinical_num = bool(re.search(r"(?:\d|/|%|\b(?:mg|mcg|ml|cc|units?|wk|mo|yr)\b)", cur, re.I))
        if len(cur.split()) <= 2 and avg_prob < 0.15 and not has_clinical_num:
            audit.append(AuditEntry(
                stage="filter",
                action="dropped",
                reason="low_confidence_garbage",
                original=cur,
                segment_index=segment_index,
                start_sec=start_sec,
                end_sec=end_sec,
                confidence=avg_prob,
            ))
            return "", [], audit
        audit.append(AuditEntry(
            stage="filter",
            action="flagged",
            reason="low_confidence_numeric_or_spine_token" if has_clinical_num else "low_segment_confidence",
            original=cur,
            segment_index=segment_index,
            start_sec=start_sec,
            end_sec=end_sec,
            confidence=avg_prob,
        ))

    return cur, cur_words, audit
