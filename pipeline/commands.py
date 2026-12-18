"""
pipeline/commands.py: Stage 3 idempotent, pause-aware dictation command conversion.

Reuses the clinical noun guards from postprocess.py (_PERIOD_PRE_BLOCK, _PERIOD_POST_BLOCK,
_COLON_PRE_BLOCK, _COLON_POST_BLOCK, _SECTION_COLON_HEADERS) and layers word-timestamp pause
awareness on top:
  - "period" becomes "." when NOT blocked by clinical noun phrases AND either (a) pause_after >=
    pause_threshold_sec, (b) end of segment, or (c) next word starts uppercase/digit.
  - "over a period of time" or "missed her period" is left untouched.
  - Safe and idempotent on text that already has fine-tuned Whisper punctuation.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from pipeline import AuditEntry, WordToken
from postprocess import (
    _COLON_POST_BLOCK,
    _COLON_PRE_BLOCK,
    _MULTI_CMD_PATTERNS,
    _PERIOD_POST_BLOCK,
    _PERIOD_PRE_BLOCK,
    _SECTION_COLON_HEADERS,
    clean_ws,
)

# Multi-word commands that should NOT match clinical phrases like "in colon cancer"
_SECTION_COLON_EXTRA = _SECTION_COLON_HEADERS | {
    "concern", "subjective", "objective", "impression", "recommendations", "diagnosis",
    "diagnoses", "systems", "general", "constitutional", "skin", "head", "eyes", "ears",
    "respiratory", "cardiovascular", "gastrointestinal", "genitourinary", "endocrine",
    "musculoskeletal", "hematologic", "psychiatric", "neurologic", "extremities",
    "imaging", "radiology", "comment",
}


def _match_word_timeline(
    tokens: List[str],
    words: Optional[Sequence[WordToken]],
) -> List[Optional[float]]:
    """Estimate gap_after (seconds) for each whitespace token when word timestamps are supplied."""
    gaps: List[Optional[float]] = [None] * len(tokens)
    if not words:
        return gaps

    wt_clean = [re.sub(r"[^\w']", "", w.word).lower() for w in words]
    wi = 0
    for ti, tok in enumerate(tokens):
        tk = re.sub(r"[^\w']", "", tok).lower()
        if not tk:
            continue
        # Search small lookahead window to align whitespace tokens to word timestamps
        for probe in range(wi, min(wi + 5, len(words))):
            if wt_clean[probe] == tk:
                if probe + 1 < len(words):
                    gaps[ti] = max(0.0, float(words[probe + 1].start) - float(words[probe].end))
                else:
                    gaps[ti] = 1.0  # end of segment acts like a full pause
                wi = probe + 1
                break
    return gaps


def convert_commands(
    text: str,
    *,
    words: Optional[Sequence[WordToken]] = None,
    pause_threshold_sec: float = 0.28,
) -> Tuple[str, List[AuditEntry]]:
    """Idempotently convert spoken dictation commands using word timestamps and clinical guards."""
    audit: List[AuditEntry] = []
    out = clean_ws(text)
    if not out:
        return "", audit

    for pat, sym in _MULTI_CMD_PATTERNS:
        if pat.search(out):
            out = pat.sub(sym, out)

    # Process line-by-line so newlines introduced above are preserved cleanly
    new_lines: List[str] = []
    for line in out.split("\n"):
        stripped = line.strip()
        if not stripped:
            new_lines.append("")
            continue
        tokens = stripped.split(" ")
        gaps = _match_word_timeline(tokens, words if len(out.split("\n")) == 1 else None)
        rebuilt: List[str] = []
        for idx, tok in enumerate(tokens):
            core = re.sub(r"[.,;:!?]+$", "", tok).lower()
            prev_core = re.sub(r"^[^\w/]+|[^\w/]+$", "", tokens[idx - 1]).lower() if idx > 0 else ""
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            next_core = re.sub(r"^[^\w/]+|[^\w/]+$", "", next_tok).lower()

            if core == "period":
                blocked = (prev_core in _PERIOD_PRE_BLOCK) or (next_core in _PERIOD_POST_BLOCK)
                gap_after = gaps[idx]
                next_starts_sentence = (
                    not next_tok
                    or next_tok[0].isdigit()
                    or any(c.isalpha() and c.isupper() for c in next_tok[:2])
                )
                has_pause = (gap_after is not None and gap_after >= pause_threshold_sec)
                if not blocked and (has_pause or (gap_after is None and next_starts_sentence) or not next_tok):
                    if rebuilt:
                        rebuilt[-1] = re.sub(r"[.,:;]+$", "", rebuilt[-1]) + "."
                    else:
                        rebuilt.append(".")
                    audit.append(AuditEntry(
                        stage="commands",
                        action="replaced",
                        reason="dictation_command_period",
                        original=tok,
                        replacement=".",
                        details={"pause_after_sec": round(gap_after, 3) if gap_after is not None else None},
                    ))
                    continue

            elif core == "colon":
                blocked = (prev_core in _COLON_PRE_BLOCK) or (next_core in _COLON_POST_BLOCK)
                if not blocked and prev_core in _SECTION_COLON_EXTRA:
                    if rebuilt:
                        rebuilt[-1] = re.sub(r"[.,:;]+$", "", rebuilt[-1]) + ":"
                    else:
                        rebuilt.append(":")
                    audit.append(AuditEntry(
                        stage="commands",
                        action="replaced",
                        reason="dictation_command_colon",
                        original=tok,
                        replacement=":",
                    ))
                    continue

            rebuilt.append(tok)
        new_lines.append(" ".join(rebuilt))

    joined = "\n".join(new_lines)
    joined = re.sub(r"[ \t]+([.,:;?!])", r"\1", joined)
    joined = re.sub(r"([.,:;?!]){2,}", lambda m: m.group(1), joined)
    joined = re.sub(r"[ \t]{2,}", " ", joined)
    joined = re.sub(r" *\n *", "\n", joined).strip()
    return joined, audit
