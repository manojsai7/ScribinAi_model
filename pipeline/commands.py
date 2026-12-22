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
    _SECTION_PUT_RE,
    _TRAILING_DICTATION_CMD_RE,
    _period_pre_blocked,
    clean_ws,
    convert_paired_parentheses,
)

_NEXLINE_RX = re.compile(r"(?:^|(?<=[.,;:!?])\s+|\s+)\bNexline\b[.,]?\s*", re.IGNORECASE)
_PUNCT_PRECEDENCE = {"?": 6, "!": 5, ".": 4, ":": 3, ";": 2, ",": 1}


def _collapse_punct(m: re.Match[str]) -> str:
    seq = m.group(0)
    return max(seq, key=lambda ch: _PUNCT_PRECEDENCE.get(ch, 0))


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
    start_cursor: int = 0,
) -> Tuple[List[Optional[float]], int]:
    """Estimate gap_after (seconds) using a shared monotonic cursor across lines."""
    gaps: List[Optional[float]] = [None] * len(tokens)
    if not words:
        return gaps, start_cursor

    wt_clean = [re.sub(r"[^\w']", "", w.word).lower() for w in words]
    wi = max(0, start_cursor)
    for ti, tok in enumerate(tokens):
        tk = re.sub(r"[^\w']", "", tok).lower()
        if not tk:
            continue
        for probe in range(wi, min(wi + 6, len(words))):
            if wt_clean[probe] == tk:
                if probe + 1 < len(words):
                    gaps[ti] = max(0.0, float(words[probe + 1].start) - float(words[probe].end))
                else:
                    gaps[ti] = 1.0
                wi = probe + 1
                break
    return gaps, wi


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

    before_parens = out
    out = convert_paired_parentheses(out)
    if out != before_parens:
        audit.append(AuditEntry(stage="commands", action="replaced", reason="dictation_command_parentheses", original=before_parens[:80], replacement=out[:80]))
    before_put = out
    out = _SECTION_PUT_RE.sub(lambda m: f"\n\n{m.group(1).strip().upper()}: ", out)
    if out != before_put:
        audit.append(AuditEntry(stage="commands", action="replaced", reason="dictation_section_put", original=before_put[:80], replacement=out[:80]))
    out = _TRAILING_DICTATION_CMD_RE.sub("", out)
    for pat, sym in _MULTI_CMD_PATTERNS:
        if pat.search(out):
            def _log_multi(m: re.Match[str], rep: str = sym) -> str:
                rendered = m.expand(rep)
                audit.append(AuditEntry(
                    stage="commands",
                    action="replaced",
                    reason="dictation_command_multi",
                    original=m.group(0).strip(),
                    replacement=rendered.strip() or repr(rendered),
                ))
                return rendered
            out = pat.sub(_log_multi, out)

    # Convert isolated ASR 'Nexline' between sentences/clauses (never inside medication names)
    if _NEXLINE_RX.search(out):
        def _log_nex(m: re.Match[str]) -> str:
            audit.append(AuditEntry(
                stage="commands",
                action="flagged",
                reason="asr_nexline_command",
                original=m.group(0).strip(),
                replacement="\\n",
            ))
            return "\n"
        out = _NEXLINE_RX.sub(_log_nex, out)

    # Process line-by-line preserving monotonic word timeline cursor across lines
    new_lines: List[str] = []
    word_cursor = 0
    for line in out.split("\n"):
        stripped = line.strip()
        if not stripped:
            new_lines.append("")
            continue
        tokens = stripped.split(" ")
        gaps, word_cursor = _match_word_timeline(tokens, words, start_cursor=word_cursor)
        rebuilt: List[str] = []
        for idx, tok in enumerate(tokens):
            core = re.sub(r"[.,;:!?]+$", "", tok).lower()
            prev_core = re.sub(r"^[^\w/]+|[^\w/]+$", "", tokens[idx - 1]).lower() if idx > 0 else ""
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            next_core = re.sub(r"^[^\w/]+|[^\w/]+$", "", next_tok).lower()

            if core in ("period", "periods"):
                blocked = _period_pre_blocked(core, prev_core) or (next_core in _PERIOD_POST_BLOCK)
                gap_after = gaps[idx]
                next_alpha_tok = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", next_tok)
                next_is_sentence_starter = bool(
                    not next_tok
                    or (next_tok[0].isdigit() and not re.match(r"^\d+/\d+$", next_tok))
                    or (re.match(r"^[A-Z][a-z]+", next_alpha_tok) is not None)
                )
                has_pause = (gap_after is not None and gap_after >= pause_threshold_sec)
                if not blocked and (has_pause or (gap_after is None and next_is_sentence_starter) or not next_tok):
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
    joined = re.sub(r"([.,:;?!]){2,}", _collapse_punct, joined)
    joined = re.sub(r"[ \t]{2,}", " ", joined)
    joined = re.sub(r" *\n *", "\n", joined).strip()
    return joined, audit
