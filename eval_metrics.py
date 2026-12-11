"""
eval_metrics.py: Post-processing and clinical ASR evaluation metrics.

Tracks:
  - Normalized WER & CER (lowercased, punctuation stripped)
  - Raw WER (including punctuation/casing)
  - Header/Name character similarity & exact match (before date)
  - Date accuracy (exact normalized MM/DD/YY(YY) match)
  - Period/punctuation count match rate
"""
from __future__ import annotations

import difflib
import re
from typing import Any

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer

DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
SPACED_LETTERS_RE = re.compile(r"\b([A-Za-z])(?:[\s.\-]+(?=[A-Za-z]\b)){2,}[A-Za-z]\b")
# Match a standalone run of >= 2 single letters separated by spaces/dots/hyphens
LETTER_RUN_RE = re.compile(r"\b(?:[A-Za-z][\s.\-]+){1,}[A-Za-z]\b")

COMMAND_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\s*\bnew paragraph\b[,.]?\s*", re.IGNORECASE), "\n\n"),
    (re.compile(r"\s*\bnew line\b[,.]?\s*", re.IGNORECASE), "\n"),
    (re.compile(r"\s*\bperiod\b[,.]?", re.IGNORECASE), "."),
    (re.compile(r"\s*\bcomma\b[,.]?", re.IGNORECASE), ","),
    (re.compile(r"\s*\bcolon\b[,.]?", re.IGNORECASE), ":"),
    (re.compile(r"\s*\bsemicolon\b[,.]?", re.IGNORECASE), ";"),
    (re.compile(r"\s*\bquestion mark\b[,.]?", re.IGNORECASE), "?"),
]


def collapse_spelled_names(text: str) -> str:
    """Collapse spelled-out letter sequences like 'J U D I T H' or 'J. U. D. I. T. H.' -> 'JUDITH'."""
    def _repl(match: re.Match[str]) -> str:
        tokens = re.split(r"[\s.\-]+", match.group(0).strip())
        # Only collapse when every token is a single ASCII letter
        if len(tokens) >= 2 and all(len(t) == 1 and t.isalpha() for t in tokens):
            return "".join(tokens).upper()
        return match.group(0)

    return LETTER_RUN_RE.sub(_repl, text)


def apply_dictation_commands(text: str) -> str:
    """Safety-net replacement for literal spoken punctuation commands."""
    out = text
    for pattern, symbol in COMMAND_PATTERNS:
        out = pattern.sub(symbol, out)
    out = re.sub(r"\s+([.,:;?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def postprocess_transcript(text: str) -> str:
    """Run deterministic post-processing: collapse spelled names + cleanup commands."""
    return apply_dictation_commands(collapse_spelled_names(text))


def normalize_for_wer(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for acoustic WER/CER."""
    s = text.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_first_date(text: str) -> str | None:
    """Return normalized M/D/YY(YY) string if a numeric date is present."""
    m = DATE_RE.search(text)
    if not m:
        return None
    mo, da, yr = int(m.group(1)), int(m.group(2)), m.group(3)
    if len(yr) == 4:
        yr = yr[-2:]
    return f"{mo}/{da}/{yr}"


def extract_header_name(text: str) -> str:
    """Extract text before the first date as the patient name header."""
    m = DATE_RE.search(text)
    if not m:
        return ""
    return normalize_for_wer(text[: m.start()])


def header_similarity(ref: str, hyp: str) -> float | None:
    """Character similarity (0..1) between reference and hypothesis patient name headers."""
    ref_h = extract_header_name(ref)
    if not ref_h:
        return None
    hyp_h = extract_header_name(hyp)
    if not hyp_h:
        # Fallback: compare against prefix of equal word count
        n_words = max(len(ref_h.split()), 2)
        hyp_h = " ".join(normalize_for_wer(hyp).split()[:n_words])
    return float(difflib.SequenceMatcher(None, ref_h.replace(" ", ""), hyp_h.replace(" ", "")).ratio())


def compute_dataset_metrics(
    references: list[str],
    hypotheses: list[str],
    apply_postprocess: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute corpus-level and per-clip metrics without modifying original inputs."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have identical length.")

    proc_hyps = [postprocess_transcript(h) if apply_postprocess else h for h in hypotheses]

    norm_refs = [normalize_for_wer(r) for r in references]
    norm_hyps = [normalize_for_wer(h) for h in proc_hyps]

    # Filter empty references for jiwer safety
    valid_pairs = [(r, h) for r, h in zip(norm_refs, norm_hyps) if r]
    norm_wer = float(jiwer_wer([r for r, _ in valid_pairs], [h for _, h in valid_pairs])) if valid_pairs else 0.0
    norm_cer = float(jiwer_cer([r for r, _ in valid_pairs], [h for _, h in valid_pairs])) if valid_pairs else 0.0

    raw_pairs = [(r.strip(), h.strip()) for r, h in zip(references, proc_hyps) if r.strip()]
    raw_wer = float(jiwer_wer([r for r, _ in raw_pairs], [h for _, h in raw_pairs])) if raw_pairs else 0.0

    date_total, date_hits = 0, 0
    header_sims: list[float] = []
    header_exact, header_total = 0, 0
    period_exact, period_total = 0, 0
    per_row: list[dict[str, Any]] = []

    for ref, hyp, nr, nh in zip(references, proc_hyps, norm_refs, norm_hyps):
        clip_wer = float(jiwer_wer(nr, nh)) if nr else 0.0
        ref_date = extract_first_date(ref)
        hyp_date = extract_first_date(hyp)
        date_ok: bool | None = None
        if ref_date is not None:
            date_total += 1
            date_ok = ref_date == hyp_date
            if date_ok:
                date_hits += 1

        h_sim = header_similarity(ref, hyp)
        if h_sim is not None:
            header_sims.append(h_sim)
            header_total += 1
            if extract_header_name(ref) == extract_header_name(hyp):
                header_exact += 1

        ref_periods = ref.count(".")
        hyp_periods = hyp.count(".")
        if ref_periods > 0:
            period_total += 1
            if ref_periods == hyp_periods:
                period_exact += 1

        per_row.append({
            "norm_wer": round(clip_wer, 4),
            "date_match": date_ok,
            "header_char_sim": round(h_sim, 4) if h_sim is not None else None,
            "ref_periods": ref_periods,
            "hyp_periods": hyp_periods,
            "processed_hyp": hyp,
        })

    summary = {
        "num_clips": len(references),
        "norm_wer_pct": round(norm_wer * 100.0, 2),
        "norm_cer_pct": round(norm_cer * 100.0, 2),
        "raw_wer_pct": round(raw_wer * 100.0, 2),
        "date_accuracy_pct": round(100.0 * date_hits / date_total, 2) if date_total else None,
        "date_samples": date_total,
        "header_mean_char_sim": round(sum(header_sims) / len(header_sims), 4) if header_sims else None,
        "header_exact_match_pct": round(100.0 * header_exact / header_total, 2) if header_total else None,
        "header_samples": header_total,
        "period_count_match_pct": round(100.0 * period_exact / period_total, 2) if period_total else None,
    }
    return summary, per_row
