"""
pipeline/runner.py: Orchestrates Stages 2-5 on ASR segment outputs (or raw transcript text).

Sequence:
  Stage 2: Audit-logged filters (ghost phrases, cyclic loops, non-English, low confidence)
  Stage 3: Pause-aware idempotent dictation command conversion
  Stage 4: Idempotent clinical number, pain score, strength, currency & spine normalization
  Stage 5: Guarded offline medical lexicon repair (with strict clinical safety rules)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pipeline import AuditEntry, WordToken
from pipeline.commands import convert_commands
from pipeline.filters import filter_segment
from pipeline.lexicon import DEFAULT_LEXICON_PATH, apply_lexicon_correction, load_medical_lexicon
from pipeline.normalize import normalize_clinical_numbers
from postprocess import clean_ws, collapse_body_spelled_acronyms, postprocess_prediction


@lru_cache(maxsize=4)
def _cached_acronyms(path_str: str, mtime_ns: int, size: int) -> Optional[frozenset[str]]:
    lex_data = load_medical_lexicon(path_str)
    acrs = frozenset(
        v.upper()
        for v in (lex_data.get("single_terms") or {}).values()
        if isinstance(v, str) and v.isupper() and 2 <= len(v) <= 8
    )
    return acrs or None


def process_asr_segments(
    segments: Sequence[Dict[str, Any]],
    *,
    rewrite_commands: bool = True,
    normalize_dates: bool = True,
    date_style: str = "preserve",
    name_case: str = "title",
    apply_lexicon: bool = True,
    lexicon_path: Path | str = DEFAULT_LEXICON_PATH,
    collapse_spelled_header: bool = False,
) -> Dict[str, Any]:
    """Run Stages 2-5 over ASR segments [{index, start_sec, end_sec, raw, words?}]."""
    all_audit: List[AuditEntry] = []
    processed_segments: List[Dict[str, Any]] = []
    raw_kept_parts: List[str] = []
    clean_parts: List[str] = []

    effective_date_style = date_style if normalize_dates else "preserve"
    acronyms = None
    if apply_lexicon:
        lp = Path(lexicon_path)
        if lp.is_file():
            lst = lp.stat()
            acronyms = _cached_acronyms(str(lp.resolve()), lst.st_mtime_ns, lst.st_size)

    header_done = False

    for seg in segments:
        idx = int(seg.get("index", len(processed_segments)))
        s_sec = seg.get("start_sec")
        e_sec = seg.get("end_sec")
        raw_txt = clean_ws(seg.get("raw", ""))
        words_raw = seg.get("words") or []
        words = [
            w if isinstance(w, WordToken) else WordToken(
                word=str(w["word"]),
                start=float(w.get("start", 0.0)),
                end=float(w.get("end", 0.0)),
                prob=float(w.get("prob", 1.0)),
            )
            for w in words_raw
        ]

        # Stage 2: Audit-logged filters
        f_txt, f_words, f_audit = filter_segment(
            raw_txt, words=words, segment_index=idx, start_sec=s_sec, end_sec=e_sec
        )
        all_audit.extend(f_audit)
        if not f_txt:
            continue
        raw_kept_parts.append(f_txt)

        # Stage 3: Pause-aware command conversion
        cur_txt = f_txt
        if rewrite_commands:
            cur_txt, cmd_audit = convert_commands(cur_txt, words=f_words)
            for entry in cmd_audit:
                entry.segment_index = idx
                entry.start_sec = s_sec
                entry.end_sec = e_sec
            all_audit.extend(cmd_audit)

        # Stage 4: Number, pain/strength score, currency & spine hyphenation (after Stage 3!)
        cur_txt, norm_audit = normalize_clinical_numbers(
            cur_txt, words=f_words, date_style=effective_date_style
        )
        for entry in norm_audit:
            entry.segment_index = idx
            entry.start_sec = s_sec
            entry.end_sec = e_sec
        all_audit.extend(norm_audit)

        # Stage 5: Guarded medical lexicon correction & body acronym normalization
        if apply_lexicon:
            cur_txt = collapse_body_spelled_acronyms(cur_txt, acronyms=acronyms)
            cur_txt, lex_audit = apply_lexicon_correction(cur_txt, lexicon_path=lexicon_path)
            for entry in lex_audit:
                entry.segment_index = idx
                entry.start_sec = s_sec
                entry.end_sec = e_sec
            all_audit.extend(lex_audit)

        # Collapse spelled-out patient names cleanly on first kept opening segment
        if collapse_spelled_header and not header_done:
            header_done = True
            cur_txt = postprocess_prediction(
                cur_txt,
                rewrite_commands=False,
                normalize_dates=False,
                date_style=effective_date_style,
                name_case=name_case,
            )

        clean_parts.append(cur_txt)
        processed_segments.append({
            "index": idx,
            "start_sec": s_sec,
            "end_sec": e_sec,
            "raw": raw_txt,
            "clean": cur_txt,
            "avg_word_conf": (
                round(sum(w.prob for w in f_words) / len(f_words), 3) if f_words else None
            ),
            "words": [
                {"word": w.word, "start": round(w.start, 2), "end": round(w.end, 2), "prob": round(w.prob, 3)}
                for w in f_words
            ],
        })

    # Re-join preserving explicit paragraph/line breaks introduced by Stage 3
    clean_text = "\n".join(clean_parts).strip() if any("\n" in p for p in clean_parts) else clean_ws(" ".join(clean_parts))
    clean_text = "\n".join(clean_ws(ln) if ln.strip() else "" for ln in clean_text.splitlines()).strip()
    raw_text = clean_ws(" ".join(raw_kept_parts))

    audit_dicts = [a.to_dict() for a in all_audit]
    review_flags = [a for a in audit_dicts if a["action"] in ("flagged", "dropped")]

    return {
        "raw_text": raw_text,
        "clean_text": clean_text,
        "segments": processed_segments,
        "audit_log": audit_dicts,
        "review_flags": review_flags,
    }


def run_text_stages_2_to_5(
    text: str,
    *,
    rewrite_commands: bool = True,
    normalize_dates: bool = True,
    date_style: str = "preserve",
    apply_lexicon: bool = True,
    lexicon_path: Path | str = DEFAULT_LEXICON_PATH,
) -> Dict[str, Any]:
    """Convenience helper for running Stages 2-5 directly on a raw transcript string."""
    return process_asr_segments(
        [{"index": 0, "start_sec": 0.0, "end_sec": 0.0, "raw": text, "words": []}],
        rewrite_commands=rewrite_commands,
        normalize_dates=normalize_dates,
        date_style=date_style,
        apply_lexicon=apply_lexicon,
        lexicon_path=lexicon_path,
    )
