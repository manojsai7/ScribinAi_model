"""
pipeline/normalize.py: Stage 4 idempotent clinical number, score, currency & spine-level normalizer.

Runs strictly AFTER Stage 3 (commands) so sentence boundaries are finalized.
Handles both spoken-word forms and already-formatted EHR notation idempotently:
  - Pain scale: "six to seven out of ten" / "6 to 7 out of 10" -> "6-7/10"
  - Motor strength: "five minus over five" -> "5-/5", "four plus over five" -> "4+/5"
  - Spine levels (hyphenated):
      "C2, C3, C4" / "C1 C2 C3" / "C2 through C4" -> "C2-C3-C4" / "C1-C2-C3"
      "C4 to C5" / "L4 S1" -> "C4-C5" / "L4-S1"
      "C4-5 and C5-6" stays distinct ("C4-5 and C5-6")
  - Currency: "one hundred eighty thousand dollars" / "180 thousand dollars" -> "$180,000"
  - Flags ambiguous/low-confidence numeric tokens instead of guessing.
"""
from __future__ import annotations

import datetime
import re
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline import AuditEntry, WordToken
from postprocess import _MONTH_MAP, format_dates_mdyy

_WORD_NUMS: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_NUM_PAT = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)"

# Pain scale: "six to seven out of ten" or "8 to 9 out of 10" or "seven out of ten"
_PAIN_RANGE_RE = re.compile(
    rf"\b({_NUM_PAT})\s*(?:to|-|through)\s*({_NUM_PAT})\s+out\s+of\s+(10|ten)\b",
    re.IGNORECASE,
)
_PAIN_SINGLE_RE = re.compile(
    rf"\b({_NUM_PAT})\s+out\s+of\s+(10|ten)\b",
    re.IGNORECASE,
)

# Motor strength: "five minus over five", "4 plus over 5", "five over five" (in exam context)
_STRENGTH_MOD_RE = re.compile(
    rf"\b({_NUM_PAT})\s+(minus|plus)\s+(?:over|out\s+of)\s+(5|five)\b",
    re.IGNORECASE,
)
_STRENGTH_PLAIN_RE = re.compile(
    r"\b(strength(?:\s+is|\s+at)?|reveals|otherwise|motor)\s+(" + _NUM_PAT + r")\s+(?:over|out\s+of)\s+(5|five)\b",
    re.IGNORECASE,
)

# Spine level multi-item sequences: "C2, C3, C4" or "C1, C2, and C3" or "C1 C2 C3" or "L3, L4, L5, S1"
_SPINE_TOK = r"[CTLS]\d{1,2}"
_SPINE_LIST_RE = re.compile(
    rf"\b({_SPINE_TOK})(?:(?:\s*,\s*(?:and\s+)?|\s+)(?:{_SPINE_TOK})){{1,5}}\b"
)
_SPINE_THRU_RE = re.compile(
    rf"\b({_SPINE_TOK})\s+(?:to|through|thru)\s+({_SPINE_TOK})\b",
    re.IGNORECASE,
)
# Shorthand like "C4 five" or "C4 to 5" -> "C4-5"
_SPINE_SHORT_RE = re.compile(
    rf"\b([CTLS])(\d)\s+(?:to|-|through)?\s*({_NUM_PAT})\b",
    re.IGNORECASE,
)

# Currency: "one hundred eighty thousand dollars" / "180 thousand dollars" / "$7500"
_DOLLAR_NUM_THOUSAND_RE = re.compile(
    r"\b(\d{1,3})\s+thousand\s+dollars?\b",
    re.IGNORECASE,
)
_DOLLAR_WORDS_THOUSAND_RE = re.compile(
    r"\b(?:(one|two|three|four|five|six|seven|eight|nine)\s+hundred(?:\s+and)?\s+)?"
    r"(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)?(?:\s*[-]?\s*"
    r"(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen))?\s+thousand\s+dollars?\b",
    re.IGNORECASE,
)
_DOLLAR_PLAIN_RE = re.compile(
    r"\b(\d{1,3}(?:,\d{3})+|\d{3,6})\s+dollars?\b",
    re.IGNORECASE,
)

# Ambiguous patterns that must be flagged rather than guessed
_AMBIGUOUS_NUM_RE = re.compile(
    r"\b(?:\d+\s*/\s*(?![\d])|\d+\s*-\s*/\s*(?!5\b)|minus\s+over\s+five|plus\s+over\s+five|"
    r"([CTLS]\d+)-\1|\d+\s*[Mm]0)\b",
    re.IGNORECASE,
)

_FOUR_PLUS_PART_DATE_RE = re.compile(r"(?:\d{1,4}[/-]){3,}\d{1,4}")
_HEADER_NUMERIC_DATE_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2}|\d{4})$")
_HEADER_MONTH_DATE_RE = re.compile(
    r"^(January|Jan|February|Feb|March|Mar|April|Apr|May|June|Jun|July|Jul|"
    r"August|Aug|September|Sept|Sep|October|Oct|November|Nov|December|Dec)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2}|\d{4})$",
    re.IGNORECASE,
)


def _expand_two_digit_year(y2: int, *, prefer_past: bool) -> int:
    cur_yy = datetime.date.today().year % 100
    is_prev_century = (y2 > cur_yy) if prefer_past else (y2 > cur_yy + 1)
    return (1900 + y2) if is_prev_century else (2000 + y2)


def normalize_header_date(raw: str, *, prefer_past: bool = False) -> Tuple[str, bool]:
    """Validate and normalize header dates (MM/DD/YYYY). Rejects 4-part slash dates and invalid calendar dates."""
    s = (raw or "").strip()
    if not s:
        return ("", False)
    if _FOUR_PLUS_PART_DATE_RE.search(s):
        return (s, False)

    m_num = _HEADER_NUMERIC_DATE_RE.fullmatch(s)
    if m_num:
        mo, da, yr_s = int(m_num.group(1)), int(m_num.group(2)), m_num.group(3)
        yr = _expand_two_digit_year(int(yr_s), prefer_past=prefer_past) if len(yr_s) == 2 else int(yr_s)
        if not (1900 <= yr <= 2100):
            return (s, False)
        try:
            datetime.date(yr, mo, da)
        except ValueError:
            return (s, False)
        return (f"{mo:02d}/{da:02d}/{yr:04d}", True)

    m_mon = _HEADER_MONTH_DATE_RE.fullmatch(s)
    if m_mon:
        mo = _MONTH_MAP[m_mon.group(1).lower()]
        da = int(m_mon.group(2))
        yr_s = m_mon.group(3)
        yr = _expand_two_digit_year(int(yr_s), prefer_past=prefer_past) if len(yr_s) == 2 else int(yr_s)
        if not (1900 <= yr <= 2100):
            return (s, False)
        try:
            datetime.date(yr, mo, da)
        except ValueError:
            return (s, False)
        return (f"{mo:02d}/{da:02d}/{yr:04d}", True)

    return (s, False)


def _to_int(tok: str) -> Optional[int]:
    tl = tok.strip().lower()
    if tl.isdigit():
        return int(tl)
    return _WORD_NUMS.get(tl)


def _spine_list_repl(m: re.Match[str]) -> str:
    raw = m.group(0)
    # Only join if every separator is comma, space, or trailing "and" (never join across unrelated prose)
    parts = re.findall(_SPINE_TOK, raw)
    if len(parts) < 2:
        return raw
    return "-".join(p.upper() for p in parts)


def _spine_short_repl(m: re.Match[str]) -> str:
    prefix = m.group(1).upper()
    first = int(m.group(2))
    second = _to_int(m.group(3))
    if second is None:
        return m.group(0)
    # Anatomical vertebra range guards (prevents impossible codes like C2-8, L5-12, or S1-2 noise)
    max_level = {"C": 7, "T": 12, "L": 5, "S": 5}.get(prefix)
    if max_level is None or not (1 <= first < second <= max_level):
        return m.group(0)
    return f"{prefix}{first}-{second}"


def normalize_clinical_numbers(
    text: str,
    *,
    words: Optional[Sequence[WordToken]] = None,
    date_style: str = "preserve",
    low_conf_threshold: float = 0.50,
) -> Tuple[str, List[AuditEntry]]:
    """Idempotently normalize spoken pain scales, strength grades, spine levels, currency & dates."""
    audit: List[AuditEntry] = []
    if not text:
        return "", audit

    def log_sub(reason: str, orig: str, repl: str) -> str:
        if orig != repl:
            audit.append(AuditEntry(
                stage="normalize",
                action="replaced",
                reason=reason,
                original=orig,
                replacement=repl,
            ))
        return repl

    out = text

    # 1. Pain ranges & scores (only with explicit "out of ten/10" denominator)
    def _pain_range(m: re.Match[str]) -> str:
        a, b = _to_int(m.group(1)), _to_int(m.group(2))
        if a is None or b is None or not (0 <= a <= b <= 10):
            audit.append(AuditEntry(
                stage="normalize", action="flagged", reason="ambiguous_pain_range", original=m.group(0)
            ))
            return m.group(0)
        return log_sub("pain_scale_range", m.group(0), f"{a}-{b}/10")

    def _pain_single(m: re.Match[str]) -> str:
        a = _to_int(m.group(1))
        if a is None or not (0 <= a <= 10):
            return m.group(0)
        return log_sub("pain_scale_single", m.group(0), f"{a}/10")

    out = _PAIN_RANGE_RE.sub(_pain_range, out)
    out = _PAIN_SINGLE_RE.sub(_pain_single, out)

    # 2. Motor strength grades: "five minus over five" -> "5-/5"
    def _strength_mod(m: re.Match[str]) -> str:
        a = _to_int(m.group(1))
        if a is None or not (0 <= a <= 5):
            return m.group(0)
        sym = "-" if m.group(2).lower() == "minus" else "+"
        return log_sub("motor_strength_grade", m.group(0), f"{a}{sym}/5")

    def _strength_plain(m: re.Match[str]) -> str:
        a = _to_int(m.group(2))
        if a is None or not (0 <= a <= 5):
            return m.group(0)
        return f"{m.group(1)} " + log_sub("motor_strength_grade", f"{m.group(2)} over {m.group(3)}", f"{a}/5")

    out = _STRENGTH_MOD_RE.sub(_strength_mod, out)
    out = _STRENGTH_PLAIN_RE.sub(_strength_plain, out)

    # 3. Spine levels: "C2, C3, C4" / "C1 C2 C3" -> "C2-C3-C4" / "C1-C2-C3"
    out = _SPINE_THRU_RE.sub(
        lambda m: log_sub("spine_level_range", m.group(0), f"{m.group(1).upper()}-{m.group(2).upper()}"),
        out,
    )
    out = _SPINE_LIST_RE.sub(
        lambda m: log_sub("spine_level_hyphenated", m.group(0), _spine_list_repl(m)),
        out,
    )
    out = _SPINE_SHORT_RE.sub(
        lambda m: log_sub("spine_level_short", m.group(0), _spine_short_repl(m)),
        out,
    )

    # 4. Currency ("one hundred eighty thousand dollars" -> "$180,000")
    out = _DOLLAR_NUM_THOUSAND_RE.sub(
        lambda m: log_sub("currency_thousand", m.group(0), f"${int(m.group(1)) * 1000:,}"),
        out,
    )

    def _dollar_words(m: re.Match[str]) -> str:
        h, t, o = m.group(1), m.group(2), m.group(3)
        if not any((h, t, o)):
            return m.group(0)
        val = 0
        if h:
            val += _WORD_NUMS[h.lower()] * 100
        if t:
            val += _WORD_NUMS[t.lower()]
        if o:
            val += _WORD_NUMS[o.lower()]
        if val <= 0:
            return m.group(0)
        return log_sub("currency_words", m.group(0), f"${val * 1000:,}")

    out = _DOLLAR_WORDS_THOUSAND_RE.sub(_dollar_words, out)
    out = _DOLLAR_PLAIN_RE.sub(
        lambda m: log_sub("currency_plain", m.group(0), f"${int(m.group(1).replace(',', '')):,}"),
        out,
    )

    # 5. Date style alignment (preserve MM/DD/YYYY for Roush/Highsmith unless clinic uses mdyy)
    if date_style == "mdyy":
        from postprocess import _FULL_NUMERIC_DATE_RE, _MONTH_DATE_RE
        dated = format_dates_mdyy(out)
        if dated != out:
            for d_rx in (_MONTH_DATE_RE, _FULL_NUMERIC_DATE_RE):
                for dm in d_rx.finditer(out):
                    raw_dt = dm.group(0)
                    norm_dt = format_dates_mdyy(raw_dt)
                    if norm_dt != raw_dt:
                        log_sub("date_mdyy", raw_dt, norm_dt)
            out = dated

    # 6. Flag ambiguous numeric fragments or low-confidence numeric/spine words
    for am in _AMBIGUOUS_NUM_RE.finditer(out):
        audit.append(AuditEntry(
            stage="normalize",
            action="flagged",
            reason="ambiguous_clinical_number",
            original=am.group(0),
        ))

    if words:
        for w in words:
            wt = w.word.strip(".,:;!?")
            if w.prob < low_conf_threshold and re.search(r"\d|^[CTLS]\d", wt):
                audit.append(AuditEntry(
                    stage="normalize",
                    action="flagged",
                    reason="low_confidence_numeric_or_spine_token",
                    original=wt,
                    start_sec=round(w.start, 2),
                    end_sec=round(w.end, 2),
                    confidence=round(w.prob, 3),
                ))

    return out, audit


_FILENAME_NULL_TOKENS = {"", "null", "none", "n/a", "na", "unknown"}
_FILENAME_DOCTOR_RE = re.compile(r"^[A-Z]{2,5}-\d{3,6}$", re.IGNORECASE)
_FILENAME_RECORD_RE = re.compile(r"^[A-Za-z0-9\-]{3,20}$")
_FILENAME_ISO_TS_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})T\d{6}Z?(?![A-Za-z0-9])", re.IGNORECASE)


def _titlecase_filename_name(raw: str) -> str:
    """Convert 'ALEXIE-FONSECA' or 'MARY-ANN-O'BRIEN' into clean Title Case."""
    parts = [p for p in re.split(r"[\s\-]+", raw.strip()) if p]
    out: List[str] = []
    for p in parts:
        # Handle apostrophe names like O'BRIEN -> O'Brien
        if "'" in p:
            sub = [s.capitalize() for s in p.split("'")]
            out.append("'".join(sub))
        else:
            out.append(p.capitalize())
    return " ".join(out)


def parse_audio_filename_metadata(filename: str) -> Dict[str, str]:
    """Parse clinic header metadata from structured audio filenames while excluding null/ignored slots.

    Verified format:
      <doctor_id>_<patient_name>_<record_number>_<sex>_<age>_<dob>_<doi>_<prior_date>_<site>__<YYYY-MM-DDTHHMMSSZ>_.<ext>
    Example:
      DC-22380_ALEXIE-FONSECA_237450_F_42_07-31-1984_05-18-2026_11-16-2026_ONS001__2026-12-02T134653Z_.m4a
      -> {doctor_id: 'DC-22380', patient_name: 'Alexie Fonseca', record_number: '237450',
          dob: '07/31/1984', doi: '05/18/2026', visit_date: '12/02/2026'}
    """
    if not filename:
        return {}
    stem = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", filename.replace("\\", "/").split("/")[-1]).strip()
    if "_" not in stem:
        return {}

    meta: Dict[str, str] = {}
    chunks = stem.split("__")
    prefix_parts = chunks[0].split("_")
    tail_str = " ".join(chunks[1:]) if len(chunks) > 1 else ""

    # Require recognizable leading doctor_id + >= 3 prefix parts to avoid parsing arbitrary filenames
    if len(prefix_parts) < 3 or not _FILENAME_DOCTOR_RE.fullmatch(prefix_parts[0].strip()):
        return {}

    def _clean_slot(idx: int) -> str:
        if idx >= len(prefix_parts):
            return ""
        val = prefix_parts[idx].strip()
        return "" if val.lower() in _FILENAME_NULL_TOKENS else val

    meta["doctor_id"] = prefix_parts[0].strip().upper()

    raw_name = _clean_slot(1)
    if raw_name and re.search(r"[A-Za-z]", raw_name) and not re.search(r"\d", raw_name):
        meta["patient_name"] = _titlecase_filename_name(raw_name)

    raw_rec = _clean_slot(2)
    if raw_rec and _FILENAME_RECORD_RE.fullmatch(raw_rec) and re.search(r"\d", raw_rec):
        meta["record_number"] = raw_rec

    # Slots 3 (sex), 4 (age), 7 (prior/extra date), 8 (site code) are intentionally excluded
    raw_dob = _clean_slot(5)
    if raw_dob:
        norm_dob, ok_dob = normalize_header_date(raw_dob, prefer_past=True)
        if ok_dob:
            meta["dob"] = norm_dob

    raw_doi = _clean_slot(6)
    if raw_doi:
        norm_doi, ok_doi = normalize_header_date(raw_doi, prefer_past=False)
        if ok_doi:
            meta["doi"] = norm_doi

    ts_m = _FILENAME_ISO_TS_RE.search(tail_str) or _FILENAME_ISO_TS_RE.search(stem)
    if ts_m:
        iso_date = f"{ts_m.group(2)}/{ts_m.group(3)}/{ts_m.group(1)}"
        norm_vd, ok_vd = normalize_header_date(iso_date, prefer_past=False)
        if ok_vd:
            meta["visit_date"] = norm_vd

    return meta

