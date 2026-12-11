"""
postprocess.py: Deterministic Layer-2 clinical dictation post-processing.

Safely handles residual formatting after Whisper LoRA inference without
corrupting clinical terminology, acronyms, or prose:
  1. Context-aware spoken punctuation ('period', 'comma', 'colon', 'new line', 'next paragraph')
  2. Spelled-out name collapsing ('J U D I T H' -> 'JUDITH', 'R O double S' -> 'ROSS')
     while protecting clinical phrases ('Vitamin D', 'B 12', 'A fib', 'D. I saw')
  3. Header date normalization toward clinic M/D/YY style ('November 3, 2026' -> '11/3/26')
"""
from __future__ import annotations

import re

# Nouns/determiners before 'period' or verbs/prepositions after 'period' indicating clinical noun usage
_PERIOD_PRE_BLOCK = {
    "a", "an", "the", "my", "her", "his", "their", "this", "that", "each", "every",
    "no", "one", "last", "next", "first", "second", "same", "short", "long", "brief",
    "entire", "whole", "time", "menstrual", "waiting", "gestational", "latent",
    "postpartum", "refractory", "grace", "missed", "delayed", "irregular", "heavy",
    "another", "extended", "prolonged", "recovery", "healing", "during", "over",
}
_PERIOD_POST_BLOCK = {
    "of", "between", "from", "for", "since", "in", "with", "without", "was", "is",
    "are", "has", "had", "started", "ended", "lasted", "last", "ago", "days", "weeks",
    "months", "years", "pain", "cramps", "bleeding",
}

# Anatomical / diagnostic context around 'colon' that is NOT punctuation
_COLON_PRE_BLOCK = {
    "sigmoid", "ascending", "descending", "transverse", "left", "right", "entire",
    "whole", "normal", "distal", "proximal", "redundant", "spastic", "irritable",
    "the", "her", "his", "a", "into", "of", "in",
}
_COLON_POST_BLOCK = {
    "cancer", "carcinoma", "polyp", "polyps", "mass", "lesion", "obstruction",
    "perforation", "biopsy", "resection", "mucosa", "wall", "lumen", "is", "was",
    "showed", "appears",
}
_SECTION_COLON_HEADERS = {
    "ov", "pe", "fh", "hx", "pmh", "heent", "allg", "med", "meds", "plan",
    "assessment", "impression", "history", "medications", "allergies", "date", "name",
    "cc", "hpi", "ros", "follow-up", "followup",
}

_MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_MONTH_DATE_RE = re.compile(
    r"\b(January|Jan|February|Feb|March|Mar|April|Apr|May|June|Jun|July|Jul|"
    r"August|Aug|September|Sept|Sep|October|Oct|November|Nov|December|Dec)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2,4})\b",
    re.IGNORECASE,
)
_FULL_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b")

# Spelled-out patterns (never match single mixed-case prose words like "a Q" or "D. I")
_HYPHEN_SPELLING_RE = re.compile(r"\b(?:[A-Z]-){2,}[A-Z]\b")
_DOTTED_SPELLING_RE = re.compile(r"\b(?:[A-Z]\.\s*){3,}\b")
_SPACED_UPPER_SPELLING_RE = re.compile(r"\b(?:[A-Z]\s+){2,}[A-Z]\b")
_DOUBLE_LETTER_SPELLING_RE = re.compile(
    r"\b(?:(?:[A-Z]|double\s+[A-Za-z])\s+){2,}(?:[A-Z]|double\s+[A-Za-z])\b"
)

_MULTI_CMD_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\s*\b(?:new|next)\s+paragraph\b[,.]?\s*", re.IGNORECASE), "\n\n"),
    (re.compile(r"\s*\b(?:new|next)\s+line\b[,.]?\s*", re.IGNORECASE), "\n"),
    (re.compile(r"\s*\bquestion\s+mark\b[,.]?", re.IGNORECASE), "?"),
    (re.compile(r"\s*\bexclamation\s+(?:mark|point)\b[,.]?", re.IGNORECASE), "!"),
    (re.compile(r"\s*\bopen\s+parenthes(?:is|es)\b\s*", re.IGNORECASE), " ("),
    (re.compile(r"\s*\bclose\s+parenthes(?:is|es)\b[,.]?", re.IGNORECASE), ")"),
    (re.compile(r"\s*\bsemicolon\b[,.]?", re.IGNORECASE), ";"),
    (re.compile(r"\s*\bcomma\b[,.]?", re.IGNORECASE), ","),
]


def collapse_spelled_names(text: str) -> str:
    """
    Collapse spelled-out uppercase runs safely:
      - 'J U D I T H' -> 'JUDITH'
      - 'J. U. D. I. T. H.' -> 'JUDITH'
      - 'J-U-D-I-T-H' -> 'JUDITH'
      - 'R O double S' -> 'ROSS'
    Protects clinical prose like 'Vitamin D', 'B 12', 'A fib', 'a Q', 'D. I saw'.
    """
    # 1. Hyphenated uppercase >= 3 letters: J-U-D-I-T-H -> JUDITH
    out = _HYPHEN_SPELLING_RE.sub(lambda m: m.group(0).replace("-", ""), text)

    # 2. Dotted uppercase >= 3 letters: J. U. D. I. T. H. -> JUDITH (preserve trailing space)
    def _dotted_repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        letters = "".join(ch for ch in raw if ch.isalpha())
        trail = " " if raw.endswith(" ") else ""
        return letters + trail

    out = _DOTTED_SPELLING_RE.sub(_dotted_repl, out)

    # 3. Runs with 'double <letter>', e.g. 'R O double S' -> 'ROSS'
    def _double_repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        if "double" not in raw.lower():
            return raw
        tokens = raw.split()
        letters: list[str] = []
        i = 0
        while i < len(tokens):
            if tokens[i].lower() == "double" and i + 1 < len(tokens) and len(tokens[i + 1]) == 1 and tokens[i + 1].isalpha():
                letters.extend([tokens[i + 1].upper(), tokens[i + 1].upper()])
                i += 2
            elif len(tokens[i]) == 1 and tokens[i].isupper():
                letters.append(tokens[i])
                i += 1
            else:
                return raw
        return "".join(letters) if len(letters) >= 3 else raw

    out = _DOUBLE_LETTER_SPELLING_RE.sub(_double_repl, out)

    # 4. Pure space-separated >= 3 single uppercase letters: J U D I T H -> JUDITH
    out = _SPACED_UPPER_SPELLING_RE.sub(lambda m: m.group(0).replace(" ", ""), out)
    return out


def _replace_context_word(
    text: str,
    target_word: str,
    symbol: str,
    pre_block: set[str],
    post_block: set[str],
    require_header_before: set[str] | None = None,
) -> str:
    """Replace standalone dictation keyword only when surrounding clinical context agrees."""
    tokens = text.split(" ")
    out: list[str] = []

    for idx, tok in enumerate(tokens):
        core = re.sub(r"[.,;:!?]+$", "", tok).lower()
        if core != target_word:
            out.append(tok)
            continue

        prev_core = re.sub(r"^[^\w/]+|[^\w/]+$", "", tokens[idx - 1]).lower() if idx > 0 else ""
        next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        next_core = re.sub(r"^[^\w/]+|[^\w/]+$", "", next_tok).lower()

        if prev_core in pre_block or next_core in post_block:
            out.append(tok)
            continue

        if require_header_before is not None:
            # Replace 'colon' only after known dictation section labels (e.g. 'OV colon', 'Plan colon')
            if prev_core not in require_header_before:
                out.append(tok)
                continue

        # Replace 'period' only at clip/sentence end or before capitalized/numeric token
        if target_word == "period" and next_tok:
            first_alpha = next((c for c in next_tok if c.isalpha()), None)
            if first_alpha is not None and not first_alpha.isupper() and not next_tok[0].isdigit():
                out.append(tok)
                continue

        if out:
            out[-1] = re.sub(r"[.,:;]+$", "", out[-1]) + symbol
        else:
            out.append(symbol)

    return " ".join(out)


def apply_dictation_commands(text: str) -> str:
    """Convert leftover spoken punctuation commands safely without corrupting medical prose."""
    out = text
    for pat, sym in _MULTI_CMD_PATTERNS:
        out = pat.sub(sym, out)

    out = _replace_context_word(out, "period", ".", _PERIOD_PRE_BLOCK, _PERIOD_POST_BLOCK)
    out = _replace_context_word(
        out,
        "colon",
        ":",
        _COLON_PRE_BLOCK,
        _COLON_POST_BLOCK,
        require_header_before=_SECTION_COLON_HEADERS,
    )

    out = re.sub(r"\s+([.,:;?!])", r"\1", out)
    out = re.sub(r"([.,:;?!]){2,}", lambda m: m.group(1), out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r" *\n *", "\n", out)
    return out.strip()


def format_dates_mdyy(text: str) -> str:
    """Normalize explicit calendar dates (e.g. 'November 3, 2026' or '11/03/2026') to clinic '11/3/26'."""
    def _month_repl(m: re.Match[str]) -> str:
        mo = _MONTH_MAP[m.group(1).lower()]
        da = int(m.group(2))
        yr = m.group(3)[-2:]
        return f"{mo}/{da}/{yr}"

    def _num_repl(m: re.Match[str]) -> str:
        mo = int(m.group(1))
        da = int(m.group(2))
        yr = m.group(3)[-2:]
        if 1 <= mo <= 12 and 1 <= da <= 31:
            return f"{mo}/{da}/{yr}"
        return m.group(0)

    out = _MONTH_DATE_RE.sub(_month_repl, text)
    out = _FULL_NUMERIC_DATE_RE.sub(_num_repl, out)
    return out


def postprocess_transcript(text: str, normalize_dates: bool = True) -> str:
    """Run full Layer-2 deterministic post-processing."""
    out = collapse_spelled_names(text)
    out = apply_dictation_commands(out)
    if normalize_dates:
        out = format_dates_mdyy(out)
    return out.strip()
