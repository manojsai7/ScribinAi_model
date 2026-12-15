"""
postprocess.py: Safe Layer-2 clinical dictation post-processing.

Preserves clinical abbreviations/phrases in the body while optionally repairing:
  1. Spelled-out patient names strictly in the header (before the first date),
     rendering Title Case ('Linda Weiss', 'Judith', "O'Brien", 'Weiss') matching
     clinic conventions without corrupting body acronyms ('Vitamin D', 'B 12', 'A fib').
  2. Context-guarded residual spoken formatting keywords ('period', 'comma', 'colon',
     'new line', 'next paragraph') while protecting medical nouns ('missed her period',
     'period of six months', 'sigmoid colon', 'colon cancer').
  3. Clinic M/D/YY header date formatting ('November 3, 2026' / '11/03/2026' -> '11/3/26').
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

DATE_RE = re.compile(r"(?<![\d/-])(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})(?![\d/])")

_CHAR_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u00a0": " ", "\u2009": " ", "\u200b": "",
})

_LETTER_WORDS = {
    "bee": "b", "be": "b", "see": "c", "sea": "c", "dee": "d", "gee": "g", "jay": "j",
    "kay": "k", "oh": "o", "pea": "p", "pee": "p", "queue": "q", "cue": "q", "are": "r",
    "tee": "t", "tea": "t", "you": "u", "vee": "v", "ex": "x", "why": "y", "zee": "z",
    "zed": "z", "ay": "a", "eye": "i",
}
_HYPHEN_SPELL = re.compile(r"(?<![A-Za-z])([A-Za-z])-(?=[A-Za-z](?![A-Za-z]))")

# Nouns/determiners before or after 'period' indicating clinical noun usage (NOT punctuation)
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
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_DATE_RE = re.compile(
    r"\b(January|Jan|February|Feb|March|Mar|April|Apr|May|June|Jun|July|Jul|"
    r"August|Aug|September|Sept|Sep|October|Oct|November|Nov|December|Dec)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2,4})\b",
    re.IGNORECASE,
)
_FULL_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b")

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


def clean_ws(text: Optional[str]) -> str:
    """Map curly quotes / odd spaces to ASCII and collapse whitespace. Keeps case and punctuation."""
    return re.sub(r"\s+", " ", (text or "").translate(_CHAR_MAP)).strip()


def _as_letter(tok: str, allow_words: bool) -> Optional[str]:
    t = tok.lower().rstrip(".")
    if len(t) == 1 and t.isalpha():
        return t
    if allow_words and t in _LETTER_WORDS:
        return _LETTER_WORDS[t]
    return None


def _split_known(letters: str, known: Iterable[str]) -> Optional[List[str]]:
    known_set = set(known)
    n = len(letters)
    best: List[Optional[List[str]]] = [None] * (n + 1)
    best[0] = []
    for i in range(1, n + 1):
        for j in range(i):
            if best[j] is not None and letters[j:i] in known_set:
                cand = best[j] + [letters[j:i]]
                if best[i] is None or len(cand) < len(best[i]):
                    best[i] = cand
    return best[n]


_NOT_HEADER_WORDS = {
    "the", "an", "was", "is", "were", "on", "in", "at", "of", "for", "to", "and",
    "with", "seen", "today", "dated", "since", "from", "by", "her", "his", "she", "he",
}
_HAS_SPELLED_HINT = re.compile(
    r"(?:(?<![A-Za-z])[A-Za-z](?:[\s.\-,]+(?=[A-Za-z](?![A-Za-z]))){1,}[A-Za-z](?![A-Za-z])"
    r"|\bdouble\s+[A-Za-z]\b)",
    re.IGNORECASE,
)
_HEAD_DATE_LABEL_RE = re.compile(
    r"(?:^|\s)\b(?:date(?:\s+of\s+(?:service|consultation|visit|exam|evaluation|dictation|birth))?|"
    r"dos|dob|visit\s+date|dictation\s+date)\s*:\s*$",
    re.IGNORECASE,
)
_LABELED_HEADER_NAME_RE = re.compile(
    r"\b(?:patient\s+name|patient|name)\s*:\s*(.*?)(?=\s*\b(?:record\s*#|mrn\s*#?|chart\s*#?|id\s*#?|acct\s*#?|date(?:\s+of\s+[a-z]+)?|dos|dob|visit\s+date|dictation\s+date)\s*:|$)",
    re.IGNORECASE,
)


def collapse_spelled_letters(
    text: str,
    names: Optional[Iterable[str]] = None,
    name_case: str = "title",
) -> str:
    """'R O N N I E P R I C E' | 'J. U. D. I. T. H.' | 'J-U-D-I-T-H' | 'W E I double S'
    -> Title Case (or UPPER if name_case='upper'). Intended for HEADER only."""
    canon: Dict[str, str] = {}
    for nm in names or ():
        key = re.sub(r"[^a-z]", "", nm.lower())
        if key:
            canon[key] = nm
    text = _HYPHEN_SPELL.sub(r"\1 ", text)
    toks = re.findall(r"[A-Za-z]+(?:['\-][A-Za-z]+)*\.?|[,|]|\S+", text)
    out: List[str] = []
    run: List[str] = []
    raw: List[str] = []
    prev: Optional[str] = None

    def render(word: str) -> str:
        if word in canon:
            return canon[word]
        return word.upper() if name_case == "upper" else word.capitalize()

    def flush() -> None:
        nonlocal run, raw, prev
        if len(run) >= 2:
            word = "".join(run)
            if prev is not None and re.sub(r"[^a-z]", "", prev.lower()) == word:
                pass
            else:
                pieces = None if (word in canon or not canon) else _split_known(word, canon)
                for piece in (pieces or [word]):
                    out.append(render(piece))
                    prev = out[-1]
        elif raw:
            out.append(raw[0])
        run, raw = [], []

    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok in {",", "|"}:
            was_spelling = len(run) >= 2
            flush()
            if not was_spelling:
                if out:
                    out[-1] = out[-1] + tok
                else:
                    out.append(tok)
        elif tok.lower() == "double" and i + 1 < len(toks) and _as_letter(toks[i + 1], False):
            letter = _as_letter(toks[i + 1], False)
            run += [letter, letter]
            raw += [tok, toks[i + 1]]
            i += 1
        else:
            letter = _as_letter(tok, allow_words=bool(run))
            if letter:
                run.append(letter)
                raw.append(tok)
            else:
                flush()
                out.append(tok)
                prev = tok
        i += 1
    flush()
    return " ".join(out)


def _replace_context_word(
    text: str,
    target_word: str,
    symbol: str,
    pre_block: set[str],
    post_block: set[str],
    require_header_before: set[str] | None = None,
) -> str:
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

        if prev_core in pre_block:
            out.append(tok)
            continue
        if require_header_before is not None:
            if prev_core not in require_header_before:
                out.append(tok)
                continue
        elif next_core in post_block:
            out.append(tok)
            continue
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
    """Safely convert leftover spoken dictation commands without corrupting clinical prose."""
    out = text
    for pat, sym in _MULTI_CMD_PATTERNS:
        out = pat.sub(sym, out)

    out = _replace_context_word(out, "period", ".", _PERIOD_PRE_BLOCK, _PERIOD_POST_BLOCK)
    out = _replace_context_word(
        out, "colon", ":", _COLON_PRE_BLOCK, _COLON_POST_BLOCK, require_header_before=_SECTION_COLON_HEADERS
    )
    out = re.sub(r"\s+([.,:;?!])", r"\1", out)
    out = re.sub(r"([.,:;?!]){2,}", lambda m: m.group(1), out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r" *\n *", "\n", out)
    return out.strip()


def format_dates_mdyy(text: str) -> str:
    """Normalize explicit calendar dates ('November 3, 2026' or '11/03/2026') to '11/3/26'."""
    def _month_repl(m: re.Match[str]) -> str:
        mo = _MONTH_MAP[m.group(1).lower()]
        da = int(m.group(2))
        yr = m.group(3)[-2:]
        return f"{mo}/{da}/{yr}"

    def _num_repl(m: re.Match[str]) -> str:
        mo, da, yr = int(m.group(1)), int(m.group(2)), m.group(3)[-2:]
        if 1 <= mo <= 12 and 1 <= da <= 31:
            return f"{mo}/{da}/{yr}"
        return m.group(0)

    return _FULL_NUMERIC_DATE_RE.sub(_num_repl, _MONTH_DATE_RE.sub(_month_repl, text))


def postprocess_prediction(
    text: str,
    names: Optional[Iterable[str]] = None,
    max_header_tokens: int = 40,
    rewrite_commands: bool = True,
    normalize_dates: bool = True,
    date_style: str = "mdyy",
    name_case: str = "title",
) -> str:
    """Layer-2 deterministic repair:
      1. Collapse spelled-out letters strictly in the header (before first date).
      2. Safely normalize leftover spoken dictation commands (context-guarded).
      3. Optionally standardize header/calendar dates ('mdyy' vs 'preserve').
    Never modifies acronyms/phrases inside the clinical body."""
    t = clean_ws(text)
    if rewrite_commands:
        t = apply_dictation_commands(t)
    if normalize_dates and date_style == "mdyy":
        t = format_dates_mdyy(t)
    m = DATE_RE.search(t)
    if not m:
        return t
    raw_head = t[:m.start()]
    lm = _LABELED_HEADER_NAME_RE.search(raw_head)
    if lm:
        head_name = lm.group(1).strip()
        head_words = head_name.split()
        if (
            len(head_words) > max_header_tokens
            or any(w.lower().strip(".,'-") in _NOT_HEADER_WORDS for w in head_words)
            or not _HAS_SPELLED_HINT.search(head_name)
        ):
            return t
        collapsed = collapse_spelled_letters(head_name, names, name_case=name_case)
        rebuilt_head = f"{raw_head[:lm.start(1)]}{collapsed}{raw_head[lm.end(1):]}"
        return clean_ws(f"{rebuilt_head} {t[m.start():]}")

    lbl_m = _HEAD_DATE_LABEL_RE.search(raw_head)
    label_suffix = lbl_m.group(0).strip() if lbl_m else ""
    head_name = raw_head[:lbl_m.start()].strip() if lbl_m else raw_head
    head_words = head_name.split()
    if (
        len(head_words) > max_header_tokens
        or any(w.lower().strip(".,'-") in _NOT_HEADER_WORDS for w in head_words)
        or not _HAS_SPELLED_HINT.search(head_name)
    ):
        return t
    head = collapse_spelled_letters(head_name, names, name_case=name_case)
    mid = f" {label_suffix} " if label_suffix else " "
    return clean_ws(f"{head}{mid}{t[m.start():]}")
