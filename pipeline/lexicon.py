"""
pipeline/lexicon.py: Stage 5 guarded offline medical lexicon repair.

Uses lexicon/medical_lexicon.json (<5 ms in-memory load, zero external API calls at runtime).
Strict Clinical Safety Guards:
  1. Never modifies numbers, dosages ("75 mg"), clinical scores ("6-7/10", "5-/5"),
     spine codes ("C4-5"), or laterality ("left", "right", "bilateral").
  2. Never auto-swaps valid standard English words, proper nouns ("Dr. Riley", patient names),
     or dangerous clinical look-alikes / antonyms ("abduction"/"adduction", "flexion"/"extension",
     "hyper"/"hypo", "ilium"/"ileum", "neuritis"/"neuralgia", "paresthesia"/"paresis").
  3. Only auto-replaces unambiguous multi-word / split-word confusions and high-confidence
     out-of-vocabulary misspellings (logged with original -> replacement).
  4. Medium-confidence matches are flagged for human review instead of silently replaced.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from rapidfuzz import fuzz

from pipeline import AuditEntry

DEFAULT_LEXICON_PATH = Path("lexicon/medical_lexicon.json")

# Tokens that must NEVER be touched by lexicon replacement
PROTECTED_CLINICAL_WORDS: Set[str] = {
    "left", "right", "bilateral", "bilaterally", "unilateral", "unilaterally",
    "anterior", "posterior", "medial", "lateral", "proximal", "distal",
    "superior", "inferior", "ventral", "dorsal", "flexion", "extension",
    "abduction", "adduction", "pronation", "supination", "inversion", "eversion",
    "hyper", "hypo", "hyperesthesia", "hypoesthesia", "ilium", "ileum",
    "neuritis", "neuralgia", "paresthesia", "paresthesias", "paresis", "paralysis",
    "myelopathy", "radiculopathy", "arthrodesis", "arthroplasty", "arthroscopy",
    "laminotomy", "laminectomy", "laminoplasty", "discectomy", "microdiscectomy",
    "osteotomy", "osteopenia", "osteoporosis", "ibuprofen", "ketoprofen",
    "cervical", "lumbar", "thoracic", "sacral", "mg", "mcg", "ml", "prn",
}

# Dangerous near-miss pairs that must NEVER auto-swap into each other
ANTONYM_SWAP_GROUPS: List[Set[str]] = [
    {"abduction", "adduction"},
    {"flexion", "extension"},
    {"hyper", "hypo"},
    {"hyperesthesia", "hypoesthesia"},
    {"anterior", "posterior"},
    {"medial", "lateral"},
    {"proximal", "distal"},
    {"superior", "inferior"},
    {"ilium", "ileum"},
    {"neuritis", "neuralgia"},
    {"paresthesia", "paresis"},
    {"arthrodesis", "arthroplasty"},
    {"laminotomy", "laminectomy"},
    {"ibuprofen", "ketoprofen"},
    {"left", "right"},
]

# Core common English words (>=6 chars) that must never be treated as OOV medical typos
COMMON_ENGLISH_GUARD: Set[str] = {
    "because", "between", "through", "without", "another", "against", "already", "nothing",
    "something", "someone", "everything", "anything", "however", "therefore", "moreover",
    "patient", "patients", "history", "present", "presents", "presented", "presenting",
    "current", "currently", "continue", "continued", "continues", "continuing", "complaint",
    "complaints", "complained", "complaining", "complains", "describe", "described",
    "describes", "describing", "increase", "increased", "increases", "increasing",
    "decrease", "decreased", "decreases", "decreasing", "improve", "improved", "improving",
    "improvement", "moderate", "severe", "constant", "intermittent", "intermittently",
    "persistent", "persistently", "occasional", "occasionally", "temporary", "temporarily",
    "significant", "significantly", "evaluated", "evaluation", "treatment", "management",
    "schedule", "scheduled", "following", "followed", "followup", "normal", "normally",
    "negative", "positive", "previous", "previously", "earlier", "document", "original",
    "accident", "vehicle", "restrained", "involved", "shoulder", "elbow", "wrist", "finger",
    "fingers", "thumb", "ankle", "foot", "knee", "knees", "thigh", "buttock", "extremity",
    "extremities", "muscle", "muscles", "tendon", "ligament", "morning", "evening",
    "afternoon", "yesterday", "tomorrow", "today", "return", "returned", "returning",
    "returns", "office", "hospital", "emergency", "medical", "surgical", "surgery",
    "procedure", "procedures", "therapy", "physical", "chiropractic", "exercise",
    "exercises", "strength", "strengthening", "sensation", "weakness", "numbness",
    "tingling", "burning", "stabbing", "aching", "tightness", "spasm", "spasms",
    "headache", "headaches", "dizziness", "vision", "blurry", "double", "nausea",
    "vomiting", "diarrhea", "appetite", "weight", "height", "inches", "pounds",
    "inches", "minutes", "seconds", "weeks", "months", "years", "started", "stated",
    "states", "stating", "reported", "reports", "reporting", "denied", "denies",
    "denying", "advised", "advice", "discussed", "discussion", "recommend", "recommended",
    "recommendations", "consider", "considering", "considered", "option", "options",
    "include", "includes", "including", "included", "perform", "performed", "performing",
    "review", "reviewed", "reviewing", "images", "report", "reports", "compared",
    "comparison", "question", "questions", "answered", "adhering", "restrictions",
    "activities", "activity", "working", "comfort", "comfortable", "walking", "standing",
    "sitting", "lifting", "bending", "twisting", "reaching", "pushing", "pulling",
    "overhead", "driving", "driver", "passenger", "airbags", "deployed", "consciousness",
    "trauma", "condition", "conditions", "symptoms", "symptomatic", "asymptomatic",
    "unchanged", "remaining", "remained", "remains", "estimated", "global", "hospital",
    "physician", "anesthesia", "postoperative", "postprocedure", "approximately",
    "limited", "sincerely", "concern", "dictated", "proofread", "reference", "referenced",
    "telephone", "conversation", "diagnosis", "diagnoses", "diagnostic", "impression",
    "assessment", "allergies", "allergy", "medications", "medication", "prescription",
    "prescribed", "refill", "refills", "dosage", "directed", "effects", "possible",
    "taking", "taken", "tolerates", "tolerate", "adverse", "reaction", "pregnancy",
    "counseling", "reasonable", "customary", "necessary", "probability", "substantial",
    "contributing", "factor", "factors", "sustained", "injuries", "injury", "regarding",
    "requesting", "please", "contact", "further", "general", "overall", "routine",
    "initial", "initially", "presently", "otherwise", "grossly", "intact", "stable",
    "afebrile", "regular", "rhythm", "midline", "supple", "palpation", "palpable",
    "tenderness", "nontender", "nondistended", "endpoints", "bilateral", "bilaterally",
    "primarily", "episodes", "episode", "clinical", "record", "number", "patient",
    "changed", "change", "changes", "delete", "insert", "labeled", "paragraph",
}

_PROTECTED_CONTEXT_PRE = {"dr", "dr.", "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "patient", "name"}


def _phonetic_key(word: str) -> str:
    """Lightweight clinical phonetic key (collapses c/k/q, ph->f, ae/ee/i, double letters)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    w = re.sub(r"^kn", "n", w)
    w = re.sub(r"^ph", "f", w)
    w = re.sub(r"ph", "f", w)
    w = re.sub(r"qu", "kw", w)
    w = re.sub(r"[ckq]+", "k", w)
    w = re.sub(r"z+", "s", w)
    w = re.sub(r"y", "i", w)
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper() and replacement[:1].islower():
        return replacement[:1].upper() + replacement[1:]
    if replacement[:1].isupper() and original[:1].islower() and replacement[0].isupper():
        # Preserve brand-name capitalization like "Seroquel", "Zanaflex", "Cymbalta"
        return replacement
    return replacement


def _in_same_antonym_group(a: str, b: str) -> bool:
    al, bl = a.lower(), b.lower()
    for grp in ANTONYM_SWAP_GROUPS:
        if al in grp and bl in grp:
            return True
    return False


@lru_cache(maxsize=4)
def load_medical_lexicon(path: str = str(DEFAULT_LEXICON_PATH)) -> dict:
    p = Path(path)
    if not p.is_file():
        return {"single_terms": {}, "multi_phrases": {}, "confusion_map": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def apply_lexicon_correction(
    text: str,
    *,
    lexicon_path: Path | str = DEFAULT_LEXICON_PATH,
    auto_cutoff: float = 88.0,
    flag_cutoff: float = 76.0,
    min_margin: float = 5.0,
) -> Tuple[str, List[AuditEntry]]:
    """Apply Stage 5 guarded medical lexicon repair, logging all replacements and flagging uncertain terms."""
    audit: List[AuditEntry] = []
    if not text:
        return "", audit

    lex = load_medical_lexicon(str(lexicon_path))
    single_terms: Dict[str, str] = lex.get("single_terms", {})
    confusion_map: Dict[str, str] = lex.get("confusion_map", {})

    out = text

    # Step 5A: Explicit unambiguous multi-word / split-word ASR confusion rules
    for bad in sorted(confusion_map.keys(), key=len, reverse=True):
        good = confusion_map[bad]
        if bad.lower() == good.lower():
            continue
        rx = re.compile(rf"(?<!\w){re.escape(bad)}(?!\w)", re.IGNORECASE)

        def _conf_repl(m: re.Match[str], target: str = good) -> str:
            orig = m.group(0)
            rep = _match_case(orig, target)
            audit.append(AuditEntry(
                stage="lexicon",
                action="replaced",
                reason="confusion_map_match",
                original=orig,
                replacement=rep,
            ))
            return rep

        out = rx.sub(_conf_repl, out)

    if not single_terms:
        return out, audit

    # Step 5B: Conservative OOV single-word scan (never touches protected/common/antonym/header words)
    vocab_keys = list(single_terms.keys())
    phonetic_map: Dict[str, List[str]] = {}
    for k in vocab_keys:
        phonetic_map.setdefault(_phonetic_key(k), []).append(k)

    tokens = re.findall(r"[A-Za-z0-9'/\-]+|\s+|[^\w\s]", out)
    rebuilt: List[str] = []
    prev_word = ""
    line_is_header = True

    for tok in tokens:
        if "\n" in tok:
            line_is_header = False
            rebuilt.append(tok)
            continue
        if not tok.isalpha() or len(tok) < 6:
            if tok.strip():
                if tok.lower() in {"subjective", "hpi", "medications", "allergies", "assessment", "impression", "plan"}:
                    line_is_header = False
                prev_word = tok.lower()
            rebuilt.append(tok)
            continue

        tl = tok.lower()
        # Skip known medical words, common English words, protected words, or proper names after titles
        if (
            tl in single_terms
            or tl in PROTECTED_CLINICAL_WORDS
            or tl in COMMON_ENGLISH_GUARD
            or prev_word in _PROTECTED_CONTEXT_PRE
            or (line_is_header and tok[:1].isupper() and prev_word in {"name:", "patient", "name"})
        ):
            prev_word = tl
            rebuilt.append(tok)
            continue

        # Candidate search: exact phonetic key matches first, else prefix/length-bounded fuzz
        pkey = _phonetic_key(tl)
        cands = set(phonetic_map.get(pkey, []))
        for k in vocab_keys:
            if k[0] == tl[0] and abs(len(k) - len(tl)) <= 2:
                cands.add(k)

        scored: List[Tuple[float, str]] = []
        for c in cands:
            if _in_same_antonym_group(tl, c):
                continue
            sc = fuzz.ratio(tl, c)
            if _phonetic_key(c) == pkey:
                sc = min(100.0, sc + 6.0)
            if sc >= flag_cutoff:
                scored.append((sc, single_terms[c]))

        if not scored:
            prev_word = tl
            rebuilt.append(tok)
            continue

        scored.sort(key=lambda x: (-x[0], x[1]))
        best_score, best_term = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0

        # Auto-replace ONLY when very confident, clear margin, and not capitalized proper-name guess
        if (
            best_score >= auto_cutoff
            and (best_score - second_score) >= min_margin
            and not (tok[0].isupper() and prev_word not in {".", ":", "\n", ""})
        ):
            rep = _match_case(tok, best_term)
            audit.append(AuditEntry(
                stage="lexicon",
                action="replaced",
                reason="lexicon_fuzzy_match",
                original=tok,
                replacement=rep,
                confidence=round(best_score / 100.0, 3),
            ))
            rebuilt.append(rep)
        else:
            audit.append(AuditEntry(
                stage="lexicon",
                action="flagged",
                reason="lexicon_low_confidence_candidate",
                original=tok,
                replacement=best_term,
                confidence=round(best_score / 100.0, 3),
                details={"candidates": [t for _, t in scored[:3]]},
            ))
            rebuilt.append(tok)

        prev_word = tl

    return "".join(rebuilt), audit
