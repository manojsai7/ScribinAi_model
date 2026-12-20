"""
pipeline/lexicon.py: Stage 5 guarded offline medical lexicon repair.

Uses lexicon/medical_lexicon.json + lexicon/english_words_50k.txt.gz (loaded in <20 ms; zero PHI).
Strict Clinical Safety Guards:
  1. Never modifies numbers, dosages ("75 mg"), clinical scores ("6-7/10", "5-/5"),
     spine codes ("C4-5"), or laterality ("left", "right", "bilateral").
  2. Uses a 35,000+ general English dictionary guard so ordinary English words ("provide",
     "actually", "allowed") are never misclassified as OOV medical typos.
  3. Preserves personal names after titles/headers ("Dr. Riley", "Referred: Robin Weissman")
     and dangerous clinical look-alikes / antonyms ("abduction"/"adduction", "flexion"/"extension",
     "hyper"/"hypo", "ilium"/"ileum", "neuritis"/"neuralgia", "paresthesia"/"paresis").
  4. Handles confusion_map, multi_phrases, adjacent split-word joins, hyphenated medical compounds,
     4-5 char strict edit_distance<=1 OOV typos, and mid-sentence capitalized OOV drug names.
"""
from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from pipeline import AuditEntry

DEFAULT_LEXICON_PATH = Path("lexicon/medical_lexicon.json")
ENGLISH_DICT_PATH = Path("lexicon/english_words_50k.txt.gz")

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
    "cervical", "lumbar", "thoracic", "sacral", "mg", "mcg", "ml", "cc", "prn",
}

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

# Fallback core English guard if english_words_50k.txt.gz is ever absent
COMMON_ENGLISH_GUARD: Set[str] = {
    "provide", "provided", "provides", "providing", "provider", "because", "between", "through",
    "without", "another", "against", "already", "nothing", "something", "someone", "everything",
    "anything", "however", "therefore", "moreover", "actually", "allowed", "addition", "patient",
    "patients", "history", "present", "presents", "presented", "presenting", "current", "currently",
    "continue", "continued", "continues", "continuing", "complaint", "complaints", "complained",
    "complaining", "complains", "describe", "described", "describes", "describing", "increase",
    "increased", "increases", "increasing", "decrease", "decreased", "decreases", "decreasing",
    "improve", "improved", "improving", "improvement", "moderate", "severe", "constant",
    "intermittent", "intermittently", "persistent", "persistently", "occasional", "occasionally",
    "temporary", "temporarily", "significant", "significantly", "evaluated", "evaluation",
    "treatment", "management", "schedule", "scheduled", "following", "followed", "followup",
    "normal", "normally", "negative", "positive", "previous", "previously", "earlier", "document",
    "original", "accident", "vehicle", "restrained", "involved", "shoulder", "elbow", "wrist",
    "finger", "fingers", "thumb", "ankle", "foot", "knee", "knees", "thigh", "buttock",
    "extremity", "extremities", "muscle", "muscles", "tendon", "ligament", "morning", "evening",
    "afternoon", "yesterday", "tomorrow", "today", "return", "returned", "returning", "returns",
    "office", "hospital", "emergency", "medical", "surgical", "surgery", "procedure", "procedures",
    "therapy", "physical", "chiropractic", "exercise", "exercises", "strength", "strengthening",
    "sensation", "weakness", "numbness", "tingling", "burning", "stabbing", "aching", "tightness",
    "spasm", "spasms", "headache", "headaches", "dizziness", "vision", "blurry", "double", "nausea",
    "vomiting", "diarrhea", "appetite", "weight", "height", "inches", "pounds", "minutes",
    "seconds", "weeks", "months", "years", "started", "stated", "states", "stating", "reported",
    "reports", "reporting", "denied", "denies", "denying", "advised", "advice", "discussed",
    "discussion", "recommend", "recommended", "recommendations", "consider", "considering",
    "considered", "option", "options", "include", "includes", "including", "included", "perform",
    "performed", "performing", "review", "reviewed", "reviewing", "images", "report", "compared",
    "comparison", "question", "questions", "answered", "adhering", "restrictions", "activities",
    "activity", "working", "comfort", "comfortable", "walking", "standing", "sitting", "lifting",
    "bending", "twisting", "reaching", "pushing", "pulling", "overhead", "driving", "driver",
    "passenger", "airbags", "deployed", "consciousness", "trauma", "condition", "conditions",
    "symptoms", "symptomatic", "asymptomatic", "unchanged", "remaining", "remained", "remains",
    "estimated", "global", "physician", "anesthesia", "postoperative", "postprocedure",
    "approximately", "limited", "sincerely", "concern", "dictated", "proofread", "reference",
    "referenced", "telephone", "conversation", "diagnosis", "diagnoses", "diagnostic", "impression",
    "assessment", "allergies", "allergy", "medications", "medication", "prescription", "prescribed",
    "refill", "refills", "dosage", "directed", "effects", "possible", "taking", "taken",
    "tolerates", "tolerate", "adverse", "reaction", "pregnancy", "counseling", "reasonable",
    "customary", "necessary", "probability", "substantial", "contributing", "factor", "factors",
    "sustained", "injuries", "injury", "regarding", "requesting", "please", "contact", "further",
    "general", "overall", "routine", "initial", "initially", "presently", "otherwise", "grossly",
    "intact", "stable", "afebrile", "regular", "rhythm", "midline", "supple", "palpation",
    "palpable", "tenderness", "nontender", "nondistended", "endpoints", "bilateral", "bilaterally",
    "primarily", "episodes", "episode", "clinical", "record", "number", "changed", "change",
    "changes", "delete", "insert", "labeled", "paragraph", "painting", "weddings", "wettings",
}

_PROTECTED_CONTEXT_PRE = {"dr", "dr.", "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "patient", "name", "referred", "referred:"}


def _phonetic_key(word: str) -> str:
    """Strict clinical phonetic key (collapses c/k/q, ph->f, ae/ee/i, double letters)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    w = re.sub(r"^kn", "n", w)
    w = re.sub(r"^ph", "f", w)
    w = re.sub(r"^x", "z", w)
    w = re.sub(r"ph", "f", w)
    w = re.sub(r"qu", "kw", w)
    w = re.sub(r"[ckq]+", "k", w)
    w = re.sub(r"z+", "s", w)
    w = re.sub(r"y", "i", w)
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def _loose_phonetic_key(word: str) -> str:
    """Broad articulatory phonetic key folding soft c/s, d/t, b/p, v/f, m/n, j/g for cross-letter candidate lookup."""
    w = re.sub(r"[^a-z]", "", word.lower())
    w = re.sub(r"ph|v|f", "f", w)
    w = re.sub(r"c(?=[eiy])|[zsx]+", "s", w)
    w = re.sub(r"[ckq]+", "k", w)
    w = re.sub(r"[dt]+", "t", w)
    w = re.sub(r"[bp]+", "p", w)
    w = re.sub(r"[mn]+", "m", w)
    w = re.sub(r"[jg]", "j", w)
    w = re.sub(r"y", "i", w)
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper() and replacement[:1].islower():
        return replacement[:1].upper() + replacement[1:]
    if replacement[:1].isupper() and original[:1].islower():
        return replacement
    return replacement


def _in_same_antonym_group(a: str, b: str) -> bool:
    al, bl = a.lower(), b.lower()
    for grp in ANTONYM_SWAP_GROUPS:
        if al in grp and bl in grp:
            return True
    return False


@lru_cache(maxsize=2)
def _load_english_vocab_cached(dict_path: str, mtime_ns: int, size: int, max_words: int) -> Set[str]:
    vocab = set(COMMON_ENGLISH_GUARD)
    p = Path(dict_path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", errors="ignore") as f:
        for i, ln in enumerate(f):
            if i >= max_words:
                break
            w = ln.strip().lower()
            if w:
                vocab.add(w)
    return vocab


def load_english_vocab(dict_path: str = str(ENGLISH_DICT_PATH), max_words: int = 35000) -> Set[str]:
    p = Path(dict_path)
    if not p.is_file():
        return set(COMMON_ENGLISH_GUARD)
    st = p.stat()
    return _load_english_vocab_cached(str(p.resolve()), st.st_mtime_ns, st.st_size, max_words)


@lru_cache(maxsize=4)
def _load_medical_lexicon_cached(path_str: str, mtime_ns: int, size: int) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_medical_lexicon(path: str = str(DEFAULT_LEXICON_PATH)) -> dict:
    p = Path(path)
    if not p.is_file():
        return {"single_terms": {}, "multi_phrases": {}, "confusion_map": {}}
    st = p.stat()
    return _load_medical_lexicon_cached(str(p.resolve()), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=4)
def _compiled_lexicon_index_cached(
    path_str: str, mtime_ns: int, size: int
) -> Tuple[
    List[str],
    Dict[str, str],
    Dict[str, List[str]],
    Dict[str, List[str]],
    Dict[int, List[str]],
    Optional[re.Pattern[str]],
    Dict[str, str],
    Dict[int, List[str]],
    Dict[str, str],
]:
    lex = _load_medical_lexicon_cached(path_str, mtime_ns, size)
    single_terms: Dict[str, str] = lex.get("single_terms", {})
    vocab_keys = list(single_terms.keys())
    strict_map: Dict[str, List[str]] = {}
    loose_map: Dict[str, List[str]] = {}
    vocab_by_len: Dict[int, List[str]] = {}
    for k in vocab_keys:
        strict_map.setdefault(_phonetic_key(k), []).append(k)
        loose_map.setdefault(_loose_phonetic_key(k), []).append(k)
        vocab_by_len.setdefault(len(k), []).append(k)

    raw_conf: Dict[str, str] = lex.get("confusion_map", {})
    conf_lookup: Dict[str, str] = {}
    conf_alts: List[str] = []
    for bad in sorted(raw_conf.keys(), key=len, reverse=True):
        good = raw_conf[bad]
        if bad.lower() != good.lower():
            conf_lookup[bad.lower()] = good
            conf_alts.append(re.escape(bad))
    conf_rx = re.compile(rf"(?<!\w)(?:{'|'.join(conf_alts)})(?!\w)", re.IGNORECASE) if conf_alts else None

    multi_phrases: Dict[str, str] = lex.get("multi_phrases", {})
    multi_by_len: Dict[int, List[str]] = {}
    for mk in multi_phrases:
        wc = len(mk.split())
        if 2 <= wc <= 4:
            multi_by_len.setdefault(wc, []).append(mk)

    return vocab_keys, single_terms, strict_map, loose_map, vocab_by_len, conf_rx, conf_lookup, multi_by_len, multi_phrases


def _compiled_lexicon_index(path: str):
    p = Path(path)
    if not p.is_file():
        return [], {}, {}, {}, {}, None, {}, {}, {}
    st = p.stat()
    return _compiled_lexicon_index_cached(str(p.resolve()), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=4096)
def _lookup_oov_token(
    lex_path_str: str,
    lex_mtime_ns: int,
    lex_size: int,
    tl: str,
    auto_cutoff: float,
    flag_cutoff: float,
    min_margin: float,
) -> Optional[Tuple[str, float, Tuple[str, ...], str]]:
    """Memoized fuzzy+phonetic candidate scorer bucketed by word length (len +- 2)."""
    _, single_terms, strict_map, loose_map, vocab_by_len, _, _, _, _ = _compiled_lexicon_index_cached(
        lex_path_str, lex_mtime_ns, lex_size
    )
    pkey = _phonetic_key(tl)
    lpkey = _loose_phonetic_key(tl)
    cands = set(strict_map.get(pkey, [])) | set(loose_map.get(lpkey, []))

    pool: List[str] = []
    tlen = len(tl)
    for ln in range(max(3, tlen - 2), tlen + 3):
        pool.extend(vocab_by_len.get(ln, ()))
    if pool:
        for c_k, _, _ in process.extract(tl, pool, scorer=fuzz.ratio, score_cutoff=flag_cutoff - 4.0, limit=8):
            cands.add(c_k)

    scored: List[Tuple[float, str, int]] = []
    for c in cands:
        if _in_same_antonym_group(tl, c):
            continue
        sc = fuzz.ratio(tl, c)
        if _phonetic_key(c) == pkey:
            sc = min(100.0, sc + 6.0)
        elif _loose_phonetic_key(c) == lpkey and abs(len(c) - tlen) <= 2:
            sc = min(100.0, sc + 3.0)
        if sc >= flag_cutoff:
            ed = Levenshtein.distance(tl, c)
            scored.append((sc, single_terms[c], ed))

    if not scored:
        return None
    scored.sort(key=lambda x: (-x[0], x[2], x[1]))
    best_score, best_term, best_ed = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    short_ok = (tlen <= 5 and best_ed <= 1 and best_score >= 80.0)
    edit1_oov_ok = (tlen >= 6 and best_ed == 1 and best_score >= 85.0)
    long_ok = (tlen >= 6 and best_score >= auto_cutoff)
    if (short_ok or edit1_oov_ok or long_ok) and (best_score - second_score) >= min_margin:
        tier = "auto_high" if best_score >= 92.0 else "auto"
    else:
        tier = "flag"
    return (best_term, best_score, tuple(t for _, t, _ in scored[:3]), tier)


def _apply_adjacent_split_join(
    text: str,
    single_terms: Dict[str, str],
    english_vocab: Set[str],
    audit: List[AuditEntry],
) -> str:
    """Safely join adjacent word tokens when their concatenation hits a verified OOV medical term (len >= 7)."""
    toks = re.findall(r"[A-Za-z0-9'/\-]+|\s+|[^\w\s]", text)
    word_positions = [i for i, t in enumerate(toks) if t.isalpha()]
    if len(word_positions) < 2:
        return text

    out_toks = list(toks)
    skip_until = -1
    for p_idx in range(len(word_positions) - 1):
        i = word_positions[p_idx]
        j = word_positions[p_idx + 1]
        if i <= skip_until:
            continue
        # Only join when separated solely by a single whitespace token
        if j != i + 2 or not toks[i + 1].isspace():
            continue
        w1, w2 = toks[i], toks[j]
        w1l, w2l = w1.lower(), w2.lower()
        if w1l in PROTECTED_CLINICAL_WORDS or w2l in PROTECTED_CLINICAL_WORDS:
            continue
        joined = w1l + w2l
        if len(joined) < 7 or joined in english_vocab:
            continue
        # Only trigger when at least one side is OOV or tiny split syllable (<= 4 chars), preventing colliding two valid English words arbitrarily
        if (w1l in english_vocab and len(w1l) > 4) and (w2l in english_vocab and len(w2l) > 4):
            continue
        if joined in single_terms:
            rep = _match_case(w1, single_terms[joined])
            orig = f"{w1}{toks[i + 1]}{w2}"
            out_toks[i] = rep
            out_toks[i + 1] = ""
            out_toks[j] = ""
            skip_until = j
            audit.append(AuditEntry(
                stage="lexicon",
                action="replaced",
                reason="lexicon_split_word_join",
                original=orig,
                replacement=rep,
                confidence=0.98,
            ))
    return "".join(out_toks)


def _apply_multi_phrases(
    text: str,
    multi_phrases: Dict[str, str],
    by_len_cands: Dict[int, List[str]],
    english_vocab: Set[str],
    audit: List[AuditEntry],
) -> str:
    """Apply multi_phrases canonicalization when sliding n-gram windows match with high confidence."""
    if not multi_phrases or not by_len_cands:
        return text

    toks = text.split(" ")
    n = len(toks)
    out: List[str] = []
    i = 0
    wc_desc = sorted(by_len_cands.keys(), reverse=True)
    while i < n:
        matched = False
        for wc in wc_desc:
            if i + wc > n:
                continue
            span = toks[i : i + wc]
            raw_span = " ".join(span)
            core_words = [re.sub(r"[^\w']", "", w.lower()) for w in span]
            if any(cw in PROTECTED_CLINICAL_WORDS for cw in core_words):
                continue
            clean_low = " ".join(core_words)
            if clean_low in multi_phrases:
                canon = multi_phrases[clean_low]
                if raw_span.rstrip(".,;:!?") != canon:
                    trail = re.search(r"[.,;:!?]+$", span[-1])
                    punct = trail.group(0) if trail else ""
                    out.append(canon + punct)
                    audit.append(AuditEntry(stage="lexicon", action="replaced", reason="multi_phrase_match", original=raw_span, replacement=canon + punct))
                    i += wc
                    matched = True
                    break
            elif any(cw and cw not in english_vocab for cw in core_words):
                res = process.extractOne(clean_low, by_len_cands[wc], scorer=fuzz.ratio, score_cutoff=90.0)
                if res:
                    best_k, sc, _ = res
                    canon = multi_phrases[best_k]
                    trail = re.search(r"[.,;:!?]+$", span[-1])
                    punct = trail.group(0) if trail else ""
                    out.append(canon + punct)
                    audit.append(AuditEntry(stage="lexicon", action="replaced", reason="multi_phrase_fuzzy_match", original=raw_span, replacement=canon + punct, confidence=round(sc / 100.0, 3)))
                    i += wc
                    matched = True
                    break
        if not matched:
            out.append(toks[i])
            i += 1
    return " ".join(out)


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

    p = Path(lexicon_path)
    if not p.is_file():
        return text, audit
    st = p.stat()
    lex_path_str = str(p.resolve())
    _, single_terms, _, _, _, conf_rx, conf_lookup, multi_by_len, multi_phrases = _compiled_lexicon_index_cached(
        lex_path_str, st.st_mtime_ns, st.st_size
    )
    english_vocab = load_english_vocab()

    out = text

    # Step 5A-1: Single-pass union regex for unambiguous OOV / split-word confusion rules
    if conf_rx is not None:
        def _conf_repl(m: re.Match[str]) -> str:
            orig = m.group(0)
            target = conf_lookup.get(orig.lower(), orig)
            rep = _match_case(orig, target)
            audit.append(AuditEntry(
                stage="lexicon",
                action="replaced",
                reason="confusion_map_match",
                original=orig,
                replacement=rep,
            ))
            return rep

        out = conf_rx.sub(_conf_repl, out)

    if not single_terms:
        return out, audit

    # Step 5A-2: Multi-word phrase & adjacent 2-token split-word join
    out = _apply_multi_phrases(out, multi_phrases, multi_by_len, english_vocab, audit)
    out = _apply_adjacent_split_join(out, single_terms, english_vocab, audit)

    # Step 5B: OOV single-word & hyphenated scan (with 35k+ general English dictionary guard + memoized length-bucket lookup)
    tokens = re.findall(r"[A-Za-z0-9'/\-]+|\s+|[^\w\s]", out)
    rebuilt: List[str] = []
    prev_word = ""
    line_is_header = True

    for tidx, tok in enumerate(tokens):
        if "\n" in tok:
            line_is_header = False
            rebuilt.append(tok)
            continue

        is_alpha_compound = bool(re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)*", tok))
        if not is_alpha_compound or len(tok.replace("-", "")) < 4:
            if tok.strip():
                if tok.lower() in {"subjective", "hpi", "medications", "allergies", "assessment", "impression", "plan", "pmh", "psh", "pe"}:
                    line_is_header = False
                prev_word = tok.lower()
            rebuilt.append(tok)
            continue

        tl = tok.lower()
        if (
            tl in single_terms
            or tl in PROTECTED_CLINICAL_WORDS
            or tl in english_vocab
            or prev_word in _PROTECTED_CONTEXT_PRE
            or (line_is_header and tok[:1].isupper() and prev_word in {"name:", "patient", "name", "referred:", "referred"})
        ):
            prev_word = tl
            rebuilt.append(tok)
            continue

        # Check consecutive capitalized proper-name pair guard without crossing sentence punctuation/newlines
        next_alpha = ""
        for fwd in tokens[tidx + 1 : tidx + 4]:
            if "\n" in fwd or any(ch in fwd for ch in ".,;:!?"):
                break
            if fwd.isalpha():
                next_alpha = fwd
                break
        likely_proper_name_pair = bool(
            tok[:1].isupper() and next_alpha[:1].isupper()
            and prev_word in _PROTECTED_CONTEXT_PRE
        )
        if likely_proper_name_pair:
            prev_word = tl
            rebuilt.append(tok)
            continue

        hit = _lookup_oov_token(lex_path_str, st.st_mtime_ns, st.st_size, tl, auto_cutoff, flag_cutoff, min_margin)
        if hit is None:
            prev_word = tl
            rebuilt.append(tok)
            continue

        best_term, best_score, top_cands, tier = hit
        name_pair_block = (tok[:1].isupper() and next_alpha[:1].isupper() and best_score < 92.0)

        if tier in ("auto_high", "auto") and not name_pair_block:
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
                details={"candidates": list(top_cands)},
            ))
            rebuilt.append(tok)

        prev_word = tl

    return "".join(rebuilt), audit
