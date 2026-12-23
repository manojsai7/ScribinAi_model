"""
eval_metrics.py: Clinical ASR evaluation suite for doctor dictation models
trained on formatted transcripts (never invokes Whisper EnglishTextNormalizer).

Design rules:
  * RAW model output (postprocess=False) is the headline score.
    evaluate_both() reports raw and Layer-2 postprocessed side-by-side.
  * Tracks all comparison criteria:
    - Lexical WER / CER + Body-only WER + Case- & Punctuation-Strict WER / CER
    - Names: exact %, case-insensitive %, case errors, Name CER %, 95% bootstrap CI
    - Dates: semantic value %, exact clinic M/D/YY format %, Date CER %, 95% bootstrap CI
    - Visit tags (e.g. OV:), Numbers/dosages accuracy %, Medical/clinical terminology accuracy %
    - Positional word-aligned punctuation precision/recall/F1 (period, comma, colon, micro-F1)
    - Processing speed (total_audio_min, elapsed_sec, sec_per_audio_min, realtime_factor)
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import re
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import jiwer

from pipeline.english_guard import has_foreign_script
from pipeline.term_repair import NEGATION_WORDS as _NEGATION_WORDS
from postprocess import DATE_RE, clean_ws, collapse_spelled_letters, postprocess_prediction

__all__ = [
    "Header", "clean_ws", "split_header", "canonical_date", "normalize_lexical",
    "collapse_spelled_letters", "postprocess_prediction", "evaluate", "evaluate_both",
    "evaluate_by_group", "bootstrap_ci",
]

_TAG_RE = re.compile(r"\s*([A-Za-z]{1,6})\s*:")
_LABELED_NAME_RE = re.compile(
    r"\b(?:patient\s+name|patient|name)\s*:\s*(.*?)(?=\s*\b(?:record\s*#|mrn\s*#?|chart\s*#?|id\s*#?|acct\s*#?|date(?:\s+of\s+[a-z]+)?|dos|dob|visit\s+date|dictation\s+date)\s*:|$)",
    re.IGNORECASE,
)
_STRUCTURED_DATE_PREFIX_RE = re.compile(
    r"(?:^|\s)\b(?:record\s*#?\s*:\s*[A-Za-z0-9\-]+)?\s*"
    r"(?:date(?:\s+of\s+(?:service|consultation|visit|exam|evaluation|dictation|birth))?|"
    r"dos|dob|visit\s+date|dictation\s+date)\s*:\s*$",
    re.IGNORECASE,
)
_NAME_CHARS = re.compile(r"^[A-Za-z .,'\-]*$")
_NOT_NAME = {
    "the", "an", "was", "is", "were", "on", "in", "at", "of", "for", "to", "and", "with", "seen",
    "patient", "today", "date", "dated", "since", "from", "by", "her", "his", "she", "he",
}

_TRAIL = re.compile(r"[.,:;?!]+$")
_SYMBOLS = {"period": ".", "comma": ",", "colon": ":"}

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_ACRONYM_RE = re.compile(r"\b(?:[A-Z]{2,8}|[A-Z]/[A-Z])\b")
_COMMON_UPPER_WORDS = {
    "THE", "AND", "FOR", "WITH", "SHE", "HER", "HIS", "HAS", "HAD", "WAS", "ARE",
    "NOT", "NEW", "OLD", "YES", "ALL", "ANY", "BUT", "CAN", "DID", "OUT", "OFF",
    "ONE", "TWO", "SIX", "TEN", "DAY", "WEEK", "LEFT", "RIGHT", "SIDE", "PLAN",
}
_MEDICAL_SUFFIX_RE = re.compile(
    r"\b[a-z]{4,}(?:itis|osis|ectomy|otomy|scopy|oma|pathy|algia|emia|uria|plasia|"
    r"mycin|cillin|cycline|statin|prazole|sartan|olol|mab|nib|vir|azole|cort|caine)\b",
    re.IGNORECASE,
)
_DEFAULT_CLINICAL_TERMS = {
    "biopsy", "lesion", "erythema", "pruritus", "alopecia", "melanoma", "carcinoma",
    "eczema", "psoriasis", "acne", "rosacea", "keratosis", "nevus", "nevi",
    "folliculitis", "tinea", "cellulitis", "abscess", "cyst", "nodule", "papule",
    "plaque", "macule", "urticaria", "verruca", "herpes", "impetigo", "vitiligo",
    "botox", "filler", "microneedling", "retinoid", "tretinoin", "hydrocortisone",
    "clobetasol", "ketoconazole", "mupirocin", "doxycycline", "cephalexin",
    "prednisone", "triamcinolone", "lidocaine", "epinephrine", "azithromycin",
    "hypertrophic", "seborrheic", "actinic", "basal", "squamous", "benign",
    "malignant", "subcutaneous", "intralesional", "topical", "erythematous",
    "hyperpigmentation", "keloid", "comedones", "telangiectasia", "cryotherapy",
    "excision", "curettage", "suture", "sutures", "ulcer", "scaling", "crusting",
    "cheek", "forehead", "temple", "nasolabial", "scalp", "eyelid", "mandible",
    "perioral", "glabella", "bilateral", "unilateral", "submalar", "hematoma",
    "flap", "flaps", "viable", "dressing",
}


def canonical_date(month: str, day: str, year: str) -> str:
    """'11','03','2026' -> '11/3/26' (no zero padding, 2-digit year)."""
    return f"{int(month)}/{int(day)}/{year[-2:]}"


def _canon_match(m: re.Match) -> str:
    return canonical_date(m.group(1), m.group(2), m.group(3))


@dataclass
class Header:
    found: bool = False
    name: str = ""
    date_raw: str = ""
    date: str = ""
    tag: str = ""
    body: str = ""
    meta_tokens: str = ""


_SPOKEN_NAME_LASTNAME_RE = re.compile(
    r"^\s*([A-Z][A-Za-z'\-]+),?\s+last\s+name\s+([A-Z][A-Za-z'\-]+)\b(?:\s*,?\s*(?:today'?s\s+)?date(?:\s+is)?\s*)?",
    re.IGNORECASE,
)
_NO_DATE_NAME_RECORD_RE = re.compile(
    r"^\s*(?:Patient\s+Name\s*(?::|\bis\b)\s*)?([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){1,3})\s*[.,;]?\s+"
    r"(?:Medical\s+Record|Record\s*#?|MRN|Medicare)\s*(?:#|Number|is)?\s*:?\s*([A-Za-z0-9\-]{3,})\b",
    re.IGNORECASE,
)


def split_header(text: str, max_name_tokens: int = 8) -> Header:
    """Header = [name] date [TAG:] OR spoken '<First>, last name <Last>, today's date <Date>' / '<Name>. Record #: <ID>'."""
    t = clean_ws(text)
    m = DATE_RE.search(t)
    if not m:
        nm = _NO_DATE_NAME_RECORD_RE.match(t)
        if nm:
            cand = nm.group(1).strip()
            if not any(w.lower().strip(".,'-") in _NOT_NAME for w in cand.split()):
                return Header(True, cand, "", "", "", t[nm.end():].strip(), f"Record #: {nm.group(2)}")
        return Header(body=t)
    before = t[:m.start()]
    lm = _LABELED_NAME_RE.search(before)
    sm = _SPOKEN_NAME_LASTNAME_RE.match(before) if not lm else None
    meta_tokens = ""
    if lm:
        if len(before.split()) > max_name_tokens + 12:
            return Header(body=t)
        name_part = lm.group(1).strip()
        meta_tokens = clean_ws(f"{before[:lm.start(1)]} {before[lm.end(1):]}")
    elif sm:
        name_part = f"{sm.group(1)} {sm.group(2)}"
        meta_tokens = clean_ws(before[sm.end():])
    else:
        name_part = _STRUCTURED_DATE_PREFIX_RE.sub("", before).strip()
    words = name_part.split()
    if (
        len(words) > max_name_tokens
        or not _NAME_CHARS.match(name_part)
        or any(w.lower().strip(".,'-") in _NOT_NAME for w in words)
    ):
        return Header(body=t)
    rest = t[m.end():]
    tag = ""
    tm = _TAG_RE.match(rest)
    if tm:
        tag, rest = tm.group(1), rest[tm.end():]
    return Header(True, name_part.strip(" ,:;-"), m.group(0), _canon_match(m), tag, rest.strip(), meta_tokens)


def _expand(text: str, abbrev: Optional[Dict[str, str]]) -> str:
    if not abbrev:
        return text
    table = {k.lower(): v.lower() for k, v in abbrev.items()}
    pattern = "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True))
    return re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", lambda m: table[m.group(0)], text)


def _plain(text: str) -> str:
    t = DATE_RE.sub(lambda m: _canon_match(m).replace("/", "_"), text.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", t)).strip()


def _body_norm(body: str, abbrev: Optional[Dict[str, str]]) -> str:
    return _plain(_expand(body.lower(), abbrev))


def normalize_lexical(
    text: str,
    abbrev: Optional[Dict[str, str]] = None,
    header: Optional[Header] = None,
    max_name_tokens: int = 8,
) -> str:
    """Normalized text for acoustic WER/CER. Expands abbreviations in BODY only."""
    h = header or split_header(text, max_name_tokens)
    parts: List[str] = []
    if h.found:
        if h.meta_tokens:
            parts.append(_plain(h.meta_tokens))
        if h.name:
            parts.append(_plain(h.name))
        parts.append(h.date.replace("/", "_"))
        if h.tag:
            parts.append(h.tag.lower())
        body = h.body
    else:
        body = clean_ws(text)
    parts.append(_body_norm(body, abbrev))
    return " ".join(p for p in parts if p)


def _tokens(text: str):
    toks = []
    for raw in clean_ws(text).split():
        m = _TRAIL.search(raw)
        mark = m.group(0) if m else ""
        core = raw[: len(raw) - len(mark)]
        key = re.sub(r"[^\w']", "", core.lower())
        if key:
            toks.append((core, mark, key))
    return toks


def _align(ref, pred):
    sm = difflib.SequenceMatcher(None, [t[2] for t in ref], [t[2] for t in pred], autojunk=False)
    pairs = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            pairs += [(ref[i1 + k], pred[j1 + k], op == "equal") for k in range(i2 - i1)]
    return pairs


def _letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def _pct(num: float, den: float) -> Optional[float]:
    return round(100.0 * num / den, 2) if den else None


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    f1 = None if (tp + fp + fn) == 0 else round(100.0 * 2 * tp / (2 * tp + fp + fn), 2)
    return {"precision": _pct(tp, tp + fp), "recall": _pct(tp, tp + fn), "f1": f1, "support": tp + fn}


def _extract_negation_tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z]+", (text or "").lower()) if w in _NEGATION_WORDS]


def _extract_non_date_numbers(text: str) -> List[str]:
    return _NUMBER_RE.findall(DATE_RE.sub(" ", text))


def _extract_clinical_tokens(text: str, extra_terms: set[str]) -> List[str]:
    found: List[str] = []
    for ac in _ACRONYM_RE.findall(text):
        if ac not in _COMMON_UPPER_WORDS:
            found.append(ac.lower())
    for m in _MEDICAL_SUFFIX_RE.findall(text):
        found.append(m.lower())
    for tok in re.findall(r"\b[A-Za-z][A-Za-z\-]{2,}\b", text):
        tl = tok.lower()
        if tl in extra_terms:
            found.append(tl)
    return found


def _multiset_recall(ref_items: List[str], hyp_items: List[str]) -> tuple[int, int]:
    if not ref_items:
        return 0, 0
    pool = list(hyp_items)
    matched = 0
    for item in ref_items:
        if item in pool:
            matched += 1
            pool.remove(item)
    return matched, len(ref_items)


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Optional[List[float]]:
    vals = list(values)
    n = len(vals)
    if n < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return [round(100 * lo, 2), round(100 * hi, 2)]


def _word_stats(refs: List[str], hyps: List[str]) -> Optional[Dict[str, float]]:
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return None
    out = jiwer.process_words([r for r, _ in pairs], [h for _, h in pairs])
    n_ref = out.hits + out.substitutions + out.deletions
    return {
        "wer": round(100 * out.wer, 2),
        "sub": out.substitutions,
        "del": out.deletions,
        "ins": out.insertions,
        "ref_words": n_ref,
    }


def _cer(refs: List[str], hyps: List[str]) -> Optional[float]:
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return None
    return round(100 * jiwer.cer([r for r, _ in pairs], [h for _, h in pairs]), 2)


def evaluate(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    abbrev: Optional[Dict[str, str]] = None,
    names: Optional[Iterable[str]] = None,
    keywords: Optional[Iterable[str]] = None,
    postprocess: bool = False,
    rewrite_commands: bool = True,
    normalize_dates: bool = True,
    date_style: str = "mdyy",
    name_case: str = "title",
    durations_sec: Optional[Sequence[float]] = None,
    elapsed_sec: Optional[float] = None,
    return_per_clip: bool = False,
):
    """Evaluate predictions. postprocess=False (default) scores RAW model output."""
    if len(references) != len(predictions):
        raise ValueError(f"{len(references)} references but {len(predictions)} predictions")
    refs = [clean_ws(r) for r in references]
    preds = [
        postprocess_prediction(
            p, names,
            rewrite_commands=rewrite_commands,
            normalize_dates=normalize_dates,
            date_style=date_style,
            name_case=name_case,
        )
        if postprocess
        else clean_ws(p)
        for p in predictions
    ]

    clinical_terms = set(_DEFAULT_CLINICAL_TERMS)
    if keywords:
        clinical_terms |= {k.strip().lower() for k in keywords if k.strip()}

    lex_r: List[str] = []; lex_p: List[str] = []
    str_r: List[str] = []; str_p: List[str] = []
    body_r: List[str] = []; body_p: List[str] = []
    name_ref_lc: List[str] = []; name_pred_lc: List[str] = []
    date_ref_raw: List[str] = []; date_pred_raw: List[str] = []
    v_name, v_name_ci, v_date, v_date_fmt, v_tag = [], [], [], [], []
    case_errors = missing_header = false_header = header_clips = no_header_ref = foreign_script_clips = 0
    num_hits = num_total = med_hits = med_total = neg_hits = neg_total = 0
    pc = {s: {"tp": 0, "fp": 0, "fn": 0} for s in _SYMBOLS}
    aligned = ref_tokens = case_ok = case_total = 0
    per_clip: List[dict] = []

    for i, (r, p) in enumerate(zip(refs, preds)):
        if has_foreign_script(p):
            foreign_script_clips += 1
        rh = split_header(r, 8)
        ph = split_header(p, 40 if rh.found else 8)
        lr = normalize_lexical(r, abbrev, rh)
        lp = normalize_lexical(p, abbrev, ph)
        rec: dict = {"index": i, "wer_lexical": None, "header_in_reference": rh.found, "header_in_prediction": ph.found}

        if lr:
            lex_r.append(lr); lex_p.append(lp)
            rec["wer_lexical"] = round(100 * jiwer.wer(lr, lp), 2) if lp else 100.0
        if r:
            str_r.append(r); str_p.append(p)

        nh_hit, nh_tot = _multiset_recall(_extract_non_date_numbers(r), _extract_non_date_numbers(p))
        num_hits += nh_hit; num_total += nh_tot

        mh_hit, mh_tot = _multiset_recall(
            _extract_clinical_tokens(r, clinical_terms),
            _extract_clinical_tokens(p, clinical_terms),
        )
        med_hits += mh_hit; med_total += mh_tot

        ng_hit, ng_tot = _multiset_recall(_extract_negation_tokens(r), _extract_negation_tokens(p))
        neg_hits += ng_hit; neg_total += ng_tot

        if rh.found:
            header_clips += 1
            br = _body_norm(rh.body, abbrev)
            if br:
                body_r.append(br); body_p.append(_body_norm(ph.body if ph.found else p, abbrev))
            if not ph.found:
                missing_header += 1
            v_date.append(float(ph.found and rh.date == ph.date))
            v_date_fmt.append(float(ph.found and rh.date_raw == ph.date_raw))
            date_ref_raw.append(rh.date_raw)
            date_pred_raw.append(ph.date_raw if ph.found else "")
            rec["date_value_ok"], rec["date_format_ok"] = bool(v_date[-1]), bool(v_date_fmt[-1])
            if rh.name:
                exact = ph.found and rh.name == ph.name
                ci = ph.found and _letters(rh.name) == _letters(ph.name)
                v_name.append(float(exact)); v_name_ci.append(float(ci))
                case_errors += int(ci and not exact)
                name_ref_lc.append(rh.name.lower())
                name_pred_lc.append(ph.name.lower() if ph.found else "")
                rec["name_exact"], rec["name_case_insensitive"] = bool(exact), bool(ci)
            if rh.tag:
                v_tag.append(float(ph.found and rh.tag == ph.tag))
        else:
            no_header_ref += 1
            false_header += int(ph.found)

        rt, pt = _tokens(r), _tokens(p)
        ref_tokens += len(rt)
        for (rc, rm, _), (pc_, pm, _), identical in _align(rt, pt):
            aligned += 1
            if identical:
                case_total += 1
                case_ok += int(rc == pc_)
            for sym_name, sym in _SYMBOLS.items():
                a, b = rm == sym, pm == sym
                if a and b:
                    pc[sym_name]["tp"] += 1
                elif a:
                    pc[sym_name]["fn"] += 1
                elif b:
                    pc[sym_name]["fp"] += 1
        per_clip.append(rec)

    lex = _word_stats(lex_r, lex_p)
    strict = _word_stats(str_r, str_p)
    body = _word_stats(body_r, body_p)

    total_sec = float(sum(durations_sec)) if durations_sec else None
    total_audio_min = round(total_sec / 60.0, 2) if total_sec else None
    sec_per_audio_min = (
        round(elapsed_sec / total_audio_min, 2) if (elapsed_sec is not None and total_audio_min) else None
    )
    rtf = (
        round(elapsed_sec / total_sec, 4) if (elapsed_sec is not None and total_sec and total_sec > 0) else None
    )

    res: Dict[str, object] = {
        "num_clips": len(refs),
        "empty_references_skipped": len(refs) - len(lex_r),
        "wer_lexical_pct": lex["wer"] if lex else None,
        "wer_lexical_substitutions": lex["sub"] if lex else None,
        "wer_lexical_deletions": lex["del"] if lex else None,
        "wer_lexical_insertions": lex["ins"] if lex else None,
        "cer_lexical_pct": _cer(lex_r, lex_p),
        "wer_strict_pct": strict["wer"] if strict else None,
        "cer_strict_pct": _cer(str_r, str_p),
        "wer_lexical_body_pct": body["wer"] if body else None,
        "medical_term_acc_pct": _pct(med_hits, med_total),
        "medical_term_samples": med_total,
        "numbers_acc_pct": _pct(num_hits, num_total),
        "numbers_samples": num_total,
        "negation_acc_pct": _pct(neg_hits, neg_total),
        "negation_samples": neg_total,
        "negation_flips": neg_total - neg_hits,
        "header_clips": header_clips,
        "missing_header_clips": missing_header,
        "false_header_clips": false_header,
        "foreign_script_clips": foreign_script_clips,
        "clips_without_reference_header": no_header_ref,
        "name_clips": len(v_name),
        "name_exact_pct": _pct(sum(v_name), len(v_name)),
        "name_exact_ci95": bootstrap_ci(v_name),
        "name_case_insensitive_pct": _pct(sum(v_name_ci), len(v_name_ci)),
        "name_case_errors": case_errors,
        "name_cer_pct": _cer(name_ref_lc, name_pred_lc),
        "date_clips": len(v_date),
        "date_value_pct": _pct(sum(v_date), len(v_date)),
        "date_value_ci95": bootstrap_ci(v_date),
        "date_format_pct": _pct(sum(v_date_fmt), len(v_date_fmt)),
        "date_cer_pct": _cer(date_ref_raw, date_pred_raw),
        "tag_clips": len(v_tag),
        "tag_exact_pct": _pct(sum(v_tag), len(v_tag)),
        "aligned_word_pct": _pct(aligned, ref_tokens),
        "word_case_acc_pct": _pct(case_ok, case_total),
        "total_audio_min": total_audio_min,
        "elapsed_sec": round(elapsed_sec, 2) if elapsed_sec is not None else None,
        "sec_per_audio_min": sec_per_audio_min,
        "realtime_factor": rtf,
    }
    micro = {"tp": 0, "fp": 0, "fn": 0}
    for sym_name, c in pc.items():
        s = _prf(c["tp"], c["fp"], c["fn"])
        for k in ("precision", "recall", "f1", "support"):
            res[f"{sym_name}_{k}" + ("" if k == "support" else "_pct")] = s[k]
        for k in micro:
            micro[k] += c[k]
    res["punct_micro_f1_pct"] = _prf(**micro)["f1"]
    return (res, per_clip) if return_per_clip else res


def evaluate_both(references, predictions, **kw) -> Dict[str, dict]:
    """Raw model output (headline) and post-processed output, side by side."""
    kw.pop("postprocess", None)
    return {
        "raw": evaluate(references, predictions, postprocess=False, **kw),
        "postprocessed": evaluate(references, predictions, postprocess=True, **kw),
    }


def evaluate_by_group(references, predictions, groups: Sequence[str], **kw) -> Dict[str, dict]:
    if not (len(references) == len(predictions) == len(groups)):
        raise ValueError("references, predictions and groups must have the same length")
    out = {}
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        out[g] = evaluate([references[i] for i in idx], [predictions[i] for i in idx], **kw)
    return out


def _cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate dictation predictions from a CSV file.")
    ap.add_argument("csv")
    ap.add_argument("--ref-col", default="reference")
    ap.add_argument("--pred-col", default="prediction")
    ap.add_argument("--group-col", help="optional column (e.g. doctor) for per-group metrics")
    ap.add_argument("--names", help="text file, one canonical first/last name per line")
    ap.add_argument("--abbrev", help='JSON file such as {"f/u": "follow up", "r": "right"}')
    a = ap.parse_args(argv)
    with open(a.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    refs = [r[a.ref_col] for r in rows]
    preds = [r[a.pred_col] for r in rows]
    kw = {}
    if a.names:
        kw["names"] = [ln.strip() for ln in open(a.names, encoding="utf-8") if ln.strip()]
    if a.abbrev:
        kw["abbrev"] = json.load(open(a.abbrev, encoding="utf-8"))
    if a.group_col:
        result = {"raw": evaluate_by_group(refs, preds, [r[a.group_col] for r in rows], **kw)}
    else:
        result = evaluate_both(refs, preds, **kw)
    json.dump(result, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
