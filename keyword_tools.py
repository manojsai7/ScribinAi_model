"""
keyword_tools.py - handling domain keywords (drug names, anatomy, procedures ...) that are rare or
missing in the training audio.  Three layers, all driven by ONE keyword file (keywords.txt):

  1. MEASURE  coverage_report()  which keywords does the training text actually contain?
              keyword_scores()   does the model get them right on validation/test?
  2. BIAS     build_prompt()     text for Whisper's prompt slot
  3. REPAIR   correct_keywords() conservative fuzzy correction of near-misses, with an audit log

Command line:
  python keyword_tools.py coverage --keywords keywords.txt --csv dataset/DC-22248/nov_2026/train/metadata.csv --min_count 5
  python keyword_tools.py score    --keywords keywords.txt --csv outputs/evaluations/DC-22248/baseline/predictions_validation.csv
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from eval_metrics import clean_ws, split_header


def load_keywords(path: str) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            kw = clean_ws(line.split("#", 1)[0])
            if kw and kw.lower() not in seen:
                seen.add(kw.lower())
                out.append(kw)
    return out


def _regex(keyword: str) -> re.Pattern:
    body = r"\s+".join(re.escape(part) for part in keyword.split())
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def coverage_report(texts: Iterable[str], keywords: Sequence[str], min_count: int = 5) -> List[dict]:
    texts_clean = [clean_ws(t) for t in texts]
    rows = []
    for kw in keywords:
        rx = _regex(kw)
        counts = [len(rx.findall(t)) for t in texts_clean]
        total = sum(counts)
        rows.append({
            "keyword": kw,
            "occurrences": total,
            "clips": sum(1 for c in counts if c),
            "status": "missing" if total == 0 else ("rare" if total < min_count else "ok"),
        })
    return sorted(rows, key=lambda r: (r["occurrences"], r["keyword"].lower()))


def keyword_scores(references: Sequence[str], predictions: Sequence[str], keywords: Sequence[str]) -> dict:
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length")
    refs = [clean_ws(r) for r in references]
    preds = [clean_ws(p) for p in predictions]
    per: Dict[str, dict] = {}
    tp_all = fn_all = fp_all = 0
    for kw in keywords:
        rx = _regex(kw)
        tp = fn = fp = 0
        for r, p in zip(refs, preds):
            in_r, in_p = bool(rx.search(r)), bool(rx.search(p))
            tp += in_r and in_p
            fn += in_r and not in_p
            fp += in_p and not in_r
        per[kw] = {
            "in_reference": tp + fn,
            "found": tp,
            "missed": fn,
            "false_alarms": fp,
            "recall_pct": round(100 * tp / (tp + fn), 2) if tp + fn else None,
        }
        tp_all, fn_all, fp_all = tp_all + tp, fn_all + fn, fp_all + fp
    return {
        "per_keyword": per,
        "recall_pct": round(100 * tp_all / (tp_all + fn_all), 2) if tp_all + fn_all else None,
        "precision_pct": round(100 * tp_all / (tp_all + fp_all), 2) if tp_all + fp_all else None,
        "occurrences_in_reference": tp_all + fn_all,
    }


def build_prompt(
    keywords: Sequence[str],
    max_tokens: int = 120,
    sep: str = ", ",
    count_tokens: Optional[Callable[[str], int]] = None,
) -> str:
    """Join keywords in priority order until token budget (<224 Whisper slot) is full."""
    count = count_tokens or (lambda s: int(len(s) / 2.5) + 1)
    prompt = ""
    for kw in keywords:
        cand = kw if not prompt else prompt + sep + kw
        if count(cand) > max_tokens:
            break
        prompt = cand
    return prompt


_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def _match_case(original: str, replacement: str) -> str:
    if len(original) > 1 and original.isupper():
        return replacement.upper()
    if original[:1].isupper() and replacement[:1].islower():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _best_keyword(cand: str, pool: List[str], cutoff: float, margin: float) -> Optional[Tuple[str, float]]:
    scored = []
    for kw in pool:
        k = kw.lower()
        if k[0] != cand[0] or abs(len(k) - len(cand)) > 3:
            continue
        sm = difflib.SequenceMatcher(None, cand, k)
        if sm.real_quick_ratio() < cutoff or sm.quick_ratio() < cutoff:
            continue
        scored.append((sm.ratio(), kw))
    if not scored:
        return None
    scored.sort(reverse=True)
    best_score, best_kw = scored[0]
    if best_score < cutoff or best_score >= 1.0:
        return None
    if len(scored) > 1 and best_score - scored[1][0] < margin:
        return None
    return best_kw, best_score


def _correct_body(
    body: str,
    keywords: Sequence[str],
    cutoff: float,
    min_len: int,
    margin: float,
    protected: Set[str],
) -> Tuple[str, List[dict]]:
    by_n: Dict[int, List[str]] = {}
    for kw in keywords:
        by_n.setdefault(len(kw.split()), []).append(kw)
    exact = {kw.lower() for kw in keywords}
    toks = list(_WORD.finditer(body))
    fixes: List[dict] = []
    i = 0
    while i < len(toks):
        done = False
        for n in sorted(by_n, reverse=True):
            if i + n > len(toks):
                continue
            win = toks[i:i + n]
            if any(body[win[j].end():win[j + 1].start()].strip() for j in range(n - 1)):
                continue
            words = [t.group(0).lower() for t in win]
            cand = " ".join(words)
            if cand in exact or any(w in protected for w in words) or sum(len(w) for w in words) < min_len:
                continue
            if n == 1 and any(
                cand != k.lower() and (cand.startswith(k.lower()) or k.lower().startswith(cand))
                for k in by_n.get(1, [])
            ):
                continue
            hit = _best_keyword(cand, by_n[n], cutoff, margin)
            if hit:
                kw, score = hit
                start, end = win[0].start(), win[-1].end()
                fixes.append({
                    "original": body[start:end],
                    "replacement": _match_case(body[start:end], kw),
                    "score": round(score, 3),
                    "start": start,
                    "end": end,
                })
                i += n
                done = True
                break
        if not done:
            i += 1
    out = body
    for f in reversed(fixes):
        out = out[:f["start"]] + f["replacement"] + out[f["end"]:]
    return out, fixes


def correct_keywords(
    text: str,
    keywords: Sequence[str],
    cutoff: float = 0.86,
    min_len: int = 5,
    margin: float = 0.04,
    protected: Iterable[str] = (),
    skip_header: bool = True,
) -> Tuple[str, List[dict]]:
    t = clean_ws(text)
    prefix = ""
    body = t
    if skip_header:
        h = split_header(t, 40)
        if h.found and t.endswith(h.body):
            body = h.body
            prefix = t[:len(t) - len(body)]
    corrected, fixes = _correct_body(body, list(keywords), cutoff, min_len, margin, {p.lower() for p in protected})
    return prefix + corrected, fixes


def _read_column(path: str, *cols: str) -> List[List[str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for c in cols:
        if rows and c not in rows[0]:
            sys.exit(f"{path} has no column '{c}' (columns: {list(rows[0])})")
    return [[(r.get(c) or "") for r in rows] for c in cols]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Keyword coverage and scoring")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage", help="occurrences of each keyword in training transcripts")
    c.add_argument("--keywords", required=True)
    c.add_argument("--csv", required=True)
    c.add_argument("--text_col", default="transcription")
    c.add_argument("--min_count", type=int, default=5)
    s = sub.add_parser("score", help="keyword recall/precision of predictions")
    s.add_argument("--keywords", required=True)
    s.add_argument("--csv", required=True)
    s.add_argument("--ref_col", default="reference")
    s.add_argument("--pred_col", default="prediction")
    a = ap.parse_args(argv)
    kws = load_keywords(a.keywords)
    if a.cmd == "coverage":
        (texts,) = _read_column(a.csv, a.text_col)
        rows = coverage_report(texts, kws, a.min_count)
        print(f"{'keyword':32} {'occurrences':>11} {'clips':>6}  status")
        for r in rows:
            print(f"{r['keyword']:32} {r['occurrences']:>11} {r['clips']:>6}  {r['status']}")
        bad = [r for r in rows if r["status"] != "ok"]
        print(f"\n{len(bad)}/{len(rows)} keywords are missing or rare (< {a.min_count}) in the training text.")
    else:
        refs, preds = _read_column(a.csv, a.ref_col, a.pred_col)
        json.dump(keyword_scores(refs, preds, kws), sys.stdout, indent=2, ensure_ascii=False)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
