"""
triage_worst_wer.py: Read-only, CPU-only worst-WER clip extractor & root-cause classifier.

Fits into the ScribinAI pipeline in TWO places without modifying metadata.csv or deleting audio:
  1. Post-chunking QC: reads qc_dataset.py's qc_metrics.csv to catch misaligned chunks,
     unspoken headers, and ALL-CAPS labels BEFORE splitting/training.
  2. Post-eval diagnosis: reads baseline_eval.py's predictions_*.csv OR
     benchmark_dc22089_asr.py's *_predictions.json to surface exact model errors.

Usage:
    python triage_worst_wer.py --input outputs/benchmarks/dc22089_v3_on_v3test/dc22089_clean_v2_ct2_predictions.json \
        --out-dir outputs/triage/v3_test
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jiwer

from eval_metrics import normalize_lexical, split_header

_ALLERGY_NEG_RE = re.compile(
    r"\b(?:no\s+known\s+(?:drug\s+)?allerg(?:y|ies)|nkda|denies\s+(?:any\s+)?(?:drug\s+)?allerg(?:y|ies)|no\s+(?:drug\s+)?allerg(?:y|ies))\b",
    re.IGNORECASE,
)
_ALLERGY_POS_RE = re.compile(
    r"\b(?:allerg(?:y|ies)\s+to|allergic\s+to|has\s+(?:drug\s+)?allergies)\b",
    re.IGNORECASE,
)

_ACTION_MAP = {
    "length_mismatch_alignment": "review_alignment",
    "all_caps_label": "fix_casing",
    "header_leak_or_miss": "review_header_alignment",
    "allergy_nkda_flip": "keep_and_stratify",
    "empty_prediction": "review_audio_or_silence",
    "short_clip_high_variance": "keep_monitor",
    "general_or_medical_asr": "keep_hard_speech",
}


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _is_all_caps(text: str) -> bool:
    alpha = [c for c in (text or "") if c.isalpha()]
    return len(alpha) >= 10 and (text or "") == (text or "").upper()


def classify_clip_cause(
    reference: str,
    prediction: str,
    *,
    ref_words: int,
    pred_words: int,
    header_in_ref: bool,
    header_in_pred: bool,
) -> str:
    """Deterministically classify the most likely cause of a high-WER clip."""
    ref_s = (reference or "").strip()
    pred_s = (prediction or "").strip()
    if not pred_s and ref_s:
        return "empty_prediction"
    ref_neg = bool(_ALLERGY_NEG_RE.search(ref_s))
    ref_pos = bool(_ALLERGY_POS_RE.search(ref_s)) and not ref_neg
    pred_neg = bool(_ALLERGY_NEG_RE.search(pred_s))
    pred_pos = bool(_ALLERGY_POS_RE.search(pred_s)) and not pred_neg
    if (ref_neg and not pred_neg) or (ref_pos and pred_neg):
        return "allergy_nkda_flip"
    if _is_all_caps(ref_s):
        return "all_caps_label"
    if header_in_ref != header_in_pred:
        return "header_leak_or_miss"
    if ref_words <= 4:
        return "short_clip_high_variance"
    ratio = (pred_words / ref_words) if ref_words > 0 else 0.0
    if ref_words >= 6 and (ratio < 0.45 or ratio > 2.2):
        return "length_mismatch_alignment"
    return "general_or_medical_asr"


def _load_records(input_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """Auto-detect and load benchmark JSON, baseline_eval CSV, or qc_dataset CSV."""
    suffix = input_path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        items = raw.get("predictions", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        out: List[Dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            out.append({
                "audio_file": str(it.get("audio_file") or it.get("file_name") or ""),
                "reference": str(it.get("reference") or it.get("transcription") or ""),
                "prediction": str(it.get("prediction") or it.get("hyp") or ""),
                "duration": _safe_float(it.get("duration") or it.get("duration_sec")),
                "pre_wer": _safe_float(it.get("wer_lexical")),
            })
        return "benchmark_json", out

    if suffix == ".csv":
        with input_path.open(encoding="utf-8", errors="replace", newline="") as fh:
            rdr = csv.DictReader(fh)
            cols = set(rdr.fieldnames or [])
            rows = list(rdr)
        if {"reference", "prediction"}.issubset(cols):
            schema = "baseline_eval_csv"
            out = [
                {
                    "audio_file": str(r.get("audio_file") or r.get("file_name") or ""),
                    "reference": str(r.get("reference") or ""),
                    "prediction": str(r.get("prediction") or ""),
                    "duration": _safe_float(r.get("duration") or r.get("duration_sec")),
                    "pre_wer": _safe_float(r.get("wer_lexical")),
                }
                for r in rows
            ]
            return schema, out
        # qc_dataset.py schema (qc_metrics.csv)
        schema = "qc_metrics_csv"
        out = []
        for r in rows:
            wer_raw = _safe_float(r.get("wer"))
            # qc_dataset stores wer as fraction (0..1); normalize to percentage (0..100)
            pre_wer_pct = (wer_raw * 100.0) if (wer_raw is not None and wer_raw <= 3.0) else wer_raw
            out.append({
                "audio_file": str(r.get("audio_path") or r.get("audio_file") or r.get("stem") or ""),
                "reference": str(r.get("transcript_text") or r.get("reference") or r.get("transcription") or ""),
                "prediction": str(r.get("asr_text") or r.get("prediction") or ""),
                "duration": _safe_float(r.get("duration_sec") or r.get("duration")),
                "pre_wer": pre_wer_pct,
                "qc_flags": str(r.get("flags") or ""),
                "qc_rejected": str(r.get("rejected") or ""),
            })
        return schema, out

    raise ValueError(f"Unsupported input format '{suffix}'. Expected .json or .csv.")


def analyze_worst_wer(
    input_path: Path | str,
    *,
    top_k: int = 50,
    min_wer: float = 40.0,
    sort_by: str = "impact",
) -> Dict[str, Any]:
    """Analyze per-clip WER, classify causes, and return ranked worst-WER rows + summary."""
    if sort_by not in ("impact", "wer"):
        raise ValueError(f"Invalid sort_by '{sort_by}'. Expected 'impact' or 'wer'.")
    p = Path(input_path)
    schema, recs = _load_records(p)

    scored: List[Dict[str, Any]] = []
    total_ref_words = 0
    total_err_words = 0.0

    for r in recs:
        ref = r["reference"]
        pred = r["prediction"]
        audio_file = r["audio_file"]
        stem = Path(audio_file).stem if audio_file else ""
        rh = split_header(ref, 8) if ref else split_header("", 8)
        ph = split_header(pred, 40 if rh.found else 8) if pred else split_header("", 8)
        lr = normalize_lexical(ref, None, rh) if ref else ""
        lp = normalize_lexical(pred, None, ph) if pred else ""
        ref_words = len(lr.split()) if lr else len(ref.split())
        pred_words = len(lp.split()) if lp else len(pred.split())

        if lr:
            wer_pct = round(100.0 * float(jiwer.wer(lr, lp)), 2) if lp else 100.0
            cer_pct = round(100.0 * float(jiwer.cer(lr, lp)), 2) if lp else 100.0
        elif r.get("pre_wer") is not None:
            wer_pct = round(float(r["pre_wer"]), 2)
            cer_pct = None
        else:
            continue

        err_words = round((wer_pct / 100.0) * max(ref_words, 1), 1)
        total_ref_words += ref_words
        total_err_words += err_words
        ratio = round(pred_words / ref_words, 2) if ref_words > 0 else 0.0
        cause = classify_clip_cause(
            ref,
            pred,
            ref_words=ref_words,
            pred_words=pred_words,
            header_in_ref=rh.found,
            header_in_pred=ph.found,
        )
        scored.append({
            "stem": stem,
            "audio_file": audio_file,
            "duration_sec": r.get("duration"),
            "wer_lexical_pct": wer_pct,
            "cer_lexical_pct": cer_pct,
            "ref_words": ref_words,
            "pred_words": pred_words,
            "length_ratio": ratio,
            "error_words": err_words,
            "likely_cause": cause,
            "recommended_action": _ACTION_MAP[cause],
            "reference": ref,
            "prediction": pred,
        })

    flagged = [x for x in scored if x["wer_lexical_pct"] >= float(min_wer)]
    key_fn = (
        (lambda x: (x["error_words"], x["wer_lexical_pct"]))
        if sort_by == "impact"
        else (lambda x: (x["wer_lexical_pct"], x["error_words"]))
    )
    flagged.sort(key=key_fn, reverse=True)
    top_rows = flagged[:top_k] if top_k > 0 else flagged

    cause_counts = Counter(x["likely_cause"] for x in flagged)
    cause_err_words: Dict[str, float] = {}
    for x in flagged:
        cause_err_words[x["likely_cause"]] = round(cause_err_words.get(x["likely_cause"], 0.0) + x["error_words"], 1)

    return {
        "schema": schema,
        "input_path": str(p),
        "total_clips": len(scored),
        "flagged_clips": len(flagged),
        "min_wer": float(min_wer),
        "sort_by": sort_by,
        "total_ref_words": total_ref_words,
        "flagged_error_words_share_pct": round(100.0 * sum(x["error_words"] for x in flagged) / max(total_err_words, 1.0), 1),
        "cause_counts": dict(cause_counts.most_common()),
        "cause_error_words": dict(sorted(cause_err_words.items(), key=lambda kv: kv[1], reverse=True)),
        "rows": top_rows,
        "all_flagged": flagged,
    }


def write_triage_outputs(
    result: Dict[str, Any],
    out_dir: Path | str,
    *,
    emit_qc_candidates: bool = False,
) -> Dict[str, Path]:
    """Write worst_wer.csv, worst_wer.md, and optional review-only qc_override_candidates.csv."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    csv_path = od / "worst_wer.csv"
    cols = [
        "stem", "audio_file", "duration_sec", "wer_lexical_pct", "cer_lexical_pct",
        "ref_words", "pred_words", "length_ratio", "error_words",
        "likely_cause", "recommended_action", "reference", "prediction",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in result["rows"]:
            w.writerow({k: row.get(k, "") for k in cols})
    written["csv"] = csv_path

    md_path = od / "worst_wer.md"
    lines = [
        "# Worst-WER Clip Triage Report",
        "",
        f"- **Source:** `{result['input_path']}` (`{result['schema']}`)",
        f"- **Clips:** `{result['flagged_clips']} / {result['total_clips']}` with `WER >= {result['min_wer']:.1f}%` (sorted by `{result['sort_by']}`)",
        f"- **Share of corpus word errors in flagged clips:** `{result['flagged_error_words_share_pct']}%`",
        "",
        "## Breakdown by Likely Cause",
        "",
        "| Likely Cause | Flagged Clips | Total Error Words | Recommended Action |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for cause, cnt in result["cause_counts"].items():
        lines.append(
            f"| `{cause}` | {cnt} | {result['cause_error_words'].get(cause, 0.0)} | `{_ACTION_MAP.get(cause, 'review')}` |"
        )
    lines.extend([
        "",
        f"## Top {min(25, len(result['rows']))} Worst Clips",
        "",
        "| # | WER % | Err Words | Ref/Pred W | Ratio | Cause | Stem |",
        "| ---: | ---: | ---: | :---: | ---: | :--- | :--- |",
    ])
    for i, row in enumerate(result["rows"][:25], 1):
        lines.append(
            f"| {i} | {row['wer_lexical_pct']} | {row['error_words']} | {row['ref_words']}/{row['pred_words']} | "
            f"{row['length_ratio']} | `{row['likely_cause']}` | `{row['stem']}` |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written["md"] = md_path

    if emit_qc_candidates:
        qc_path = od / "qc_override_candidates.csv"
        cands = [r for r in result["all_flagged"] if r["likely_cause"] == "length_mismatch_alignment"]
        with qc_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["stem", "rejected", "reason", "wer_lexical_pct", "length_ratio", "reference", "prediction"])
            w.writeheader()
            for r in cands:
                # Review-only: NEVER silently auto-reject; user sets rejected=True after listening
                w.writerow({
                    "stem": r["stem"],
                    "rejected": "False",
                    "reason": "review_length_mismatch_alignment",
                    "wer_lexical_pct": r["wer_lexical_pct"],
                    "length_ratio": r["length_ratio"],
                    "reference": r["reference"],
                    "prediction": r["prediction"],
                })
        written["qc_candidates"] = qc_path

    return written


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Extract and classify worst-WER clips (read-only, CPU-only).")
    ap.add_argument("--input", required=True, help="Path to benchmark JSON, baseline_eval CSV, or qc_metrics CSV.")
    ap.add_argument("--out-dir", required=True, help="Directory for worst_wer.csv and worst_wer.md.")
    ap.add_argument("--top-k", type=int, default=50, help="Max rows in worst_wer.csv (0=all; default: 50).")
    ap.add_argument("--min-wer", type=float, default=40.0, help="Minimum lexical WER %% to flag (default: 40.0).")
    ap.add_argument("--sort-by", choices=["impact", "wer"], default="impact", help="Rank by error_words (impact) or raw WER %%.")
    ap.add_argument("--emit-qc-candidates", action="store_true", help="Emit review-only qc_override_candidates.csv (rejected=False).")
    args = ap.parse_args(argv)

    res = analyze_worst_wer(args.input, top_k=args.top_k, min_wer=args.min_wer, sort_by=args.sort_by)
    written = write_triage_outputs(res, args.out_dir, emit_qc_candidates=args.emit_qc_candidates)
    print(
        f"[{res['schema']}] {res['flagged_clips']}/{res['total_clips']} clips >= {res['min_wer']:.1f}% WER "
        f"({res['flagged_error_words_share_pct']}% of corpus error words)"
    )
    print("Causes:", res["cause_counts"])
    for k, path in written.items():
        print(f"Wrote {k}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
