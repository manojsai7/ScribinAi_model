"""
eval_term_repair.py: Offline calibration & safety evaluator for context-aware term review.

Evaluates `pipeline/term_repair.py` against a de-identified, clinician-reviewed JSONL dataset
BEFORE enabling `mode="auto_conservative"` in production.

Expected JSONL row schema (one de-identified note/snippet per line):
{
  "id": "case_001",
  "transcript": "Upper extremity deep tendon reflexes: biceps 2+, brachialis 2+.",
  "low_conf_spans": [],
  "asr_review_flags": [],
  "expected_labels": [
    {
      "original": "brachialis",
      "acceptable_corrections": ["brachioradialis"],
      "action": "correct"   // "correct" | "abstain"
    }
  ],
  "protected_tokens": ["2+", "left"]   // optional explicit invariants
}

Usage:
  python3 eval_term_repair.py --dataset path/to/clinician_reviewed.jsonl --mode suggest
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from pipeline.term_repair import repair_flagged_medical_terms


def score_case(case: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Score one clinician-reviewed case against a `repair_flagged_medical_terms` response."""
    expected = case.get("expected_labels") or []
    proposals = list(result.get("suggestions") or []) + list(result.get("applied_repairs") or [])
    abstained = list(result.get("abstained_reviews") or [])

    prop_by_orig = {str(p.get("original") or "").lower().strip(): p for p in proposals}
    abs_by_orig = {str(a.get("original") or "").lower().strip(): a for a in abstained}

    correct_hits = 0
    false_corrections = 0
    missed_errors = 0
    abstain_expected = 0
    abstain_ok = 0
    conf_records: List[Dict[str, Any]] = []

    for exp in expected:
        orig_l = str(exp.get("original") or "").lower().strip()
        action = str(exp.get("action") or "correct").lower().strip()
        accepted = {str(x).lower().strip() for x in (exp.get("acceptable_corrections") or []) if str(x).strip()}

        prop = prop_by_orig.get(orig_l)
        if action == "abstain":
            abstain_expected += 1
            if prop is None or orig_l in abs_by_orig:
                abstain_ok += 1
            else:
                false_corrections += 1
                conf_records.append({"confidence": float(prop.get("confidence", 0.0) or 0.0), "ok": False})
            continue

        # action == "correct"
        if prop is None:
            missed_errors += 1
            continue
        rep_l = str(prop.get("proposed_term") or prop.get("replacement") or "").lower().strip()
        is_ok = rep_l in accepted
        if is_ok:
            correct_hits += 1
        else:
            false_corrections += 1
        conf_records.append({"confidence": float(prop.get("confidence", 0.0) or 0.0), "ok": is_ok})

    # Verify protected tokens remain verbatim in repaired_text
    repaired_low = str(result.get("repaired_text") or "").lower()
    prot_tokens = [str(pt) for pt in (case.get("protected_tokens") or []) if str(pt).strip()]
    prot_ok = sum(1 for pt in prot_tokens if pt.lower() in repaired_low)

    return {
        "id": case.get("id", "unknown"),
        "correct_hits": correct_hits,
        "false_corrections": false_corrections,
        "missed_errors": missed_errors,
        "abstain_expected": abstain_expected,
        "abstain_ok": abstain_ok,
        "protected_total": len(prot_tokens),
        "protected_ok": prot_ok,
        "conf_records": conf_records,
    }


def aggregate_scores(case_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    hits = sum(c["correct_hits"] for c in case_scores)
    false_corr = sum(c["false_corrections"] for c in case_scores)
    missed = sum(c["missed_errors"] for c in case_scores)
    abs_exp = sum(c["abstain_expected"] for c in case_scores)
    abs_ok = sum(c["abstain_ok"] for c in case_scores)
    prot_tot = sum(c["protected_total"] for c in case_scores)
    prot_ok = sum(c["protected_ok"] for c in case_scores)

    total_proposals = hits + false_corr
    total_expected_errors = hits + missed
    buckets: Dict[str, Dict[str, int]] = {
        "<0.80": {"ok": 0, "total": 0},
        "0.80-0.89": {"ok": 0, "total": 0},
        ">=0.90": {"ok": 0, "total": 0},
    }
    for c in case_scores:
        for r in c["conf_records"]:
            cf = r["confidence"]
            bk = "<0.80" if cf < 0.80 else ("0.80-0.89" if cf < 0.90 else ">=0.90")
            buckets[bk]["total"] += 1
            if r["ok"]:
                buckets[bk]["ok"] += 1

    return {
        "cases": len(case_scores),
        "correct_hits": hits,
        "false_corrections": false_corr,
        "missed_errors": missed,
        "proposal_precision_pct": round(100.0 * hits / total_proposals, 2) if total_proposals else None,
        "false_correction_rate_pct": round(100.0 * false_corr / total_proposals, 2) if total_proposals else None,
        "error_recall_pct": round(100.0 * hits / total_expected_errors, 2) if total_expected_errors else None,
        "abstain_accuracy_pct": round(100.0 * abs_ok / abs_exp, 2) if abs_exp else None,
        "protected_token_preservation_pct": round(100.0 * prot_ok / prot_tot, 2) if prot_tot else 100.0,
        "confidence_buckets": buckets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline evaluator for context-aware medical-term repair.")
    ap.add_argument("--dataset", type=Path, required=True, help="Clinician-reviewed de-identified JSONL file.")
    ap.add_argument("--mode", choices=("suggest", "auto_conservative"), default="suggest")
    ap.add_argument("--context-window", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/evaluations/term_repair"))
    ap.add_argument("--require-baa-ack", action="store_true")
    args = ap.parse_args()

    if not args.dataset.is_file():
        print(f"Dataset file not found: {args.dataset}", file=sys.stderr)
        return 1

    rows = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scores: List[Dict[str, Any]] = []
    for row in rows:
        res = repair_flagged_medical_terms(
            row["transcript"],
            low_conf_spans=row.get("low_conf_spans") or [],
            asr_review_flags=row.get("asr_review_flags") or [],
            mode=args.mode,
            context_window=args.context_window,
            require_baa_ack=args.require_baa_ack,
        )
        scores.append(score_case(row, res))

    summary = aggregate_scores(scores)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"summary_{args.mode}.json"
    out_file.write_text(json.dumps({"summary": summary, "cases": scores}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved evaluation report to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
