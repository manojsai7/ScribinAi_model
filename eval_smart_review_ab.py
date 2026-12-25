"""
eval_smart_review_ab.py: Live A/B accuracy, latency, token & cost benchmark comparing
us.anthropic.claude-sonnet-5-5 vs us.amazon.nova-pro-v1:0 on held-out doctor clips.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from pipeline.term_repair import proofread_transcript

EVAL_ROOT = Path("outputs/evaluations")
DOCTORS = ("DC-22089", "DC-22248", "DC-22380")
DEFAULT_MODELS = (
    "us.anthropic.claude-sonnet-5-5",
    "us.amazon.nova-pro-v1:0",
)


def load_held_out_cases(max_per_doc: int = 10) -> List[Tuple[str, str, str]]:
    cases: List[Tuple[str, str, str]] = []
    for doc in DOCTORS:
        p = EVAL_ROOT / doc / "clean_v2_general_dora" / "predictions_test.csv"
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        errs, clean = [], []
        for r in rows:
            ref = (r.get("reference") or r.get("ref") or "").strip()
            pred = (r.get("prediction") or r.get("pred") or "").strip()
            if not ref or not pred:
                continue
            if ref.lower() != pred.lower():
                errs.append((doc, ref, pred))
            else:
                clean.append((doc, ref, pred))
        # Prioritize clips with word substitutions (similar word counts) + 2 clean control clips
        errs.sort(key=lambda x: abs(len(x[1].split()) - len(x[2].split())))
        picked = errs[: max(1, max_per_doc - 2)] + clean[:2]
        cases.extend(picked)
    return cases


def classify_patch(orig: str, rep: str, ref: str, pred: str) -> str:
    rl = ref.lower()
    pl = pred.lower()
    ol = orig.lower().strip(".,;:!?")
    rpl = rep.lower().strip(".,;:!?")
    if rpl in rl and ol not in rl:
        return "TRUE_FIX"
    if ol in rl and rpl not in rl:
        return "REGRESSION"
    if rpl in rl and rpl not in pl:
        return "TRUE_FIX"
    return "NEUTRAL_OR_STYLE"


def percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_model_eval(
    model_id: str,
    cases: List[Tuple[str, str, str]],
    *,
    min_confidence: float = 0.70,
    include_medical: bool = True,
) -> Dict[str, object]:
    true_fix = 0
    reg = 0
    neutral = 0
    abstained = 0
    blocked = 0
    errors = 0
    in_tok = 0
    out_tok = 0
    total_cost = 0.0
    latencies: List[float] = []
    temps_seen = set()
    sample_patches: List[dict] = []

    for doc, ref, pred in cases:
        try:
            res = proofread_transcript(
                pred,
                bedrock_model_id=model_id,
                min_confidence=min_confidence,
                include_medical=include_medical,
                mode="suggest",
                require_baa_ack=False,
            )
        except Exception as exc:
            errors += 1
            sample_patches.append({"doc": doc, "error": str(exc)[:180]})
            continue

        u = res.get("usage") or {}
        in_tok += int(u.get("input_tokens") or 0)
        out_tok += int(u.get("output_tokens") or 0)
        total_cost += float(u.get("estimated_cost_usd") or 0.0)
        if u.get("latency_sec") is not None:
            latencies.append(float(u["latency_sec"]))
        if "temperature" in u:
            temps_seen.add(str(u["temperature"]))

        abstained += len(res.get("abstained_reviews") or [])
        blocked += len(res.get("rejected_repairs") or [])

        for s in res.get("suggestions") or []:
            orig = s.get("original", "")
            rep = s.get("replacement") or s.get("proposed_term") or s.get("corrected") or ""
            verdict = classify_patch(orig, rep, ref, pred)
            if verdict == "TRUE_FIX":
                true_fix += 1
            elif verdict == "REGRESSION":
                reg += 1
            else:
                neutral += 1
            sample_patches.append({
                "doc": doc,
                "verdict": verdict,
                "conf": s.get("confidence"),
                "cat": s.get("category"),
                "orig": orig,
                "rep": rep,
            })

    n_ok = max(len(cases) - errors, 1)
    prec_vs_reg = round(100.0 * true_fix / (true_fix + reg), 1) if (true_fix + reg) else None
    return {
        "model_id": model_id,
        "cases": len(cases),
        "errors": errors,
        "temperatures_used": sorted(temps_seen),
        "patches": true_fix + reg + neutral,
        "true_fix": true_fix,
        "regression": reg,
        "neutral_or_style": neutral,
        "precision_vs_reg_pct": prec_vs_reg,
        "abstained": abstained,
        "blocked": blocked,
        "avg_latency_sec": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "p95_latency_sec": round(percentile(latencies, 95), 3) if latencies else 0.0,
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "avg_input_tokens": round(in_tok / n_ok, 1),
        "avg_output_tokens": round(out_tok / n_ok, 1),
        "total_cost_usd": round(total_cost, 6),
        "est_cost_per_note_usd": round(total_cost / n_ok, 6),
        "sample_patches": sample_patches,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="A/B benchmark for Smart Review JSON-patch models.")
    ap.add_argument("--max-per-doc", type=int, default=10)
    ap.add_argument("--min-confidence", type=float, default=0.70)
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--out", type=Path, default=Path("/tmp/smart_review_ab.json"))
    args = ap.parse_args()

    cases = load_held_out_cases(max_per_doc=args.max_per_doc)
    print(f"Loaded {len(cases)} held-out clips across 3 doctors (min_confidence={args.min_confidence})", flush=True)
    results = []
    for mid in args.models:
        print(f"\n--- Running {mid} ---", flush=True)
        res = run_model_eval(mid, cases, min_confidence=args.min_confidence, include_medical=True)
        results.append(res)
        summary = {k: v for k, v in res.items() if k != "sample_patches"}
        print(json.dumps(summary, indent=2), flush=True)
        for sp in res["sample_patches"]:
            if "error" in sp:
                print(f"  ERROR [{sp['doc']}]: {sp['error']}", flush=True)
            else:
                print(
                    f"  {sp['verdict']:16s} conf={sp['conf']} [{sp['doc']}] "
                    f"{sp['orig']!r} -> {sp['rep']!r}",
                    flush=True,
                )

    args.out.write_text(json.dumps({"cases": len(cases), "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved report to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
