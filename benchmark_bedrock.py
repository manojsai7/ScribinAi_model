"""
benchmark_bedrock.py: Benchmark active AWS Bedrock models on testing_1.docx + surgical cost letters.

Measures per model:
  - Strict JSON schema & tool-use adherence + retry rate
  - Stage 7 clinical value/spine/laterality/medication fidelity & sentence coverage
  - Latency (sec/note) and estimated USD / INR cost per note

Usage:
    python benchmark_bedrock.py --profile scribinai --region us-east-1
    python benchmark_bedrock.py --offline-only   # zero-cost verification of benchmark harness
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import docx

from pipeline.prior_docs import PriorDocStore
from pipeline.structurer import structure_clinical_transcript
from pipeline.validator import validate_structured_document

DEFAULT_MODELS = [
    "us.anthropic.claude-haiku-5-5",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.amazon.nova-2-lite-v1:0",
    "us.amazon.nova-lite-v1:0",
    "us.amazon.nova-micro-v1:0",
]

USD_TO_INR = 90.0


def load_benchmark_cases() -> List[dict]:
    cases: List[dict] = []

    t1 = Path(r"D:\Downloads\testing_1.docx")
    if t1.is_file():
        d = docx.Document(str(t1))
        txt = "\n".join(p.text for p in d.paragraphs if p.text.strip())
        cases.append({
            "case_id": "testing_1",
            "template_id": "connecticut_followup_tel",
            "doctor_id": "DC-22380",
            "text": txt,
        })

    cost_dir = Path(r"D:\Downloads\Alex_surgical_costletters\Alex\Docs")
    if cost_dir.is_dir():
        for idx, p in enumerate(sorted(cost_dir.glob("*.docx")), start=1):
            d = docx.Document(str(p))
            txt = "\n".join(p.text for p in d.paragraphs if p.text.strip())
            cases.append({
                "case_id": f"cost_letter_{idx:02d}",
                "template_id": "connecticut_surgical_cost",
                "doctor_id": "DC-22089",
                "text": txt,
            })

    return cases


def run_benchmark(
    models: List[str],
    *,
    profile_name: str = "scribinai",
    region_name: str = "us-east-1",
    offline_only: bool = False,
    limit: int = 0,
    out_path: Path = Path("outputs/bedrock_benchmark.json"),
) -> dict:
    cases = load_benchmark_cases()
    if limit > 0:
        cases = cases[:limit]
    if not cases:
        raise RuntimeError("No benchmark cases found (testing_1.docx / Alex_surgical_costletters).")

    target_models = ["offline_fallback"] if offline_only else models
    store = PriorDocStore()
    summary: Dict[str, dict] = {}

    for model_id in target_models:
        rows = []
        for c in cases:
            doc = structure_clinical_transcript(
                c["text"],
                c["template_id"],
                prior_store=store,
                bedrock_model_id=model_id,
                use_bedrock=(model_id != "offline_fallback"),
                region_name=region_name,
                profile_name=profile_name,
            )
            val = validate_structured_document(doc, c["text"])
            rows.append({
                "case_id": c["case_id"],
                "template_id": c["template_id"],
                "model_used": doc.model_id,
                "status": val["status"],
                "issues": val["issues"],
                "coverage_pct": val["sentence_coverage_pct"],
                "checked_values": val["checked_values"],
                "usage": doc.usage,
            })

        n = len(rows)
        n_exact_model = sum(1 for r in rows if r["model_used"] == model_id)
        n_pass = sum(1 for r in rows if r["status"] == "PASS")
        avg_cov = round(sum(r["coverage_pct"] for r in rows) / max(n, 1), 2)
        latencies = [r["usage"].get("latency_sec", 0.0) for r in rows if r["usage"]]
        costs = [r["usage"].get("estimated_cost_usd", 0.0) for r in rows if r["usage"]]
        retries = sum(int(r["usage"].get("retries", 0)) for r in rows if r["usage"])
        avg_cost_usd = round(sum(costs) / max(len(costs), 1), 6) if costs else 0.0

        summary[model_id] = {
            "cases": n,
            "schema_adherence_pct": round(100.0 * n_exact_model / max(n, 1), 1),
            "validation_pass_pct": round(100.0 * n_pass / max(n, 1), 1),
            "avg_sentence_coverage_pct": avg_cov,
            "total_retries": retries,
            "avg_latency_sec": round(sum(latencies) / max(len(latencies), 1), 3) if latencies else 0.0,
            "avg_cost_usd": avg_cost_usd,
            "avg_cost_inr": round(avg_cost_usd * USD_TO_INR, 4),
            "results": rows,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark AWS Bedrock models for ScribinAI Stage 6B.")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--profile", default="scribinai")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--output", default="outputs/bedrock_benchmark.json")
    args = ap.parse_args()

    res = run_benchmark(
        args.models,
        profile_name=args.profile,
        region_name=args.region,
        offline_only=args.offline_only,
        limit=args.limit,
        out_path=Path(args.output),
    )
    for m, s in res.items():
        print(
            f"{m:46s} | schema={s['schema_adherence_pct']:5.1f}% | pass={s['validation_pass_pct']:5.1f}% | "
            f"cov={s['avg_sentence_coverage_pct']:5.1f}% | lat={s['avg_latency_sec']:.2f}s | "
            f"cost=${s['avg_cost_usd']:.5f} (Rs {s['avg_cost_inr']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
