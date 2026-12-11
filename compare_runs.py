"""
compare_runs.py: Print and save a side-by-side comparison between baseline and
fine-tuned evaluation summaries across all clinical ASR metrics.

Usage:
    python compare_runs.py --baseline outputs/evaluations/DC-22248/baseline_whisper-large-v3-turbo_summary.json ^
        --finetuned outputs/evaluations/DC-22248/lora_test_summary.json --split test
"""
from __future__ import annotations

import argparse
import json
import os

METRICS = [
    ("norm_wer_pct", "Normalized WER (%)", "lower"),
    ("raw_wer_pct", "Raw WER w/ Punct (%)", "lower"),
    ("norm_cer_pct", "Normalized CER (%)", "lower"),
    ("raw_cer_pct", "Raw CER (%)", "lower"),
    ("medical_term_acc_pct", "Medical/Clinical Terms Acc (%)", "higher"),
    ("numbers_acc_pct", "Numbers Acc (%)", "higher"),
    ("date_semantic_acc_pct", "Date Semantic Acc (%)", "higher"),
    ("date_exact_format_acc_pct", "Date M/D/YY Format Acc (%)", "higher"),
    ("date_cer_pct", "Date CER (%)", "lower"),
    ("header_exact_match_pct", "Patient Name Exact Match (%)", "higher"),
    ("header_cer_pct", "Patient Name CER (%)", "lower"),
    ("punct_f1_pct", "Punctuation Compliance F1 (%)", "higher"),
    ("sec_per_audio_min", "Processing Time (sec / audio min)", "lower"),
]


def _pick_split(data: dict, split: str) -> dict:
    return data[split] if split in data and isinstance(data[split], dict) else data


def build_comparison(base_summary: dict, tuned_summary: dict) -> list[dict]:
    rows = []
    for key, label, direction in METRICS:
        b_val = base_summary.get(key)
        t_val = tuned_summary.get(key)
        delta = round(t_val - b_val, 2) if (b_val is not None and t_val is not None) else None
        rows.append({
            "metric": label,
            "baseline": b_val,
            "finetuned": t_val,
            "delta": delta,
            "better": direction,
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Compare baseline vs fine-tuned Whisper summaries.")
    p.add_argument("--baseline", required=True, help="Path to baseline summary JSON")
    p.add_argument("--finetuned", required=True, help="Path to fine-tuned summary JSON")
    p.add_argument("--split", default="test", help="Split key to compare (default: test)")
    p.add_argument("--out", default=None, help="Optional output markdown report path")
    args = p.parse_args()

    with open(args.baseline, encoding="utf-8") as fb:
        base = _pick_split(json.load(fb), args.split)
    with open(args.finetuned, encoding="utf-8") as ft:
        tuned = _pick_split(json.load(ft), args.split)

    rows = build_comparison(base, tuned)
    lines = [
        f"# Baseline vs Fine-Tuned Comparison ({args.split} split)\n",
        "| Metric | Baseline | Fine-Tuned | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for r in rows:
        delta_str = f"{r['delta']:+.2f}" if r["delta"] is not None else "n/a"
        lines.append(f"| {r['metric']} | {r['baseline']} | {r['finetuned']} | {delta_str} |")

    report = "\n".join(lines)
    print(report)

    out_path = args.out or os.path.join(os.path.dirname(args.finetuned), f"comparison_{args.split}.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\nSaved comparison to {out_path}")


if __name__ == "__main__":
    main()
