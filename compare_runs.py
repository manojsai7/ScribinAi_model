"""
compare_runs.py: Side-by-side comparison between baseline and fine-tuned
metrics.json (comparing RAW headline output and optional postprocessed output).

Usage:
    python compare_runs.py --baseline outputs/evaluations/DC-22248/baseline/metrics.json ^
        --finetuned outputs/evaluations/DC-22248/lora/metrics.json --split test --mode raw
"""
from __future__ import annotations

import argparse
import json
import os

METRICS = [
    ("wer_lexical_pct", "Lexical WER (%)", "lower"),
    ("wer_strict_pct", "Strict WER w/ Case+Punct (%)", "lower"),
    ("wer_lexical_body_pct", "Body Lexical WER (%)", "lower"),
    ("cer_lexical_pct", "Lexical CER (%)", "lower"),
    ("cer_strict_pct", "Strict CER (%)", "lower"),
    ("medical_term_acc_pct", "Medical Terminology Acc (%)", "higher"),
    ("numbers_acc_pct", "Numbers Acc (%)", "higher"),
    ("name_exact_pct", "Patient Name Exact Match (%)", "higher"),
    ("name_case_insensitive_pct", "Patient Name Case-Insensitive (%)", "higher"),
    ("name_cer_pct", "Patient Name CER (%)", "lower"),
    ("date_value_pct", "Date Value Acc (%)", "higher"),
    ("date_format_pct", "Date M/D/YY Format Acc (%)", "higher"),
    ("date_cer_pct", "Date CER (%)", "lower"),
    ("tag_exact_pct", "Visit Tag Exact Acc (%)", "higher"),
    ("word_case_acc_pct", "Word Case Acc (%)", "higher"),
    ("period_f1_pct", "Period Punct F1 (%)", "higher"),
    ("comma_f1_pct", "Comma Punct F1 (%)", "higher"),
    ("colon_f1_pct", "Colon Punct F1 (%)", "higher"),
    ("punct_micro_f1_pct", "Punctuation Micro-F1 (%)", "higher"),
    ("foreign_script_clips", "Foreign-Script Leakage Clips", "lower"),
    ("sec_per_audio_min", "Processing Time (sec / audio min)", "lower"),
]


def _extract_metrics(data: dict, split: str, mode: str) -> dict:
    if "splits" in data and split in data["splits"]:
        split_obj = data["splits"][split]
        return split_obj[mode] if mode in split_obj else split_obj
    if split in data and isinstance(data[split], dict):
        obj = data[split]
        return obj[mode] if mode in obj else obj
    return data[mode] if mode in data and isinstance(data[mode], dict) else data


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
    p = argparse.ArgumentParser(description="Compare baseline vs fine-tuned Whisper metrics.json.")
    p.add_argument("--baseline", required=True, help="Path to baseline metrics.json")
    p.add_argument("--finetuned", required=True, help="Path to fine-tuned metrics.json")
    p.add_argument("--split", default="test", help="Split name (default: test)")
    p.add_argument("--mode", default="raw", choices=["raw", "postprocessed"], help="Headline raw vs postprocessed")
    p.add_argument("--out", default=None, help="Optional output markdown report path")
    args = p.parse_args()

    with open(args.baseline, encoding="utf-8") as fb:
        base = _extract_metrics(json.load(fb), args.split, args.mode)
    with open(args.finetuned, encoding="utf-8") as ft:
        tuned = _extract_metrics(json.load(ft), args.split, args.mode)

    rows = build_comparison(base, tuned)
    lines = [
        f"# Baseline vs Fine-Tuned Comparison ({args.split} split, mode={args.mode})\n",
        "| Metric | Baseline | Fine-Tuned | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for r in rows:
        delta_str = f"{r['delta']:+.2f}" if r["delta"] is not None else "n/a"
        lines.append(f"| {r['metric']} | {r['baseline']} | {r['finetuned']} | {delta_str} |")

    report = "\n".join(lines)
    print(report)

    out_path = args.out or os.path.join(os.path.dirname(args.finetuned), f"comparison_{args.split}_{args.mode}.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\nSaved comparison to {out_path}")


if __name__ == "__main__":
    main()
