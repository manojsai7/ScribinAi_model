"""
run_training_pipeline.py: End-to-end reproducible ScribinAI training & verification pipeline.

Executes every required stage in order (zero skipped steps, zero silent drops):
  1. Split Isolation & Data Balance Audit (0 source_file / patient-ID leaks, NKDA/header/ALL-CAPS stats)
  2. Optional Post-Chunking QC Worst-WER Triage (if --qc-csv is provided; read-only)
  3. Zero-Shot Base Model Validation Baseline (baseline_eval.py) + Worst-WER Triage
  4. LoRA/DoRA Fine-Tuning (train_lora.py with 0.5-ep eval, patience=3, wer_lexical, baseline link, --merge)
  5. CTranslate2 FP16 Export + alignment_heads check (+ optional validated decode_overrides)
  6. Held-Out Test Benchmark (benchmark_dc22089_asr.py) + Worst-WER Triage (review-only qc_override_candidates.csv)

Usage:
    # Preview exact commands without running (safe during active GPU jobs)
    python run_training_pipeline.py --doctor DC-22089 --batch clean_v4 --run-name DC-22089_v5_dora --plan-only

    # Full run
    python run_training_pipeline.py --doctor DC-22089 --batch clean_v4 --run-name DC-22089_v5_dora
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from pipeline.english_guard import ct2_has_alignment_heads, ensure_ct2_alignment_heads
from train_lora import _patient_group, assert_split_isolation

_NKDA_RE = re.compile(r"^allergies\s*:\s*(?:the patient has )?no known drug allergies\.?$", re.I)
_ALG_START_RE = re.compile(r"^allergies\s*:", re.I)
_SUBJ_START_RE = re.compile(r"^subjective\s*:", re.I)
_HDR_RE = re.compile(r"(patient name\s*:|record\s*#\s*:|date of birth\s*:|date of injury\s*:)", re.I)
_CT2_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "generation_config.json",
    "scribinai_meta.json",
)


def _has_nonempty_csv(csv_path: Path) -> bool:
    """Return True if metadata.csv exists and contains at least 1 data row beyond the header."""
    if not csv_path.is_file():
        return False
    try:
        with csv_path.open(encoding="utf-8", errors="replace") as fh:
            header = fh.readline()
            return bool(header.strip() and fh.readline().strip())
    except OSError:
        return False


def _resolve_ct2_converter(python_bin: Optional[str] = None) -> Optional[str]:
    """Locate ct2-transformers-converter next to the active python interpreter first, then PATH."""
    py_path = Path(python_bin or sys.executable)
    cand = py_path.parent / "ct2-transformers-converter"
    if cand.is_file():
        return str(cand)
    cand_exe = py_path.parent / "ct2-transformers-converter.exe"
    if cand_exe.is_file():
        return str(cand_exe)
    return shutil.which("ct2-transformers-converter")


def run_preflight_checks(
    *,
    device: str = "cuda",
    needs_ffmpeg: bool = False,
    min_free_gb: float = 10.0,
    check_path: Path | str = ".",
) -> List[str]:
    """Verify required CLI tools, free disk space, and CUDA availability before a long run."""
    issues: List[str] = []
    if needs_ffmpeg and shutil.which("ffmpeg") is None:
        issues.append("ffmpeg not found on PATH (required for 16 kHz mono audio decoding).")
    if _resolve_ct2_converter() is None:
        issues.append("ct2-transformers-converter not found next to Python or on PATH (required for CT2 FP16 export).")
    try:
        free_gb = shutil.disk_usage(str(check_path)).free / (1024 ** 3)
        if free_gb < min_free_gb:
            issues.append(f"Low disk space: {free_gb:.1f} GB free (< {min_free_gb:.1f} GB recommended).")
    except OSError as exc:
        issues.append(f"Could not check disk space: {exc}")
    if device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                issues.append("CUDA requested (--device cuda) but torch.cuda.is_available() is False.")
        except ImportError:
            issues.append("torch is not installed in the current Python environment.")
    return issues


def write_pipeline_summary(
    *,
    run_name: str,
    doctor: str,
    batch: str,
    audit: Optional[Dict[str, Any]],
    adapter_dir: Path,
    base_metrics_json: Path,
    bench_summary_json: Path,
    triage_root: Path,
    out_dir: Optional[Path] = None,
) -> Path:
    """Write unified pipeline_summary.json and pipeline_summary.md aggregating every stage's metrics."""
    dest = out_dir or (Path("outputs/pipelines") / run_name)
    dest.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"run_name": run_name, "doctor": doctor, "batch": batch, "audit": audit}

    ti_path = adapter_dir / "training_info.json"
    if ti_path.is_file():
        ti = json.loads(ti_path.read_text(encoding="utf-8"))
        summary["training"] = {
            "best_checkpoint": ti.get("best_checkpoint"),
            "best_epoch": ti.get("best_epoch"),
            "best_metric": ti.get("best_metric"),
            "overfit_detected": ti.get("overfit_detected"),
            "peak_loss_gap": ti.get("peak_loss_gap"),
            "stop_reason": ti.get("stop_reason"),
            "delta_vs_baseline": ti.get("delta_vs_baseline"),
            "ceiling_note": ti.get("ceiling_note"),
        }
    if base_metrics_json.is_file():
        bm = json.loads(base_metrics_json.read_text(encoding="utf-8"))
        vr = (((bm.get("splits") or {}).get("validation") or {}).get("raw")) or {}
        summary["zero_shot_val"] = {
            "wer_lexical_pct": vr.get("wer_lexical_pct"),
            "cer_lexical_pct": vr.get("cer_lexical_pct"),
            "medical_term_acc_pct": vr.get("medical_term_acc_pct"),
        }
    if bench_summary_json.is_file():
        bs = json.loads(bench_summary_json.read_text(encoding="utf-8"))
        summary["test_ct2_benchmark"] = bs

    summary["triage_dir"] = str(triage_root)
    (dest / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        f"# Pipeline Scorecard: `{run_name}`",
        "",
        f"- **Doctor / Batch:** `{doctor}` / `{batch}`",
        f"- **Triage reports:** `{triage_root}`",
    ]
    if summary.get("zero_shot_val"):
        z = summary["zero_shot_val"]
        md.append(f"- **Zero-shot val baseline:** WER=`{z.get('wer_lexical_pct')}%` | CER=`{z.get('cer_lexical_pct')}%` | Med=`{z.get('medical_term_acc_pct')}%`")
    if summary.get("training"):
        t = summary["training"]
        md.append(
            f"- **Best checkpoint:** `{t.get('best_checkpoint')}` (ep=`{t.get('best_epoch')}`, metric=`{t.get('best_metric')}`, "
            f"delta_vs_base=`{t.get('delta_vs_baseline')}`, overfit=`{t.get('overfit_detected')}`, "
            f"peak_loss_gap=`{t.get('peak_loss_gap')}`, stop=`{t.get('stop_reason')}`)"
        )
        if t.get("ceiling_note"):
            md.append(f"- **Headroom note:** {t['ceiling_note']}")
    if summary.get("test_ct2_benchmark"):
        md.extend(["", "## Held-Out Test CT2 Benchmark", "", "| Backend | Clips | WER Lex % | CER % | Med % | Num % | Allergy Flips | p50 s | p95 s |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for row in summary["test_ct2_benchmark"]:
            md.append(
                f"| `{row.get('backend')}` | {row.get('clips_evaluated')} | {row.get('wer_lexical_pct')} | "
                f"{row.get('cer_lexical_pct')} | {row.get('medical_term_acc_pct')} | {row.get('numbers_acc_pct')} | "
                f"{row.get('allergy_negation_flip_count')} | {row.get('p50_latency_sec')} | {row.get('p95_latency_sec')} |"
            )
    md_path = dest / "pipeline_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path


def audit_dataset_splits(dataset_root: Path | str, doctor: str, batch: str) -> Dict[str, Any]:
    """Enforce strict train/val/test isolation and report NKDA, header, and ALL-CAPS balance."""
    b_root = Path(dataset_root) / doctor / batch
    dfs: Dict[str, pd.DataFrame] = {}
    for sp in ("train", "validation", "test"):
        meta = b_root / sp / "metadata.csv"
        if meta.is_file():
            dfs[sp] = pd.read_csv(meta, dtype=str, keep_default_na=False)
    if "train" not in dfs or "validation" not in dfs:
        raise FileNotFoundError(f"Missing train/validation metadata.csv under {b_root}")

    assert_split_isolation(dfs["train"], dfs["validation"], dfs.get("test"))

    report: Dict[str, Any] = {"batch_root": str(b_root), "isolation_ok": True, "splits": {}, "warnings": []}
    for sp, df in dfs.items():
        texts = df["transcription"].astype(str).str.strip().tolist() if "transcription" in df.columns else []
        n = len(df)
        nkda = sum(1 for t in texts if _NKDA_RE.search(t))
        alg = sum(1 for t in texts if _ALG_START_RE.search(t))
        subj = sum(1 for t in texts if _SUBJ_START_RE.search(t))
        hdr = sum(1 for t in texts if _HDR_RE.search(t))
        all_caps = sum(1 for t in texts if sum(c.isalpha() for c in t) >= 10 and t == t.upper())
        pids = len({_patient_group(s) for s in df["source_file"].astype(str)}) if "source_file" in df.columns else 0
        report["splits"][sp] = {
            "clips": n,
            "unique_pids": pids,
            "nkda_standalone": nkda,
            "nkda_pct": round(100.0 * nkda / max(n, 1), 2),
            "alg_start": alg,
            "subj_start": subj,
            "hdr_clips": hdr,
            "all_caps_clips": all_caps,
        }
        if all_caps > 0:
            report["warnings"].append(f"[{sp}] {all_caps} ALL-CAPS label(s) found.")

    tr_pct = report["splits"]["train"]["nkda_pct"]
    for sp in ("validation", "test"):
        if sp in report["splits"]:
            sp_pct = report["splits"][sp]["nkda_pct"]
            if tr_pct < 0.4 and sp_pct >= 2.0:
                report["warnings"].append(
                    f"NKDA split skew detected: train={tr_pct:.2f}% vs {sp}={sp_pct:.2f}% (recommend stratified split)."
                )
    return report


def build_pipeline_steps(args: argparse.Namespace, *, python_bin: Optional[str] = None) -> List[Dict[str, Any]]:
    """Build the ordered list of pipeline commands (pure helper for testing and --plan-only)."""
    py = python_bin or sys.executable
    run_name = args.run_name or f"{args.doctor}_{args.batch}"
    dataset_root = Path(args.dataset_root)
    b_root = dataset_root / args.doctor / args.batch

    adapter_dir = Path("models/adapters") / run_name
    merged_dir = Path("models/merged") / run_name
    ct2_dir = Path("models/ct2") / run_name
    ckpt_dir = Path("checkpoints") / run_name

    base_eval_dir = Path(args.baseline_out_dir or (Path("outputs/evaluations") / args.doctor / f"baseline_{args.batch}_turbo"))
    base_metrics_json = base_eval_dir / "metrics.json"
    base_val_csv = base_eval_dir / "predictions_validation.csv"
    bench_out_dir = Path("outputs/benchmarks") / f"{run_name}_on_{args.batch}test"
    triage_root = Path("outputs/triage") / run_name

    steps: List[Dict[str, Any]] = []
    sources = getattr(args, "sources", None) or []
    qc_out_dir = Path("outputs") / "qc" / args.doctor / args.batch
    dc_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).lower() + "_ct2"

    if sources:
        rebuild_cmd = [
            py, "-u", "rebuild_clean_dataset.py",
            "--doctor", args.doctor,
            "--batch", args.batch,
            "--asr-model", str(getattr(args, "asr_model", "large-v3-turbo")),
            "--device", str(getattr(args, "device", "cuda")),
            "--sources", *[str(s) for s in sources],
        ]
        if getattr(args, "normalize_all_caps", False):
            rebuild_cmd.append("--normalize-all-caps")
        if getattr(args, "recover_pid_date_matches", False):
            rebuild_cmd.append("--recover-pid-date-matches")
        if getattr(args, "allow_unprefixed", False):
            rebuild_cmd.append("--allow-unprefixed")
        steps.append({"name": "rebuild_dataset", "cmd": rebuild_cmd})
        steps.append({
            "name": "chunk_wer_triage",
            "cmd": [
                py, "triage_worst_wer.py",
                "--input", str(qc_out_dir / "chunk_wer_report.csv"),
                "--out-dir", str(triage_root / "post_chunk_wer"),
                "--top-k", str(args.triage_top_k),
                "--min-wer", str(args.triage_min_wer),
                "--sort-by", "impact",
                "--emit-qc-candidates",
            ],
        })

    if args.qc_csv:
        steps.append({
            "name": "qc_triage",
            "cmd": [
                py, "triage_worst_wer.py",
                "--input", str(args.qc_csv),
                "--out-dir", str(triage_root / "post_chunk_qc"),
                "--top-k", str(args.triage_top_k),
                "--min-wer", str(args.triage_min_wer),
                "--sort-by", "impact",
                "--emit-qc-candidates",
            ],
        })

    if not (args.skip_baseline_if_exists and base_metrics_json.is_file()):
        steps.append({
            "name": "baseline_eval",
            "cmd": [
                py, "baseline_eval.py",
                "--doctor", args.doctor,
                "--batch", args.batch,
                "--dataset-root", str(dataset_root),
                "--model-id", args.model_id,
                "--splits", "validation",
                "--batch-size", str(args.batch_size),
                "--output-dir", str(base_eval_dir),
            ],
        })
        steps.append({
            "name": "baseline_triage",
            "cmd": [
                py, "triage_worst_wer.py",
                "--input", str(base_val_csv),
                "--out-dir", str(triage_root / "baseline_val"),
                "--top-k", str(args.triage_top_k),
                "--min-wer", str(args.triage_min_wer),
                "--sort-by", "impact",
                "--emit-qc-candidates",
            ],
        })

    train_cmd = [
        py, "-u", "train_lora.py",
        "--doctor", args.doctor,
        "--batch", args.batch,
        "--dataset-root", str(dataset_root),
        "--model-id", args.model_id,
        "--adapter-out-dir", str(adapter_dir),
        "--merged-out-dir", str(merged_dir),
        "--checkpoints-dir", str(ckpt_dir),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--eval-every-epochs", str(args.eval_every_epochs),
        "--patience", str(args.patience),
        "--select-metric", str(args.select_metric),
        "--weight-decay", str(getattr(args, "weight_decay", 0.02)),
        "--val-loss-rise-patience", str(getattr(args, "val_loss_rise_patience", 2)),
        "--max-loss-gap", str(getattr(args, "max_loss_gap", 0.35)),
        "--baseline-metrics-json", str(base_metrics_json),
        "--merge",
    ]
    if not args.no_dora:
        train_cmd.append("--use-dora")
    if args.qc_csv:
        train_cmd.extend(["--qc-csv", str(args.qc_csv)])
    steps.append({"name": "train_lora", "cmd": train_cmd})

    ct2_bin = _resolve_ct2_converter(py) or "ct2-transformers-converter"
    steps.append({
        "name": "export_ct2",
        "cmd": [
            ct2_bin,
            "--model", str(merged_dir),
            "--output_dir", str(ct2_dir),
            "--quantization", "float16",
            "--copy_files", *_CT2_COPY_FILES,
        ],
        "ct2_dir": str(ct2_dir),
        "merged_dir": str(merged_dir),
    })

    test_csv = b_root / "test" / "metadata.csv"
    if not args.skip_test_benchmark and (_has_nonempty_csv(test_csv) or bool(sources)):
        steps.append({
            "name": "benchmark_test",
            "cmd": [
                py, "-u", "benchmark_dc22089_asr.py",
                "--manifest", str(test_csv),
                "--audio-root", str(b_root / "test"),
                "--dc22089-ct2", str(ct2_dir),
                "--dc22089-label", dc_label,
                "--skip-general", "--skip-large-v3",
                "--out-dir", str(bench_out_dir),
            ],
        })
        steps.append({
            "name": "test_triage",
            "cmd": [
                py, "triage_worst_wer.py",
                "--input", str(bench_out_dir / f"{dc_label}_predictions.json"),
                "--out-dir", str(triage_root / "test_eval"),
                "--top-k", str(args.triage_top_k),
                "--min-wer", str(args.triage_min_wer),
                "--sort-by", "impact",
                "--emit-qc-candidates",
            ],
        })

    return steps


def _build_cuda_env() -> Dict[str, str]:
    """Ensure pip-installed nvidia/cublas/cudnn libs are visible to CTranslate2 subprocesses."""
    env = dict(os.environ)
    site_root = Path(sys.prefix) / "lib"
    extra_dirs: List[str] = []
    if site_root.is_dir():
        for lib_dir in sorted(site_root.glob("python*/site-packages/nvidia/*/lib")):
            if lib_dir.is_dir():
                extra_dirs.append(str(lib_dir))
    if extra_dirs:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra_dirs + ([prev] if prev else []))
    return env


def _apply_ct2_post_export(ct2_dir: Path, merged_dir: Path, decode_overrides_json: Optional[str]) -> None:
    ok = ensure_ct2_alignment_heads(ct2_dir, merged_dir)
    print(f"alignment_heads_ok={ok} has_heads={ct2_has_alignment_heads(ct2_dir)}")
    if decode_overrides_json:
        overrides = json.loads(decode_overrides_json)
        if not isinstance(overrides, dict):
            raise ValueError("--decode-overrides-json must be a JSON object")
        meta_p = ct2_dir / "scribinai_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        meta["decode_overrides"] = overrides
        meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Applied decode_overrides to {meta_p}: {overrides}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run full ScribinAI audit -> baseline -> train -> CT2 -> benchmark -> triage pipeline.")
    ap.add_argument("--doctor", required=True, help="Doctor ID (e.g. DC-22089).")
    ap.add_argument("--batch", required=True, help="Dataset batch folder under dataset/<doctor>/ (e.g. clean_v4).")
    ap.add_argument("--run-name", default=None, help="Output model tag (default: <doctor>_<batch>).")
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--model-id", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--baseline-out-dir", default=None)
    ap.add_argument("--skip-baseline-if-exists", action="store_true")
    ap.add_argument("--skip-test-benchmark", action="store_true")
    ap.add_argument("--qc-csv", default=None, help="Optional qc_metrics.csv for post-chunking triage & hard-reject filtering.")
    ap.add_argument("--sources", nargs="+", default=None, help="Optional raw audio/text folders to run rebuild_clean_dataset.py first.")
    ap.add_argument("--asr-model", default="large-v3-turbo", help="Alignment ASR model when --sources is used.")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="Device for rebuild_clean_dataset.py when --sources is used.")
    ap.add_argument("--normalize-all-caps", action="store_true", help="Convert pure ALL-CAPS labels to sentence case during rebuild.")
    ap.add_argument("--recover-pid-date-matches", action="store_true", help="Recover URGENT suffix & short-named (pid, date) doc matches during rebuild.")
    ap.add_argument("--allow-unprefixed", action="store_true", help="Allow single-doctor raw folders without '<doctor_id>_' filename prefix.")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--eval-every-epochs", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--select-metric", choices=["wer_lexical", "wer_strict", "eval_loss"], default="wer_lexical")
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--val-loss-rise-patience", type=int, default=2)
    ap.add_argument("--max-loss-gap", type=float, default=0.35)
    ap.add_argument("--no-dora", action="store_true")
    ap.add_argument("--decode-overrides-json", default=None, help='Optional JSON object, e.g. \'{"temperature":[0.0,0.2,0.4],"repetition_penalty":1.0}\'.')
    ap.add_argument("--triage-top-k", type=int, default=50)
    ap.add_argument("--triage-min-wer", type=float, default=40.0)
    ap.add_argument("--plan-only", action="store_true", help="Audit splits and print exact commands without running training/export.")
    args = ap.parse_args(argv)

    preflight_issues = run_preflight_checks(
        device=args.device,
        needs_ffmpeg=bool(args.sources),
    )
    if preflight_issues:
        for iss in preflight_issues:
            print(f"PREFLIGHT_WARNING: {iss}")
        if not args.plan_only:
            raise RuntimeError("Preflight checks failed: " + " | ".join(preflight_issues))

    audit: Optional[Dict[str, Any]] = None
    if not args.sources:
        audit = audit_dataset_splits(args.dataset_root, args.doctor, args.batch)
        print(f"SPLIT_ISOLATION: PASS ({audit['batch_root']})")
        for sp, st in audit["splits"].items():
            print(
                f"  [{sp:10s}] clips={st['clips']:4d} | pids={st['unique_pids']:3d} | "
                f"nkda={st['nkda_standalone']:2d} ({st['nkda_pct']:.2f}%) | "
                f"alg={st['alg_start']:2d} | subj={st['subj_start']:3d} | hdr={st['hdr_clips']:3d} | all_caps={st['all_caps_clips']}"
            )
        for w in audit["warnings"]:
            print(f"WARNING: {w}")

    steps = build_pipeline_steps(args)
    print(f"\nPIPELINE_STEPS ({len(steps)}):")
    for idx, st in enumerate(steps, 1):
        print(f"  [{idx}] {st['name']}: {' '.join(st['cmd'])}")

    if args.plan_only:
        print("\nPLAN_ONLY=True (no training/export executed).")
        return 0

    for st in steps:
        if st["name"] in ("benchmark_test", "test_triage"):
            t_csv = Path(args.dataset_root) / args.doctor / args.batch / "test" / "metadata.csv"
            if not _has_nonempty_csv(t_csv):
                print(f"WARNING: Skipping {st['name']} because {t_csv} is missing or has 0 data rows.")
                continue
        print(f"\n=== STEP: {st['name']} ===", flush=True)
        if st["name"] == "export_ct2":
            ct2_dir = Path(st["ct2_dir"])
            if ct2_dir.exists():
                shutil.rmtree(ct2_dir)
        run_env = _build_cuda_env() if st["name"] in ("rebuild_dataset", "benchmark_test") else None
        subprocess.run(st["cmd"], check=True, env=run_env)
        if st["name"] == "rebuild_dataset":
            # Verify split isolation & balance immediately after rebuilding from raw sources
            audit = audit_dataset_splits(args.dataset_root, args.doctor, args.batch)
            print(f"POST_REBUILD_SPLIT_ISOLATION: PASS ({audit['batch_root']})")
            for w in audit["warnings"]:
                print(f"WARNING: {w}")
        if st["name"] == "export_ct2":
            _apply_ct2_post_export(Path(st["ct2_dir"]), Path(st["merged_dir"]), args.decode_overrides_json)

    run_name = args.run_name or f"{args.doctor}_{args.batch}"
    base_eval_dir = Path(args.baseline_out_dir or (Path("outputs/evaluations") / args.doctor / f"baseline_{args.batch}_turbo"))
    bench_out_dir = Path("outputs/benchmarks") / f"{run_name}_on_{args.batch}test"
    summary_md = write_pipeline_summary(
        run_name=run_name,
        doctor=args.doctor,
        batch=args.batch,
        audit=audit,
        adapter_dir=Path("models/adapters") / run_name,
        base_metrics_json=base_eval_dir / "metrics.json",
        bench_summary_json=bench_out_dir / "summary.json",
        triage_root=Path("outputs/triage") / run_name,
    )
    print(f"\nPIPELINE_SUMMARY: {summary_md}")
    print("PIPELINE_COMPLETE=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
