"""
benchmark_dc22089_asr.py: Read-only ASR benchmark harness for DC-22089 (and regression splits).

Compares candidate ASR backends on a manifest CSV/JSONL test split WITHOUT modifying
any model weights, adapters, or live serving directories:
  1. models/ct2/GENERAL                    (fine-tuned multi-doctor turbo CT2)
  2. models/ct2/DC-22089_clean_v2          (fine-tuned DC-22089 turbo CT2)
  3. openai/whisper-large-v3 + hotwords    (untuned full 32-layer Whisper large-v3 + specialty lexicon hotwords)
  4. --include-transcribe-medical          (optional AWS Transcribe Medical batch job with custom vocab)

Metrics reported per backend:
  * wer_lexical_pct, cer_lexical_pct, wer_strict_pct
  * medical_term_acc_pct, numbers_acc_pct
  * allergy_negation_flip_count (critical patient-safety metric)
  * p50_latency_sec, p95_latency_sec, total_elapsed_sec, sec_per_audio_min

Example (on EC2 GPU):
  python3 benchmark_dc22089_asr.py \\
    --manifest dataset/DC-22089/clean_v2/test_manifest.csv \\
    --audio-root dataset/DC-22089/clean_v2 \\
    --out-dir outputs/benchmarks/dc22089_asr_benchmark
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from eval_metrics import evaluate
from infer import _read_decode_overrides
from pipeline.english_guard import get_ct2_suppress_tokens
from pipeline.lexicon import DEFAULT_LEXICON_PATH

_DEFAULT_HOTWORD_SEED = [
    "HEENT", "normocephalic", "atraumatic", "naproxen", "Robaxin", "methocarbamol",
    "Flexeril", "cyclobenzaprine", "tramadol", "Cymbalta", "duloxetine", "rosuvastatin",
    "meclizine", "gabapentin", "Lyrica", "pregabalin", "brachioradialis", "Hoffmann",
    "Spurling", "FABER", "quadratus lumborum", "supraspinatus", "impingement",
    "discectomy", "laminotomy", "laminectomy", "foraminotomy", "arthrodesis",
    "vertebroplasty", "labral repair", "capsular structures", "radiculopathy",
    "spondylolisthesis", "spondylosis", "lumbar lordosis", "medial branch block",
    "epidural steroid injection", "intraarticular corticosteroid", "corticosteroid",
    "cervical", "thoracic", "lumbar", "no known drug allergies", "NKDA", "p.r.n.",
]

_ALLERGY_NEG_RE = re.compile(
    r"\b(?:no\s+known\s+(?:drug\s+)?allerg(?:y|ies)|nkda|denies\s+(?:any\s+)?(?:drug\s+)?allerg(?:y|ies)|no\s+(?:drug\s+)?allerg(?:y|ies))\b",
    re.IGNORECASE,
)
_ALLERGY_POS_RE = re.compile(
    r"\b(?:allerg(?:y|ies)\s+to|allergic\s+to|has\s+(?:drug\s+)?allergies)\b",
    re.IGNORECASE,
)


def count_allergy_negation_flips(refs: List[str], preds: List[str]) -> Tuple[int, List[Dict[str, str]]]:
    """Count clips where allergy polarity flips between negated (NKDA) and positive."""
    flips: List[Dict[str, str]] = []
    for ref, pred in zip(refs, preds):
        ref_neg = bool(_ALLERGY_NEG_RE.search(ref or ""))
        ref_pos = bool(_ALLERGY_POS_RE.search(ref or "")) and not ref_neg
        pred_neg = bool(_ALLERGY_NEG_RE.search(pred or ""))
        pred_pos = bool(_ALLERGY_POS_RE.search(pred or "")) and not pred_neg

        if ref_neg and not pred_neg:
            flips.append({"type": "nkda_dropped_or_flipped", "ref": ref, "pred": pred})
        elif ref_pos and pred_neg:
            flips.append({"type": "positive_allergy_negated", "ref": ref, "pred": pred})
    return len(flips), flips


def percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 4)
    return round(ordered[f] * (c - k) + ordered[c] * (k - f), 4)


def load_specialty_hotwords(lexicon_path: Path, max_chars: int = 1200) -> str:
    """Build a bounded hotwords string from curated spine/ortho seeds + medical_lexicon.json."""
    terms: List[str] = list(_DEFAULT_HOTWORD_SEED)
    seen = {t.lower() for t in terms}

    if lexicon_path.is_file():
        data = json.loads(lexicon_path.read_text(encoding="utf-8"))
        for phrase in data.get("multi_phrases", []):
            p = str(phrase).strip()
            if p and p.lower() not in seen:
                terms.append(p)
                seen.add(p.lower())
        for term in data.get("single_terms", []):
            t = str(term).strip()
            if len(t) >= 8 and t.lower() not in seen:
                terms.append(t)
                seen.add(t.lower())

    out: List[str] = []
    cur_len = 0
    for term in terms:
        add_len = len(term) + (2 if out else 0)
        if cur_len + add_len > max_chars:
            break
        out.append(term)
        cur_len += add_len
    return ", ".join(out)


def load_manifest(
    manifest_path: Path,
    audio_root: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Load CSV or JSONL manifest with audio path, reference text, and optional duration."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows: List[Dict[str, object]] = []
    if manifest_path.suffix.lower() == ".jsonl":
        raw_items = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            raw_items = list(csv.DictReader(f))

    root = audio_root or manifest_path.parent
    for item in raw_items:
        audio_rel = str(
            item.get("audio_file")
            or item.get("file_name")
            or item.get("audio_path")
            or item.get("path")
            or item.get("file")
            or ""
        ).strip()
        if not audio_rel:
            continue
        audio_path = Path(audio_rel)
        if not audio_path.is_absolute():
            candidates = [
                root / audio_path,
                root / "test" / audio_path.name,
                root / "audio" / audio_path.name,
                manifest_path.parent / audio_path,
            ]
            resolved = next((c for c in candidates if c.is_file()), candidates[0])
        else:
            resolved = audio_path

        ref = str(
            item.get("reference")
            or item.get("transcription")
            or item.get("text")
            or item.get("transcript")
            or item.get("ground_truth")
            or ""
        ).strip()
        dur_raw = item.get("duration") or item.get("duration_sec") or 0.0
        try:
            dur = float(dur_raw)
        except (TypeError, ValueError):
            dur = 0.0

        rows.append({
            "audio_file": audio_rel,
            "audio_path": resolved,
            "reference": ref,
            "duration": dur,
        })
        if limit and len(rows) >= limit:
            break
    return rows


def _load_audio_16k_mono(path: Path):
    """Load audio as 16 kHz mono float32 numpy array, bypassing PyAV metadata_errors mismatch."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype("float32")
    if sr != 16000:
        try:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000).astype("float32")
        except ImportError:
            # Linear resample fallback when librosa is absent
            n_out = max(1, int(round(len(audio) * 16000.0 / sr)))
            audio = np.interp(
                np.linspace(0.0, len(audio) - 1, num=n_out),
                np.arange(len(audio)),
                audio,
            ).astype("float32")
    return audio


def _build_benchmark_decode_kw(
    model_dir_or_id: str,
    *,
    beam_size: Optional[int] = None,
    suppress_ids: Optional[List[int]] = None,
    hotwords: Optional[str] = None,
) -> Dict[str, object]:
    """Mirror live infer.py CT2 decoding settings (including per-model decode_overrides from scribinai_meta.json)."""
    is_local_ct2 = Path(model_dir_or_id).is_dir() and (Path(model_dir_or_id) / "model.bin").is_file()
    ov = _read_decode_overrides(model_dir_or_id) if is_local_ct2 else {}
    eff_beam = max(1, int(beam_size if beam_size is not None else ov.get("beam_size", 5)))
    kw: Dict[str, object] = {
        "language": "en",
        "task": "transcribe",
        "beam_size": eff_beam,
        "vad_filter": False,
        "no_repeat_ngram_size": int(ov.get("no_repeat_ngram_size", 5)),
        "condition_on_previous_text": False,
        # Fine-tuned local CT2 dirs already bake suppress_ids into config.json (matches infer.py)
        "suppress_tokens": [] if is_local_ct2 else (suppress_ids or []),
        "temperature": ov.get("temperature", 0.0),
        "repetition_penalty": ov.get("repetition_penalty", 1.05),
        "no_speech_threshold": 0.75,
        "log_prob_threshold": -1.5,
        "compression_ratio_threshold": 2.6,
    }
    if kw["beam_size"] > 1:  # type: ignore[operator]
        kw["patience"] = float(ov.get("patience", 1.0))
    if "without_timestamps" in ov:
        kw["without_timestamps"] = bool(ov["without_timestamps"])
    if hotwords:
        kw["hotwords"] = hotwords
    return kw


def run_ct2_backend(
    name: str,
    model_dir_or_id: str,
    rows: List[Dict[str, object]],
    *,
    device: str = "cuda",
    compute_type: Optional[str] = None,
    beam_size: Optional[int] = None,
    hotwords: Optional[str] = None,
) -> Dict[str, object]:
    """Run read-only faster-whisper transcription over manifest rows."""
    from faster_whisper import WhisperModel  # imported lazily so CLI --help works without GPU deps

    is_local_ct2 = Path(model_dir_or_id).is_dir() and (Path(model_dir_or_id) / "model.bin").is_file()
    ov = _read_decode_overrides(model_dir_or_id) if is_local_ct2 else {}
    eff_compute = compute_type if compute_type is not None else str(ov.get("compute_type", "float16"))
    eff_beam = max(1, int(beam_size if beam_size is not None else ov.get("beam_size", 5)))
    print(f"\n[{name}] Loading model: {model_dir_or_id} (device={device}, compute_type={eff_compute}, beam_size={eff_beam})")
    model = WhisperModel(model_dir_or_id, device=device, compute_type=eff_compute)
    suppress_ids = get_ct2_suppress_tokens(model_dir_or_id)

    preds: List[str] = []
    refs: List[str] = []
    durations: List[float] = []
    latencies: List[float] = []
    missing_audio = 0

    t_all = time.perf_counter()
    for idx, row in enumerate(rows, 1):
        apath = Path(row["audio_path"])  # type: ignore[arg-type]
        if not apath.is_file():
            missing_audio += 1
            continue

        kw = _build_benchmark_decode_kw(
            model_dir_or_id,
            beam_size=eff_beam,
            suppress_ids=suppress_ids,
            hotwords=hotwords,
        )

        audio_arr = _load_audio_16k_mono(apath)
        t0 = time.perf_counter()
        segments, info = model.transcribe(audio_arr, **kw)
        text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
        dt = time.perf_counter() - t0

        preds.append(text)
        refs.append(str(row["reference"]))
        dur = float(row["duration"] or 0.0) or float(getattr(info, "duration", 0.0) or 0.0)
        durations.append(dur)
        latencies.append(dt)

        if idx % 25 == 0 or idx == len(rows):
            print(f"  [{name}] {idx}/{len(rows)} clips processed")

    elapsed = time.perf_counter() - t_all
    metrics = evaluate(
        refs,
        preds,
        durations_sec=durations,
        elapsed_sec=elapsed,
    )
    flip_count, flips = count_allergy_negation_flips(refs, preds)

    summary = {
        "backend": name,
        "model": model_dir_or_id,
        "hotwords_enabled": bool(hotwords),
        "beam_size": eff_beam,
        "compute_type": eff_compute,
        "clips_evaluated": len(preds),
        "missing_audio": missing_audio,
        "wer_lexical_pct": metrics.get("wer_lexical_pct"),
        "cer_lexical_pct": metrics.get("cer_lexical_pct"),
        "wer_strict_pct": metrics.get("wer_strict_pct"),
        "medical_term_acc_pct": metrics.get("medical_term_acc_pct"),
        "numbers_acc_pct": metrics.get("numbers_acc_pct"),
        "allergy_negation_flip_count": flip_count,
        "p50_latency_sec": percentile(latencies, 50),
        "p95_latency_sec": percentile(latencies, 95),
        "total_elapsed_sec": round(elapsed, 2),
        "sec_per_audio_min": metrics.get("sec_per_audio_min"),
        "foreign_script_clips": metrics.get("foreign_script_clips"),
        "sample_allergy_flips": flips[:10],
        "predictions": [
            {
                "audio_file": str(rows[i]["audio_file"]),
                "reference": refs[i],
                "prediction": preds[i],
                "latency_sec": round(latencies[i], 4),
            }
            for i in range(len(preds))
        ],
    }
    return summary


def write_markdown_report(results: List[Dict[str, object]], out_path: Path) -> None:
    lines = [
        "# DC-22089 Read-Only ASR Benchmark Summary",
        "",
        "| Backend | Clips | WER Lexical % | CER % | Med Term Acc % | Numbers Acc % | Allergy Flips | p50 s | p95 s | Sec/Min |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['backend']} | {r['clips_evaluated']} | {r.get('wer_lexical_pct')} | "
            f"{r.get('cer_lexical_pct')} | {r.get('medical_term_acc_pct')} | "
            f"{r.get('numbers_acc_pct')} | {r.get('allergy_negation_flip_count')} | "
            f"{r.get('p50_latency_sec')} | {r.get('p95_latency_sec')} | {r.get('sec_per_audio_min')} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only ASR benchmark for DC-22089.")
    p.add_argument("--manifest", type=Path, required=True, help="CSV or JSONL test manifest.")
    p.add_argument("--audio-root", type=Path, default=None, help="Base folder containing WAV files.")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/benchmarks/dc22089_asr_benchmark"))
    p.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON_PATH)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute-type", default=None, help="Optional override (defaults to model decode_overrides or float16).")
    p.add_argument("--beam-size", type=int, default=None, help="Optional override (defaults to model decode_overrides or 5).")
    p.add_argument("--limit", type=int, default=None, help="Optional cap on clips for smoke runs.")
    p.add_argument("--general-ct2", default="models/ct2/GENERAL")
    p.add_argument("--dc22089-ct2", default="models/ct2/DC-22089_clean_v2")
    p.add_argument("--dc22089-label", default="dc22089_clean_v2_ct2", help="Backend label & predictions filename prefix.")
    p.add_argument("--whisper-large-v3", default="large-v3")
    p.add_argument("--skip-general", action="store_true")
    p.add_argument("--skip-dc22089", action="store_true")
    p.add_argument("--skip-large-v3", action="store_true")
    p.add_argument(
        "--include-transcribe-medical",
        action="store_true",
        help="Optional: document/prepare AWS Transcribe Medical batch vocab (requires --s3-bucket).",
    )
    p.add_argument("--s3-bucket", default="", help="S3 bucket for optional AWS Transcribe Medical run.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_manifest(args.manifest, audio_root=args.audio_root, limit=args.limit)
    if not rows:
        print(f"No rows found in manifest: {args.manifest}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hotwords = load_specialty_hotwords(args.lexicon)
    results: List[Dict[str, object]] = []

    jobs: List[Tuple[str, str, Optional[str]]] = []
    if not args.skip_general and Path(args.general_ct2).exists():
        jobs.append(("general_ct2", args.general_ct2, None))
    if not args.skip_dc22089 and Path(args.dc22089_ct2).exists():
        jobs.append((args.dc22089_label, args.dc22089_ct2, None))
    if not args.skip_large_v3:
        jobs.append(("whisper_large_v3_hotwords", args.whisper_large_v3, hotwords))

    if not jobs:
        print("No runnable local/CT2 backends found. Check paths or flags.", file=sys.stderr)
        return 2

    for name, model_ref, hw in jobs:
        res = run_ct2_backend(
            name,
            model_ref,
            rows,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            hotwords=hw,
        )
        results.append(res)
        pred_file = args.out_dir / f"{name}_predictions.json"
        pred_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if args.include_transcribe_medical:
        if not args.s3_bucket:
            print(
                "[aws_transcribe_medical] Skipped: --s3-bucket is required for AWS Transcribe Medical batch jobs.",
                file=sys.stderr,
            )
        else:
            vocab_path = args.out_dir / "transcribe_medical_custom_vocab.txt"
            vocab_terms = [t.strip() for t in hotwords.split(",") if t.strip()]
            vocab_path.write_text("\n".join(vocab_terms) + "\n", encoding="utf-8")
            print(
                f"[aws_transcribe_medical] Prepared custom vocabulary ({len(vocab_terms)} terms) at {vocab_path}. "
                f"Upload approved de-identified test audio to s3://{args.s3_bucket}/ and launch a HIPAA/BAA-covered "
                "StartMedicalTranscriptionJob referencing this custom vocabulary."
            )

    summary_slim = [
        {k: v for k, v in r.items() if k not in ("predictions", "sample_allergy_flips")}
        for r in results
    ]
    (args.out_dir / "summary.json").write_text(json.dumps(summary_slim, indent=2), encoding="utf-8")
    write_markdown_report(results, args.out_dir / "summary.md")
    print(f"\nBenchmark complete. Summary written to {args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
