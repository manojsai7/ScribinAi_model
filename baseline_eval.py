"""
baseline_eval.py: Evaluate a Whisper checkpoint (zero-shot or base + LoRA adapter)
on S3-ready AudioFolder splits (dataset/<doctor>/<batch>/{train,validation,test}/).

Design:
  - RAW model output is the headline score; Layer-2 postprocessing is reported side-by-side.
  - Locks language="en" and task="transcribe" for multilingual checkpoints (skips for .en).
  - Validates Mel bin compatibility (128 for large-v3-turbo vs 80 for medium).
  - Measures processing time per audio minute & realtime factor.
  - Requires --final when touching the held-out test split.

Usage:
    # Choose model / inspect validation split ONLY (default)
    python baseline_eval.py --doctor DC-22248 --batch nov_2026 --model-id openai/whisper-large-v3-turbo --batch-size 4

    # Evaluate trained LoRA adapter on validation & held-out test
    python baseline_eval.py --doctor DC-22248 --batch nov_2026 --model-id openai/whisper-large-v3-turbo ^
        --adapter models/adapters/DC-22248 --splits validation test --final --batch-size 4
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import soundfile as sf

from eval_metrics import evaluate, evaluate_by_group
from keyword_tools import build_prompt, keyword_scores, load_keywords
from pipeline.english_guard import build_us_english_suppress_tokens
from postprocess import postprocess_prediction

SR = 16000
DEFAULT_PROMPT = (
    "Medical clinical dictation. Patient name, date, clinical notes. "
    "Use standard punctuation and medical abbreviations."
)
HEADLINE = [
    "wer_lexical_pct", "wer_strict_pct", "wer_lexical_body_pct", "cer_lexical_pct", "cer_strict_pct",
    "medical_term_acc_pct", "numbers_acc_pct",
    "name_exact_pct", "name_cer_pct", "name_case_errors",
    "date_value_pct", "date_format_pct", "date_cer_pct", "tag_exact_pct",
    "period_f1_pct", "comma_f1_pct", "colon_f1_pct", "punct_micro_f1_pct",
    "sec_per_audio_min",
]


def load_audio_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr} Hz")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def doctor_of(file_name: str, default_doctor: str = "unknown") -> str:
    m = re.match(r"(DC-\d+)", Path(str(file_name)).name)
    return m.group(1) if m else default_doctor


def _resolve_audio_col(df: pd.DataFrame) -> str:
    if "file_name" in df.columns:
        return "file_name"
    if "audio_file" in df.columns:
        return "audio_file"
    raise KeyError(f"CSV must contain 'file_name' or 'audio_file' (found: {list(df.columns)})")


def run_split_eval(
    df: pd.DataFrame,
    split_root: Path,
    transcribe: Callable[[List[np.ndarray]], List[str]],
    batch_size: int = 4,
    names: Optional[Sequence[str]] = None,
    abbrev: Optional[Dict[str, str]] = None,
    keywords: Optional[Sequence[str]] = None,
    rewrite_commands: bool = True,
    normalize_dates: bool = True,
    date_style: str = "auto",
    name_case: str = "auto",
    default_doctor: str = "unknown",
):
    """Transcribe clips, track speed & per-clip failures, and score raw + postprocessed."""
    rows = df.reset_index(drop=True)
    audio_col = _resolve_audio_col(rows)
    if date_style == "auto":
        yrs_4 = sum(len(re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b", str(t))) for t in rows["transcription"])
        yrs_2 = sum(len(re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2}\b", str(t))) for t in rows["transcription"])
        date_style = "preserve" if yrs_4 > yrs_2 else "mdyy"
    if name_case == "auto":
        name_case = "title"
    preds: Dict[int, str] = {}
    durs: Dict[int, float] = {}
    skipped: List[dict] = []

    t0 = time.time()
    for start in range(0, len(rows), batch_size):
        batch_idx, arrays = [], []
        for i in range(start, min(start + batch_size, len(rows))):
            rel = str(rows.loc[i, audio_col])
            try:
                arr = load_audio_16k(split_root / rel)
                arrays.append(arr)
                durs[i] = len(arr) / SR
                batch_idx.append(i)
            except Exception as exc:
                skipped.append({"audio_file": rel, "reason": f"{type(exc).__name__}: {exc}"})
        if not arrays:
            continue
        try:
            outs = transcribe(arrays)
            if len(outs) != len(arrays):
                raise RuntimeError(f"model returned {len(outs)} outputs for {len(arrays)} clips")
        except Exception as exc:
            for i in batch_idx:
                skipped.append({"audio_file": str(rows.loc[i, audio_col]), "reason": f"generate failed: {exc}"})
            continue
        preds.update(dict(zip(batch_idx, outs)))

    elapsed_sec = round(time.time() - t0, 2)
    ok = sorted(preds)
    if not ok:
        raise RuntimeError(f"no clip could be transcribed; first problems: {skipped[:3]}")

    ok_df = rows.loc[ok].copy()
    refs = ok_df["transcription"].fillna("").astype(str).tolist()
    raw = [preds[i] for i in ok]
    durations_sec = [durs[i] for i in ok]

    raw_metrics, per_clip = evaluate(
        refs, raw, names=names, abbrev=abbrev, keywords=keywords,
        durations_sec=durations_sec, elapsed_sec=elapsed_sec, return_per_clip=True,
    )
    post_metrics = evaluate(
        refs, raw, names=names, abbrev=abbrev, keywords=keywords,
        postprocess=True, rewrite_commands=rewrite_commands, normalize_dates=normalize_dates,
        date_style=date_style, name_case=name_case,
        durations_sec=durations_sec, elapsed_sec=elapsed_sec,
    )
    doctors = ok_df[audio_col].map(lambda p: doctor_of(p, default_doctor)).tolist()
    metrics: dict = {
        "clips_scored": len(ok),
        "clips_skipped": len(skipped),
        "raw": raw_metrics,
        "postprocessed": post_metrics,
    }
    if keywords:
        metrics["keyword_scores_raw"] = keyword_scores(refs, raw, keywords)
    if len(set(doctors)) > 1:
        metrics["raw_by_doctor"] = evaluate_by_group(refs, raw, doctors, names=names, abbrev=abbrev, keywords=keywords)

    post_texts = [
        postprocess_prediction(
            p, names,
            rewrite_commands=rewrite_commands,
            normalize_dates=normalize_dates,
            date_style=date_style,
            name_case=name_case,
        )
        for p in raw
    ]
    results = pd.DataFrame({
        "audio_file": ok_df[audio_col].values,
        "doctor": doctors,
        "duration": [round(durs[i], 2) for i in ok],
        "reference": refs,
        "prediction": raw,
        "prediction_postprocessed": post_texts,
    })
    results = pd.concat([results, pd.DataFrame(per_clip).drop(columns="index")], axis=1)
    return metrics, results, pd.DataFrame(skipped, columns=["audio_file", "reason"])


def build_transcriber(
    model_id: str,
    adapter: Optional[str],
    num_beams: int = 1,
    max_new_tokens: int = 384,
    language: str = "en",
    initial_prompt: str = "",
):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    english_only = model_id.endswith(".en") or "distil" in model_id.lower()
    lang_kwargs = {} if english_only else {"language": language, "task": "transcribe"}

    print(f"Loading {model_id} on {device} ({dtype}){' + adapter ' + adapter if adapter else ''}...")
    processor = WhisperProcessor.from_pretrained(model_id, **lang_kwargs)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)

    if processor.feature_extractor.feature_size != model.config.num_mel_bins:
        raise ValueError(
            f"Mel bin mismatch: feature_extractor={processor.feature_extractor.feature_size} "
            f"!= model.config.num_mel_bins={model.config.num_mel_bins}"
        )

    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()

    en_suppress = [] if english_only else build_us_english_suppress_tokens(processor.tokenizer)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = en_suppress
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = en_suppress
    if not english_only:
        model.generation_config.language = language
        model.generation_config.task = "transcribe"

    model = model.to(device).eval()

    prompt_ids = None
    if initial_prompt.strip():
        raw_pids = processor.get_prompt_ids(initial_prompt.strip(), return_tensors="pt")
        prompt_ids = torch.as_tensor(raw_pids, dtype=torch.long, device=device).reshape(-1)

    def transcribe(arrays: List[np.ndarray]) -> List[str]:
        feats = processor.feature_extractor(arrays, sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(device=device, dtype=dtype)
        gen_kw = {
            "input_features": feats,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "no_repeat_ngram_size": 5,
            **lang_kwargs,
        }
        if en_suppress:
            gen_kw["suppress_tokens"] = en_suppress
        if prompt_ids is not None:
            gen_kw["prompt_ids"] = prompt_ids
        with torch.inference_mode():
            ids = model.generate(**gen_kw)
        return [t.strip() for t in processor.tokenizer.batch_decode(ids, skip_special_tokens=True)]

    return transcribe, {
        "device": str(device),
        "dtype": str(dtype),
        "english_only": english_only,
        "mel_bins": int(model.config.num_mel_bins),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Whisper baseline or LoRA adapter on AudioFolder splits.")
    ap.add_argument("--doctor", default="DC-22248", help="Doctor ID under dataset/ (default: DC-22248)")
    ap.add_argument("--batch", default="nov_2026", help="Batch name under dataset/<doctor>/ (default: nov_2026)")
    ap.add_argument("--dataset-root", default="dataset", help="Dataset root directory")
    ap.add_argument("--model-id", default="openai/whisper-large-v3-turbo", help="Base Whisper model")
    ap.add_argument("--adapter", default=None, help="Optional trained PEFT LoRA adapter directory")
    ap.add_argument("--output-dir", default=None, help="Output folder (default: outputs/evaluations/<doctor>/<tag>)")
    ap.add_argument("--splits", nargs="+", default=["validation"], choices=["train", "validation", "test"])
    ap.add_argument("--final", action="store_true", help="Required when evaluating held-out test split")
    ap.add_argument("--batch-size", type=int, default=4, help="Batch size (4 recommended for 16 GB T4)")
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--language", default="en", help="Locked Whisper ISO language code (default: en)")
    ap.add_argument("--initial-prompt", default="", help="Optional decoder prompt (empty default avoids zero-shot prompt echo)")
    ap.add_argument("--keywords", default=None, help="Optional keywords.txt path")
    ap.add_argument("--use-keyword-prompt", action="store_true", help="Append keywords.txt into initial prompt")
    ap.add_argument("--names", default=None, help="Optional file of canonical patient names (1 per line)")
    ap.add_argument("--abbrev", default=None, help="Optional JSON abbreviation map")
    ap.add_argument("--max-samples", type=int, default=0, help="Smoke-test sample limit (0 = all)")
    args = ap.parse_args(argv)

    if "test" in args.splits and not args.final:
        sys.exit("The test split is held out for final comparison only. Run validation first, or add --final.")

    keywords = load_keywords(args.keywords) if args.keywords else None
    names = [ln.strip() for ln in open(args.names, encoding="utf-8") if ln.strip()] if args.names else None
    abbrev = json.load(open(args.abbrev, encoding="utf-8")) if args.abbrev else None

    prompt = args.initial_prompt
    if keywords and args.use_keyword_prompt:
        kw_str = build_prompt(keywords)
        prompt = f"{prompt} Key terms: {kw_str}".strip() if prompt else kw_str

    if args.adapter:
        adapter_tag = Path(args.adapter).name or "lora"
        tag = f"{adapter_tag}_{args.model_id.split('/')[-1]}"
    else:
        tag = "baseline_" + args.model_id.split("/")[-1]
    out_dir = Path(args.output_dir or (Path("outputs/evaluations") / args.doctor / tag))
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_root = Path(args.dataset_root) / args.doctor / args.batch

    transcribe, info = build_transcriber(
        args.model_id, args.adapter, args.num_beams, language=args.language, initial_prompt=prompt
    )
    summary = {"model_id": args.model_id, "adapter": args.adapter, "num_beams": args.num_beams, **info, "splits": {}}

    for split in args.splits:
        split_dir = batch_root / split
        meta_path = split_dir / "metadata.csv"
        if not meta_path.is_file():
            sys.exit(f"Missing {meta_path}")
        df = pd.read_csv(meta_path, encoding="utf-8", dtype=str, keep_default_na=False)
        if args.max_samples > 0:
            df = df.sample(n=min(args.max_samples, len(df)), random_state=0)

        print(f"\n--- {split}: {len(df)} clips ---")
        metrics, results, skipped = run_split_eval(
            df, split_dir, transcribe, batch_size=args.batch_size,
            names=names, abbrev=abbrev, keywords=keywords, default_doctor=args.doctor,
        )
        summary["splits"][split] = metrics
        results.to_csv(out_dir / f"predictions_{split}.csv", index=False, encoding="utf-8")
        if len(skipped):
            skipped.to_csv(out_dir / f"skipped_{split}.csv", index=False, encoding="utf-8")
            print(f"WARNING: {len(skipped)} clip(s) skipped (see skipped_{split}.csv)")

        print("RAW model output (headline):")
        for k in HEADLINE:
            print(f"  {k:24} {metrics['raw'].get(k)}")
        print("Layer-2 postprocessed:")
        for k in ("wer_lexical_pct", "wer_strict_pct", "name_exact_pct", "date_format_pct", "punct_micro_f1_pct"):
            print(f"  {k:24} {metrics['postprocessed'].get(k)}")

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
