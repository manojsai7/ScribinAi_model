"""
baseline_eval.py: Evaluate a pretrained Whisper model (or Whisper + LoRA adapter)
on AudioFolder splits and save full clinical metrics + per-clip predictions.

Uses soundfile + metadata.csv (zero torchcodec dependency) and never strips
punctuation/casing via Whisper's EnglishTextNormalizer.

Usage:
    python baseline_eval.py --doctor DC-22248 --batch nov_2026 --splits validation test --batch-size 4
    python baseline_eval.py --doctor DC-22248 --batch nov_2026 --splits test --adapter-dir models/adapters/DC-22248 --batch-size 4
"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd
import soundfile as sf
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from eval_metrics import compute_dataset_metrics

DEFAULT_PROMPT = (
    "Medical clinical dictation. Patient name, date, clinical notes. "
    "Use standard punctuation and medical abbreviations."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Whisper baseline or LoRA adapter on AudioFolder splits.")
    p.add_argument("--doctor", default="DC-22248", help="Doctor ID (default: DC-22248)")
    p.add_argument("--batch", default="nov_2026", help="Batch folder under dataset/<doctor>/ (default: nov_2026)")
    p.add_argument("--dataset-root", default="dataset", help="Root dataset directory")
    p.add_argument("--outputs-root", default="outputs/evaluations", help="Output evaluations directory")
    p.add_argument("--model-id", default="openai/whisper-large-v3-turbo", help="Base Hugging Face Whisper model")
    p.add_argument("--adapter-dir", default=None, help="Optional PEFT LoRA adapter directory")
    p.add_argument("--splits", nargs="+", default=["validation", "test"], help="Splits to evaluate")
    p.add_argument("--batch-size", type=int, default=4, help="Inference batch size (4 recommended for 16GB T4)")
    p.add_argument("--language", default="en", help="Locked Whisper ISO language code (default: en)")
    p.add_argument("--initial-prompt", default=DEFAULT_PROMPT, help="Optional decoder prompt (empty string to disable)")
    p.add_argument("--medical-terms", default=None, help="Optional path to custom clinical lexicon file")
    p.add_argument("--run-name", default=None, help="Prefix for saved output files")
    p.add_argument("--no-postprocess", action="store_true", help="Disable Layer-2 regex post-processing")
    p.add_argument("--keep-date-format", action="store_true", help="Do not normalize written dates to M/D/YY")
    return p.parse_args()


def get_dtype_and_device() -> tuple[torch.dtype, str]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return dtype, "cuda"
    return torch.float32, "cpu"


def lock_whisper_generation(model: WhisperForConditionalGeneration, language: str) -> None:
    """Force English transcription and prevent multilingual Turbo translation drift."""
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = language
    model.generation_config.task = "transcribe"


def load_model(model_id: str, adapter_dir: str | None, language: str, dtype: torch.dtype, device: str):
    processor = WhisperProcessor.from_pretrained(model_id, language=language, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
    if processor.feature_extractor.feature_size != model.config.num_mel_bins:
        raise ValueError(
            f"Mel bin mismatch: feature_extractor={processor.feature_extractor.feature_size} "
            f"vs model.config.num_mel_bins={model.config.num_mel_bins}"
        )
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    lock_whisper_generation(model, language)
    model.to(device)
    model.eval()
    return processor, model


def transcribe_split(
    split_dir: str,
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    device: str,
    dtype: torch.dtype,
    batch_size: int,
    initial_prompt: str,
    language: str = "en",
) -> tuple[pd.DataFrame, list[str]]:
    meta_path = os.path.join(split_dir, "metadata.csv")
    df = pd.read_csv(meta_path, encoding="utf-8", dtype=str, keep_default_na=False)

    prompt_ids = None
    if initial_prompt.strip():
        raw_pids = processor.get_prompt_ids(initial_prompt.strip(), return_tensors="pt")
        prompt_ids = torch.as_tensor(raw_pids, dtype=torch.long, device=device).reshape(-1)

    predictions: list[str] = []
    for start in tqdm(range(0, len(df), batch_size), desc=f"Transcribing {os.path.basename(split_dir)}"):
        batch_df = df.iloc[start : start + batch_size]
        arrays = []
        for fname in batch_df["file_name"]:
            audio, sr = sf.read(os.path.join(split_dir, fname), dtype="float32")
            if sr != 16000:
                raise ValueError(f"Expected 16000 Hz, got {sr} Hz in {fname}")
            arrays.append(audio)

        inputs = processor.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt", padding=True
        )
        input_features = inputs.input_features.to(device=device, dtype=dtype)

        gen_kwargs = {
            "max_new_tokens": 225,
            "language": language,
            "task": "transcribe",
        }
        if prompt_ids is not None:
            gen_kwargs["prompt_ids"] = prompt_ids

        with torch.no_grad():
            pred_ids = model.generate(input_features, **gen_kwargs)

        texts = processor.batch_decode(pred_ids, skip_special_tokens=True)
        predictions.extend(t.strip() for t in texts)

    return df, predictions


def main() -> None:
    args = parse_args()
    dtype, device = get_dtype_and_device()
    print(f"Device: {device} | dtype: {dtype} | model: {args.model_id} | lang={args.language} | adapter: {args.adapter_dir or 'none'}")

    processor, model = load_model(args.model_id, args.adapter_dir, args.language, dtype, device)

    out_dir = os.path.join(args.outputs_root, args.doctor)
    os.makedirs(out_dir, exist_ok=True)
    model_tag = args.run_name or (
        ("lora_" + args.model_id.split("/")[-1]) if args.adapter_dir else ("baseline_" + args.model_id.split("/")[-1])
    )

    all_summaries = {}
    for split in args.splits:
        split_dir = os.path.join(args.dataset_root, args.doctor, args.batch, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Missing split directory: {split_dir}")

        t0 = time.time()
        df, raw_hyps = transcribe_split(
            split_dir, processor, model, device, dtype, args.batch_size, args.initial_prompt, args.language
        )
        elapsed = round(time.time() - t0, 2)
        durations = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0).tolist()

        summary, per_row = compute_dataset_metrics(
            df["transcription"].tolist(),
            raw_hyps,
            apply_postprocess=not args.no_postprocess,
            normalize_dates=not args.keep_date_format,
            medical_terms_path=args.medical_terms,
            durations_sec=durations,
            elapsed_sec=elapsed,
        )
        summary["split"] = split
        summary["model_id"] = args.model_id
        summary["adapter_dir"] = args.adapter_dir
        all_summaries[split] = summary

        pred_df = df[["file_name", "source_file", "duration", "transcription"]].copy()
        pred_df["raw_prediction"] = raw_hyps
        pred_df["processed_prediction"] = [r["processed_hyp"] for r in per_row]
        pred_df["norm_wer"] = [r["norm_wer"] for r in per_row]
        pred_df["norm_cer"] = [r["norm_cer"] for r in per_row]
        pred_df["date_match"] = [r["date_match"] for r in per_row]
        pred_df["header_char_sim"] = [r["header_char_sim"] for r in per_row]
        pred_df["header_cer"] = [r["header_cer"] for r in per_row]
        pred_df.to_csv(os.path.join(out_dir, f"{model_tag}_{split}_predictions.csv"), index=False, encoding="utf-8")

        print(
            f"\n[{split}] clips={summary['num_clips']} | audio={summary['total_audio_min']}m | "
            f"speed={summary['sec_per_audio_min']}s/min | NormWER={summary['norm_wer_pct']}% | "
            f"RawWER={summary['raw_wer_pct']}% | NormCER={summary['norm_cer_pct']}% | "
            f"MedAcc={summary['medical_term_acc_pct']}% | NumAcc={summary['numbers_acc_pct']}% | "
            f"DateFmt={summary['date_exact_format_acc_pct']}% | NameCER={summary['header_cer_pct']}% | "
            f"PunctF1={summary['punct_f1_pct']}%"
        )

    summary_path = os.path.join(out_dir, f"{model_tag}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(all_summaries, fh, indent=2)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
