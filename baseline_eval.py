"""
baseline_eval.py: Evaluate a pretrained Whisper model (or Whisper + LoRA adapter)
on AudioFolder train/validation/test splits and save metrics + predictions.

Uses soundfile + load_dataset("csv") so there is zero torchcodec dependency.

Usage:
    # Zero-shot baseline on validation & test
    python baseline_eval.py --doctor DC-22248 --batch nov_2026 --splits validation test

    # Evaluate fine-tuned LoRA adapter on test
    python baseline_eval.py --doctor DC-22248 --batch nov_2026 --splits test ^
        --adapter-dir models/adapters/DC-22248 --run-name lora_v1_test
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
    p.add_argument("--batch-size", type=int, default=8, help="Inference batch size")
    p.add_argument("--language", default="english", help="Whisper language")
    p.add_argument("--initial-prompt", default=DEFAULT_PROMPT, help="Optional decoder prompt (empty to disable)")
    p.add_argument("--run-name", default=None, help="Prefix for saved output files")
    p.add_argument("--no-postprocess", action="store_true", help="Disable regex name/command post-processing")
    return p.parse_args()


def get_dtype_and_device() -> tuple[torch.dtype, str]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return dtype, "cuda"
    return torch.float32, "cpu"


def load_model(model_id: str, adapter_dir: str | None, language: str, dtype: torch.dtype, device: str):
    processor = WhisperProcessor.from_pretrained(model_id, language=language, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    model.config.forced_decoder_ids = None
    model.generation_config.language = language
    model.generation_config.task = "transcribe"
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
) -> tuple[pd.DataFrame, list[str]]:
    meta_path = os.path.join(split_dir, "metadata.csv")
    df = pd.read_csv(meta_path, encoding="utf-8", dtype=str, keep_default_na=False)

    prompt_ids = None
    if initial_prompt.strip():
        prompt_ids = processor.get_prompt_ids(initial_prompt.strip(), return_tensors="pt").to(device)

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

        gen_kwargs = {"max_new_tokens": 225}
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
    print(f"Device: {device} | dtype: {dtype} | model: {args.model_id} | adapter: {args.adapter_dir or 'none'}")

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
            split_dir, processor, model, device, dtype, args.batch_size, args.initial_prompt
        )
        elapsed = round(time.time() - t0, 2)

        summary, per_row = compute_dataset_metrics(
            df["transcription"].tolist(),
            raw_hyps,
            apply_postprocess=not args.no_postprocess,
        )
        summary["split"] = split
        summary["model_id"] = args.model_id
        summary["adapter_dir"] = args.adapter_dir
        summary["elapsed_sec"] = elapsed
        all_summaries[split] = summary

        pred_df = df[["file_name", "source_file", "duration", "transcription"]].copy()
        pred_df["raw_prediction"] = raw_hyps
        pred_df["processed_prediction"] = [r["processed_hyp"] for r in per_row]
        pred_df["norm_wer"] = [r["norm_wer"] for r in per_row]
        pred_df["date_match"] = [r["date_match"] for r in per_row]
        pred_df["header_char_sim"] = [r["header_char_sim"] for r in per_row]
        pred_df.to_csv(os.path.join(out_dir, f"{model_tag}_{split}_predictions.csv"), index=False, encoding="utf-8")

        print(
            f"\n[{split}] clips={summary['num_clips']} | time={elapsed}s | "
            f"Norm WER={summary['norm_wer_pct']}% | Raw WER={summary['raw_wer_pct']}% | "
            f"CER={summary['norm_cer_pct']}% | DateAcc={summary['date_accuracy_pct']}% | "
            f"HeaderSim={summary['header_mean_char_sim']}"
        )

    summary_path = os.path.join(out_dir, f"{model_tag}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(all_summaries, fh, indent=2)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
