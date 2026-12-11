"""
train_lora.py: Fine-tune Whisper with a per-doctor LoRA adapter (Strategy B).

Safeguards enforced:
  - Strict split isolation: trains ONLY on train/, selects checkpoint ONLY on validation/,
    and reports final metrics ONLY on held-out test/ (asserts 0 source_file leakage).
  - Keeps all valid clinical edge cases (never strips soft-flagged QC clips).
  - Validates Mel bin count (128 for large-v3-turbo vs 80 for medium) and <= 448 target tokens.
  - Masks label padding tokens with -100 while preserving <|endoftext|>.
  - Targets both attention + MLP projections (q/k/v/out_proj + fc1/fc2) for turbo's 4-layer decoder.
  - Locks language="en" and task="transcribe" across training and generation.
  - Disables Whisper EnglishTextNormalizer so punctuation/casing compliance is learned and scored.

Usage:
    python train_lora.py --doctor DC-22248 --batch nov_2026 --batch-size 4 --grad-accum 4 --merge
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    BitsAndBytesConfig,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from baseline_eval import DEFAULT_PROMPT, lock_whisper_generation, transcribe_split
from compare_runs import build_comparison
from eval_metrics import compute_dataset_metrics, normalize_for_wer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a per-doctor Whisper LoRA adapter.")
    p.add_argument("--doctor", default="DC-22248", help="Doctor ID")
    p.add_argument("--batch", default="nov_2026", help="Dataset batch name")
    p.add_argument("--dataset-root", default="dataset", help="Dataset root folder")
    p.add_argument("--models-root", default="models", help="Models root folder")
    p.add_argument("--outputs-root", default="outputs/evaluations", help="Evaluations output folder")
    p.add_argument("--model-id", default="openai/whisper-large-v3-turbo", help="Base Whisper model ID")
    p.add_argument("--language", default="en", help="Locked Whisper ISO language code (default: en)")
    p.add_argument("--epochs", type=int, default=5, help="Training epochs")
    p.add_argument("--batch-size", type=int, default=4, help="Per-device batch size (4 safe on 16GB T4)")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (eff batch=16)")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate for LoRA")
    p.add_argument("--warmup-ratio", type=float, default=0.1, help="Fraction of steps used for LR warmup")
    p.add_argument("--lora-r", type=int, default=32, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha")
    p.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    p.add_argument(
        "--target-modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        help="LoRA target linear projections (includes fc1/fc2 for turbo 4-layer decoder)",
    )
    p.add_argument("--use-8bit", action="store_true", help="Load base model in 8-bit")
    p.add_argument("--merge", action="store_true", help="Export merged HF weights to models/merged/<doctor>/")
    p.add_argument("--baseline-summary", default=None, help="Optional baseline JSON to print Before vs After table")
    p.add_argument("--medical-terms", default=None, help="Optional path to custom clinical lexicon file")
    p.add_argument("--skip-test", action="store_true", help="Skip final held-out test evaluation")
    return p.parse_args()


def assert_split_isolation(train_dir: str, val_dir: str, test_dir: str | None) -> None:
    """Fail immediately if any source recording crosses train, validation, or test."""
    def _sources(split_dir: str) -> set[str]:
        meta = pd.read_csv(os.path.join(split_dir, "metadata.csv"), encoding="utf-8", dtype=str, keep_default_na=False)
        return set(meta["source_file"])

    tr_s = _sources(train_dir)
    va_s = _sources(val_dir)
    if tr_s & va_s:
        raise RuntimeError(f"Data leakage detected between train and validation: {len(tr_s & va_s)} sources")
    if test_dir and os.path.isdir(test_dir):
        te_s = _sources(test_dir)
        if (tr_s & te_s) or (va_s & te_s):
            raise RuntimeError("Data leakage detected involving held-out test split!")


def build_hf_split(
    split_dir: str,
    processor: WhisperProcessor,
    expected_mel_bins: int,
    max_target_positions: int,
) -> Dataset:
    """Load metadata.csv + wavs using soundfile and extract log-mel features + raw formatted labels."""
    if processor.feature_extractor.feature_size != expected_mel_bins:
        raise ValueError(
            f"Mel bin mismatch: feature_extractor.feature_size={processor.feature_extractor.feature_size} "
            f"!= model.config.num_mel_bins={expected_mel_bins}"
        )

    meta_path = os.path.join(split_dir, "metadata.csv")
    df = pd.read_csv(meta_path, encoding="utf-8", dtype=str, keep_default_na=False)
    ds = Dataset.from_pandas(df[["file_name", "transcription"]], preserve_index=False)

    def _prepare(batch: dict[str, Any]) -> dict[str, Any]:
        wav_path = os.path.join(split_dir, batch["file_name"])
        audio, sr = sf.read(wav_path, dtype="float32")
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz, got {sr} Hz in {wav_path}")
        feats = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        if feats.shape[0] != expected_mel_bins:
            raise ValueError(f"Feature shape {feats.shape} does not match expected {expected_mel_bins} Mel bins")

        # Tokenize verbatim formatted transcription (NO EnglishTextNormalizer!)
        label_ids = processor.tokenizer(batch["transcription"]).input_ids
        if len(label_ids) > max_target_positions:
            raise ValueError(
                f"{batch['file_name']} label length {len(label_ids)} exceeds max_target_positions={max_target_positions}"
            )
        batch["input_features"] = feats
        batch["labels"] = label_ids
        return batch

    return ds.map(_prepare, remove_columns=ds.column_names)


@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: WhisperProcessor
    decoder_start_token_id: int
    max_target_positions: int = 448

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"].ne(1), -100)

        # Strip duplicated decoder_start_token_id at position 0 (Whisper shifts labels right internally)
        if labels.shape[1] > 0 and (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]

        if labels.shape[1] > self.max_target_positions:
            raise ValueError(
                f"Collated label batch length {labels.shape[1]} exceeds Whisper max_target_positions={self.max_target_positions}"
            )

        batch["labels"] = labels
        return batch


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Run train_lora.py on an AWS GPU instance (e.g. g4dn.xlarge).")

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Training {args.doctor}/{args.batch} | base={args.model_id} | lang={args.language} | bf16={use_bf16} | 8bit={args.use_8bit}")

    processor = WhisperProcessor.from_pretrained(args.model_id, language=args.language, task="transcribe")

    if args.use_8bit:
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            args.model_id, quantization_config=bnb_cfg, device_map="auto"
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)

    expected_mel_bins = int(getattr(model.config, "num_mel_bins", 128))
    max_target_positions = int(getattr(model.config, "max_target_positions", 448))
    lock_whisper_generation(model, args.language)
    model.config.use_cache = False

    train_dir = os.path.join(args.dataset_root, args.doctor, args.batch, "train")
    val_dir = os.path.join(args.dataset_root, args.doctor, args.batch, "validation")
    test_dir = os.path.join(args.dataset_root, args.doctor, args.batch, "test")

    assert_split_isolation(train_dir, val_dir, test_dir)
    train_ds = build_hf_split(train_dir, processor, expected_mel_bins, max_target_positions)
    val_ds = build_hf_split(val_dir, processor, expected_mel_bins, max_target_positions)
    print(f"Loaded isolated splits: train={len(train_ds)} clips | validation={len(val_ds)} clips (Mel bins={expected_mel_bins})")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=args.target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    from jiwer import wer as jiwer_wer

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
        raw_preds = [t.strip() for t in processor.batch_decode(pred_ids, skip_special_tokens=True)]
        raw_refs = [t.strip() for t in processor.batch_decode(label_ids, skip_special_tokens=True)]

        norm_pairs = [(normalize_for_wer(r), normalize_for_wer(p)) for r, p in zip(raw_refs, raw_preds) if normalize_for_wer(r)]
        norm_wer = jiwer_wer([r for r, _ in norm_pairs], [p for _, p in norm_pairs]) if norm_pairs else 0.0

        fmt_pairs = [(r, p) for r, p in zip(raw_refs, raw_preds) if r]
        raw_wer = jiwer_wer([r for r, _ in fmt_pairs], [p for _, p in fmt_pairs]) if fmt_pairs else 0.0
        return {
            "wer": round(float(norm_wer) * 100.0, 2),
            "raw_wer": round(float(raw_wer) * 100.0, 2),
        }

    ckpt_dir = os.path.join("checkpoints", args.doctor)
    adapter_out = os.path.join(args.models_root, "adapters", args.doctor)
    os.makedirs(adapter_out, exist_ok=True)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    training_args = Seq2SeqTrainingArguments(
        output_dir=ckpt_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        num_train_epochs=args.epochs,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        generation_max_length=225,
        generation_config=model.generation_config,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": DataCollatorSpeechSeq2Seq(processor, model.config.decoder_start_token_id, max_target_positions),
        "compute_metrics": compute_metrics,
    }
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    trainer.train()

    model.save_pretrained(adapter_out)
    processor.save_pretrained(adapter_out)
    print(f"Saved best LoRA adapter to {adapter_out}")

    if args.merge:
        if args.use_8bit:
            print("[warn] Skipping --merge because base model was loaded in 8-bit; reloading FP16/BF16 base to merge...")
            base_fp = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)
            merged_model = PeftModel.from_pretrained(base_fp, adapter_out).merge_and_unload()
        else:
            merged_model = model.merge_and_unload()
        merged_out = os.path.join(args.models_root, "merged", args.doctor)
        os.makedirs(merged_out, exist_ok=True)
        lock_whisper_generation(merged_model, args.language)
        merged_model.save_pretrained(merged_out)
        processor.save_pretrained(merged_out)
        print(f"Saved merged model to {merged_out}")

    if not args.skip_test and os.path.isdir(test_dir):
        eval_out = os.path.join(args.outputs_root, args.doctor)
        os.makedirs(eval_out, exist_ok=True)
        eval_model = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)
        eval_model = PeftModel.from_pretrained(eval_model, adapter_out).merge_and_unload()
        lock_whisper_generation(eval_model, args.language)
        eval_model.to("cuda").eval()

        t0 = time.time()
        df_test, hyps = transcribe_split(
            test_dir, processor, eval_model, "cuda", dtype, args.batch_size, DEFAULT_PROMPT, args.language
        )
        elapsed = round(time.time() - t0, 2)
        durations = pd.to_numeric(df_test["duration"], errors="coerce").fillna(0.0).tolist()

        summary, per_row = compute_dataset_metrics(
            df_test["transcription"].tolist(),
            hyps,
            apply_postprocess=True,
            normalize_dates=True,
            medical_terms_path=args.medical_terms,
            durations_sec=durations,
            elapsed_sec=elapsed,
        )
        summary["split"] = "test"
        summary["model_id"] = args.model_id
        summary["adapter_dir"] = adapter_out

        df_test[["file_name", "source_file", "duration", "transcription"]].assign(
            raw_prediction=hyps,
            processed_prediction=[r["processed_hyp"] for r in per_row],
            norm_wer=[r["norm_wer"] for r in per_row],
            norm_cer=[r["norm_cer"] for r in per_row],
            date_match=[r["date_match"] for r in per_row],
            header_char_sim=[r["header_char_sim"] for r in per_row],
            header_cer=[r["header_cer"] for r in per_row],
        ).to_csv(os.path.join(eval_out, "lora_test_predictions.csv"), index=False, encoding="utf-8")

        summary_path = os.path.join(eval_out, "lora_test_summary.json")
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"\nHeld-out test summary: {json.dumps(summary, indent=2)}")

        if args.baseline_summary and os.path.exists(args.baseline_summary):
            with open(args.baseline_summary, encoding="utf-8") as fb:
                b_raw = json.load(fb)
            base_test = b_raw["test"] if "test" in b_raw and isinstance(b_raw["test"], dict) else b_raw
            comp_rows = build_comparison(base_test, summary)
            comp_lines = [
                "# Baseline vs Fine-Tuned Comparison (test split)\n",
                "| Metric | Baseline | Fine-Tuned | Delta |",
                "| :--- | ---: | ---: | ---: |",
            ]
            for r in comp_rows:
                d_str = f"{r['delta']:+.2f}" if r["delta"] is not None else "n/a"
                comp_lines.append(f"| {r['metric']} | {r['baseline']} | {r['finetuned']} | {d_str} |")
            comp_txt = "\n".join(comp_lines)
            print("\n" + comp_txt)
            with open(os.path.join(eval_out, "comparison_test.md"), "w", encoding="utf-8") as fc:
                fc.write(comp_txt + "\n")


if __name__ == "__main__":
    main()
