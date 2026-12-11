"""
train_lora.py: Fine-tune Whisper with a per-doctor LoRA adapter (Strategy B).

Reads AudioFolder splits (metadata.csv + *.wav) directly using soundfile
(no torchcodec dependency), trains LoRA weights on train/ + validation/,
saves the best adapter to models/adapters/<doctor>/, and evaluates on test/.

Usage:
    python train_lora.py --doctor DC-22248 --batch nov_2026
    python train_lora.py --doctor DC-22248 --batch nov_2026 --model-id openai/whisper-large-v3-turbo --epochs 5 --lr 3e-4 --merge
"""
from __future__ import annotations

import argparse
import json
import os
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

from baseline_eval import DEFAULT_PROMPT, transcribe_split
from eval_metrics import compute_dataset_metrics, normalize_for_wer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a per-doctor Whisper LoRA adapter.")
    p.add_argument("--doctor", default="DC-22248", help="Doctor ID")
    p.add_argument("--batch", default="nov_2026", help="Dataset batch name")
    p.add_argument("--dataset-root", default="dataset", help="Dataset root folder")
    p.add_argument("--models-root", default="models", help="Models root folder")
    p.add_argument("--outputs-root", default="outputs/evaluations", help="Evaluations output folder")
    p.add_argument("--model-id", default="openai/whisper-large-v3-turbo", help="Base Whisper model ID")
    p.add_argument("--language", default="english", help="Whisper language")
    p.add_argument("--epochs", type=int, default=5, help="Training epochs")
    p.add_argument("--batch-size", type=int, default=8, help="Per-device train/eval batch size")
    p.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate for LoRA")
    p.add_argument("--warmup-ratio", type=float, default=0.1, help="Warmup ratio")
    p.add_argument("--lora-r", type=int, default=32, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha")
    p.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    p.add_argument("--use-8bit", action="store_true", help="Load base model in 8-bit (saves VRAM)")
    p.add_argument("--merge", action="store_true", help="Also export merged HF weights to models/merged/<doctor>/")
    p.add_argument("--skip-test", action="store_true", help="Skip final held-out test evaluation")
    return p.parse_args()


def build_hf_split(split_dir: str, processor: WhisperProcessor) -> Dataset:
    """Load metadata.csv + wavs using soundfile and extract log-mel features + token labels."""
    meta_path = os.path.join(split_dir, "metadata.csv")
    df = pd.read_csv(meta_path, encoding="utf-8", dtype=str, keep_default_na=False)
    ds = Dataset.from_pandas(df[["file_name", "transcription"]], preserve_index=False)

    def _prepare(batch: dict[str, Any]) -> dict[str, Any]:
        wav_path = os.path.join(split_dir, batch["file_name"])
        audio, sr = sf.read(wav_path, dtype="float32")
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz, got {sr} Hz in {wav_path}")
        batch["input_features"] = processor.feature_extractor(
            audio, sampling_rate=16000
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
        return batch

    return ds.map(_prepare, remove_columns=ds.column_names)


@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Run train_lora.py on an AWS GPU instance (e.g. g5.xlarge / g6.xlarge).")

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Training {args.doctor}/{args.batch} | base={args.model_id} | bf16={use_bf16} | 8bit={args.use_8bit}")

    processor = WhisperProcessor.from_pretrained(args.model_id, language=args.language, task="transcribe")

    train_dir = os.path.join(args.dataset_root, args.doctor, args.batch, "train")
    val_dir = os.path.join(args.dataset_root, args.doctor, args.batch, "validation")
    test_dir = os.path.join(args.dataset_root, args.doctor, args.batch, "test")

    train_ds = build_hf_split(train_dir, processor)
    val_ds = build_hf_split(val_dir, processor)

    if args.use_8bit:
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            args.model_id, quantization_config=bnb_cfg, device_map="auto"
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)

    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = args.language
    model.generation_config.task = "transcribe"

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    from jiwer import wer as jiwer_wer

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
        preds = [normalize_for_wer(t) for t in processor.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [normalize_for_wer(t) for t in processor.batch_decode(label_ids, skip_special_tokens=True)]
        pairs = [(r, p) for r, p in zip(refs, preds) if r]
        score = jiwer_wer([r for r, _ in pairs], [p for _, p in pairs]) if pairs else 0.0
        return {"wer": round(float(score) * 100.0, 2)}

    ckpt_dir = os.path.join("checkpoints", args.doctor)
    adapter_out = os.path.join(args.models_root, "adapters", args.doctor)
    os.makedirs(adapter_out, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=ckpt_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.epochs,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorSpeechSeq2Seq(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    trainer.train()
    model.save_pretrained(adapter_out)
    processor.save_pretrained(adapter_out)
    print(f"Saved best LoRA adapter to {adapter_out}")

    if args.merge and not args.use_8bit:
        merged_out = os.path.join(args.models_root, "merged", args.doctor)
        os.makedirs(merged_out, exist_ok=True)
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(merged_out)
        processor.save_pretrained(merged_out)
        print(f"Saved merged model to {merged_out}")

    if not args.skip_test and os.path.isdir(test_dir):
        eval_out = os.path.join(args.outputs_root, args.doctor)
        os.makedirs(eval_out, exist_ok=True)
        eval_model = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)
        eval_model = PeftModel.from_pretrained(eval_model, adapter_out).merge_and_unload()
        eval_model.config.forced_decoder_ids = None
        eval_model.generation_config.language = args.language
        eval_model.generation_config.task = "transcribe"
        eval_model.to("cuda").eval()

        df_test, hyps = transcribe_split(test_dir, processor, eval_model, "cuda", dtype, args.batch_size, DEFAULT_PROMPT)
        summary, per_row = compute_dataset_metrics(df_test["transcription"].tolist(), hyps, apply_postprocess=True)
        summary["model_id"] = args.model_id
        summary["adapter_dir"] = adapter_out

        df_test[["file_name", "source_file", "duration", "transcription"]].assign(
            raw_prediction=hyps,
            processed_prediction=[r["processed_hyp"] for r in per_row],
            norm_wer=[r["norm_wer"] for r in per_row],
            date_match=[r["date_match"] for r in per_row],
            header_char_sim=[r["header_char_sim"] for r in per_row],
        ).to_csv(os.path.join(eval_out, "lora_test_predictions.csv"), index=False, encoding="utf-8")

        with open(os.path.join(eval_out, "lora_test_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"Held-out test summary: {summary}")


if __name__ == "__main__":
    main()
