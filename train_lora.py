"""
train_lora.py: Per-doctor LoRA fine-tuning of Whisper on formatted dictation text (Strategy B).

Safeguards enforced:
  - Reads AudioFolder dataset/<doctor>/<batch>/{train,validation}/metadata.csv cleanly.
  - Strict split isolation: trains on train/ ONLY, selects best checkpoint on validation/
    using RAW model predictions (no postprocessing hiding errors), never touches test/.
  - Preserves all valid soft-flagged clinical edge cases (never drops needs_text_fix=True).
  - Validates Mel bins (128 for large-v3-turbo vs 80 for medium) and <= 448 target tokens.
  - Masks label padding tokens with -100 while preserving <|endoftext|>.
  - Targets attention + MLP (q_proj, k_proj, v_proj, out_proj, fc1, fc2) for turbo's 4-layer decoder.
  - Protects against overfitting with LoRA r=16 (attention projections), dropout=0.1,
    weight_decay=0.01, label_smoothing=0.05, Whisper SpecAugment, cosine LR, max 4 epochs,
    and early stopping on validation WER.
  - Casts trainable LoRA weights to fp32 so Tesla T4 (g4dn.xlarge) fp16 GradScaler never fails.
  - Locks language="en" and task="transcribe" across processor, generation_config, and Trainer.

Usage:
    python train_lora.py --doctor DC-22248 --batch nov_2026 --dry-run
    python train_lora.py --doctor DC-22248 --batch nov_2026 --merge
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from baseline_eval import doctor_of, load_audio_16k
from eval_metrics import clean_ws, evaluate, split_header
from keyword_tools import load_keywords
from pipeline.english_guard import build_us_english_suppress_tokens, ensure_ct2_alignment_heads

try:
    from torch.utils.data import Dataset as _DatasetBase
except ImportError:
    _DatasetBase = object

SELECT_METRICS = {
    "wer_strict": "wer_strict_pct",
    "wer_lexical": "wer_lexical_pct",
    "eval_loss": "eval_loss",
}
LOGGED_METRICS = {
    "wer_strict": "wer_strict_pct",
    "wer_lexical": "wer_lexical_pct",
    "wer_lexical_body": "wer_lexical_body_pct",
    "cer": "cer_lexical_pct",
    "medical_acc": "medical_term_acc_pct",
    "numbers_acc": "numbers_acc_pct",
    "name_exact": "name_exact_pct",
    "name_cer": "name_cer_pct",
    "date_value": "date_value_pct",
    "date_format": "date_format_pct",
    "period_f1": "period_f1_pct",
    "comma_f1": "comma_f1_pct",
}


def _audio_col(df: pd.DataFrame) -> str:
    if "file_name" in df.columns:
        return "file_name"
    if "audio_file" in df.columns:
        return "audio_file"
    raise KeyError(f"Expected 'file_name' or 'audio_file' column, got {list(df.columns)}")


def _patient_group(source_file: str) -> str:
    stem = Path(str(source_file)).stem
    m = re.match(r"^DC-\d+_[A-Za-z0-9'\-]+_(\d+)(?:_|$)", stem)
    return f"pid_{m.group(1)}" if m else str(source_file)


def assert_split_isolation(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: Optional[pd.DataFrame] = None) -> None:
    """Fail fast if any source recording OR numeric patient ID appears in more than one split."""
    if "source_file" not in train_df.columns or "source_file" not in val_df.columns:
        return
    tr_s = set(train_df["source_file"].astype(str))
    va_s = set(val_df["source_file"].astype(str))
    if tr_s & va_s:
        raise RuntimeError(f"Data leakage between train and validation: {len(tr_s & va_s)} shared sources")
    tr_p = {_patient_group(s) for s in tr_s}
    va_p = {_patient_group(s) for s in va_s}
    if tr_p & va_p:
        raise RuntimeError(f"Data leakage between train and validation: {len(tr_p & va_p)} shared patient IDs")
    if test_df is not None and "source_file" in test_df.columns:
        te_s = set(test_df["source_file"].astype(str))
        if (tr_s & te_s) or (va_s & te_s):
            raise RuntimeError("Data leakage involving held-out test split!")
        te_p = {_patient_group(s) for s in te_s}
        if (tr_p & te_p) or (va_p & te_p):
            raise RuntimeError("Patient-ID data leakage involving held-out test split!")


def detect_clinic_style(df: pd.DataFrame) -> Dict[str, str]:
    """Infer clinic date ('mdyy' vs 'preserve') and header name casing ('title' vs 'upper') from labels."""
    texts = df["transcription"].fillna("").astype(str).tolist()
    yr4 = sum(len(re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b", t)) for t in texts)
    yr2 = sum(len(re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2}\b", t)) for t in texts)
    date_style = "preserve" if yr4 > yr2 else "mdyy"

    upper_names = title_names = 0
    for t in texts:
        h = split_header(t)
        if h.found and h.name:
            alpha = [c for c in h.name if c.isalpha()]
            if len(alpha) >= 3 and h.name == h.name.upper():
                upper_names += 1
            elif alpha:
                title_names += 1
    name_case = "upper" if upper_names > title_names else "title"
    return {"date_style": date_style, "name_case": name_case}


def _resolve_eval_schedule(
    steps_per_epoch: int,
    eval_every_epochs: float,
    dry_run: bool,
    patience: int,
) -> Dict[str, Any]:
    """Compute eval/save strategy & step interval supporting fractional epochs (e.g. 0.5)."""
    if dry_run:
        return {"strategy": "steps", "eval_steps": 1, "save_steps": 1, "save_total_limit": 3}
    if eval_every_epochs <= 0:
        raise ValueError(f"--eval-every-epochs must be > 0, got {eval_every_epochs}")
    limit = max(3, int(patience) + 2)
    if abs(eval_every_epochs - 1.0) < 1e-6:
        return {"strategy": "epoch", "eval_steps": 1, "save_steps": 1, "save_total_limit": limit}
    interval = max(1, int(round(max(1, steps_per_epoch) * float(eval_every_epochs))))
    return {"strategy": "steps", "eval_steps": interval, "save_steps": interval, "save_total_limit": limit}


def _load_baseline_metrics(metrics_json_path: str, select_metric: str) -> Dict[str, Any]:
    """Extract zero-shot validation baseline metrics from a baseline_eval.py metrics.json file."""
    p = Path(metrics_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"--baseline-metrics-json not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    val_raw = (((data.get("splits") or {}).get("validation") or {}).get("raw")) or {}
    if not val_raw:
        raise ValueError(f"No splits.validation.raw metrics found in {p}")
    metric_col = SELECT_METRICS.get(select_metric, "wer_lexical_pct")
    return {
        "source": str(p),
        "model_id": data.get("model_id"),
        "adapter": data.get("adapter"),
        "wer_lexical": val_raw.get("wer_lexical_pct"),
        "wer_strict": val_raw.get("wer_strict_pct"),
        "cer": val_raw.get("cer_lexical_pct"),
        "medical_acc": val_raw.get("medical_term_acc_pct"),
        "numbers_acc": val_raw.get("numbers_acc_pct"),
        "selected_metric_name": select_metric,
        "selected_metric_value": val_raw.get(metric_col),
    }


def analyze_training_history(
    log_history: List[dict],
    *,
    select_metric: str = "wer_lexical",
    baseline_wer: Optional[float] = None,
) -> Dict[str, Any]:
    """Analyze eval steps vs. most recent train loss, flag overfitting, and compare to zero-shot baseline."""
    eval_key = "eval_loss" if select_metric == "eval_loss" else f"eval_{select_metric}"
    last_train_loss: Optional[float] = None
    rows: List[dict] = []
    best_val: Optional[float] = None
    best_epoch: Optional[float] = None
    prev_tr_loss: Optional[float] = None
    overfit_detected = False

    for item in log_history:
        if "loss" in item and "eval_loss" not in item:
            lv = float(item["loss"])
            if math.isfinite(lv):
                last_train_loss = round(lv, 4)
            continue
        if "eval_loss" not in item or "epoch" not in item:
            continue

        ep = round(float(item["epoch"]), 2)
        rec: dict = {"epoch": ep, "train_loss": last_train_loss}
        if "step" in item:
            rec["step"] = int(item["step"])
        for k in (
            "eval_loss", "eval_wer_strict", "eval_wer_lexical", "eval_cer",
            "eval_medical_acc", "eval_name_exact", "eval_name_cer", "eval_date_value",
        ):
            if k in item:
                v = float(item[k])
                rec[k] = None if not math.isfinite(v) else round(v, 3)

        cur_metric = rec.get(eval_key)
        if last_train_loss is not None and rec.get("eval_loss") is not None:
            rec["loss_gap"] = round(float(rec["eval_loss"]) - float(last_train_loss), 4)
        status = "UNKNOWN"
        if cur_metric is not None and math.isfinite(cur_metric):
            if best_val is None or cur_metric < best_val:
                best_val = cur_metric
                best_epoch = ep
                status = "BEST"
            elif (
                prev_tr_loss is not None
                and last_train_loss is not None
                and last_train_loss < prev_tr_loss
                and cur_metric > best_val
            ):
                status = "OVERFITTING"
                overfit_detected = True
            else:
                status = "STALLED"
        rec["status"] = status
        if last_train_loss is not None:
            prev_tr_loss = last_train_loss
        rows.append(rec)

    overfit_detected = (
        best_epoch is not None
        and any(r["status"] == "OVERFITTING" and r["epoch"] > best_epoch for r in rows)
    )

    delta_vs_baseline: Optional[float] = None
    ceiling_note: Optional[str] = None
    if baseline_wer is not None and best_val is not None and select_metric != "eval_loss":
        delta_vs_baseline = round(best_val - float(baseline_wer), 2)
        if delta_vs_baseline <= -5.0:
            ceiling_note = f"Strong gain vs zero-shot baseline ({baseline_wer:.2f}% -> {best_val:.2f}%, {delta_vs_baseline:+.2f} pts)."
        elif delta_vs_baseline < -1.0:
            ceiling_note = f"Moderate gain vs zero-shot baseline ({baseline_wer:.2f}% -> {best_val:.2f}%, {delta_vs_baseline:+.2f} pts)."
        else:
            ceiling_note = f"Near baseline/ceiling ({baseline_wer:.2f}% -> {best_val:.2f}%, {delta_vs_baseline:+.2f} pts); check label quality."

    if rows:
        print(f"\nEvaluation generalization check (select_metric={select_metric}):")
        for r in rows:
            print(
                f"  ep={r['epoch']:>4.2f} [{r['status']:11s}] | tr_loss={r.get('train_loss')} | "
                f"val_loss={r.get('eval_loss')} | wer_lex={r.get('eval_wer_lexical')} | "
                f"wer_strict={r.get('eval_wer_strict')} | cer={r.get('eval_cer')} | "
                f"med_acc={r.get('eval_medical_acc')} | date_val={r.get('eval_date_value')}"
            )
        if best_epoch is not None and best_val is not None:
            print(f"  -> Best checkpoint at ep={best_epoch:.2f} ({select_metric}={best_val:.3f}) | overfit_detected={overfit_detected}")
        if ceiling_note:
            print(f"  -> {ceiling_note}")

    gaps = [float(r["loss_gap"]) for r in rows if r.get("loss_gap") is not None]
    peak_loss_gap = round(max(gaps), 4) if gaps else None

    return {
        "epochs": rows,
        "select_metric": select_metric,
        "best_epoch": best_epoch,
        "best_metric": best_val,
        "overfit_detected": overfit_detected,
        "peak_loss_gap": peak_loss_gap,
        "baseline_wer": float(baseline_wer) if baseline_wer is not None else None,
        "delta_vs_baseline": delta_vs_baseline,
        "ceiling_note": ceiling_note,
    }


class StrictOverfitMonitor:
    """Stateful dual-gate overfitting detector used inside training callbacks (pure Python, torch-free)."""

    def __init__(
        self,
        *,
        val_loss_rise_patience: int = 2,
        max_loss_gap: float = 0.35,
        gap_patience: int = 2,
        min_epoch: float = 2.0,
    ) -> None:
        self.val_loss_rise_patience = max(0, int(val_loss_rise_patience))
        self.max_loss_gap = float(max_loss_gap)
        self.gap_patience = max(1, int(gap_patience))
        self.min_epoch = float(min_epoch)
        self.last_train_loss: Optional[float] = None
        self.prev_train_loss_at_eval: Optional[float] = None
        self.prev_val_loss: Optional[float] = None
        self.rise_streak: int = 0
        self.gap_streak: int = 0
        self.peak_loss_gap: Optional[float] = None
        self.stop_reason: Optional[str] = None

    def record_train_loss(self, loss_val: float) -> None:
        lv = float(loss_val)
        if math.isfinite(lv):
            self.last_train_loss = lv

    def check_eval(self, *, epoch: float, eval_loss: float) -> Optional[str]:
        vl = float(eval_loss)
        if not math.isfinite(vl):
            return None
        tl = self.last_train_loss
        gap = (vl - tl) if tl is not None else None
        if gap is not None:
            if self.peak_loss_gap is None or gap > self.peak_loss_gap:
                self.peak_loss_gap = round(gap, 4)

        if epoch >= self.min_epoch:
            if (
                self.val_loss_rise_patience > 0
                and self.prev_val_loss is not None
                and self.prev_train_loss_at_eval is not None
                and tl is not None
                and vl > self.prev_val_loss
                and tl < self.prev_train_loss_at_eval
            ):
                self.rise_streak += 1
            else:
                self.rise_streak = 0

            if self.max_loss_gap > 0 and gap is not None and gap > self.max_loss_gap:
                self.gap_streak += 1
            else:
                self.gap_streak = 0

            if self.val_loss_rise_patience > 0 and self.rise_streak >= self.val_loss_rise_patience:
                self.stop_reason = (
                    f"val_loss_rising_{self.rise_streak}_evals_while_train_loss_falls"
                    f"_ep={epoch:.2f}"
                )
            elif self.max_loss_gap > 0 and self.gap_streak >= self.gap_patience:
                self.stop_reason = (
                    f"loss_gap_exceeded_{self.max_loss_gap:.2f}_for_{self.gap_streak}_evals"
                    f"_gap={gap:.3f}_ep={epoch:.2f}"
                )

        self.prev_val_loss = vl
        if tl is not None:
            self.prev_train_loss_at_eval = tl
        return self.stop_reason


def summarize_overfit_history(
    log_history: List[dict],
    *,
    select_metric: str = "wer_lexical",
    baseline_wer: Optional[float] = None,
) -> List[dict]:
    """Backward-compatible wrapper returning per-eval summary rows with overfitting status."""
    return analyze_training_history(
        log_history,
        select_metric=select_metric,
        baseline_wer=baseline_wer,
    )["epochs"]


def select_doctor(df: pd.DataFrame, doctor_id: str, split: str) -> pd.DataFrame:
    col = _audio_col(df)
    if "doctor_id" in df.columns:
        out = df[df["doctor_id"].astype(str) == doctor_id]
    else:
        out = df[df[col].map(doctor_of) == doctor_id]
    if out.empty:
        raise ValueError(f"[{split}] no clips found for {doctor_id}")
    return out.reset_index(drop=True)


def filter_with_qc(
    df: pd.DataFrame,
    qc_csv: Optional[Path | str],
    split: str,
    min_rms_dbfs: float = -45.0,
    min_speech_ratio: float = 0.15,
    min_dur: float = 0.5,
    max_dur: float = 30.0,
) -> pd.DataFrame:
    """Drop ONLY hard-rejected or near-silent/invalid clips.
    Never drops soft-flagged clinical edge cases or needs_text_fix=True (already cleaned)."""
    qc_path = Path(qc_csv) if qc_csv else None
    if not qc_path or not qc_path.exists():
        return df
    qc = pd.read_csv(qc_path, dtype=str, keep_default_na=False)
    if "stem" not in qc.columns:
        raise ValueError(f"{qc_csv} has no 'stem' column")
    qc = qc.drop_duplicates("stem")

    col = _audio_col(df)
    d = df.copy()
    d["stem"] = d[col].map(lambda p: Path(str(p)).stem)
    qc_cols = [c for c in ("stem", "rejected", "rms_dbfs", "speech_ratio") if c in qc.columns]
    m = d[["stem"]].merge(qc[qc_cols], on="stem", how="left")

    rej = m["rejected"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"}) if "rejected" in m else pd.Series(False, index=m.index)
    rms = pd.to_numeric(m["rms_dbfs"], errors="coerce") if "rms_dbfs" in m else pd.Series(np.nan, index=m.index)
    sr = pd.to_numeric(m["speech_ratio"], errors="coerce") if "speech_ratio" in m else pd.Series(np.nan, index=m.index)
    dur = pd.to_numeric(df["duration"], errors="coerce") if "duration" in df.columns else pd.Series(np.nan, index=df.index)

    drop = (
        rej.to_numpy()
        | (rms < min_rms_dbfs).fillna(False).to_numpy()
        | (sr < min_speech_ratio).fillna(False).to_numpy()
        | (dur < min_dur).fillna(False).to_numpy()
        | (dur > max_dur).fillna(False).to_numpy()
    )
    kept = df.loc[~drop].reset_index(drop=True)
    print(f"[{split}] QC filter: kept {len(kept)}/{len(df)} clips (hard-rejected={int(rej.sum())})")
    return kept


def warn_if_all_caps(texts: List[str], split: str) -> int:
    n = sum(1 for t in texts if sum(c.isalpha() for c in t) >= 10 and t == t.upper())
    if n:
        print(f"WARNING [{split}]: {n} clip(s) are ALL CAPS in {split} labels.")
    return n


def prepare_rows(
    df: pd.DataFrame,
    split_root: Path,
    tokenizer,
    split: str,
    max_label_tokens: int = 448,
    max_drop_frac: float = 0.02,
) -> List[dict]:
    """Load 16 kHz audio and tokenize raw formatted labels without Whisper EnglishTextNormalizer."""
    col = _audio_col(df)
    records, dropped = [], []
    for _, row in df.iterrows():
        rel = str(row[col])
        text = clean_ws("" if pd.isna(row["transcription"]) else str(row["transcription"]))
        if not text:
            dropped.append((rel, "empty transcription"))
            continue
        try:
            audio = load_audio_16k(split_root / rel)
        except Exception as exc:
            dropped.append((rel, f"{type(exc).__name__}: {exc}"))
            continue
        labels = list(tokenizer(text).input_ids)
        if len(labels) > max_label_tokens:
            dropped.append((rel, f"label has {len(labels)} > {max_label_tokens} tokens"))
            continue
        records.append({"audio": audio, "labels": labels, "text": text, "audio_file": rel})

    if dropped:
        print(f"[{split}] dropped {len(dropped)}/{len(df)} rows, e.g. {dropped[:3]}")
    if len(dropped) > max_drop_frac * max(len(df), 1):
        raise RuntimeError(f"[{split}] {len(dropped)}/{len(df)} rows unusable (limit {max_drop_frac:.0%})")
    warn_if_all_caps([r["text"] for r in records], split)
    return records


class ClipDataset(_DatasetBase):
    """Stores raw 16 kHz waveforms + token IDs; computes log-Mel spectrograms on the fly in collator."""
    def __init__(self, records: List[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.records[i]
        return {"audio": r["audio"], "labels": r["labels"]}


@dataclass
class SpeechSeq2SeqCollator:
    processor: Any
    decoder_start_token_id: int
    expected_mel_bins: int = 128
    max_target_positions: int = 448
    input_dtype: Optional[Any] = None
    pad_token_id: Optional[int] = None
    include_decoder_input_ids: bool = False

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = self.processor.feature_extractor(
            [f["audio"] for f in features], sampling_rate=16000, return_tensors="pt"
        )
        if batch["input_features"].shape[1] != self.expected_mel_bins:
            raise ValueError(
                f"Expected {self.expected_mel_bins} Mel bins, got {batch['input_features'].shape[1]}"
            )
        if self.input_dtype is not None:
            batch["input_features"] = batch["input_features"].to(dtype=self.input_dtype)
        lab = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
        if labels.shape[1] > 0 and (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        if labels.shape[1] > self.max_target_positions:
            raise ValueError(
                f"Collated labels length {labels.shape[1]} exceeds max_target_positions={self.max_target_positions}"
            )
        batch["labels"] = labels
        if self.include_decoder_input_ids and labels.shape[1] > 0:
            import torch
            pad_id = self.pad_token_id if self.pad_token_id is not None else self.processor.tokenizer.pad_token_id
            dec_ids = torch.empty_like(labels)
            dec_ids[:, 1:] = labels[:, :-1]
            dec_ids[:, 0] = self.decoder_start_token_id
            dec_ids = dec_ids.masked_fill(dec_ids == -100, int(pad_id))
            batch["decoder_input_ids"] = dec_ids
        return batch


def make_compute_metrics(tokenizer, names=None, abbrev=None, keywords=None):
    """Score RAW predictions during validation (masks -100 on both preds and labels)."""
    def compute_metrics(pred) -> Dict[str, float]:
        pred_ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        pad = tokenizer.pad_token_id
        pred_ids = np.where(np.asarray(pred_ids) != -100, pred_ids, pad)
        label_ids = np.where(np.asarray(pred.label_ids) != -100, pred.label_ids, pad)
        preds = [p.strip() for p in tokenizer.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        m = evaluate(refs, preds, names=names, abbrev=abbrev, keywords=keywords, postprocess=False)
        return {k: (float("nan") if m[v] is None else float(m[v])) for k, v in LOGGED_METRICS.items()}
    return compute_metrics


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Per-doctor LoRA fine-tuning of Whisper.")
    ap.add_argument("--doctor", default="DC-22248", help="Doctor ID (or GENERAL for pooled multi-doctor)")
    ap.add_argument("--doctors", nargs="+", default=None, help="Optional list of doctor IDs to pool into one model")
    ap.add_argument("--balance-doctors", action="store_true", help="Upsample smaller doctors to balance multi-doctor training")
    ap.add_argument("--batch", default="nov_2026", help="Batch folder under dataset/<doctor>/")
    ap.add_argument("--batches", nargs="+", default=None, help="Optional per-doctor batch folders matching --doctors")
    ap.add_argument("--dataset-root", default="dataset", help="Dataset root directory")
    ap.add_argument("--qc-csv", default=None, help="Optional qc_metrics.csv (only used if explicitly passed)")
    ap.add_argument("--model-id", default="openai/whisper-large-v3-turbo", help="Base Whisper checkpoint")
    ap.add_argument("--adapter-out-dir", default=None, help="Default: models/adapters/<doctor>")
    ap.add_argument("--merged-out-dir", default=None, help="Default: models/merged/<doctor>")
    ap.add_argument("--checkpoints-dir", default=None, help="Default: checkpoints/<doctor>")
    ap.add_argument("--init-adapter", default=None, help="Optional warm-start LoRA/DoRA adapter")
    ap.add_argument("--language", default="en", help="Locked Whisper ISO language code (default: en)")
    ap.add_argument("--allow-multilingual", action="store_true", help="Disable US-English non-ASCII token suppression")
    ap.add_argument("--epochs", type=int, default=4, help="Max training epochs (default: 4 to curb overfit)")
    ap.add_argument("--batch-size", type=int, default=4, help="Per-device batch size (4 safe on 16GB T4)")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (eff batch=16)")
    ap.add_argument("--lr", type=float, default=1.5e-4, help="Peak learning rate (default: 1.5e-4)")
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.02, help="AdamW L2 weight decay (default: 0.02)")
    ap.add_argument("--label-smoothing", type=float, default=0.05, help="Label smoothing factor")
    ap.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm")
    ap.add_argument("--lora-r", type=int, default=16, help="LoRA/DoRA rank (default: 16)")
    ap.add_argument("--lora-alpha", type=int, default=32, help="LoRA/DoRA alpha (default: 32)")
    ap.add_argument("--lora-dropout", type=float, default=0.1, help="LoRA/DoRA dropout (default: 0.1)")
    ap.add_argument("--use-dora", action="store_true", help="Use Weight-Decomposed Low-Rank Adaptation (DoRA)")
    ap.add_argument(
        "--target-modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "out_proj"],
        help="LoRA target modules (attention-only default protects rare name/number priors)",
    )
    ap.add_argument(
        "--select-metric",
        choices=list(SELECT_METRICS),
        default="wer_lexical",
        help="Validation metric for best checkpoint & early stopping (default: wer_lexical)",
    )
    ap.add_argument(
        "--eval-every-epochs",
        type=float,
        default=0.5,
        help="Evaluate & checkpoint every N epochs (e.g., 0.5 or 1.0; default: 0.5)",
    )
    ap.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience in evaluation steps (0=off; default: 3 = 1.5 epochs at 0.5 eval)",
    )
    ap.add_argument(
        "--early-stopping-threshold",
        type=float,
        default=0.0,
        help="Minimum improvement in --select-metric required to reset early stopping patience",
    )
    ap.add_argument(
        "--val-loss-rise-patience",
        type=int,
        default=2,
        help="Stop early if eval_loss rises N consecutive evals while train_loss falls after ep>=2.0 (0=off; default: 2)",
    )
    ap.add_argument(
        "--max-loss-gap",
        type=float,
        default=0.35,
        help="Stop early if (eval_loss - train_loss) exceeds cap for 2 consecutive evals after ep>=2.0 (0=off; default: 0.35)",
    )
    ap.add_argument(
        "--baseline-metrics-json",
        default=None,
        help="Optional baseline_eval.py metrics.json path to compare validation WER against zero-shot",
    )
    ap.add_argument(
        "--eval-baseline-first",
        action="store_true",
        help="Measure zero-shot base model WER on validation split before training starts",
    )
    ap.add_argument("--generation-max-length", type=int, default=384, help="Max validation decode tokens")
    ap.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 avoids duplicating in-memory audio across forks)")
    ap.add_argument("--no-spec-augment", action="store_true", help="Disable Whisper SpecAugment during training")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--merge", action="store_true", help="Also export merged weights to models/merged/<doctor>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--names", default=None)
    ap.add_argument("--abbrev", default=None)
    ap.add_argument("--keywords", default=None)
    ap.add_argument("--dry-run", action="store_true", help="1-step smoke test on 4 clips")
    args = ap.parse_args(argv)

    doctor_list = args.doctors if args.doctors else [args.doctor]
    batch_list = args.batches if args.batches else [args.batch] * len(doctor_list)
    if len(batch_list) != len(doctor_list):
        raise ValueError("--batches length must match --doctors length")

    qc_csv = Path(args.qc_csv) if args.qc_csv else None

    adapter_out = Path(args.adapter_out_dir or f"models/adapters/{args.doctor}")
    merged_out = Path(args.merged_out_dir or f"models/merged/{args.doctor}")
    ckpt_dir = Path(args.checkpoints_dir or f"checkpoints/{args.doctor}")

    if args.names:
        with open(args.names, encoding="utf-8") as fh:
            names = [x.strip() for x in fh if x.strip()]
    else:
        names = None
    if args.abbrev:
        with open(args.abbrev, encoding="utf-8") as fh:
            abbrev = json.load(fh)
    else:
        abbrev = None
    keywords = load_keywords(args.keywords) if args.keywords else None

    tr_frames, va_frames, te_frames = [], [], []
    for doc_id, b_id in zip(doctor_list, batch_list):
        b_root = Path(args.dataset_root) / doc_id / b_id
        d_tr = select_doctor(pd.read_csv(b_root / "train" / "metadata.csv", dtype=str, keep_default_na=False), doc_id, "train")
        d_va = select_doctor(pd.read_csv(b_root / "validation" / "metadata.csv", dtype=str, keep_default_na=False), doc_id, "validation")
        d_te = (
            select_doctor(pd.read_csv(b_root / "test" / "metadata.csv", dtype=str, keep_default_na=False), doc_id, "test")
            if (b_root / "test" / "metadata.csv").is_file()
            else None
        )
        assert_split_isolation(d_tr, d_va, d_te)
        d_tr["_split_root"] = str(b_root / "train")
        d_va["_split_root"] = str(b_root / "validation")
        tr_frames.append(d_tr)
        va_frames.append(d_va)
        if d_te is not None:
            te_frames.append(d_te)

    if args.balance_doctors and len(tr_frames) > 1:
        max_n = max(len(f) for f in tr_frames)
        balanced = []
        for f in tr_frames:
            if len(f) < max_n:
                extra = f.sample(n=max_n - len(f), replace=True, random_state=args.seed)
                balanced.append(pd.concat([f, extra], ignore_index=True))
            else:
                balanced.append(f)
        tr_frames = balanced

    train_df = pd.concat(tr_frames, ignore_index=True)
    val_df = pd.concat(va_frames, ignore_index=True)
    test_df = pd.concat(te_frames, ignore_index=True) if te_frames else None
    assert_split_isolation(train_df, val_df, test_df)
    clinic_style = detect_clinic_style(train_df)

    train_df = filter_with_qc(train_df, qc_csv, "train")
    if args.dry_run:
        print("[DRY RUN] 4 clips per split, 1 step")
        train_df, val_df = train_df.head(4), val_df.head(4)

    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Launch on EC2 GPU (e.g. g4dn.xlarge) or use --help for syntax.")

    english_only = args.model_id.endswith(".en") or "distil" in args.model_id.lower()
    lang_kwargs = {} if english_only else {"language": args.language, "task": "transcribe"}
    processor = WhisperProcessor.from_pretrained(args.model_id, **lang_kwargs)

    use_bf16 = torch.cuda.is_bf16_supported()
    use_fp16 = not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    base = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)
    expected_mel_bins = int(getattr(base.config, "num_mel_bins", 128))
    max_target_positions = int(getattr(base.config, "max_target_positions", 448))
    if processor.feature_extractor.feature_size != expected_mel_bins:
        raise ValueError(
            f"Mel bin mismatch: feature_extractor={processor.feature_extractor.feature_size} != model={expected_mel_bins}"
        )

    en_suppress = [] if args.allow_multilingual else build_us_english_suppress_tokens(processor.tokenizer)
    base.config.use_cache = False
    base.config.forced_decoder_ids = None
    base.generation_config.forced_decoder_ids = None
    base.generation_config.suppress_tokens = en_suppress
    base.generation_config.max_new_tokens = args.generation_max_length
    base.generation_config.no_repeat_ngram_size = 5
    if en_suppress:
        print(f"US-English token guard active: suppressing {len(en_suppress)} non-ASCII/foreign tokens")
    if not english_only:
        base.generation_config.language = args.language
        base.generation_config.task = "transcribe"

    if not args.no_spec_augment and hasattr(base.config, "apply_spec_augment"):
        base.config.apply_spec_augment = True
        base.config.mask_time_prob = 0.05
        base.config.mask_time_length = 10
        base.config.mask_feature_prob = 0.04
        base.config.mask_feature_length = 10
        print("SpecAugment enabled on encoder during training (time=0.05, freq=0.04)")

    grad_ckpt = not args.no_grad_ckpt
    if grad_ckpt:
        try:
            base.model.encoder.conv1.register_forward_hook(lambda mod, inp, out: out.requires_grad_(True))
        except AttributeError:
            pass

    if args.init_adapter:
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    else:
        lora_kw = dict(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=args.target_modules,
        )
        if args.use_dora:
            lora_kw["use_dora"] = True
        model = get_peft_model(base, LoraConfig(**lora_kw))
    # Critical for Tesla T4 FP16 mixed precision: trainable LoRA params must stay FP32 for GradScaler
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_records: List[dict] = []
    for sp_root, grp in train_df.groupby("_split_root", sort=False):
        train_records.extend(prepare_rows(grp.reset_index(drop=True), Path(sp_root), processor.tokenizer, "train", max_target_positions))
    val_records: List[dict] = []
    for sp_root, grp in val_df.groupby("_split_root", sort=False):
        val_records.extend(prepare_rows(grp.reset_index(drop=True), Path(sp_root), processor.tokenizer, "validation", max_target_positions))
    train_ds = ClipDataset(train_records)
    val_ds = ClipDataset(val_records)
    print(f"train clips: {len(train_ds)} | val clips: {len(val_ds)} | mel_bins: {expected_mel_bins}")
    if len(train_ds) < 1000 and args.lora_dropout < 0.15:
        print(
            f"OVERFIT TIP: small train set ({len(train_ds)} clips < 1000); "
            "consider --lora-dropout 0.15 --weight-decay 0.02 for stronger regularization."
        )

    collator = SpeechSeq2SeqCollator(
        processor=processor,
        decoder_start_token_id=base.config.decoder_start_token_id,
        expected_mel_bins=expected_mel_bins,
        max_target_positions=max_target_positions,
        input_dtype=dtype,
        pad_token_id=base.config.pad_token_id,
        include_decoder_input_ids=(args.label_smoothing > 0),
    )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)))
    sched = _resolve_eval_schedule(steps_per_epoch, args.eval_every_epochs, args.dry_run, args.patience)
    strategy = sched["strategy"]
    warmup_steps = 1 if args.dry_run else max(1, int(steps_per_epoch * args.epochs * args.warmup_ratio))

    kw = dict(
        output_dir=str(ckpt_dir),
        per_device_train_batch_size=1 if args.dry_run else args.batch_size,
        per_device_eval_batch_size=1 if args.dry_run else args.batch_size,
        gradient_accumulation_steps=1 if args.dry_run else args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        num_train_epochs=1 if args.dry_run else args.epochs,
        max_steps=1 if args.dry_run else -1,
        lr_scheduler_type="cosine",
        bf16=use_bf16,
        fp16=use_fp16,
        seed=args.seed,
        save_strategy=strategy,
        save_steps=sched["save_steps"],
        save_total_limit=sched["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model=args.select_metric,
        greater_is_better=False,
        predict_with_generate=True,
        generation_config=base.generation_config,
        logging_steps=1 if args.dry_run else 10,
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0 if args.dry_run else max(0, int(args.num_workers)),
        gradient_checkpointing=grad_ckpt,
    )
    targs_sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "label_smoothing_factor" in targs_sig and args.label_smoothing > 0:
        kw["label_smoothing_factor"] = args.label_smoothing
    if "eval_strategy" in targs_sig:
        kw["eval_strategy"] = strategy
    else:
        kw["evaluation_strategy"] = strategy
    if "gradient_checkpointing_kwargs" in targs_sig and grad_ckpt:
        kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    kw["eval_steps"] = sched["eval_steps"]
    targs = Seq2SeqTrainingArguments(**kw)

    trainer_kw = dict(
        args=targs,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor.tokenizer, names, abbrev, keywords),
        callbacks=[],
    )
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        trainer_kw["processing_class"] = processor.feature_extractor
    else:
        trainer_kw["tokenizer"] = processor.feature_extractor
    trainer = Seq2SeqTrainer(**trainer_kw)

    baseline_zero_shot: Optional[Dict[str, Any]] = None
    if args.baseline_metrics_json:
        baseline_zero_shot = _load_baseline_metrics(args.baseline_metrics_json, args.select_metric)
        print(
            f"Loaded zero-shot baseline ({baseline_zero_shot['model_id']}): "
            f"wer_lex={baseline_zero_shot['wer_lexical']} | wer_strict={baseline_zero_shot['wer_strict']} | "
            f"cer={baseline_zero_shot['cer']}"
        )
    elif args.eval_baseline_first and not args.dry_run and not args.init_adapter:
        prev_spec_aug = getattr(base.config, "apply_spec_augment", False)
        if hasattr(base.config, "apply_spec_augment"):
            base.config.apply_spec_augment = False
        try:
            with model.disable_adapter():
                b_metrics = trainer.evaluate()
        finally:
            if hasattr(base.config, "apply_spec_augment"):
                base.config.apply_spec_augment = prev_spec_aug
            # Keep pre-train baseline pass completely isolated from training history & best-checkpoint state
            trainer.state.log_history.clear()
            trainer.state.best_metric = None
            trainer.state.best_model_checkpoint = None
        baseline_zero_shot = {
            "source": "pre_train_disable_adapter",
            "model_id": args.model_id,
            "adapter": None,
            "wer_lexical": b_metrics.get("eval_wer_lexical"),
            "wer_strict": b_metrics.get("eval_wer_strict"),
            "cer": b_metrics.get("eval_cer"),
            "medical_acc": b_metrics.get("eval_medical_acc"),
            "numbers_acc": b_metrics.get("eval_numbers_acc"),
            "selected_metric_name": args.select_metric,
            "selected_metric_value": b_metrics.get(f"eval_{args.select_metric}"),
        }
        print(
            f"Zero-shot validation baseline ({args.model_id}): "
            f"wer_lex={baseline_zero_shot['wer_lexical']} | wer_strict={baseline_zero_shot['wer_strict']} | "
            f"cer={baseline_zero_shot['cer']}"
        )

    # Register EarlyStoppingCallback + StrictOverfitStoppingCallback strictly AFTER any pre-train baseline evaluation
    overfit_monitor = StrictOverfitMonitor(
        val_loss_rise_patience=args.val_loss_rise_patience,
        max_loss_gap=args.max_loss_gap,
    )
    if args.patience and not args.dry_run:
        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=args.patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        )
    if (args.val_loss_rise_patience > 0 or args.max_loss_gap > 0) and not args.dry_run:
        from transformers import TrainerCallback

        class _StrictOverfitStoppingCallback(TrainerCallback):
            def on_log(self, _args, state, control, logs=None, **_kw):
                if logs and "loss" in logs and "eval_loss" not in logs:
                    overfit_monitor.record_train_loss(logs["loss"])

            def on_evaluate(self, _args, state, control, metrics=None, **_kw):
                if not metrics or "eval_loss" not in metrics:
                    return
                reason = overfit_monitor.check_eval(
                    epoch=float(state.epoch or 0.0),
                    eval_loss=float(metrics["eval_loss"]),
                )
                if reason:
                    print(f"[STRICT_OVERFIT_STOP] {reason} -> halting and restoring lowest-val-WER checkpoint.")
                    control.should_training_stop = True

        trainer.add_callback(_StrictOverfitStoppingCallback())

    print(
        f"Eval schedule: strategy={strategy} | every={args.eval_every_epochs} ep "
        f"(eval_steps={sched['eval_steps']}, save_steps={sched['save_steps']}, "
        f"patience={args.patience}, threshold={args.early_stopping_threshold}, metric={args.select_metric}, "
        f"val_loss_rise_patience={args.val_loss_rise_patience}, max_loss_gap={args.max_loss_gap}, wd={args.weight_decay})"
    )
    trainer.train()
    # Snapshot training eval history BEFORE re-evaluating the restored best checkpoint
    pre_final_logs = list(trainer.state.log_history)
    if hasattr(base.config, "apply_spec_augment"):
        base.config.apply_spec_augment = False
    final_val = trainer.evaluate()
    baseline_val = baseline_zero_shot.get("selected_metric_value") if baseline_zero_shot else None
    history_analysis = analyze_training_history(
        pre_final_logs,
        select_metric=args.select_metric,
        baseline_wer=baseline_val,
    )
    epoch_summary = history_analysis["epochs"]

    meta_payload = {
        "doctor_id": args.doctor,
        "doctors": doctor_list,
        "batch": args.batch,
        "base_model": args.model_id,
        "mel_bins": expected_mel_bins,
        "use_dora": bool(args.use_dora),
        "us_english_suppress_count": len(en_suppress),
        **clinic_style,
    }
    adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out))
    processor.save_pretrained(str(adapter_out))
    (adapter_out / "scribinai_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    size_mb = sum(f.stat().st_size for f in adapter_out.glob("adapter_model*")) / 2**20

    info = {
        "doctor_id": args.doctor,
        "batch": args.batch,
        "base_model": args.model_id,
        "init_adapter": args.init_adapter,
        "clinic_style": clinic_style,
        "args": vars(args),
        "train_clips": len(train_ds),
        "val_clips": len(val_ds),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "best_epoch": history_analysis["best_epoch"],
        "overfit_detected": history_analysis["overfit_detected"],
        "peak_loss_gap": overfit_monitor.peak_loss_gap if overfit_monitor.peak_loss_gap is not None else history_analysis["peak_loss_gap"],
        "stop_reason": overfit_monitor.stop_reason or "completed_or_wer_early_stop",
        "baseline_zero_shot": baseline_zero_shot,
        "delta_vs_baseline": history_analysis["delta_vs_baseline"],
        "ceiling_note": history_analysis["ceiling_note"],
        "val_metrics_best_checkpoint": final_val,
        "epoch_summary": epoch_summary,
        "adapter_size_mb": round(size_mb, 2),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "log_history": pre_final_logs,
    }
    with open(adapter_out / "training_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, default=str)
    print(f"\nSaved adapter ({size_mb:.1f} MB), scribinai_meta.json, and training_info.json to {adapter_out}")

    if args.merge:
        merged_out.mkdir(parents=True, exist_ok=True)
        merged_model = model.merge_and_unload()
        if hasattr(merged_model.config, "apply_spec_augment"):
            merged_model.config.apply_spec_augment = False
        merged_model.save_pretrained(str(merged_out))
        processor.save_pretrained(str(merged_out))
        prep_cfg = merged_out / "preprocessor_config.json"
        if not prep_cfg.is_file():
            prep_cfg.write_text(processor.feature_extractor.to_json_string(), encoding="utf-8")
        (merged_out / "scribinai_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        print(f"Saved merged model to {merged_out}")
        copy_candidates = [
            fn for fn in (
                "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                "processor_config.json", "generation_config.json", "scribinai_meta.json",
            )
            if (merged_out / fn).is_file()
        ]
        print(
            "\nNext, convert merged model -> CTranslate2 float16:\n"
            f"  ct2-transformers-converter --model {merged_out} --output_dir models/ct2/{args.doctor} "
            f"--quantization float16 --copy_files {' '.join(copy_candidates)}"
        )

    print("\nNext, evaluate on held-out test split with the EXACT same baseline_eval.py path:")
    print(
        f"  python baseline_eval.py --doctor {args.doctor} --batch {args.batch} --model-id {args.model_id} "
        f"--adapter {adapter_out} --splits validation test --final --batch-size {args.batch_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
