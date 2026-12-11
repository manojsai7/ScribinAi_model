"""
test_training_pipeline.py: Guardrail & integration tests for train_lora.py,
baseline_eval.py, compare_runs.py, and actual dataset/DC-22248/nov_2026 isolation.

Stubs transformers/peft/bitsandbytes only when testing pure-Python collator,
Mel-bin, token-limit, and leakage logic locally on a CPU machine.

Run:
    python -m unittest test_training_pipeline.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import torch

for mod_name in ("transformers", "peft", "bitsandbytes"):
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()

import compare_runs  # noqa: E402
import train_lora  # noqa: E402


class _FakeFeatureExtractor:
    def __init__(self, feature_size: int = 128):
        self.feature_size = feature_size

    def __call__(self, audio, sampling_rate=16000):
        # Return dummy mel spectrogram (feature_size, frames)
        return SimpleNamespace(input_features=[np.zeros((self.feature_size, 100), dtype=np.float32)])

    def pad(self, features, return_tensors="pt"):
        arr = np.stack([f["input_features"] for f in features], axis=0)
        return {"input_features": torch.tensor(arr)}


class _FakeTokenizer:
    def __init__(self, pad_id: int = 50257, max_len: int = 10):
        self.pad_id = pad_id
        self.max_len = max_len

    def __call__(self, text: str):
        # Always produce <= max_len tokens ending with eos 50257
        n = min(len(text.split()) + 2, self.max_len)
        return SimpleNamespace(input_ids=[50258, 50259] + list(range(100, 100 + max(0, n - 2))))

    def pad(self, label_features, return_tensors="pt"):
        max_l = max(len(f["input_ids"]) for f in label_features)
        ids = []
        masks = []
        for f in label_features:
            seq = list(f["input_ids"])
            pad_len = max_l - len(seq)
            ids.append(seq + [self.pad_id] * pad_len)
            masks.append([1] * len(seq) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _FakeProcessor:
    def __init__(self, feature_size: int = 128):
        self.feature_extractor = _FakeFeatureExtractor(feature_size=feature_size)
        self.tokenizer = _FakeTokenizer()


class TestTrainingSafeguards(unittest.TestCase):
    def test_collator_masks_only_padding_and_strips_bos(self):
        proc = _FakeProcessor(feature_size=128)
        collator = train_lora.DataCollatorSpeechSeq2Seq(
            processor=proc,
            decoder_start_token_id=50258,
            max_target_positions=448,
        )
        batch_in = [
            {"input_features": np.zeros((128, 100), dtype=np.float32), "labels": [50258, 10, 20, 50257]},
            {"input_features": np.zeros((128, 100), dtype=np.float32), "labels": [50258, 10, 50257]},
        ]
        out = collator(batch_in)
        self.assertEqual(list(out["input_features"].shape), [2, 128, 100])
        # Leading 50258 stripped -> length 3; second row padded token becomes -100 while EOS 50257 stays intact
        self.assertEqual(out["labels"][0].tolist(), [10, 20, 50257])
        self.assertEqual(out["labels"][1].tolist(), [10, 50257, -100])

    def test_collator_rejects_over_448_tokens(self):
        proc = _FakeProcessor(feature_size=128)
        collator = train_lora.DataCollatorSpeechSeq2Seq(
            processor=proc,
            decoder_start_token_id=50258,
            max_target_positions=448,
        )
        too_long = [50258] + list(range(450))
        with self.assertRaises(ValueError):
            collator([{"input_features": np.zeros((128, 10), dtype=np.float32), "labels": too_long}])

    def test_mel_bin_mismatch_fails_fast(self):
        proc_80 = _FakeProcessor(feature_size=80)
        with self.assertRaises(ValueError):
            train_lora.build_hf_split(
                split_dir="dataset/DC-22248/nov_2026/validation",
                processor=proc_80,
                expected_mel_bins=128,
                max_target_positions=448,
            )

    def test_real_dc22248_split_isolation_and_count(self):
        ds_dir = os.path.join("dataset", "DC-22248", "nov_2026")
        if not os.path.isdir(ds_dir):
            self.skipTest("Local dataset/DC-22248/nov_2026 not present")
        tr = os.path.join(ds_dir, "train")
        va = os.path.join(ds_dir, "validation")
        te = os.path.join(ds_dir, "test")
        train_lora.assert_split_isolation(tr, va, te)

        # Confirm all 597 clips (including soft-flagged QC items) are preserved
        counts = {s: len(pd.read_csv(os.path.join(ds_dir, s, "metadata.csv"))) for s in ("train", "validation", "test")}
        self.assertEqual(counts, {"train": 479, "validation": 59, "test": 59})

    def test_split_leakage_raises_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sp in ("train", "validation", "test"):
                os.makedirs(os.path.join(tmp, sp))
                pd.DataFrame([{"source_file": "same_patient.m4a" if sp != "test" else "other.m4a"}]).to_csv(
                    os.path.join(tmp, sp, "metadata.csv"), index=False
                )
            with self.assertRaises(RuntimeError):
                train_lora.assert_split_isolation(
                    os.path.join(tmp, "train"),
                    os.path.join(tmp, "validation"),
                    os.path.join(tmp, "test"),
                )

    def test_compare_runs_delta(self):
        base = {"norm_wer_pct": 18.0, "header_cer_pct": 20.0, "punct_f1_pct": 60.0}
        tuned = {"norm_wer_pct": 8.5, "header_cer_pct": 5.0, "punct_f1_pct": 92.0}
        rows = {r["metric"]: r for r in compare_runs.build_comparison(base, tuned)}
        self.assertEqual(rows["Normalized WER (%)"]["delta"], -9.5)
        self.assertEqual(rows["Patient Name CER (%)"]["delta"], -15.0)
        self.assertEqual(rows["Punctuation Compliance F1 (%)"]["delta"], 32.0)


if __name__ == "__main__":
    unittest.main()
