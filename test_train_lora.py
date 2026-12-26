"""Tests for train_lora.py, SpeechSeq2SeqCollator, compare_runs, and real dataset isolation."""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

import compare_runs
import train_lora as T


class FakeTok:
    pad_token_id = 0

    def __init__(self):
        self.vocab = {50258: "<|startoftranscript|>"}

    def __call__(self, text):
        return SimpleNamespace(input_ids=[self.vocab.setdefault(w, len(self.vocab) + 1) for w in text.split()])

    def pad(self, label_features, return_tensors="pt"):
        max_l = max(len(f["input_ids"]) for f in label_features)
        ids, masks = [], []
        for f in label_features:
            seq = list(f["input_ids"])
            pad_len = max_l - len(seq)
            ids.append(seq + [self.pad_token_id] * pad_len)
            masks.append([1] * len(seq) + [0] * pad_len)
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}

    def batch_decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items() if isinstance(k, str)}
        return [" ".join(inv[i] for i in row if i in inv) for row in ids]


class FakeFeat:
    def __init__(self, n_mels=128):
        self.feature_size = n_mels

    def __call__(self, arrays, sampling_rate=16000, return_tensors="pt"):
        arr = np.zeros((len(arrays), self.feature_size, 3000), dtype=np.float32)
        return {"input_features": torch.tensor(arr)}


class FakeProc:
    def __init__(self, n_mels=128):
        self.feature_extractor = FakeFeat(n_mels=n_mels)
        self.tokenizer = FakeTok()


def test_select_doctor_audiofolder_and_manifest():
    df = pd.DataFrame({
        "file_name": ["DC-22248___x.wav", "DC-22292___y.wav"],
        "doctor_id": ["DC-22248", "DC-22292"],
    })
    assert list(T.select_doctor(df, "DC-22292", "train")["file_name"]) == ["DC-22292___y.wav"]
    with pytest.raises(ValueError, match="no clips found"):
        T.select_doctor(df, "DC-99999", "train")


def test_qc_filter_keeps_already_cleaned_needs_text_fix_clips(tmp_path):
    stems = ["ok", "rejected", "textfix", "quiet", "nospeech", "short", "long", "noqc"]
    df = pd.DataFrame({
        "file_name": [f"{s}.wav" for s in stems],
        "duration": [10, 10, 10, 10, 10, 0.2, 31, 10],
        "transcription": ["t"] * 8,
    })
    qc = pd.DataFrame({
        "stem": stems[:-1],
        "rejected": ["False", "True", "False", "False", "False", "False", "False"],
        "needs_text_fix": [False, False, True, False, False, False, False],
        "rms_dbfs": [-25, -25, -25, -60, -25, -25, -25],
        "speech_ratio": [0.6, 0.6, 0.6, 0.6, 0.05, 0.6, 0.6],
    })
    qc = pd.concat([qc, qc.iloc[[0]]])
    path = tmp_path / "qc.csv"
    qc.to_csv(path, index=False)

    kept = T.filter_with_qc(df, path, "train")
    # 'textfix' MUST BE KEPT (cleanly fixed in metadata.csv), while rejected/quiet/nospeech/short/long drop
    assert list(kept["file_name"]) == ["ok.wav", "textfix.wav", "noqc.wav"]
    assert list(kept.columns) == list(df.columns)


def test_collator_masks_only_padding_strips_bos_and_checks_mels_and_448():
    proc = FakeProc(n_mels=128)
    coll = T.SpeechSeq2SeqCollator(proc, decoder_start_token_id=50258, expected_mel_bins=128, max_target_positions=448)
    out = coll([
        {"audio": np.zeros(1600, np.float32), "labels": [50258, 10, 20, 50257]},
        {"audio": np.zeros(1600, np.float32), "labels": [50258, 10, 50257]},
    ])
    assert list(out["input_features"].shape) == [2, 128, 3000]
    assert out["labels"][0].tolist() == [10, 20, 50257]
    assert out["labels"][1].tolist() == [10, 50257, -100]

    coll_bf16 = T.SpeechSeq2SeqCollator(proc, decoder_start_token_id=50258, expected_mel_bins=128, input_dtype=torch.bfloat16)
    out_bf16 = coll_bf16([{"audio": np.zeros(1600, np.float32), "labels": [50258, 10, 50257]}])
    assert out_bf16["input_features"].dtype == torch.bfloat16

    # Reject wrong Mel bins (e.g. 80 vs 128)
    coll_bad = T.SpeechSeq2SeqCollator(FakeProc(n_mels=80), decoder_start_token_id=50258, expected_mel_bins=128)
    with pytest.raises(ValueError, match="Mel bins"):
        coll_bad([{"audio": np.zeros(1600, np.float32), "labels": [50258, 10, 50257]}])

    # Reject > 448 label tokens
    with pytest.raises(ValueError, match="448"):
        coll([{"audio": np.zeros(1600, np.float32), "labels": [50258] + list(range(450))}])

    # When label_smoothing > 0 is enabled, collator must emit shifted decoder_input_ids
    coll_ls = T.SpeechSeq2SeqCollator(
        proc, decoder_start_token_id=50258, expected_mel_bins=128, pad_token_id=0, include_decoder_input_ids=True
    )
    out_ls = coll_ls([
        {"audio": np.zeros(1600, np.float32), "labels": [50258, 10, 20, 50257]},
        {"audio": np.zeros(1600, np.float32), "labels": [50258, 10, 50257]},
    ])
    assert out_ls["labels"].shape == out_ls["decoder_input_ids"].shape
    assert out_ls["decoder_input_ids"][0].tolist() == [50258, 10, 20]
    assert out_ls["decoder_input_ids"][1].tolist() == [50258, 10, 50257]


def _audio_root(tmp_path, n=3, sr=16000):
    root = tmp_path / "split"
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        sf.write(root / f"c{i}.wav", (0.01 * rng.standard_normal(sr)).astype("float32"), sr)
    return root


def test_prepare_rows_guards_nan_long_and_sample_rate(tmp_path):
    root = _audio_root(tmp_path, n=60)
    rows = [{"file_name": f"c{i}.wav", "transcription": f"clip {i} ok"} for i in range(60)]
    rows[5]["transcription"] = np.nan
    rows[6]["transcription"] = "word " * 500
    recs = T.prepare_rows(pd.DataFrame(rows), root, FakeTok(), "train", max_drop_frac=0.05)
    assert len(recs) == 58 and all("nan" not in r["text"] for r in recs)

    root8k = _audio_root(tmp_path / "sr8k", n=1, sr=8000)
    with pytest.raises(RuntimeError):
        T.prepare_rows(pd.DataFrame([{"file_name": "c0.wav", "transcription": "ok"}]), root8k, FakeTok(), "train")


def test_compute_metrics_masks_neg100_on_both_preds_and_labels():
    tok = FakeTok()
    ref = "Ann Lee 11/3/26 OV: Will follow up."
    ids = tok(ref).input_ids
    cm = T.make_compute_metrics(tok)
    pred_obj = SimpleNamespace(predictions=np.array([ids + [-100, -100]]), label_ids=np.array([ids + [-100, -100]]))
    out = cm(pred_obj)
    assert out["wer_strict"] == 0.0 and out["wer_lexical"] == 0.0
    assert out["name_exact"] == 100.0 and out["date_format"] == 100.0


def test_split_isolation_real_and_synthetic():
    tr = pd.DataFrame([{"source_file": "a.m4a"}])
    va = pd.DataFrame([{"source_file": "a.m4a"}])
    with pytest.raises(RuntimeError, match="Data leakage"):
        T.assert_split_isolation(tr, va)

    # Different source files sharing the same patient ID (including -2/-3 suffix names) must fail isolation
    tr_pid = pd.DataFrame([{"source_file": "DC-22089_SMITH-2_1001_2026-11-17T100000Z.m4a"}])
    te_pid = pd.DataFrame([{"source_file": "DC-22089_SMITH-2_1001_2026-11-20T110000Z.m4a"}])
    with pytest.raises(RuntimeError, match="Patient-ID data leakage"):
        T.assert_split_isolation(tr_pid, pd.DataFrame([{"source_file": "DC-22089_OTHER_2002_a.m4a"}]), te_pid)

    for doc, counts in (("DC-22248", (479, 59, 59)), ("DC-22089", (518, 63, 58)), ("DC-22380", (989, 127, 124))):
        ds_dir = os.path.join("dataset", doc, "nov_2026")
        if os.path.isdir(ds_dir):
            tr_df = pd.read_csv(os.path.join(ds_dir, "train", "metadata.csv"), dtype=str, keep_default_na=False)
            va_df = pd.read_csv(os.path.join(ds_dir, "validation", "metadata.csv"), dtype=str, keep_default_na=False)
            te_df = pd.read_csv(os.path.join(ds_dir, "test", "metadata.csv"), dtype=str, keep_default_na=False)
            if doc == "DC-22089":
                # Legacy nov_2026 split was built before -2 suffix regex fix (pid_234530 leaked train<->val; test is clean)
                with pytest.raises(RuntimeError, match="1 shared patient IDs"):
                    T.assert_split_isolation(tr_df, va_df, te_df)
            else:
                T.assert_split_isolation(tr_df, va_df, te_df)
            assert (len(tr_df), len(va_df), len(te_df)) == counts
            if doc == "DC-22248":
                qc_kept = T.filter_with_qc(tr_df, os.path.join("outputs", "qc", doc, "nov_2026", "qc_metrics.csv"), "train")
                assert len(qc_kept) == counts[0]


def test_detect_clinic_style_and_overfit_summary():
    df_4yr = pd.DataFrame({
        "transcription": [
            "FOLLOWUP NOTE Patient Name: Gladys Vidro Record #: 123 Date: 11/17/2026 Pain improved.",
            "FOLLOWUP NOTE Patient Name: Ann Lee Record #: 456 Date: 11/19/2026 Doing well.",
        ]
    })
    assert T.detect_clinic_style(df_4yr) == {"date_style": "preserve", "name_case": "title"}

    df_2yr = pd.DataFrame({
        "transcription": [
            "Linda Weiss 11/3/26 OV: Doing well.",
            "Bob Ray 11/5/26 OV: Good healing.",
        ]
    })
    assert T.detect_clinic_style(df_2yr) == {"date_style": "mdyy", "name_case": "title"}

    rows = T.summarize_overfit_history([
        {"epoch": 1.0, "loss": 0.9},
        {"epoch": 1.0, "eval_loss": 0.4, "eval_wer_strict": 14.2, "eval_name_cer": 4.0},
    ])
    assert len(rows) == 1 and rows[0]["train_loss"] == 0.9 and rows[0]["eval_loss"] == 0.4


def test_compare_runs_delta():
    base = {"wer_lexical_pct": 18.0, "name_cer_pct": 20.0, "punct_micro_f1_pct": 60.0}
    tuned = {"wer_lexical_pct": 8.5, "name_cer_pct": 5.0, "punct_micro_f1_pct": 92.0}
    rows = {r["metric"]: r for r in compare_runs.build_comparison(base, tuned)}
    assert rows["Lexical WER (%)"]["delta"] == -9.5
    assert rows["Patient Name CER (%)"]["delta"] == -15.0
    assert rows["Punctuation Micro-F1 (%)"]["delta"] == 32.0


def test_cli_help_needs_no_gpu():
    with pytest.raises(SystemExit) as e:
        T.main(["--help"])
    assert e.value.code == 0


def test_resolve_eval_schedule_fractional_and_defaults():
    assert T._resolve_eval_schedule(160, 0.5, dry_run=False, patience=3) == {
        "strategy": "steps",
        "eval_steps": 80,
        "save_steps": 80,
        "save_total_limit": 5,
    }
    assert T._resolve_eval_schedule(160, 1.0, dry_run=False, patience=2) == {
        "strategy": "epoch",
        "eval_steps": 1,
        "save_steps": 1,
        "save_total_limit": 4,
    }
    assert T._resolve_eval_schedule(160, 0.5, dry_run=True, patience=3) == {
        "strategy": "steps",
        "eval_steps": 1,
        "save_steps": 1,
        "save_total_limit": 3,
    }
    with pytest.raises(ValueError, match="> 0"):
        T._resolve_eval_schedule(160, 0.0, dry_run=False, patience=3)


def test_analyze_training_history_fractional_overfit_and_baseline(tmp_path):
    import json

    logs = [
        {"epoch": 0.45, "loss": 0.90, "step": 72},
        {"epoch": 0.50, "eval_loss": 0.55, "eval_wer_lexical": 30.0, "eval_wer_strict": 32.0, "eval_cer": 21.0, "eval_medical_acc": 58.0, "step": 80},
        {"epoch": 0.95, "loss": 0.65, "step": 152},
        {"epoch": 1.00, "eval_loss": 0.42, "eval_wer_lexical": 24.5, "eval_wer_strict": 26.2, "eval_cer": 18.0, "eval_medical_acc": 66.0, "step": 160},
        {"epoch": 1.45, "loss": 0.50, "step": 232},
        # Transient bump at 1.5 followed by a new best at 2.0 must NOT trigger final overfit_detected
        {"epoch": 1.50, "eval_loss": 0.44, "eval_wer_lexical": 25.0, "eval_wer_strict": 26.8, "eval_cer": 18.4, "eval_medical_acc": 65.0, "step": 240},
        {"epoch": 1.95, "loss": 0.40, "step": 312},
        {"epoch": 2.00, "eval_loss": 0.39, "eval_wer_lexical": 22.0, "eval_wer_strict": 23.8, "eval_cer": 16.5, "eval_medical_acc": 72.0, "step": 320},
        {"epoch": 2.45, "loss": 0.28, "step": 392},
        {"epoch": 2.50, "eval_loss": 0.46, "eval_wer_lexical": 23.4, "eval_wer_strict": 25.1, "eval_cer": 17.2, "eval_medical_acc": 70.0, "step": 400},
    ]
    res = T.analyze_training_history(logs, select_metric="wer_lexical", baseline_wer=45.0)
    assert len(res["epochs"]) == 5
    assert [r["epoch"] for r in res["epochs"]] == [0.5, 1.0, 1.5, 2.0, 2.5]
    assert res["best_epoch"] == 2.0
    assert res["best_metric"] == 22.0
    assert res["overfit_detected"] is True
    assert res["epochs"][-1]["status"] == "OVERFITTING"
    assert res["delta_vs_baseline"] == -23.0
    assert "Strong gain" in res["ceiling_note"]

    # Transient bump without post-best degradation must report overfit_detected=False
    res_no_overfit = T.analyze_training_history(logs[:-2], select_metric="wer_lexical", baseline_wer=23.0)
    assert res_no_overfit["best_epoch"] == 2.0
    assert res_no_overfit["overfit_detected"] is False
    assert "Near baseline" in res_no_overfit["ceiling_note"]

    # Verify _load_baseline_metrics parses baseline_eval.py schema cleanly
    mpath = tmp_path / "metrics.json"
    mpath.write_text(json.dumps({
        "model_id": "openai/whisper-large-v3-turbo",
        "adapter": None,
        "splits": {
            "validation": {
                "raw": {
                    "wer_lexical_pct": 44.5,
                    "wer_strict_pct": 47.0,
                    "cer_lexical_pct": 33.2,
                    "medical_term_acc_pct": 42.0,
                    "numbers_acc_pct": 60.0,
                }
            }
        },
    }), encoding="utf-8")
    loaded = T._load_baseline_metrics(str(mpath), "wer_lexical")
    assert loaded["wer_lexical"] == 44.5
    assert loaded["selected_metric_value"] == 44.5


def test_strict_overfit_monitor_gates():
    # Healthy v4-like curve (falling val_loss, gap <= 0.16) must NOT trigger stop
    m_ok = T.StrictOverfitMonitor(val_loss_rise_patience=2, max_loss_gap=0.35, min_epoch=2.0)
    for ep, tr, vl in [(1.0, 1.63, 1.67), (2.0, 1.43, 1.41), (4.0, 1.19, 1.27), (5.5, 1.10, 1.25), (6.0, 1.08, 1.24)]:
        m_ok.record_train_loss(tr)
        assert m_ok.check_eval(epoch=ep, eval_loss=vl) is None
    assert m_ok.peak_loss_gap == 0.16

    # True memorization: val_loss rises 2 consecutive evals while train_loss falls (post ep>=2.0)
    m_rise = T.StrictOverfitMonitor(val_loss_rise_patience=2, max_loss_gap=0.35, min_epoch=2.0)
    m_rise.record_train_loss(1.20)
    assert m_rise.check_eval(epoch=2.0, eval_loss=1.25) is None
    m_rise.record_train_loss(1.10)
    assert m_rise.check_eval(epoch=2.5, eval_loss=1.30) is None
    m_rise.record_train_loss(1.00)
    reason = m_rise.check_eval(epoch=3.0, eval_loss=1.35)
    assert reason is not None and "val_loss_rising_2" in reason

    # Gap cap: (val_loss - train_loss) > 0.35 for 2 consecutive evals stops cleanly
    m_gap = T.StrictOverfitMonitor(val_loss_rise_patience=5, max_loss_gap=0.35, gap_patience=2, min_epoch=2.0)
    m_gap.record_train_loss(0.80)
    assert m_gap.check_eval(epoch=2.5, eval_loss=1.25) is None
    m_gap.record_train_loss(0.75)
    reason_gap = m_gap.check_eval(epoch=3.0, eval_loss=1.20)
    assert reason_gap is not None and "loss_gap_exceeded_0.35" in reason_gap
