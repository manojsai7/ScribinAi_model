"""Tests for run_training_pipeline.py (CPU-only, zero GPU/subprocess execution)."""
import argparse
import csv
import json
from pathlib import Path

import pytest

import run_training_pipeline as rp


def _write_split(root: Path, split: str, rows):
    sp_dir = root / split
    sp_dir.mkdir(parents=True, exist_ok=True)
    with (sp_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file_name", "transcription", "duration", "source_file", "doctor_id"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_audit_dataset_splits_detects_leak_and_skew(tmp_path):
    ds = tmp_path / "DC-22089" / "clean_test"
    _write_split(ds, "train", [
        {"file_name": "a.wav", "transcription": "Subjective: doing well.", "duration": "4.0", "source_file": "DC-22089_A_1001_x.m4a", "doctor_id": "DC-22089"},
        {"file_name": "b.wav", "transcription": "THE PATIENT REPORTS SEVERE NECK PAIN.", "duration": "5.0", "source_file": "DC-22089_B_1002_x.m4a", "doctor_id": "DC-22089"},
    ])
    _write_split(ds, "validation", [
        {"file_name": "c.wav", "transcription": "Allergies: No known drug allergies.", "duration": "2.0", "source_file": "DC-22089_C_1003_x.m4a", "doctor_id": "DC-22089"},
    ])
    _write_split(ds, "test", [
        {"file_name": "d.wav", "transcription": "Allergies: No known drug allergies.", "duration": "2.0", "source_file": "DC-22089_D_1004_x.m4a", "doctor_id": "DC-22089"},
    ])
    rep = rp.audit_dataset_splits(tmp_path, "DC-22089", "clean_test")
    assert rep["isolation_ok"] is True
    assert rep["splits"]["train"]["all_caps_clips"] == 1
    assert any("NKDA split skew" in w for w in rep["warnings"])

    # Inject patient-ID leak between train and test
    _write_split(ds, "test", [
        {"file_name": "d.wav", "transcription": "Pain.", "duration": "2.0", "source_file": "DC-22089_A_1001_y.m4a", "doctor_id": "DC-22089"},
    ])
    with pytest.raises(RuntimeError, match="Patient-ID data leakage"):
        rp.audit_dataset_splits(tmp_path, "DC-22089", "clean_test")


def test_build_pipeline_steps_order_and_plan_only(tmp_path):
    ds = tmp_path / "DC-22089" / "clean_v4"
    _write_split(ds, "train", [{"file_name": "a.wav", "transcription": "Subjective: ok.", "duration": "3.0", "source_file": "DC-22089_A_1001_x.m4a", "doctor_id": "DC-22089"}])
    _write_split(ds, "validation", [{"file_name": "b.wav", "transcription": "Subjective: ok.", "duration": "3.0", "source_file": "DC-22089_B_1002_x.m4a", "doctor_id": "DC-22089"}])
    _write_split(ds, "test", [{"file_name": "c.wav", "transcription": "Subjective: ok.", "duration": "3.0", "source_file": "DC-22089_C_1003_x.m4a", "doctor_id": "DC-22089"}])

    args = argparse.Namespace(
        doctor="DC-22089",
        batch="clean_v4",
        run_name="DC-22089_v5_dora",
        dataset_root=str(tmp_path),
        model_id="openai/whisper-large-v3-turbo",
        baseline_out_dir=None,
        skip_baseline_if_exists=False,
        skip_test_benchmark=False,
        qc_csv=str(tmp_path / "qc_metrics.csv"),
        epochs=8,
        batch_size=8,
        grad_accum=2,
        lr=1.5e-4,
        eval_every_epochs=0.5,
        patience=3,
        select_metric="wer_lexical",
        no_dora=False,
        decode_overrides_json=None,
        triage_top_k=50,
        triage_min_wer=40.0,
        plan_only=True,
    )
    steps = rp.build_pipeline_steps(args, python_bin="python3")
    assert [s["name"] for s in steps] == [
        "qc_triage",
        "baseline_eval",
        "baseline_triage",
        "train_lora",
        "export_ct2",
        "benchmark_test",
        "test_triage",
    ]
    train_cmd = next(s["cmd"] for s in steps if s["name"] == "train_lora")
    assert "--use-dora" in train_cmd
    assert "--eval-every-epochs" in train_cmd and "0.5" in train_cmd
    assert "--patience" in train_cmd and "3" in train_cmd
    assert "--select-metric" in train_cmd and "wer_lexical" in train_cmd
    assert "--merge" in train_cmd

    # --plan-only must return 0 cleanly without running any subprocess
    rc = rp.main([
        "--doctor", "DC-22089", "--batch", "clean_v4", "--run-name", "DC-22089_v5_dora",
        "--dataset-root", str(tmp_path), "--qc-csv", str(tmp_path / "qc_metrics.csv"), "--plan-only",
    ])
    assert rc == 0


def test_apply_ct2_post_export_writes_decode_overrides(tmp_path):
    ct2 = tmp_path / "ct2"
    merged = tmp_path / "merged"
    ct2.mkdir()
    merged.mkdir()
    (ct2 / "config.json").write_text(json.dumps({}), encoding="utf-8")
    (merged / "generation_config.json").write_text(json.dumps({"alignment_heads": [[1, 2]]}), encoding="utf-8")
    (ct2 / "scribinai_meta.json").write_text(json.dumps({"doctor_id": "DC-22089"}), encoding="utf-8")

    rp._apply_ct2_post_export(ct2, merged, '{"temperature":[0.0,0.2,0.4],"repetition_penalty":1.0}')
    meta = json.loads((ct2 / "scribinai_meta.json").read_text(encoding="utf-8"))
    assert meta["decode_overrides"] == {"temperature": [0.0, 0.2, 0.4], "repetition_penalty": 1.0}
    assert json.loads((ct2 / "config.json").read_text(encoding="utf-8"))["alignment_heads"] == [[1, 2]]


def test_build_pipeline_steps_with_sources_runs_full_chain(tmp_path):
    args = argparse.Namespace(
        doctor="DC-22089",
        batch="clean_v5",
        run_name="DC-22089_v5_dora",
        dataset_root=str(tmp_path),
        model_id="openai/whisper-large-v3-turbo",
        baseline_out_dir=None,
        skip_baseline_if_exists=False,
        skip_test_benchmark=False,
        qc_csv=None,
        sources=[str(tmp_path / "raw_audio")],
        asr_model="large-v3-turbo",
        device="cuda",
        normalize_all_caps=True,
        epochs=8,
        batch_size=8,
        grad_accum=2,
        lr=1.5e-4,
        eval_every_epochs=0.5,
        patience=3,
        select_metric="wer_lexical",
        no_dora=False,
        decode_overrides_json=None,
        triage_top_k=50,
        triage_min_wer=40.0,
        plan_only=True,
    )
    steps = rp.build_pipeline_steps(args, python_bin="python3")
    assert [s["name"] for s in steps] == [
        "rebuild_dataset",
        "chunk_wer_triage",
        "baseline_eval",
        "baseline_triage",
        "train_lora",
        "export_ct2",
        "benchmark_test",
        "test_triage",
    ]
    rebuild_cmd = next(s["cmd"] for s in steps if s["name"] == "rebuild_dataset")
    assert "--normalize-all-caps" in rebuild_cmd
    bench_cmd = next(s["cmd"] for s in steps if s["name"] == "benchmark_test")
    assert "--dc22089-label" in bench_cmd and "dc-22089_v5_dora_ct2" in bench_cmd
    triage_cmd = next(s["cmd"] for s in steps if s["name"] == "test_triage")
    assert "dc-22089_v5_dora_ct2_predictions.json" in " ".join(triage_cmd)


def test_rebuild_safety_phrase_all_caps_chunk_wer_and_stratify():
    import pandas as pd
    import rebuild_clean_dataset as rcd

    assert rcd._is_clinical_safety_phrase("Allergies: The patient has no known drug allergies.")
    assert rcd._is_clinical_safety_phrase("The patient denies any chest pain.")
    assert not rcd._is_clinical_safety_phrase("Patient returns for follow up of lumbar disc herniation at L4-5.")

    assert rcd._is_all_caps_label("PATIENT REPORTS SEVERE CERVICAL PAIN WITH MRI FINDINGS.")
    norm = rcd._normalize_all_caps_text("PATIENT REPORTS SEVERE CERVICAL PAIN. MRI C5-6 OK.")
    assert "Patient reports" in norm and "MRI" in norm and "C5-6" in norm

    wer_hi, ratio_lo = rcd._score_chunk_wer(
        "Patient reports persistent severe lumbar pain radiating into both legs after the motor vehicle accident.",
        ["okay"],
    )
    assert wer_hi >= 0.85 and ratio_lo < 0.45

    # Stratified split guarantees NKDA patients distribute across train/val/test instead of all landing in val/test
    rows = []
    for i in range(10):
        rows.append({"patient_group": f"nkda_{i}", "transcription": "Allergies: The patient has no known drug allergies."})
    for i in range(20):
        rows.append({"patient_group": f"hdr_{i}", "transcription": "Patient Name: Test Record #: 1 Date: 1/1/2026 Pain."})
    for i in range(20):
        rows.append({"patient_group": f"body_{i}", "transcription": "Follow up in four weeks."})
    out = rcd.stratify_patient_splits(pd.DataFrame(rows), seed=42)
    for sp in ("train", "validation", "test"):
        sub = out[out["split"] == sp]
        assert any(rcd._NKDA_CLIP_RE.search(t) for t in sub["transcription"]), f"{sp} missing NKDA!"
    assert len(set(out[out["split"] == "train"]["patient_group"]) & set(out[out["split"] == "test"]["patient_group"])) == 0


def test_preflight_empty_test_summary_and_unprefixed(tmp_path):
    import rebuild_clean_dataset as rcd

    # A1: header-only CSV counts as empty
    hdr_only = tmp_path / "empty_test.csv"
    hdr_only.write_text("file_name,transcription,duration,source_file,doctor_id\n", encoding="utf-8")
    assert not rp._has_nonempty_csv(hdr_only)
    assert not rp._has_nonempty_csv(tmp_path / "missing.csv")
    non_empty = tmp_path / "full_test.csv"
    non_empty.write_text("file_name,transcription\na.wav,Hello.\n", encoding="utf-8")
    assert rp._has_nonempty_csv(non_empty)

    # A2: preflight passes cleanly on cpu with generous disk threshold? Check missing ffmpeg/ct2 gracefully returns list
    issues = rp.run_preflight_checks(device="cpu", needs_ffmpeg=False, min_free_gb=0.01, check_path=tmp_path)
    assert isinstance(issues, list)

    # A3: allow_unprefixed finds non-prefixed audio/text pairs in a single-doctor folder
    raw_dir = tmp_path / "raw_doc"
    raw_dir.mkdir()
    (raw_dir / "note01.wav").write_bytes(b"RIFF")
    (raw_dir / "note01.txt").write_text("Patient doing well.", encoding="utf-8")
    qc_dir = tmp_path / "qc"
    df_strict = rcd.collect_sources([str(raw_dir)], "DC-99999", qc_dir, allow_unprefixed=False)
    assert df_strict.empty
    df_allow = rcd.collect_sources([str(raw_dir)], "DC-99999", qc_dir, allow_unprefixed=True)
    assert len(df_allow) == 1 and df_allow.iloc[0]["file_id"] == "note01"

    # A5: unified pipeline summary aggregates zero-shot, training_info, and test CT2 benchmark
    ad = tmp_path / "adapter"
    ad.mkdir()
    (ad / "training_info.json").write_text(json.dumps({
        "best_checkpoint": "checkpoints/x/checkpoint-400",
        "best_epoch": 2.5,
        "best_metric": 22.1,
        "overfit_detected": False,
        "delta_vs_baseline": -37.9,
        "ceiling_note": "Strong gain.",
    }), encoding="utf-8")
    bm = tmp_path / "metrics.json"
    bm.write_text(json.dumps({"splits": {"validation": {"raw": {"wer_lexical_pct": 60.0, "cer_lexical_pct": 43.0, "medical_term_acc_pct": 35.0}}}}), encoding="utf-8")
    bs = tmp_path / "summary.json"
    bs.write_text(json.dumps([{"backend": "dc-99999_v1_ct2", "clips_evaluated": 100, "wer_lexical_pct": 18.5, "cer_lexical_pct": 13.0, "medical_term_acc_pct": 78.0, "numbers_acc_pct": 85.0, "allergy_negation_flip_count": 0, "p50_latency_sec": 0.2, "p95_latency_sec": 0.4}]), encoding="utf-8")
    md_path = rp.write_pipeline_summary(
        run_name="DC-99999_v1",
        doctor="DC-99999",
        batch="clean_v1",
        audit={"isolation_ok": True},
        adapter_dir=ad,
        base_metrics_json=bm,
        bench_summary_json=bs,
        triage_root=tmp_path / "triage",
        out_dir=tmp_path / "pipe_out",
    )
    txt = md_path.read_text(encoding="utf-8")
    assert "60.0%" in txt and "18.5" in txt and "checkpoint-400" in txt and "Strong gain." in txt


def test_benchmark_decode_kw_matches_infer_and_overrides(tmp_path):
    import benchmark_dc22089_asr as b_mod

    ct2_dir = tmp_path / "DC-22089_v4_dora"
    ct2_dir.mkdir()
    (ct2_dir / "model.bin").write_bytes(b"stub")
    (ct2_dir / "scribinai_meta.json").write_text(
        json.dumps({"decode_overrides": {"temperature": [0.0, 0.2, 0.4], "repetition_penalty": 1.0}}),
        encoding="utf-8",
    )
    kw = b_mod._build_benchmark_decode_kw(str(ct2_dir), beam_size=5, suppress_ids=[1, 2, 3])
    assert kw["task"] == "transcribe"
    assert kw["no_repeat_ngram_size"] == 5
    assert kw["temperature"] == (0.0, 0.2, 0.4)
    assert kw["repetition_penalty"] == 1.0
    assert kw["suppress_tokens"] == []
    assert kw["patience"] == 1.0

    # Without overrides (e.g., GENERAL), uses infer.py defaults (0.0, 1.05)
    gen_dir = tmp_path / "GENERAL"
    gen_dir.mkdir()
    (gen_dir / "model.bin").write_bytes(b"stub")
    kw_gen = b_mod._build_benchmark_decode_kw(str(gen_dir), beam_size=5, suppress_ids=[1, 2])
    assert kw_gen["temperature"] == 0.0
    assert kw_gen["repetition_penalty"] == 1.05
    assert kw_gen["suppress_tokens"] == []

    # Remote/base model keeps explicit suppress_ids
    kw_base = b_mod._build_benchmark_decode_kw("large-v3", beam_size=1, suppress_ids=[10, 20], hotwords="NKDA")
    assert kw_base["suppress_tokens"] == [10, 20]
    assert kw_base["hotwords"] == "NKDA"
    assert "patience" not in kw_base
