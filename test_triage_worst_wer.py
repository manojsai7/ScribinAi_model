"""Tests for triage_worst_wer.py (CPU-only, read-only worst-WER extraction & classification)."""
import csv
import json

import pytest

import triage_worst_wer as tw


def test_classify_clip_causes():
    assert tw.classify_clip_cause(
        "Allergies: No known drug allergies.", "Subjective: No known drug use.",
        ref_words=5, pred_words=5, header_in_ref=False, header_in_pred=False,
    ) == "allergy_nkda_flip"
    assert tw.classify_clip_cause(
        "THE PATIENT REPORTS SEVERE CERVICAL PAIN.", "The patient reports severe cervical pain.",
        ref_words=6, pred_words=6, header_in_ref=False, header_in_pred=False,
    ) == "all_caps_label"
    assert tw.classify_clip_cause(
        "Patient Name: Jane Doe Date: 11/3/26 Pain.", "Pain.",
        ref_words=7, pred_words=1, header_in_ref=True, header_in_pred=False,
    ) == "header_leak_or_miss"
    assert tw.classify_clip_cause(
        "Patient reports persistent lower back pain radiating into the right leg.",
        "Patient reports.",
        ref_words=11, pred_words=2, header_in_ref=False, header_in_pred=False,
    ) == "length_mismatch_alignment"
    assert tw.classify_clip_cause(
        "Yes.", "", ref_words=1, pred_words=0, header_in_ref=False, header_in_pred=False,
    ) == "empty_prediction"
    assert tw.classify_clip_cause(
        "Okay thanks.", "Bye.", ref_words=2, pred_words=1, header_in_ref=False, header_in_pred=False,
    ) == "short_clip_high_variance"
    assert tw.classify_clip_cause(
        "Patient started methocarbamol twice daily for lumbar spasm.",
        "Patient started metacarbamol twice daily for lumbar spasm.",
        ref_words=8, pred_words=8, header_in_ref=False, header_in_pred=False,
    ) == "general_or_medical_asr"


def test_analyze_benchmark_json_sort_and_qc_candidates(tmp_path):
    inp = tmp_path / "preds.json"
    payload = {
        "predictions": [
            {
                "audio_file": "clip_short.wav",
                "reference": "Fine.",
                "prediction": "Vine.",
                "latency_sec": 0.2,
            },
            {
                "audio_file": "clip_align.wav",
                "reference": "Patient reports significant improvement in cervical neck pain after the injection last week.",
                "prediction": "Okay.",
                "latency_sec": 0.3,
            },
            {
                "audio_file": "clip_allergy.wav",
                "reference": "Allergies: No known drug allergies.",
                "prediction": "Subjective: No known drug store.",
                "latency_sec": 0.2,
            },
            {
                "audio_file": "clip_clean.wav",
                "reference": "Patient is doing very well today.",
                "prediction": "Patient is doing very well today.",
                "latency_sec": 0.2,
            },
        ]
    }
    raw_before = json.dumps(payload)
    inp.write_text(raw_before, encoding="utf-8")

    res_impact = tw.analyze_worst_wer(inp, top_k=50, min_wer=40.0, sort_by="impact")
    assert res_impact["schema"] == "benchmark_json"
    assert res_impact["total_clips"] == 4
    assert res_impact["flagged_clips"] == 3
    assert res_impact["rows"][0]["stem"] == "clip_align"
    assert res_impact["cause_counts"]["length_mismatch_alignment"] == 1
    assert res_impact["cause_counts"]["allergy_nkda_flip"] == 1

    res_wer = tw.analyze_worst_wer(inp, top_k=50, min_wer=40.0, sort_by="wer")
    assert res_wer["rows"][0]["wer_lexical_pct"] >= res_wer["rows"][-1]["wer_lexical_pct"]

    out_dir = tmp_path / "out"
    written = tw.write_triage_outputs(res_impact, out_dir, emit_qc_candidates=True)
    assert written["csv"].is_file() and written["md"].is_file() and written["qc_candidates"].is_file()
    with written["qc_candidates"].open(encoding="utf-8") as fh:
        qrows = list(csv.DictReader(fh))
    # Only alignment mismatch emitted, and rejected MUST stay False for human review
    assert len(qrows) == 1
    assert qrows[0]["stem"] == "clip_align"
    assert qrows[0]["rejected"] == "False"
    # Input file strictly untouched
    assert inp.read_text(encoding="utf-8") == raw_before


def test_analyze_baseline_eval_csv_and_qc_metrics_csv(tmp_path):
    eval_csv = tmp_path / "predictions_validation.csv"
    with eval_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["audio_file", "duration", "reference", "prediction", "wer_lexical"])
        w.writeheader()
        w.writerow({"audio_file": "a.wav", "duration": "4.0", "reference": "Follow up in two weeks.", "prediction": "Follow in week.", "wer_lexical": "60.0"})
    res_eval = tw.analyze_worst_wer(eval_csv, min_wer=40.0)
    assert res_eval["schema"] == "baseline_eval_csv"
    assert res_eval["flagged_clips"] == 1

    qc_csv = tmp_path / "qc_metrics.csv"
    with qc_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stem", "duration_sec", "wer", "flags", "rejected"])
        w.writeheader()
        w.writerow({"stem": "bad_chunk_001", "duration_sec": "8.5", "wer": "0.82", "flags": "high_wer", "rejected": "False"})
    res_qc = tw.analyze_worst_wer(qc_csv, min_wer=40.0)
    assert res_qc["schema"] == "qc_metrics_csv"
    assert res_qc["flagged_clips"] == 1
    assert res_qc["rows"][0]["wer_lexical_pct"] == 82.0


def test_invalid_inputs_raise(tmp_path):
    bad = tmp_path / "data.txt"
    bad.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        tw.analyze_worst_wer(bad)
    with pytest.raises(ValueError, match="Invalid sort_by"):
        tw.analyze_worst_wer(bad, sort_by="random")
