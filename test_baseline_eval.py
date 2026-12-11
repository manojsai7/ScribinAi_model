"""Plumbing tests for baseline_eval.py (no GPU or Hub download needed). pytest -q test_baseline_eval.py"""
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from baseline_eval import doctor_of, load_audio_16k, run_split_eval

REFS = [
    "Linda Weiss 11/19/26 OV: The patient is well.",
    "Ann Lee 11/3/26 OV: Will F/U next week.",
    "Dressing was removed, and flaps are viable.",
]


@pytest.fixture
def data(tmp_path):
    split_root = tmp_path / "validation"
    split_root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    files = []
    for i, sr in enumerate([16000, 16000, 16000, 8000]):
        name = f"DC-2224{8 if i < 3 else 9}___clip{i}.wav"
        sf.write(split_root / name, (0.01 * rng.standard_normal(sr)).astype("float32"), sr)
        files.append(name)
    files.append("missing.wav")
    refs = REFS + ["x y z", "never read"]
    return split_root, pd.DataFrame({"file_name": files, "transcription": refs})


def fake_transcribe(arrays):
    fake_transcribe.queue = getattr(fake_transcribe, "queue", None) or [
        "L I N D A W E I S S 11/19/26 OV: The patient is well.",
        "Ann Lee 11/3/26 OV: Will follow up next week.",
        "Dressing was removed, and flaps are viable.",
    ]
    return [fake_transcribe.queue.pop(0) for _ in arrays]


def test_bad_clips_are_skipped_not_fatal(data):
    root, df = data
    fake_transcribe.queue = None
    metrics, results, skipped = run_split_eval(df, root, fake_transcribe, batch_size=2)
    assert metrics["clips_scored"] == 3 and metrics["clips_skipped"] == 2
    reasons = " ".join(skipped["reason"])
    assert "8000 Hz" in reasons and "Error" in reasons
    assert len(results) == 3
    assert metrics["raw"]["total_audio_min"] > 0 and metrics["raw"]["sec_per_audio_min"] is not None


def test_raw_is_headline_and_postprocess_is_separate(data):
    root, df = data
    fake_transcribe.queue = None
    names = ["Linda", "Weiss", "Ann", "Lee"]
    metrics, results, _ = run_split_eval(
        df, root, fake_transcribe, batch_size=8, names=names, abbrev={"f/u": "follow up"}
    )
    assert metrics["raw"]["name_exact_pct"] == 50.0
    assert metrics["postprocessed"]["name_exact_pct"] == 100.0
    assert metrics["raw"]["wer_lexical_pct"] > metrics["postprocessed"]["wer_lexical_pct"] == 0.0
    assert {"reference", "prediction", "prediction_postprocessed", "doctor", "wer_lexical"} <= set(results.columns)
    assert results.loc[0, "prediction"].startswith("L I N D A")
    assert results.loc[0, "prediction_postprocessed"].startswith("Linda Weiss 11/19/26")


def test_per_doctor_breakdown_only_with_multiple_doctors(data):
    root, df = data
    fake_transcribe.queue = None
    metrics, _, _ = run_split_eval(df.iloc[[0, 1, 3]], root, fake_transcribe, batch_size=8)
    assert "raw_by_doctor" not in metrics

    sf.write(root / "DC-22249___ok.wav", np.zeros(16000, dtype="float32"), 16000)
    two = pd.DataFrame({
        "file_name": [df.file_name[0], "DC-22249___ok.wav"],
        "transcription": [REFS[0], "All flaps are viable."],
    })
    fake_transcribe.queue = ["Linda Weiss 11/19/26 OV: The patient is well.", "All flaps are viable."]
    metrics, results, _ = run_split_eval(two, root, fake_transcribe, batch_size=8)
    assert set(metrics["raw_by_doctor"]) == {"DC-22248", "DC-22249"}
    assert list(results["doctor"]) == ["DC-22248", "DC-22249"]


def test_everything_failing_raises_clear_error(data):
    root, df = data
    with pytest.raises(RuntimeError, match="no clip could be transcribed"):
        run_split_eval(df.iloc[[3, 4]], root, fake_transcribe)


def test_helpers(tmp_path):
    assert doctor_of("DC-22248___2026-11-19T200609Z_seg_0001.wav") == "DC-22248"
    assert doctor_of("weird.wav") == "unknown"
    sf.write(tmp_path / "s.wav", np.zeros((1600, 2), dtype="float32"), 16000)
    assert load_audio_16k(tmp_path / "s.wav").ndim == 1
