"""Tests for infer.py and app.py FastAPI workstation (no GPU or model downloads needed)."""
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import app as web_app
import infer


def test_discover_and_resolve_priority(tmp_path):
    doc = "DC-22248"
    (tmp_path / "adapters" / doc).mkdir(parents=True)
    (tmp_path / "adapters" / doc / "adapter_config.json").write_text("{}", encoding="utf-8")
    # Broken adapter missing weights MUST NOT be listed
    assert infer.discover_doctors(tmp_path) == []
    (tmp_path / "adapters" / doc / "adapter_model.safetensors").write_bytes(b"weights")
    assert infer.resolve_model_source(doc, tmp_path)[0] == "hf_adapter"

    (tmp_path / "merged" / doc).mkdir(parents=True)
    (tmp_path / "merged" / doc / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "merged" / doc / "model.safetensors").write_bytes(b"weights")
    assert infer.resolve_model_source(doc, tmp_path)[0] == "hf_merged"

    (tmp_path / "ct2" / doc).mkdir(parents=True)
    (tmp_path / "ct2" / doc / "model.bin").write_bytes(b"ct2")
    assert infer.resolve_model_source(doc, tmp_path)[0] == "ct2"

    found = infer.discover_doctors(tmp_path)
    assert found == [{"doctor_id": doc, "backends": ["ct2", "merged", "adapters"]}]

    with pytest.raises(FileNotFoundError):
        infer.resolve_model_source("DC-99999", tmp_path, allow_base_fallback=False)
    assert infer.resolve_model_source("DC-99999", tmp_path, allow_base_fallback=True)[0] == "ct2_base"


def test_decode_audio_and_short_chunk(tmp_path):
    wav = tmp_path / "clip.wav"
    sf.write(wav, np.zeros(16000 * 3, dtype="float32"), 16000)
    arr = infer.decode_audio_16k(wav)
    assert arr.shape == (48000,)
    chunks = infer.vad_chunk_audio(arr)
    assert chunks == [(0.0, 3.0)]


def test_fastapi_ui_and_transcribe_endpoints():
    client = TestClient(web_app.app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "ScribinAI" in r_root.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Reject bad format and empty payload
    r_bad = client.post("/api/transcribe", files={"file": ("note.txt", b"abc", "text/plain")})
    assert r_bad.status_code == 400

    r_empty = client.post("/api/transcribe", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r_empty.status_code == 400

    # Mock engine inference for clean end-to-end API contract test
    mock_result = {
        "doctor_id": "DC-22248",
        "backend": "ct2",
        "model_source": "models/ct2/DC-22248",
        "device": "cpu",
        "compute_type": "int8",
        "audio_duration_sec": 4.2,
        "processing_sec": 1.1,
        "realtime_factor": 0.262,
        "num_chunks": 1,
        "raw_text": "Linda Weiss 11/3/26 OV: Doing well.",
        "clean_text": "Linda Weiss 11/3/26 OV: Doing well.",
        "header": {"found": True, "patient_name": "Linda Weiss", "visit_date": "11/3/26", "visit_tag": "OV"},
        "body_text": "Doing well.",
        "segments": [{"index": 0, "start_sec": 0.0, "end_sec": 4.2, "raw": "Linda Weiss 11/3/26 OV: Doing well.", "clean": "Linda Weiss 11/3/26 OV: Doing well."}],
    }
    with patch.object(web_app.engine, "transcribe_file", return_value=mock_result):
        r_ok = client.post(
            "/api/transcribe",
            files={"file": ("test.wav", b"RIFF0000WAVE", "audio/wav")},
            data={"doctor_id": "DC-22248"},
        )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["header"]["patient_name"] == "Linda Weiss"
    assert body["filename"] == "test.wav"


def test_read_clinic_style_defaults_and_override(tmp_path):
    assert infer._read_clinic_style(str(tmp_path)) == ("mdyy", "title")
    (tmp_path / "scribinai_meta.json").write_text('{"date_style": "preserve", "name_case": "upper"}', encoding="utf-8")
    assert infer._read_clinic_style(str(tmp_path)) == ("preserve", "upper")
