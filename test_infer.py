"""Tests for infer.py and app.py FastAPI workstation (no GPU or model downloads needed)."""
from collections import OrderedDict
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

import app as web_app
import infer
from pipeline import WordToken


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


def test_ct2_finetuned_vs_base_suppress_tokens_temperature_and_hotwords(tmp_path, monkeypatch):
    (tmp_path / "ct2" / "GENERAL").mkdir(parents=True)
    (tmp_path / "ct2" / "GENERAL" / "model.bin").write_bytes(b"weights")

    transcribe_calls = []

    class FakeWhisperModel:
        def __init__(self, source, **kwargs):
            self.source = source

        def transcribe(
            self,
            audio,
            language="en",
            task="transcribe",
            beam_size=5,
            vad_filter=False,
            no_repeat_ngram_size=5,
            suppress_tokens=None,
            condition_on_previous_text=False,
            word_timestamps=False,
            patience=1.0,
            repetition_penalty=1.05,
            no_speech_threshold=0.75,
            log_prob_threshold=-1.5,
            compression_ratio_threshold=2.6,
            temperature=0.0,
            hotwords=None,
            initial_prompt=None,
        ):
            transcribe_calls.append(
                {
                    "source": self.source,
                    "suppress_tokens": suppress_tokens,
                    "temperature": temperature,
                    "hotwords": hotwords,
                    "passed_hotwords": hotwords is not None,
                }
            )
            return [types.SimpleNamespace(text="Subjective: Followup.", words=[])], None

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    suppress_calls = []
    monkeypatch.setattr(
        infer,
        "get_ct2_suppress_tokens",
        lambda src: suppress_calls.append(src) or [100, 101, 102],
    )

    monkeypatch.setenv("SCRIBIN_GENERAL_MODEL_ID", "GENERAL")
    engine = infer.TranscriberEngine(models_root=tmp_path)
    clip = np.zeros(1600, dtype="float32")

    # 1. Fine-tuned ct2 MUST skip get_ct2_suppress_tokens, pass suppress_tokens=[], temperature=0.0, and omit hotwords
    loaded_ct2 = engine._load_backend("GENERAL", allow_base_fallback=False)
    assert suppress_calls == []
    assert loaded_ct2.suppress_tokens == []

    # Spy directly on kwargs passed to loaded.model.transcribe
    seen_kwargs = []
    orig_transcribe = loaded_ct2.model.transcribe

    def spy_transcribe(audio_arg, **kw):
        seen_kwargs.append(kw)
        return orig_transcribe(audio_arg, **kw)

    monkeypatch.setattr(loaded_ct2.model, "transcribe", spy_transcribe)
    engine._transcribe_chunk_with_words(loaded_ct2, clip)
    assert seen_kwargs[-1]["suppress_tokens"] == []
    assert seen_kwargs[-1]["temperature"] == 0.0
    assert "hotwords" not in seen_kwargs[-1]

    # When 'temperature' is absent from transcribe_params (minimal test double), do NOT pass temperature
    minimal_model = types.SimpleNamespace(
        transcribe=lambda audio_arg, **kw: (
            seen_kwargs.append(kw) or [types.SimpleNamespace(text="Ok.", words=[])],
            None,
        )
    )
    loaded_minimal = infer._LoadedBackend(
        backend="ct2",
        source="models/ct2/GENERAL",
        device="cpu",
        compute_type="int8",
        model=minimal_model,
        suppress_tokens=[],
        supports_word_timestamps=False,
        transcribe_params={"patience", "hotwords"},
    )
    engine._transcribe_chunk_with_words(loaded_minimal, clip)
    assert "temperature" not in seen_kwargs[-1]
    assert "hotwords" not in seen_kwargs[-1]

    # 2. ct2_base MUST call get_ct2_suppress_tokens and retain both suppress_tokens and hotwords
    monkeypatch.setenv("SCRIBIN_FALLBACK_TO_GENERAL", "false")
    loaded_base = engine._load_backend("MISSING_DOCTOR", allow_base_fallback=True)
    assert len(suppress_calls) == 1
    assert loaded_base.backend == "ct2_base"
    assert loaded_base.suppress_tokens == [100, 101, 102]

    orig_base_transcribe = loaded_base.model.transcribe

    def spy_base_transcribe(audio_arg, **kw):
        seen_kwargs.append(kw)
        return orig_base_transcribe(audio_arg, **kw)

    monkeypatch.setattr(loaded_base.model, "transcribe", spy_base_transcribe)
    engine._transcribe_chunk_with_words(loaded_base, clip)
    assert seen_kwargs[-1]["suppress_tokens"] == [100, 101, 102]
    assert seen_kwargs[-1]["temperature"] == 0.0
    assert isinstance(seen_kwargs[-1].get("hotwords"), str) and len(seen_kwargs[-1]["hotwords"]) > 0


def test_overlap_trimming_keeps_word_tokens_aligned_with_raw_seg(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRIBIN_GENERAL_MODEL_ID", "GENERAL")
    engine = infer.TranscriberEngine(models_root=tmp_path)
    loaded = infer._LoadedBackend(
        backend="ct2",
        source="models/ct2/GENERAL",
        device="cpu",
        compute_type="int8",
        model=None,
        supports_word_timestamps=True,
    )

    monkeypatch.setattr(infer, "decode_audio_16k", lambda _: np.ones(16000 * 20, dtype="float32"))
    monkeypatch.setattr(infer, "vad_chunk_audio", lambda audio, vad_model=None: [(0.0, 10.0), (9.0, 19.0)])
    monkeypatch.setattr(engine, "_load_backend", lambda doc_id, allow_base_fallback=False: loaded)

    chunk_outputs = [
        (
            "Patient has severe neck pain today.",
            [
                WordToken("Patient", 0.2, 0.5, 0.99),
                WordToken("has", 0.5, 0.7, 0.99),
                WordToken("severe", 0.7, 1.0, 0.99),
                WordToken("neck", 9.0, 9.3, 0.99),
                WordToken("pain", 9.3, 9.6, 0.99),
                WordToken("today.", 9.6, 10.0, 0.99),
            ],
        ),
        # Note: overlapped 'today.' has end=10.05 > (10.0 - 0.12) and low prob=0.42;
        # timestamp-only trimming fails to drop it, whereas aligned WordToken trimming removes it 1:1 with cur_toks[:3].
        (
            "neck pain today. He takes Cymbalta.",
            [
                WordToken("neck", 9.1, 9.4, 0.98),
                WordToken("pain", 9.4, 9.75, 0.98),
                WordToken("today.", 9.75, 10.05, 0.42),
                WordToken("He", 10.06, 10.3, 0.99),
                WordToken("takes", 10.3, 10.6, 0.99),
                WordToken("Cymbalta.", 10.6, 11.1, 0.48),
            ],
        ),
    ]
    call_idx = {"i": 0}

    def fake_chunk(*args, **kwargs):
        out = chunk_outputs[call_idx["i"]]
        call_idx["i"] += 1
        return out

    monkeypatch.setattr(engine, "_transcribe_chunk_with_words", fake_chunk)

    captured_raw_segments = []
    real_process = infer.process_asr_segments

    def spy_process(raw_segments, **kwargs):
        captured_raw_segments.extend(raw_segments)
        return real_process(raw_segments, **kwargs)

    monkeypatch.setattr(infer, "process_asr_segments", spy_process)

    res = engine.transcribe_file(tmp_path / "dummy.wav", doctor_id="GENERAL")
    assert len(res["segments"]) == 2
    assert captured_raw_segments[1]["raw"] == "He takes Cymbalta."
    assert [w.word for w in captured_raw_segments[1]["words"]] == ["He", "takes", "Cymbalta."]
    # Deduplicated low-conf overlap token 'today.' must NOT appear in low_conf_spans
    low_words = [sp["word"] for sp in res["low_conf_spans"]]
    assert low_words == ["Cymbalta."]


def test_ordered_dict_lru_cache_cpu_vs_high_vram_cuda(tmp_path, monkeypatch):
    for doc in ("GENERAL", "DC-22089_clean_v2", "DC-22380", "DC-99999"):
        (tmp_path / "ct2" / doc).mkdir(parents=True)
        (tmp_path / "ct2" / doc / "model.bin").write_bytes(b"weights")

    loaded_sources = []

    class FakeWhisperModel:
        def __init__(self, source, **kwargs):
            loaded_sources.append(source)

        def transcribe(self, audio, **kwargs):
            return [], None

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setattr(infer, "ensure_ct2_alignment_heads", lambda *a, **kw: False)
    monkeypatch.setattr(infer, "ct2_has_alignment_heads", lambda *a, **kw: True)

    # 1. CPU: OrderedDict with capacity 1
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("SCRIBIN_GENERAL_MODEL_ID", "GENERAL")
    monkeypatch.setenv("SCRIBIN_PINNED_DOCTORS", "GENERAL")
    cpu_engine = infer.TranscriberEngine(models_root=tmp_path)
    assert isinstance(cpu_engine._cache, OrderedDict)
    cpu_engine._load_backend("GENERAL", allow_base_fallback=False)
    cpu_engine._load_backend("DC-22089_clean_v2", allow_base_fallback=False)
    assert len(cpu_engine._cache) == 1
    cached_docs = [Path(k[1]).name for k in cpu_engine._cache.keys()]
    assert cached_docs == ["DC-22089_clean_v2"]

    # 2. High-VRAM CUDA (>= 12 GiB): test LRU capacity 3 without evicting GENERAL when switching to DC-22089_clean_v2
    monkeypatch.setenv("SCRIBIN_MAX_CACHED_MODELS", "3")
    loaded_sources.clear()
    empty_cache_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: types.SimpleNamespace(total_memory=24 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(True))

    gpu_engine = infer.TranscriberEngine(models_root=tmp_path)
    assert isinstance(gpu_engine._cache, OrderedDict)
    gpu_engine._load_backend("GENERAL", allow_base_fallback=False)
    gpu_engine._load_backend("DC-22089_clean_v2", allow_base_fallback=False)
    assert len(gpu_engine._cache) == 2
    assert {Path(k[1]).name for k in gpu_engine._cache.keys()} == {"GENERAL", "DC-22089_clean_v2"}

    # Touch GENERAL (LRU -> MRU) without reloading
    before_loads = len(loaded_sources)
    gpu_engine._load_backend("GENERAL", allow_base_fallback=False)
    assert len(loaded_sources) == before_loads

    # Load 3rd and 4th models: 3rd fits, 4th evicts LRU (DC-22089_clean_v2) and calls empty_cache()
    gpu_engine._load_backend("DC-22380", allow_base_fallback=False)
    assert len(gpu_engine._cache) == 3
    gpu_engine._load_backend("DC-99999", allow_base_fallback=False)
    assert len(gpu_engine._cache) == 3
    remaining = [Path(k[1]).name for k in gpu_engine._cache.keys()]
    assert remaining == ["GENERAL", "DC-22380", "DC-99999"]
    assert len(empty_cache_calls) >= 1


def test_build_clinical_hotwords_includes_surgical_terms(tmp_path):
    decoy_freq = {f"drugterm{i:03d}": 500 - i for i in range(150)}
    decoy_singles = {f"drugterm{i:03d}": f"drugterm{i:03d}" for i in range(150)}
    for i in range(150):
        decoy_singles[f"decoy{i:03d}ectomy"] = f"decoy{i:03d}ectomy"
    target_singles = {
        "tenosynovectomy": "tenosynovectomy",
        "tenovaginectomy": "tenovaginectomy",
        "subarticular": "subarticular",
        "subtotal": "subtotal",
        "facetectomy": "facetectomy",
    }
    lex_data = {
        "top_corpus_terms": decoy_freq,
        "single_terms": {**decoy_singles, **target_singles},
        "multi_phrases": {"medial facetectomy": "medial facetectomy"},
    }
    lex_path = tmp_path / "medical_lexicon.json"
    lex_path.write_text(json.dumps(lex_data), encoding="utf-8")

    hw = infer._build_clinical_hotwords(lex_path, max_terms=120)
    for term in (
        "tenosynovectomy",
        "tenovaginectomy",
        "subarticular",
        "subtotal",
        "facetectomy",
        "medial facetectomy",
    ):
        assert term in hw, f"Expected surgical term {term!r} in hotwords: {hw}"

    real_lex = Path("lexicon/medical_lexicon.json")
    if real_lex.is_file():
        real_hw = infer._build_clinical_hotwords(real_lex, max_terms=120)
        for term in (
            "tenosynovectomy",
            "tenovaginectomy",
            "subarticular",
            "subtotal",
            "facetectomy",
            "medial facetectomy",
        ):
            assert term in real_hw, f"Expected {term!r} in real lexicon hotwords"


def test_extract_ct2_nbest_skips_non_ct2_and_low_beam():
    eng = infer.TranscriberEngine(models_root="models")
    dummy_loaded = infer._LoadedBackend(
        backend="hf_merged",
        source="dummy",
        device="cpu",
        compute_type="float32",
        model=None,
    )
    assert eng._extract_ct2_nbest(dummy_loaded, infer.np.zeros(1600, dtype=infer.np.float32)) == []
    ct2_loaded = infer._LoadedBackend(
        backend="ct2",
        source="dummy",
        device="cpu",
        compute_type="float16",
        model=None,
    )
    assert eng._extract_ct2_nbest(ct2_loaded, infer.np.zeros(1600, dtype=infer.np.float32), beam_size=1) == []


def test_decode_overrides_from_scribinai_meta(tmp_path):
    import json

    meta_dir = tmp_path / "DC-22089_v4_dora"
    meta_dir.mkdir()
    (meta_dir / "scribinai_meta.json").write_text(
        json.dumps({
            "doctor_id": "DC-22089",
            "decode_overrides": {
                "temperature": [0.0, 0.2, 0.4],
                "repetition_penalty": 1.0,
                "beam_size": 3,
                "compute_type": "int8_float16",
                "patience": 1.5,
                "no_repeat_ngram_size": 5,
                "ignored_key": 999,
            },
        }),
        encoding="utf-8",
    )
    parsed = infer._read_decode_overrides(str(meta_dir))
    assert parsed == {
        "temperature": (0.0, 0.2, 0.4),
        "repetition_penalty": 1.0,
        "beam_size": 3,
        "compute_type": "int8_float16",
        "patience": 1.5,
        "no_repeat_ngram_size": 5,
    }

    # Invalid values are ignored safely
    bad_dir = tmp_path / "BAD"
    bad_dir.mkdir()
    (bad_dir / "scribinai_meta.json").write_text(
        json.dumps({"decode_overrides": {"beam_size": True, "compute_type": "bogus", "patience": 9.0, "no_repeat_ngram_size": 99}}),
        encoding="utf-8",
    )
    assert infer._read_decode_overrides(str(bad_dir)) == {}

    plain_dir = tmp_path / "GENERAL"
    plain_dir.mkdir()
    (plain_dir / "scribinai_meta.json").write_text(json.dumps({"doctor_id": "GENERAL"}), encoding="utf-8")
    assert infer._read_decode_overrides(str(plain_dir)) == {}

    seen_kw = {}

    class FakeFW:
        def transcribe(self, audio, temperature=0.0, patience=1.0, repetition_penalty=1.05, **kw):
            seen_kw.update({"temperature": temperature, "patience": patience, "repetition_penalty": repetition_penalty, **kw})
            return [], None

    eng = infer.TranscriberEngine(models_root=tmp_path)
    params = {"temperature", "patience", "repetition_penalty", "no_speech_threshold", "log_prob_threshold", "compression_ratio_threshold"}

    # With overrides + default beam_size=None (DC-22089_v4_dora)
    loaded_v4 = infer._LoadedBackend(
        backend="ct2", source=str(meta_dir), device="cpu", compute_type="int8_float16", model=FakeFW(),
        transcribe_params=params, decode_overrides=parsed,
    )
    eng._transcribe_chunk_with_words(loaded_v4, infer.np.zeros(1600, dtype=infer.np.float32), word_timestamps=False)
    assert seen_kw["temperature"] == (0.0, 0.2, 0.4)
    assert seen_kw["repetition_penalty"] == 1.0
    assert seen_kw["beam_size"] == 3
    assert seen_kw["patience"] == 1.5
    assert seen_kw["no_repeat_ngram_size"] == 5

    # Explicit beam_size overrides metadata default
    seen_kw.clear()
    eng._transcribe_chunk_with_words(loaded_v4, infer.np.zeros(1600, dtype=infer.np.float32), beam_size=2, word_timestamps=False)
    assert seen_kw["beam_size"] == 2

    # Without overrides (GENERAL default unchanged)
    seen_kw.clear()
    loaded_gen = infer._LoadedBackend(
        backend="ct2", source=str(plain_dir), device="cpu", compute_type="float16", model=FakeFW(),
        transcribe_params=params, decode_overrides={},
    )
    eng._transcribe_chunk_with_words(loaded_gen, infer.np.zeros(1600, dtype=infer.np.float32), word_timestamps=False)
    assert seen_kw["temperature"] == 0.0
    assert seen_kw["repetition_penalty"] == 1.05
    assert seen_kw["beam_size"] == 5
    assert seen_kw["patience"] == 1.0
    assert seen_kw["no_repeat_ngram_size"] == 5


def test_mixed_compute_type_coexistence_in_gpu_cache(tmp_path, monkeypatch):
    """GENERAL_v2 (int8_bfloat16) and DC-22089_v4_dora (int8_float16) must coexist independently."""
    for doc, overrides in (
        (
            "GENERAL_v2",
            {
                "compute_type": "int8_bfloat16",
                "beam_size": 3,
                "no_repeat_ngram_size": 6,
                "patience": 1.5,
                "temperature": [0.0, 0.2, 0.4],
                "repetition_penalty": 1.0,
                "without_timestamps": True,
                "word_timestamps": False,
            },
        ),
        (
            "DC-22089_v4_dora",
            {
                "compute_type": "int8_float16",
                "beam_size": 3,
                "no_repeat_ngram_size": 5,
                "patience": 1.0,
                "temperature": [0.0, 0.2, 0.4],
                "repetition_penalty": 1.0,
            },
        ),
    ):
        d = tmp_path / "ct2" / doc
        d.mkdir(parents=True)
        (d / "model.bin").write_bytes(b"weights")
        (d / "scribinai_meta.json").write_text(
            json.dumps({"doctor_id": doc, "decode_overrides": overrides}),
            encoding="utf-8",
        )

    init_calls = []

    class FakeWhisperModel:
        def __init__(self, source, **kwargs):
            init_calls.append((Path(source).name, kwargs.get("compute_type")))

        def transcribe(self, audio, **kwargs):
            return [], None

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setattr(infer, "ensure_ct2_alignment_heads", lambda *a, **kw: False)
    monkeypatch.setattr(infer, "ct2_has_alignment_heads", lambda *a, **kw: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: types.SimpleNamespace(total_memory=24 * 1024**3),
    )

    eng = infer.TranscriberEngine(models_root=tmp_path)
    loaded_g = eng._load_backend("GENERAL_v2", allow_base_fallback=False)
    loaded_d = eng._load_backend("DC-22089_v4_dora", allow_base_fallback=False)

    assert len(eng._cache) == 2
    assert init_calls == [("GENERAL_v2", "int8_bfloat16"), ("DC-22089_v4_dora", "int8_float16")]
    assert loaded_g.compute_type == "int8_bfloat16"
    assert loaded_g.decode_overrides["no_repeat_ngram_size"] == 6
    assert loaded_g.decode_overrides["patience"] == 1.5
    assert loaded_g.decode_overrides["without_timestamps"] is True
    assert loaded_g.decode_overrides["word_timestamps"] is False
    assert loaded_d.compute_type == "int8_float16"
    assert loaded_d.decode_overrides["no_repeat_ngram_size"] == 5
    assert loaded_d.decode_overrides["patience"] == 1.0


def test_avg_logprob_fallback_flags_low_conf_and_triggers_nbest(tmp_path, monkeypatch):
    """When without_timestamps=True leaves words=[], avg_logprob < -0.55 must still feed Smart Review & N-best."""
    monkeypatch.setattr(infer, "decode_audio_16k", lambda _: np.ones(16000 * 6, dtype="float32"))
    monkeypatch.setattr(infer, "vad_chunk_audio", lambda audio, vad_model=None: [(0.0, 3.0), (3.0, 6.0)])

    call_idx = {"i": 0}
    nbest_calls = []

    class FakeFW:
        def transcribe(self, audio, **kw):
            i = call_idx["i"]
            call_idx["i"] += 1
            if i == 0:
                return [types.SimpleNamespace(text="Patient takes Lisinopril.", words=[], avg_logprob=-0.12)], None
            return [types.SimpleNamespace(text="Denies sever radiculopaty.", words=[], avg_logprob=-0.85)], None

    eng = infer.TranscriberEngine(models_root=tmp_path)
    loaded = infer._LoadedBackend(
        backend="ct2",
        source=str(tmp_path / "ct2" / "GENERAL_v2"),
        device="cpu",
        compute_type="int8_bfloat16",
        model=FakeFW(),
        supports_word_timestamps=True,
        transcribe_params={"without_timestamps", "temperature", "patience", "repetition_penalty"},
        decode_overrides={"without_timestamps": True, "beam_size": 3, "no_repeat_ngram_size": 6, "repetition_penalty": 1.0},
        doctor_id="GENERAL_v2",
    )
    monkeypatch.setattr(eng, "_load_backend", lambda doc_id, allow_base_fallback=False: loaded)
    monkeypatch.setattr(
        eng,
        "_extract_ct2_nbest",
        lambda loaded_arg, clip_arg, **kw: (
            nbest_calls.append(True)
            or [{"text": "Denies severe radiculopathy.", "score": -0.4}]
        ),
    )

    res = eng.transcribe_file(tmp_path / "clip.wav", doctor_id="GENERAL_v2", apply_postprocess=False)
    assert len(nbest_calls) == 1
    assert len(res["n_best_segments"]) == 1
    assert res["n_best_segments"][0]["segment_index"] == 1
    assert res["n_best_segments"][0]["avg_logprob"] == -0.85
    assert res["n_best_segments"][0]["alternatives"][0]["text"] == "Denies severe radiculopathy."
    assert len(res["low_conf_spans"]) == 1
    assert res["low_conf_spans"][0]["scope"] == "segment"
    assert res["low_conf_spans"][0]["segment_index"] == 1
    assert res["low_conf_spans"][0]["word"] == "Denies sever radiculopaty."
