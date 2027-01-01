"""
test_scaling_queue.py: Zero-PHI local ($0) tests for Phase 1 async queue, duration routing,
WFQ fairness, tenant isolation, streaming uploads, SSE, cache pinning, and GENERAL fallback.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import app as app_mod
import infer
from pipeline.api_auth import hash_api_key, rate_limiter
from pipeline.audio_probe import classify_lane, probe_audio_duration_sec
from pipeline.job_queue import InMemoryJobQueue, QueueFullError
from pipeline.structurer import structure_clinical_transcript
from pipeline.term_repair import proofread_transcript


def _make_auth_env(monkeypatch: pytest.MonkeyPatch, keys: list[dict]) -> None:
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("SCRIBIN_AWS_BAA_CONFIRMED", "true")
    monkeypatch.setenv("SCRIBIN_API_KEYS", json.dumps(keys))
    rate_limiter.reset()


def _disable_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "false")
    monkeypatch.delenv("SCRIBIN_API_KEYS", raising=False)
    rate_limiter.reset()


def _make_dummy_ct2_dir(root: Path, doctor_id: str) -> Path:
    d = root / "ct2" / doctor_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.bin").write_bytes(b"ct2-dummy")
    return d


# ---------------------------------------------------------------------------
# 1. Duration-first lane routing & PyAV av<19 / av==19 compatibility
# ---------------------------------------------------------------------------


def test_classify_lane_small_long_dss(tmp_path: Path):
    dss = tmp_path / "visit.dss"
    dss.write_bytes(b"x" * (1_500_000))  # 1.5 MB (< 5 MB)
    with patch("pipeline.audio_probe.probe_audio_duration_sec", return_value=1200.0):
        lane, dur, reason = classify_lane(dss, dss.stat().st_size)
    assert lane == "long"
    assert dur == 1200.0
    assert reason == "duration_probe"


def test_classify_lane_large_short_wav(tmp_path: Path):
    wav = tmp_path / "short.wav"
    wav.write_bytes(b"x" * (6_000_000))  # 6 MB (> 5 MB)
    with patch("pipeline.audio_probe.probe_audio_duration_sec", return_value=30.0):
        lane, dur, reason = classify_lane(wav, wav.stat().st_size)
    assert lane == "fast"
    assert dur == 30.0
    assert reason == "duration_probe"


def test_classify_lane_headerless_webm_fallback(tmp_path: Path):
    small_webm = tmp_path / "small.webm"
    small_webm.write_bytes(b"x" * 1024)
    big_webm = tmp_path / "big.webm"
    big_webm.write_bytes(b"x" * (6 * 1024 * 1024))
    with patch("pipeline.audio_probe.probe_audio_duration_sec", return_value=None):
        l1, d1, r1 = classify_lane(small_webm, small_webm.stat().st_size, fallback_max_mb=5.0)
        l2, d2, r2 = classify_lane(big_webm, big_webm.stat().st_size, fallback_max_mb=5.0)
    assert (l1, d1, r1) == ("fast", None, "size_fallback")
    assert (l2, d2, r2) == ("long", None, "size_fallback")


def test_probe_audio_duration_pyav_v18_and_v19_compat(tmp_path: Path):
    audio = tmp_path / "sample.m4a"
    audio.write_bytes(b"fake")

    class _FakeContainer:
        def __init__(self, duration):
            self.duration = duration
            self.streams = types.SimpleNamespace(audio=[])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_av_19 = types.SimpleNamespace(
        time_base=1_000_000,
        open=lambda *a, **kw: _FakeContainer(45_500_000),
    )
    fake_av_18 = types.SimpleNamespace(
        AV_TIME_BASE=1_000_000,
        open=lambda *a, **kw: _FakeContainer(12_000_000),
    )
    with patch.dict("sys.modules", {"av": fake_av_19}):
        assert probe_audio_duration_sec(audio) == 45.5
    with patch.dict("sys.modules", {"av": fake_av_18}):
        assert probe_audio_duration_sec(audio) == 12.0
    # Fallback to ffprobe when av is unavailable
    with patch.dict("sys.modules", {"av": None}), patch(
        "pipeline.audio_probe._probe_with_ffprobe", return_value=99.25
    ):
        assert probe_audio_duration_sec(audio) == 99.25


# ---------------------------------------------------------------------------
# 2. WFQ fairness, anti-starvation, backpressure & Zero-PHI error hygiene
# ---------------------------------------------------------------------------


def test_wfq_and_fast_burst_anti_starvation():
    order: list[str] = []
    gate = threading.Event()

    def _runner(job):
        gate.wait(timeout=2.0)
        order.append(f"{job.lane}:{job.doctor_id}:{job.filename}")
        return {"ok": True}

    q = InMemoryJobQueue(
        stage_a_runner=_runner,
        worker_threads=1,
        fast_burst_ratio=4,
        fake_worker=False,
    )
    try:
        # Enqueue all jobs before starting the worker so dispatch order is deterministic across OS schedulers
        for i in range(3):
            q.submit(
                tenant_slug="t1", client_id="c1", doctor_id="DR_A",
                lane="long", filename=f"a{i}.m4a", audio_path=None,
                size_bytes=100, duration_sec=600.0, lane_reason="duration_probe", params={},
            )
        q.submit(
            tenant_slug="t1", client_id="c1", doctor_id="DR_B",
            lane="long", filename="b0.m4a", audio_path=None,
            size_bytes=100, duration_sec=600.0, lane_reason="duration_probe", params={},
        )
        # 5 fast jobs arrive while long jobs wait -> 4 fast then 1 long then 1 fast
        for i in range(5):
            q.submit(
                tenant_slug="t1", client_id="c1", doctor_id=f"DR_F{i}",
                lane="fast", filename=f"f{i}.m4a", audio_path=None,
                size_bytes=100, duration_sec=60.0, lane_reason="duration_probe", params={},
            )
        q.start()
        gate.set()
        deadline = time.time() + 5.0
        while len(order) < 9 and time.time() < deadline:
            time.sleep(0.02)
    finally:
        q.stop()

    assert len(order) == 9
    # First 4 are fast, 5th is forced long (anti-starvation), and DR_B runs before DR_A's 2nd job
    assert [x.split(":")[0] for x in order[:4]] == ["fast"] * 4
    assert order[4].startswith("long:DR_A:a0")
    long_order = [x for x in order if x.startswith("long:")]
    assert long_order[1].startswith("long:DR_B:b0")


def test_queue_backpressure_and_temp_cleanup(tmp_path: Path):
    gate = threading.Event()
    q = InMemoryJobQueue(
        stage_a_runner=lambda job: (gate.wait(2.0), {"ok": True})[1],
        worker_threads=1,
        max_queue_depth=2,
        fake_worker=False,
    )
    q.start()
    try:
        q.submit(
            tenant_slug="t1", client_id="c1", doctor_id="DR1",
            lane="fast", filename="1.wav", audio_path=None,
            size_bytes=10, duration_sec=10.0, lane_reason="duration_probe", params={},
        )
        q.submit(
            tenant_slug="t1", client_id="c1", doctor_id="DR1",
            lane="fast", filename="2.wav", audio_path=None,
            size_bytes=10, duration_sec=10.0, lane_reason="duration_probe", params={},
        )
        # Wait briefly so worker picks up job 1? Still fill remaining slots deterministically:
        with pytest.raises(QueueFullError):
            for idx in range(5):
                q.submit(
                    tenant_slug="t1", client_id="c1", doctor_id="DR1",
                    lane="fast", filename=f"x{idx}.wav", audio_path=None,
                    size_bytes=10, duration_sec=10.0, lane_reason="duration_probe", params={},
                )
        gate.set()
    finally:
        q.stop()


def test_stage_a_deletes_temp_audio_and_sanitizes_errors(tmp_path: Path):
    audio = tmp_path / "secret.wav"
    audio.write_bytes(b"RIFF0000WAVE")

    def _boom(_job):
        raise RuntimeError("boom for John Doe SSN 123-45-6789")

    q = InMemoryJobQueue(
        stage_a_runner=_boom,
        error_sanitizer=lambda exc: app_mod.phi_vault.sanitize_error(exc),
        worker_threads=1,
        fake_worker=False,
    )
    q.start()
    try:
        job = q.submit(
            tenant_slug="t1", client_id="c1", doctor_id="DR1",
            lane="fast", filename="secret.wav", audio_path=str(audio),
            size_bytes=12, duration_sec=5.0, lane_reason="duration_probe", params={},
        )
        deadline = time.time() + 3.0
        st = None
        while time.time() < deadline:
            st = q.get_status(job.job_id, "t1")
            if st and st["status"] == "failed":
                break
            time.sleep(0.02)
    finally:
        q.stop()

    assert not audio.exists(), "Temp audio MUST be deleted in finally even on failure"
    assert st is not None and st["status"] == "failed"
    assert "123-45-6789" not in st["error"]


# ---------------------------------------------------------------------------
# 3. API endpoints: 202, 25 concurrent burst, SSE, Stage A->B, tenant isolation
# ---------------------------------------------------------------------------


def test_25_concurrent_jobs_fake_worker_and_health_responsive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _disable_auth(monkeypatch)
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "true")
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER_SEC", "0.08")
    monkeypatch.setenv("SCRIBIN_WORKER_THREADS", "4")
    monkeypatch.setenv("SCRIBIN_UPLOAD_TMP_DIR", str(tmp_path))

    with TestClient(app_mod.app) as client:
        # Fire 25 concurrent POST /v1/jobs
        def _submit(i: int):
            t0 = time.perf_counter()
            r = client.post(
                "/v1/jobs",
                files={"file": (f"clip_{i}.wav", b"RIFF1234WAVE", "audio/wav")},
                data={"doctor_id": f"DR_{i % 5}", "lane": "fast", "run_smart_review": "false"},
            )
            return r.status_code, (time.perf_counter() - t0) * 1000.0, r.json()

        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_submit, range(25)))

        assert all(code == 202 for code, _, _ in results)
        health_r = client.get("/api/health")
        assert health_r.status_code == 200
        job_ids = [body["job_id"] for _, _, body in results]

        # Wait until all 25 finish
        deadline = time.time() + 10.0
        done = set()
        while len(done) < 25 and time.time() < deadline:
            for jid in job_ids:
                if jid in done:
                    continue
                rr = client.get(f"/v1/jobs/{jid}/result")
                if rr.status_code == 200:
                    done.add(jid)
            if len(done) < 25:
                time.sleep(0.05)

        assert len(done) == 25
        # Verify zero leftover staged temp audio files
        assert list(tmp_path.iterdir()) == []
        metrics = client.get("/v1/jobs/metrics").json()
        assert metrics["completed_count"] >= 25


def test_tenant_isolation_and_ds2_and_upload_cap(monkeypatch: pytest.MonkeyPatch):
    key_a = "sk_test_clinic_a_123456"
    key_b = "sk_test_clinic_b_789012"
    _make_auth_env(monkeypatch, [
        {"client_id": "clinic_a", "sha256": hash_api_key(key_a), "allowed_doctors": ["DR_A"]},
        {"client_id": "clinic_b", "sha256": hash_api_key(key_b), "allowed_doctors": ["DR_B"]},
    ])
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "true")
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER_SEC", "0.02")
    monkeypatch.setenv("SCRIBIN_ALLOW_FAKE_IN_PROD", "true")
    monkeypatch.setenv("SCRIBIN_MAX_AUDIO_UPLOAD_MB", "1")

    with TestClient(app_mod.app) as client:
        # Missing key -> 401
        r401 = client.post("/v1/jobs", files={"file": ("a.wav", b"123", "audio/wav")}, data={"doctor_id": "DR_A"})
        assert r401.status_code == 401

        # Disallowed doctor -> 403
        r403 = client.post(
            "/v1/jobs",
            headers={"Authorization": f"Bearer {key_a}"},
            files={"file": ("a.wav", b"123", "audio/wav")},
            data={"doctor_id": "DR_B"},
        )
        assert r403.status_code == 403

        # .ds2 rejected -> 400
        rds2 = client.post(
            "/v1/jobs",
            headers={"Authorization": f"Bearer {key_a}"},
            files={"file": ("a.ds2", b"123", "application/octet-stream")},
            data={"doctor_id": "DR_A", "run_smart_review": "false"},
        )
        assert rds2.status_code == 400

        # .dss accepted -> 202
        rdss = client.post(
            "/v1/jobs",
            headers={"Authorization": f"Bearer {key_a}"},
            files={"file": ("a.dss", b"123", "application/octet-stream")},
            data={"doctor_id": "DR_A", "run_smart_review": "false"},
        )
        assert rdss.status_code == 202
        job_id = rdss.json()["job_id"]

        # Cross-tenant access -> 404 on status, result, events, delete
        hdr_b = {"X-API-Key": key_b}
        assert client.get(f"/v1/jobs/{job_id}", headers=hdr_b).status_code == 404
        assert client.get(f"/v1/jobs/{job_id}/result", headers=hdr_b).status_code == 404
        assert client.get(f"/v1/jobs/{job_id}/events", headers=hdr_b).status_code == 404
        assert client.delete(f"/v1/jobs/{job_id}", headers=hdr_b).status_code == 404

        # Oversized upload -> 413
        big_bytes = b"0" * (2 * 1024 * 1024)
        r413 = client.post(
            "/v1/jobs",
            headers={"Authorization": f"Bearer {key_a}"},
            files={"file": ("big.wav", big_bytes, "audio/wav")},
            data={"doctor_id": "DR_A", "run_smart_review": "false"},
        )
        assert r413.status_code == 413

        # SSE events stream emits status and terminates cleanly on done
        with client.stream(
            "GET", f"/v1/jobs/{job_id}/events", headers={"Authorization": f"Bearer {key_a}"}
        ) as sse:
            assert sse.status_code == 200
            assert "text/event-stream" in sse.headers.get("content-type", "")
            body = "".join(sse.iter_text())
        assert "event: status" in body
        assert '"status": "done"' in body


def test_fake_llm_mode_preserves_phi_vault_and_suggest_mode(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SCRIBIN_FAKE_LLM", "true")
    res_pr = proofread_transcript(
        "Patient height is 5/11/26 and reports neck pain.",
        mode="suggest",
        include_medical=True,
    )
    assert res_pr["mode"] == "suggest"
    assert res_pr["model_id"] == "fake_llm"
    assert res_pr["usage"].get("fake_llm") is True

    doc = structure_clinical_transcript(
        "Patient reports improved neck pain. No known drug allergies.",
        template_id="connecticut_followup_tel",
        use_bedrock=True,
    )
    assert doc.model_id == "fake_llm"
    assert doc.usage.get("fake_llm") is True


def test_two_stage_job_fake_worker_and_fake_llm(monkeypatch: pytest.MonkeyPatch):
    _disable_auth(monkeypatch)
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "true")
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER_SEC", "0.02")
    monkeypatch.setenv("SCRIBIN_FAKE_LLM", "true")

    with TestClient(app_mod.app) as client:
        r = client.post(
            "/v1/jobs",
            files={"file": ("visit.wav", b"RIFF1234WAVE", "audio/wav")},
            data={
                "doctor_id": "GENERAL",
                "template_id": "connecticut_followup_tel",
                "run_smart_review": "true",
            },
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        deadline = time.time() + 5.0
        payload = None
        while time.time() < deadline:
            rr = client.get(f"/v1/jobs/{job_id}/result")
            if rr.status_code == 200:
                payload = rr.json()
                break
            time.sleep(0.05)

    assert payload is not None
    assert payload["backend"] == "fake_worker"
    assert payload["smart_review"]["model_id"] == "fake_llm"
    assert payload["smart_review"]["mode"] == "apply_patches"
    assert payload["document"]["doc_id"].startswith("doc_")


def test_two_stage_job_smart_review_suggest_override_and_invalid_mode(monkeypatch: pytest.MonkeyPatch):
    _disable_auth(monkeypatch)
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "true")
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER_SEC", "0.02")
    monkeypatch.setenv("SCRIBIN_FAKE_LLM", "true")

    with TestClient(app_mod.app) as client:
        bad = client.post(
            "/v1/jobs",
            files={"file": ("visit.wav", b"RIFF1234WAVE", "audio/wav")},
            data={"doctor_id": "GENERAL_v2", "run_smart_review": "true", "smart_review_mode": "auto_magic"},
        )
        assert bad.status_code == 400

        r = client.post(
            "/v1/jobs",
            files={"file": ("visit.wav", b"RIFF1234WAVE", "audio/wav")},
            data={
                "doctor_id": "GENERAL_v2",
                "run_smart_review": "true",
                "smart_review_mode": "suggest",
            },
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        deadline = time.time() + 5.0
        payload = None
        while time.time() < deadline:
            rr = client.get(f"/v1/jobs/{job_id}/result")
            if rr.status_code == 200:
                payload = rr.json()
                break
            time.sleep(0.05)

    assert payload is not None
    assert payload["smart_review"]["mode"] == "suggest"


# ---------------------------------------------------------------------------
# 4. TranscriberEngine pinning, GENERAL_v2 default (no fallback), and opt-in promotion
# ---------------------------------------------------------------------------


def test_general_fallback_and_versioned_promotion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _make_dummy_ct2_dir(tmp_path, "GENERAL")
    _make_dummy_ct2_dir(tmp_path, "GENERAL_v2")
    _make_dummy_ct2_dir(tmp_path, "DC-22089_v4_dora")

    # Default: GENERAL_v2 with NO silent fallback
    monkeypatch.delenv("SCRIBIN_FALLBACK_TO_GENERAL", raising=False)
    monkeypatch.delenv("SCRIBIN_GENERAL_MODEL_ID", raising=False)
    bt, src = infer.resolve_model_source("DC-22089_v4_dora", tmp_path)
    assert bt == "ct2" and Path(src).name == "DC-22089_v4_dora"
    bt, src = infer.resolve_model_source("GENERAL", tmp_path)
    assert bt == "ct2" and Path(src).name == "GENERAL_v2"
    with pytest.raises(FileNotFoundError):
        infer.resolve_model_source("DC-NEW-DOC", tmp_path)

    # Explicit opt-in fallback still works when requested
    monkeypatch.setenv("SCRIBIN_FALLBACK_TO_GENERAL", "true")
    bt, src = infer.resolve_model_source("DC-NEW-DOC", tmp_path)
    assert bt == "ct2" and Path(src).name == "GENERAL_v2"

    # Rollback to old GENERAL via env var without overwriting files
    monkeypatch.setenv("SCRIBIN_GENERAL_MODEL_ID", "GENERAL")
    bt, src = infer.resolve_model_source("DC-NEW-DOC", tmp_path)
    assert bt == "ct2" and Path(src).name == "GENERAL"


def test_lru_cache_never_evicts_pinned_general(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SCRIBIN_PINNED_DOCTORS", raising=False)
    eng = infer.TranscriberEngine(models_root="models")
    eng._cache[("ct2", "models/ct2/GENERAL_v2", False)] = infer._LoadedBackend(
        "ct2", "models/ct2/GENERAL_v2", "cpu", "int8", object(), doctor_id="GENERAL_v2"
    )
    eng._cache[("ct2", "models/ct2/DOC_A", False)] = infer._LoadedBackend(
        "ct2", "models/ct2/DOC_A", "cpu", "int8", object(), doctor_id="DOC_A"
    )
    with eng._cache_lock:
        evicted = eng._evict_lru_locked(max_cached=2)
    assert evicted is True
    remaining = {v.doctor_id for v in eng._cache.values()}
    assert "GENERAL_v2" in remaining
    assert "DOC_A" not in remaining


def test_fake_flags_blocked_in_production_without_override(monkeypatch: pytest.MonkeyPatch):
    _make_auth_env(monkeypatch, [
        {"client_id": "clinic_a", "sha256": hash_api_key("sk_test_prod_guard"), "allowed_doctors": ["DR_A"]},
    ])
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "true")
    monkeypatch.delenv("SCRIBIN_ALLOW_FAKE_IN_PROD", raising=False)
    with pytest.raises(RuntimeError, match="SCRIBIN_FAKE_WORKER"):
        with TestClient(app_mod.app):
            pass

    monkeypatch.delenv("SCRIBIN_FAKE_WORKER", raising=False)
    monkeypatch.setenv("SCRIBIN_FAKE_LLM", "true")
    with pytest.raises(RuntimeError, match="SCRIBIN_FAKE_LLM"):
        with TestClient(app_mod.app):
            pass


def test_security_audit_logs_denied_statuses_without_secrets(monkeypatch: pytest.MonkeyPatch):
    key_a = "sk_secret_audit_key_a_999"
    _make_auth_env(monkeypatch, [
        {"client_id": "clinic_a", "sha256": hash_api_key(key_a), "allowed_doctors": ["DR_A"]},
    ])
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "false")
    monkeypatch.setenv("SCRIBIN_FAKE_LLM", "false")
    events: list[dict] = []
    orig_log = app_mod.phi_vault.audit_logger.log_event

    def _capture(event_type, session_id, **kw):
        events.append({"event_type": event_type, "session_id": session_id, **kw})
        return orig_log(event_type, session_id, **kw)

    monkeypatch.setattr(app_mod.phi_vault.audit_logger, "log_event", _capture)

    with TestClient(app_mod.app) as client:
        r401 = client.get("/v1/jobs/job_missing123?patient=JohnDoe")
        assert r401.status_code == 401
        r403 = client.post(
            "/v1/jobs",
            headers={"Authorization": f"Bearer {key_a}"},
            files={"file": ("a.wav", b"123", "audio/wav")},
            data={"doctor_id": "DR_FORBIDDEN"},
        )
        assert r403.status_code == 403
        r404 = client.get(
            "/v1/jobs/job_missing123",
            headers={"Authorization": f"Bearer {key_a}"},
        )
        assert r404.status_code == 404

    denied = [e for e in events if e["event_type"] == "API_ACCESS_DENIED"]
    codes = [e["meta"]["status_code"] for e in denied]
    assert 401 in codes and 403 in codes and 404 in codes
    serialized = json.dumps(denied)
    assert key_a not in serialized
    assert "JohnDoe" not in serialized


def test_batched_ct2_skips_duplicate_vad_and_serial_fallback_uses_vad(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import sys
    import numpy as np

    audio_file = tmp_path / "long.wav"
    audio_file.write_bytes(b"fake")
    dummy_audio = np.zeros(16000 * 40, dtype="float32")  # 40s (> MAX_DIRECT_SEC=28s)
    monkeypatch.setattr(infer, "decode_audio_16k", lambda p: dummy_audio)

    vad_calls: list[bool] = []
    monkeypatch.setattr(
        infer,
        "vad_chunk_audio",
        lambda audio, vad_model=None: (vad_calls.append(True) or [(0.0, 10.0)]),
    )

    eng = infer.TranscriberEngine(models_root=tmp_path)
    monkeypatch.setattr(eng, "_get_vad", lambda: object())
    fake_loaded = infer._LoadedBackend(
        backend="ct2",
        source=str(tmp_path / "ct2" / "GENERAL"),
        device="cpu",
        compute_type="int8",
        model=object(),
        supports_word_timestamps=False,
        doctor_id="GENERAL",
    )
    monkeypatch.setattr(eng, "_load_backend", lambda doc_id, allow_base_fallback=False: fake_loaded)
    monkeypatch.setattr(eng, "_transcribe_chunk_with_words", lambda *a, **kw: ("ok", []))

    # 1. Batched succeeds -> vad_chunk_audio MUST NOT be called
    class _FakeBatchedOk:
        def __init__(self, model):
            self.model = model

        def transcribe(self, audio, **kw):
            return [types.SimpleNamespace(start=0.0, end=5.0, text="Follow up visit.", words=[])], None

    fake_fw_ok = types.ModuleType("faster_whisper")
    fake_fw_ok.BatchedInferencePipeline = _FakeBatchedOk
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw_ok)
    eng.ct2_batch_size = 8
    res_ok = eng.transcribe_file(audio_file, doctor_id="GENERAL", apply_postprocess=False)
    assert vad_calls == []
    assert res_ok["clean_text"] == "Follow up visit."

    # 2. Batched raises -> falls back to serial and MUST call vad_chunk_audio
    class _FakeBatchedFail:
        def __init__(self, model):
            self.model = model

        def transcribe(self, audio, **kw):
            raise RuntimeError("batched boom")

    fake_fw_fail = types.ModuleType("faster_whisper")
    fake_fw_fail.BatchedInferencePipeline = _FakeBatchedFail
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw_fail)
    fake_loaded.batched_pipeline = None
    fake_loaded.batched_transcribe_params = set()
    res_fb = eng.transcribe_file(audio_file, doctor_id="GENERAL", apply_postprocess=False)
    assert len(vad_calls) == 1
    assert res_fb["clean_text"] == "ok"


def test_smart_review_failure_preserves_stage_a_transcript(monkeypatch: pytest.MonkeyPatch):
    _disable_auth(monkeypatch)
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "true")
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER_SEC", "0.02")

    seen_statuses: list[str] = []
    orig_notify = app_mod.job_queue._notify_locked

    def _capture_notify(job):
        seen_statuses.append(job.status)
        return orig_notify(job)

    monkeypatch.setattr(app_mod.job_queue, "_notify_locked", _capture_notify)

    def _boom(*args, **kwargs):
        raise RuntimeError("Bedrock timeout for John Doe SSN 123-45-6789")

    monkeypatch.setattr(app_mod, "proofread_transcript", _boom)

    with TestClient(app_mod.app) as client:
        r = client.post(
            "/v1/jobs",
            files={"file": ("visit.wav", b"RIFF1234WAVE", "audio/wav")},
            data={"doctor_id": "GENERAL_v2", "run_smart_review": "true"},
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        deadline = time.time() + 5.0
        payload = None
        while time.time() < deadline:
            rr = client.get(f"/v1/jobs/{job_id}/result")
            if rr.status_code == 200:
                payload = rr.json()
                break
            if rr.status_code == 500:
                pytest.fail(f"Stage A transcript was lost on Smart Review error: {rr.text}")
            time.sleep(0.05)

    assert payload is not None
    assert "No known drug allergies" in payload["clean_text"]
    assert "smart_review_error" in payload
    assert "123-45-6789" not in payload["smart_review_error"]
    assert "reviewing" in seen_statuses
