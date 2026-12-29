"""
test_usage_meter.py: Zero-PHI unit tests for idempotent usage metering (SQLite dev backend).
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from pipeline.job_queue import InMemoryJobQueue
from pipeline.usage_meter import (
    SQLiteUsageMeter,
    UsageEvent,
    record_completed_job,
    resolve_billing_duration,
)


def test_prefers_decoded_stage_a_duration_over_header_probe():
    assert resolve_billing_duration(123.456, 120.0) == (123.46, "decoded_stage_a")
    assert resolve_billing_duration(None, 42.5) == (42.5, "header_probe")
    assert resolve_billing_duration(0.0, 18.2) == (18.2, "header_probe")
    assert resolve_billing_duration(None, None) == (0.0, "unknown")


def test_idempotent_insert_and_only_bills_done(tmp_path: Path):
    meter = SQLiteUsageMeter(tmp_path / "usage.sqlite3")
    ev_done = UsageEvent(
        job_id="job_abc123",
        recorded_at="2026-12-29T06:00:00+00:00",
        tenant_slug="clinic_a_11111111",
        doctor_id="DR_01",
        audio_duration_sec=180.0,
        duration_source="decoded_stage_a",
        resolved_model_id="GENERAL_v2",
        stage_b_used=True,
        bedrock_tokens_in=2500,
        bedrock_tokens_out=600,
        status="done",
    )
    ev_dup = UsageEvent(**{**ev_done.__dict__, "audio_duration_sec": 999.0})
    ev_failed = UsageEvent(**{**ev_done.__dict__, "job_id": "job_fail001", "status": "failed"})
    ev_cancelled = UsageEvent(**{**ev_done.__dict__, "job_id": "job_canc001", "status": "cancelled"})

    assert meter.record_event(ev_done) is True
    assert meter.record_event(ev_dup) is False
    assert meter.record_event(ev_failed) is False
    assert meter.record_event(ev_cancelled) is False

    summary = meter.summarize_tenant("clinic_a_11111111", "2026-12")
    assert summary["completed_jobs"] == 1
    assert summary["audio_duration_sec"] == 180.0
    assert summary["audio_minutes"] == 3.0
    assert summary["stage_b_jobs"] == 1
    assert summary["bedrock_tokens_in"] == 2500
    assert summary["bedrock_tokens_out"] == 600
    from contextlib import closing
    with closing(sqlite3.connect(str(tmp_path / "usage.sqlite3"))) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"


def test_non_fatal_write_failure_does_not_raise():
    class _BrokenMeter:
        def record_event(self, event: UsageEvent) -> bool:
            raise sqlite3.OperationalError("disk full")

        def summarize_tenant(self, tenant_slug: str, month_prefix=None):
            return {}

    ok = record_completed_job(
        _BrokenMeter(),
        job_id="job_err001",
        tenant_slug="clinic_a",
        doctor_id="DR_01",
        status="done",
        header_duration_sec=10.0,
        result={"audio_duration_sec": 12.5, "resolved_model_id": "GENERAL_v2"},
    )
    assert ok is False


def test_queue_emits_single_row_for_stage_a_plus_b_and_skips_failed(tmp_path: Path):
    meter = SQLiteUsageMeter(tmp_path / "queue_usage.sqlite3")

    def _stage_a(job):
        if job.filename == "fail.wav":
            raise RuntimeError("boom")
        return {"audio_duration_sec": 95.0, "resolved_model_id": "GENERAL_v2", "clean_text": "Ok."}

    def _stage_b(job, stage_a_res):
        return {"document": {"structured": {"usage": {"inputTokens": 300, "outputTokens": 120}}}}

    def _on_done(job, result):
        record_completed_job(
            meter,
            job_id=job.job_id,
            tenant_slug=job.tenant_slug,
            doctor_id=job.doctor_id,
            status="done",
            header_duration_sec=None,  # simulates headerless .webm
            result=result,
            stage_b_used=bool(job.stage_b_params),
        )

    q = InMemoryJobQueue(
        stage_a_runner=_stage_a,
        stage_b_runner=_stage_b,
        on_job_done=_on_done,
        worker_threads=1,
        stage_b_threads=1,
        fake_worker=False,
    )
    q.start()
    try:
        j_ok = q.submit(
            tenant_slug="clinic_x",
            client_id="cx",
            doctor_id="DR_07",
            lane="fast",
            filename="headerless.webm",
            audio_path=None,
            size_bytes=5000,
            duration_sec=None,
            lane_reason="size_fallback",
            params={},
            stage_b_params={"template_id": "connecticut_followup_tel"},
        )
        j_fail = q.submit(
            tenant_slug="clinic_x",
            client_id="cx",
            doctor_id="DR_07",
            lane="fast",
            filename="fail.wav",
            audio_path=None,
            size_bytes=1000,
            duration_sec=10.0,
            lane_reason="duration_probe",
            params={},
        )
        deadline = time.time() + 5.0
        while time.time() < deadline:
            s1 = q.get_status(j_ok.job_id, "clinic_x")
            s2 = q.get_status(j_fail.job_id, "clinic_x")
            if s1 and s2 and s1["status"] == "done" and s2["status"] == "failed":
                break
            time.sleep(0.02)
    finally:
        q.stop()

    summary = meter.summarize_tenant("clinic_x")
    assert summary["completed_jobs"] == 1
    assert summary["audio_duration_sec"] == 95.0
    assert summary["stage_b_jobs"] == 1
    assert summary["bedrock_tokens_in"] == 300
    assert summary["bedrock_tokens_out"] == 120


def test_extracts_snake_case_bedrock_tokens_from_production_shape(tmp_path: Path):
    meter = SQLiteUsageMeter(tmp_path / "snake_usage.sqlite3")
    ok = record_completed_job(
        meter,
        job_id="job_snake001",
        tenant_slug="clinic_s",
        doctor_id="GENERAL_v2",
        status="done",
        header_duration_sec=30.0,
        result={
            "audio_duration_sec": 32.0,
            "resolved_model_id": "GENERAL_v2",
            "smart_review": {"usage": {"input_tokens": 1100, "output_tokens": 210}},
            "document": {"structured": {"usage": {"input_tokens": 900, "output_tokens": 340}}},
        },
        stage_b_used=True,
    )
    assert ok is True
    summary = meter.summarize_tenant("clinic_s")
    assert summary["bedrock_tokens_in"] == 2000
    assert summary["bedrock_tokens_out"] == 550
