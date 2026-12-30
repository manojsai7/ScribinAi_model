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


def test_splits_sonnet_smart_review_and_haiku_structuring_tokens(tmp_path: Path):
    meter = SQLiteUsageMeter(tmp_path / "split_usage.sqlite3")
    ok = record_completed_job(
        meter,
        job_id="job_split001",
        tenant_slug="clinic_split",
        doctor_id="GENERAL_v2",
        status="done",
        header_duration_sec=60.0,
        result={
            "audio_duration_sec": 62.5,
            "resolved_model_id": "GENERAL_v2",
            "smart_review": {
                "model_id": "us.anthropic.claude-sonnet-5-5",
                "usage": {"input_tokens": 1200, "output_tokens": 180},
            },
            "document": {
                "structured": {
                    "model_used": "us.anthropic.claude-haiku-5-5",
                    "usage": {"input_tokens": 800, "output_tokens": 420},
                }
            },
        },
        stage_b_used=True,
    )
    assert ok is True
    s = meter.summarize_tenant("clinic_split")
    assert s["bedrock_tokens_in"] == 2000
    assert s["bedrock_tokens_out"] == 600
    assert s["smart_review_tokens_in"] == 1200
    assert s["smart_review_tokens_out"] == 180
    assert s["structuring_tokens_in"] == 800
    assert s["structuring_tokens_out"] == 420


def test_dynamodb_usage_meter_is_idempotent_with_conditional_put():
    from pipeline.usage_meter import DynamoDBUsageMeter

    seen = {}

    class _ConditionalCheckFailed(Exception):
        pass

    _ConditionalCheckFailed.__name__ = "ConditionalCheckFailedException"

    class _FakeTable:
        def put_item(self, Item, ConditionExpression):
            assert ConditionExpression == "attribute_not_exists(job_id)"
            if Item["job_id"] in seen:
                raise _ConditionalCheckFailed("exists")
            seen[Item["job_id"]] = Item

        def query(self, **kwargs):
            matching = [v for v in seen.values() if v["tenant_slug"] == kwargs["ExpressionAttributeValues"][":t"]]
            start = int(kwargs.get("ExclusiveStartKey", {}).get("offset", 0))
            if len(matching) > 1 and start == 0:
                return {"Items": matching[:1], "LastEvaluatedKey": {"offset": 1}}
            return {"Items": matching[start:]}

    meter = DynamoDBUsageMeter("scribin-usage", table_resource=_FakeTable())
    ev = UsageEvent(
        job_id="job_ddb_1",
        recorded_at="2026-12-30T10:00:00+00:00",
        tenant_slug="clinic_ddb",
        doctor_id="GENERAL_v2",
        audio_duration_sec=120.0,
        duration_source="decoded_stage_a",
        resolved_model_id="GENERAL_v2",
        stage_b_used=True,
        bedrock_tokens_in=1500,
        bedrock_tokens_out=400,
        sr_model_id="us.anthropic.claude-sonnet-5-5",
        sr_tokens_in=1000,
        sr_tokens_out=150,
        struct_model_id="us.anthropic.claude-haiku-5-5",
        struct_tokens_in=500,
        struct_tokens_out=250,
    )
    ev2 = UsageEvent(
        job_id="job_ddb_2",
        recorded_at="2026-12-30T10:05:00+00:00",
        tenant_slug="clinic_ddb",
        doctor_id="GENERAL_v2",
        audio_duration_sec=60.0,
        duration_source="decoded_stage_a",
        resolved_model_id="GENERAL_v2",
        stage_b_used=False,
        bedrock_tokens_in=0,
        bedrock_tokens_out=0,
    )
    assert meter.record_event(ev) is True
    assert meter.record_event(ev) is False
    assert meter.record_event(ev2) is True
    s = meter.summarize_tenant("clinic_ddb")
    assert s["completed_jobs"] == 2
    assert s["audio_duration_sec"] == 180.0
    assert s["smart_review_tokens_in"] == 1000
    assert s["structuring_tokens_in"] == 500


def test_sqlite_auto_migrates_legacy_schema(tmp_path: Path):
    db_path = tmp_path / "legacy.sqlite3"
    from contextlib import closing
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            """
            CREATE TABLE usage_events (
                job_id TEXT PRIMARY KEY, recorded_at TEXT NOT NULL,
                tenant_slug TEXT NOT NULL, doctor_id TEXT NOT NULL,
                audio_duration_sec REAL NOT NULL, duration_source TEXT NOT NULL,
                resolved_model_id TEXT NOT NULL, stage_b_used INTEGER NOT NULL DEFAULT 0,
                bedrock_tokens_in INTEGER NOT NULL DEFAULT 0,
                bedrock_tokens_out INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL
            )
            """
        )
        conn.commit()
    meter = SQLiteUsageMeter(db_path)
    ev = UsageEvent(
        job_id="job_mig_1",
        recorded_at="2026-12-30T11:00:00+00:00",
        tenant_slug="clinic_mig",
        doctor_id="GENERAL_v2",
        audio_duration_sec=30.0,
        duration_source="decoded_stage_a",
        resolved_model_id="GENERAL_v2",
        stage_b_used=True,
        sr_tokens_in=200,
        struct_tokens_in=100,
        bedrock_tokens_in=300,
    )
    assert meter.record_event(ev) is True
    s = meter.summarize_tenant("clinic_mig")
    assert s["smart_review_tokens_in"] == 200
    assert s["structuring_tokens_in"] == 100
