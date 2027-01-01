"""Unit tests for admin_api_keys_app.py (zero PHI, no secrets persisted)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import admin_api_keys_app as adm
from pipeline.api_auth import load_api_key_records, verify_raw_api_key
from pipeline.usage_meter import SQLiteUsageMeter, UsageEvent
from scripts.create_api_key import generate_key_pair


def test_admin_key_lifecycle_and_env_visibility(monkeypatch, tmp_path: Path):
    kf = tmp_path / "keys.json"
    audit = tmp_path / "phi_audit.jsonl"
    db = tmp_path / "usage.sqlite3"
    _, env_rec = generate_key_pair("amt_prod_existing", rate_limit_rpm=90, allowed_doctors=["GENERAL_v2"])
    monkeypatch.setenv("SCRIBIN_API_KEYS_FILE", str(kf))
    monkeypatch.setenv("SCRIBIN_API_KEYS", json.dumps([env_rec]))
    monkeypatch.setenv("SCRIBIN_AUDIT_LOG_PATH", str(audit))
    monkeypatch.setenv("SCRIBIN_USAGE_DB_PATH", str(db))
    monkeypatch.delenv("SCRIBIN_ADMIN_TOKEN", raising=False)

    # Seed zero-PHI audit log + usage meter
    audit.write_text(
        "\n".join(
            [
                json.dumps({"ts_utc": "2027-01-01T10:00:00Z", "event": "API_REQUEST", "session_id": "amt_prod_existing", "meta": {"method": "POST", "endpoint": "/v1/jobs", "status": "queued"}}),
                json.dumps({"ts_utc": "2027-01-01T10:01:00Z", "event": "API_ACCESS_DENIED", "session_id": "auth_guard", "meta": {"method": "POST", "endpoint": "/v1/jobs", "status_code": 401}}),
                json.dumps({"ts_utc": "2027-01-01T10:02:00Z", "event": "BEDROCK_BLOCKED_PHI", "session_id": "sid_1", "category_counts": {"SSN": 1}, "meta": {"model_id": "us.anthropic.claude-sonnet-5-5", "reason": "phi_residual_detected"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    meter = SQLiteUsageMeter(db)
    meter.record_event(
        UsageEvent(
            job_id="j_test_1",
            recorded_at="2027-01-01T10:05:00+00:00",
            tenant_slug="metro_spine_00000000",
            doctor_id="GENERAL_v2",
            audio_duration_sec=120.0,
            duration_source="decoded_stage_a",
            resolved_model_id="GENERAL_v2",
            stage_b_used=True,
            bedrock_tokens_in=1500,
            bedrock_tokens_out=300,
            sr_tokens_in=1000,
            sr_tokens_out=100,
            struct_tokens_in=500,
            struct_tokens_out=200,
        )
    )

    tc = TestClient(adm.app)
    assert tc.get("/").status_code == 200

    # Existing inline .env key is visible (read-only) with live last_used_at
    listing = tc.get("/admin/api-keys").json()
    assert listing["summary"]["env_managed"] == 1
    env_item = listing["keys"][0]
    assert env_item["source"] == "env"
    assert env_item["mutable"] is False
    assert env_item["last_used_at"] == "2027-01-01T10:00:00Z"
    assert tc.post(f"/admin/api-keys/{env_item['key_id']}/revoke").status_code == 409

    # Create file-backed key (no raw key or full sha256 leaked)
    cr = tc.post(
        "/admin/api-keys",
        json={
            "client_id": "metro_spine",
            "clinic_name": "Metro Spine Clinic",
            "env": "live",
            "rate_limit_rpm": 120,
            "allowed_doctors": ["GENERAL_v2"],
            "notes": "Pilot",
        },
    )
    assert cr.status_code == 201
    raw = cr.json()["raw_key"]
    kid = cr.json()["record"]["key_id"]
    assert "sha256" not in cr.json()["record"]
    assert raw not in kf.read_text(encoding="utf-8")
    assert verify_raw_api_key(raw, load_api_key_records()) is not None

    # Edit RPM + allowed models
    er = tc.patch(f"/admin/api-keys/{kid}", json={"rate_limit_rpm": 240, "allowed_doctors": ["GENERAL_v2", "DC-22089_v4_dora"]})
    assert er.status_code == 200
    assert er.json()["record"]["rate_limit_rpm"] == 240
    assert len(er.json()["record"]["allowed_doctors"]) == 2

    # Instant revoke & reactivate
    assert tc.post(f"/admin/api-keys/{kid}/revoke").status_code == 200
    assert verify_raw_api_key(raw, load_api_key_records()) is None
    assert tc.post(f"/admin/api-keys/{kid}/reactivate").status_code == 200
    assert verify_raw_api_key(raw, load_api_key_records()) is not None

    # Logs & failures filtering
    all_logs = tc.get("/admin/api-logs").json()
    assert all_logs["summary"]["ok_requests"] == 1
    assert all_logs["summary"]["denied_requests"] == 1
    assert all_logs["summary"]["phi_blocks"] == 1
    assert all_logs["summary"]["failure_rate_pct"] == 50.0
    fail_logs = tc.get("/admin/api-logs?failures_only=true").json()
    assert len(fail_logs["logs"]) == 2

    # Usage & cost aggregation
    usage = tc.get("/admin/usage?month=2027-01").json()
    assert usage["totals"]["completed_jobs"] == 1
    assert usage["totals"]["audio_minutes"] == 2.0
    assert usage["totals"]["estimated_bedrock_usd"] > 0

    # Delete file-backed key
    assert tc.delete(f"/admin/api-keys/{kid}").status_code == 200


def test_admin_token_auth_guard(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("SCRIBIN_ADMIN_TOKEN", "super_secret_admin_tok_123")
    monkeypatch.setenv("SCRIBIN_API_KEYS_FILE", str(tmp_path / "keys.json"))
    tc = TestClient(adm.app)
    assert tc.get("/admin/health").status_code == 200
    assert tc.get("/admin/api-keys").status_code == 401
    assert tc.get("/admin/api-keys", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert tc.get("/admin/api-keys", headers={"Authorization": "Bearer super_secret_admin_tok_123"}).status_code == 200
    assert tc.get("/admin/api-logs", headers={"X-Admin-Token": "super_secret_admin_tok_123"}).status_code == 200
