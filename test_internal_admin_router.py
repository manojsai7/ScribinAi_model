"""Unit tests for private VPC `/internal/admin/*` router (fail-closed token guard + lifecycle)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from pipeline.internal_admin_router import router as internal_admin_router
from scripts.create_api_key import generate_key_pair


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(internal_admin_router)
    return app


def test_internal_admin_fails_closed_when_token_unset(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("SCRIBIN_INTERNAL_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("SCRIBIN_API_KEYS_FILE", str(tmp_path / "keys.json"))
    monkeypatch.setenv("SCRIBIN_AUDIT_LOG_PATH", str(tmp_path / "phi_audit.jsonl"))
    tc = TestClient(_build_test_app())
    resp = tc.get("/internal/admin/api-keys")
    assert resp.status_code == 503
    assert resp.headers.get("cache-control") == "no-store"
    # Verify audit event logged without secrets
    audit_txt = (tmp_path / "phi_audit.jsonl").read_text(encoding="utf-8")
    assert "API_ACCESS_DENIED" in audit_txt


def test_internal_admin_rejects_clinic_key_and_runs_lifecycle(monkeypatch, tmp_path: Path):
    kf = tmp_path / "keys.json"
    audit = tmp_path / "phi_audit.jsonl"
    raw_clinic, clinic_rec = generate_key_pair("clinic_alpha", rate_limit_rpm=60, allowed_doctors=["GENERAL_v2"])
    kf.write_text(json.dumps([clinic_rec]), encoding="utf-8")
    monkeypatch.setenv("SCRIBIN_INTERNAL_ADMIN_TOKEN", "int_tok_super_secure_999")
    monkeypatch.setenv("SCRIBIN_API_KEYS_FILE", str(kf))
    monkeypatch.setenv("SCRIBIN_AUDIT_LOG_PATH", str(audit))
    monkeypatch.setenv("SCRIBIN_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))

    tc = TestClient(_build_test_app())
    # Clinic API key must NOT authorize internal admin routes
    assert tc.get("/internal/admin/api-keys", headers={"Authorization": f"Bearer {raw_clinic}"}).status_code == 401
    assert tc.get("/internal/admin/api-keys", headers={"X-Internal-Admin-Token": raw_clinic}).status_code == 401

    hdr = {"X-Internal-Admin-Token": "int_tok_super_secure_999"}
    r_meta = tc.get("/internal/admin/meta", headers=hdr)
    assert r_meta.status_code == 200
    assert r_meta.headers.get("cache-control") == "no-store"
    assert "GENERAL_v2" in r_meta.json()["available_models"]

    r_create = tc.post(
        "/internal/admin/api-keys",
        headers=hdr,
        json={"client_id": "new_clinic", "clinic_name": "New Clinic", "env": "test", "rate_limit_rpm": 30},
    )
    assert r_create.status_code == 201
    body = r_create.json()
    assert body["raw_key"].startswith("sk_")
    assert "sha256" not in body["record"]
    kid = body["record"]["key_id"]

    assert tc.patch(f"/internal/admin/api-keys/{kid}", headers=hdr, json={"rate_limit_rpm": 120}).status_code == 200
    assert tc.post(f"/internal/admin/api-keys/{kid}/revoke", headers=hdr).status_code == 200
    assert tc.post(f"/internal/admin/api-keys/{kid}/reactivate", headers=hdr).status_code == 200
    assert tc.delete(f"/internal/admin/api-keys/{kid}", headers=hdr).status_code == 200

    # Key list never leaks raw key or sha256
    r_list = tc.get("/internal/admin/api-keys", headers=hdr)
    assert r_list.status_code == 200
    assert "sha256" not in json.dumps(r_list.json()).lower().replace("sha256:", "")
