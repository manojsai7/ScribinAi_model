"""Tests for per-client hashed API key authentication, tenant isolation, rate limiting, and upload caps."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import docx
from fastapi.testclient import TestClient

import app as web_app
from pipeline import api_auth
from pipeline.phi_vault import PhiAuditLogger, PhiVault

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
import create_api_key  # noqa: E402


def _make_key_env(records):
    return json.dumps(records)


def _docx_bytes(lines):
    d = docx.Document()
    for ln in lines:
        d.add_paragraph(ln)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_public_health_and_401_on_missing_invalid_or_revoked_keys(tmp_path, monkeypatch):
    api_auth.rate_limiter.reset()
    raw_active, rec_active = create_api_key.generate_key_pair("clinic_alpha", env="live", rate_limit_rpm=60)
    raw_revoked, rec_revoked = create_api_key.generate_key_pair("clinic_revoked", env="live", rate_limit_rpm=60)
    rec_revoked["active"] = False

    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("SCRIBIN_API_KEYS", _make_key_env([rec_active, rec_revoked]))
    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))

    client = TestClient(web_app.app)

    # /api/health MUST stay public even with SCRIBIN_REQUIRE_API_KEY=true
    assert client.get("/api/health").status_code == 200

    # Missing key -> 401 on protected endpoints
    assert client.get("/api/prior-docs/search").status_code == 401
    assert client.post("/api/repair-terms", json={"transcript": "Normal note."}).status_code == 401
    assert client.post("/api/generate-document", json={"transcript": "Note.", "use_bedrock": False}).status_code == 401
    assert client.get("/api/download/doc_1234567890ab").status_code == 401
    assert client.delete("/api/session-artifacts").status_code == 401
    assert client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"RIFFfake", "audio/wav")},
    ).status_code == 401

    # Invalid key (both Bearer and X-API-Key) -> 401
    assert client.get("/api/prior-docs/search", headers={"Authorization": "Bearer sk_live_wrong"}).status_code == 401
    assert client.get("/api/prior-docs/search", headers={"X-API-Key": "sk_live_wrong"}).status_code == 401

    # Revoked key -> 401
    assert client.get("/api/prior-docs/search", headers={"Authorization": f"Bearer {raw_revoked}"}).status_code == 401

    # Valid key works via BOTH Authorization: Bearer and X-API-Key
    r_bearer = client.post(
        "/api/repair-terms",
        json={"transcript": "Normal follow-up visit."},
        headers={"Authorization": f"Bearer {raw_active}"},
    )
    assert r_bearer.status_code == 200 and r_bearer.json()["status"] == "NO_FLAGGED_SPANS"

    r_hdr = client.post(
        "/api/repair-terms",
        json={"transcript": "Normal follow-up visit."},
        headers={"X-API-Key": raw_active},
    )
    assert r_hdr.status_code == 200 and r_hdr.json()["status"] == "NO_FLAGGED_SPANS"


def test_cross_client_tenant_isolation_and_audit_log_zero_raw_key(tmp_path, monkeypatch):
    api_auth.rate_limiter.reset()
    raw_a, rec_a = create_api_key.generate_key_pair("clinic_a", rate_limit_rpm=60)
    raw_b, rec_b = create_api_key.generate_key_pair("clinic_b", rate_limit_rpm=60)

    audit_path = tmp_path / "phi_audit.jsonl"
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("SCRIBIN_API_KEYS", _make_key_env([rec_a, rec_b]))
    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))
    monkeypatch.setattr(web_app, "phi_vault", PhiVault(audit_logger=PhiAuditLogger(log_path=audit_path)))

    client = TestClient(web_app.app)
    hdr_a = {"Authorization": f"Bearer {raw_a}"}
    hdr_b = {"X-API-Key": raw_b}

    # Client A uploads a prior doc
    prior_bytes = _docx_bytes([
        "FOLLOWUP NOTE",
        "Patient Name:  Jordan Avery",
        "Record #:  991122",
        "Date:  11/19/2026",
        "Diagnostic Impression:",
        "Lumbar disc disruption at L4-S1.",
    ])
    r_up = client.post(
        "/api/prior-docs/upload",
        files={"file": ("prior.docx", prior_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        headers=hdr_a,
    )
    assert r_up.status_code == 200

    # Client A sees its prior doc; Client B sees 0
    assert client.get("/api/prior-docs/search", params={"record_number": "991122"}, headers=hdr_a).json()["count"] == 1
    assert client.get("/api/prior-docs/search", params={"record_number": "991122"}, headers=hdr_b).json()["count"] == 0

    # Client A generates a document
    r_gen = client.post(
        "/api/generate-document",
        json={
            "transcript": "Patient Name: Jordan Avery Record #: 991122 Date: 12/04/2026 Subjective: Doing better.",
            "template_id": "connecticut_followup_tel",
            "doctor_id": "DC-22089",
            "use_bedrock": False,
        },
        headers=hdr_a,
    )
    assert r_gen.status_code == 200
    dl_url = r_gen.json()["docx_download_url"]

    # Client A can download; Client B is blocked with 404
    assert client.get(dl_url, headers=hdr_a).status_code == 200
    assert client.get(dl_url, headers=hdr_b).status_code == 404

    # Client B deleting its session artifacts does NOT delete Client A's doc or prior doc
    r_del_b = client.delete("/api/session-artifacts", headers=hdr_b)
    assert r_del_b.status_code == 200 and r_del_b.json()["deleted_generated"] == 0
    assert client.get(dl_url, headers=hdr_a).status_code == 200
    assert client.get("/api/prior-docs/search", params={"record_number": "991122"}, headers=hdr_a).json()["count"] == 1

    # Audit log tracks client_id and NEVER contains raw API keys or patient names
    audit_text = audit_path.read_text(encoding="utf-8")
    assert "clinic_a" in audit_text
    assert "clinic_b" in audit_text
    assert raw_a not in audit_text
    assert raw_b not in audit_text
    assert "Jordan Avery" not in audit_text


def test_rate_limit_upload_cap_doctor_allowlist_and_fail_closed(tmp_path, monkeypatch):
    api_auth.rate_limiter.reset()
    raw_k, rec_k = create_api_key.generate_key_pair(
        "clinic_limited",
        rate_limit_rpm=2,
        allowed_doctors=["GENERAL"],
    )
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("SCRIBIN_API_KEYS", _make_key_env([rec_k]))
    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))

    client = TestClient(web_app.app)
    hdr = {"Authorization": f"Bearer {raw_k}"}

    # 1. Doctor allowlist enforced (403 for disallowed doctor)
    r_doc = client.post(
        "/api/generate-document",
        json={"transcript": "Test note.", "doctor_id": "DC-99999", "use_bedrock": False},
        headers=hdr,
    )
    assert r_doc.status_code == 403

    # 2. Second request succeeds; third hits 429 rate limit
    assert client.get("/api/prior-docs/search", headers=hdr).status_code == 200
    r_429 = client.get("/api/prior-docs/search", headers=hdr)
    assert r_429.status_code == 429
    assert "Retry-After" in r_429.headers

    # 3. Upload size cap returns 413
    api_auth.rate_limiter.reset()
    monkeypatch.setenv("SCRIBIN_MAX_AUDIO_UPLOAD_MB", "0.001")  # ~1 KB
    r_big = client.post(
        "/api/transcribe",
        data={"doctor_id": "GENERAL"},
        files={"file": ("big.wav", b"0" * 5000, "audio/wav")},
        headers=hdr,
    )
    assert r_big.status_code == 413

    # 4. Fail-closed when SCRIBIN_REQUIRE_API_KEY=true and SCRIBIN_API_KEYS is empty
    monkeypatch.setenv("SCRIBIN_API_KEYS", "")
    assert client.get("/api/prior-docs/search", headers=hdr).status_code == 401


def test_local_dev_mode_and_create_api_key_helper(tmp_path, monkeypatch):
    api_auth.rate_limiter.reset()
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "false")
    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))

    client = TestClient(web_app.app)
    assert client.get("/api/prior-docs/search").status_code == 200

    # Key generator appends hash record ONLY (never raw key)
    out_file = tmp_path / "api_keys.json"
    raw_key, rec = create_api_key.generate_key_pair("clinic_us_west", env="live", rate_limit_rpm=90, allowed_doctors=["GENERAL"])
    create_api_key.append_hash_record(out_file, rec)
    assert raw_key.startswith("sk_live_")
    assert rec["sha256"] == api_auth.hash_api_key(raw_key)
    file_txt = out_file.read_text(encoding="utf-8")
    assert raw_key not in file_txt
    assert rec["sha256"] in file_txt

    # Verify SCRIBIN_API_KEYS_FILE loader accepts generated file
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "true")
    monkeypatch.delenv("SCRIBIN_API_KEYS", raising=False)
    monkeypatch.setenv("SCRIBIN_API_KEYS_FILE", str(out_file))
    assert client.get("/api/prior-docs/search", headers={"X-API-Key": raw_key}).status_code == 200


def test_pentest_hardening_headers_health_minimization_and_template_block(tmp_path, monkeypatch):
    api_auth.rate_limiter.reset()
    raw_k, rec_k = create_api_key.generate_key_pair("clinic_pentest", rate_limit_rpm=30)
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("SCRIBIN_ENABLE_HSTS", "true")
    monkeypatch.setenv("SCRIBIN_API_KEYS", _make_key_env([rec_k]))
    monkeypatch.delenv("SCRIBIN_ALLOW_CLIENT_TEMPLATE_UPLOAD", raising=False)
    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "TENANT_TEMPLATES_ROOT", tmp_path / "tenant_tpls")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))

    client = TestClient(web_app.app)
    # 1. Public /api/health returns minimal status only (no doctors, templates, prior_docs_count)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json() == {"status": "ok"}
    assert r_h.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_h.headers.get("X-Frame-Options") == "DENY"
    assert r_h.headers.get("Referrer-Policy") == "no-referrer"
    assert r_h.headers.get("Cache-Control") == "no-store"
    assert "max-age=31536000" in (r_h.headers.get("Strict-Transport-Security") or "")

    # 2. Multi-tenant client CANNOT overwrite shared templates (corrupt docx -> 400; never touches TEMPLATES_DIR)
    r_tpl = client.post(
        "/api/templates/upload",
        files={"file": ("evil.docx", b"PK\x03\x04dummy", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        headers={"Authorization": f"Bearer {raw_k}"},
    )
    assert r_tpl.status_code == 400
    assert not (web_app.TEMPLATES_DIR / "evil.docx").exists()

    # 3. Path traversal on /api/download rejected (400/404)
    r_trav = client.get("/api/download/..%2F..%2Fapp?fmt=txt", headers={"Authorization": f"Bearer {raw_k}"})
    assert r_trav.status_code in (400, 404)


def test_structurer_blocks_global_bedrock_and_residual_phi(monkeypatch):
    import pytest
    import pipeline.structurer as st_mod

    # 1. Cross-region 'global.*' inference profile blocked by default for US data residency
    monkeypatch.delenv("SCRIBIN_ALLOW_GLOBAL_BEDROCK", raising=False)
    with pytest.raises(ValueError, match="Cross-region Bedrock profile"):
        st_mod._invoke_bedrock("global.anthropic.claude-haiku-5-5", "sys", "usr", {"tools": []})

    # 2. Fail-closed residual PHI check inside structure_clinical_transcript aborts Bedrock call
    called = []
    monkeypatch.setattr(st_mod, "_invoke_bedrock", lambda *a, **kw: called.append(True))
    monkeypatch.setattr(st_mod, "detect_residual_phi", lambda _txt: ["EMAIL"])
    doc = st_mod.structure_clinical_transcript(
        "Followup visit for neck pain.",
        "connecticut_followup_tel",
        use_bedrock=True,
    )
    assert not called
    assert doc.model_id == "blocked_residual_phi"
    assert "phi_residual_detected" in (doc.bedrock_error or "")
    assert any(f.get("reason") == "phi_residual_detected" for f in doc.flags)


def test_proofread_and_repair_terms_buttons_backend_suggest_only(monkeypatch):
    import pipeline.term_repair as tr_mod

    api_auth.rate_limiter.reset()
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "false")
    seen_calls = []

    def fake_invoke(model_id, sys_p, usr_p, tool_cfg, **kw):
        seen_calls.append({"model_id": model_id, "kw": kw})
        return (
            {
                "corrections": [
                    {
                        "original": "brachialis",
                        "corrected": "brachioradialis",
                        "category": "medical_term",
                        "reason": "Listed with deep tendon reflexes.",
                        "confidence": 0.92,
                    }
                ]
            },
            {"input_tokens": 50, "output_tokens": 30, "latency_sec": 0.15, "estimated_cost_usd": 0.0001},
        )

    monkeypatch.setattr(tr_mod, "_invoke_bedrock", fake_invoke)
    client = TestClient(web_app.app)
    txt = "Upper extremity reflexes: biceps 2+, brachialis 2+."
    r_pr = client.post(
        "/api/proofread-transcript",
        json={"transcript": txt, "bedrock_model_id": "us.anthropic.claude-haiku-5-5"},
    )
    assert r_pr.status_code == 200
    body = r_pr.json()
    assert body["mode"] == "apply_patches"
    assert "brachioradialis" in body["repaired_text"]
    assert len(body["applied_repairs"]) == 1
    assert seen_calls[0]["model_id"] == "us.anthropic.claude-haiku-5-5"

    # Explicit mode="suggest" remains strictly non-mutating
    r_sug = client.post(
        "/api/proofread-transcript",
        json={"transcript": txt, "bedrock_model_id": "us.anthropic.claude-haiku-5-5", "mode": "suggest"},
    )
    assert r_sug.status_code == 200
    body_sug = r_sug.json()
    assert body_sug["mode"] == "suggest"
    assert body_sug["repaired_text"] == txt
    assert body_sug["applied_repairs"] == []

