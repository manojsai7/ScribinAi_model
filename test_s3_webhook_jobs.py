"""
test_s3_webhook_jobs.py: Zero-PHI local ($0) tests for Step 1 beta S3 jobs,
per-tenant/per-doctor custom .docx templates, atomic template caching,
.ds2 blocking, model_id vs doctor_id routing, HMAC webhooks, and bulk lane ordering.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from docx import Document
from fastapi.testclient import TestClient

import app as app_mod
from pipeline.api_auth import ApiClient, rate_limiter
from pipeline.job_queue import InMemoryJobQueue, JobRecord
from pipeline.webhook import (
    WebhookDispatcher,
    build_webhook_payload,
    sign_webhook_payload,
    validate_webhook_url,
)
from scripts import create_api_key


def _minimal_docx_bytes(heading: str = "History of Present Illness", body: str = "Sample.") -> bytes:
    doc = Document()
    doc.add_heading(heading, level=1)
    doc.add_paragraph(body)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_auth_env(monkeypatch: pytest.MonkeyPatch, keys: list[dict]) -> None:
    monkeypatch.setenv("SCRIBIN_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("SCRIBIN_AWS_BAA_CONFIRMED", "true")
    monkeypatch.setenv("SCRIBIN_API_KEYS", json.dumps(keys))
    rate_limiter.reset()


def _two_tenant_keys():
    raw_a, rec_a = create_api_key.generate_key_pair(
        "clinic_a",
        rate_limit_rpm=600,
        allowed_doctors=["GENERAL_v2", "DC-22089_v4_dora"],
    )
    raw_b, rec_b = create_api_key.generate_key_pair(
        "clinic_b",
        rate_limit_rpm=600,
        allowed_doctors=["GENERAL_v2"],
    )
    slug_a = ApiClient(client_id="clinic_a").tenant_slug
    slug_b = ApiClient(client_id="clinic_b").tenant_slug
    return raw_a, raw_b, slug_a, slug_b, [rec_a, rec_b]


def _wait_for_job(client: TestClient, headers: dict, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/v1/jobs/{job_id}", headers=headers)
        if r.status_code == 200:
            data = r.json()
            if data.get("status") in ("done", "failed", "cancelled"):
                return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


# ---------------------------------------------------------------------------
# 1. JSON S3 POST /v1/jobs, cross-tenant IDOR, .ds2 blocking, model_id routing
# ---------------------------------------------------------------------------


def test_json_s3_job_flow_and_model_routing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    raw_a, raw_b, slug_a, slug_b, keys = _two_tenant_keys()
    _make_auth_env(monkeypatch, keys)
    monkeypatch.setenv("SCRIBIN_ALLOW_FAKE_IN_PROD", "true")
    monkeypatch.setenv("SCRIBIN_S3_BUCKET", "scribin-test-us")
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER", "true")
    monkeypatch.setenv("SCRIBIN_FAKE_WORKER_SEC", "0.0")
    monkeypatch.setenv("SCRIBIN_FAKE_LLM", "true")
    monkeypatch.setenv("SCRIBIN_TENANT_TEMPLATES_DIR", str(tmp_path / "tenant_tpls"))
    monkeypatch.setattr(app_mod, "TENANT_TEMPLATES_ROOT", tmp_path / "tenant_tpls")

    fake_s3 = MagicMock()
    fake_s3.head_object.return_value = {"ContentLength": 2048}

    headers_a = {"Authorization": f"Bearer {raw_a}"}
    headers_b = {"Authorization": f"Bearer {raw_b}"}

    with patch.object(app_mod, "_get_scribin_s3_client", return_value=fake_s3), TestClient(app_mod.app) as tc:
        # Cross-tenant audio s3_key -> 403 before any S3 call
        r_idor_audio = tc.post(
            "/v1/jobs",
            headers=headers_b,
            json={
                "s3_key": f"tenants/{slug_a}/audio/2026-12-29/a.m4a",
                "doctor_id": "DC-22248",
                "model_id": "GENERAL_v2",
            },
        )
        assert r_idor_audio.status_code == 403
        assert fake_s3.head_object.call_count == 0

        # Cross-tenant template_s3_key -> 403 before any S3 call
        r_idor_tpl = tc.post(
            "/v1/jobs",
            headers=headers_a,
            json={
                "s3_key": f"tenants/{slug_a}/audio/2026-12-29/a.m4a",
                "template_s3_key": f"tenants/{slug_b}/templates/DC-22248/custom.docx",
                "doctor_id": "DC-22248",
                "model_id": "GENERAL_v2",
            },
        )
        assert r_idor_tpl.status_code == 403
        assert fake_s3.head_object.call_count == 0

        # Path traversal -> 403
        r_trav = tc.post(
            "/v1/jobs",
            headers=headers_a,
            json={
                "s3_key": f"tenants/{slug_a}/audio/../secret/a.m4a",
                "model_id": "GENERAL_v2",
            },
        )
        assert r_trav.status_code == 403

        # .ds2 blocked on s3_key AND filename
        r_ds2_key = tc.post(
            "/v1/jobs",
            headers=headers_a,
            json={
                "s3_key": f"tenants/{slug_a}/audio/2026-12-29/dictation.ds2",
                "model_id": "GENERAL_v2",
            },
        )
        assert r_ds2_key.status_code == 400
        assert "Olympus" in r_ds2_key.json()["detail"]

        r_ds2_fn = tc.post(
            "/v1/jobs",
            headers=headers_a,
            json={
                "s3_key": f"tenants/{slug_a}/audio/2026-12-29/dictation.m4a",
                "filename": "visit.DS2",
                "model_id": "GENERAL_v2",
            },
        )
        assert r_ds2_fn.status_code == 400

        # Omitted model_id for DC-22248 -> 403 (allowed_doctors does not include DC-22248)
        r_no_model = tc.post(
            "/v1/jobs",
            headers=headers_a,
            json={
                "s3_key": f"tenants/{slug_a}/audio/2026-12-29/visit1.m4a",
                "doctor_id": "DC-22248",
            },
        )
        assert r_no_model.status_code == 403

        # Valid explicit model_id="GENERAL_v2" with logical doctor_id="DC-22248"
        r_ok = tc.post(
            "/v1/jobs",
            headers=headers_a,
            json={
                "s3_key": f"tenants/{slug_a}/audio/2026-12-29/visit1.m4a",
                "doctor_id": "DC-22248",
                "model_id": "GENERAL_v2",
                "filename": "visit1.m4a",
                "duration_sec": 95.0,
                "priority": "fast",
                "run_smart_review": True,
                "smart_review_mode": "apply_patches",
                "patient_meta": {"patient_name": "Doe, Jane", "dos": "2026-12-29", "chart_number": "CH-99"},
                "client_job_ref": "ref_001",
                "batch_id": "batch_001",
            },
        )
        assert r_ok.status_code == 202, r_ok.text
        body = r_ok.json()
        assert body["lane"] == "fast"
        assert body["doctor_id"] == "DC-22248"
        assert body["model_id"] == "GENERAL_v2"
        job_id = body["job_id"]

        st = _wait_for_job(tc, headers_a, job_id)
        assert st["status"] == "done"
        assert st["doctor_id"] == "DC-22248"
        assert st["model_id"] == "GENERAL_v2"
        assert st["client_job_ref"] == "ref_001"
        assert st["batch_id"] == "batch_001"

        res = tc.get(f"/v1/jobs/{job_id}/result", headers=headers_a)
        assert res.status_code == 200
        assert res.json()["doctor_id"] == "DC-22248"

        # Tenant B cannot read Tenant A's job
        assert tc.get(f"/v1/jobs/{job_id}", headers=headers_b).status_code == 404


def test_patient_meta_alias_normalization():
    norm = app_mod._normalize_patient_meta(
        {"patient_name": "Test Patient", "dos": "2026-12-29", "chart_number": "MRN-42", "empty": "  ", "none": None}
    )
    assert norm["visit_date"] == "12/29/2026"
    assert norm["record_number"] == "MRN-42"
    assert "empty" not in norm
    assert "none" not in norm

    # Explicit visit_date / record_number win over aliases
    norm2 = app_mod._normalize_patient_meta(
        {"dos": "old", "visit_date": "new", "chart_number": "old_c", "record_number": "new_c"}
    )
    assert norm2["visit_date"] == "new"
    assert norm2["record_number"] == "new_c"


def test_stage_a_s3_download_unlinks_temp_file_on_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("SCRIBIN_S3_BUCKET", "scribin-test-us")
    monkeypatch.setenv("SCRIBIN_UPLOAD_TMP_DIR", str(tmp_path))

    created_paths: list[str] = []

    def _fake_download(bucket, key, dst):
        created_paths.append(dst)
        Path(dst).write_bytes(b"fake-audio")

    fake_s3 = MagicMock()
    fake_s3.download_file.side_effect = _fake_download

    job = JobRecord(
        job_id="job_deadbeef01",
        tenant_slug="clinic_a_11111111",
        client_id="clinic_a",
        doctor_id="DC-22248",
        model_id="GENERAL_v2",
        lane="fast",
        filename="visit.m4a",
        audio_path=None,
        s3_key="tenants/clinic_a_11111111/audio/visit.m4a",
        size_bytes=10,
        duration_sec=12.0,
        lane_reason="duration_field",
    )

    with (
        patch.object(app_mod, "_get_scribin_s3_client", return_value=fake_s3),
        patch.object(app_mod.engine, "transcribe_file", side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            app_mod._run_stage_a_job(job)

    assert len(created_paths) == 1
    assert not os.path.exists(created_paths[0])


def test_stage_a_restores_logical_doctor_id_with_model_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("SCRIBIN_S3_BUCKET", "scribin-test-us")
    monkeypatch.setenv("SCRIBIN_UPLOAD_TMP_DIR", str(tmp_path))

    fake_s3 = MagicMock()
    fake_s3.download_file.side_effect = lambda b, k, d: Path(d).write_bytes(b"audio")
    captured: dict = {}

    def _fake_transcribe(path, doctor_id, **kwargs):
        captured["model_arg"] = doctor_id
        return {
            "doctor_id": doctor_id,
            "resolved_model_id": "GENERAL_v2",
            "clean_text": "No known drug allergies.",
        }

    job = JobRecord(
        job_id="job_deadbeef02",
        tenant_slug="clinic_a_11111111",
        client_id="clinic_a",
        doctor_id="DC-22248",
        model_id="GENERAL_v2",
        lane="fast",
        filename="visit.m4a",
        audio_path=None,
        s3_key="tenants/clinic_a_11111111/audio/visit.m4a",
        size_bytes=5,
        duration_sec=10.0,
        lane_reason="duration_field",
    )

    with (
        patch.object(app_mod, "_get_scribin_s3_client", return_value=fake_s3),
        patch.object(app_mod.engine, "transcribe_file", side_effect=_fake_transcribe),
    ):
        out = app_mod._run_stage_a_job(job)

    assert captured["model_arg"] == "GENERAL_v2"
    assert out["doctor_id"] == "DC-22248"
    assert out["resolved_model_id"] == "GENERAL_v2"


# ---------------------------------------------------------------------------
# 2. Per-tenant/per-doctor custom .docx upload, list isolation & atomic cache
# ---------------------------------------------------------------------------


def test_per_doctor_template_upload_and_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    raw_a, raw_b, slug_a, _slug_b, keys = _two_tenant_keys()
    _make_auth_env(monkeypatch, keys)
    monkeypatch.setenv("SCRIBIN_S3_BUCKET", "scribin-test-us")
    monkeypatch.setattr(app_mod, "TENANT_TEMPLATES_ROOT", tmp_path / "tenant_tpls")

    fake_s3 = MagicMock()
    docx_bytes = _minimal_docx_bytes("Assessment and Plan", "Custom clinic template body.")

    with patch.object(app_mod, "_get_scribin_s3_client", return_value=fake_s3), TestClient(app_mod.app) as tc:
        r_up = tc.post(
            "/api/templates/upload",
            headers={"Authorization": f"Bearer {raw_a}"},
            data={"doctor_id": "DC-22248"},
            files={"file": ("Ortho Followup Custom.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert r_up.status_code == 200, r_up.text
        up_data = r_up.json()
        assert up_data["status"] == "uploaded"
        assert up_data["s3_synced"] is True
        assert up_data["s3_key"].startswith(f"tenants/{slug_a}/templates/DC-22248/")
        uploaded_tid = up_data["template_id"]

        # Same tenant + same doctor sees the custom template (available=True) AND filename is returned for dedup
        r_list_same = tc.get("/api/templates?doctor_id=DC-22248", headers={"Authorization": f"Bearer {raw_a}"})
        assert r_list_same.status_code == 200
        ids_same = {t["template_id"]: t for t in r_list_same.json()["templates"]}
        assert uploaded_tid in ids_same
        assert ids_same[uploaded_tid]["source"] == "custom"
        assert ids_same[uploaded_tid]["available"] is True
        assert ids_same[uploaded_tid]["filename"] == "Ortho Followup Custom.docx"

        # Case-insensitive doctor_id lookup (dc-22248 -> DC-22248 on Linux)
        r_list_lower = tc.get("/api/templates?doctor_id=dc-22248", headers={"Authorization": f"Bearer {raw_a}"})
        assert r_list_lower.status_code == 200
        assert uploaded_tid in {t["template_id"] for t in r_list_lower.json()["templates"]}

        # Same tenant + DIFFERENT doctor does NOT see DC-22248's custom template
        r_list_other_doc = tc.get("/api/templates?doctor_id=DC-22380", headers={"Authorization": f"Bearer {raw_a}"})
        assert uploaded_tid not in {t["template_id"] for t in r_list_other_doc.json()["templates"]}

        # DIFFERENT tenant + same doctor_id does NOT see Tenant A's custom template
        r_list_other_tenant = tc.get("/api/templates?doctor_id=DC-22248", headers={"Authorization": f"Bearer {raw_b}"})
        assert uploaded_tid not in {t["template_id"] for t in r_list_other_tenant.json()["templates"]}


def test_atomic_s3_template_cache_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("SCRIBIN_S3_BUCKET", "scribin-test-us")
    monkeypatch.setattr(app_mod, "TENANT_TEMPLATES_ROOT", tmp_path / "tenant_tpls")

    docx_bytes = _minimal_docx_bytes("Chief Complaint", "S3 synced template.")
    fake_s3 = MagicMock()
    fake_s3.get_object.return_value = {"Body": io.BytesIO(docx_bytes)}

    client = ApiClient(client_id="clinic_a")
    s3_key = f"tenants/{client.tenant_slug}/templates/DC-22248/Special Clinic Note.docx"

    with patch.object(app_mod, "_get_scribin_s3_client", return_value=fake_s3):
        eff_dir, eff_tid = app_mod._resolve_stage_b_templates(client, "DC-22248", "", s3_key)

    assert eff_dir == tmp_path / "tenant_tpls" / client.tenant_slug / "DC-22248"
    assert (eff_dir / "Special Clinic Note.docx").is_file()
    assert eff_tid

    # Non-existent template ID falls back cleanly to built-in TEMPLATES_DIR
    fallback_dir, fallback_tid = app_mod._resolve_stage_b_templates(
        client, "DC-22248", "connecticut_followup_tel", ""
    )
    assert fallback_dir == app_mod.TEMPLATES_DIR
    assert fallback_tid == "connecticut_followup_tel"


# ---------------------------------------------------------------------------
# 3. HMAC Webhook signing, SSRF validation, zero-PHI payload & retries
# ---------------------------------------------------------------------------


def test_webhook_hmac_zero_phi_and_ssrf(monkeypatch: pytest.MonkeyPatch):
    secret = "super_secret_test_key_32bytes_ok"
    body = b'{"event":"job.done","job_id":"job_123"}'
    sig = sign_webhook_payload(secret, 1700000000, body)
    assert sig.startswith("t=1700000000,v1=")
    expected = hmac.new(secret.encode(), b"1700000000." + body, hashlib.sha256).hexdigest()
    assert sig == f"t=1700000000,v1={expected}"

    payload = build_webhook_payload(
        event="job.done",
        delivery_id="dlv_abc",
        job_id="job_123",
        client_job_ref="ref_1",
        batch_id="batch_1",
        tenant_slug="clinic_a_11111111",
        doctor_id="DC-22248",
        resolved_model_id="GENERAL_v2",
        status="done",
        audio_duration_sec=45.2,
        processing_sec=1.5,
        stage_b_used=True,
        doc_id="doc_999",
        error="",
        finished_at=1700000005.0,
    )
    serialized = json.dumps(payload)
    assert "patient" not in serialized.lower()
    assert "transcript" not in serialized.lower()
    assert payload["result_url"] == "/v1/jobs/job_123/result"
    assert payload["docx_download_url"] == "/api/download/doc_999?fmt=docx"

    monkeypatch.delenv("SCRIBIN_ALLOW_LOCALHOST_WEBHOOK", raising=False)
    monkeypatch.delenv("SCRIBIN_WEBHOOK_ALLOWED_HOSTS", raising=False)
    assert validate_webhook_url("http://api.example.com/hook")[0] is False
    assert validate_webhook_url("https://169.254.169.254/latest/meta-data")[0] is False
    assert validate_webhook_url("https://10.0.0.5/hook")[0] is False

    monkeypatch.setenv("SCRIBIN_ALLOW_LOCALHOST_WEBHOOK", "true")
    assert validate_webhook_url("http://127.0.0.1:5038/api/SmartAllotment/scribin/webhook")[0] is True


def test_webhook_dispatcher_retries_500_and_stops_on_400():
    attempts = {"count": 0}
    done = threading.Event()

    disp = WebhookDispatcher(secret="whsec_test", retry_delays=(0.01, 0.02, 0.04), worker_count=1)

    def _fake_deliver(url, event, delivery_id, raw_body):
        attempts["count"] += 1
        if attempts["count"] < 3:
            return False, 500
        done.set()
        return True, 200

    disp.deliver_once = _fake_deliver  # type: ignore[method-assign]
    disp.start()
    try:
        assert disp.enqueue("https://example.com/hook", "job.done", {"job_id": "j1"}) is True
        assert done.wait(timeout=3.0)
        assert attempts["count"] == 3
    finally:
        disp.stop()

    # Non-retryable 400 stops after 1 attempt
    attempts2 = {"count": 0}
    disp2 = WebhookDispatcher(secret="whsec_test", retry_delays=(0.01, 0.02), worker_count=1)

    def _fake_400(url, event, delivery_id, raw_body):
        attempts2["count"] += 1
        return False, 400

    disp2.deliver_once = _fake_400  # type: ignore[method-assign]
    disp2.start()
    try:
        disp2.enqueue("https://example.com/hook", "job.done", {"job_id": "j2"})
        time.sleep(0.25)
        assert attempts2["count"] == 1
        assert disp2.failed_count == 1
    finally:
        disp2.stop()


# ---------------------------------------------------------------------------
# 4. Bulk lane ordering: live fast cuts ahead of bulk without starving bulk
# ---------------------------------------------------------------------------


def test_fast_lane_cuts_ahead_of_bulk_without_starvation():
    order: list[str] = []
    gate = threading.Event()

    def _runner(job: JobRecord):
        gate.wait(timeout=2.0)
        order.append(f"{job.lane}:{job.filename}")
        return {"ok": True}

    q = InMemoryJobQueue(
        stage_a_runner=_runner,
        worker_threads=1,
        fast_burst_ratio=4,
        fake_worker=False,
    )
    try:
        for i in range(4):
            q.submit(
                tenant_slug="t1", client_id="c1", doctor_id="DR_BULK",
                lane="bulk", filename=f"b{i}.m4a", audio_path=None,
                size_bytes=100, duration_sec=60.0, lane_reason="explicit_priority", params={},
            )
        for i in range(5):
            q.submit(
                tenant_slug="t1", client_id="c1", doctor_id=f"DR_F{i}",
                lane="fast", filename=f"f{i}.m4a", audio_path=None,
                size_bytes=100, duration_sec=30.0, lane_reason="explicit_priority", params={},
            )
        assert q.metrics()["bulk_queued"] == 4
        assert q.metrics()["fast_queued"] == 5

        q.start()
        gate.set()
        deadline = time.time() + 5.0
        while len(order) < 9 and time.time() < deadline:
            time.sleep(0.02)
        assert len(order) == 9
        # First 4 are live fast; 5th yields to bulk (anti-starvation), then final fast, then remaining bulk
        assert [x.split(":")[0] for x in order[:6]] == ["fast", "fast", "fast", "fast", "bulk", "fast"]
        assert sorted(order) == sorted([f"bulk:b{i}.m4a" for i in range(4)] + [f"fast:f{i}.m4a" for i in range(5)])
    finally:
        q.stop()


# ---------------------------------------------------------------------------
# 5. Patient meta camelCase aliases, safe DOCX output_filename & zero-PHI check
# ---------------------------------------------------------------------------


def test_patient_meta_camel_case_aliases_and_canonical_precedence():
    norm = app_mod._normalize_patient_meta(
        {
            "patientName": "Jane Doe",
            "patientLastName": "Legacy Last",
            "patient_last_name": "Snake Last",
            "patientDob": "1980-05-12",
            "encounterDate": "2026-12-29",
            "chart_number": "MRN-77",
        }
    )
    assert norm["patient_name"] == "Jane Doe"
    assert norm["dob"] == "05/12/1980"
    assert norm["visit_date"] == "12/29/2026"
    assert norm["record_number"] == "MRN-77"

    # Fallback chain when patientName is absent
    norm_last = app_mod._normalize_patient_meta({"patientLastName": "Okafor"})
    assert norm_last["patient_name"] == "Okafor"
    norm_snake = app_mod._normalize_patient_meta({"patient_last_name": "Smith"})
    assert norm_snake["patient_name"] == "Smith"

    # Canonical snake_case keys always take precedence over aliases
    norm_canon = app_mod._normalize_patient_meta(
        {
            "patient_name": "Canonical Name",
            "patientName": "Alias Name",
            "dob": "1975-01-02",
            "patientDob": "1999-12-31",
            "visit_date": "2026-12-29",
            "encounterDate": "2025-01-01",
            "dos": "2024-01-01",
        }
    )
    assert norm_canon["patient_name"] == "Canonical Name"
    assert norm_canon["dob"] == "01/02/1975"
    assert norm_canon["visit_date"] == "12/29/2026"


def test_build_safe_docx_filename_sanitization_and_guards():
    # Windows client path strips cleanly on any OS
    assert (
        app_mod._build_safe_docx_filename(r"C:\fakepath\visit.m4a", "Jane Doe", "doc_123")
        == "AI_Jane_Doe_visit.docx"
    )

    # Path traversal in filename_hint is rejected
    assert (
        app_mod._build_safe_docx_filename("../../secret/visit.m4a", "Jane Doe", "doc_123")
        == "AI_Jane_Doe_doc_123.docx"
    )
    assert app_mod._build_safe_docx_filename("../secret.m4a", "", "doc_123") == "doc_123.docx"

    # Duplicate-name guard avoids repeating patient name already in stem
    assert (
        app_mod._build_safe_docx_filename("DC-22248_Jane-Doe_followup.m4a", "Jane Doe", "doc_123")
        == "AI_DC-22248_Jane-Doe_followup.docx"
    )

    # AI_ prefix guard avoids double AI_AI_ prefix
    assert (
        app_mod._build_safe_docx_filename("AI_Jane_Doe_followup.m4a", "Jane Doe", "doc_123")
        == "AI_Jane_Doe_followup.docx"
    )
    assert (
        app_mod._build_safe_docx_filename("AI_visit_01.m4a", "", "doc_123")
        == "AI_visit_01.docx"
    )

    # <= 180 char clamp preserves .docx suffix
    clamped = app_mod._build_safe_docx_filename("S" * 220 + ".m4a", "VeryLongPatientName", "doc_123")
    assert clamped.endswith(".docx")
    assert len(clamped) <= 180


def test_document_output_filename_and_zero_phi_webhook(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    raw_a, _raw_b, _slug_a, _slug_b, keys = _two_tenant_keys()
    _make_auth_env(monkeypatch, keys)
    monkeypatch.setenv("SCRIBIN_ALLOW_FAKE_IN_PROD", "true")
    monkeypatch.setenv("SCRIBIN_FAKE_LLM", "true")
    monkeypatch.setattr(app_mod, "GENERATED_DIR", tmp_path / "generated")
    monkeypatch.setattr(
        app_mod,
        "_get_prior_store",
        lambda _c: app_mod.PriorDocStore(tmp_path / "prior_docs"),
    )

    with TestClient(app_mod.app) as tc:
        r_gen = tc.post(
            "/api/generate-document",
            headers={"Authorization": f"Bearer {raw_a}"},
            json={
                "transcript": "Patient presents for follow-up. No known drug allergies.",
                "template_id": "connecticut_followup_tel",
                "doctor_id": "GENERAL_v2",
                "use_bedrock": False,
                "patient_meta": {
                    "patientName": "Jane Doe",
                    "patientDob": "1980-05-12",
                    "encounterDate": "2026-12-29",
                },
            },
        )
        assert r_gen.status_code == 200, r_gen.text
        data = r_gen.json()
        assert data["output_filename"].startswith("AI_Jane_Doe_")
        assert data["output_filename"].endswith(".docx")
        assert len(data["output_filename"]) <= 180
        assert data["docx_download_url"] == f"/api/download/{data['doc_id']}?fmt=docx"
        assert "Jane" not in data["docx_download_url"]

    # Stage B job populates document.output_filename while webhook payload stays zero-PHI
    job = JobRecord(
        job_id="job_stageb_name01",
        tenant_slug="clinic_a_11111111",
        client_id="clinic_a",
        doctor_id="DC-22248",
        model_id="GENERAL_v2",
        lane="fast",
        filename=r"C:\fakepath\visit_01.m4a",
        audio_path=None,
        s3_key="tenants/clinic_a_11111111/audio/visit_01.m4a",
        size_bytes=128,
        duration_sec=10.0,
        lane_reason="explicit_priority",
        stage_b_params={
            "template_id": "connecticut_followup_tel",
            "run_smart_review": False,
            "patient_meta": {"patientName": "Jane Doe", "patientDob": "1980-05-12"},
        },
    )
    with patch.object(app_mod, "structure_clinical_transcript") as mock_struct:
        fake_structured = types.SimpleNamespace(
            header={"patient_name": "Jane Doe"},
            to_dict=lambda: {"header": {"patient_name": "Jane Doe"}, "sections": {}},
            bedrock_error="",
        )
        mock_struct.return_value = fake_structured
        with (
            patch.object(app_mod, "validate_structured_document", return_value={"status": "ok", "warnings": []}),
            patch.object(app_mod, "render_docx_bytes", return_value=_minimal_docx_bytes()),
            patch.object(app_mod, "render_txt", return_value="Note text."),
        ):
            stage_b_out = app_mod._run_stage_b_job(job, {"clean_text": "No known drug allergies."})

    doc_out = stage_b_out["document"]
    assert doc_out["output_filename"] == "AI_Jane_Doe_visit_01.docx"
    assert doc_out["docx_download_url"] == f"/api/download/{doc_out['doc_id']}?fmt=docx"

    wh_payload = build_webhook_payload(
        event="job.done",
        delivery_id="dlv_phi_check",
        job_id=job.job_id,
        client_job_ref="",
        batch_id="",
        tenant_slug=job.tenant_slug,
        doctor_id=job.doctor_id,
        resolved_model_id="GENERAL_v2",
        status="done",
        audio_duration_sec=10.0,
        processing_sec=0.5,
        stage_b_used=True,
        doc_id=doc_out["doc_id"],
        error="",
        finished_at=1700000005.0,
    )
    wh_serialized = json.dumps(wh_payload).lower()
    assert "jane" not in wh_serialized
    assert "doe" not in wh_serialized
    assert "1980-05-12" not in wh_serialized
    assert "output_filename" not in wh_payload
