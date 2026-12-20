"""Tests for HIPAA Minimum-Necessary flagged-span medical-term repair & VPC endpoint guard."""
from __future__ import annotations

import json
import sys
import types

import pytest
from fastapi.testclient import TestClient

import app as web_app
import pipeline.structurer as st_mod
import pipeline.term_repair as tr_mod
from pipeline.phi_vault import PhiAuditLogger, PhiVault


def test_min_necessary_scrubs_phi_and_excludes_untouched_sentences(tmp_path, monkeypatch):
    audit = PhiAuditLogger(log_path=tmp_path / "phi_audit.jsonl")
    vault = PhiVault(audit_logger=audit)

    captured_prompts = []

    def fake_invoke(model_id, sys_p, usr_p, tool_cfg, **kw):
        captured_prompts.append(usr_p)
        return (
            {
                "repairs": [
                    {
                        "sentence_index": 2,
                        "original": "tinnovectomy",
                        "replacement": "tenosynovectomy",
                        "confidence": 0.94,
                        "reason": "context_surgical_term",
                    },
                    # Unflagged token edit MUST be rejected
                    {
                        "sentence_index": 2,
                        "original": "routine",
                        "replacement": "emergent",
                        "confidence": 0.99,
                        "reason": "unflagged_attempt",
                    },
                    # Protected clinical dose / laterality / spine / PHI edits MUST be rejected
                    {
                        "sentence_index": 2,
                        "original": "left",
                        "replacement": "right",
                        "confidence": 0.99,
                        "reason": "lat_flip",
                    },
                    {
                        "sentence_index": 2,
                        "original": "300 mg",
                        "replacement": "600 mg",
                        "confidence": 0.99,
                        "reason": "dose_edit",
                    },
                    {
                        "sentence_index": 2,
                        "original": "C4-5",
                        "replacement": "C5-6",
                        "confidence": 0.99,
                        "reason": "spine_edit",
                    },
                    {
                        "sentence_index": 2,
                        "original": "[PATIENT_NAME]",
                        "replacement": "Someone Else",
                        "confidence": 0.99,
                        "reason": "phi_edit",
                    },
                    # Low confidence edit MUST be rejected for human review
                    {
                        "sentence_index": 2,
                        "original": "subacral",
                        "replacement": "subarticular",
                        "confidence": 0.62,
                        "reason": "ambiguous_prefix",
                    },
                ]
            },
            {"input_tokens": 110, "output_tokens": 90, "latency_sec": 0.3, "estimated_cost_usd": 0.0001},
        )

    monkeypatch.setattr(tr_mod, "_invoke_bedrock", fake_invoke)

    transcript = (
        "Patient Name: Jordan Avery. Record #: 554499. SSN: 123-45-6789.\n"
        "Routine untouched sentence mentioning gabapentin 300 mg and phone 555-234-5678.\n"
        "During routine surgery Jordan Avery underwent left C4-5 tinnovectomy and subacral decompression with 300 mg antibiotic."
    )
    res = tr_mod.repair_flagged_medical_terms(
        transcript,
        asr_review_flags=[
            {"action": "flagged", "original": "tinnovectomy", "reason": "lexicon_low_confidence_candidate", "details": {"candidates": ["synovectomy"]}},
            {"action": "flagged", "original": "subacral", "reason": "lexicon_low_confidence_candidate", "details": {"candidates": ["sacral"]}},
        ],
        low_conf_spans=[{"word": "left", "confidence": 0.30}, {"word": "300 mg", "confidence": 0.30}, {"word": "C4-5", "confidence": 0.30}],
        patient_meta={"patient_name": "Jordan Avery", "record_number": "554499"},
        phi_vault=vault,
    )

    assert res["sent_sentence_count"] == 1
    assert res["total_sentence_count"] >= 3
    sent_payload = captured_prompts[0]
    for raw_phi in ("Jordan Avery", "554499", "123-45-6789", "555-234-5678", "Routine untouched sentence"):
        assert raw_phi not in sent_payload, f"Leaked into minimum-necessary payload: {raw_phi!r}"

    # Only high-confidence flagged medical term applied
    assert "tenosynovectomy" in res["repaired_text"]
    assert "routine surgery" in res["repaired_text"]
    assert "left C4-5" in res["repaired_text"]
    assert "300 mg" in res["repaired_text"]
    assert "Jordan Avery" in res["repaired_text"]
    assert "subacral" in res["repaired_text"]
    assert len(res["applied_repairs"]) == 1
    assert len(res["rejected_repairs"]) == 6
    assert res["status"] == "NEEDS_REVIEW"
    # Ephemeral vault session purged after completion
    assert len(vault._sessions) == 0
    audit_blob = (tmp_path / "phi_audit.jsonl").read_text(encoding="utf-8")
    assert "Jordan Avery" not in audit_blob
    assert "123-45-6789" not in audit_blob


def test_bedrock_vpc_endpoint_requires_https_and_forwards_endpoint(monkeypatch):
    seen_client_kw = {}

    class FakeClient:
        def converse(self, **kwargs):
            return {
                "output": {"message": {"content": [{"toolUse": {"input": {"repairs": []}}}]}},
                "usage": {"inputTokens": 10, "outputTokens": 5},
                "stopReason": "tool_use",
            }

    class FakeSession:
        def __init__(self, **kw):
            pass

        def client(self, service, **kw):
            seen_client_kw["service"] = service
            seen_client_kw.update(kw)
            return FakeClient()

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.Session = FakeSession
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    monkeypatch.setenv("SCRIBIN_BEDROCK_ENDPOINT_URL", "http://insecure.endpoint.local")
    with pytest.raises(ValueError, match="HTTPS"):
        st_mod._invoke_bedrock("us.anthropic.claude-haiku-5-5", "sys", "usr", {"tools": []})

    vpce_url = "https://vpce-0123456789abcdef0.bedrock-runtime.us-east-1.vpce.amazonaws.com"
    monkeypatch.setenv("SCRIBIN_BEDROCK_ENDPOINT_URL", vpce_url)
    st_mod._invoke_bedrock("us.anthropic.claude-haiku-5-5", "sys", "usr", {"tools": []})
    assert seen_client_kw["service"] == "bedrock-runtime"
    assert seen_client_kw["endpoint_url"] == vpce_url


def test_baa_ack_gate_and_fastapi_repair_terms_endpoint(monkeypatch):
    monkeypatch.delenv("SCRIBIN_AWS_BAA_CONFIRMED", raising=False)
    with pytest.raises(RuntimeError, match="BAA confirmation required"):
        tr_mod.repair_flagged_medical_terms(
            "Patient had tinnovectomy.",
            asr_review_flags=[{"action": "flagged", "original": "tinnovectomy"}],
            require_baa_ack=True,
        )

    client = TestClient(web_app.app)
    r_forbidden = client.post(
        "/api/repair-terms",
        json={
            "transcript": "Patient had tinnovectomy.",
            "asr_review_flags": [{"action": "flagged", "original": "tinnovectomy"}],
            "require_baa_ack": True,
        },
    )
    assert r_forbidden.status_code == 403

    r_noop = client.post("/api/repair-terms", json={"transcript": "Normal follow-up visit."})
    assert r_noop.status_code == 200
    assert r_noop.json()["status"] == "NO_FLAGGED_SPANS"
    assert r_noop.json()["sent_sentence_count"] == 0
