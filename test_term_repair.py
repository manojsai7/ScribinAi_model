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
        mode="auto_conservative",
        context_window=0,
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


@pytest.mark.parametrize(
    ("resolved_teno", "resolved_facet"),
    [
        ("tenovaginectomy", "subarticular medial facetectomy"),
        ("tenosynovectomy", "subtotal medial facetectomy"),
    ],
)
def test_repair_flagged_surgical_terms_single_and_multiword(tmp_path, monkeypatch, resolved_teno, resolved_facet):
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
                        "replacement": resolved_teno,
                        "confidence": 0.93,
                        "reason": "context_surgical_term",
                    },
                    {
                        "sentence_index": 2,
                        "original": "subacral medial facetectomy",
                        "replacement": resolved_facet,
                        "confidence": 0.92,
                        "reason": "context_surgical_phrase",
                    },
                ]
            },
            {"input_tokens": 120, "output_tokens": 60, "latency_sec": 0.25, "estimated_cost_usd": 0.0001},
        )

    monkeypatch.setattr(tr_mod, "_invoke_bedrock", fake_invoke)

    transcript = (
        "Patient Name: Jordan Avery. Record #: 554499.\n"
        "Routine untouched sentence mentioning follow-up in 4 weeks.\n"
        "Jordan Avery underwent tinnovectomy and subacral medial facetectomy at L4-5."
    )
    flags = [
        {
            "action": "flagged",
            "original": "tinnovectomy",
            "reason": "lexicon_low_confidence_candidate",
            "details": {"candidates": ["tenosynovectomy", "tenovaginectomy", "synovectomy"]},
        },
        {
            "action": "flagged",
            "original": "subacral medial facetectomy",
            "reason": "lexicon_low_confidence_candidate",
            "details": {"candidates": ["subarticular medial facetectomy", "subtotal medial facetectomy"]},
        },
    ]

    res = tr_mod.repair_flagged_medical_terms(
        transcript,
        asr_review_flags=flags,
        patient_meta={"patient_name": "Jordan Avery", "record_number": "554499"},
        phi_vault=vault,
        mode="auto_conservative",
        context_window=0,
    )

    assert len(captured_prompts) == 1
    sent_payload = captured_prompts[0]
    for raw_phi in ("Jordan Avery", "554499", "Routine untouched sentence"):
        assert raw_phi not in sent_payload
    assert resolved_teno in sent_payload or "tinnovectomy" in sent_payload
    assert "subacral medial facetectomy" in sent_payload

    assert res["status"] == "PASS"
    assert res["rejected_repairs"] == []
    assert [r["replacement"] for r in res["applied_repairs"]] == [resolved_teno, resolved_facet]
    assert resolved_teno in res["repaired_text"]
    assert resolved_facet in res["repaired_text"]
    assert "Jordan Avery" in res["repaired_text"]
    assert "L4-5" in res["repaired_text"]
    assert len(vault._sessions) == 0


def test_stage5_flags_integrate_cleanly_with_term_repair_multiword_and_single(tmp_path, monkeypatch):
    from pipeline.runner import run_text_stages_2_to_5

    stage5 = run_text_stages_2_to_5(
        "Patient Name: Jordan Avery. Record #: 554499.\n"
        "He underwent tinnovectomy and subacral medial perusectomy at L4-5."
    )

    def fake_invoke(model_id, sys_p, usr_p, tool_cfg, **kw):
        return (
            {
                "repairs": [
                    {
                        "sentence_index": 1,
                        "original": "tinnovectomy",
                        "replacement": "tenovaginectomy",
                        "confidence": 0.94,
                        "reason": "context_surgical_term",
                    },
                    {
                        "sentence_index": 1,
                        "original": "subacral medial facetectomy",
                        "replacement": "subarticular medial facetectomy",
                        "confidence": 0.92,
                        "reason": "context_surgical_phrase",
                    },
                ]
            },
            {"input_tokens": 90, "output_tokens": 50, "latency_sec": 0.2, "estimated_cost_usd": 0.0001},
        )

    monkeypatch.setattr(tr_mod, "_invoke_bedrock", fake_invoke)

    res = tr_mod.repair_flagged_medical_terms(
        stage5["clean_text"],
        asr_review_flags=stage5["review_flags"],
        patient_meta={"patient_name": "Jordan Avery", "record_number": "554499"},
        phi_vault=PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "phi_audit.jsonl")),
        mode="auto_conservative",
        context_window=0,
    )
    assert res["status"] == "PASS"
    assert res["rejected_repairs"] == []
    assert "tenovaginectomy" in res["repaired_text"]
    assert "subarticular medial facetectomy" in res["repaired_text"]


def test_default_suggest_mode_context_window_and_abstentions(tmp_path, monkeypatch):
    captured = []

    def fake_invoke(model_id, sys_p, usr_p, tool_cfg, **kw):
        captured.append(usr_p)
        return (
            {
                "repairs": [
                    {
                        "sentence_index": 1,
                        "original": "brachialis",
                        "proposed_term": "brachioradialis",
                        "disposition": "propose_change",
                        "rationale": "Listed among upper extremity deep tendon reflexes.",
                        "confidence": 0.91,
                    },
                    {
                        "sentence_index": 1,
                        "original": "unclearproc",
                        "proposed_term": "",
                        "disposition": "uncertain",
                        "rationale": "Could refer to two distinct procedures.",
                        "confidence": 0.45,
                    },
                ]
            },
            {"input_tokens": 80, "output_tokens": 40, "latency_sec": 0.2, "estimated_cost_usd": 0.0001},
        )

    monkeypatch.setattr(tr_mod, "_invoke_bedrock", fake_invoke)

    transcript = (
        "Upper extremity deep tendon reflexes were evaluated today.\n"
        "Biceps 2+, brachialis 2+, and unclearproc noted.\n"
        "Patient will return in four weeks for follow-up.\n"
        "Completely unrelated faraway sentence."
    )
    res = tr_mod.repair_flagged_medical_terms(
        transcript,
        asr_review_flags=[{"action": "flagged", "original": "unclearproc"}],
        phi_vault=PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "phi_audit.jsonl")),
    )
    assert res["mode"] == "suggest"
    # Default suggest mode NEVER mutates original_transcript or repaired_text
    assert res["repaired_text"] == transcript
    assert res["original_transcript"] == transcript
    assert res["applied_repairs"] == []
    assert len(res["suggestions"]) == 1
    assert res["suggestions"][0]["original"] == "brachialis"
    assert res["suggestions"][0]["proposed_term"] == "brachioradialis"
    assert len(res["abstained_reviews"]) == 1
    assert res["abstained_reviews"][0]["disposition"] == "uncertain"
    assert res["status"] == "NEEDS_REVIEW"

    # Context window=1 includes previous & next sentence, excludes unrelated faraway sentence
    payload = captured[0]
    assert "deep tendon reflexes" in payload
    assert "four weeks" in payload
    assert "Completely unrelated faraway sentence" not in payload


def test_fail_closed_blocks_bedrock_on_residual_phi(tmp_path, monkeypatch):
    called = []

    def fail_if_called(*args, **kwargs):
        called.append(True)
        raise AssertionError("Bedrock must NOT be called when residual PHI is detected")

    monkeypatch.setattr(tr_mod, "_invoke_bedrock", fail_if_called)
    monkeypatch.setattr(tr_mod, "detect_residual_phi", lambda _txt: ["PHONE"])

    res = tr_mod.repair_flagged_medical_terms(
        "Patient underwent tinnovectomy today.",
        asr_review_flags=[{"action": "flagged", "original": "tinnovectomy"}],
        phi_vault=PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "phi_audit.jsonl")),
    )
    assert not called
    assert res["status"] == "NEEDS_REVIEW"
    assert res["model_id"] == "blocked_residual_phi"
    assert res["phi_residual_categories"] == ["PHONE"]


def test_eval_term_repair_scoring():
    from eval_term_repair import aggregate_scores, score_case

    case = {
        "id": "syn_001",
        "expected_labels": [
            {"original": "brachialis", "acceptable_corrections": ["brachioradialis"], "action": "correct"},
            {"original": "ambig", "acceptable_corrections": [], "action": "abstain"},
        ],
        "protected_tokens": ["left", "500 mg"],
    }
    res = {
        "repaired_text": "left biceps 2+, brachialis 2+, 500 mg naproxen.",
        "suggestions": [{"original": "brachialis", "proposed_term": "brachioradialis", "confidence": 0.92}],
        "applied_repairs": [],
        "abstained_reviews": [{"original": "ambig", "disposition": "uncertain", "confidence": 0.40}],
    }
    agg = aggregate_scores([score_case(case, res)])
    assert agg["proposal_precision_pct"] == 100.0
    assert agg["false_correction_rate_pct"] == 0.0
    assert agg["error_recall_pct"] == 100.0
    assert agg["abstain_accuracy_pct"] == 100.0
    assert agg["protected_token_preservation_pct"] == 100.0
