"""
test_challenger_regressions.py: Adversarial Gate 2 regression tests (strictly synthetic non-PHI data).

Captures reproducible HIPAA PHI vault, structurer salutation/routing, and template introspection
edge-case bugs discovered during empirical Gate 2 probing.
"""
from __future__ import annotations

import io
import json
import types
import sys
from pathlib import Path

import docx

from pipeline.docx_renderer import render_docx_bytes
from pipeline.phi_vault import PhiAuditLogger, PhiVault
from pipeline.structurer import structure_clinical_transcript
from pipeline.templates_registry import introspect_docx_template


def test_phi_vault_street_address_does_not_cross_newline_or_swallow_doctor_title(tmp_path):
    """Record # followed by newline and 'Referred by Dr. <Name>' must NOT match _PAT_STREET_ADDR."""
    vault = PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "audit.jsonl"))
    sid = vault.create_session()
    tx = (
        "Patient Name: Jordan Avery\n"
        "Record #: 401122\n"
        "Referred by Dr. Marcus Vance at Mercy Spine Hospital.\n"
        "Later Marcus Vance reviewed the MRI."
    )
    redacted, _, _ = vault.redact_text(sid, tx)
    assert "[RECORD_ID]" in redacted, f"Expected [RECORD_ID] in redacted text, got: {redacted!r}"
    assert "401122" not in redacted
    assert "Marcus Vance" not in redacted, f"Raw person name leaked: {redacted!r}"
    assert "Mercy Spine Hospital" not in redacted


def test_phi_vault_auto_repair_pass_never_leaks_bare_person_name_to_bedrock(tmp_path, monkeypatch):
    """Pass 2 auto_repair uncovered_sentences must NOT leak bare person names after 'Dr.' sentence split."""
    vault = PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "audit.jsonl"))
    tx = (
        "Patient Name: Elena Smith-Vargas\n"
        "Record #: 908877\n"
        "Date: 11/18/2026\n"
        "Subjective: Neck pain 6-7/10 at C3-4 and L4-S1. "
        "Referred by Dr. Marcus Vance at Bethesda East Hospital on August 19, 2024.\n"
        "Treatment/Plan: Follow up in 4 weeks."
    )

    outbound_payloads: list[str] = []
    call_idx = 0

    class FakeClient:
        def converse(self, **kwargs):
            nonlocal call_idx
            call_idx += 1
            outbound_payloads.append(json.dumps(kwargs, default=str))
            if call_idx == 1:
                # Omit the 'Referred by Dr. Marcus Vance...' sentence so Pass 2 auto_repair runs
                return {
                    "output": {
                        "message": {
                            "content": [
                                {
                                    "toolUse": {
                                        "input": {
                                            "header_fields": {"visit_date": "[VISIT_DATE]"},
                                            "sections": {
                                                "subjective": "Neck pain 6-7/10 at C3-4 and L4-S1.",
                                                "diagnostic_assessment": [],
                                                "treatment_plan": "Follow up in 4 weeks.",
                                            },
                                            "extra_sections": [],
                                            "ros_overrides": {},
                                            "ros_keep_defaults": True,
                                            "contextual_repairs": [],
                                        }
                                    }
                                }
                            ]
                        }
                    },
                    "usage": {"inputTokens": 100, "outputTokens": 50},
                    "stopReason": "tool_use",
                }
            return {
                "output": {
                    "message": {
                        "content": [
                            {
                                "toolUse": {
                                    "input": {
                                        "header_fields": {"visit_date": "[VISIT_DATE]"},
                                        "sections": {
                                            "subjective": (
                                                "Neck pain 6-7/10 at C3-4 and L4-S1. "
                                                "Referred by [PERSON_1] at [ORG_1] on [DATE_1]."
                                            ),
                                            "diagnostic_assessment": [],
                                            "treatment_plan": "Follow up in 4 weeks.",
                                        },
                                        "extra_sections": [],
                                        "ros_overrides": {},
                                        "ros_keep_defaults": True,
                                        "contextual_repairs": [],
                                    }
                                }
                            }
                        ]
                    }
                },
                "usage": {"inputTokens": 120, "outputTokens": 60},
                "stopReason": "tool_use",
            }

    class FakeSession:
        def __init__(self, **kw):
            pass

        def client(self, *a, **kw):
            return FakeClient()

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.Session = FakeSession
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    structure_clinical_transcript(
        tx,
        "columna_followup",
        doctor_id="DC-22089",
        use_bedrock=True,
        auto_repair=True,
        phi_vault=vault,
    )

    assert len(outbound_payloads) >= 2
    blob = "\n".join(outbound_payloads)
    for raw_phi in ("Elena", "Smith-Vargas", "908877", "11/18/2026", "Marcus Vance", "Bethesda East Hospital", "August 19, 2024"):
        assert raw_phi not in blob, f"Raw PHI {raw_phi!r} leaked to outbound Bedrock payload"


def test_phi_vault_preserves_multi_level_thoracic_spine_code_t10_11_12(tmp_path):
    """Multi-level spine codes like T10-11-12 must NOT be mistaken for MM-DD-YY dates."""
    vault = PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "audit.jsonl"))
    sid = vault.create_session()
    tx = "Patient Name: Jordan Avery\nSubjective: Thoracic disc disruption at T10-11-12 with 6-7/10 pain."
    redacted, _, _ = vault.redact_text(sid, tx)
    assert "T10-11-12" in redacted, f"Spine code T10-11-12 was corrupted: {redacted!r}"
    assert "6-7/10" in redacted


def test_salutation_extraction_single_line_and_multiword_surname(tmp_path):
    """Explicit salutations must consume their trailing colon and support multi-word surnames (e.g. De La Cruz)."""
    tpl_dir = tmp_path / "tpls"
    tpl_dir.mkdir()
    d = docx.Document()
    for lbl in ("Patient Name:", "Record #:", "Date:"):
        p = d.add_paragraph()
        p.add_run(lbl).bold = True
    d.add_paragraph("Dear Mr.")
    d.add_paragraph("Subjective:")
    d.add_paragraph("Treatment/Plan:")
    d.save(str(tpl_dir / "Letter_Tpl.docx"))

    # Case 1: single-line dictated letter (colon after salutation must not leak into Subjective)
    tx1 = (
        "Patient Name: Nadia Sterling. Record #: 551122. Date: 12/20/2026. "
        "Dear Ms. Sterling: Subjective: Doing well. Treatment/Plan: Follow up in 4 weeks."
    )
    doc1 = structure_clinical_transcript(tx1, "letter_tpl", use_bedrock=False, templates_dir=tpl_dir)
    assert doc1.sections.get("salutation") == "Dear Ms. Sterling:"
    assert not str(doc1.sections.get("subjective", "")).startswith(":"), doc1.sections
    out1 = docx.Document(io.BytesIO(render_docx_bytes(doc1, doctor_id="GENERAL", templates_dir=tpl_dir)))
    joined1 = "\n".join(p.text for p in out1.paragraphs)
    assert ": Subjective:" not in joined1

    # Case 2: multi-word surname explicit salutation
    tx2 = (
        "Patient Name: Marcus De La Cruz\nRecord #: 112233\nDate: 11/10/2026\n"
        "Dear Dr. De La Cruz:\n"
        "Subjective: Patient has neck pain.\n"
        "Treatment/Plan: Physical therapy."
    )
    doc2 = structure_clinical_transcript(tx2, "letter_tpl", use_bedrock=False, templates_dir=tpl_dir)
    assert doc2.sections.get("salutation") == "Dear Dr. De La Cruz:"
    assert "Dear Dr. De La Cruz" not in doc2.sections.get("subjective", "")


def test_introspect_recognizes_to_whom_this_may_concern_cost_letter(tmp_path):
    """Real clinic variant 'To Whom This May Concern:' must be recognized alongside 'To Whom It May Concern:'."""
    tpl_path = tmp_path / "Surgical_Cost_This.docx"
    d = docx.Document()
    d.add_paragraph("SURGICAL COST LETTER")
    d.add_paragraph("Patient Name:")
    d.add_paragraph("To Whom This May Concern:")
    d.add_paragraph("Thomas F. Roush, M.D.")
    d.save(str(tpl_path))

    spec = introspect_docx_template(tpl_path)
    assert spec.kind == "cost_letter"
    assert "salutation" in spec.sections


def test_malformed_four_part_dob_and_doi_flagged_as_needs_review(tmp_path):
    """4-part slash dates in Date of Birth / Date of Injury must be extracted and flagged as malformed_header_date."""
    from pipeline.validator import validate_structured_document

    tx = (
        "Patient Name: Clara Sterling\n"
        "Record #: 554433\n"
        "Date: 11/20/2026\n"
        "Date of Birth: 05/12/31/1980\n"
        "Date of Injury: 08/01/19/2024\n"
        "Subjective: Neck pain 6/10.\n"
        "Treatment/Plan: Follow up in 4 weeks."
    )
    doc = structure_clinical_transcript(tx, "columna_followup", use_bedrock=False)
    val = validate_structured_document(doc, tx)
    assert val["status"] == "NEEDS_REVIEW"
    flagged_fields = {i["field"] for i in val["issues"] if i["code"] == "malformed_header_date"}
    assert "header.dob" in flagged_fields, val
    assert "header.doi" in flagged_fields, val


def test_phi_vault_multiword_clinician_and_dr_x_bare_x_rementions(tmp_path):
    """Dr. X -> bare X re-mentions and 4-word names like 'Dr. Hendrik Van Der Berg' must NOT leak raw PHI."""
    vault = PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "audit.jsonl"))
    sid = vault.create_session()
    tx = (
        "Patient Name: Jordan Avery\n"
        "Record #: 401122\n"
        "Referred by Dr. Vance and Dr. Hendrik Van Der Berg.\n"
        "Later Vance and Van Der Berg reviewed the MRI."
    )
    redacted, _, _ = vault.redact_text(sid, tx)
    for raw_name in ("Vance", "Hendrik", "Van Der Berg", "Berg"):
        assert raw_name not in redacted, f"Raw name {raw_name!r} leaked: {redacted!r}"
    assert vault.rehydrate(sid, redacted) == tx


def test_auto_repair_po_box_never_leaks_box_number_after_sentence_split(tmp_path, monkeypatch):
    """Pass 2 auto_repair must NOT split 'P.O. Box 11223' and leak raw box number '11223' to Bedrock."""
    vault = PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "audit.jsonl"))
    tx = (
        "Patient Name: Mateo De La Cruz\n"
        "Record #: 884422\n"
        "Date: 11/20/2026\n"
        "Subjective: Neck pain 6/10. Patient receives mail at P.O. Box 11223, Dade County.\n"
        "Treatment/Plan: Follow up in 4 weeks."
    )

    outbound_payloads: list[str] = []
    call_idx = 0

    class FakeClient:
        def converse(self, **kwargs):
            nonlocal call_idx
            call_idx += 1
            outbound_payloads.append(json.dumps(kwargs, default=str))
            if call_idx == 1:
                return {
                    "output": {
                        "message": {
                            "content": [
                                {
                                    "toolUse": {
                                        "input": {
                                            "header_fields": {"visit_date": "[VISIT_DATE]"},
                                            "sections": {
                                                "subjective": "Neck pain 6/10.",
                                                "diagnostic_assessment": [],
                                                "treatment_plan": "Follow up in 4 weeks.",
                                            },
                                            "extra_sections": [],
                                            "ros_overrides": {},
                                            "ros_keep_defaults": True,
                                            "contextual_repairs": [],
                                        }
                                    }
                                }
                            ]
                        }
                    },
                    "usage": {"inputTokens": 100, "outputTokens": 50},
                    "stopReason": "tool_use",
                }
            return {
                "output": {
                    "message": {
                        "content": [
                            {
                                "toolUse": {
                                    "input": {
                                        "header_fields": {"visit_date": "[VISIT_DATE]"},
                                        "sections": {
                                            "subjective": "Neck pain 6/10. Patient receives mail at [ADDRESS_1], [LOC_1].",
                                            "diagnostic_assessment": [],
                                            "treatment_plan": "Follow up in 4 weeks.",
                                        },
                                        "extra_sections": [],
                                        "ros_overrides": {},
                                        "ros_keep_defaults": True,
                                        "contextual_repairs": [],
                                    }
                                }
                            }
                        ]
                    }
                },
                "usage": {"inputTokens": 120, "outputTokens": 60},
                "stopReason": "tool_use",
            }

    class FakeSession:
        def __init__(self, **kw):
            pass

        def client(self, *a, **kw):
            return FakeClient()

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.Session = FakeSession
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    structure_clinical_transcript(
        tx,
        "columna_followup",
        doctor_id="DC-22089",
        use_bedrock=True,
        auto_repair=True,
        phi_vault=vault,
    )

    assert len(outbound_payloads) >= 2
    blob = "\n".join(outbound_payloads)
    assert "11223" not in blob, "Raw PO Box number '11223' leaked to outbound Bedrock payload"


def test_term_repair_never_splits_dr_title_or_leaks_prior_sentence_patient_surname(tmp_path, monkeypatch):
    """Stage 6 term_repair must NOT split 'Dr. <Name>' or omit prior-sentence Patient Name from PhiVault."""
    import pipeline.term_repair as tr_mod

    captured_payloads: list[str] = []

    def fake_invoke(model_id, sys_p, usr_p, tool_cfg, **kw):
        captured_payloads.append(usr_p)
        return ({"repairs": []}, {"input_tokens": 10, "output_tokens": 5})

    monkeypatch.setattr(tr_mod, "_invoke_bedrock", fake_invoke)

    vault = PhiVault(audit_logger=PhiAuditLogger(log_path=tmp_path / "phi_audit.jsonl"))
    flags = [
        {
            "action": "flagged",
            "original": "tinnovectomy",
            "reason": "lexicon_low_confidence_candidate",
            "details": {"candidates": ["tenosynovectomy", "tenovaginectomy"]},
        }
    ]

    # Case 1: "Dr. Marcus Vance" in the same sentence as flagged term
    tr_mod.repair_flagged_medical_terms(
        "Dr. Marcus Vance performed tinnovectomy at Mercy Hospital.",
        asr_review_flags=flags,
        phi_vault=vault,
    )
    assert "Marcus Vance" not in captured_payloads[-1], (
        f"Raw clinician name leaked due to 'Dr.' split: {captured_payloads[-1]}"
    )

    # Case 2: Patient Name in sentence 0, surname re-mention in sentence 1 without explicit patient_meta
    tr_mod.repair_flagged_medical_terms(
        "Patient Name: Jordan Avery.\nAvery underwent tinnovectomy.",
        asr_review_flags=flags,
        phi_vault=vault,
    )
    assert "Avery" not in captured_payloads[-1], (
        f"Raw patient surname leaked when full transcript wasn't pre-redacted: {captured_payloads[-1]}"
    )


def test_lexicon_multi_phrases_preserves_parentheses_from_stage3():
    """Stage 5 _apply_multi_phrases must preserve surrounding parentheses produced by Stage 3."""
    from pipeline.lexicon import apply_lexicon_correction
    from pipeline.runner import run_text_stages_2_to_5

    exact_res = run_text_stages_2_to_5(
        "Patient underwent parentheses anterior cervical discectomy and fusion in parentheses."
    )
    assert "(anterior cervical discectomy and fusion)" in exact_res["clean_text"], exact_res

    fuzzy_out, _ = apply_lexicon_correction("Patient had (subartikular medial facetectomy).")
    assert fuzzy_out == "Patient had (subarticular medial facetectomy)."


def test_lexicon_multi_phrases_matches_after_newline_and_double_space():
    """Stage 5 multi-word phrase flagging/matching must still trigger immediately after newlines or double spaces."""
    from pipeline.lexicon import apply_lexicon_correction

    for txt in (
        "First line.\nSubacral medial facetectomy at L4-5.",
        "First line\n\nsubacral medial facetectomy at L4-5.",
        "Subacral  medial facetectomy at L4-5.",
    ):
        _, audit = apply_lexicon_correction(txt)
        flagged = [a for a in audit if a.action == "flagged"]
        assert len(flagged) == 1, f"Expected single multi-phrase flag for {txt!r}, got {flagged}"
        assert flagged[0].original.lower() == "subacral medial facetectomy", (
            f"Expected multi-phrase flag instead of single-token fallback for {txt!r}: {flagged}"
        )

    # Mixed newline + non-newline occurrences must both be flagged (never silently skipped by skip_intervals)
    mixed = "Patient had subacral medial facetectomy. First line.\nSubacral medial facetectomy."
    _, mixed_audit = apply_lexicon_correction(mixed)
    mixed_flags = [a for a in mixed_audit if a.action == "flagged"]
    assert len(mixed_flags) == 2, f"Expected both occurrences to be flagged in {mixed!r}, got {mixed_flags}"
    assert all(a.original.lower() == "subacral medial facetectomy" for a in mixed_flags)


