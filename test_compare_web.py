"""Tests for local Word-by-Word Transcript Compare Web App (compare_web.py)."""
from __future__ import annotations

import io

import docx
from fastapi.testclient import TestClient

import compare_web


def test_compare_transcripts_metrics_and_highlights():
    ref = "Allergies: The patient has no known drug allergies. Medications: naproxen 500 mg."
    hyp = "Allergies: The patient has drug allergies. Medications: noproxen 500 mg extra."
    out = compare_web.compare_transcripts(ref, hyp, ignore_case=True, ignore_punct=True)
    m = out["metrics"]
    assert m["deletions"] >= 2  # "no known"
    assert m["substitutions"] >= 1  # naproxen -> noproxen
    assert m["insertions"] >= 1  # extra
    assert m["numbers_acc_pct"] == 100.0
    assert m["wer_pct"] > 0
    assert "diff-del" in out["ref_html"]
    assert "diff-ins" in out["hyp_html"]
    assert len(out["errors"]) >= 2


def test_compare_web_endpoints_and_docx_extract():
    client = TestClient(compare_web.app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Transcript Word Compare" in r_home.text

    # Test in-memory .docx text extraction
    buf = io.BytesIO()
    d = docx.Document()
    d.add_paragraph("Patient reports neck pain 6/10.")
    d.save(buf)
    buf.seek(0)
    r_up = client.post(
        "/api/extract-text",
        files={"file": ("note.docx", buf.read(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r_up.status_code == 200
    assert "neck pain 6/10" in r_up.json()["text"]

    r_cmp = client.post(
        "/api/compare",
        data={
            "ref_text": "Patient reports neck pain 6/10.",
            "hyp_text": "Patient reports neck pain 6/10.",
            "ignore_case": "true",
            "ignore_punct": "true",
        },
    )
    assert r_cmp.status_code == 200
    assert r_cmp.json()["metrics"]["wer_pct"] == 0.0
    assert r_cmp.json()["metrics"]["word_accuracy_pct"] == 100.0


def test_content_only_mode_ignores_formatting_and_order():
    ref = """## Medications
• **naproxen** 500 mg daily
| --- | --- |
## Allergies
- No known drug allergies"""
    hyp = """Allergies: no known drug allergies.

Medications: naproxen 500 mg daily."""
    out = compare_web.compare_transcripts(ref, hyp, ignore_case=True, ignore_punct=True, ignore_formatting=True)
    m = out["metrics"]
    # Order differs (Allergies before Medications), formatting differs completely -> Content F1 must be 100%!
    assert m["content_recall_pct"] == 100.0
    assert m["content_precision_pct"] == 100.0
    assert m["content_f1_pct"] == 100.0
    assert out["missing_words"] == []
    assert out["extra_words"] == []
    assert m["numbers_acc_pct"] == 100.0
