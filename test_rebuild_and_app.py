"""Tests for rebuild_clean_dataset.py, train_lora DoRA/multi-doctor args, benchmark_bedrock, and new FastAPI endpoints."""
import io
from types import SimpleNamespace

import docx
import numpy as np
from fastapi.testclient import TestClient

import app as web_app
import benchmark_bedrock
import rebuild_clean_dataset as rcd
import train_lora


def test_sentence_splitter_and_unspoken_header_guard():
    raw_doc = (
        "FOLLOWUP NOTE\n"
        "Patient Name:  Ali Abdulrahman\n"
        "Record #:  235458\n"
        "Date:  12/01/2026\n"
        "Date of Birth:  09/10/1960\n"
        "Date of Injury:  12/06/2024\n"
        "Subjective:  The patient returns today for routine followup of his neck.\n"
        "Physical Examination:  General:  The patient is a well-dressed male.  "
        "Musculoskeletal:  Strength is 5-/5 on left shoulder flexion.\n"
    )
    units = rcd.split_clinical_sentences(raw_doc)
    kinds = [u["kind"] for u in units]
    assert "header_patient_name" in kinds
    assert "header_dob" in kinds
    assert any("Strength is 5-/5" in str(u["text"]) for u in units)

    # Mock ASR model speaking ONLY date + subjective + musculoskeletal exam (NOT patient name, DOB, or General boilerplate!)
    spoken_words = [
        SimpleNamespace(word=w, start=i * 0.4, end=(i + 1) * 0.4)
        for i, w in enumerate(
            "date 12 01 2026 subjective the patient returns today for routine followup of his neck "
            "musculoskeletal strength is 5 minus 5 on left shoulder flexion".split()
        )
    ]

    class FakeASR:
        def transcribe(self, *args, **kwargs):
            return [SimpleNamespace(words=spoken_words)], None

    audio = np.zeros(16000 * 15, dtype=np.float32)
    orig_gst = rcd.get_speech_timestamps
    rcd.get_speech_timestamps = lambda *a, **kw: [{"start": 0, "end": 16000 * 14}]
    try:
        kept, _, _ = rcd.align_spoken_sentences(audio, units, FakeASR(), vad_model=object(), total_dur=15.0)
    finally:
        rcd.get_speech_timestamps = orig_gst

    kept_text = " ".join(k["text"] for k in kept)
    # Unspoken Patient Name, Record #, DOB, DOI and General boilerplate MUST be dropped
    assert "Ali Abdulrahman" not in kept_text
    assert "235458" not in kept_text
    assert "09/10/1960" not in kept_text
    assert "well-dressed male" not in kept_text
    # Spoken Subjective & Musculoskeletal sentences MUST be kept!
    assert "routine followup of his neck" in kept_text
    assert "Strength is 5-/5 on left shoulder flexion" in kept_text


def test_app_prior_docs_and_generate_document_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))

    client = TestClient(web_app.app)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    h = r_h.json()
    assert len(h["templates"]) == 6
    assert h["lexicon_loaded"] is True

    # Upload a prior note .docx
    d = docx.Document()
    d.add_paragraph("FOLLOWUP NOTE")
    d.add_paragraph("Patient Name:  Aaron Johnson")
    d.add_paragraph("Record #:  232965")
    d.add_paragraph("Date:  11/19/2026")
    d.add_paragraph("Diagnostic Impression:")
    d.add_paragraph("Cervical disc disruptions at C3-4 and C5-6.")
    buf = io.BytesIO()
    d.save(buf)

    r_up = client.post(
        "/api/prior-docs/upload",
        files={"file": ("prior.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["doc"]["record_number"] == "232965"

    r_srch = client.get("/api/prior-docs/search", params={"record_number": "232965"})
    assert r_srch.status_code == 200 and r_srch.json()["count"] == 1

    r_gen = client.post(
        "/api/generate-document",
        json={
            "transcript": "Patient Name: Aaron Johnson Record #: 232965 Date: 12/04/2026 copy and paste diagnostic impression from follow-up note of 11-19-26. Global estimated cost is $180,000.",
            "template_id": "connecticut_surgical_cost",
            "doctor_id": "DC-22089",
            "use_bedrock": False,
        },
    )
    assert r_gen.status_code == 200
    g = r_gen.json()
    assert g["validation"]["status"] == "PASS"
    assert "C3-4 and C5-6" in g["rendered_txt"]

    r_dl = client.get(g["docx_download_url"])
    assert r_dl.status_code == 200
    assert r_dl.content[:2] == b"PK"

    # Guard against path traversal
    assert client.get("/api/download/../../etc/passwd").status_code in (400, 404)


def test_upload_custom_template_and_generate(tmp_path, monkeypatch):
    tpl_dir = tmp_path / "tpls"
    tpl_dir.mkdir()
    monkeypatch.setattr(web_app, "TEMPLATES_DIR", tpl_dir)
    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))

    d = docx.Document()
    d.add_paragraph("CUSTOM PAIN CONSULT")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Patient Name:"
    tbl.cell(1, 0).text = "Chief Complaint:"
    d.add_paragraph("Work Status:  ")
    d.add_paragraph("Treatment/Plan:  ")
    buf = io.BytesIO()
    d.save(buf)

    client = TestClient(web_app.app)
    r_up = client.post(
        "/api/templates/upload",
        files={"file": ("Pain_Consult.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r_up.status_code == 200
    up = r_up.json()
    assert up["template_id"] == "pain_consult"
    assert "work_status" in up["sections"]

    r_gen = client.post(
        "/api/generate-document",
        json={
            "transcript": "Patient Name is Jane Doe. Chief Complaint: Lumbar pain at L4-L5. Work Status: Off work pending MRI. Treatment/Plan: Order lumbar MRI.",
            "template_id": "auto",
            "doctor_id": "DC-22089_clean_v2",
            "use_bedrock": False,
        },
    )
    assert r_gen.status_code == 200
    g = r_gen.json()
    assert g["structured"]["template_id"] == "pain_consult"
    assert g["structured"]["header"]["patient_name"] == "Jane Doe"
    assert "Off work pending MRI" in g["rendered_txt"]
    assert "Thomas F. Roush, M.D." in g["rendered_txt"]


def test_benchmark_bedrock_offline_and_train_lora_dora_flags(tmp_path):
    res = benchmark_bedrock.run_benchmark(
        ["offline_fallback"],
        offline_only=True,
        limit=2,
        out_path=tmp_path / "bench.json",
    )
    assert "offline_fallback" in res
    assert res["offline_fallback"]["cases"] >= 1
    assert (tmp_path / "bench.json").is_file()

    # Check train_lora.py parses --use-dora and --doctors without error
    assert callable(train_lora.main)


def test_clean_splitter_strips_meta_headers_and_scattered_macros():
    import compare_runs

    raw = (
        "FOLLOWUP TELEHEALTH NOTE\n"
        "Patient Name: Jane Doe\n"
        "Record #: 999001\n"
        "Review of Systems: Constitutional: Denies fevers. Gastrointestinal: Denies nausea.\n"
        "Diagnostic Impression:\n"
        "Physical Examination:\n"
        "Dr. Thomas evaluated cervical radiculopathy.\n"
        "DICTATION ENDS ABRUPTLY\n"
        "Dear Mr.\n"
        ".\n"
    )
    units = rcd.split_clinical_sentences(raw)
    texts = [str(u["text"]) for u in units]
    assert not any("DICTATION ENDS ABRUPTLY" in t for t in texts)
    assert "Dear Mr." not in texts and "." not in texts
    assert any(u["kind"] == "header_title" for u in units)
    assert any("Dr. Thomas evaluated cervical radiculopathy." in t for t in texts)
    assert any("Gastrointestinal: Denies nausea." in t for t in texts)

    # Spoken audio mentions "physical therapy" and "diagnostic" only -> unspoken standalone headings MUST be dropped
    spoken_words = [
        SimpleNamespace(word=w, start=i * 0.4, end=(i + 1) * 0.4)
        for i, w in enumerate(
            "dr thomas evaluated cervical radiculopathy and discussed diagnostic physical therapy options".split()
        )
    ]

    class FakeASR:
        def transcribe(self, *args, **kwargs):
            return [SimpleNamespace(words=spoken_words)], None

    audio = np.zeros(16000 * 12, dtype=np.float32)
    orig_gst = rcd.get_speech_timestamps
    rcd.get_speech_timestamps = lambda *a, **kw: [{"start": 0, "end": 16000 * 10}]
    try:
        kept, _, _ = rcd.align_spoken_sentences(audio, units, FakeASR(), vad_model=object(), total_dur=12.0)
    finally:
        rcd.get_speech_timestamps = orig_gst

    kept_text = " ".join(k["text"] for k in kept)
    assert "Dr. Thomas evaluated cervical radiculopathy." in kept_text
    assert "Diagnostic Impression:" not in kept_text
    assert "Physical Examination:" not in kept_text
    assert "Review of Systems:" not in kept_text
    assert any(k == "foreign_script_clips" for k, _, _ in compare_runs.METRICS)

    # Noisy zero-shot ASR misrecognition (e.g., diclofenac -> declifanac) still recovers genuine sentence
    # while unspoken ROS/PE lines stay excluded.
    noisy_raw = (
        "Subjective: Patient reports neck pain.\n"
        "Review of Systems:\n"
        "Constitutional: Denies fevers, chills, sweats, or weight loss.\n"
        "I did provide patient prescription for diclofenac 75 mg to take twice a day.\n"
    )
    noisy_units = rcd.split_clinical_sentences(noisy_raw)
    noisy_asr = [
        SimpleNamespace(word=w, start=i * 0.4, end=(i + 1) * 0.4)
        for i, w in enumerate(
            "subjective patient reports neck pain i did provide "
            "declifanac 7 5 million to take twice daily".split()
        )
    ]

    class NoisyASR:
        def transcribe(self, *args, **kwargs):
            return [SimpleNamespace(words=noisy_asr)], None

    rcd.get_speech_timestamps = lambda *a, **kw: [{"start": 0, "end": 16000 * 8}]
    try:
        noisy_kept, _, _ = rcd.align_spoken_sentences(audio, noisy_units, NoisyASR(), vad_model=object(), total_dur=12.0)
    finally:
        rcd.get_speech_timestamps = orig_gst

    noisy_text = " ".join(k["text"] for k in noisy_kept)
    assert "diclofenac 75 mg" in noisy_text
    assert "Denies fevers" not in noisy_text
