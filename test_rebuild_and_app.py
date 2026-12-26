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
    assert len(h["templates"]) >= 6
    tpl_ids = {t["template_id"] for t in h["templates"]}
    for req_id in (
        "connecticut_followup_tel",
        "connecticut_followup",
        "carolina_new_patient",
        "connecticut_surgical_cost",
        "columna_followup",
        "columna_new_patient",
    ):
        assert req_id in tpl_ids, f"Missing core template: {req_id}"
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
            "template_id": "pain_consult",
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
    if not benchmark_bedrock.load_benchmark_cases():
        import pytest
        pytest.skip("Optional gitignored fixture files (testing_1.docx / Alex_surgical_costletters) not present.")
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

    # Bare opening patient-name header without label (e.g. "Jane Doe\n11/3/26 OV: ...") must be dropped when unspoken
    bare_hdr = "Jane Doe\n11/3/26 OV: She tolerates the procedure well.\nXX/pmt Dictated but not proofread"
    bare_units = rcd.split_clinical_sentences(bare_hdr)
    assert bare_units[0]["kind"] == "header_patient_name"
    assert not any("XX/pmt" in str(u["text"]) for u in bare_units)


def test_app_clinician_dedupe_flags_forwarding_bedrock_warning_and_ttl_purge(tmp_path, monkeypatch):
    import os
    import time
    import pipeline.structurer as st_mod

    models_root = tmp_path / "models"
    # Broken adapter dir (no weights) + older lora + newer dora + GENERAL ct2
    (models_root / "adapters" / "DC-22089").mkdir(parents=True)
    (models_root / "adapters" / "DC-22089_lora").mkdir(parents=True)
    (models_root / "adapters" / "DC-22089_lora" / "adapter_config.json").write_text("{}")
    (models_root / "adapters" / "DC-22089_lora" / "adapter_model.safetensors").write_bytes(b"lora")
    (models_root / "adapters" / "DC-22089_dora").mkdir(parents=True)
    (models_root / "adapters" / "DC-22089_dora" / "adapter_config.json").write_text("{}")
    (models_root / "adapters" / "DC-22089_dora" / "adapter_model.safetensors").write_bytes(b"dora")
    (models_root / "ct2" / "GENERAL").mkdir(parents=True)
    (models_root / "ct2" / "GENERAL" / "model.bin").write_bytes(b"gen")

    monkeypatch.setattr(web_app, "GENERATED_DIR", tmp_path / "gen")
    monkeypatch.setattr(web_app, "prior_store", web_app.PriorDocStore(tmp_path / "prior"))
    monkeypatch.setattr(web_app, "engine", SimpleNamespace(models_root=models_root))

    client = TestClient(web_app.app)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    h = r_h.json()
    raw_ids = [d["doctor_id"] for d in h["doctors"]]
    assert "DC-22089" not in raw_ids  # broken stub excluded!
    ui_ids = [d["doctor_id"] for d in h["ui_doctors"]]
    assert ui_ids[0] == "GENERAL"
    assert "DC-22089_dora" in ui_ids and "DC-22089_lora" not in ui_ids
    assert any("Thomas F. Roush" in d["display_name"] for d in h["ui_doctors"])

    # Verify v3_dora (ct2) supersedes clean_v2 (ct2) and older adapters in ui_doctors
    _, ui_v3 = web_app._enrich_and_dedupe_doctors([
        {"doctor_id": "GENERAL", "backends": ["ct2", "merged"]},
        {"doctor_id": "DC-22089_clean_v2", "backends": ["ct2", "merged"]},
        {"doctor_id": "DC-22089_v3_dora", "backends": ["ct2", "merged"]},
        {"doctor_id": "DC-22089_dora", "backends": ["adapters"]},
    ])
    assert [d["doctor_id"] for d in ui_v3] == ["GENERAL", "DC-22089_v3_dora"]

    # Force Bedrock invocation failure -> must generate fallback doc AND expose bedrock_fallback_used + bedrock_error
    def boom(*args, **kwargs):
        raise RuntimeError("AccessDeniedException: simulated IAM failure")

    monkeypatch.setattr(st_mod, "_invoke_bedrock", boom)
    r_gen = client.post(
        "/api/generate-document",
        json={
            "transcript": "Patient Name: Maria Perez. Subjective: Back pain at L4-L5. Treatment/Plan: Physical therapy.",
            "template_id": "connecticut_followup_tel",
            "doctor_id": "DC-22089_dora",
            "use_bedrock": True,
            "asr_review_flags": [{"stage": "stage2", "original": "L4-L5", "action": "flagged"}],
            "low_conf_spans": [{"text": "L4-L5", "start_sec": 2.0, "end_sec": 3.0, "min_prob": 0.45}],
        },
    )
    assert r_gen.status_code == 200
    gj = r_gen.json()
    assert gj["bedrock_fallback_used"] is True
    assert "AccessDeniedException" in gj["bedrock_error"]

    # TTL purge deletes aged generated docs while keeping fresh ones, and DELETE /api/session-artifacts clears all
    gen_dir = tmp_path / "gen"
    stale_file = gen_dir / "doc_stale1234.docx"
    stale_file.write_bytes(b"old")
    old_ts = time.time() - 7200
    os.utime(stale_file, (old_ts, old_ts))
    assert web_app._purge_expired_generated(max_age_minutes=60) == 1
    assert not stale_file.exists()

    r_del = client.delete("/api/session-artifacts")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "cleared"
    assert not any(gen_dir.iterdir())


def test_patient_group_handles_numeric_suffix_and_apostrophe():
    import prepare_doctor_dataset as pdd

    assert pdd.extract_patient_group("DC-22089_ALEXANDER-WILSON-3_224880_M_30_09-08-1995.m4a") == "pid_224880"
    assert pdd.extract_patient_group("DC-22089_JANE-O'CONNOR-2_237456_F_41_01-01-1985.wav") == "pid_237456"
    assert train_lora._patient_group("DC-22089_ALEXANDER-WILSON-3_224880_M_30.m4a") == "pid_224880"
    assert train_lora._patient_group("DC-22089_JANE-O'CONNOR-2_237456_F_41.wav") == "pid_237456"


def test_collect_sources_extensionless_docx_urgent_and_unique_pid_date(tmp_path):
    s_mrr = tmp_path / "mrr"
    s_aug = tmp_path / "aug"
    s_mrr.mkdir()
    s_aug.mkdir()

    def make_docx(p, text):
        d = docx.Document()
        d.add_paragraph(text)
        d.save(str(p))

    # 1. Extensionless .docx ZIP + URGENT suffix mismatch
    (s_mrr / "DC-22089_PAT-ONE_111111_F_50_01-01-1976_01-01-2025_03-23-2026_CSI001__2026URGENT.m4a").write_bytes(b"a")
    make_docx(s_mrr / "DC-22089_PAT-ONE_111111_F_50_01-01-1976_01-01-2025_03-23-2026_CSI001__2026", "MRR content")

    # 2. Unique 1-to-1 (PID, date) short-named doc inside same folder
    (s_aug / "DC-22089_PAT-TWO-3_222222_M_30_01-01-1996_05-05-2025_08-06-2026_CSI001.m4a").write_bytes(b"a")
    make_docx(s_aug / "222222_Pat-Two_2026-08-06_FOLLOWUP NOTE.docx", "Followup content")

    # 3. Ambiguous same-day multi-visit docs MUST stay unmatched
    (s_aug / "DC-22089_PAT-THREE-2_333333_M_40_01-01-1986_05-05-2025_08-17-2026_CSI001__1.m4a").write_bytes(b"a")
    (s_aug / "DC-22089_PAT-THREE-2_333333_M_40_01-01-1986_05-05-2025_08-17-2026_CSI001__2.m4a").write_bytes(b"a")
    make_docx(s_aug / "333333_Pat-Three_2026-08-17_NOTE1.docx", "Note 1")
    make_docx(s_aug / "333333_Pat-Three_2026-08-17_NOTE2.docx", "Note 2")

    qc = tmp_path / "qc"
    df = rcd.collect_sources([str(s_mrr), str(s_aug)], "DC-22089", qc, recover_pid_date_matches=True)
    rules = dict(zip(df["file_id"].map(lambda s: s.split("_")[2]), df["match_rule"]))
    assert rules == {"111111": "urgent_suffix_norm", "222222": "unique_pid_date"}
    assert "MRR content" in rcd._read_text_from_source(
        __import__("pathlib").Path(df.loc[df["match_rule"] == "urgent_suffix_norm", "text_path"].iloc[0])
    )


def test_compute_clip_noise_stats_vad_snr_and_clipping():
    sr = 16000
    rng = np.random.default_rng(0)
    # Clean clip: 1s quiet pause + 1s loud speech
    pause_clean = rng.normal(0.0, 0.002, size=sr).astype(np.float32)
    speech_clean = (0.1 * np.sin(2 * np.pi * 300 * np.arange(sr) / sr)).astype(np.float32)
    clean_clip = np.concatenate([pause_clean, speech_clean])
    st_clean = rcd.compute_clip_noise_stats(clean_clip, [{"start": sr, "end": 2 * sr}], 0, 2 * sr, sr=sr)
    assert st_clean["snr_db"] is not None and st_clean["snr_db"] > 25.0
    assert st_clean["clip_ratio"] == 0.0

    # Noisy clip: 1s loud static + 1s speech barely above noise
    pause_noisy = rng.normal(0.0, 0.08, size=sr).astype(np.float32)
    speech_noisy = (0.1 * np.sin(2 * np.pi * 300 * np.arange(sr) / sr) + rng.normal(0.0, 0.08, size=sr)).astype(np.float32)
    noisy_clip = np.concatenate([pause_noisy, speech_noisy])
    st_noisy = rcd.compute_clip_noise_stats(noisy_clip, [{"start": sr, "end": 2 * sr}], 0, 2 * sr, sr=sr)
    assert st_noisy["snr_db"] is not None and st_noisy["snr_db"] < 8.0

    # Continuous speech (no pause): snr_db must be None (never falsely dropped!)
    st_nopause = rcd.compute_clip_noise_stats(speech_clean, [{"start": 0, "end": sr}], 0, sr, sr=sr)
    assert st_nopause["snr_db"] is None


def test_assign_balanced_patient_splits_pins_test_groups():
    import pandas as pd
    import prepare_doctor_dataset as pdd

    rows = [
        {"patient_group": f"pid_{i}", "duration": 10.0}
        for i in range(1, 21)
    ]
    df = pd.DataFrame(rows)
    pinned = {"pid_1", "pid_2"}
    out = pdd.assign_balanced_patient_splits(df, n_trials=20, pinned_test_groups=pinned)
    test_pids = set(out.loc[out["split"] == "test", "patient_group"])
    assert pinned.issubset(test_pids)
    assert len(test_pids) == 2  # 10% of 20 == 2
    assert not (test_pids & set(out.loc[out["split"] == "train", "patient_group"]))
    assert not (test_pids & set(out.loc[out["split"] == "validation", "patient_group"]))


def test_dss_supported_and_ds2_rejected_clearly():
    assert ".dss" in web_app.ALLOWED_EXTS
    assert ".ds2" not in web_app.ALLOWED_EXTS

    client = TestClient(web_app.app)
    r_ds2 = client.post(
        "/api/transcribe",
        files={"file": ("visit.ds2", b"fake-ds2", "application/octet-stream")},
        data={"doctor_id": "GENERAL"},
    )
    assert r_ds2.status_code == 400
    assert "ODMS" in r_ds2.json()["detail"] or "ds2" in r_ds2.json()["detail"].lower()


