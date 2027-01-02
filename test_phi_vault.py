"""Self-contained pytest suite for pipeline/phi_vault.py (HIPAA 18 Safe Harbor identifiers, TTL vault, audit log)."""
from __future__ import annotations

import json
import threading
import time

import pytest

from pipeline.phi_vault import (
    PhiAuditLogger,
    PhiSessionExpiredError,
    PhiVault,
)


def test_all_18_safe_harbor_identifiers_redacted_and_round_tripped(tmp_path):
    log_path = tmp_path / "phi_audit.jsonl"
    vault = PhiVault(default_ttl_sec=600.0, log_path=log_path)
    sid = vault.create_session(preserve_names=["Thomas F. Roush, M.D.", "Dr. Roush"])

    synthetic_note = (
        "Patient Name: Angel Ortiz\n"
        "Record #: 230379\n"
        "Date: 11/10/2026\n"
        "Date of Birth: 05/14/1934\n"
        "Date of Injury: 08/19/2024\n"
        "Dear Mr. Ortiz:\n"
        "The patient is a 92-year-old male residing at 742 Evergreen Terrace, Apt 4B, "
        "Orlando, FL 32801 (also mailing P.O. Box 90210, Orange County). "
        "He was referred by Steven T. Puccio, D.O. after imaging at Palm Beach MRI and "
        "evaluation at Bethesda East Hospital. Dr. Puccio noted follow-up on March 15 and 10/01/17/2026.\n"
        "Contact: Phone (561) 555-0199, Fax: 561-555-0188, Email: angel.ortiz@example.org.\n"
        "Identifiers: SSN 123-45-6789, Chart # CH-998877, Member ID POL-445566, "
        "Account # AC-778899, License # DL-88776655, VIN 1HGCM82633A004352, "
        "Plate # XYZ-9876, UDI DEV-55443322, Claim # CLM-2026-8812.\n"
        "Portal: https://portal.examplehealth.org/patient/230379 from IP 192.168.10.42 "
        "and IPv6 2001:0db8:85a3:0000:0000:8a2e:0370:7334.\n"
        "Biometric voiceprint ID VP-99812 and photo ID headshot_230379.jpg.\n"
        "Dictated by Thomas F. Roush, M.D. (Dr. Roush)."
    )

    redacted, meta, repl_map = vault.redact_text(
        sid,
        synthetic_note,
        preserve_names=["Thomas F. Roush, M.D.", "Dr. Roush"],
    )

    # Primary backward-compatible header tokens + distinct surname token
    assert "[PATIENT_NAME]" in redacted
    assert "[RECORD_ID]" in redacted
    assert "[VISIT_DATE]" in redacted
    assert "[DOB]" in redacted
    assert "[DOI]" in redacted
    assert "Dear Mr. [PATIENT_SURNAME]:" in redacted

    # Dictating physician preserved
    assert "Thomas F. Roush, M.D." in redacted
    assert "Dr. Roush" in redacted

    # Zero raw PHI strings remain in redacted text
    forbidden_raw = [
        "Angel Ortiz", "Ortiz", "230379", "11/10/2026", "05/14/1934", "08/19/2024",
        "92-year-old", "742 Evergreen Terrace", "Orlando, FL", "32801", "P.O. Box 90210",
        "Orange County", "Steven T. Puccio, D.O.", "Dr. Puccio", "Palm Beach MRI",
        "Bethesda East Hospital", "March 15", "10/01/17/2026", "(561) 555-0199",
        "561-555-0188", "angel.ortiz@example.org", "123-45-6789", "CH-998877",
        "POL-445566", "AC-778899", "DL-88776655", "1HGCM82633A004352", "XYZ-9876",
        "DEV-55443322", "CLM-2026-8812", "https://portal.examplehealth.org/patient/230379",
        "192.168.10.42", "2001:0db8:85a3:0000:0000:8a2e:0370:7334", "VP-99812",
        "headshot_230379.jpg",
    ]
    for raw in forbidden_raw:
        assert raw not in redacted, f"Raw PHI leaked into redacted text: {raw!r}\n{redacted}"

    assert meta["patient_name"] == "Angel Ortiz"
    assert meta["record_number"] == "230379"
    assert repl_map["[PATIENT_NAME]"] == "Angel Ortiz"
    assert repl_map["[PATIENT_SURNAME]"] == "Ortiz"

    # Exact round-trip rehydration
    rehydrated = vault.rehydrate(sid, redacted)
    assert rehydrated == synthetic_note
    assert vault.find_unrehydrated_tokens(rehydrated) == []


def test_clinical_guards_preserve_scores_spine_cpts_eponyms_and_ages(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session(preserve_names=["Thomas F. Roush, M.D."])

    clinical_body = (
        "Patient Name: Jane Doe\n"
        "Record #: 554433\n"
        "Date: 11/12/2026\n"
        "HPI: 45-year-old female with neck pain 6-7/10 at C3-4 and L4-S1. "
        "Takes gabapentin 300 mg nightly. CPT 22551 and CPT 63047 discussed; "
        "estimated surgical cost is $180,000. Medicare coverage verified.\n"
        "Physical Exam: Strength 5-/5 in deltoids. Spurling, Hoffmann, Babinski, "
        "Tinel, Phalen, Lasegue, Patrick, and FABER tests negative. Chiari malformation absent. "
        "Medtronic implant discussed. Refer to Physical Therapy Clinic. Thomas F. Roush, M.D. dictating."
    )

    redacted, _, _ = vault.redact_text(sid, clinical_body, preserve_names=["Thomas F. Roush, M.D."])

    assert "Jane Doe" not in redacted
    assert "554433" not in redacted
    assert "11/12/2026" not in redacted

    preserved_tokens = [
        "45-year-old", "6-7/10", "5-/5", "C3-4", "L4-S1", "300 mg",
        "22551", "63047", "$180,000", "Medicare",
        "Spurling", "Hoffmann", "Babinski", "Tinel", "Phalen",
        "Lasegue", "Patrick", "FABER", "Chiari", "Medtronic",
        "Physical Therapy Clinic", "Thomas F. Roush, M.D.",
    ]
    for tok in preserved_tokens:
        assert tok in redacted, f"Clinical token wrongly redacted: {tok!r}\n{redacted}"

    assert vault.rehydrate(sid, redacted) == clinical_body


def test_variant_overlap_safety_and_deterministic_reuse(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()

    text = (
        "Patient Name: Angel Ortiz\n"
        "Dear Mr. Ortiz:\n"
        "Referred by Steven T. Puccio, D.O. Follow-up note from Dr. Puccio states "
        "Dr. Puccio reviewed MRI at Oakwood Medical Center. "
        "Dear Mr. Ortiz: please call Oakwood Medical Center."
    )
    redacted, _, repl_map = vault.redact_text(sid, text)

    # Distinct tokens for Steven T. Puccio, D.O. vs Dr. Puccio
    assert redacted.count("Dr. Puccio") == 0
    assert "Steven T. Puccio, D.O." not in redacted
    assert repl_map["[PATIENT_NAME]"] == "Angel Ortiz"
    assert repl_map["[PATIENT_SURNAME]"] == "Ortiz"

    # Deterministic reuse for repeated surface forms
    person_tokens = [k for k in repl_map if k.startswith("[PERSON_")]
    assert len(person_tokens) == 2
    assert redacted.count("[PATIENT_SURNAME]") == 2

    restored = vault.rehydrate(sid, redacted)
    assert "Dr. Dr." not in restored
    assert "Dear Mr. Angel Ortiz" not in restored
    assert restored == text


def test_recursive_redact_value_and_error_sanitization(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()
    vault.redact_text(sid, "Patient Name: Maria Vega\nRecord #: 991122\nDate: 11/19/2026")

    payload = {
        "prior_res": {
            "resolved": [
                {
                    "source_doc_id": "991122",
                    "content": "Maria Vega (DOB 04/05/1979) seen at Harbor Spine Center, Tampa, FL 33602.",
                }
            ]
        },
        "low_conf_spans": [{"text": "Maria Vega reported pain on August 19, 2024", "min_prob": 0.41}],
        "asr_review_flags": [{"original": "Dr. Henderson at (813) 555-0144", "action": "flagged"}],
    }

    redacted_payload = vault.redact_value(sid, payload)
    serialized = json.dumps(redacted_payload)
    for raw in ["Maria Vega", "991122", "04/05/1979", "Harbor Spine Center", "Tampa, FL", "33602", "August 19, 2024", "Dr. Henderson", "(813) 555-0144"]:
        assert raw not in serialized, f"Leaked PHI in redacted_value: {raw}"

    restored = vault.rehydrate(sid, redacted_payload)
    assert restored == payload

    # Error sanitization strips both session PHI and unseen PHI
    safe_err = vault.sanitize_error(
        ValueError("Bedrock failed for Maria Vega (SSN 123-45-6789, email test@clinic.org)"),
        session_id=sid,
    )
    assert "Maria Vega" not in safe_err
    assert "123-45-6789" not in safe_err
    assert "test@clinic.org" not in safe_err


def test_ttl_expiration_purge_and_zero_phi_audit_log(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRIBIN_PHI_VAULT_TTL_SEC", "42")
    log_path = tmp_path / "phi_audit.jsonl"
    vault = PhiVault(log_path=log_path)
    assert vault.default_ttl_sec == 42.0

    sid_short = vault.create_session(ttl_sec=0.05)
    red, _, _ = vault.redact_text(sid_short, "Patient Name: Carlos Mendez\nRecord #: 774411")
    vault.log_bedrock_request(sid_short, model_id="us.anthropic.claude-haiku-5-5", region="us-east-1")

    # Wait for TTL expiration
    time.sleep(0.08)

    # Rehydrate MUST fail closed with PhiSessionExpiredError and log PURGE_EXPIRED
    with pytest.raises(PhiSessionExpiredError):
        vault.rehydrate(sid_short, red)
    assert not vault.session_exists(sid_short)

    # Unrehydrated token detection helper
    assert vault.find_unrehydrated_tokens({"a": ["Hello [PATIENT_NAME]", "[RECORD_ID]"]}) == [
        "[PATIENT_NAME]",
        "[RECORD_ID]",
    ]

    # Explicit purge_session & clear_all
    sid2 = vault.create_session(ttl_sec=300.0)
    vault.redact_text(sid2, "Patient Name: Nora Patel\nPhone: 203-555-0177")
    assert vault.purge_session(sid2) is True
    assert vault.purge_session(sid2) is False
    with pytest.raises(PhiSessionExpiredError):
        vault.rehydrate(sid2, "[PATIENT_NAME]")

    sid3 = vault.create_session(ttl_sec=300.0)
    vault.redact_text(sid3, "Patient Name: Liam Brooks")
    assert vault.clear_all() == 1

    # Verify JSONL audit log contains all expected lifecycle events and ZERO raw PHI
    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = {row["event"] for row in lines}
    assert {"SESSION_CREATE", "REDACT", "BEDROCK_REQUEST", "PURGE_EXPIRED", "PURGE_EXPLICIT", "CLEAR_ALL"}.issubset(events)

    raw_audit_txt = log_path.read_text(encoding="utf-8")
    for raw_phi in ["Carlos Mendez", "774411", "Nora Patel", "203-555-0177", "Liam Brooks"]:
        assert raw_phi not in raw_audit_txt

    # Audit logger must also reject/strip forbidden PHI meta keys if passed directly
    logger = PhiAuditLogger(log_path=tmp_path / "strict_audit.jsonl")
    entry = logger.log_event(
        "REDACT",
        "phi_test",
        meta={"transcript": "Secret patient John Smith", "patient_name": "John Smith", "model_id": "us.amazon.nova-lite-v1:0"},
    )
    assert "transcript" not in entry["meta"]
    assert "patient_name" not in entry["meta"]
    assert entry["meta"]["model_id"] == "us.amazon.nova-lite-v1:0"
    assert "John Smith" not in (tmp_path / "strict_audit.jsonl").read_text(encoding="utf-8")


def test_vault_thread_safety(tmp_path):
    vault = PhiVault(default_ttl_sec=60.0, log_path=tmp_path / "threaded_audit.jsonl")
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            sid = vault.create_session()
            txt = f"Patient Name: TestUser{idx} Alpha\nRecord #: 800{idx:03d}\nEmail: u{idx}@example.com"
            red, _, _ = vault.redact_text(sid, txt)
            assert f"TestUser{idx} Alpha" not in red
            restored = vault.rehydrate(sid, red)
            assert restored == txt
            assert vault.purge_session(sid) is True
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert vault.clear_all() == 0


def test_phi_vault_short_and_allowlisted_surnames_in_honorifics(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")

    sid1 = vault.create_session()
    t1 = "Patient Name: Wei Li\nDear Mr. Li:\nPlease follow up."
    red1, _, repl1 = vault.redact_text(sid1, t1)
    assert "Li" not in red1
    assert "Dear Mr. [PATIENT_SURNAME]:" in red1
    assert repl1["[PATIENT_SURNAME]"] == "Li"
    assert vault.rehydrate(sid1, red1) == t1

    sid2 = vault.create_session()
    t2 = "Patient Name: Elena May\nDear Ms. May:\nMay return in 4 weeks."
    red2, _, repl2 = vault.redact_text(sid2, t2)
    assert "Dear Ms. [PATIENT_SURNAME]:" in red2
    assert "May return in 4 weeks." in red2  # standalone 'May' verb not clobbered
    assert repl2["[PATIENT_SURNAME]"] == "May"
    assert vault.rehydrate(sid2, red2) == t2


def test_phi_vault_shared_firstname_respects_preserved_provider(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session(preserve_names=["Thomas F. Roush, M.D.", "Dr. Roush"])

    txt = (
        "Patient Name: Thomas Smith\n"
        "Record #: 102030\n"
        "HPI: Thomas reports neck pain.\n"
        "Dictated by Thomas F. Roush, M.D. (Dr. Roush)."
    )
    red, _, _ = vault.redact_text(sid, txt, preserve_names=["Thomas F. Roush, M.D.", "Dr. Roush"])
    assert "Thomas Smith" not in red
    assert "Thomas reports neck pain." not in red
    assert "Thomas F. Roush, M.D." in red
    assert "Dr. Roush" in red
    assert vault.rehydrate(sid, red) == txt


def test_phi_vault_middle_initial_and_case_insensitive_redact_value(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()

    txt = "Patient Name: John A. Smith\nRecord #: 12345\nHPI: Neck pain."
    red, meta, _ = vault.redact_text(sid, txt)
    assert meta["patient_name"] == "John A. Smith"
    assert "John A. Smith" not in red
    assert "Smith" not in red
    assert "[PATIENT_NAME]" in red

    # Lowercase occurrences in low_conf_spans / asr_review_flags / prior_res
    red_val = vault.redact_value(sid, {"low_conf": ["john a. smith reported smith pain"]})
    assert "john a. smith" not in json.dumps(red_val).lower()
    assert "smith" not in json.dumps(red_val).lower()
    assert vault.rehydrate(sid, red_val) == {"low_conf": ["John A. Smith reported Smith pain"]}


def test_phi_vault_month_year_and_spine_level_guards(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()

    txt = (
        "Patient Name: Alex Rivera\n"
        "HPI: Injury occurred in August 2024 and follow-up imaging in 08/2024; "
        "surgical fusion at T10-11-12 and C3-4-5 and L4-5-S1. "
        "Year of birth reference in 2024 is allowed as bare year."
    )
    red, _, _ = vault.redact_text(sid, txt)
    assert "August 2024" not in red
    assert "08/2024" not in red
    assert "T10-11-12" in red
    assert "C3-4-5" in red
    assert "L4-5-S1" in red
    assert "in 2024" in red
    assert vault.rehydrate(sid, red) == txt


def test_phi_vault_street_address_does_not_cross_newline_or_swallow_doctor_title(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()

    txt = (
        "Record #: 401122\n"
        "Referred by Dr. Marcus Vance\n"
        "Address: 161 Medical Circle Suite 200, Jupiter, FL 33458\n"
        "Note: Follow up with Dr. Vance."
    )
    red, meta, _ = vault.redact_text(sid, txt)
    assert meta["record_number"] == "401122"
    assert "Record #: [RECORD_ID]\nReferred by [PERSON_1]" in red or "Record #: [RECORD_ID]\nReferred by [PERSON_" in red
    assert "401122" not in red
    assert "Marcus Vance" not in red
    assert "161 Medical Circle Suite 200" not in red
    assert "33458" not in red
    assert "[ADDRESS_" in red
    assert vault.rehydrate(sid, red) == txt

    # Bare person name in subsequent redact_value call (e.g. auto_repair uncovered_sentences) must ALSO be redacted!
    red2 = vault.redact_value(sid, ["Marcus Vance reviewed the cervical MRI."])
    assert "Marcus Vance" not in red2[0]
    assert vault.rehydrate(sid, red2) == ["Marcus Vance reviewed the cervical MRI."]


def test_phi_vault_same_call_bare_person_core_redaction_and_preservation(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session(preserve_names=["Dr. Thomas Roush", "Thomas Roush"])

    txt = (
        "Patient Name: Jordan Avery\n"
        "Referred by Dr. Marcus Vance at Mercy Spine Hospital.\n"
        "Later Marcus Vance reviewed the MRI.\n"
        "Dictated by Dr. Thomas Roush; Thomas Roush signed the note."
    )
    red, _, repl_map = vault.redact_text(
        sid,
        txt,
        preserve_names=["Dr. Thomas Roush", "Thomas Roush"],
    )
    assert "Marcus Vance" not in red
    assert "[PERSON_1]" in red
    assert "[PERSON_2]" in red
    assert repl_map["[PERSON_1]"] == "Dr. Marcus Vance"
    assert repl_map["[PERSON_2]"] == "Marcus Vance"
    assert "Dr. Thomas Roush" in red
    assert "Thomas Roush signed the note." in red

    restored = vault.rehydrate(sid, red)
    assert "Dr. Dr." not in restored
    assert restored == txt


def test_phi_vault_multiword_surname_tokenization_and_rehydration(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")

    sid1 = vault.create_session()
    t1 = (
        "Patient Name: Marcus De La Cruz\n"
        "Dear Mr. De La Cruz:\n"
        "De La Cruz reports steady improvement."
    )
    red1, meta1, repl1 = vault.redact_text(sid1, t1)
    assert meta1["patient_name"] == "Marcus De La Cruz"
    assert "De La Cruz" not in red1
    assert "Dear Mr. [PATIENT_SURNAME]:" in red1
    assert red1.count("[PATIENT_SURNAME]") == 2
    assert repl1["[PATIENT_NAME]"] == "Marcus De La Cruz"
    assert repl1["[PATIENT_SURNAME]"] == "De La Cruz"
    assert vault.rehydrate(sid1, red1) == t1

    sid2 = vault.create_session()
    t2 = (
        "Patient Name: Elena Van Der Berg\n"
        "Dear Ms. Van Der Berg:\n"
        "Follow up with Van Der Berg in 4 weeks."
    )
    red2, _, repl2 = vault.redact_text(sid2, t2)
    assert "Van Der Berg" not in red2
    assert "Dear Ms. [PATIENT_SURNAME]:" in red2
    assert repl2["[PATIENT_SURNAME]"] == "Van Der Berg"
    assert vault.rehydrate(sid2, red2) == t2

    sid3 = vault.create_session()
    t3 = (
        "Patient Name: Jean St. Clair\n"
        "Dear Mrs. St. Clair:\n"
        "St. Clair is cleared for modified duty."
    )
    red3, _, repl3 = vault.redact_text(sid3, t3)
    assert "St. Clair" not in red3
    assert "Dear Mrs. [PATIENT_SURNAME]:" in red3
    assert repl3["[PATIENT_SURNAME]"] == "St. Clair"
    assert vault.rehydrate(sid3, red3) == t3

    # First name matching a particle ('Van') must not be swallowed into the surname
    sid4 = vault.create_session()
    t4 = "Patient Name: Van Morrison\nDear Mr. Morrison:\nMorrison doing well."
    red4, _, repl4 = vault.redact_text(sid4, t4)
    assert repl4["[PATIENT_SURNAME]"] == "Morrison"
    assert vault.rehydrate(sid4, red4) == t4


def test_phi_vault_four_part_dob_and_doi_header_extraction(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()
    txt = (
        "Patient Name: Clara Sterling\n"
        "Record #: 554433\n"
        "Date: 11/20/2026\n"
        "Date of Birth: 05/12/31/1980\n"
        "Date of Injury: 08-01-19-2024\n"
        "Subjective: Neck pain 6/10."
    )
    red, meta, _ = vault.redact_text(sid, txt)
    assert meta["dob"] == "05/12/31/1980"
    assert meta["doi"] == "08-01-19-2024"
    assert "[DOB]" in red
    assert "[DOI]" in red
    assert "05/12/31/1980" not in red
    assert "08-01-19-2024" not in red
    assert vault.rehydrate(sid, red) == txt


def test_phi_vault_single_and_multiword_clinician_bare_rementions_and_allowlist(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()
    txt = (
        "Patient Name: Jordan Avery\n"
        "Referred by Dr. Vance and Dr. Hendrik Van Der Berg.\n"
        "Later Vance and Van Der Berg reviewed the MRI.\n"
        "Physical Exam: Spurling, Hoffmann, Normal, General, Spine, Pain 6/10."
    )
    red, _, _ = vault.redact_text(sid, txt)
    for raw in ("Vance", "Hendrik", "Van Der Berg", "Berg"):
        assert raw not in red, f"Leaked {raw!r}: {red}"
    for preserved in ("MRI", "Spurling", "Hoffmann", "Normal", "General", "Spine", "Pain", "6/10"):
        assert preserved in red, f"Allowlisted term {preserved!r} redacted: {red}"
    assert vault.rehydrate(sid, red) == txt

    # Subsequent redact_value (e.g. low_conf_spans) also scrubs bare 'Vance' and 'Van Der Berg'
    red_spans = vault.redact_value(sid, [{"word": "Vance"}, {"word": "Van Der Berg"}])
    assert red_spans[0]["word"] != "Vance"
    assert red_spans[1]["word"] != "Van Der Berg"
    assert vault.rehydrate(sid, red_spans) == [{"word": "Vance"}, {"word": "Van Der Berg"}]


def test_phi_vault_hardened_phones_bare_names_and_residual_check(tmp_path):
    from pipeline.phi_vault import detect_residual_phi

    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()
    txt = (
        "Patient saw John Miller last week and spoke with maria garcia today. "
        "Phone: 555/123-4567, mobile 5551234567, call 555-9876, intl +44 207-946-0958. "
        "Physical Exam: Spurling positive, Hoffmann negative, Babinski downgoing."
    )
    red, _, _ = vault.redact_text(sid, txt)
    for leaked in ("John Miller", "maria garcia", "555/123-4567", "5551234567", "555-9876"):
        assert leaked not in red, f"PHI leaked {leaked!r}: {red}"
    for clinical in ("Spurling", "Hoffmann", "Babinski"):
        assert clinical in red, f"Clinical eponym wrongly masked: {clinical}"
    assert detect_residual_phi(red) == []
    assert detect_residual_phi("Call me at 555-234-5678") != []
    assert detect_residual_phi("Email foo@example.com") == ["EMAIL"]
    assert detect_residual_phi("SSN 123-45-6789") == ["SSN"]


def test_phi_vault_18_id_asr_lowercase_and_missing_id_hardening(tmp_path):
    from pipeline.phi_vault import detect_residual_phi

    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()
    txt = (
        "Patient Name: Elena Morales\n"
        "elena arrived with her husband Carlos. mr. ortiz reviewed the chart.\n"
        "Born january 5, 1940, seen 12.05.2026 and 5th of march 2025.\n"
        "Patient is 92. Also documented as ninety-two-year-old and 93F.\n"
        "Lives at 123 oak street apt 4b, miami, florida 33101.\n"
        "Fax: 3055551234. SSN 123 45 6789 and 123.45.6789.\n"
        "Med Rec #987654, Encounter #445566, FIN #778899, WC #WC-2026-881.\n"
        "Prior Auth #PA-123456, Accession #ACC-9911, Implant #IMP-5544.\n"
        "Vehicle 1HGCM82633A123456, Passport #A9876543, Aetna ID AET123456.\n"
        "Server fe80::1 and 2001:db8::8a2e:370:7334.\n"
        "Exam: Spurling positive, Hoffmann negative, pain 6-7/10, strength 5-/5, "
        "CPT 22551, patient may return, strength may 5/5."
    )
    red, _, _ = vault.redact_text(sid, txt)
    must_redact = (
        "Elena Morales", "elena", "Carlos", "ortiz",
        "january 5, 1940", "12.05.2026", "5th of march 2025",
        "92", "ninety-two-year-old", "93F",
        "123 oak street apt 4b", "miami, florida", "33101",
        "3055551234", "123 45 6789", "123.45.6789",
        "987654", "445566", "778899", "WC-2026-881",
        "PA-123456", "ACC-9911", "IMP-5544",
        "1HGCM82633A123456", "A9876543", "AET123456",
        "fe80::1", "2001:db8::8a2e:370:7334",
    )
    for raw in must_redact:
        assert raw not in red, f"PHI leaked {raw!r} in:\n{red}"

    must_preserve = (
        "Spurling", "Hoffmann", "6-7/10", "5-/5", "22551", "patient may return", "may 5/5",
    )
    for clin in must_preserve:
        assert clin in red, f"Clinical text wrongly redacted {clin!r} in:\n{red}"

    assert detect_residual_phi(red) == []
    assert "IPV6" in detect_residual_phi("addr fe80::1")
    assert "VIN" in detect_residual_phi("car 1HGCM82633A123456")
    assert "OTHER_ID" in detect_residual_phi("Prior Auth #PA-123456")
    assert "SSN" in detect_residual_phi("ssn 123 45 6789")
    assert vault.rehydrate(sid, red) == txt


def test_phi_vault_non_person_relative_words_not_redacted(tmp_path):
    vault = PhiVault(log_path=tmp_path / "audit.jsonl")
    sid = vault.create_session()
    txt = "Wife present at visit. Father deceased. Mother healthy. Spouse works locally."
    red, _, _ = vault.redact_text(sid, txt)
    for word in ("present", "deceased", "healthy", "works"):
        assert word in red, f"Non-name word wrongly redacted {word!r}: {red}"


def test_phi_audit_logger_accepts_api_access_denied_and_status_code(tmp_path):
    log_path = tmp_path / "audit.jsonl"
    vault = PhiVault(log_path=log_path)
    entry = vault.audit_logger.log_event(
        "API_ACCESS_DENIED",
        "auth_guard",
        meta={"endpoint": "/v1/jobs", "method": "GET", "status_code": 401},
    )
    assert entry["event"] == "API_ACCESS_DENIED"
    assert entry["meta"]["status_code"] == 401





