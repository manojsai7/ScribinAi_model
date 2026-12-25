"""Unit tests for Stages 1-5: US-English guard, filters, commands, normalization, and guarded lexicon."""
from pathlib import Path

import pytest

from pipeline import WordToken
from pipeline.commands import convert_commands
from pipeline.english_guard import (
    build_us_english_suppress_tokens,
    has_foreign_script,
    strip_foreign_script_tokens,
)
from pipeline.filters import filter_segment
from pipeline.lexicon import apply_lexicon_correction
from pipeline.normalize import normalize_clinical_numbers
from pipeline.runner import run_text_stages_2_to_5


def test_us_english_suppress_tokens_blocks_cjk_hangul_and_keeps_clinical_chars():
    tok_path = Path("models/adapters/DC-22089/tokenizer.json")
    if not tok_path.is_file():
        return
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    suppressed = set(build_us_english_suppress_tokens(tok_path))
    assert len(suppressed) > 10000

    # Verify foreign scripts (Korean, Chinese, Japanese, Russian) are suppressed
    for foreign in ("안녕", "中文", "はい", "привет"):
        ids = tok.encode(foreign, add_special_tokens=False).ids
        assert any(i in suppressed for i in ids), f"Expected {foreign} tokens to be suppressed"

    # Verify English clinical text + degree + smart apostrophe + en/em dash are NOT suppressed
    for ok in ("Cervical disc disruption at C4-5, pain 6-7/10, 50° SLR, Spurling’s sign.", "5–6"):
        ids = tok.encode(ok, add_special_tokens=False).ids
        assert all(i not in suppressed for i in ids), f"Valid clinical text {ok!r} had suppressed token!"

    assert has_foreign_script("Neck pain 보 계속")
    assert not has_foreign_script("Neck pain 6-7/10, Spurling’s 50°.")
    assert strip_foreign_script_tokens("Neck pain 보 계속 at C4-5.") == "Neck pain at C4-5."


def test_stage2_filters_drop_ghosts_loops_and_foreign_with_audit():
    txt, _, audit = filter_segment("Thanks for watching.", segment_index=2, start_sec=10.0, end_sec=12.0)
    assert txt == ""
    assert audit[0].action == "dropped" and audit[0].reason == "whisper_ghost_phrase"

    txt2, _, audit2 = filter_segment("He takes Cymbalta. Thanks for watching.", segment_index=3)
    assert txt2 == "He takes Cymbalta."
    assert any(a.reason == "whisper_ghost_inline" for a in audit2)

    txt3, _, audit3 = filter_segment("Pain is severe pain is severe pain is severe in neck.", segment_index=4)
    assert txt3.lower().count("pain is severe") == 1
    assert any(a.reason == "repetition_loop_collapsed" for a in audit3)

    txt4, _, audit4 = filter_segment("Cervical spine 보 exam.", segment_index=5)
    assert txt4 == "Cervical spine exam."
    assert any(a.reason == "stripped_foreign_script_tokens" for a in audit4)


def test_stage3_commands_use_pause_and_protect_clinical_nouns():
    words = [
        WordToken("out", 0.0, 0.2, 0.98),
        WordToken("of", 0.21, 0.3, 0.99),
        WordToken("ten", 0.31, 0.55, 0.97),
        WordToken("period", 0.56, 0.90, 0.95),
        WordToken("He", 1.35, 1.50, 0.99),
        WordToken("takes", 1.51, 1.75, 0.98),
        WordToken("Cymbalta", 1.76, 2.20, 0.95),
    ]
    out, audit = convert_commands("out of ten period He takes Cymbalta", words=words)
    assert out == "out of ten. He takes Cymbalta"
    assert audit and audit[0].details["pause_after_sec"] >= 0.4

    # Clinical noun "over a period of six months" & "sigmoid colon" must NEVER change
    safe_prose = "She had pain over a period of six months and sigmoid colon surgery."
    out_safe, audit_safe = convert_commands(safe_prose)
    assert out_safe == safe_prose
    assert not audit_safe


def test_stage4_numbers_scores_and_spine_hyphenation_after_commands():
    raw = "Pain is six to seven out of ten. Strength is five minus over five on left shoulder flexion. Disruption at C2, C3, C4 and L4 S1. Estimated cost is one hundred eighty thousand dollars."
    out, audit = normalize_clinical_numbers(raw)
    assert "6-7/10" in out
    assert "5-/5" in out
    assert "C2-C3-C4" in out
    assert "L4-S1" in out
    assert "$180,000" in out
    assert len(audit) >= 4

    # Idempotency on already-formatted clinic text
    already = "Pain is 6-7/10 at C4-5 and C5-6 with 5-/5 strength and $180,000 cost."
    out2, audit2 = normalize_clinical_numbers(already)
    assert out2 == already
    assert not audit2

    # Low-confidence number token must be flagged
    _, low_audit = normalize_clinical_numbers(
        "C4-5 disc",
        words=[WordToken("C4-5", 1.0, 1.5, 0.35), WordToken("disc", 1.55, 1.8, 0.96)],
    )
    assert any(a.action == "flagged" and a.reason == "low_confidence_numeric_or_spine_token" for a in low_audit)


def test_stage5_lexicon_repairs_and_safety_guards():
    raw = "He takes rosa vastatin 20 mg and serra quel 50 mg. Left shoulder abduction and flexion are normal. Dr. Riley reviewed C4-5."
    out, audit = apply_lexicon_correction(raw)
    assert "rosuvastatin 20 mg" in out
    assert "Seroquel 50 mg" in out
    assert "Left shoulder abduction and flexion" in out
    assert "Dr. Riley" in out
    assert "C4-5" in out
    assert any(a.original == "rosa vastatin" and a.replacement == "rosuvastatin" for a in audit)

    # Full Stages 2-5 integration check matching friend's example
    res = run_text_stages_2_to_5(
        "Patient rates pain six to seven out of ten period He takes Cymbalta and rosa vastatin period "
        "Strength is five minus over five on left shoulder flexion at C1 C2 C3 period Thanks for watching."
    )
    assert "6-7/10." in res["clean_text"]
    assert "rosuvastatin." in res["clean_text"]
    assert "5-/5 on left shoulder flexion at C1-C2-C3." in res["clean_text"]
    assert "Thanks for watching" not in res["clean_text"]
    assert any(a["reason"] == "whisper_ghost_inline" for a in res["audit_log"])


def test_repetition_and_word_loops_and_strict_oov_guards():
    import infer

    assert infer.DEFAULT_BEAM_SIZE >= 5

    # Whisper 'X, X and X and X' repetition collapses cleanly
    looped, _, l_audit = filter_segment("Limited range due to pain, pain and pain and pain.")
    assert looped.count("pain") == 1
    assert any(a.reason == "repetition_loop_collapsed" for a in l_audit)

    # Strictly OOV clinical slips fix cleanly while valid English ('painting') stays untouched
    txt = "Patient reports neck painting. Medications include Duoxetine and Meclosine. History of prior AIDS, CdF and CT milogram."
    fixed, lex_audit = apply_lexicon_correction(txt)
    assert "neck painting" in fixed  # never blindly rewrite valid English word 'painting'
    assert "Duloxetine" in fixed
    assert "Meclizine" in fixed
    assert "prior ACDF" in fixed
    assert "myelogram" in fixed
    assert len(lex_audit) >= 3


def test_paired_parentheses_slash_plural_periods_and_spelled_acronyms():
    from postprocess import collapse_body_spelled_acronyms

    raw = (
        "under PMH put HX of HTN parentheses not now in parentheses, "
        "history of stage 2 kidney disease, parencee's family history in parencees, "
        "rhinoplasty forward slash deviated septum, S slash P weight loss, "
        "parentheses, weddings and parentheses, related to this periods. Same dictation."
    )
    res = run_text_stages_2_to_5(raw)
    ct = res["clean_text"]
    assert "(not now)" in ct
    assert "(family history)" in ct
    assert "(weddings)" in ct
    assert "rhinoplasty/deviated septum" in ct
    assert "S/P" in ct
    assert "related to this." in ct
    assert "Same dictation" not in ct
    assert "PMH:" in ct

    # Plural 'periods' protected when medical noun
    noun_res = run_text_stages_2_to_5("She had irregular periods for six months.")
    assert "irregular periods for six months." in noun_res["clean_text"]

    # Spelled body acronyms normalized ONLY for validated clinical acronyms
    body = "PE: H-E-E-N-T, P-E-R-R-L-A, E-O-M-I intact, X-Y-Z unchanged."
    col = collapse_body_spelled_acronyms(body)
    assert "HEENT, PERRLA, EOMI intact" in col
    assert "X-Y-Z" in col

    # Numeric/date short tokens flagged, never dropped in Stage 2 filter
    kept_num, _, num_audit = filter_segment("8/12/26", words=[WordToken("8/12/26", 0.0, 0.4, 0.10)])
    assert kept_num == "8/12/26"
    assert num_audit[0].action == "flagged"
    assert num_audit[0].reason == "low_confidence_numeric_or_spine_token"


def test_lexicon_general_english_protection_5char_oov_and_spine_ambiguities():
    from pathlib import Path
    from pipeline.english_guard import get_ct2_suppress_tokens

    # Common general-English words MUST NEVER be corrupted into medical terms ("provide" -> Provigil!)
    safe_prose = (
        "I did provide a prescription and he actually feels better today. "
        "Any provider is allowed to review the faset joint pain, noproxen, Noproxen, "
        "rosa vastatin, oxy codone, and at C5-C5 with 6 M0 strength."
    )
    res = run_text_stages_2_to_5(safe_prose)
    ct = res["clean_text"]
    assert "provide" in ct and "Provigil" not in ct
    assert "actually" in ct
    assert "allowed" in ct
    assert "provider" in ct
    # 4-5 char OOV repair + mid-sentence capitalized drug repair + multi-phrase + split-token join
    assert "facet" in ct
    assert "naproxen" in ct
    assert "Naproxen" in ct
    assert "rosuvastatin" in ct
    assert "oxycodone" in ct
    # Personal name pairs stay untouched mid-sentence
    person_res = run_text_stages_2_to_5("Patient discussed scheduling with Rhea Shervan yesterday.")
    assert "Rhea Shervan" in person_res["clean_text"]
    # Ambiguous duplicate spine & 6 M0 unit tokens flagged for clinician review
    reasons = {r["reason"] for r in res["review_flags"]}
    flagged_origs = {r["original"] for r in res["review_flags"]}
    assert "ambiguous_clinical_number" in reasons
    assert "C5-C5" in flagged_origs
    assert "6 M0" in flagged_origs

    # CT2 suppress guard MUST never return -1 (which triggers faster-whisper non_speech_tokens deleting ':'/'/'/'#'/'('/')')
    ct2_dir = Path("models/ct2/DC-22089_clean_v2")
    if (ct2_dir / "tokenizer.json").is_file():
        sup = get_ct2_suppress_tokens(str(ct2_dir))
        assert -1 not in sup
        assert 25 not in sup  # ':' token ID MUST remain unsuppressed
        assert len(sup) > 10000

    # Acronyms (PRP, MRI, EMG, ESI, ACDF) and 'vestibular' must remain untouched and lowercase suffix guard must skip capitalized words
    ac_res = run_text_stages_2_to_5("Reviewed MRI, EMG, PRP, ESI, ACDF and vestibular symptoms.")
    for term in ("MRI", "EMG", "PRP", "ESI", "ACDF", "vestibular"):
        assert term in ac_res["clean_text"]
    assert not ac_res["review_flags"]


def test_workstream_a_hardening_edges():
    from pipeline.runner import process_asr_segments
    from postprocess import collapse_body_spelled_acronyms, format_dates_mdyy

    # 1. Punctuated ghost phrase drops + cur_words stays synced
    txt, wds, _ = filter_segment("Thank you!", segment_index=0)
    assert txt == "" and wds == []
    txt2, wds2, _ = filter_segment(
        "Neck pain thanks for watching.",
        words=[WordToken("Neck", 0.0, 0.2, 0.9), WordToken("pain", 0.25, 0.45, 0.9), WordToken("thanks", 0.5, 0.7, 0.8), WordToken("for", 0.71, 0.8, 0.8), WordToken("watching.", 0.81, 1.0, 0.8)],
    )
    assert txt2 == "Neck pain"
    assert [w.word for w in wds2] == ["Neck", "pain"]

    # 2. Pre-2000 DOB & lowercase clinical acronym collapse
    assert format_dates_mdyy("DOB: 03/30/1960") == "DOB: 3/30/60"
    assert collapse_body_spelled_acronyms("Exam shows h-e-e-n-t normal.") == "Exam shows HEENT normal."

    # 3. _MULTI_CMD_PATTERNS audit + per-date diff audit + seg0 dropped header collapse still fires
    out_segs = process_asr_segments(
        [
            {"index": 0, "start_sec": 0.0, "end_sec": 1.0, "raw": "Thank you!"},
            {"index": 1, "start_sec": 1.2, "end_sec": 5.0, "raw": "Patient Name: A A R O N, B R O W N  03/30/1960 question mark next paragraph neck pain."},
        ],
        normalize_dates=True,
        date_style="mdyy",
        collapse_spelled_header=True,
    )
    assert "Aaron" in out_segs["clean_text"] and "Brown" in out_segs["clean_text"]
    assert "3/30/60" in out_segs["clean_text"]
    reasons = {a["reason"] for a in out_segs["audit_log"]}
    assert "dictation_command_multi" in reasons
    date_audits = [a for a in out_segs["audit_log"] if a["reason"] == "date_mdyy"]
    assert date_audits and date_audits[0]["original"] == "03/30/1960" and date_audits[0]["replacement"] == "3/30/60"


def test_apply_multi_phrases_medial_capitalization_and_protected_positions():
    from pipeline.lexicon import _apply_multi_phrases, load_english_vocab

    multi_phrases = {
        "medial facetectomy": "medial facetectomy",
        "subarticular medial facetectomy": "subarticular medial facetectomy",
        "subtotal medial facetectomy": "subtotal medial facetectomy",
        "anterior cervical discectomy and fusion": "anterior cervical discectomy and fusion",
        "medial branch blocks": "medial branch blocks",
    }
    by_len = {
        2: ["medial facetectomy"],
        3: ["subarticular medial facetectomy", "subtotal medial facetectomy", "medial branch blocks"],
        6: ["anterior cervical discectomy and fusion"],
    }
    english_vocab = load_english_vocab()

    # 1. Sentence-initial capitalization preserved without spurious 'replaced' audits
    audit_cap = []
    cap_in = "Anterior cervical discectomy and fusion was performed. Medial facetectomy."
    cap_out = _apply_multi_phrases(cap_in, multi_phrases, by_len, english_vocab, audit_cap)
    assert cap_out == cap_in
    assert not [a for a in audit_cap if a.action == "replaced"]

    # 2. Phrases containing 'medial' (exact/near-exact) are matched cleanly, not blocked by PROTECTED_CLINICAL_WORDS
    audit_med = []
    med_in = "Patient had subartikular medial facetectomy and subtotal medial facetectomy."
    med_out = _apply_multi_phrases(med_in, multi_phrases, by_len, english_vocab, audit_med)
    assert "subarticular medial facetectomy" in med_out
    assert "subtotal medial facetectomy" in med_out

    # 3. Protected positional/laterality words MUST NEVER be flipped
    for protected_text in (
        "Patient had lateral facetectomy and lateral branch blocks.",
        "Posterior cervical discectomy and fusion was discussed.",
        "Left medial facetectomy and right medial branch blocks.",
    ):
        audit_prot = []
        prot_out = _apply_multi_phrases(protected_text, multi_phrases, by_len, english_vocab, audit_prot)
        assert prot_out == protected_text
        assert not [a for a in audit_prot if a.action == "replaced"]


@pytest.mark.parametrize(
    "text",
    [
        "Patient underwent right tinnovectomy.",
        "Left wrist tinnovectomy was performed.",
    ],
)
def test_tinnovectomy_flagged_not_auto_replaced_with_surgical_candidates(text):
    out, audit = apply_lexicon_correction(text)
    assert "tinnovectomy" in out  # MUST NOT silently auto-replace ambiguous surgical procedure
    flagged = [a for a in audit if a.action == "flagged" and a.original.lower() == "tinnovectomy"]
    assert len(flagged) == 1
    cands = flagged[0].details.get("candidates", [])
    assert "tenosynovectomy" in cands
    assert "tenovaginectomy" in cands


def test_subacral_medial_perusectomy_normalizes_and_flags_without_duplicate_single_token_flag():
    out, audit = apply_lexicon_correction("Patient underwent subacral medial perusectomy at L4-5.")
    assert "subacral medial facetectomy" in out
    assert "perusectomy" not in out

    # Multi-phrase flag emitted on 'subacral medial facetectomy' with no duplicate single-token flag on 'subacral'
    flagged = [a for a in audit if a.action == "flagged"]
    assert len(flagged) == 1
    assert flagged[0].original.lower() == "subacral medial facetectomy"
    cands = flagged[0].details.get("candidates", [])
    assert "subarticular medial facetectomy" in cands
    assert "subtotal medial facetectomy" in cands


def test_bursectomy_not_corrupted_by_medial_perusectomy_rule():
    txt = "Patient underwent left subacromial bursectomy and trochanteric bursectomy."
    out, audit = apply_lexicon_correction(txt)
    assert out == txt
    assert "facetectomy" not in out
    assert not [a for a in audit if a.action == "replaced"]


def test_isolated_nexline_command_converts_and_flags():
    out, audit = convert_commands("Cervical spine MRI reviewed. Nexline Lumbar spine MRI reviewed.")
    assert "Nexline" not in out
    assert "\n" in out
    flagged = [a for a in audit if a.reason == "asr_nexline_command"]
    assert len(flagged) == 1
    assert flagged[0].action == "flagged"
    assert flagged[0].original.lower() == "nexline"


def test_medical_lexicon_contains_canonical_terms_and_no_hallucination_rules():
    import json
    from pathlib import Path

    data = json.loads(Path("lexicon/medical_lexicon.json").read_text(encoding="utf-8"))
    single = {t.lower() for t in data.get("single_terms", [])}
    phrases = {p.lower() for p in data.get("multi_phrases", [])}
    cmap = {k.lower(): v.lower() for k, v in data.get("confusion_map", {}).items()}

    assert "corticosteroid" in single
    for expected in (
        "lumbar epidural steroid injection",
        "intraarticular corticosteroid injection",
        "quadratus lumborum",
        "supraspinatus tendon insertion",
        "impingement sign",
        "cross arm adduction test",
        "maximal discectomy",
        "labral repair",
        "capsular structures",
        "lumbar lordosis",
        "normocephalic and atraumatic",
        "minimal to moderate relief",
    ):
        assert expected in phrases, f"Missing canonical phrase: {expected}"

    for garbage in ("beating orcs", "rectal steroid", "velococin"):
        assert all(garbage not in k for k in cmap), f"Unexpected hallucination rule: {garbage}"


def test_parse_audio_filename_metadata_exact_and_edge_cases():
    from pipeline.normalize import parse_audio_filename_metadata

    fn = "DC-22380_ALEXIE-FONSECA_237450_F_42_07-31-1984_05-18-2026_11-16-2026_ONS001__2026-12-02T134653Z_.m4a"
    meta = parse_audio_filename_metadata(fn)
    assert meta == {
        "doctor_id": "DC-22380",
        "patient_name": "Alexie Fonseca",
        "record_number": "237450",
        "dob": "07/31/1984",
        "doi": "05/18/2026",
        "visit_date": "12/02/2026",
    }

    # Null / empty slots cleanly excluded + apostrophe/multi-hyphen names
    fn2 = "DC-22089_MARY-ANN-O'BRIEN_991122_M_50_null_01-02-2026_null_SITE__2026-12-20T090000Z_.wav"
    meta2 = parse_audio_filename_metadata(fn2)
    assert meta2 == {
        "doctor_id": "DC-22089",
        "patient_name": "Mary Ann O'Brien",
        "record_number": "991122",
        "doi": "01/02/2026",
        "visit_date": "12/20/2026",
    }
    assert "dob" not in meta2

    # Non-matching filenames return empty dict safely
    assert parse_audio_filename_metadata("recording.webm") == {}
    assert parse_audio_filename_metadata("sample_audio.m4a") == {}
    assert parse_audio_filename_metadata("") == {}

