"""Run with: pytest -q test_eval_metrics.py"""
import pytest

from eval_metrics import (
    collapse_spelled_letters, evaluate, evaluate_both, evaluate_by_group,
    normalize_lexical, postprocess_prediction, split_header,
)
from postprocess import apply_dictation_commands, format_dates_mdyy

REF = "Linda Weiss 11/19/26 OV: The patient is well. Dressing was removed, and flaps are viable."


def test_header_basic():
    h = split_header(REF)
    assert (h.found, h.name, h.date, h.tag) == (True, "Linda Weiss", "11/19/26", "OV")
    assert h.body.startswith("The patient is well.")


def test_header_without_visit_tag():
    h = split_header("Linda Weiss 11/19/26 The patient is well.")
    assert h.found and h.name == "Linda Weiss" and h.tag == "" and h.body.startswith("The patient")


def test_header_last_comma_first():
    assert split_header("Weiss, Linda 11/19/26 OV: ok.").name == "Weiss, Linda"


def test_multi_visit_chunk_starts_with_date_only():
    h = split_header("11/10/26 OV: Patient returns today.")
    assert h.found and h.name == "" and h.date == "11/10/26" and h.tag == "OV"


def test_date_inside_a_sentence_is_not_a_header():
    assert not split_header("The patient was seen on 11/3/26 for follow up and is doing well.").found


def test_date_format_variants_are_canonical():
    assert split_header("Ann Lee 11/03/2026 OV: x").date == "11/3/26"


def test_name_scored_even_when_visit_tag_is_missing():
    pred = "Linda Weiss 11/19/26 The patient is well. Dressing was removed, and flaps are viable."
    m = evaluate([REF], [pred])
    assert m["name_exact_pct"] == 100.0 and m["date_value_pct"] == 100.0
    assert m["tag_exact_pct"] == 0.0


def test_lowercase_name_is_a_case_error_not_a_pass():
    m = evaluate([REF], [REF.replace("Linda Weiss", "linda weiss")])
    assert m["name_exact_pct"] == 0.0 and m["name_case_insensitive_pct"] == 100.0
    assert m["name_case_errors"] == 1
    assert m["wer_lexical_pct"] == 0.0
    assert m["wer_strict_pct"] > 0


def test_name_cer_alongside_wer():
    r = "Judith Lee 11/3/26 OV: Doing well."
    m1 = evaluate([r], ["Judeth Lee 11/3/26 OV: Doing well."])
    m2 = evaluate([r], ["Jude Lee 11/3/26 OV: Doing well."])
    assert m1["name_exact_pct"] == 0.0 and m2["name_exact_pct"] == 0.0
    assert m1["name_cer_pct"] < m2["name_cer_pct"]


def test_date_format_difference_is_not_a_word_error_but_is_a_format_error():
    m = evaluate(["Ann Lee 11/3/26 OV: ok."], ["Ann Lee 11/03/2026 OV: ok."])
    assert m["wer_lexical_pct"] == 0.0
    assert m["date_value_pct"] == 100.0 and m["date_format_pct"] == 0.0
    assert m["date_cer_pct"] > 0.0


def test_period_in_wrong_place_is_penalised():
    m = evaluate(["a b. c d"], ["a b c d."])
    assert m["period_precision_pct"] == 0.0 and m["period_recall_pct"] == 0.0 and m["period_f1_pct"] == 0.0


def test_correct_punctuation_scores_100():
    m = evaluate([REF], [REF])
    assert m["period_f1_pct"] == 100.0 and m["comma_f1_pct"] == 100.0 and m["colon_f1_pct"] == 100.0
    assert m["wer_strict_pct"] == 0.0 and m["word_case_acc_pct"] == 100.0


def test_date_slashes_do_not_count_as_punctuation():
    m = evaluate(["seen on 11/3/26 today"], ["seen on 12/9/25 today"])
    assert m["period_support"] == 0 and m["period_f1_pct"] is None


def test_context_safe_spoken_command_layer2():
    # Clinical nouns MUST be protected even when Layer-2 postprocessing runs
    clin = "Her last menstrual period was in May. Over a period of six months sigmoid colon cancer improved."
    assert apply_dictation_commands(clin) == clin
    assert postprocess_prediction(clin) == clin

    # Actual spoken trailing/clause commands ARE repaired cleanly in Layer 2
    spoken = "Linda Weiss November 3, 2026 OV colon Biopsy done period Follow up comma one month period"
    assert postprocess_prediction(spoken) == "Linda Weiss 11/3/26 OV: Biopsy done. Follow up, one month."
    # Ratios like 20/20 are never turned into dates
    assert format_dates_mdyy("Vision 20/20 and ratio 5/10") == "Vision 20/20 and ratio 5/10"


def test_abbreviations_expand_in_body_only():
    ab = {"f/u": "follow up", "r": "right"}
    assert normalize_lexical("Ronnie R Price 11/3/26 OV: R side, F/U soon.", ab) == \
        "ronnie r price 11_3_26 ov right side follow up soon"
    m = evaluate(["Ann Lee 11/3/26 OV: Will F/U next week."], ["Ann Lee 11/3/26 OV: Will follow up next week."], abbrev=ab)
    assert m["wer_lexical_pct"] == 0.0
    m2 = evaluate(["Ann Lee 11/3/26 OV: Will F/U next week."], ["Ann Lee 11/3/26 OV: Will follow up next week."])
    assert m2["wer_lexical_pct"] > 0


def test_numbers_medical_terms_and_speed():
    ref = "Linda Weiss 11/3/26 OV: Biopsy of R cheek lesion, apply tretinoin 0.05% for 2 weeks. NTTX."
    m = evaluate([ref], [ref], durations_sec=[30.0], elapsed_sec=6.0)
    assert m["numbers_acc_pct"] == 100.0 and m["numbers_samples"] == 2
    assert m["medical_term_acc_pct"] == 100.0 and m["medical_term_samples"] >= 4
    assert m["total_audio_min"] == 0.5 and m["sec_per_audio_min"] == 12.0 and m["realtime_factor"] == 0.2


def test_hallucinated_and_missing_headers_are_counted():
    body = "The patient is well."
    m = evaluate([body, "Ann Lee 11/3/26 OV: ok."], ["Bob Ray 1/1/26 OV: " + body, "ok."])
    assert m["false_header_clips"] == 1 and m["missing_header_clips"] == 1


@pytest.mark.parametrize("raw, expected", [
    ("J U D I T H", "Judith"),
    ("J. U. D. I. T. H.", "Judith"),
    ("J-U-D-I-T-H", "Judith"),
    ("Linda W E I S S", "Linda Weiss"),
    ("L-I-N-D-A, W-E-I-S-S", "Linda Weiss"),
    ("Weiss W E I S S", "Weiss"),
    ("W E I double S", "Weiss"),
    ("Mary-Ann Lee", "Mary-Ann Lee"),
])
def test_collapse_without_name_list(raw, expected):
    assert collapse_spelled_letters(raw) == expected


def test_collapse_splits_first_and_last_name_with_name_list():
    names = ["Ronnie", "Price", "O'Brien"]
    assert collapse_spelled_letters("R O N N I E P R I C E", names) == "Ronnie Price"
    assert collapse_spelled_letters("O B R I E N", names) == "O'Brien"


def test_postprocess_touches_header_letters_only_and_protects_body():
    pred = "R O N N I E P R I C E 11/3/26 OV: Take Vitamin D and B 12 for A fib, also A B C."
    out = postprocess_prediction(pred, ["Ronnie", "Price"])
    assert out == "Ronnie Price 11/3/26 OV: Take Vitamin D and B 12 for A fib, also A B C."


def test_postprocess_changes_headline_score_only_when_asked():
    ref = "Ronnie Price 11/3/26 OV: Doing well."
    pred = "R O N N I E P R I C E 11/3/26 OV: Doing well."
    both = evaluate_both([ref], [pred], names=["Ronnie", "Price"])
    assert both["raw"]["name_exact_pct"] == 0.0
    assert both["postprocessed"]["name_exact_pct"] == 100.0


def test_empty_and_robustness():
    m = evaluate(["Ann Lee 11/3/26 OV: ok."], [""])
    assert m["wer_lexical_pct"] == 100.0 and m["missing_header_clips"] == 1
    m2 = evaluate(["", "a b"], ["x", "a b"])
    assert m2["wer_lexical_pct"] == 0.0 and m2["empty_references_skipped"] == 1
    with pytest.raises(ValueError):
        evaluate(["a"], ["a", "b"])
    ref = "The patient's flap is viable."
    pred = "The patient\u2019s\u00a0flap is viable."
    assert evaluate([ref], [pred])["wer_strict_pct"] == 0.0


def test_per_clip_records_and_groups():
    refs = [REF, "Ann Lee 11/3/26 OV: ok."]
    preds = [REF, "Ann Lee 11/3/26 OV: not ok."]
    m, rows = evaluate(refs, preds, return_per_clip=True)
    assert len(rows) == 2 and rows[0]["wer_lexical"] == 0.0 and rows[1]["wer_lexical"] > 0
    g = evaluate_by_group(refs, preds, ["dr1", "dr2"])
    assert g["dr1"]["wer_lexical_pct"] == 0.0 and g["dr2"]["wer_lexical_pct"] > 0


def test_structured_clinic_headers_and_preserve_date_style():
    hdr_text = "FOLLOWUP NOTE Patient Name: Gladys Vidro Record #: 23456 Date: 11/17/2026 History of neck pain."
    h = split_header(hdr_text)
    assert h.found and h.name == "Gladys Vidro" and h.date_raw == "11/17/2026" and h.date == "11/17/26"
    assert h.body == "History of neck pain."

    h2 = split_header("JOHN DOE DATE OF SERVICE: 11/17/2026 Patient returns today.")
    assert h2.found and h2.name == "JOHN DOE" and h2.date_raw == "11/17/2026"

    spelled = "FOLLOWUP NOTE Patient Name: R O N N I E P R I C E Record #: 23456 Date: 11/17/2026 Neck pain."
    out = postprocess_prediction(spelled, ["Ronnie", "Price"], date_style="preserve", name_case="title")
    assert out == "FOLLOWUP NOTE Patient Name: Ronnie Price Record #: 23456 Date: 11/17/2026 Neck pain."
