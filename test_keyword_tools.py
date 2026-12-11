"""pytest -q test_keyword_tools.py"""
import csv

import pytest

import keyword_tools as K

KW = ["lidocaine", "hematoma", "submalar", "facial nerve"]


def test_load_keywords(tmp_path):
    p = tmp_path / "k.txt"
    p.write_text("# comment\nlidocaine\n\nFacial   nerve  # anatomy\nLidocaine\n", encoding="utf-8")
    assert K.load_keywords(str(p)) == ["lidocaine", "Facial nerve"]


def test_coverage_report_flags_missing_and_rare():
    texts = ["Hematoma noted. No hematoma today.", "Used lidocaine.", "The facial  nerve is intact."]
    rows = {r["keyword"]: r for r in K.coverage_report(texts, KW, min_count=2)}
    assert rows["hematoma"]["occurrences"] == 2 and rows["hematoma"]["status"] == "ok"
    assert rows["hematoma"]["clips"] == 1
    assert rows["lidocaine"]["status"] == "rare"
    assert rows["submalar"]["status"] == "missing"
    assert rows["facial nerve"]["occurrences"] == 1


def test_coverage_is_whole_word_only():
    rows = {r["keyword"]: r for r in K.coverage_report(["hematomas were seen"], ["hematoma"])}
    assert rows["hematoma"]["occurrences"] == 0


def test_coverage_sorted_with_gaps_first():
    rows = K.coverage_report(["lidocaine lidocaine hematoma"], KW)
    assert rows[0]["occurrences"] == 0 and rows[-1]["keyword"] == "lidocaine"


def test_keyword_scores():
    refs = ["used lidocaine and hematoma noted", "no hematoma"]
    preds = ["used lidocane and hematoma noted", "no hematoma noted"]
    s = K.keyword_scores(refs, preds, ["lidocaine", "hematoma"])
    assert s["per_keyword"]["lidocaine"]["missed"] == 1 and s["per_keyword"]["lidocaine"]["recall_pct"] == 0.0
    assert s["per_keyword"]["hematoma"]["recall_pct"] == 100.0
    assert s["recall_pct"] == pytest.approx(66.67) and s["precision_pct"] == 100.0


def test_keyword_scores_false_alarm_and_empty():
    s = K.keyword_scores(["nothing here"], ["lidocaine appears"], ["lidocaine"])
    assert s["per_keyword"]["lidocaine"]["false_alarms"] == 1
    assert s["recall_pct"] is None and s["precision_pct"] == 0.0
    with pytest.raises(ValueError):
        K.keyword_scores(["a"], [], ["a"])


def test_build_prompt_respects_budget_and_priority():
    kws = ["alpha", "bravo", "charlie", "delta"]
    p = K.build_prompt(kws, max_tokens=3, count_tokens=lambda s: len(s.split(", ")))
    assert p == "alpha, bravo, charlie"
    assert K.build_prompt([], 10) == ""
    assert K.build_prompt(["x" * 500], max_tokens=50) == ""


def fix(text, **kw):
    return K.correct_keywords(text, KW, **kw)


def test_near_misses_are_corrected_and_logged():
    out, log = fix("Used lidocane, then the submallar area healed.")
    assert out == "Used lidocaine, then the submalar area healed."
    assert [(f["original"], f["replacement"]) for f in log] == [("lidocane", "lidocaine"), ("submallar", "submalar")]
    assert all(f["score"] >= 0.86 for f in log)


def test_case_and_punctuation_are_preserved():
    assert fix("Lidocane was used.")[0] == "Lidocaine was used."
    assert fix("LIDOCANE was used.")[0] == "LIDOCAINE was used."
    assert fix("(lidocane)")[0] == "(lidocaine)"


def test_phrases_are_corrected():
    assert fix("The facial nerv is intact.")[0] == "The facial nerve is intact."
    assert fix("The fascial nerve is intact.")[0] == "The facial nerve is intact."
    assert fix("The fascial nerve is intact.", protected={"fascial"})[0] == "The fascial nerve is intact."


def test_exact_inflected_and_unrelated_words_are_left_alone():
    for text in ["No hematoma.", "Two hematomas were drained.", "The flap is viable and healing well."]:
        assert fix(text) == (text, [])


def test_ambiguous_match_changes_nothing():
    out, log = K.correct_keywords("Give acetamiz daily.", ["acetamin", "acetamix"])
    assert out == "Give acetamiz daily." and log == []


def test_below_cutoff_changes_nothing():
    assert fix("The hemostat was used.") == ("The hemostat was used.", [])


def test_header_is_never_touched():
    text = "Lidocane Smith 11/3/26 OV: used lidocane today."
    out, _ = fix(text)
    assert out == "Lidocane Smith 11/3/26 OV: used lidocaine today."
    out2, _ = fix(text, skip_header=False)
    assert out2.startswith("Lidocaine Smith")


def test_punctuation_between_words_breaks_a_phrase():
    assert fix("facial, nerv")[0] == "facial, nerv"


def test_cli_coverage_and_score(tmp_path, capsys):
    kw = tmp_path / "k.txt"
    kw.write_text("lidocaine\nsubmalar\n", encoding="utf-8")
    tr = tmp_path / "train.csv"
    with open(tr, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "transcription"])
        w.writerow(["a.wav", "Used lidocaine."])
    assert K.main(["coverage", "--keywords", str(kw), "--csv", str(tr), "--min_count", "2"]) == 0
    out = capsys.readouterr().out
    assert "submalar" in out and "missing" in out and "2/2 keywords are missing or rare" in out
    pr = tmp_path / "pred.csv"
    with open(pr, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "prediction"])
        w.writerow(["Used lidocaine.", "Used lidocane."])
    assert K.main(["score", "--keywords", str(kw), "--csv", str(pr)]) == 0
    assert '"recall_pct": 0.0' in capsys.readouterr().out
