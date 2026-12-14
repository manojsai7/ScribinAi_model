"""Unit tests for header/name chunking safeguards and patient-disjoint splitting."""

from __future__ import annotations

import pandas as pd

import prepare_doctor_dataset as pdd
import split_dataset as sd


def _entries_from_lines(lines, word_times):
    words, flags, para_ends, _ = sd.parse_body_words(lines)
    assert len(words) == len(word_times)
    entries = [
        {"text": w, "start": s, "end": e, "has_unin": bool(u), "para_end": bool(pe)}
        for w, (s, e), u, pe in zip(words, word_times, flags, para_ends)
    ]
    return sd.tag_header_and_atomic_tokens(entries)


def test_never_splits_mid_patient_name_even_across_lo_boundary():
    # Leading pause puts "JOHN" at 12.2s (above lo=12.0s) and "DOE" at 13.5s,
    # while total duration > 24.0s forces a split inside window[:-1].
    lines = [
        "JOHN DOE",
        "DATE OF SERVICE: 11/17/2026",
        "Patient reports mild ankle pain improving steadily over two weeks.",
    ]
    times = [
        (0.0, 12.2),   # JOHN (ends >= 12.0s!)
        (12.8, 13.5),  # DOE (para_end)
        (14.0, 14.4),  # DATE
        (14.4, 14.8),  # OF
        (14.8, 15.2),  # SERVICE:
        (15.2, 16.0),  # 11/17/2026 (para_end)
        (16.5, 17.5),  # Patient
        (17.5, 18.5),  # reports
        (18.5, 19.5),  # mild
        (19.5, 20.5),  # ankle
        (20.5, 21.5),  # pain
        (21.5, 22.5),  # improving
        (22.5, 23.2),  # steadily
        (23.2, 23.8),  # over
        (23.8, 24.4),  # two
        (24.4, 25.5),  # weeks.
    ]
    entries = _entries_from_lines(lines, times)
    chunks = sd.make_chunks(entries)
    chunk_texts = [" ".join(w["text"] for w in ch) for ch in chunks]

    assert len(chunks) >= 2
    assert "JOHN DOE" in chunk_texts[0]
    assert not chunk_texts[0].endswith("JOHN")
    assert not chunk_texts[1].startswith("DOE")
    for ch in chunks:
        assert ch[-1]["end"] - ch[0]["start"] <= sd.MAX_CHUNK_DUR


def test_keeps_spelled_name_letters_and_colon_label_together():
    lines = [
        "NAME: J O H N S M I T H",
        "The patient returned for routine orthopedic follow up today.",
    ]
    times = [
        (0.0, 0.8),   # NAME:
        (11.0, 11.4), # J
        (11.4, 11.9), # O
        (11.9, 12.3), # H  (>= lo=12.0s in old code)
        (12.3, 12.8), # N
        (12.8, 13.3), # S
        (13.3, 13.8), # M
        (13.8, 14.2), # I
        (14.2, 14.7), # T
        (14.7, 15.2), # H (para_end)
        (16.0, 17.0), # The
        (17.0, 18.0), # patient
        (18.0, 19.0), # returned
        (19.0, 20.0), # for
        (20.0, 21.0), # routine
        (21.0, 22.0), # orthopedic
        (22.0, 23.0), # follow
        (23.0, 24.0), # up
        (24.0, 25.2), # today.
    ]
    entries = _entries_from_lines(lines, times)
    chunks = sd.make_chunks(entries)
    first_chunk = " ".join(w["text"] for w in chunks[0])
    assert "NAME: J O H N S M I T H" in first_chunk


def test_prefers_splitting_after_full_header_block_over_between_name_and_date():
    lines = [
        "ALICE MARIE",
        "DATE OF SERVICE: 11/17/2026",
        "MRN #: 998877",
        "Patient feels well without fever or chills.",
    ]
    # Header ends around 14.5s (after MRN #), body runs past 24s; chunk 0 should keep the full header intact.
    times = [
        (11.0, 11.6),  # ALICE
        (11.6, 12.2),  # MARIE (para_end, >= lo=12.0 if start=0, here start=11 so make start 0)
        (12.3, 12.6),  # DATE
        (12.6, 12.9),  # OF
        (12.9, 13.3),  # SERVICE:
        (13.3, 13.9),  # 11/17/2026 (para_end)
        (14.0, 14.3),  # MRN
        (14.3, 14.6),  # #:
        (14.6, 15.2),  # 998877 (para_end)
        (15.5, 17.0),  # Patient
        (17.0, 19.0),  # feels
        (19.0, 21.0),  # well
        (21.0, 23.0),  # without
        (23.0, 24.5),  # fever
        (24.5, 26.0),  # or
        (26.0, 27.5),  # chills.
    ]
    times[0] = (0.0, 11.6)
    entries = _entries_from_lines(lines, times)
    chunks = sd.make_chunks(entries)
    first_chunk = " ".join(w["text"] for w in chunks[0])
    assert "ALICE MARIE DATE OF SERVICE: 11/17/2026 MRN #: 998877" in first_chunk


def test_fallback_avoids_mid_header_cut_when_only_long_span_after_header():
    # Header ends at 3.5s, then an unbreakable label+spelled run stretches from 4s past 25s.
    # Pass 2 (< lo) should split cleanly AFTER the header (3.5s) instead of mid-spelling (> 12s).
    lines = [
        "JANE DOE",
        "CODE: A B C D E F G H I J K L",
    ]
    times = [
        (0.0, 1.8),   # JANE
        (1.8, 3.5),   # DOE (para_end)
        (4.0, 5.0),   # CODE:
        (5.0, 7.0),   # A
        (7.0, 9.0),   # B
        (9.0, 11.0),  # C
        (11.0, 13.0), # D
        (13.0, 15.0), # E
        (15.0, 17.0), # F
        (17.0, 19.0), # G
        (19.0, 21.0), # H
        (21.0, 23.0), # I
        (23.0, 24.5), # J
        (24.5, 26.0), # K
        (26.0, 27.5), # L
    ]
    entries = _entries_from_lines(lines, times)
    chunks = sd.make_chunks(entries)
    assert " ".join(w["text"] for w in chunks[0]) == "JANE DOE"


def test_footer_regex_strips_with_and_without_initials():
    txt = "\n".join([
        "PATIENT SAMPLE",
        "DATE: 11/17/2026",
        "Follow up in two weeks.",
        "TFR/pmt",
        "/pmt",
        "JMH/pmt",
        "TFR/pmt Dictated but not proofread",
        "JMH/pmt Dictated but not proofread",
        "Dictated but not proof read",
        "Dictated but not proofread.",
    ])
    body, footer = sd.split_footer_lines(txt)
    assert body == ["PATIENT SAMPLE", "DATE: 11/17/2026", "Follow up in two weeks."]
    assert "TFR/pmt" in footer and "/pmt" in footer and "JMH/pmt" in footer
    assert "proof read" in footer


def test_patient_group_and_balanced_disjoint_split():
    # Two visits for same patient numeric ID must land in the same split
    f1 = "DC-22089_SMITH_1001_2026-11-17T100000Z.m4a"
    f2 = "DC-22089_SMITH_1001_2026-11-20T110000Z.m4a"
    assert pdd.extract_patient_group(f1) == "pid_1001"
    assert pdd.extract_patient_group(f2) == "pid_1001"

    rows = []
    for pid in range(1, 21):
        rows.append({
            "file_name": f"c_{pid}_a.wav",
            "transcription": "hi",
            "duration": 10.0,
            "source_file": f"DC-22089_PAT_{1000 + pid}_a.m4a",
            "patient_group": f"pid_{1000 + pid}",
        })
        if pid == 1:
            rows.append({
                "file_name": f"c_{pid}_b.wav",
                "transcription": "hi again",
                "duration": 10.0,
                "source_file": f"DC-22089_PAT_{1000 + pid}_b.m4a",
                "patient_group": f"pid_{1000 + pid}",
            })
    out = pdd.assign_balanced_patient_splits(pd.DataFrame(rows))
    assert set(out["split"].unique()) == {"train", "validation", "test"}

    tr = set(out.loc[out["split"] == "train", "patient_group"])
    va = set(out.loc[out["split"] == "validation", "patient_group"])
    te = set(out.loc[out["split"] == "test", "patient_group"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)

    # Both clips for pid_1001 share the exact same split
    splits_1001 = set(out.loc[out["patient_group"] == "pid_1001", "split"])
    assert len(splits_1001) == 1
