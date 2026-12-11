"""
test_qc_dataset.py: Unit tests for pairing, normalization, spoken-form handling, and name-style classification.

Run:
    python -m unittest test_qc_dataset.py -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

# Allow running unit tests on pure-Python helpers even if heavy ML libs aren't installed yet
for mod_name in (
    "matplotlib", "matplotlib.pyplot", "numpy", "pandas", "soundfile",
    "torch", "faster_whisper", "jiwer", "silero_vad", "tqdm", "transformers",
):
    if mod_name not in sys.modules:
        try:
            __import__(mod_name)
        except ImportError:
            sys.modules[mod_name] = MagicMock()

import qc_dataset as qc  # noqa: E402


class TestPairing(unittest.TestCase):
    def test_pair_and_orphans(self):
        with tempfile.TemporaryDirectory() as tmp:
            a_dir = Path(tmp) / "audio"
            t_dir = Path(tmp) / "text"
            a_dir.mkdir()
            t_dir.mkdir()

            (a_dir / "DC-100_000.wav").write_bytes(b"a")
            (t_dir / "DC-100_000.txt").write_text("hi", encoding="utf-8")
            (a_dir / "DC-100_001.m4a").write_bytes(b"b")
            (t_dir / "DC-100_002.docx").write_bytes(b"c")

            pairs, orphans = qc.pair_files(a_dir, t_dir)
            self.assertEqual([p["stem"] for p in pairs], ["DC-100_000"])
            reasons = {o["stem"]: o["reason"] for o in orphans}
            self.assertEqual(reasons, {"DC-100_001": "orphan_audio", "DC-100_002": "orphan_text"})


class TestNormalizationAndSpokenForm(unittest.TestCase):
    def test_symmetric_dictation_command_removal(self):
        ref = "The patient has a period of fever. Next line."
        hyp = "the patient has a period of fever period next line"
        self.assertEqual(qc.normalize_for_wer(ref), "the patient has a of fever next line")
        self.assertEqual(qc.normalize_for_wer(hyp), "the patient has a of fever next line")

    def test_collapse_spelled_runs_and_repeats(self):
        collapsed, stats = qc.collapse_spelled_runs("Linda W E I S S")
        self.assertEqual(collapsed, "Linda weiss")
        self.assertEqual(stats["num_letter_runs"], 1)

        collapsed_repeat, _ = qc.collapse_spelled_runs("Weiss W. E. I. S. S.")
        self.assertEqual(collapsed_repeat.lower(), "weiss")

        collapsed_double, _ = qc.collapse_spelled_runs("R O double S")
        self.assertEqual(collapsed_double, "ross")

        collapsed_words, _ = qc.collapse_spelled_runs("L eye N dee ay")
        self.assertEqual(collapsed_words, "linda")

    def test_abbreviation_expansion(self):
        abbrevs = {"r": "right", "f/u": "follow up", "ov": "office visit"}
        norm = qc.normalize_for_wer("11/2/26 OV: R cheek F/U", abbrevs)
        self.assertIn("office visit", norm)
        self.assertIn("right", norm)
        self.assertIn("follow up", norm)

    def test_punctuation_consistency(self):
        n_spk, n_wrt, mismatch = qc.punctuation_consistency(
            "Patient came in period Doing well period",
            "Patient came in. Doing well.",
        )
        self.assertEqual((n_spk, n_wrt, mismatch), (2, 2, False))

        _, _, mismatch_bad = qc.punctuation_consistency(
            "One period two period three period four period",
            "One.",
        )
        self.assertTrue(mismatch_bad)

    def test_clean_kept_text(self):
        raw = "Patient\u00a0said \u201chello\u201d.\nDA/pmt Dictated but not proofread."
        self.assertEqual(qc.clean_kept_text(raw), 'Patient said "hello".')


class TestNameStyle(unittest.TestCase):
    def test_styles(self):
        self.assertEqual(qc.classify_name_style_from_baseline("Dana Younger 11/2/26", True), "spoken")
        self.assertEqual(qc.classify_name_style_from_baseline("D A N A Y O U N G E R 11/2/26", True), "letters")
        self.assertEqual(qc.classify_name_style_from_baseline("Dana Y O U N G E R 11/2/26", True), "mixed")
        self.assertEqual(qc.classify_name_style_from_baseline("Dana Younger 11/2/26", False), "unknown")

    def test_header_char_similarity(self):
        sim = qc.header_char_similarity("Linda Weiss", "Linda W E I S S")
        self.assertGreater(sim, 0.99)


if __name__ == "__main__":
    unittest.main()
