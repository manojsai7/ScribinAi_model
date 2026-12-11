"""
test_eval_metrics.py: Comprehensive tests for postprocess.py and eval_metrics.py.

Run:
    python -m unittest test_eval_metrics.py -v
"""
import unittest

from eval_metrics import compute_dataset_metrics, extract_first_date_raw, normalize_for_wer
from postprocess import (
    apply_dictation_commands,
    collapse_spelled_names,
    format_dates_mdyy,
    postprocess_transcript,
)


class TestPostProcessProtection(unittest.TestCase):
    def test_spelled_names_and_acronym_protection(self):
        self.assertEqual(collapse_spelled_names("Patient J U D I T H 11/3/26"), "Patient JUDITH 11/3/26")
        self.assertEqual(collapse_spelled_names("J. U. D. I. T. H. 11/3/26"), "JUDITH 11/3/26")
        self.assertEqual(collapse_spelled_names("J-U-D-I-T-H"), "JUDITH")
        self.assertEqual(collapse_spelled_names("R O double S"), "ROSS")
        self.assertEqual(collapse_spelled_names("Patient has C O P D and HIV."), "Patient has COPD and HIV.")

        # Must NOT corrupt valid clinical phrases or sentence boundaries
        self.assertEqual(collapse_spelled_names("Vitamin D and B 12"), "Vitamin D and B 12")
        self.assertEqual(collapse_spelled_names("History of A fib"), "History of A fib")
        self.assertEqual(collapse_spelled_names("Vitamin D. I saw her R cheek and L ear."), "Vitamin D. I saw her R cheek and L ear.")
        self.assertEqual(collapse_spelled_names("Use a Q tip or a F patch"), "Use a Q tip or a F patch")
        self.assertEqual(collapse_spelled_names("Patient has double vision"), "Patient has double vision")

    def test_context_aware_dictation_commands(self):
        # Spoken formatting commands at clause/sentence boundaries
        self.assertEqual(
            apply_dictation_commands("Plan follow-up in two weeks period"),
            "Plan follow-up in two weeks.",
        )
        self.assertEqual(
            apply_dictation_commands("Doing well period Follow up comma one month period"),
            "Doing well. Follow up, one month.",
        )
        self.assertEqual(
            apply_dictation_commands("OV colon Patient presents with rash new paragraph Plan biopsy period"),
            "OV: Patient presents with rash\n\nPlan biopsy.",
        )

        # Clinical nouns 'period' and 'colon' MUST NOT be replaced
        self.assertEqual(
            apply_dictation_commands("The patient missed her period last month."),
            "The patient missed her period last month.",
        )
        self.assertEqual(
            apply_dictation_commands("Over a period of six months symptoms improved."),
            "Over a period of six months symptoms improved.",
        )
        self.assertEqual(
            apply_dictation_commands("Sigmoid colon is normal with no colon polyp."),
            "Sigmoid colon is normal with no colon polyp.",
        )

    def test_date_formatting_mdyy(self):
        self.assertEqual(format_dates_mdyy("JUDITH 11/03/2026 OV:"), "JUDITH 11/3/26 OV:")
        self.assertEqual(format_dates_mdyy("JUDITH November 3, 2026 OV:"), "JUDITH 11/3/26 OV:")
        self.assertEqual(format_dates_mdyy("Vision 20/20 and score 5/10"), "Vision 20/20 and score 5/10")

    def test_end_to_end_postprocess(self):
        raw = "Patient J U D I T H November 3, 2026 OV colon Follow up in 2 weeks period"
        self.assertEqual(
            postprocess_transcript(raw),
            "Patient JUDITH 11/3/26 OV: Follow up in 2 weeks.",
        )


class TestClinicalMetrics(unittest.TestCase):
    def test_preserves_punctuation_in_raw_metrics(self):
        refs = ["Patient: JUDITH. Follow up in 2 weeks."]
        hyp_exact = ["Patient: JUDITH. Follow up in 2 weeks."]
        hyp_no_punct = ["patient judith follow up in 2 weeks"]

        s_exact, _ = compute_dataset_metrics(refs, hyp_exact, apply_postprocess=False)
        s_nopunct, _ = compute_dataset_metrics(refs, hyp_no_punct, apply_postprocess=False)

        self.assertEqual(s_exact["raw_wer_pct"], 0.0)
        self.assertEqual(s_exact["punct_f1_pct"], 100.0)
        # norm_wer treats them equal acoustically, while raw_wer & punct_f1 catch formatting loss
        self.assertEqual(s_nopunct["norm_wer_pct"], 0.0)
        self.assertGreater(s_nopunct["raw_wer_pct"], 25.0)
        self.assertEqual(s_nopunct["punct_f1_pct"], 0.0)

    def test_name_cer_alongside_wer(self):
        refs = ["JUDITH 11/3/26 OV: Doing well."]
        hyp1 = ["JUDETH 11/3/26 OV: Doing well."]  # 1/6 char wrong = 16.67% CER
        hyp2 = ["JUDE 11/3/26 OV: Doing well."]    # 2/6 chars wrong = 33.33% CER

        s1, _ = compute_dataset_metrics(refs, hyp1, apply_postprocess=False)
        s2, _ = compute_dataset_metrics(refs, hyp2, apply_postprocess=False)

        self.assertEqual(s1["header_exact_match_pct"], 0.0)
        self.assertEqual(s2["header_exact_match_pct"], 0.0)
        self.assertAlmostEqual(s1["header_cer_pct"], 16.67, places=1)
        self.assertAlmostEqual(s2["header_cer_pct"], 50.0, places=1)
        self.assertLess(s1["header_cer_pct"], s2["header_cer_pct"])

    def test_dates_numbers_medical_terms_and_speed(self):
        refs = ["ROSS 11/3/26 OV: Biopsy of R cheek lesion, apply tretinoin 0.05% for 2 weeks. F/U NTTX."]
        hyps = ["R O double S November 3, 2026 OV colon Biopsy of R cheek lesion, apply tretinoin 0.05% for 2 weeks period F/U NTTX."]
        summary, _ = compute_dataset_metrics(
            refs,
            hyps,
            apply_postprocess=True,
            normalize_dates=True,
            durations_sec=[30.0],
            elapsed_sec=6.0,
        )
        self.assertEqual(summary["date_semantic_acc_pct"], 100.0)
        self.assertEqual(summary["date_exact_format_acc_pct"], 100.0)
        self.assertEqual(summary["date_cer_pct"], 0.0)
        self.assertEqual(summary["numbers_acc_pct"], 100.0)
        self.assertEqual(summary["medical_term_acc_pct"], 100.0)
        self.assertEqual(summary["header_exact_match_pct"], 100.0)
        self.assertEqual(summary["total_audio_min"], 0.5)
        self.assertEqual(summary["sec_per_audio_min"], 12.0)
        self.assertEqual(summary["realtime_factor"], 0.2)
        self.assertEqual(extract_first_date_raw("Patient 11/3/26"), "11/3/26")
        self.assertEqual(normalize_for_wer("Hello, World!"), "hello world")


if __name__ == "__main__":
    unittest.main()
