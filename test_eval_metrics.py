"""
test_eval_metrics.py: Unit tests for post-processing and clinical ASR metrics.

Run:
    python -m unittest test_eval_metrics.py -v
"""
import unittest

from eval_metrics import (
    apply_dictation_commands,
    collapse_spelled_names,
    compute_dataset_metrics,
    extract_first_date,
    postprocess_transcript,
)


class TestEvalMetrics(unittest.TestCase):
    def test_collapse_spelled_names(self):
        self.assertEqual(collapse_spelled_names("Patient J U D I T H 11/3/26"), "Patient JUDITH 11/3/26")
        self.assertEqual(collapse_spelled_names("J. U. D. I. T. H."), "JUDITH.")
        self.assertEqual(collapse_spelled_names("J-U-D-I-T-H"), "JUDITH")
        self.assertEqual(collapse_spelled_names("Regular spoken name Judith"), "Regular spoken name Judith")

    def test_dictation_commands(self):
        self.assertEqual(
            apply_dictation_commands("Doing well period Follow up comma one month period"),
            "Doing well. Follow up, one month.",
        )

    def test_extract_first_date(self):
        self.assertEqual(extract_first_date("Patient JUDITH 11/03/2026 OV:"), "11/3/26")
        self.assertEqual(extract_first_date("Patient JUDITH 11-3-26 OV:"), "11/3/26")
        self.assertIsNone(extract_first_date("No date here"))

    def test_compute_dataset_metrics(self):
        refs = ["JUDITH SMITH 11/3/26 OV: Doing well."]
        hyps = ["J U D I T H SMITH 11/03/2026 OV: Doing well period"]
        summary, rows = compute_dataset_metrics(refs, hyps, apply_postprocess=True)
        self.assertEqual(summary["num_clips"], 1)
        self.assertEqual(summary["date_accuracy_pct"], 100.0)
        self.assertEqual(summary["header_exact_match_pct"], 100.0)
        self.assertEqual(summary["period_count_match_pct"], 100.0)
        self.assertEqual(rows[0]["processed_hyp"], "JUDITH SMITH 11/03/2026 OV: Doing well.")


if __name__ == "__main__":
    unittest.main()
