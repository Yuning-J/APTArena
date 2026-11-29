"""Checks that portable reproduction cannot silently change a registered result."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import run_signal_feedback_exploit_prediction as prediction
from experiments import run_signal_feedback_policy_boundary as boundary
from experiments import run_signal_feedback_response_flip as flip
from experiments import run_signal_feedback_score_quality as quality
from experiments.reproduce_signal_feedback_registered import check_regenerated_reference, check_summary


class ReproductionTest(unittest.TestCase):
    def test_numeric_summary_tolerance_does_not_apply_to_policies_or_decisions(self):
        original = {"point": 1.0, "anticipating_policy": 0.8, "retraining_path": [0.8, 0.3], "satisfied": True}
        within_tolerance = dict(original, point=1.0 + 1e-13)
        self.assertEqual(1, check_summary(original, within_tolerance)["numeric_values"])
        for change in (
            {"anticipating_policy": 0.8 + 1e-13}, {"retraining_path": [0.8, 0.3 + 1e-13]},
            {"satisfied": False}, {"point": 1.001},
        ):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_summary(original, dict(original, **change))

    def test_only_expanded_diagnostic_counts_can_differ(self):
        archived = {"correctness_checks": {"reference_rows_compared": 4, "reference_mismatches": 0}}
        expanded = {"correctness_checks": {"reference_rows_compared": 8, "reference_mismatches": 0}}
        self.assertEqual(
            {"archived": 4, "reproduced": 8},
            check_summary(archived, expanded)["expanded_check_counts"]["reference_rows_compared"],
        )
        for rows, mismatches in ((3, 0), (8, 1)):
            with self.assertRaises(AssertionError):
                check_summary(archived, {"correctness_checks": {
                    "reference_rows_compared": rows, "reference_mismatches": mismatches,
                }})

    def test_regenerated_fixture_keeps_zero_and_shape_requirements(self):
        fixture = {"losses": np.array([0.0, 10.0])}
        self.assertEqual(2, check_regenerated_reference(fixture, {"losses": np.array([0.0, 10.0 + 1e-12])}))
        for values in (np.array([1e-15, 10.0]), np.array([[0.0, 10.0]]), np.array([0.0, 10.1])):
            with self.assertRaises(AssertionError):
                check_regenerated_reference(fixture, {"losses": values})

    def test_archived_entry_points_still_reject_a_file_with_the_wrong_hash(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "not-an-archive.npz"
            file.write_bytes(b"wrong SHA-256")
            with self.assertRaisesRegex(AssertionError, "not the sealed v4.3"):
                quality.check_round_one_reproduction(file, 1)
            with self.assertRaisesRegex(AssertionError, "not the sealed v5.1"):
                boundary.check_score_quality_reproduction(file, 1)
            with self.assertRaisesRegex(AssertionError, "not the sealed v6.1"):
                flip.check_policy_boundary_reproduction(file)
            with self.assertRaisesRegex(AssertionError, "not the sealed v7.1"):
                prediction.check_response_flip_reproduction(file)
