import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.run_signal_feedback_adoption_belief import correctness_failures, verified_sealed_summary
from signal_feedback import response_flip
from signal_feedback.adoption_belief import (
    COMPOSITION, CONDITIONAL_LOSS, COUNT, EVIDENCE_FIRST, SCORE_FIRST, belief_outcomes, selection_margins,
    sign_changes,
)
from signal_feedback.instances import generate_instance
from signal_feedback.response_flip import cross_response_outcomes

RATIONALITY = 4.0
LISTING_DELAY = 1
COST_STEP = -3


class BelievedShareEndpointsTest(unittest.TestCase):
    """ADOPTION_BELIEF_SPEC.md §5 check 1: believed shares 0 and 1 are the two evaluations of RESPONSE_FLIP_SPEC.md."""

    def test_believed_share_zero_gives_each_rule_its_loss_under_the_status_quo_response(self):
        instance = generate_instance(12, score_noise_scale=1.48325)
        for capacity in (None, 1):
            with self.subTest(capacity=capacity):
                sealed_losses = cross_response_outcomes(
                    instance, capacity, 1.0, LISTING_DELAY, RATIONALITY, (COST_STEP,),
                ).losses[0]

                losses = belief_outcomes(instance, capacity, LISTING_DELAY, RATIONALITY, COST_STEP, (0.0, 1.0)).losses

                self.assertEqual(
                    losses[0, SCORE_FIRST], sealed_losses[response_flip.STATUS_QUO, response_flip.SCORE_FIRST],
                )
                self.assertEqual(
                    losses[0, EVIDENCE_FIRST], sealed_losses[response_flip.STATUS_QUO, response_flip.EVIDENCE_FIRST],
                )

    def test_believed_share_one_gives_each_rule_its_loss_under_its_own_response(self):
        instance = generate_instance(12, score_noise_scale=1.48325)
        for capacity in (None, 1):
            with self.subTest(capacity=capacity):
                sealed_losses = cross_response_outcomes(
                    instance, capacity, 1.0, LISTING_DELAY, RATIONALITY, (COST_STEP,),
                ).losses[0]

                losses = belief_outcomes(instance, capacity, LISTING_DELAY, RATIONALITY, COST_STEP, (0.0, 1.0)).losses

                self.assertEqual(
                    losses[1, SCORE_FIRST], sealed_losses[response_flip.SCORE_FIRST, response_flip.SCORE_FIRST],
                )
                self.assertEqual(
                    losses[1, EVIDENCE_FIRST], sealed_losses[response_flip.EVIDENCE_FIRST, response_flip.EVIDENCE_FIRST],
                )


class SelectionMarginsTest(unittest.TestCase):
    """ADOPTION_BELIEF_SPEC.md §3, worked by hand.

    Two vulnerabilities A and B; plans in bitmask order are none, A, B and both. A alone loses 10,
    B alone 4, together 6 and 2. The response moves weight 0.3 from "A" to "both".

    Before: A is developed with probability 0.7 and loses 6.2 in expectation, B 0.4 and 1.2; 1.1
    developed in total, 7.4 lost. After: 0.7 and 5.0, 0.7 and 1.8; 1.4 developed, 6.8 lost.
    """

    def setUp(self):
        self.is_developed = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.vulnerability_losses = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 4.0], [6.0, 2.0]])
        self.response_before = np.array([0.1, 0.5, 0.2, 0.2])
        self.response_after = np.array([0.1, 0.2, 0.2, 0.5])

    def test_the_count_margin_prices_the_extra_developments_at_the_mean_loss_per_development_before(self):
        margins = selection_margins(
            self.response_before, self.response_after, self.is_developed, self.vulnerability_losses,
        )

        self.assertAlmostEqual(margins[COUNT], (1.4 - 1.1) * 7.4 / 1.1, places=12)

    def test_the_composition_margin_prices_the_new_mix_at_the_conditional_losses_before(self):
        margins = selection_margins(
            self.response_before, self.response_after, self.is_developed, self.vulnerability_losses,
        )

        loss_of_the_new_developments_at_old_conditional_losses = 0.7 * (6.2 / 0.7) + 0.7 * (1.2 / 0.4)
        self.assertAlmostEqual(
            margins[COMPOSITION], loss_of_the_new_developments_at_old_conditional_losses - 1.4 * 7.4 / 1.1, places=12,
        )

    def test_the_conditional_loss_margin_is_the_change_in_what_each_development_loses(self):
        margins = selection_margins(
            self.response_before, self.response_after, self.is_developed, self.vulnerability_losses,
        )

        self.assertAlmostEqual(margins[CONDITIONAL_LOSS], (5.0 - 0.7 * 6.2 / 0.7) + (1.8 - 0.7 * 1.2 / 0.4), places=12)

    def test_the_three_margins_add_up_to_the_change_in_expected_loss(self):
        margins = selection_margins(
            self.response_before, self.response_after, self.is_developed, self.vulnerability_losses,
        )

        self.assertAlmostEqual(margins.sum(), 6.8 - 7.4, places=12)

    def test_a_vulnerability_no_plan_develops_adds_nothing_to_any_margin(self):
        is_developed = np.column_stack([self.is_developed, np.zeros(4)])
        vulnerability_losses = np.column_stack([self.vulnerability_losses, np.zeros(4)])

        margins = selection_margins(self.response_before, self.response_after, is_developed, vulnerability_losses)

        expected_margins = selection_margins(
            self.response_before, self.response_after, self.is_developed, self.vulnerability_losses,
        )
        np.testing.assert_allclose(margins, expected_margins, rtol=0, atol=1e-12)


    def test_when_nothing_is_developed_before_the_whole_change_is_the_conditional_loss_margin(self):
        develops_nothing = np.array([1.0, 0.0, 0.0, 0.0])

        margins = selection_margins(develops_nothing, self.response_after, self.is_developed, self.vulnerability_losses)

        np.testing.assert_allclose(margins, [0.0, 0.0, 6.8], rtol=0, atol=1e-12)

    def test_when_nothing_is_developed_after_the_whole_change_is_the_count_margin(self):
        develops_nothing = np.array([1.0, 0.0, 0.0, 0.0])

        margins = selection_margins(self.response_before, develops_nothing, self.is_developed, self.vulnerability_losses)

        np.testing.assert_allclose(margins, [-7.4, 0.0, 0.0], rtol=0, atol=1e-12)


class BeliefOutcomesMarginsTest(unittest.TestCase):
    def test_each_rules_margins_add_up_to_its_loss_change_between_believed_shares_zero_and_one(self):
        instance = generate_instance(12, score_noise_scale=1.48325)
        for capacity in (None, 1):
            with self.subTest(capacity=capacity):
                outcomes = belief_outcomes(instance, capacity, LISTING_DELAY, RATIONALITY, COST_STEP, (0.0, 1.0))

                np.testing.assert_allclose(
                    outcomes.margins.sum(axis=1), outcomes.losses[1] - outcomes.losses[0], rtol=1e-9, atol=1e-9,
                )


class SignChangesTest(unittest.TestCase):
    def test_one_change_is_placed_by_linear_interpolation_between_its_neighbours(self):
        self.assertEqual(sign_changes((0.0, 0.5, 1.0), (-1.0, 1.0, 3.0)), [0.25])

    def test_a_curve_that_keeps_its_sign_has_no_change(self):
        self.assertEqual(sign_changes((0.0, 0.5, 1.0), (1.0, 2.0, 3.0)), [])

    def test_a_curve_that_returns_to_its_first_sign_has_two_changes(self):
        self.assertEqual(sign_changes((0.0, 0.5, 1.0), (-1.0, 1.0, -1.0)), [0.25, 0.75])

    def test_an_exact_zero_between_opposite_signs_is_one_change_at_that_grid_point(self):
        self.assertEqual(sign_changes((0.0, 0.5, 1.0), (-1.0, 0.0, 3.0)), [0.5])

    def test_a_run_of_exact_zeros_between_opposite_signs_is_one_change_at_its_middle(self):
        self.assertEqual(sign_changes((0.0, 0.25, 0.5, 1.0), (-1.0, 0.0, 0.0, 3.0)), [0.375])

    def test_an_exact_zero_between_values_of_the_same_sign_is_no_change(self):
        self.assertEqual(sign_changes((0.0, 0.5, 1.0), (2.0, 0.0, 3.0)), [])


def summary_with(identity_gap, endpoint_deviation, is_pilot=False):
    level = {"cost_step": -3, "margins": {"largest_gap_between_margins_and_loss_change": identity_gap}}
    if not is_pilot:
        level["largest_deviation_from_sealed_endpoints"] = endpoint_deviation
    return {"pilot": is_pilot, "cost_levels": [level]}


class CorrectnessFailuresTest(unittest.TestCase):
    """ADOPTION_BELIEF_SPEC.md §5: the run writes nothing unless both checks hold."""

    def test_a_summary_within_both_tolerances_has_no_failure(self):
        self.assertEqual(correctness_failures(summary_with(1e-12, 1e-12)), [])

    def test_margins_that_miss_the_loss_change_by_more_than_the_tolerance_fail(self):
        self.assertEqual(len(correctness_failures(summary_with(1e-3, 1e-12))), 1)

    def test_endpoints_that_miss_the_sealed_values_by_more_than_the_tolerance_fail(self):
        self.assertEqual(len(correctness_failures(summary_with(1e-12, 1e-6))), 1)

    def test_a_value_that_is_not_a_number_fails_its_check(self):
        self.assertEqual(len(correctness_failures(summary_with(float("nan"), float("nan")))), 2)

    def test_a_pilot_summary_is_not_compared_with_the_sealed_endpoints(self):
        self.assertEqual(correctness_failures(summary_with(1e-12, None, is_pilot=True)), [])


class VerifiedSealedSummaryTest(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.summary_path = Path(temporary_directory.name) / "sealed_summary.json"
        self.checksums_path = Path(temporary_directory.name) / "outputs.sha256"
        self.summary_path.write_text(json.dumps({"registered": 1}))
        self.digest = hashlib.sha256(self.summary_path.read_bytes()).hexdigest()

    def test_a_summary_matching_its_recorded_digest_is_returned(self):
        self.checksums_path.write_text(f"{self.digest}  some-run-directory/sealed_summary.json\n")

        summary = verified_sealed_summary(self.summary_path, self.checksums_path)

        self.assertEqual(summary, {"registered": 1})

    def test_a_summary_that_differs_from_its_recorded_digest_is_rejected(self):
        self.checksums_path.write_text(f"{'0' * 64}  some-run-directory/sealed_summary.json\n")

        with self.assertRaises(ValueError):
            verified_sealed_summary(self.summary_path, self.checksums_path)

    def test_a_checksum_list_without_the_summary_is_rejected(self):
        self.checksums_path.write_text(f"{self.digest}  some-run-directory/other_file.npz\n")

        with self.assertRaises(ValueError):
            verified_sealed_summary(self.summary_path, self.checksums_path)


if __name__ == "__main__":
    unittest.main()
