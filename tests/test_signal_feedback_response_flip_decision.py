import unittest

import numpy as np

from signal_feedback.policy_boundary_decision import resample_weights
from signal_feedback.response_flip import EVIDENCE_FIRST, SCORE_FIRST, STATUS_QUO, StackedOutcomes
from signal_feedback.response_flip_decision import (
    FLIP_TESTS, MECHANISM_CONFIRMED, MECHANISM_NOT_CONFIRMED, MECHANISM_OPPOSITE, VERDICT_FLIP_CONFIRMED,
    VERDICT_FULLY_CONFIRMED, VERDICT_NOT_CONFIRMED, VERDICT_OPPOSITE_BUT_SMALL, cost_level_record, flip_summary,
    flip_test_record, mechanism_record, mechanism_wording,
)

COST_STEPS = (-10, -3, 0)
INSTANCE_COUNT = 4
NO_PATCH_MEAN_LOSS = 2000.0
STATUS_QUO_LOSS = 500.0
MATERIAL_SHARE_OF_STATUS_QUO = 10.0
SMALL_STATUS_QUO_LOSS = 10.0
LOW_ANCHOR = (40.0, 15.0)
FLIPPED_MIDDLE = (30.0, -20.0)
HIGH_ANCHOR = (-50.0, -25.0)


def outcomes_with(differences_by_cost_step, status_quo_losses_by_cost_step=None, developed_counts_by_cost_step=None):
    """StackedOutcomes whose instances all share the given values.

    ``differences_by_cost_step``: {cost step: (D, difference under the status-quo response)}; the
    score-first losses are zero, so the evidence-first losses carry the differences.
    ``status_quo_losses_by_cost_step``: {cost step: status-quo loss}, STATUS_QUO_LOSS where absent.
    ``developed_counts_by_cost_step``: {cost step: (count against evidence-first, against score-first)}.
    """
    losses = np.zeros((len(COST_STEPS), INSTANCE_COUNT, 3, 3))
    developed_counts = np.zeros((len(COST_STEPS), INSTANCE_COUNT, 3))
    losses[:, :, STATUS_QUO, STATUS_QUO] = STATUS_QUO_LOSS
    for cost_step, (own_difference, common_difference) in differences_by_cost_step.items():
        cost_index = COST_STEPS.index(cost_step)
        losses[cost_index, :, EVIDENCE_FIRST, EVIDENCE_FIRST] = own_difference
        losses[cost_index, :, STATUS_QUO, EVIDENCE_FIRST] = common_difference
    for cost_step, status_quo_loss in (status_quo_losses_by_cost_step or {}).items():
        losses[COST_STEPS.index(cost_step), :, STATUS_QUO, STATUS_QUO] = status_quo_loss
    for cost_step, (against_evidence_first, against_score_first) in (developed_counts_by_cost_step or {}).items():
        cost_index = COST_STEPS.index(cost_step)
        developed_counts[cost_index, :, EVIDENCE_FIRST] = against_evidence_first
        developed_counts[cost_index, :, SCORE_FIRST] = against_score_first
    return StackedOutcomes(COST_STEPS, losses, developed_counts)


class VerdictTest(unittest.TestCase):
    """RESPONSE_FLIP_SPEC.md §6 item 1: the four verdicts and the small denominator, worked out by hand.

    Every instance has the same value, so each interval collapses onto its mean. The materiality
    bar is 2% of the status-quo loss of 500, which is 10; a status-quo loss below 1% of the
    no-patch loss of 2000, which is 20, is a small denominator.
    """

    def setUp(self):
        self.weights = resample_weights(INSTANCE_COUNT, resample_count=200, seed=5)

    def verdict(self, differences_by_cost_step, status_quo_losses_by_cost_step=None):
        outcomes = outcomes_with(differences_by_cost_step, status_quo_losses_by_cost_step)
        return flip_summary(outcomes, STATUS_QUO, NO_PATCH_MEAN_LOSS, self.weights)["verdict"]

    def test_a_material_flip_between_two_material_anchors_is_fully_confirmed(self):
        verdict = self.verdict({-10: LOW_ANCHOR, -3: FLIPPED_MIDDLE, 0: HIGH_ANCHOR})

        self.assertEqual(verdict, VERDICT_FULLY_CONFIRMED)

    def test_a_material_flip_with_an_anchor_below_the_bar_confirms_the_flip_only(self):
        common_difference_below_the_bar = (40.0, 5.0)

        verdict = self.verdict({-10: common_difference_below_the_bar, -3: FLIPPED_MIDDLE, 0: HIGH_ANCHOR})

        self.assertEqual(verdict, VERDICT_FLIP_CONFIRMED)

    def test_opposite_directions_with_one_side_below_the_bar_are_opposite_but_small(self):
        verdict = self.verdict({-10: LOW_ANCHOR, -3: (30.0, -5.0), 0: HIGH_ANCHOR})

        self.assertEqual(verdict, VERDICT_OPPOSITE_BUT_SMALL)

    def test_the_same_direction_under_both_responses_is_not_confirmed(self):
        verdict = self.verdict({-10: LOW_ANCHOR, -3: (30.0, 20.0), 0: HIGH_ANCHOR})

        self.assertEqual(verdict, VERDICT_NOT_CONFIRMED)

    def test_opposite_material_directions_over_a_small_denominator_are_not_confirmed(self):
        outcomes = outcomes_with(
            {-10: LOW_ANCHOR, -3: FLIPPED_MIDDLE, 0: HIGH_ANCHOR}, {-3: SMALL_STATUS_QUO_LOSS},
        )

        summary = flip_summary(outcomes, STATUS_QUO, NO_PATCH_MEAN_LOSS, self.weights)

        flip_record = summary["tests"][0]
        self.assertEqual(flip_record["label"], "F1")
        self.assertTrue(flip_record["own_response"]["small_denominator"])
        self.assertFalse(flip_record["satisfied"])
        self.assertEqual(summary["verdict"], VERDICT_NOT_CONFIRMED)

    def test_an_own_response_interval_that_reaches_zero_is_not_confirmed(self):
        # One instance at −100 and three at +100 average +50, but a resample drawing the first
        # instance twice averages 0, which happens in about a quarter of the resamples.
        outcomes = outcomes_with({-10: LOW_ANCHOR, -3: FLIPPED_MIDDLE, 0: HIGH_ANCHOR})
        outcomes.losses[COST_STEPS.index(-3), :, EVIDENCE_FIRST, EVIDENCE_FIRST] = [-100.0, 100.0, 100.0, 100.0]

        summary = flip_summary(outcomes, STATUS_QUO, NO_PATCH_MEAN_LOSS, self.weights)

        self.assertEqual(summary["tests"][0]["own_response"]["point"], 50.0)
        self.assertLessEqual(summary["tests"][0]["own_response"]["lower"], 0.0)
        self.assertEqual(summary["verdict"], VERDICT_NOT_CONFIRMED)


class FlipTestRecordTest(unittest.TestCase):
    def setUp(self):
        self.weights = resample_weights(INSTANCE_COUNT, resample_count=200, seed=5)
        self.flip_test = FLIP_TESTS[0]

    def test_the_record_reports_both_differences_against_the_status_quo_loss(self):
        outcomes = outcomes_with({-3: FLIPPED_MIDDLE}, developed_counts_by_cost_step={-3: (3.5, 3.0)})

        record = flip_test_record(self.flip_test, outcomes, STATUS_QUO, NO_PATCH_MEAN_LOSS, self.weights)

        self.assertEqual(record["cost_step"], -3)
        self.assertEqual(record["own_response"]["point"], 30.0)
        self.assertEqual(record["own_response"]["percent_of_status_quo"], 6.0)
        self.assertEqual(record["common_response"]["point"], -20.0)
        self.assertEqual(record["common_response"]["percent_of_status_quo"], -4.0)
        self.assertTrue(record["satisfied"])
        self.assertEqual(record["developed_count_difference"]["point"], 0.5)

    def test_the_common_response_can_be_taken_from_another_policy(self):
        outcomes = outcomes_with({-3: FLIPPED_MIDDLE})
        outcomes.losses[COST_STEPS.index(-3), :, EVIDENCE_FIRST, SCORE_FIRST] = 23.0

        record = flip_test_record(self.flip_test, outcomes, EVIDENCE_FIRST, NO_PATCH_MEAN_LOSS, self.weights)

        # Both policies face the response to evidence-first: 30 for evidence-first, 23 for score-first.
        self.assertEqual(record["common_response"]["point"], 7.0)
        self.assertFalse(record["satisfied"])


class MechanismTest(unittest.TestCase):
    def test_an_interval_above_zero_confirms_more_development_against_evidence_first(self):
        self.assertEqual(mechanism_wording(0.1, 0.5), MECHANISM_CONFIRMED)

    def test_an_interval_below_zero_is_reported_as_the_opposite_direction(self):
        self.assertEqual(mechanism_wording(-0.5, -0.1), MECHANISM_OPPOSITE)

    def test_an_interval_containing_zero_confirms_nothing(self):
        self.assertEqual(mechanism_wording(-0.1, 0.2), MECHANISM_NOT_CONFIRMED)

    def test_the_record_reports_both_expected_counts_at_the_middle_cost_step(self):
        outcomes = outcomes_with({}, developed_counts_by_cost_step={-10: (6.0, 6.5), -3: (3.5, 3.0)})
        weights = resample_weights(INSTANCE_COUNT, resample_count=200, seed=5)

        record = mechanism_record(outcomes, weights)

        self.assertEqual(record["cost_step"], -3)
        self.assertEqual(record["developed_against_evidence_first"], 3.5)
        self.assertEqual(record["developed_against_score_first"], 3.0)
        self.assertEqual(record["difference"]["point"], 0.5)
        self.assertEqual(record["wording"], MECHANISM_CONFIRMED)


class CostLevelRecordTest(unittest.TestCase):
    def test_the_record_describes_the_requested_cost_step(self):
        outcomes = outcomes_with(
            {-10: LOW_ANCHOR, 0: HIGH_ANCHOR}, {0: 300.0}, developed_counts_by_cost_step={0: (1.0, 1.25)},
        )
        weights = resample_weights(INSTANCE_COUNT, resample_count=200, seed=5)

        record = cost_level_record(outcomes, 0, weights)

        self.assertEqual(record["cost_step"], 0)
        self.assertEqual(record["status_quo_mean_loss"], 300.0)
        self.assertEqual(record["own_response_difference"]["point"], -50.0)
        self.assertEqual(record["common_response_difference"]["point"], -25.0)
        self.assertEqual(record["developed_count_difference"]["point"], -0.25)


if __name__ == "__main__":
    unittest.main()
