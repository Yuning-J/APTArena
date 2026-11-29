import unittest

import numpy as np

from signal_feedback.policy_boundary_decision import (
    MAIN_TESTS, VERDICT_CONFIRMED, VERDICT_NOT_CONFIRMED, VERDICT_PARTLY_CONFIRMED,
    WORDING_CHANGES_WITHOUT_CONFIRMED_REVERSAL, WORDING_NO_EFFECT, WORDING_RESIZES,
    WORDING_RESIZES_WITH_POINT_DIRECTION, WORDING_REVERSES, GridAxes, RegisteredTest, Setting, classify_boundary,
    evaluate_registered_test, mean_interval, positive_to_negative_reversals, resample_weights, reversal_category,
    reversal_log_cost, reversal_summary, strategic_response_wording,
)

AXES = GridAxes(
    qualities=(0.55, 1.00), adoption_shares=(1.0,), capacities=(None, 1), listing_delays=(1,),
    cost_steps=(-8, -6, -4, -2, 0, 2, 4), rationality_levels=(4.0,),
)
SETTING = Setting(adoption_share=1.0, listing_delay=1, rationality=4.0)
INSTANCE_COUNT = 4
NO_PATCH_MEAN_LOSS = 2000.0
STATUS_QUO_LOSS = 500.0
EXACT_SCORES = AXES.qualities.index(1.00)
NOISY_SCORES = AXES.qualities.index(0.55)
UNLIMITED = 0
ONE_PER_PERIOD = 1


def constant_array(value):
    """[quality, α, K, L, cost, instance, rationality] filled with one value."""
    return np.full((2, 1, 2, 1, len(AXES.cost_steps), INSTANCE_COUNT, 1), float(value))


def differences_with(cell_values):
    """Zero differences except ``{(quality index, capacity index, cost step): value}``, equal for every instance."""
    differences = constant_array(0.0)
    for (quality_index, capacity_index, cost_step), value in cell_values.items():
        differences[quality_index, 0, capacity_index, 0, AXES.cost_steps.index(cost_step)] = value
    return differences


def low_cost_test_cells(unlimited_value, one_per_period_value):
    cell_values = {}
    for cost_step in (-8, -6, -4):
        cell_values[(EXACT_SCORES, UNLIMITED, cost_step)] = unlimited_value
        cell_values[(EXACT_SCORES, ONE_PER_PERIOD, cost_step)] = one_per_period_value
    return cell_values


class RegisteredTestSummaryTest(unittest.TestCase):
    """POLICY_BOUNDARY_SPEC.md §8 item 1: aggregates worked out by hand.

    Every instance has the same value, so each interval collapses onto its mean.
    """

    def setUp(self):
        self.weights = resample_weights(INSTANCE_COUNT, resample_count=200, seed=5)
        self.low_cost_test = MAIN_TESTS[0]
        self.high_cost_test = MAIN_TESTS[1]

    def evaluate(self, test, own_differences, common_differences=None, status_quo_loss=STATUS_QUO_LOSS):
        if common_differences is None:
            common_differences = own_differences
        return evaluate_registered_test(
            test, own_differences, common_differences, constant_array(status_quo_loss), AXES, SETTING,
            NO_PATCH_MEAN_LOSS, self.weights,
        )

    def test_a_positive_aggregate_weights_both_capacities_equally(self):
        own_differences = differences_with(low_cost_test_cells(30.0, 10.0))

        record = self.evaluate(self.low_cost_test, own_differences)

        self.assertAlmostEqual(record["own_response"]["point"], 20.0)
        self.assertAlmostEqual(record["own_response"]["percent_of_status_quo"], 4.0)
        self.assertTrue(record["own_response"]["satisfied"])
        self.assertAlmostEqual(record["by_capacity"][UNLIMITED]["point"], 30.0)
        self.assertAlmostEqual(record["by_capacity"][ONE_PER_PERIOD]["point"], 10.0)

    def test_a_negative_aggregate_satisfies_a_test_that_expects_a_negative_sign(self):
        own_differences = differences_with({
            (EXACT_SCORES, UNLIMITED, 2): -30.0, (EXACT_SCORES, UNLIMITED, 4): -30.0,
            (EXACT_SCORES, ONE_PER_PERIOD, 2): -10.0, (EXACT_SCORES, ONE_PER_PERIOD, 4): -10.0,
        })

        record = self.evaluate(self.high_cost_test, own_differences)

        self.assertAlmostEqual(record["own_response"]["point"], -20.0)
        self.assertTrue(record["own_response"]["satisfied"])

    def test_an_aggregate_with_the_unexpected_sign_is_not_satisfied(self):
        own_differences = differences_with(low_cost_test_cells(-30.0, -10.0))

        record = self.evaluate(self.low_cost_test, own_differences)

        self.assertFalse(record["own_response"]["satisfied"])

    def test_an_aggregate_below_two_percent_of_the_status_quo_loss_is_not_satisfied(self):
        own_differences = differences_with(low_cost_test_cells(6.0, 4.0))

        record = self.evaluate(self.low_cost_test, own_differences)

        self.assertAlmostEqual(record["own_response"]["percent_of_status_quo"], 1.0)
        self.assertFalse(record["own_response"]["satisfied"])

    def test_a_status_quo_loss_below_one_percent_of_the_no_patch_loss_is_never_satisfied(self):
        own_differences = differences_with(low_cost_test_cells(30.0, 10.0))

        record = self.evaluate(self.low_cost_test, own_differences, status_quo_loss=10.0)

        self.assertTrue(record["own_response"]["small_denominator"])
        self.assertIsNone(record["own_response"]["percent_of_status_quo"])
        self.assertFalse(record["own_response"]["satisfied"])

    def test_the_response_part_is_the_own_response_difference_minus_the_common_response_one(self):
        own_differences = differences_with(low_cost_test_cells(30.0, 10.0))
        common_differences = differences_with(low_cost_test_cells(-6.0, -2.0))

        record = self.evaluate(self.low_cost_test, own_differences, common_differences)

        self.assertAlmostEqual(record["common_response"]["point"], -4.0)
        self.assertAlmostEqual(record["response_part"]["point"], 24.0)
        self.assertEqual(record["strategic_response_wording"], WORDING_REVERSES)

    def test_a_single_cost_test_reads_the_cell_of_its_own_quality(self):
        own_differences = differences_with({(NOISY_SCORES, UNLIMITED, -2): -40.0, (NOISY_SCORES, ONE_PER_PERIOD, -2): -20.0})

        record = self.evaluate(RegisteredTest("C3b", 0.55, (-2,), -1), own_differences)

        self.assertAlmostEqual(record["own_response"]["point"], -30.0)
        self.assertTrue(record["own_response"]["satisfied"])


class VerdictTest(unittest.TestCase):
    def test_all_four_main_tests_confirm(self):
        self.assertEqual(classify_boundary({"C1": True, "C2": True, "C3a": True, "C3b": True}), VERDICT_CONFIRMED)

    def test_a_cost_reversal_without_the_quality_effect_is_partly_confirmed(self):
        self.assertEqual(
            classify_boundary({"C1": True, "C2": True, "C3a": True, "C3b": False}), VERDICT_PARTLY_CONFIRMED,
        )

    def test_a_missing_cost_reversal_is_not_confirmed_whatever_the_quality_tests_show(self):
        self.assertEqual(
            classify_boundary({"C1": True, "C2": False, "C3a": True, "C3b": True}), VERDICT_NOT_CONFIRMED,
        )


def interval(point, lower, upper):
    return {"point": point, "lower": lower, "upper": upper}


class StrategicResponseWordingTest(unittest.TestCase):
    def test_opposite_signs_with_both_intervals_off_zero_is_a_reversal(self):
        wording = strategic_response_wording(interval(20, 10, 30), interval(-8, -12, -4), interval(28, 20, 36))

        self.assertEqual(wording, WORDING_REVERSES)

    def test_both_intervals_off_zero_on_the_same_side_only_resizes(self):
        wording = strategic_response_wording(interval(20, 10, 30), interval(8, 4, 12), interval(12, 5, 19))

        self.assertEqual(wording, WORDING_RESIZES)

    def test_same_point_signs_with_one_interval_holding_zero_names_the_point_direction(self):
        wording = strategic_response_wording(interval(20, 10, 30), interval(3, -2, 8), interval(17, 9, 25))

        self.assertEqual(wording, WORDING_RESIZES_WITH_POINT_DIRECTION)

    def test_opposite_point_signs_with_one_interval_holding_zero_leaves_the_reversal_unconfirmed(self):
        wording = strategic_response_wording(interval(20, 10, 30), interval(-2, -9, 5), interval(22, 12, 32))

        self.assertEqual(wording, WORDING_CHANGES_WITHOUT_CONFIRMED_REVERSAL)

    def test_a_response_part_whose_interval_holds_zero_is_no_effect(self):
        wording = strategic_response_wording(interval(20, 10, 30), interval(18, 9, 27), interval(2, -3, 7))

        self.assertEqual(wording, WORDING_NO_EFFECT)

    def test_opposite_point_signs_are_no_effect_while_the_response_part_holds_zero(self):
        wording = strategic_response_wording(interval(4, -6, 14), interval(-3, -12, 6), interval(7, -2, 16))

        self.assertEqual(wording, WORDING_NO_EFFECT)


class MeanIntervalTest(unittest.TestCase):
    def test_weights_give_the_same_resampled_means_as_drawing_instances(self):
        values = np.array([3.0, -1.0, 4.0, 1.0, -5.0, 9.0])
        drawn_instances = np.random.default_rng(11).integers(0, len(values), size=(300, len(values)))

        point, lower, upper = mean_interval(values, resample_weights(len(values), resample_count=300, seed=11))

        expected_lower, expected_upper = np.percentile(values[drawn_instances].mean(axis=1), [2.5, 97.5])
        self.assertAlmostEqual(point, values.mean())
        self.assertAlmostEqual(lower, expected_lower)
        self.assertAlmostEqual(upper, expected_upper)


class ReversalTest(unittest.TestCase):
    """POLICY_BOUNDARY_SPEC.md §6 item 2."""

    def test_adjacent_levels_are_interpolated_in_log_cost(self):
        differences = [5.0, 2.0, -6.0, -9.0]
        cost_steps = (-8, -4, -2, 0)

        reversals = positive_to_negative_reversals(differences)

        self.assertEqual(reversals, [(1, 2)])
        # A quarter of the way from step -4 to step -2 is step -3.5, and four steps double the cost.
        self.assertAlmostEqual(reversal_log_cost(differences, cost_steps, 1, 2), -0.875)
        self.assertEqual(reversal_category(differences), "one_reversal")

    def test_a_single_zero_level_between_the_signs_is_the_location(self):
        differences = [5.0, 0.0, -6.0]

        self.assertEqual(positive_to_negative_reversals(differences), [(0, 2)])
        self.assertAlmostEqual(reversal_log_cost(differences, (-4, -2, 0), 0, 2), -0.5)

    def test_the_summary_lists_the_zero_levels_between_the_signs(self):
        instances_with_zero_levels = np.tile([5.0, 0.0, 0.0, -6.0], (4, 1))

        summary = reversal_summary(instances_with_zero_levels, (-8, -4, 0, 4), resample_weights(4, resample_count=50, seed=2))

        self.assertEqual(summary["reversals"][0]["zero_cost_steps"], [-4, 0])

    def test_several_zero_levels_between_the_signs_give_their_middle_in_log_cost(self):
        differences = [5.0, 0.0, 0.0, -6.0]

        self.assertAlmostEqual(reversal_log_cost(differences, (-8, -4, 0, 4), 0, 3), -0.5)

    def test_two_positive_to_negative_changes_are_multiple_reversals(self):
        differences = [5.0, -1.0, 2.0, -6.0]

        self.assertEqual(positive_to_negative_reversals(differences), [(0, 1), (2, 3)])
        self.assertEqual(reversal_category(differences), "multiple_reversals")

    def test_a_change_from_negative_to_positive_alone_is_not_a_reversal(self):
        differences = [-5.0, 0.0, 6.0]

        self.assertEqual(positive_to_negative_reversals(differences), [])
        self.assertEqual(reversal_category(differences), "only_negative_to_positive")

    def test_sequences_without_both_signs_are_labelled_by_their_sign(self):
        self.assertEqual(reversal_category([0.0, 0.0]), "all_zero")
        self.assertEqual(reversal_category([0.0, 3.0, 1.0]), "all_positive")
        self.assertEqual(reversal_category([-2.0, 0.0, -1.0]), "all_negative")

    def test_the_bootstrap_interval_is_conditional_on_resamples_that_reverse(self):
        reversing_instances = np.tile([4.0, -4.0], (6, 1))
        weights = resample_weights(6, resample_count=100, seed=3)

        summary = reversal_summary(reversing_instances, (-2, 0), weights)

        self.assertEqual(summary["category"], "one_reversal")
        self.assertEqual(summary["resamples_with_reversal_share"], 1.0)
        lower, upper = summary["conditional_log2_cost_ratio_interval"]
        self.assertAlmostEqual(lower, -0.25)
        self.assertAlmostEqual(upper, -0.25)

    def test_no_reversal_in_any_resample_leaves_the_interval_empty(self):
        negative_instances = np.tile([-4.0, -1.0], (6, 1))
        weights = resample_weights(6, resample_count=100, seed=3)

        summary = reversal_summary(negative_instances, (-2, 0), weights)

        self.assertEqual(summary["category"], "all_negative")
        self.assertEqual(summary["resamples_with_reversal_share"], 0.0)
        self.assertIsNone(summary["conditional_log2_cost_ratio_interval"])


if __name__ == "__main__":
    unittest.main()
