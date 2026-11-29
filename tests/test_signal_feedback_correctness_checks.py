import unittest

import numpy as np

from signal_feedback.attacker_response import PlanTable
from signal_feedback.correctness_checks import (
    best_response_margin, calendar_distribution, calendar_distribution_gap, check_forced_status_quo_gaps,
    check_shared_score_noise, check_unresponsive_timeliness, check_zero_rationality_gaps,
    difference_reproduction_mismatches, distinct_calendar_losses, exogenous_calendar_deviations,
    first_plan_by_schedule, reproduction_mismatches, run_reference_cross_check, run_reference_timeliness_check,
)
from signal_feedback.instances import generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, pair_loss_matrix,
)
from signal_feedback.policy_evaluation import CATALOGS, POLICY_GRID, RATIONALITY_LEVELS, STATUS_QUO_INDEX


def stacked_losses(diagonal_by_policy, instance_count=3):
    """[cell, instance, catalog, rationality, k, j] matrices equal for every instance, catalog and rationality.

    Off-diagonal entries are 200; the diagonal is ``diagonal_by_policy``.
    """
    policy_count = len(POLICY_GRID)
    matrix = np.full((policy_count, policy_count), 200.0)
    matrix[np.arange(policy_count), np.arange(policy_count)] = diagonal_by_policy
    return np.tile(matrix, (1, instance_count, len(CATALOGS), len(RATIONALITY_LEVELS), 1, 1))


class ReproductionMismatchesTest(unittest.TestCase):
    """SCORE_QUALITY_SPEC.md §7 item 4."""

    def setUp(self):
        diagonal = np.full(len(POLICY_GRID), 150.0)
        diagonal[2] = 100.0
        self.sealed_losses = stacked_losses(diagonal)

    def test_identical_matrices_reproduce(self):
        self.assertEqual(reproduction_mismatches(self.sealed_losses, self.sealed_losses.copy(), 2), [])

    def test_a_relative_difference_beyond_the_tolerance_is_reported(self):
        recomputed_losses = self.sealed_losses * (1.0 + 1e-11)

        mismatches = reproduction_mismatches(self.sealed_losses, recomputed_losses, 2)

        self.assertEqual(len(mismatches), 1)
        self.assertIn("exceeds the tolerance", mismatches[0])

    def test_a_sealed_zero_reproduced_as_a_tiny_value_is_reported(self):
        self.sealed_losses[0, 0, 0, 0, 5, 6] = 0.0
        recomputed_losses = self.sealed_losses.copy()
        recomputed_losses[0, 0, 0, 0, 5, 6] = 1e-300

        mismatches = reproduction_mismatches(self.sealed_losses, recomputed_losses, 2)

        self.assertEqual(mismatches, ["a sealed zero is reproduced as a non-zero value"])

    def test_a_non_finite_value_is_reported(self):
        recomputed_losses = self.sealed_losses.copy()
        recomputed_losses[0, 1, 0, 0, 3, 3] = np.nan

        self.assertEqual(reproduction_mismatches(self.sealed_losses, recomputed_losses, 2), ["non-finite response losses"])

    def test_a_difference_inside_the_tolerance_that_changes_a_selected_policy_is_reported(self):
        just_outside_the_tie_width = np.full(len(POLICY_GRID), 150.0)
        just_outside_the_tie_width[0] = 100.0
        just_outside_the_tie_width[STATUS_QUO_INDEX] = 100.0 * (1.0 + 1.0000005e-9)
        just_inside_the_tie_width = just_outside_the_tie_width.copy()
        just_inside_the_tie_width[STATUS_QUO_INDEX] = 100.0 * (1.0 + 0.9999995e-9)

        mismatches = reproduction_mismatches(
            stacked_losses(just_outside_the_tie_width), stacked_losses(just_inside_the_tie_width), 2,
        )

        self.assertEqual(len(mismatches), len(CATALOGS) * len(RATIONALITY_LEVELS))
        self.assertIn("policies differ", mismatches[0])


class DifferenceReproductionTest(unittest.TestCase):
    """RESPONSE_FLIP_SPEC.md §6 item 4: differences of two sealed losses of about 1000 may be off by 2e-9."""

    def setUp(self):
        self.sealed_minuends = np.array([1000.0, 1000.0])
        self.sealed_subtrahends = np.array([999.999999, 400.0])

    def test_exact_differences_reproduce(self):
        mismatches = difference_reproduction_mismatches(
            self.sealed_minuends, self.sealed_subtrahends, np.array([1000.0 - 999.999999, 600.0]),
        )

        self.assertEqual(mismatches, [])

    def test_rounding_that_is_large_relative_to_a_small_difference_still_reproduces(self):
        recomputed_differences = np.array([1000.0 - 999.999999 + 1e-10, 600.0])

        mismatches = difference_reproduction_mismatches(
            self.sealed_minuends, self.sealed_subtrahends, recomputed_differences,
        )

        self.assertEqual(mismatches, [])

    def test_a_difference_off_by_more_than_the_tolerance_is_reported(self):
        recomputed_differences = np.array([1000.0 - 999.999999, 600.0 + 1e-8])

        mismatches = difference_reproduction_mismatches(
            self.sealed_minuends, self.sealed_subtrahends, recomputed_differences,
        )

        self.assertEqual(len(mismatches), 1)
        self.assertIn("beyond the tolerance", mismatches[0])

    def test_a_non_finite_difference_is_reported(self):
        mismatches = difference_reproduction_mismatches(
            self.sealed_minuends, self.sealed_subtrahends, np.array([np.nan, 600.0]),
        )

        self.assertEqual(mismatches, ["non-finite loss differences"])


class ReferenceCrossCheckCapacitiesTest(unittest.TestCase):
    """RESPONSE_FLIP_SPEC.md §6 item 2: per-period development limits of 2 and 3 against the reference."""

    def test_limits_of_two_and_three_match_the_reference_on_every_compared_row(self):
        rows_compared, mismatches = run_reference_cross_check(capacities=(2, 3))

        self.assertEqual(rows_compared, 49152)
        self.assertEqual(mismatches, [])


class ReferenceCrossCheckAdopterRankingTest(unittest.TestCase):
    """EXPLOIT_PREDICTION_SPEC.md §7 item 2: adopters sorting by the reverse of the public-score order."""

    def test_reversed_adopter_rankings_match_the_reference_on_every_compared_row(self):
        rows_compared, mismatches = run_reference_cross_check(reverses_adopter_ranking=True)

        self.assertEqual(rows_compared, 49152)
        self.assertEqual(mismatches, [])


class ResponseInvarianceChecksTest(unittest.TestCase):
    """SPEC.md §7 check 1 on stacked matrices."""

    def test_matrices_whose_rows_all_equal_the_status_quo_row_pass_both_checks(self):
        policy_count = len(POLICY_GRID)
        status_quo_row = np.linspace(120.0, 80.0, policy_count)
        response_losses = np.tile(status_quo_row, (2, 4, len(CATALOGS), len(RATIONALITY_LEVELS), policy_count, 1))

        check_zero_rationality_gaps(response_losses)
        cases_checked = check_forced_status_quo_gaps(response_losses, 2)

        self.assertEqual(cases_checked, 2 * len(CATALOGS) * len(RATIONALITY_LEVELS))

    def test_a_zero_rationality_row_that_differs_from_the_status_quo_row_fails(self):
        diagonal = np.full(len(POLICY_GRID), 150.0)

        with self.assertRaises(AssertionError):
            check_zero_rationality_gaps(stacked_losses(diagonal))


class BestResponseMarginTest(unittest.TestCase):
    """SCORE_QUALITY_SPEC.md §7 item 9."""

    def setUp(self):
        # Plans 1 and 3 schedule the same single development; plans 0 and 2 are distinct behaviours.
        self.first_plans = first_plan_by_schedule(np.array([[8, 8], [5, 8], [8, 6], [5, 8]]))

    def test_plans_sharing_a_schedule_map_to_their_smallest_bitmask(self):
        np.testing.assert_array_equal(self.first_plans, [0, 1, 2, 1])

    def test_the_margin_ignores_plans_that_share_the_best_plan_schedule(self):
        plan_table = PlanTable(np.array([0.0, 30.0, 12.0, 30.0]), np.array([0.0, 40.0, 20.0, 40.0]))

        self.assertAlmostEqual(best_response_margin(plan_table, self.first_plans, 10.0), 1.8)

    def test_a_differently_scheduled_plan_within_rounding_of_the_best_gives_a_tiny_margin(self):
        plan_table = PlanTable(np.array([0.0, 30.0, 30.0 - 1e-12, 30.0]), np.array([0.0, 40.0, 20.0, 40.0]))

        self.assertLess(best_response_margin(plan_table, self.first_plans, 10.0), 1e-11)


class ScoreNoiseAndTimelinessChecksTest(unittest.TestCase):
    """SCORE_QUALITY_SPEC.md §7 items 5, 6 and 8."""

    def test_generated_instances_share_their_noise_across_scales(self):
        check_shared_score_noise((40, 41), (6.358716, 1.48325, 0.0))

    def test_a_response_shift_at_zero_rationality_fails(self):
        with self.assertRaises(AssertionError):
            check_unresponsive_timeliness(np.array([0.0, 1e-6]), np.array([100.0, 100.0]))

    def test_rounding_sized_response_shifts_at_zero_rationality_pass(self):
        check_unresponsive_timeliness(np.array([0.0, 5e-14]), np.array([100.0, 100.0]))

    def test_timeliness_values_match_the_reference_and_include_a_plan_change_between_delays(self):
        cases_compared, mismatches = run_reference_timeliness_check()

        self.assertGreater(cases_compared, 0)
        self.assertEqual(mismatches, [])


class CalendarDistributionTest(unittest.TestCase):
    def test_plans_sharing_a_calendar_pool_their_probability(self):
        listing_by_plan = np.array([[8, 8], [3, 8], [8, 8], [3, 8]])

        distribution = calendar_distribution(np.array([0.1, 0.2, 0.3, 0.4]), listing_by_plan)

        self.assertEqual(set(distribution), {(8, 8), (3, 8)})
        self.assertAlmostEqual(distribution[(8, 8)], 0.4)
        self.assertAlmostEqual(distribution[(3, 8)], 0.6)


class CalendarDistributionGapTest(unittest.TestCase):
    def test_identical_distributions_have_no_gap(self):
        distribution = {(8, 8): 0.4, (3, 8): 0.6}

        self.assertEqual(calendar_distribution_gap(distribution, dict(distribution)), 0.0)

    def test_reweighted_calendars_are_detected_even_if_they_would_give_equal_losses(self):
        realised = {(8, 8): 0.4, (3, 8): 0.6}
        reweighted = {(8, 8): 0.6, (3, 8): 0.4}

        self.assertAlmostEqual(calendar_distribution_gap(realised, reweighted), 0.2)

    def test_a_non_finite_probability_is_rejected_instead_of_dropped(self):
        with self.assertRaises(ValueError):
            calendar_distribution_gap({(8, 8): 0.5, (3, 8): float("nan")}, {(8, 8): 0.5, (3, 8): 0.5})

    def test_a_calendar_missing_from_one_side_counts_with_its_full_probability(self):
        self.assertAlmostEqual(calendar_distribution_gap({(8, 8): 1.0}, {(3, 8): 1.0}), 1.0)


class ExogenousCalendarCheckTest(unittest.TestCase):
    """SPEC.md §7 check 3 through a second path: one simulation per distinct calendar."""

    def test_exogenous_status_quo_table_matches_the_realised_calendar_distribution_at_every_rationality(self):
        for capacity, adoption_share in ((None, 1.0), (1, 0.3)):
            with self.subTest(capacity=capacity, adoption_share=adoption_share):
                instance = generate_instance(9, vulnerability_count=6)
                periods_by_plan = development_period_matrix(instance, capacity)
                listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)
                pair_losses_by_policy = []
                for policy in POLICY_GRID:
                    pair_losses_by_policy.append(
                        pair_loss_matrix(instance, periods_by_plan, listing_by_plan, policy, adoption_share),
                    )
                costs = development_costs(instance, periods_by_plan, 0.3)
                losses_by_calendar = distinct_calendar_losses(
                    instance, periods_by_plan, listing_by_plan, adoption_share,
                )

                deviations = exogenous_calendar_deviations(
                    pair_losses_by_policy, costs, instance.value_unit, listing_by_plan, losses_by_calendar,
                )

                self.assertEqual(deviations.distribution_gap, 0.0)
                self.assertLess(deviations.relative_loss_gap, 1e-12)

    def test_exogenous_losses_rebuilt_from_mismatched_calendars_are_detected(self):
        instance = generate_instance(9, vulnerability_count=6)
        periods_by_plan = development_period_matrix(instance, None)
        listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)
        pair_losses_by_policy = []
        for policy in POLICY_GRID:
            pair_losses_by_policy.append(pair_loss_matrix(instance, periods_by_plan, listing_by_plan, policy, 1.0))
        costs = development_costs(instance, periods_by_plan, 0.3)
        losses_by_calendar = distinct_calendar_losses(instance, periods_by_plan, listing_by_plan, 1.0)
        shifted_listing = np.roll(listing_by_plan, 1, axis=0)

        deviations = exogenous_calendar_deviations(
            pair_losses_by_policy, costs, instance.value_unit, shifted_listing, losses_by_calendar,
        )

        self.assertGreater(deviations.relative_loss_gap, 1e-6)


if __name__ == "__main__":
    unittest.main()
