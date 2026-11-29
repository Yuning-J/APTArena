import math
import unittest

import numpy as np

from signal_feedback.round_one_decision import (
    QUANTITIES, bootstrap_resample_indices, classify_round_one, holding_delay_capacity_levels, is_satisfied,
    paired_interval,
)

COST_LEVELS = (1.0, 0.25, 0.05)
ADOPTION_SHARES = (0.3, 1.0)
LISTING_DELAYS = (1, 3)
CAPACITIES = (None, 1)


def satisfied_grid(satisfying_cells):
    satisfied = {}
    for cost_level in COST_LEVELS:
        for adoption_share in ADOPTION_SHARES:
            for listing_delay in LISTING_DELAYS:
                for capacity in CAPACITIES:
                    key = (cost_level, adoption_share, listing_delay, capacity)
                    satisfied[key] = key in satisfying_cells
    return satisfied


def holds_with(true_keys):
    holds = {}
    for quantity in QUANTITIES:
        for rationality in (0.0, 1.0, 4.0, 16.0, math.inf):
            holds[(quantity, rationality)] = (quantity, rationality) in true_keys
    return holds


class PairedIntervalTest(unittest.TestCase):
    def test_constant_values_give_a_degenerate_interval(self):
        values = np.full(50, 3.0)

        point, lower, upper = paired_interval(values, bootstrap_resample_indices(50))

        self.assertEqual((point, lower, upper), (3.0, 3.0, 3.0))

    def test_resample_indices_are_reproducible(self):
        np.testing.assert_array_equal(bootstrap_resample_indices(50), bootstrap_resample_indices(50))


class IsSatisfiedTest(unittest.TestCase):
    def test_a_material_effect_with_a_positive_lower_bound_is_satisfied(self):
        self.assertTrue(is_satisfied(point=3.0, lower=0.5, status_quo_mean_loss=100.0, is_small_denominator=False))

    def test_an_effect_below_two_percent_of_the_status_quo_is_not_satisfied(self):
        self.assertFalse(is_satisfied(point=1.9, lower=0.5, status_quo_mean_loss=100.0, is_small_denominator=False))

    def test_an_interval_touching_zero_is_not_satisfied(self):
        self.assertFalse(is_satisfied(point=5.0, lower=0.0, status_quo_mean_loss=100.0, is_small_denominator=False))

    def test_a_small_denominator_cell_is_never_satisfied(self):
        self.assertFalse(is_satisfied(point=5.0, lower=1.0, status_quo_mean_loss=100.0, is_small_denominator=True))


class HoldingLevelsTest(unittest.TestCase):
    def test_adjacent_costs_at_both_adoption_shares_hold_at_that_delay_and_capacity(self):
        satisfied = satisfied_grid({
            (1.0, 0.3, 3, 1), (0.25, 0.3, 3, 1), (0.25, 1.0, 3, 1), (0.05, 1.0, 3, 1),
        })

        levels = holding_delay_capacity_levels(satisfied, COST_LEVELS, ADOPTION_SHARES, LISTING_DELAYS, CAPACITIES)

        self.assertEqual(levels, [(3, 1)])

    def test_non_adjacent_costs_do_not_hold(self):
        satisfied = satisfied_grid({
            (1.0, 0.3, 1, None), (0.05, 0.3, 1, None), (1.0, 1.0, 1, None), (0.25, 1.0, 1, None),
        })

        levels = holding_delay_capacity_levels(satisfied, COST_LEVELS, ADOPTION_SHARES, LISTING_DELAYS, CAPACITIES)

        self.assertEqual(levels, [])

    def test_one_adoption_share_alone_does_not_hold(self):
        satisfied = satisfied_grid({(1.0, 1.0, 1, None), (0.25, 1.0, 1, None)})

        levels = holding_delay_capacity_levels(satisfied, COST_LEVELS, ADOPTION_SHARES, LISTING_DELAYS, CAPACITIES)

        self.assertEqual(levels, [])


class ClassifyRoundOneTest(unittest.TestCase):
    def test_a_contribution_at_full_and_moderate_rationality_is_outcome_a(self):
        holds = holds_with({("catalog_contribution", math.inf), ("catalog_contribution", 4.0)})

        self.assertEqual(classify_round_one(holds), "A")

    def test_a_contribution_only_at_full_rationality_is_outcome_b(self):
        holds = holds_with({("catalog_contribution", math.inf), ("catalog_contribution", 16.0)})

        self.assertEqual(classify_round_one(holds), "B")

    def test_an_exogenous_gap_without_a_contribution_is_outcome_b(self):
        holds = holds_with({("exogenous_gap", math.inf)})

        self.assertEqual(classify_round_one(holds), "B")

    def test_nothing_holding_at_full_rationality_is_outcome_c(self):
        holds = holds_with({("endogenous_gap", 4.0)})

        self.assertEqual(classify_round_one(holds), "C")


if __name__ == "__main__":
    unittest.main()
