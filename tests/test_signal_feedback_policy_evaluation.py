import math
import unittest

import numpy as np

from signal_feedback.attacker_response import best_response
from signal_feedback.instances import generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, pair_loss_matrix,
)
from signal_feedback.policy_evaluation import (
    POLICY_GRID, RATIONALITY_LEVELS, STATUS_QUO_INDEX, anticipation_gaps, catalog_plan_tables, choose_policies,
    instance_response_losses, select_policy_index,
)


def instance_inputs(seed, cost_multiplier=0.5):
    instance = generate_instance(seed, vulnerability_count=5)
    periods_by_plan = development_period_matrix(instance, None)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)
    pair_losses_by_policy = []
    for policy in POLICY_GRID:
        pair_losses_by_policy.append(pair_loss_matrix(instance, periods_by_plan, listing_by_plan, policy, 1.0))
    costs = development_costs(instance, periods_by_plan, cost_multiplier)
    return pair_losses_by_policy, costs, instance.value_unit


def policy_matrix_with(diagonal, status_quo_row):
    """An 11 × 11 response-loss matrix with a given diagonal and status-quo row, 100 elsewhere."""
    losses = np.full((len(POLICY_GRID), len(POLICY_GRID)), 100.0)
    losses[STATUS_QUO_INDEX] = status_quo_row
    np.fill_diagonal(losses, diagonal)
    return losses


class SelectPolicyIndexTest(unittest.TestCase):
    def test_the_lowest_mean_loss_is_selected(self):
        losses = np.arange(11.0)[::-1]

        self.assertEqual(select_policy_index(losses), 10)

    def test_ties_go_to_the_policy_closest_to_the_status_quo_then_the_smaller_one(self):
        losses = np.ones(11)
        losses[[2, 7, 9]] = 0.0

        self.assertEqual(select_policy_index(losses), 7)

    def test_rounding_differences_count_as_ties(self):
        losses = np.full(11, 2.0)
        losses[3] = 1.0
        losses[8] = 1.0 + 1e-13

        self.assertEqual(select_policy_index(losses), 8)

    def test_small_losses_use_a_purely_relative_tie_tolerance(self):
        losses = np.full(11, 2.0)
        losses[3] = 0.01
        losses[8] = 0.01 + 5e-10

        self.assertEqual(select_policy_index(losses), 3)

    def test_a_candidate_just_beyond_the_tolerance_is_not_tied(self):
        losses = np.full(11, 2.0)
        losses[3] = 1.0
        losses[8] = 1.000000001

        self.assertEqual(select_policy_index(losses), 3)

    def test_equidistant_ties_go_to_the_smaller_policy(self):
        losses = np.ones(11)
        losses[[7, 9]] = 0.0

        self.assertEqual(select_policy_index(losses), 7)


class ChoosePoliciesTest(unittest.TestCase):
    def test_a_policy_invariant_response_gives_the_same_anticipating_and_frozen_choice(self):
        row = np.linspace(5.0, 0.0, 11)
        losses = np.tile(row, (11, 1))

        choice = choose_policies(losses)

        self.assertEqual((choice.anticipating_index, choice.frozen_input_index), (10, 10))
        self.assertEqual(choice.retraining_fixed_point_index, 10)

    def test_anticipation_and_frozen_input_minimise_different_objectives(self):
        diagonal = np.full(11, 50.0)
        diagonal[3] = 1.0
        status_quo_row = np.full(11, 60.0)
        status_quo_row[10] = 2.0

        choice = choose_policies(policy_matrix_with(diagonal, status_quo_row))

        self.assertEqual((choice.anticipating_index, choice.frozen_input_index), (3, 10))

    def test_retraining_that_returns_to_a_visited_policy_is_reported_as_a_cycle(self):
        losses = np.full((11, 11), 10.0)
        losses[STATUS_QUO_INDEX, 2] = 0.0
        losses[2, STATUS_QUO_INDEX] = 0.0

        choice = choose_policies(losses)

        self.assertTrue(choice.retraining_cycles)
        self.assertIsNone(choice.retraining_fixed_point_index)
        self.assertEqual(choice.retraining_path, (STATUS_QUO_INDEX, 2, STATUS_QUO_INDEX))


class CorrectnessChecksTest(unittest.TestCase):
    """SPEC.md §7 checks 1 and 3 on simulated instances."""

    def test_zero_rationality_gives_identical_rows_and_zero_gaps_in_both_catalogs(self):
        pair_losses_by_policy, costs, value_unit = instance_inputs(seed=7)

        matrices = instance_response_losses(pair_losses_by_policy, costs, value_unit)

        zero_index = RATIONALITY_LEVELS.index(0.0)
        for catalog_index in range(2):
            matrix = matrices[catalog_index, zero_index]
            np.testing.assert_array_equal(matrix, np.tile(matrix[STATUS_QUO_INDEX], (11, 1)))
            choice = choose_policies(matrix)
            np.testing.assert_array_equal(anticipation_gaps(matrix[np.newaxis], choice), [0.0])

    def test_a_response_forced_to_the_status_quo_gives_zero_gaps(self):
        pair_losses_by_policy, costs, value_unit = instance_inputs(seed=7)
        matrices = instance_response_losses(pair_losses_by_policy, costs, value_unit)
        best_response_matrix = matrices[0, RATIONALITY_LEVELS.index(math.inf)]

        forced = np.tile(best_response_matrix[STATUS_QUO_INDEX], (11, 1))
        choice = choose_policies(forced)

        np.testing.assert_array_equal(anticipation_gaps(forced[np.newaxis], choice), [0.0])

    def test_exogenous_calendar_at_the_status_quo_is_the_endogenous_best_response_calendar(self):
        pair_losses_by_policy, costs, value_unit = instance_inputs(seed=7)

        tables = catalog_plan_tables(pair_losses_by_policy, costs, math.inf, value_unit)

        status_quo_plan = int(np.argmax(best_response(tables["endogenous"][STATUS_QUO_INDEX])))
        expected_losses = pair_losses_by_policy[STATUS_QUO_INDEX][:, status_quo_plan]
        np.testing.assert_array_equal(tables["exogenous"][STATUS_QUO_INDEX].defender_losses, expected_losses)
        self.assertEqual(
            tables["exogenous"][STATUS_QUO_INDEX].defender_losses[status_quo_plan],
            tables["endogenous"][STATUS_QUO_INDEX].defender_losses[status_quo_plan],
        )

    def test_finite_rationality_exogenous_calendars_follow_the_status_quo_response_distribution(self):
        pair_losses_by_policy, costs, value_unit = instance_inputs(seed=7)

        tables = catalog_plan_tables(pair_losses_by_policy, costs, 4.0, value_unit)

        endogenous_values = tables["endogenous"][STATUS_QUO_INDEX].attacker_values
        weights = np.exp(4.0 * (endogenous_values - endogenous_values.max()) / value_unit)
        calendar_probabilities = weights / weights.sum()
        np.testing.assert_allclose(
            tables["exogenous"][3].defender_losses, pair_losses_by_policy[3] @ calendar_probabilities, rtol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
