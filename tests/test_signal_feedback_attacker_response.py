import unittest

import numpy as np

from signal_feedback.attacker_response import (
    PlanOutcome, PlanTable, all_plans, attacker_response, best_response, evaluate_plans, expected_defender_loss,
    quantal_response,
)


def table_from_values(attacker_values, defender_losses=None):
    if defender_losses is None:
        defender_losses = [0.0] * len(attacker_values)
    return PlanTable(np.array(attacker_values, dtype=float), np.array(defender_losses, dtype=float))


class SumOfMembers:
    """Evaluator whose attacker value is the sum of member weights and loss is the member count."""

    def __init__(self, weights):
        self.weights = weights
        self.calls = 0

    def __call__(self, plan):
        self.calls += 1
        return PlanOutcome(sum(self.weights[index] for index in plan), float(len(plan)))


class AllPlansTest(unittest.TestCase):
    def test_all_plans_lists_every_subset_in_bitmask_order(self):
        plans = all_plans(3)

        self.assertEqual(plans, ((), (0,), (1,), (0, 1), (2,), (0, 2), (1, 2), (0, 1, 2)))

    def test_all_plans_rejects_counts_beyond_the_enumeration_limit(self):
        with self.assertRaises(ValueError):
            all_plans(17)


class EvaluatePlansTest(unittest.TestCase):
    def test_evaluate_plans_records_each_outcome_in_canonical_order(self):
        evaluator = SumOfMembers([1.0, 10.0])

        table = evaluate_plans(2, evaluator)

        np.testing.assert_array_equal(table.attacker_values, [0.0, 1.0, 10.0, 11.0])
        np.testing.assert_array_equal(table.defender_losses, [0.0, 1.0, 1.0, 2.0])

    def test_evaluate_plans_rejects_non_finite_outcomes(self):
        with self.assertRaises(ValueError):
            evaluate_plans(1, lambda plan: PlanOutcome(float("nan"), 0.0))


class PlanTableTest(unittest.TestCase):
    def test_plan_table_rejects_lengths_that_are_not_a_plan_count(self):
        with self.assertRaises(ValueError):
            table_from_values([0.0, 1.0, 2.0])

    def test_plan_table_rejects_losses_of_a_different_length(self):
        with self.assertRaises(ValueError):
            table_from_values([0.0, 1.0], defender_losses=[0.0, 1.0, 2.0, 3.0])


class BestResponseTest(unittest.TestCase):
    def test_best_response_puts_all_mass_on_the_highest_value(self):
        table = table_from_values([0.0, 3.0, -1.0, 2.0])

        probabilities = best_response(table)

        np.testing.assert_array_equal(probabilities, [0.0, 1.0, 0.0, 0.0])

    def test_best_response_breaks_ties_toward_the_earliest_plan(self):
        table = table_from_values([0.0, 5.0, 5.0, 1.0])

        probabilities = best_response(table)

        np.testing.assert_array_equal(probabilities, [0.0, 1.0, 0.0, 0.0])


class QuantalResponseTest(unittest.TestCase):
    def test_zero_rationality_gives_the_uniform_distribution(self):
        table = table_from_values([0.0, 7.0, -3.0, 2.0])

        probabilities = quantal_response(table, rationality=0.0, value_scale=10.0)

        np.testing.assert_allclose(probabilities, [0.25, 0.25, 0.25, 0.25])

    def test_quantal_response_ignores_a_common_shift_in_attacker_values(self):
        values = [0.0, 7.0, -3.0, 2.0]
        shifted = [value + 100.0 for value in values]

        original = quantal_response(table_from_values(values), rationality=4.0, value_scale=10.0)
        moved = quantal_response(table_from_values(shifted), rationality=4.0, value_scale=10.0)

        np.testing.assert_allclose(original, moved)

    def test_quantal_response_orders_probabilities_by_attacker_value(self):
        table = table_from_values([0.0, 7.0, -3.0, 2.0])

        probabilities = quantal_response(table, rationality=4.0, value_scale=10.0)

        self.assertEqual(list(np.argsort(probabilities)), [2, 0, 3, 1])

    def test_high_rationality_approaches_the_best_response(self):
        table = table_from_values([0.0, 7.0, -3.0, 2.0])

        probabilities = quantal_response(table, rationality=1_000.0, value_scale=10.0)

        np.testing.assert_allclose(probabilities, best_response(table), atol=1e-12)

    def test_infinite_rationality_gives_the_best_response(self):
        table = table_from_values([0.0, 7.0, -3.0, 2.0])

        probabilities = attacker_response(table, rationality=float("inf"), value_scale=10.0)

        np.testing.assert_array_equal(probabilities, [0.0, 1.0, 0.0, 0.0])

    def test_quantal_response_rejects_invalid_parameters(self):
        table = table_from_values([0.0, 1.0])

        for rationality, value_scale in ((-1.0, 1.0), (float("inf"), 1.0), (1.0, 0.0), (1.0, float("nan"))):
            with self.subTest(rationality=rationality, value_scale=value_scale):
                with self.assertRaises(ValueError):
                    quantal_response(table, rationality=rationality, value_scale=value_scale)


class ExpectedDefenderLossTest(unittest.TestCase):
    def test_expected_defender_loss_weights_losses_by_plan_probability(self):
        table = table_from_values([0.0, 1.0, 2.0, 3.0], defender_losses=[0.0, 10.0, 30.0, 50.0])

        loss = expected_defender_loss(np.array([0.5, 0.25, 0.25, 0.0]), table)

        self.assertAlmostEqual(loss, 10.0)

    def test_frozen_probabilities_score_a_different_policy_table(self):
        status_quo = table_from_values([0.0, 5.0, 1.0, -1.0], defender_losses=[0.0, 8.0, 2.0, 0.0])
        candidate = table_from_values([0.0, 1.0, 5.0, -1.0], defender_losses=[0.0, 3.0, 9.0, 0.0])

        frozen_loss = expected_defender_loss(best_response(status_quo), candidate)
        anticipated_loss = expected_defender_loss(best_response(candidate), candidate)

        self.assertEqual((frozen_loss, anticipated_loss), (3.0, 9.0))

    def test_expected_defender_loss_rejects_mismatched_tables(self):
        table = table_from_values([0.0, 1.0])

        with self.assertRaises(ValueError):
            expected_defender_loss(np.array([1.0]), table)


if __name__ == "__main__":
    unittest.main()
