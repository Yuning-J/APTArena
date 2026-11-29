import unittest

import numpy as np

from signal_feedback.attacker_response import PlanTable, quantal_response
from signal_feedback.experiment_axes import development_cost_multiplier
from signal_feedback.instances import HORIZON, STATUS_QUO_POLICY, generate_instance
from signal_feedback.plan_sampling import development_periods_of, plan_attacker_values, plan_losses, sample_plans
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, own_calendar_losses,
)

RATIONALITY = 4.0
LISTING_DELAY = 1
COST_STEP = -3


def every_plan_as_selection(vulnerability_count):
    """[plan, vulnerability] membership of every plan, row k holding the plan with bitmask k."""
    plan_masks = np.arange(1 << vulnerability_count)[:, np.newaxis]
    return (plan_masks >> np.arange(vulnerability_count)) & 1 == 1


class PlanRowsTest(unittest.TestCase):
    """Plans given as selections must be simulated exactly as the enumerated plan table simulates them."""

    def setUp(self):
        self.instance = generate_instance(12, score_noise_scale=1.48325)
        self.is_selected = every_plan_as_selection(self.instance.vulnerability_count)
        self.periods_by_plan = development_period_matrix(self.instance, None)

    def test_without_a_development_limit_selected_vulnerabilities_are_developed_at_publication(self):
        periods = development_periods_of(self.instance, self.is_selected)

        np.testing.assert_array_equal(periods, self.periods_by_plan)

    def test_losses_and_attacker_values_of_selected_plans_equal_the_enumerated_table(self):
        listing_by_plan = listing_period_matrix(self.instance, self.periods_by_plan, LISTING_DELAY)
        table_losses = own_calendar_losses(self.instance, self.periods_by_plan, listing_by_plan, 1.0, 1.0)
        cost_multiplier = development_cost_multiplier(COST_STEP)
        table_costs = development_costs(self.instance, self.periods_by_plan, cost_multiplier)

        losses = plan_losses(self.instance, self.is_selected, LISTING_DELAY, 1.0)
        values = plan_attacker_values(self.instance, self.is_selected, LISTING_DELAY, 1.0, cost_multiplier)

        np.testing.assert_array_equal(losses, table_losses)
        np.testing.assert_array_equal(values, table_losses - table_costs)


class SamplePlansTest(unittest.TestCase):
    """The sampler targets the logit response: its averages approach the exact ones on an instance small enough to enumerate."""

    def setUp(self):
        self.instance = generate_instance(12, score_noise_scale=1.48325)
        periods_by_plan = development_period_matrix(self.instance, None)
        listing_by_plan = listing_period_matrix(self.instance, periods_by_plan, LISTING_DELAY)
        self.cost_multiplier = development_cost_multiplier(COST_STEP)
        losses = own_calendar_losses(self.instance, periods_by_plan, listing_by_plan, STATUS_QUO_POLICY, 1.0)
        costs = development_costs(self.instance, periods_by_plan, self.cost_multiplier)
        exact_response = quantal_response(PlanTable(losses - costs, losses), RATIONALITY, self.instance.value_unit)
        self.exact_mean_loss = float(np.dot(exact_response, losses))
        self.exact_developed_count = float(np.dot(exact_response, (periods_by_plan < HORIZON).sum(axis=1)))

        self.plans = sample_plans(
            self.instance, LISTING_DELAY, RATIONALITY, self.cost_multiplier, STATUS_QUO_POLICY, chain_count=64,
            burn_in_sweeps=20, sample_sweeps=60, generator=np.random.default_rng(7),
        )

    def test_it_returns_one_plan_per_chain_and_kept_sweep(self):
        self.assertEqual(self.plans.shape, (60 * 64, self.instance.vulnerability_count))

    def test_the_sampled_mean_loss_is_within_one_percent_of_the_exact_expected_loss(self):
        sampled_mean_loss = float(plan_losses(self.instance, self.plans, LISTING_DELAY, STATUS_QUO_POLICY).mean())

        self.assertLess(abs(sampled_mean_loss - self.exact_mean_loss), 0.01 * self.exact_mean_loss)

    def test_the_sampled_number_of_developed_vulnerabilities_is_close_to_the_exact_expectation(self):
        sampled_developed_count = float(self.plans.sum(axis=1).mean())

        self.assertAlmostEqual(sampled_developed_count, self.exact_developed_count, delta=0.05)


if __name__ == "__main__":
    unittest.main()
