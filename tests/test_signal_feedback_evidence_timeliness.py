import math
import unittest

import numpy as np

from signal_feedback.evidence_timeliness import (
    LONG_LISTING_DELAY, SHORT_LISTING_DELAY, evidence_timeliness, status_quo_timeliness,
)
from signal_feedback.instances import STATUS_QUO_POLICY, generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, pair_loss_matrix,
)

SHORT_DELAY_LOSSES = np.array([0.0, 10.0, 20.0, 25.0])
LONG_DELAY_LOSSES = np.array([0.0, 14.0, 23.0, 31.0])


class EvidenceTimelinessTest(unittest.TestCase):
    """SCORE_QUALITY_SPEC.md §7 item 8: hand-computed decompositions with different plans under the two delays."""

    def test_a_plan_change_under_the_long_delay_is_split_from_the_calendar_effect(self):
        short_delay_response = np.array([0.0, 1.0, 0.0, 0.0])
        long_delay_response = np.array([0.0, 0.0, 0.0, 1.0])

        timeliness = evidence_timeliness(
            short_delay_response, SHORT_DELAY_LOSSES, long_delay_response, LONG_DELAY_LOSSES,
        )

        self.assertAlmostEqual(timeliness.total, 21.0)
        self.assertAlmostEqual(timeliness.fixed_behaviour, 4.0)
        self.assertAlmostEqual(timeliness.response_shift, 17.0)

    def test_mixed_responses_weight_each_plan_by_its_probability(self):
        short_delay_response = np.array([0.5, 0.5, 0.0, 0.0])
        long_delay_response = np.array([0.25, 0.25, 0.5, 0.0])

        timeliness = evidence_timeliness(
            short_delay_response, SHORT_DELAY_LOSSES, long_delay_response, LONG_DELAY_LOSSES,
        )

        self.assertAlmostEqual(timeliness.total, 10.0)
        self.assertAlmostEqual(timeliness.fixed_behaviour, 2.0)
        self.assertAlmostEqual(timeliness.response_shift, 8.0)

    def test_exchanging_the_two_responses_gives_a_different_fixed_behaviour_value(self):
        short_delay_response = np.array([0.0, 1.0, 0.0, 0.0])
        long_delay_response = np.array([0.0, 0.0, 0.0, 1.0])

        exchanged = evidence_timeliness(
            long_delay_response, SHORT_DELAY_LOSSES, short_delay_response, LONG_DELAY_LOSSES,
        )

        self.assertAlmostEqual(exchanged.fixed_behaviour, 6.0)
        self.assertNotAlmostEqual(exchanged.fixed_behaviour, 4.0)

    def test_an_unchanged_response_leaves_no_response_shift(self):
        response = np.array([0.1, 0.2, 0.3, 0.4])

        timeliness = evidence_timeliness(response, SHORT_DELAY_LOSSES, response, LONG_DELAY_LOSSES)

        self.assertAlmostEqual(timeliness.response_shift, 0.0)
        self.assertAlmostEqual(timeliness.total, timeliness.fixed_behaviour)


def status_quo_pair_losses(instance, listing_delay, adoption_share):
    periods_by_plan = development_period_matrix(instance, None)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    return pair_loss_matrix(instance, periods_by_plan, listing_by_plan, STATUS_QUO_POLICY, adoption_share)


class StatusQuoTimelinessTest(unittest.TestCase):
    def setUp(self):
        self.instance = generate_instance(7, vulnerability_count=5, score_noise_scale=1.0)
        self.costs = development_costs(self.instance, development_period_matrix(self.instance, None), 0.5)
        self.short_delay_pair_losses = status_quo_pair_losses(self.instance, SHORT_LISTING_DELAY, 0.3)
        self.long_delay_pair_losses = status_quo_pair_losses(self.instance, LONG_LISTING_DELAY, 0.3)

    def test_a_uniform_attacker_has_no_response_shift(self):
        timeliness = status_quo_timeliness(
            self.short_delay_pair_losses, self.long_delay_pair_losses, self.costs, 0.0, self.instance.value_unit,
        )

        self.assertAlmostEqual(timeliness.response_shift, 0.0, places=9)

    def test_later_listing_never_lowers_the_loss_of_a_fixed_plan_distribution(self):
        timeliness = status_quo_timeliness(
            self.short_delay_pair_losses, self.long_delay_pair_losses, self.costs, math.inf, self.instance.value_unit,
        )

        self.assertGreaterEqual(timeliness.fixed_behaviour, 0.0)


if __name__ == "__main__":
    unittest.main()
