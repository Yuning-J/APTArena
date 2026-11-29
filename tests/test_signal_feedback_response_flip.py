import math
import unittest

import numpy as np

from signal_feedback.response_flip import (
    EVIDENCE_FIRST, SCORE_FIRST, STATUS_QUO, common_response_differences, cross_response_outcomes,
    developed_count_differences, own_response_differences,
)
from tests.test_signal_feedback_reference_trace import build_instance

NO_LIMIT = None
FULL_ADOPTION = 1.0
ONE_PERIOD_LISTING_DELAY = 1
UNIFORM_ATTACKER = 0.0


def high_and_low_value_instance(publication_period=0):
    """A (unit payoff 1.0) and B (0.25), 100 instances each, same publication period, both with a remedy.

    The budget is 10 per period, v_unit is 500 when both are published at period 0, and each
    development costs F · 500.
    """
    return build_instance(
        publication_periods=[publication_period, publication_period],
        exposed_counts=[100, 100],
        reach_fractions=[1.0, 0.25],
        is_automatable=[0, 0],
        development_difficulties=[1.0, 1.0],
        has_remedy=[True, True],
    )


class WorkedExampleTest(unittest.TestCase):
    """RESPONSE_FLIP_SPEC.md §2 on an example worked out by hand, at k = −6 with a best-responding attacker.

    Each development costs 2^(−1.25) · 500 = 210.224. Unpatched instances at the start of periods 0 to 7:

    - A whenever it is the only vulnerability drawing budget (score-first always; evidence-first
      when A alone is developed): 5% baseline then 10 per period, 100, 85, 70.75, ..., summing to
      419.477.
    - B under score-first: baseline only, 100 · 0.95^t, worth 0.25 · 673.159 = 168.290.
    - Both developed under evidence-first: both are listed from period 2 and share the 10 in
      proportion to their unpatched instances, so A keeps more instances than it would alone. The
      two payoffs sum to 646.780.

    Against score-first, B adds 168.290 for a cost of 210.224, so the attacker develops A only
    (net 209.253 against 167.319 for both). Against evidence-first, developing B also slows the
    patching of A, so the attacker develops both (net 226.332 against 209.253).
    """

    A_ALONE_LOSS = 419.47741226562493
    B_UNDER_SCORE_FIRST_LOSS = 168.28978435546873
    BOTH_UNDER_EVIDENCE_FIRST_LOSS = 646.780422625558

    def setUp(self):
        self.outcomes = cross_response_outcomes(
            high_and_low_value_instance(), NO_LIMIT, FULL_ADOPTION, ONE_PERIOD_LISTING_DELAY, math.inf, (-6,),
        )
        self.losses = self.outcomes.losses[0]

    def test_the_attacker_develops_both_against_evidence_first_and_one_against_score_first(self):
        developed_counts = self.outcomes.developed_counts[0]

        self.assertEqual(developed_counts[EVIDENCE_FIRST], 2.0)
        self.assertEqual(developed_counts[SCORE_FIRST], 1.0)
        self.assertEqual(developed_count_differences(developed_counts), 1.0)

    def test_each_policy_is_evaluated_on_the_plan_drawn_from_each_response(self):
        both_under_score_first_loss = self.A_ALONE_LOSS + self.B_UNDER_SCORE_FIRST_LOSS

        np.testing.assert_allclose(self.losses[SCORE_FIRST, SCORE_FIRST], self.A_ALONE_LOSS, rtol=1e-12)
        np.testing.assert_allclose(self.losses[SCORE_FIRST, EVIDENCE_FIRST], self.A_ALONE_LOSS, rtol=1e-12)
        np.testing.assert_allclose(
            self.losses[EVIDENCE_FIRST, EVIDENCE_FIRST], self.BOTH_UNDER_EVIDENCE_FIRST_LOSS, rtol=1e-12,
        )
        np.testing.assert_allclose(self.losses[EVIDENCE_FIRST, SCORE_FIRST], both_under_score_first_loss, rtol=1e-12)

    def test_the_own_response_difference_exceeds_the_difference_under_either_common_response(self):
        np.testing.assert_allclose(own_response_differences(self.losses), 227.30301035993307, rtol=1e-12)
        np.testing.assert_allclose(
            common_response_differences(self.losses, EVIDENCE_FIRST), 59.013226004464286, rtol=1e-11,
        )
        self.assertEqual(common_response_differences(self.losses, SCORE_FIRST), 0.0)

    def test_the_best_response_margin_is_the_lead_over_the_closest_different_schedule(self):
        # At k = 8 each development costs 2^2.25 · 500 = 2378.414, more than any payoff, so developing
        # nothing is best under every policy. The closest other schedule is A alone, whose payoff is
        # 419.477 under all three policies, so the lead is 2^2.25 − 419.477 / 500 value units.
        outcomes = cross_response_outcomes(
            high_and_low_value_instance(), NO_LIMIT, FULL_ADOPTION, ONE_PERIOD_LISTING_DELAY, math.inf, (8,),
        )

        np.testing.assert_allclose(outcomes.best_response_margin, 3.917873635479634, rtol=1e-12)
        np.testing.assert_array_equal(outcomes.developed_counts, [[0.0, 0.0, 0.0]])


class UniformAttackerTest(unittest.TestCase):
    """At β = 0 every plan is equally likely under every policy and at every cost."""

    def test_half_of_the_vulnerabilities_are_developed_when_there_is_no_limit(self):
        outcomes = cross_response_outcomes(
            high_and_low_value_instance(), NO_LIMIT, FULL_ADOPTION, ONE_PERIOD_LISTING_DELAY, UNIFORM_ATTACKER, (0,),
        )

        np.testing.assert_array_equal(outcomes.developed_counts, [[1.0, 1.0, 1.0]])

    def test_a_vulnerability_the_limit_pushes_past_the_horizon_is_not_counted(self):
        # Both are published in the last period. With one development per period the plan holding
        # both completes only one, so the four plans develop 0, 1, 1 and 1 vulnerabilities.
        last_period_instance = high_and_low_value_instance(publication_period=7)

        outcomes = cross_response_outcomes(
            last_period_instance, 1, FULL_ADOPTION, ONE_PERIOD_LISTING_DELAY, UNIFORM_ATTACKER, (0,),
        )

        np.testing.assert_array_equal(outcomes.developed_counts, [[0.75, 0.75, 0.75]])

    def test_losses_do_not_depend_on_the_cost_or_on_the_policy_responded_to(self):
        outcomes = cross_response_outcomes(
            high_and_low_value_instance(), NO_LIMIT, FULL_ADOPTION, ONE_PERIOD_LISTING_DELAY, UNIFORM_ATTACKER,
            (-10, 0),
        )

        np.testing.assert_array_equal(outcomes.losses[0], outcomes.losses[1])
        np.testing.assert_array_equal(outcomes.losses[0, SCORE_FIRST], outcomes.losses[0, STATUS_QUO])
        np.testing.assert_array_equal(outcomes.losses[0, EVIDENCE_FIRST], outcomes.losses[0, STATUS_QUO])


if __name__ == "__main__":
    unittest.main()
