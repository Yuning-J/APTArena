"""Hand-computed checks of the independent reference trace and its timeliness decomposition.

Covers SPEC.md section 7, check 2, SCORE_QUALITY_SPEC.md section 7, checks 7 and 8, the
hand-computed case of POLICY_BOUNDARY_SPEC.md section 8, check 2, and the adopting group's own
ranking scores of EXPLOIT_PREDICTION_SPEC.md section 2.3. Every expected number below was worked
out by hand from SPEC.md sections 3, 4 and 7, SCORE_QUALITY_SPEC.md sections 3 and 5,
POLICY_BOUNDARY_SPEC.md section 3 and EXPLOIT_PREDICTION_SPEC.md section 2.3 (h_0 = 0.05,
B = 0.05 * sum N_i, D_obs = 1, T = 8, theta_0 = 0.8), not re-derived by the code under test.
"""

import unittest
from dataclasses import replace

import numpy as np

from signal_feedback.instances import Instance
from signal_feedback.reference_trace import ReferenceTimeliness, reference_timeliness, reference_trace


def build_instance(
    publication_periods,
    exposed_counts,
    reach_fractions,
    is_automatable,
    development_difficulties,
    has_remedy,
    score_noise=None,
    score_noise_scale=0.0,
):
    """Build an Instance from plain lists, with the dtypes generate_instance produces.

    Without score_noise the noise is zero, so the public score equals s_i.
    """
    if score_noise is None:
        score_noise = [0.0] * len(publication_periods)
    return Instance(
        publication_periods=np.array(publication_periods, dtype=int),
        exposed_counts=np.array(exposed_counts, dtype=float),
        reach_fractions=np.array(reach_fractions, dtype=float),
        is_automatable=np.array(is_automatable, dtype=float),
        development_difficulties=np.array(development_difficulties, dtype=float),
        has_remedy=np.array(has_remedy, dtype=bool),
        score_noise=np.array(score_noise, dtype=float),
        score_noise_scale=score_noise_scale,
    )


def trace_with_defaults(instance, development_plan, calendar_plan=None, **overrides):
    """Run reference_trace with theta_0, alpha = 1, F = 1, L = 1 and K unlimited unless overridden."""
    arguments = {
        "policy": 0.8,
        "adoption_share": 1.0,
        "cost_multiplier": 1.0,
        "listing_delay": 1,
        "capacity_per_period": None,
    }
    arguments.update(overrides)
    if calendar_plan is None:
        calendar_plan = development_plan
    return reference_trace(instance, development_plan, calendar_plan, **arguments)


def timeliness_with_defaults(instance, **overrides):
    """Run reference_timeliness with F = 1, alpha = 1 and K unlimited unless overridden."""
    arguments = {
        "cost_multiplier": 1.0,
        "adoption_share": 1.0,
        "capacity_per_period": None,
    }
    arguments.update(overrides)
    return reference_timeliness(instance, **arguments)


def assert_timeliness_almost_equal(test_case, timeliness, expected_timeliness):
    """Assert identical best-response bitmasks and decomposition values equal to 7 decimal places."""
    test_case.assertEqual(timeliness.short_delay_plan, expected_timeliness.short_delay_plan)
    test_case.assertEqual(timeliness.long_delay_plan, expected_timeliness.long_delay_plan)
    test_case.assertAlmostEqual(timeliness.total, expected_timeliness.total)
    test_case.assertAlmostEqual(timeliness.fixed_behaviour, expected_timeliness.fixed_behaviour)
    test_case.assertAlmostEqual(timeliness.response_shift, expected_timeliness.response_shift)


def assert_leading_period_payoffs_almost_equal(test_case, trace, expected_period_payoffs):
    """Assert the trace's payoffs of the leading periods given, equal to 7 decimal places.

    expected_period_payoffs[t][i] is the expected payoff from vulnerability i in period t.
    """
    for period, expected_payoffs in enumerate(expected_period_payoffs):
        for vulnerability, expected_payoff in enumerate(expected_payoffs):
            test_case.assertAlmostEqual(trace.period_payoffs[period][vulnerability], expected_payoff)


class ReferenceTraceSchedulingTest(unittest.TestCase):
    def setUp(self):
        # s = [1, 1, 1]; s * N = [20, 40, 40]; v_unit = (160 + 320 + 280) / 3.
        self.instance = build_instance(
            publication_periods=[0, 0, 1],
            exposed_counts=[20, 40, 40],
            reach_fractions=[1.0, 1.0, 1.0],
            is_automatable=[0, 0, 0],
            development_difficulties=[1.0, 1.0, 1.0],
            has_remedy=[True, True, True],
        )

    def test_unlimited_capacity_develops_every_vulnerability_at_publication(self):
        trace = trace_with_defaults(self.instance, (0, 1, 2))

        self.assertEqual(trace.development_periods, {0: 0, 1: 0, 2: 1})

    def test_unit_capacity_orders_same_period_by_opening_value_then_defers(self):
        trace = trace_with_defaults(self.instance, (2, 0, 1), capacity_per_period=1)

        # Period 0: vulnerability 1 (s*N = 40) before vulnerability 0 (20), which slips to 1;
        # vulnerability 2 (tau = 1) finds period 1 taken and lands in period 2.
        self.assertEqual(trace.development_periods, {1: 0, 0: 1, 2: 2})

    def test_unit_capacity_leaves_unschedulable_vulnerability_undeveloped_and_uncosted(self):
        # Both published in the last period; only the higher s*N one fits under K = 1.
        # v_unit = (1 * 20 * 1 + 1 * 40 * 1) / 2 = 30, so the cost is F * c_1 * v_unit = 2 * 0.5 * 30.
        instance = build_instance(
            publication_periods=[7, 7],
            exposed_counts=[20, 40],
            reach_fractions=[1.0, 1.0],
            is_automatable=[0, 0],
            development_difficulties=[1.0, 0.5],
            has_remedy=[True, True],
        )

        trace = trace_with_defaults(instance, (0, 1), capacity_per_period=1, cost_multiplier=2.0)

        self.assertEqual(trace.development_periods, {1: 7})
        self.assertAlmostEqual(trace.development_cost, 30.0)
        self.assertEqual(trace.period_payoffs[7], [0.0, 40.0])


class ReferenceTraceListingTest(unittest.TestCase):
    def setUp(self):
        # Vulnerability 1 has no remedy; vulnerability 2 is published late.
        self.instance = build_instance(
            publication_periods=[0, 0, 5],
            exposed_counts=[20, 20, 20],
            reach_fractions=[1.0, 1.0, 1.0],
            is_automatable=[0, 0, 0],
            development_difficulties=[1.0, 1.0, 1.0],
            has_remedy=[True, False, True],
        )

    def test_short_delay_lists_remedied_vulnerabilities_two_periods_after_development(self):
        trace = trace_with_defaults(self.instance, (0, 1, 2), listing_delay=1)

        # lambda = w + 1 + 1: vulnerability 0 at 2, vulnerability 2 at 7 < T; vulnerability 1 has m = 0.
        self.assertEqual(trace.listing_periods, {0: 2, 2: 7})

    def test_long_delay_drops_listing_that_reaches_the_horizon(self):
        trace = trace_with_defaults(self.instance, (0, 1, 2), listing_delay=3)

        # lambda = w + 1 + 3: vulnerability 0 at 4; vulnerability 2 at 9 >= T is never listed.
        self.assertEqual(trace.listing_periods, {0: 4})

    def test_listing_calendar_follows_calendar_plan_not_development_plan(self):
        trace = trace_with_defaults(self.instance, (1,), calendar_plan=(0, 2))

        self.assertEqual(trace.development_periods, {1: 0})
        self.assertEqual(trace.listing_periods, {0: 2, 2: 7})


class ReferenceTraceBudgetTest(unittest.TestCase):
    def test_evidence_tier_leftover_moves_to_ex_ante_tier(self):
        # s = [0.25, 1]; N = [10, 90]; B = 5; v_unit = (0.25*10*8 + 1*90*8) / 2 = 370.
        # theta = 1, so the ex-ante tier only ever spends evidence-tier leftover.
        # Vulnerability 0 is listed at period 2; vulnerability 1 has no remedy.
        # Period 3: evidence tier needs 3.3950625 of its 5, and the 1.6049375 leftover
        # patches vulnerability 1 (64.5061875 -> 62.90125).
        instance = build_instance(
            publication_periods=[0, 0],
            exposed_counts=[10, 90],
            reach_fractions=[0.25, 1.0],
            is_automatable=[0, 0],
            development_difficulties=[1.0, 0.5],
            has_remedy=[True, False],
        )

        trace = trace_with_defaults(instance, (0, 1), policy=1.0, cost_multiplier=0.1)

        expected_payoffs_vulnerability_0 = [2.5, 2.375, 2.25625, 0.8934375, 0.0, 0.0, 0.0, 0.0]
        expected_payoffs_vulnerability_1 = [
            90.0,
            80.5,
            71.475,
            67.90125,
            62.90125,
            54.7561875,
            47.018378125,
            39.66745921875,
        ]
        self.assertEqual(trace.listing_periods, {0: 2})
        self.assertAlmostEqual(trace.development_cost, 55.5)
        for period in range(8):
            self.assertAlmostEqual(trace.period_payoffs[period][0], expected_payoffs_vulnerability_0[period])
            self.assertAlmostEqual(trace.period_payoffs[period][1], expected_payoffs_vulnerability_1[period])


class ReferenceTracePartialAdoptionTest(unittest.TestCase):
    def test_two_groups_patch_with_their_own_policy_and_budget(self):
        # s = [2, 1]; N = [40, 60]; B = 5; alpha = 0.5, so each group holds [20, 30] and budget 2.5.
        # Adopting group theta = 0: all 2.5 to the ex-ante tier (vulnerability 0 first).
        # Status-quo group theta_0 = 0.8: 2.0 evidence tier, 0.5 ex-ante tier.
        # Only vulnerability 1 is developed (w = 0) and listed (lambda = 2).
        # Period 2: the status-quo group patches 2.0 of vulnerability 1 (25.72125 -> 23.72125),
        # the adopting group leaves it at 25.72125; period 3 pays 25.72125 + 23.72125.
        # v_unit = (2*40*8 + 1*60*8) / 2 = 560.
        instance = build_instance(
            publication_periods=[0, 0],
            exposed_counts=[40, 60],
            reach_fractions=[1.0, 1.0],
            is_automatable=[1, 0],
            development_difficulties=[1.0, 1.0],
            has_remedy=[True, True],
        )

        trace = trace_with_defaults(instance, (1,), policy=0.0, adoption_share=0.5)

        expected_payoffs_vulnerability_1 = [60.0, 57.0, 54.15, 49.4425, 44.970375]
        self.assertEqual(trace.development_periods, {1: 0})
        self.assertEqual(trace.listing_periods, {1: 2})
        self.assertAlmostEqual(trace.development_cost, 560.0)
        for period in range(5):
            self.assertEqual(trace.period_payoffs[period][0], 0.0)
            self.assertAlmostEqual(trace.period_payoffs[period][1], expected_payoffs_vulnerability_1[period])


class ReferenceTracePublicScoreTest(unittest.TestCase):
    def setUp(self):
        # s = [1, 0.25]; N = [40, 60]; B = 5; v_unit = (1*40*8 + 0.25*60*8) / 2 = 220.
        # Score noise [-1, 1] at scale 1 gives public scores [1/e, 0.25e] = [0.368, 0.680]: the
        # ex-ante tier fills vulnerability 1 first although vulnerability 0 has the higher s.
        self.instance = build_instance(
            publication_periods=[0, 0],
            exposed_counts=[40, 60],
            reach_fractions=[1.0, 0.25],
            is_automatable=[0, 0],
            development_difficulties=[1.0, 0.5],
            has_remedy=[True, False],
            score_noise=[-1.0, 1.0],
            score_noise_scale=1.0,
        )

    def test_reversed_public_score_moves_both_groups_ex_ante_patching_while_payoffs_keep_true_weights(self):
        # alpha = 0.5: each group holds [20, 30] and budget 2.5. Vulnerability 0 is listed at 2.
        # Adopting group, theta = 0: 2.5 ex ante to vulnerability 1 every period.
        #   start of periods 0..4: vulnerability 0: 20, 19, 18.05, 17.1475, 16.290125 (baseline only);
        #                          vulnerability 1: 30, 26, 22.2, 18.59, 15.1605.
        # Status-quo group, theta_0 = 0.8: catalog empty in periods 0-1, so all 2.5 goes ex ante to
        # vulnerability 1; from period 2 the evidence tier spends 2.0 on vulnerability 0 and the
        # ex-ante tier 0.5 on vulnerability 1.
        #   start of periods 0..4: vulnerability 0: 20, 19, 18.05, 15.1475, 12.390125;
        #                          vulnerability 1: 30, 26, 22.2, 20.59, 19.0605.
        # Payoffs are s_i times the two groups' sum: weight 1 on vulnerability 0, 0.25 on vulnerability 1.
        # Development cost: (1.0 + 0.5) * v_unit = 330.
        expected_payoffs_vulnerability_0 = [40.0, 38.0, 36.1, 32.295, 28.68025]
        expected_payoffs_vulnerability_1 = [15.0, 13.0, 11.1, 9.795, 8.55525]

        trace = trace_with_defaults(self.instance, (0, 1), policy=0.0, adoption_share=0.5)

        self.assertEqual(trace.listing_periods, {0: 2})
        self.assertAlmostEqual(trace.development_cost, 330.0)
        for period in range(5):
            self.assertAlmostEqual(trace.period_payoffs[period][0], expected_payoffs_vulnerability_0[period])
            self.assertAlmostEqual(trace.period_payoffs[period][1], expected_payoffs_vulnerability_1[period])

    def test_zero_noise_scale_orders_ex_ante_tier_by_true_score_despite_nonzero_noise(self):
        # Same attributes and noise at scale 0: public scores equal s = [1, 0.25].
        # theta = 0, alpha = 1: 5 ex ante to vulnerability 0 every period.
        #   start of periods 0..2: vulnerability 0: 40, 33, 26.35; vulnerability 1: 60, 57, 54.15.
        instance = build_instance(
            publication_periods=[0, 0],
            exposed_counts=[40, 60],
            reach_fractions=[1.0, 0.25],
            is_automatable=[0, 0],
            development_difficulties=[1.0, 0.5],
            has_remedy=[True, False],
            score_noise=[-1.0, 1.0],
            score_noise_scale=0.0,
        )
        expected_payoffs_vulnerability_0 = [40.0, 33.0, 26.35]
        expected_payoffs_vulnerability_1 = [15.0, 14.25, 13.5375]

        trace = trace_with_defaults(instance, (0, 1), policy=0.0)

        for period in range(3):
            self.assertAlmostEqual(trace.period_payoffs[period][0], expected_payoffs_vulnerability_0[period])
            self.assertAlmostEqual(trace.period_payoffs[period][1], expected_payoffs_vulnerability_1[period])

    def test_unit_capacity_schedules_by_true_opening_value_when_public_score_reverses_priority(self):
        trace = trace_with_defaults(self.instance, (0, 1), capacity_per_period=1)

        # s * N = [40, 15] puts vulnerability 0 first; public score * N = [14.7, 40.8] would not.
        self.assertEqual(trace.development_periods, {0: 0, 1: 1})


class ReferenceTraceScoreRankedEvidenceTierTest(unittest.TestCase):
    def setUp(self):
        # s = [2, 1, 0.5]; N = [60, 10, 30]; B = 5. All three are published and developed in period 0.
        #   vulnerability 0 "absorber": no remedy, never listed, highest public score.
        #   vulnerabilities 1 and 2: remedy, listed at 0 + 1 + L, which is period 2 under L = 1.
        # Periods 0 and 1: the catalog is empty, so under every policy each group's whole budget
        # reaches the ex-ante tier and goes to the absorber; vulnerabilities 1 and 2 get baseline only.
        # Unpatched counts at the start of periods 0..2:
        #   absorber 60, 52, 44.4;  vulnerability 1: 10, 9.5, 9.025;  vulnerability 2: 30, 28.5, 27.075.
        # Period 2's baseline leaves [42.18, 8.57375, 25.72125]: 34.295 listed instances in ratio 1 : 3.
        self.instance = build_instance(
            publication_periods=[0, 0, 0],
            exposed_counts=[60, 10, 30],
            reach_fractions=[1.0, 1.0, 0.25],
            is_automatable=[1, 0, 1],
            development_difficulties=[1.0, 1.0, 1.0],
            has_remedy=[False, True, True],
        )
        # Payoffs s_i * U_i(t) of periods 0..2, one row per period.
        self.expected_payoffs_through_period_2 = [
            [120.0, 10.0, 15.0],
            [104.0, 9.5, 14.25],
            [88.8, 9.025, 13.5375],
        ]

    def test_score_ranked_tier_patches_higher_scored_listed_vulnerability_completely_before_the_next(self):
        # theta = 1: evidence tier 5 per period, vulnerability 1 (public score 1) before vulnerability 2 (0.5).
        # Period 2: all 5 to vulnerability 1 (8.57375 -> 3.57375); vulnerability 2 stays at 25.72125.
        # Period 3: baseline leaves [40.071, 3.3950625, 24.4351875]; 3.3950625 patches vulnerability 1
        # out and the remaining 1.6049375 goes to vulnerability 2 (-> 22.83025).
        # The evidence tier leaves nothing over, so the absorber gets baseline only.
        # Payoffs carry the true weights 2, 1 and 0.5.
        expected_period_payoffs = self.expected_payoffs_through_period_2 + [
            [84.36, 3.57375, 12.860625],
            [80.142, 0.0, 11.415125],
        ]

        trace = trace_with_defaults(self.instance, (0, 1, 2), policy=1.0, ranks_listed_by_score=True)

        self.assertEqual(trace.listing_periods, {1: 2, 2: 2})
        assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)

    def test_proportional_tier_splits_the_same_budget_between_both_listed_vulnerabilities(self):
        # theta = 1 without score ranking: evidence tier 5 per period, in shares 1/4 and 3/4.
        # Period 2: 1.25 to vulnerability 1 (8.57375 -> 7.32375), 3.75 to vulnerability 2
        # (25.72125 -> 21.97125).
        # Period 3: baseline leaves [40.071, 6.9575625, 20.8726875]; 1.25 and 3.75 again
        # (-> 5.7075625 and 17.1226875).
        expected_period_payoffs = self.expected_payoffs_through_period_2 + [
            [84.36, 7.32375, 10.985625],
            [80.142, 5.7075625, 8.56134375],
        ]

        trace = trace_with_defaults(self.instance, (0, 1, 2), policy=1.0)

        assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)

    def test_reversed_public_score_sends_the_score_ranked_tier_to_the_lower_true_score_first(self):
        # Score noise [0, -1, 1] at scale 1 gives public scores [2, 1/e, 0.5e] = [2, 0.368, 1.359]:
        # the absorber still leads, and vulnerability 2 (s = 0.5) precedes vulnerability 1 (s = 1).
        # theta = 1. Period 2: all 5 to vulnerability 2 (25.72125 -> 20.72125).
        # Period 3: baseline leaves [40.071, 8.1450625, 19.6851875]; all 5 to vulnerability 2
        # (-> 14.6851875). Vulnerability 1 gets baseline only.
        # Payoffs keep the true weights: 1 on vulnerability 1, 0.5 on vulnerability 2.
        instance = replace(self.instance, score_noise=np.array([0.0, -1.0, 1.0]), score_noise_scale=1.0)
        expected_period_payoffs = self.expected_payoffs_through_period_2 + [
            [84.36, 8.57375, 10.360625],
            [80.142, 8.1450625, 7.34259375],
        ]

        trace = trace_with_defaults(instance, (0, 1, 2), policy=1.0, ranks_listed_by_score=True)

        assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)

    def test_partial_adoption_ranks_by_score_in_the_adopting_group_only(self):
        # alpha = 0.5: each group holds [30, 5, 15] and budget 2.5, and period 2's baseline leaves
        # each with [21.09, 4.286875, 12.860625].
        # Adopting group, theta = 1, score-ranked: evidence tier 2.5.
        #   Period 2: all 2.5 to vulnerability 1 (-> 1.786875).
        #   Period 3: baseline leaves [20.0355, 1.69753125, 12.21759375]; vulnerability 1 is patched
        #   out and the remaining 0.80246875 goes to vulnerability 2 (-> 11.415125).
        #   Start of periods 3 and 4: [21.09, 1.786875, 12.860625] and [20.0355, 0, 11.415125].
        # Status-quo group, theta_0 = 0.8, proportional: evidence tier 2.0 in shares 1/4 and 3/4,
        # ex-ante tier 0.5 to the absorber.
        #   Period 2: [21.09 - 0.5, 4.286875 - 0.5, 12.860625 - 1.5].
        #   Period 3: baseline leaves [19.5605, 3.59753125, 10.79259375]; the same 0.5, 0.5 and 1.5.
        #   Start of periods 3 and 4: [20.59, 3.786875, 11.360625] and [19.0605, 3.09753125, 9.29259375].
        # Sums of the two groups: [41.68, 5.57375, 24.22125] and [39.096, 3.09753125, 20.70771875].
        expected_period_payoffs = self.expected_payoffs_through_period_2 + [
            [83.36, 5.57375, 12.110625],
            [78.192, 3.09753125, 10.353859375],
        ]

        trace = trace_with_defaults(
            self.instance, (0, 1, 2), policy=1.0, adoption_share=0.5, ranks_listed_by_score=True
        )

        assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)

    def test_adopter_scores_order_the_score_ranked_tier_of_the_adopting_group_only(self):
        # Adopter scores [0.9, 0.2, 0.6] keep the absorber first and put vulnerability 2 before
        # vulnerability 1; the public scores [2, 1, 0.5] rank vulnerability 1 before vulnerability 2.
        # alpha = 0.5: each group holds [30, 5, 15] and budget 2.5, and period 2's baseline leaves
        # each with [21.09, 4.286875, 12.860625].
        # Adopting group, theta = 1, score-ranked by its own scores: evidence tier 2.5.
        #   Period 2: all 2.5 to vulnerability 2 (-> 10.360625).
        #   Period 3: baseline leaves [20.0355, 4.07253125, 9.84259375]; all 2.5 to vulnerability 2
        #   (-> 7.34259375). Vulnerability 1 gets baseline only.
        #   Start of periods 3 and 4: [21.09, 4.286875, 10.360625] and [20.0355, 4.07253125, 7.34259375].
        # Status-quo group, theta_0 = 0.8, proportional: evidence tier 2.0 in shares 1/4 and 3/4,
        # ex-ante tier 0.5 to the absorber.
        #   Period 2: [21.09 - 0.5, 4.286875 - 0.5, 12.860625 - 1.5].
        #   Period 3: baseline leaves [19.5605, 3.59753125, 10.79259375]; the same 0.5, 0.5 and 1.5.
        #   Start of periods 3 and 4: [20.59, 3.786875, 11.360625] and [19.0605, 3.09753125, 9.29259375].
        # Sums of the two groups: [41.68, 8.07375, 21.72125] and [39.096, 7.1700625, 16.6351875].
        expected_period_payoffs = self.expected_payoffs_through_period_2 + [
            [83.36, 8.07375, 10.860625],
            [78.192, 7.1700625, 8.31759375],
        ]

        trace = trace_with_defaults(
            self.instance,
            (0, 1, 2),
            policy=1.0,
            adoption_share=0.5,
            ranks_listed_by_score=True,
            adopter_ranking_scores=[0.9, 0.2, 0.6],
        )

        assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)

    def test_score_ranked_tier_spends_the_policy_share_and_leaves_the_rest_to_the_ex_ante_tier(self):
        # theta = 0.8: evidence tier 4 to vulnerability 1, ex-ante tier 1 to the absorber.
        # Period 2: [42.18 - 1, 8.57375 - 4, 25.72125] = [41.18, 4.57375, 25.72125].
        # Period 3: baseline leaves [39.121, 4.3450625, 24.4351875]; the same 1 and 4
        # (-> [38.121, 0.3450625, 24.4351875]).
        expected_period_payoffs = self.expected_payoffs_through_period_2 + [
            [82.36, 4.57375, 12.860625],
            [76.242, 0.3450625, 12.21759375],
        ]

        trace = trace_with_defaults(self.instance, (0, 1, 2), policy=0.8, ranks_listed_by_score=True)

        assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)

    def test_empty_catalog_gives_the_same_payoffs_with_and_without_score_ranking(self):
        # L = 7: 0 + 1 + 7 >= T, so nothing is listed. Under theta = 1 the whole budget is
        # evidence-tier leftover and goes ex ante to the absorber in every period
        # (44.4 -> 37.18 -> 30.321). Vulnerabilities 1 and 2 get baseline only
        # (9.025 -> 8.57375 -> 8.1450625 and 27.075 -> 25.72125 -> 24.4351875).
        expected_period_payoffs = self.expected_payoffs_through_period_2 + [
            [74.36, 8.57375, 12.860625],
            [60.642, 8.1450625, 12.21759375],
        ]

        for ranks_listed_by_score in (False, True):
            with self.subTest(ranks_listed_by_score=ranks_listed_by_score):
                trace = trace_with_defaults(
                    self.instance,
                    (0, 1, 2),
                    policy=1.0,
                    listing_delay=7,
                    ranks_listed_by_score=ranks_listed_by_score,
                )

                self.assertEqual(trace.listing_periods, {})
                assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)


class ReferenceTraceAdopterRankingScoreTest(unittest.TestCase):
    def setUp(self):
        # s = [0.25, 1]; N = [40, 60]; B = 5. Both are published and developed in period 0.
        # No score noise, so the public scores equal s and the public-score order is vulnerability 1,
        # then vulnerability 0. Vulnerability 0 has a remedy and is listed at 0 + 1 + L, which is
        # period 2 under L = 1; vulnerability 1 has none and is never listed.
        self.instance = build_instance(
            publication_periods=[0, 0],
            exposed_counts=[40, 60],
            reach_fractions=[0.25, 1.0],
            is_automatable=[0, 0],
            development_difficulties=[1.0, 1.0],
            has_remedy=[True, False],
        )
        # alpha = 1, theta = 0 and an order that puts vulnerability 0 first: 5 ex ante to
        # vulnerability 0 in every period, baseline only for vulnerability 1.
        #   start of periods 0..3: vulnerability 0: 40, 33, 26.35, 20.0325
        #                            (40 * 0.95 - 5, 33 * 0.95 - 5, 26.35 * 0.95 - 5);
        #                          vulnerability 1: 60, 57, 54.15, 51.4425.
        # Payoffs s_i * U_i(t) with the true weights 0.25 and 1, one row per period.
        # The public-score order would instead leave [40, 38, 36.1] and [60, 52, 44.4].
        self.expected_payoffs_with_vulnerability_0_patched_first = [
            [10.0, 60.0],
            [8.25, 57.0],
            [6.5875, 54.15],
            [5.008125, 51.4425],
        ]

    def test_adopters_patch_by_their_own_scores_while_the_rest_keep_the_public_score(self):
        # Adopter scores [0.9, 0.1] put vulnerability 0 first, the reverse of the public-score order.
        # alpha = 0.5: each group holds [20, 30] and budget 2.5.
        # Adopting group, theta = 0: 2.5 ex ante to vulnerability 0 every period, baseline only for
        # vulnerability 1.
        #   start of periods 0..3: vulnerability 0: 20, 16.5, 13.175, 10.01625;
        #                          vulnerability 1: 30, 28.5, 27.075, 25.72125.
        # Status-quo group, theta_0 = 0.8, public-score order: the catalog is empty in periods 0-1,
        # so all 2.5 goes ex ante to vulnerability 1; in period 2 the evidence tier spends 2.0 on
        # vulnerability 0 (17.1475 -> 15.1475) and the ex-ante tier 0.5 on vulnerability 1
        # (21.09 -> 20.59).
        #   start of periods 0..3: vulnerability 0: 20, 19, 18.05, 15.1475;
        #                          vulnerability 1: 30, 26, 22.2, 20.59.
        # Sums of the two groups: [40, 60], [35.5, 54.5], [31.225, 49.275], [25.16375, 46.31125].
        # Payoffs carry the true weights 0.25 and 1.
        expected_period_payoffs = [
            [10.0, 60.0],
            [8.875, 54.5],
            [7.80625, 49.275],
            [6.2909375, 46.31125],
        ]

        trace = trace_with_defaults(
            self.instance, (0, 1), policy=0.0, adoption_share=0.5, adopter_ranking_scores=[0.9, 0.1]
        )

        assert_leading_period_payoffs_almost_equal(self, trace, expected_period_payoffs)

    def test_full_adoption_with_reversed_adopter_scores_patches_the_lower_public_score_first(self):
        adopter_ranking_scores = [0.9, 0.1]

        trace = trace_with_defaults(
            self.instance, (0, 1), policy=0.0, adopter_ranking_scores=adopter_ranking_scores
        )

        assert_leading_period_payoffs_almost_equal(
            self, trace, self.expected_payoffs_with_vulnerability_0_patched_first
        )

    def test_tied_adopter_scores_patch_the_smaller_index_first(self):
        # Vulnerability 0 has the lower public score and the lower s, so only the index puts it first.
        adopter_ranking_scores = [0.5, 0.5]

        trace = trace_with_defaults(
            self.instance, (0, 1), policy=0.0, adopter_ranking_scores=adopter_ranking_scores
        )

        assert_leading_period_payoffs_almost_equal(
            self, trace, self.expected_payoffs_with_vulnerability_0_patched_first
        )

    def test_adopter_scores_equal_to_the_public_scores_give_the_same_trace_as_none(self):
        # Score noise [1, -1] at scale 1 gives public scores [0.25e, 1/e] = [0.680, 0.368], whose
        # order differs from the order of s. theta = 0.8 and alpha = 0.5 keep both tiers of the
        # adopting group in use.
        instance = replace(self.instance, score_noise=np.array([1.0, -1.0]), score_noise_scale=1.0)

        for ranks_listed_by_score in (False, True):
            with self.subTest(ranks_listed_by_score=ranks_listed_by_score):
                trace_without_adopter_scores = trace_with_defaults(
                    instance, (0, 1), adoption_share=0.5, ranks_listed_by_score=ranks_listed_by_score
                )
                trace_with_public_scores = trace_with_defaults(
                    instance,
                    (0, 1),
                    adoption_share=0.5,
                    ranks_listed_by_score=ranks_listed_by_score,
                    adopter_ranking_scores=instance.public_scores,
                )

                self.assertEqual(trace_with_public_scores, trace_without_adopter_scores)


class ReferenceTimelinessTrueScoreTest(unittest.TestCase):
    def setUp(self):
        # All published in period 4, so only periods 4..7 pay. B = 5; theta_0 = 0.8 splits it into
        # 4 for the evidence tier and 1 for the ex-ante tier. No score noise.
        # v_unit = (1*60*4 + 0.25*20*4 + 0.5*20*4) / 3 = 100.
        #   vulnerability 0 "absorber": s = 1,    N = 60, no remedy, cost 300.
        #   vulnerability 1 "staple":   s = 0.25, N = 20, remedy,    cost 5.
        #   vulnerability 2 "marginal": s = 0.5,  N = 20, remedy,    cost 36.85.
        # The absorber heads the ex-ante order and keeps at least 5 unpatched through period 6
        # (60, 52, 44.4), so it takes the whole ex-ante tier. It is never listed and pays at most
        # 1*60*4 = 240 < 300, so every plan containing it loses to the same plan without it.
        # A developed staple or marginal is listed at 4 + 1 + L: period 6 under L = 1, never under
        # L = 3 (8 >= T). Unpatched counts of either at the start of periods 4..7:
        #   not listed:                20, 19, 18.05, 17.1475  (baseline only),      sum 74.1975
        #   listed alone at 6:         20, 19, 18.05, 13.1475  (evidence tier 4),    sum 70.1975
        #   both listed at 6:          20, 19, 18.05, 15.1475  (evidence tier 2),    sum 72.1975
        #
        #   plan (bitmask)             loss L=1    net L=1      loss L=3    net L=3
        #   {} (0b000)                  0           0            0           0
        #   {staple} (0b010)           17.549375   12.549375    18.549375   13.549375
        #   {marginal} (0b100)         35.09875    -1.75125     37.09875     0.24875
        #   {staple, marginal} (0b110) 54.148125   12.298125    55.648125   13.798125
        #
        # Best response: {staple} under L = 1, {staple, marginal} under L = 3.
        self.instance = build_instance(
            publication_periods=[4, 4, 4],
            exposed_counts=[60, 20, 20],
            reach_fractions=[1.0, 0.25, 0.25],
            is_automatable=[0, 0, 1],
            development_difficulties=[3.0, 0.05, 0.3685],
            has_remedy=[False, True, True],
        )
        # V_total = 55.648125 - 17.549375; V_fixed = 18.549375 - 17.549375.
        self.expected_timeliness = ReferenceTimeliness(
            total=38.09875,
            fixed_behaviour=1.0,
            response_shift=37.09875,
            short_delay_plan=0b010,
            long_delay_plan=0b110,
        )

    def test_vulnerability_developed_only_under_long_delay_gives_positive_response_shift(self):
        timeliness = timeliness_with_defaults(self.instance)

        assert_timeliness_almost_equal(self, timeliness, self.expected_timeliness)

    def test_partial_adoption_at_status_quo_policy_gives_the_full_adoption_decomposition(self):
        # Both groups follow theta_0 and hold the same share of every count and of the budget, so
        # each group's trajectory is the full-adoption one scaled by its share.
        timeliness = timeliness_with_defaults(self.instance, adoption_share=0.3)

        assert_timeliness_almost_equal(self, timeliness, self.expected_timeliness)

    def test_prohibitive_development_cost_gives_empty_plans_and_zero_timeliness(self):
        # F = 10: costs 3000, 50 and 368.5 exceed the most each vulnerability can pay (240, 20, 40).
        timeliness = timeliness_with_defaults(self.instance, cost_multiplier=10.0)

        expected_timeliness = ReferenceTimeliness(
            total=0.0,
            fixed_behaviour=0.0,
            response_shift=0.0,
            short_delay_plan=0b000,
            long_delay_plan=0b000,
        )
        assert_timeliness_almost_equal(self, timeliness, expected_timeliness)


class ReferenceTimelinessPublicScoreTest(unittest.TestCase):
    def setUp(self):
        # Both published in period 4, so only periods 4..7 pay. B = 5 (evidence tier 4, ex-ante tier 1).
        # v_unit = (0.25*60*4 + 1*40*4) / 2 = 110.
        #   vulnerability 0 "decoy":  s = 0.25, N = 60, no remedy, cost 0.445 * 110 = 48.95.
        #   vulnerability 1 "target": s = 1,    N = 40, remedy,    cost 0.5 * 110 = 55.
        # Score noise [1, -1] at scale 1 gives public scores [0.25e, 1/e] = [0.680, 0.368]: the
        # ex-ante tier fills the decoy first. Only a developed target is ever listed, at 4 + 1 + L:
        # period 6 under L = 1, never under L = 3 (8 >= T).
        # Unpatched counts at the start of periods 4..7:
        #   catalog empty:      decoy 60, 52, 44.4, 37.18 (5 ex ante per period),         sum 193.58
        #                       target 40, 38, 36.1, 34.295 (baseline only),              sum 148.395
        #   target listed at 6: decoy 60, 52, 44.4, 41.18 (1 ex ante in period 6),        sum 197.58
        #                       target 40, 38, 36.1, 30.295 (evidence tier 4 in period 6), sum 144.395
        #
        # Unlimited capacity, both developed in period 4:
        #   plan (bitmask)          loss L=1   net L=1    loss L=3   net L=3
        #   {} (0b00)                 0          0          0          0
        #   {decoy} (0b01)           48.395    -0.555      48.395    -0.555
        #   {target} (0b10)         144.395    89.395     148.395    93.395
        #   {decoy, target} (0b11)  193.79     89.84      196.79     92.84
        self.instance = build_instance(
            publication_periods=[4, 4],
            exposed_counts=[60, 40],
            reach_fractions=[0.25, 1.0],
            is_automatable=[0, 0],
            development_difficulties=[0.445, 0.5],
            has_remedy=[False, True],
            score_noise=[1.0, -1.0],
            score_noise_scale=1.0,
        )

    def test_decoy_developed_only_under_short_delay_gives_negative_response_shift(self):
        timeliness = timeliness_with_defaults(self.instance)

        # Best response: {decoy, target} under L = 1, {target} under L = 3.
        # V_total = 148.395 - 193.79; V_fixed = 196.79 - 193.79.
        expected_timeliness = ReferenceTimeliness(
            total=-45.395,
            fixed_behaviour=3.0,
            response_shift=-48.395,
            short_delay_plan=0b11,
            long_delay_plan=0b10,
        )
        assert_timeliness_almost_equal(self, timeliness, expected_timeliness)

    def test_unit_capacity_keeps_the_target_alone_under_both_delays_and_zeroes_the_response_shift(self):
        # K = 1 develops the target (s * N = 40) in period 4 and pushes the decoy (15) to period 5,
        # so {decoy, target} loses the decoy's period-4 payoff of 15:
        #   L = 1: loss 178.79, net 74.84 < 89.395;  L = 3: loss 181.79, net 77.84 < 93.395.
        timeliness = timeliness_with_defaults(self.instance, capacity_per_period=1)

        # V_total = V_fixed = 148.395 - 144.395.
        expected_timeliness = ReferenceTimeliness(
            total=4.0,
            fixed_behaviour=4.0,
            response_shift=0.0,
            short_delay_plan=0b10,
            long_delay_plan=0b10,
        )
        assert_timeliness_almost_equal(self, timeliness, expected_timeliness)


class ReferenceTimelinessTieTest(unittest.TestCase):
    def test_plans_with_equal_net_value_resolve_to_the_smallest_bitmask(self):
        # Both published in the last period, K = 1; v_unit = (1*20*1 + 1*40*1) / 2 = 30.
        # {0} (0b01): payoff 20, cost 30, net -10.  {1} (0b10): payoff 40, cost 15, net 25.
        # {0, 1} (0b11): only vulnerability 1 (higher s * N) gets the slot, so it equals {1}: net 25.
        # Nothing is listed under either delay (7 + 1 + L >= T).
        instance = build_instance(
            publication_periods=[7, 7],
            exposed_counts=[20, 40],
            reach_fractions=[1.0, 1.0],
            is_automatable=[0, 0],
            development_difficulties=[1.0, 0.5],
            has_remedy=[True, True],
        )

        timeliness = timeliness_with_defaults(instance, capacity_per_period=1)

        expected_timeliness = ReferenceTimeliness(
            total=0.0,
            fixed_behaviour=0.0,
            response_shift=0.0,
            short_delay_plan=0b10,
            long_delay_plan=0b10,
        )
        assert_timeliness_almost_equal(self, timeliness, expected_timeliness)


if __name__ == "__main__":
    unittest.main()
