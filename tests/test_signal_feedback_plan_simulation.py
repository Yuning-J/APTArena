import unittest

import numpy as np

from signal_feedback.attacker_response import best_response
from signal_feedback.correctness_checks import run_reference_cross_check
from signal_feedback.instances import HORIZON, STATUS_QUO_POLICY, Instance, generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, evidence_budget_shares, listing_period_matrix, own_calendar_losses,
    pair_loss_matrix, simulate_period_payoffs,
)
from signal_feedback.policy_evaluation import endogenous_plan_table


class ReferenceCrossCheckTest(unittest.TestCase):
    """SPEC.md §7 check 2: the vectorised simulation matches the independent reference period by period."""

    def test_every_compared_row_matches_the_reference_on_six_vulnerability_instances(self):
        rows_compared, mismatches = run_reference_cross_check()

        self.assertGreater(rows_compared, 0)
        self.assertEqual(mismatches, [])


class EmptyCatalogTest(unittest.TestCase):
    def test_policies_patch_identically_to_the_last_bit_when_nothing_is_listed(self):
        instance = generate_instance(4)
        periods_by_plan = development_period_matrix(instance, None)
        never_listed = np.full_like(periods_by_plan, HORIZON)

        payoffs_by_policy = []
        for policy in (0.1, 0.3, 0.7, 0.9):
            payoffs_by_policy.append(simulate_period_payoffs(instance, periods_by_plan, never_listed, policy, 1.0))

        for payoffs in payoffs_by_policy[1:]:
            np.testing.assert_array_equal(payoffs, payoffs_by_policy[0])


class AdoptionShareScalingTest(unittest.TestCase):
    """A group's exposure and budget scale with its size, so it patches as the whole population would, in proportion.

    With a share a of organisations following a rule and the rest the status quo, every plan's loss
    is therefore a times its loss under full adoption plus (1 - a) times its loss under the status quo.
    """

    def test_partial_adoption_losses_mix_the_full_adoption_and_status_quo_losses_by_the_adoption_share(self):
        instance = generate_instance(12, score_noise_scale=1.48325)
        reversed_public_scores = -instance.public_scores
        rules = (
            ("score-first", 0.0, False, None),
            ("evidence-first, proportional tier", 1.0, False, None),
            ("evidence-first, score-ranked tier", 1.0, True, None),
            ("single queue in the adopters' own order", 0.0, False, reversed_public_scores),
        )

        for capacity in (None, 1):
            periods_by_plan = development_period_matrix(instance, capacity)
            listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)
            status_quo_losses = own_calendar_losses(instance, periods_by_plan, listing_by_plan, STATUS_QUO_POLICY, 1.0)
            for label, policy, ranks_listed_by_score, adopter_ranking_scores in rules:
                full_adoption_losses = own_calendar_losses(
                    instance, periods_by_plan, listing_by_plan, policy, 1.0, ranks_listed_by_score,
                    adopter_ranking_scores,
                )
                for adoption_share in (0.0, 0.3, 1.0):
                    with self.subTest(capacity=capacity, rule=label, adoption_share=adoption_share):
                        losses = own_calendar_losses(
                            instance, periods_by_plan, listing_by_plan, policy, adoption_share, ranks_listed_by_score,
                            adopter_ranking_scores,
                        )

                        mixed_losses = adoption_share * full_adoption_losses + (1.0 - adoption_share) * status_quo_losses
                        np.testing.assert_allclose(losses, mixed_losses, rtol=1e-10, atol=1e-9)


def two_vulnerability_instance(has_remedy=(True, True), score_noise=(0.0, 0.0), score_noise_scale=0.0):
    """Unit payoffs 1.0 and 0.25, 100 instances each, both published at period 0; budget 10 per period."""
    return Instance(
        publication_periods=np.array([0, 0]),
        exposed_counts=np.array([100.0, 100.0]),
        reach_fractions=np.array([1.0, 0.25]),
        is_automatable=np.array([0.0, 0.0]),
        development_difficulties=np.array([1.0, 1.0]),
        has_remedy=np.array(has_remedy),
        score_noise=np.array(score_noise),
        score_noise_scale=score_noise_scale,
    )


class PublicScoreTest(unittest.TestCase):
    """SCORE_QUALITY_SPEC.md §7 item 7: a public score that reverses the priority of two vulnerabilities.

    Both vulnerabilities are exploited from period 0 and nothing is ever listed, so each group
    spends its whole budget of 5 in the ex-ante tier after the 5% baseline patching. Each group
    starts with 50 instances of each vulnerability.
    """

    def setUp(self):
        self.exploited_from_the_start = np.array([[0, 0]])
        self.never_listed = np.array([[HORIZON, HORIZON]])

    def test_both_groups_patch_the_higher_public_score_first_while_losses_keep_the_true_weights(self):
        instance = two_vulnerability_instance(score_noise=(0.0, np.log(8.0)), score_noise_scale=1.0)

        payoffs = simulate_period_payoffs(instance, self.exploited_from_the_start, self.never_listed, 0.0, 0.5)

        np.testing.assert_allclose(instance.public_scores, [1.0, 2.0])
        np.testing.assert_allclose(payoffs[0, 0], [100.0, 25.0])
        np.testing.assert_allclose(payoffs[0, 1], [95.0, 0.25 * 85.0])
        np.testing.assert_allclose(payoffs[0, 2], [90.25, 0.25 * 70.75])

    def test_exact_scores_patch_the_higher_true_weight_first(self):
        instance = two_vulnerability_instance()

        payoffs = simulate_period_payoffs(instance, self.exploited_from_the_start, self.never_listed, 0.0, 0.5)

        np.testing.assert_allclose(payoffs[0, 1], [85.0, 0.25 * 95.0])

    def test_adopters_with_their_own_ranking_patch_by_it_while_the_rest_keep_the_public_score(self):
        # Adopters rank the low-weight vulnerability first; the rest rank by the exact public score.
        # After period 0 the adopters hold 47.5 and 42.5 instances and the rest hold 42.5 and 47.5.
        instance = two_vulnerability_instance()

        payoffs = simulate_period_payoffs(
            instance, self.exploited_from_the_start, self.never_listed, 0.0, 0.5,
            adopter_ranking_scores=np.array([0.1, 0.9]),
        )

        np.testing.assert_allclose(payoffs[0, 0], [100.0, 25.0])
        np.testing.assert_allclose(payoffs[0, 1], [90.0, 0.25 * 90.0])

    def test_a_zero_noise_scale_gives_public_scores_equal_to_the_unit_payoffs(self):
        instance = generate_instance(12, score_noise_scale=0.0)

        np.testing.assert_array_equal(instance.public_scores, instance.unit_payoffs)

    def test_noise_scales_of_one_seed_share_the_noise_and_every_other_attribute(self):
        exact_instance = generate_instance(12)
        noisy_instance = generate_instance(12, score_noise_scale=1.48325)

        np.testing.assert_array_equal(noisy_instance.score_noise, exact_instance.score_noise)
        np.testing.assert_array_equal(noisy_instance.unit_payoffs, exact_instance.unit_payoffs)
        np.testing.assert_array_equal(noisy_instance.exposed_counts, exact_instance.exposed_counts)
        np.testing.assert_array_equal(noisy_instance.development_difficulties, exact_instance.development_difficulties)
        self.assertFalse(np.array_equal(noisy_instance.public_scores, exact_instance.public_scores))


class InstanceGenerationSharesTest(unittest.TestCase):
    def test_the_default_shares_reproduce_the_default_instance(self):
        default_instance = generate_instance(12)

        explicit_instance = generate_instance(12, internet_facing_share=0.3, remedy_share=0.8)

        np.testing.assert_array_equal(explicit_instance.reach_fractions, default_instance.reach_fractions)
        np.testing.assert_array_equal(explicit_instance.has_remedy, default_instance.has_remedy)

    def test_a_remedy_share_of_one_gives_every_vulnerability_a_remedy_and_changes_nothing_else(self):
        default_instance = generate_instance(12)

        instance = generate_instance(12, remedy_share=1.0)

        self.assertTrue(instance.has_remedy.all())
        np.testing.assert_array_equal(instance.reach_fractions, default_instance.reach_fractions)
        np.testing.assert_array_equal(instance.exposed_counts, default_instance.exposed_counts)

    def test_an_internet_facing_share_of_one_gives_every_vulnerability_full_reach(self):
        instance = generate_instance(12, internet_facing_share=1.0)

        np.testing.assert_array_equal(instance.reach_fractions, np.ones(instance.vulnerability_count))


def late_publication_instance():
    """Five vulnerabilities published at period 5: with one development per period only three fit."""
    return Instance(
        publication_periods=np.array([5, 5, 5, 5, 5]),
        exposed_counts=np.array([37.0, 91.0, 58.0, 73.0, 24.0]),
        reach_fractions=np.array([1.0, 0.25, 1.0, 0.25, 1.0]),
        is_automatable=np.array([0.0, 1.0, 1.0, 0.0, 0.0]),
        development_difficulties=np.array([0.73, 1.19, 0.57, 1.41, 0.88]),
        has_remedy=np.array([True, True, False, True, True]),
        score_noise=np.array([0.3, -1.1, 0.8, 0.1, -0.4]),
        score_noise_scale=0.527066,
    )


class EquivalentPlansTest(unittest.TestCase):
    """Plans that schedule the same developments are one plan under different bitmasks."""

    def setUp(self):
        instance = late_publication_instance()
        self.periods_by_plan = development_period_matrix(instance, 1)
        listing_by_plan = listing_period_matrix(instance, self.periods_by_plan, 1)
        self.pair_losses = pair_loss_matrix(instance, self.periods_by_plan, listing_by_plan, 0.8, 0.3)
        self.costs = development_costs(instance, self.periods_by_plan, 0.01)
        self.first_plan_by_schedule = {}
        for plan, schedule in enumerate(self.periods_by_plan):
            self.first_plan_by_schedule.setdefault(tuple(schedule.tolist()), plan)

    def test_plans_with_the_same_schedule_have_bit_identical_losses_and_costs(self):
        self.assertLess(len(self.first_plan_by_schedule), len(self.periods_by_plan))
        for plan, schedule in enumerate(self.periods_by_plan):
            first_plan = self.first_plan_by_schedule[tuple(schedule.tolist())]
            np.testing.assert_array_equal(self.pair_losses[plan], self.pair_losses[first_plan])
            np.testing.assert_array_equal(self.pair_losses[:, plan], self.pair_losses[:, first_plan])
            self.assertEqual(self.costs[plan], self.costs[first_plan])

    def test_the_best_response_is_the_smallest_bitmask_among_the_plans_sharing_its_schedule(self):
        best_plan = int(np.argmax(best_response(endogenous_plan_table(self.pair_losses, self.costs))))

        best_schedule = tuple(self.periods_by_plan[best_plan].tolist())
        plans_sharing_the_schedule = 0
        for schedule in self.periods_by_plan:
            plans_sharing_the_schedule += int(tuple(schedule.tolist()) == best_schedule)
        self.assertEqual(best_plan, self.first_plan_by_schedule[best_schedule])
        self.assertGreater(plans_sharing_the_schedule, 1)


class ScoreRankedEvidenceTierTest(unittest.TestCase):
    """POLICY_BOUNDARY_SPEC.md §3: the evidence tier that fills listed vulnerabilities in public-score order.

    Both vulnerabilities are exploited and listed from period 0, everyone adopts θ = 1 and the
    budget is 10. Baseline patching leaves 95 of each vulnerability's 100 instances.
    """

    def setUp(self):
        self.exploited_from_the_start = np.array([[0, 0]])
        self.listed_from_the_start = np.array([[0, 0]])

    def test_the_whole_evidence_budget_goes_to_the_listed_vulnerability_with_the_higher_score(self):
        instance = two_vulnerability_instance()

        payoffs = simulate_period_payoffs(
            instance, self.exploited_from_the_start, self.listed_from_the_start, 1.0, 1.0, ranks_listed_by_score=True,
        )

        np.testing.assert_allclose(payoffs[0, 1], [85.0, 0.25 * 95.0])

    def test_the_proportional_tier_splits_the_same_budget_between_both_listed_vulnerabilities(self):
        instance = two_vulnerability_instance()

        payoffs = simulate_period_payoffs(instance, self.exploited_from_the_start, self.listed_from_the_start, 1.0, 1.0)

        np.testing.assert_allclose(payoffs[0, 1], [90.0, 0.25 * 90.0])

    def test_a_reversed_public_score_moves_the_evidence_budget_to_the_other_vulnerability(self):
        instance = two_vulnerability_instance(score_noise=(0.0, np.log(8.0)), score_noise_scale=1.0)

        payoffs = simulate_period_payoffs(
            instance, self.exploited_from_the_start, self.listed_from_the_start, 1.0, 1.0, ranks_listed_by_score=True,
        )

        np.testing.assert_allclose(payoffs[0, 1], [95.0, 0.25 * 85.0])


class OwnCalendarLossesTest(unittest.TestCase):
    """POLICY_BOUNDARY_SPEC.md §8 item 7: the per-plan losses are the pair-loss matrix's diagonal, bit for bit."""

    def test_own_calendar_losses_equal_the_pair_loss_diagonal_exactly(self):
        instance = generate_instance(6, vulnerability_count=5, score_noise_scale=1.48325)
        for capacity, adoption_share, listing_delay in ((None, 1.0, 1), (1, 0.3, 1), (1, 0.3, 3), (None, 0.3, 3)):
            with self.subTest(capacity=capacity, adoption_share=adoption_share, listing_delay=listing_delay):
                periods_by_plan = development_period_matrix(instance, capacity)
                listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)

                losses = own_calendar_losses(instance, periods_by_plan, listing_by_plan, 0.4, adoption_share)

                pair_losses = pair_loss_matrix(instance, periods_by_plan, listing_by_plan, 0.4, adoption_share)
                np.testing.assert_array_equal(losses, np.diagonal(pair_losses))
                self.assertGreater(len(np.unique(listing_by_plan, axis=0)), 1)

    def test_a_larger_budget_share_lowers_the_loss_of_a_plan_that_exploits_everything(self):
        base_instance = generate_instance(6, vulnerability_count=5)
        funded_instance = generate_instance(6, vulnerability_count=5, budget_share=0.10)
        periods_by_plan = development_period_matrix(base_instance, None)
        listing_by_plan = listing_period_matrix(base_instance, periods_by_plan, 1)

        base_losses = own_calendar_losses(base_instance, periods_by_plan, listing_by_plan, 0.8, 1.0)
        funded_losses = own_calendar_losses(funded_instance, periods_by_plan, listing_by_plan, 0.8, 1.0)

        self.assertAlmostEqual(funded_instance.patch_budget, 2.0 * base_instance.patch_budget)
        self.assertLess(funded_losses[-1], base_losses[-1])


class EvidenceBudgetSharesTest(unittest.TestCase):
    def test_the_evidence_tier_spends_its_policy_share_once_a_large_vulnerability_is_listed(self):
        instance = two_vulnerability_instance()
        listed_from_period_two = np.array([[2, HORIZON]])

        shares = evidence_budget_shares(instance, listed_from_period_two, 0.5)

        np.testing.assert_allclose(shares, [[0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]])

    def test_an_evidence_tier_larger_than_the_listed_instances_spends_only_what_is_listed(self):
        instance = two_vulnerability_instance()
        listed_from_period_seven = np.array([[7, HORIZON]])

        shares = evidence_budget_shares(instance, listed_from_period_seven, 1.0)

        # Each of periods 0 to 6 patches 5% of the first vulnerability and then 10 instances in the
        # ex-ante tier: 100 → 85 → 70.75 → 57.2125 → 44.351875 → 32.13428125 → 20.5275671875 →
        # 9.501188828125. Period 7's baseline leaves 9.02612938671875, less than the budget of 10.
        np.testing.assert_allclose(shares[0, :7], 0.0)
        self.assertAlmostEqual(shares[0, 7], 0.902612938671875)


class PairLossMatrixTest(unittest.TestCase):
    def test_the_empty_plan_causes_no_loss_under_any_calendar(self):
        instance = generate_instance(5)
        periods_by_plan = development_period_matrix(instance, None)
        listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)

        pair_losses = pair_loss_matrix(instance, periods_by_plan, listing_by_plan, 0.8, 1.0)

        np.testing.assert_array_equal(pair_losses[0], 0.0)

    def test_every_pair_equals_the_sum_of_its_row_by_row_period_payoffs(self):
        instance = generate_instance(6, vulnerability_count=5, score_noise_scale=1.48325)
        periods_by_plan = development_period_matrix(instance, 1)
        listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)
        plan_count = len(periods_by_plan)

        pair_losses = pair_loss_matrix(instance, periods_by_plan, listing_by_plan, 0.4, 0.3)

        row_payoffs = simulate_period_payoffs(
            instance, np.repeat(periods_by_plan, plan_count, axis=0), np.tile(listing_by_plan, (plan_count, 1)),
            0.4, 0.3,
        )
        np.testing.assert_allclose(
            pair_losses, row_payoffs.sum(axis=(1, 2)).reshape(plan_count, plan_count), rtol=1e-12, atol=0,
        )

    def test_listing_an_exploited_vulnerability_lowers_its_loss_under_evidence_patching(self):
        instance = two_vulnerability_instance()
        periods_by_plan = development_period_matrix(instance, None)
        listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)

        pair_losses = pair_loss_matrix(instance, periods_by_plan, listing_by_plan, 1.0, 1.0)

        exploit_second = 0b10
        self.assertLess(pair_losses[exploit_second, exploit_second], pair_losses[exploit_second, 0])

    def test_vulnerabilities_without_a_remedy_are_never_listed(self):
        instance = two_vulnerability_instance(has_remedy=(False, True))
        periods_by_plan = development_period_matrix(instance, None)

        listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)

        np.testing.assert_array_equal(listing_by_plan[0b11], [HORIZON, 2])


if __name__ == "__main__":
    unittest.main()
