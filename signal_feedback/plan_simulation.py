"""Event chain and patching simulation for every (development plan, listing calendar) pair.

The model is SPEC.md sections 3-4 and 6; the ex-ante tier sorts by the public score of
SCORE_QUALITY_SPEC.md section 3; the evidence tier that ranks listed vulnerabilities by score is
POLICY_BOUNDARY_SPEC.md section 3; adopters that sort by a score of their own are
EXPLOIT_PREDICTION_DESIGN.md section 2.

Rows of every matrix here are attacker plans by bitmask. The development plan decides which
vulnerabilities are exploited and from when; the calendar plan decides the listing calendar, as
the listing periods its own development schedule would trigger. The endogenous catalog pairs each
plan with itself; the exogenous catalog pairs each plan with calendars drawn from the status-quo
response. Patching depends only on the listing calendar, never on which vulnerabilities are
exploited, so one unpatched trajectory per calendar plan serves every development plan, and one
loss matrix per policy serves both catalogs.

Plan losses and costs are accumulated term by term in a fixed order, never through a
linear-algebra routine whose summation order depends on a row's position. Plans with identical
schedules therefore get bit-identical losses and costs, so the best response's "smallest bitmask
among the tied plans" rule holds exactly for them, and comparisons between different plans come
out the same on every machine.
"""

import numpy as np

from signal_feedback.attacker_response import all_plans
from signal_feedback.development_schedule import development_periods
from signal_feedback.instances import BASELINE_PATCH_RATE, HORIZON, OBSERVATION_DELAY, STATUS_QUO_POLICY


def development_period_matrix(instance, capacity_per_period):
    """[plan, vulnerability] development period w_i, or HORIZON when the plan does not develop it."""
    plans = all_plans(instance.vulnerability_count)
    periods = np.full((len(plans), instance.vulnerability_count), HORIZON, dtype=int)
    for plan_mask, plan in enumerate(plans):
        scheduled = development_periods(
            plan, instance.publication_periods, instance.opening_values, capacity_per_period, HORIZON,
        )
        for index, period in scheduled.items():
            periods[plan_mask, index] = period
    return periods


def listing_period_matrix(instance, development_periods_by_plan, listing_delay):
    """[plan, vulnerability] listing period λ_i, or HORIZON when not listed within the horizon."""
    listing_periods = development_periods_by_plan + OBSERVATION_DELAY + listing_delay
    is_listed = (development_periods_by_plan < HORIZON) & instance.has_remedy & (listing_periods < HORIZON)
    return np.where(is_listed, listing_periods, HORIZON)


def development_costs(instance, development_periods_by_plan, cost_multiplier):
    """[plan] total development cost F · Σ c_i · v_unit over the vulnerabilities each plan develops."""
    is_developed = development_periods_by_plan < HORIZON
    total_difficulties = np.zeros(len(development_periods_by_plan))
    for index, difficulty in enumerate(instance.development_difficulties):
        total_difficulties += is_developed[:, index] * difficulty
    return cost_multiplier * instance.value_unit * total_difficulties


def ex_ante_order(scores):
    """Vulnerability indices by descending score, ties by index: the ex-ante tier's patching order."""
    return np.lexsort((np.arange(len(scores)), -scores))


def spread_evidence_budget(unpatched, evidence_budget, is_listed):
    """Patch listed vulnerabilities in proportion to their unpatched instances; returns [row] the spend."""
    listed_unpatched = unpatched * is_listed
    listed_total = listed_unpatched.sum(axis=1)
    evidence_spend = np.minimum(evidence_budget, listed_total)
    patched_share = np.divide(
        evidence_spend, listed_total, out=np.zeros_like(listed_total), where=listed_total > 0,
    )
    unpatched -= listed_unpatched * patched_share[:, None]
    return evidence_spend


def fill_listed_in_order(unpatched, evidence_budget, is_listed, patch_order):
    """Patch listed vulnerabilities completely, one after another in ``patch_order``; returns [row] the spend."""
    remaining_budget = np.full(len(unpatched), evidence_budget)
    for index in patch_order:
        spend = np.minimum(remaining_budget, unpatched[:, index] * is_listed[:, index])
        unpatched[:, index] -= spend
        remaining_budget -= spend
    return evidence_budget - remaining_budget


def patch_group(unpatched, policy, budget, is_published, is_listed, patch_order, ranks_listed_by_score=False):
    """Apply one period's patching for one organisation group, updating ``unpatched`` in place.

    Baseline patching first; then the evidence tier spends ``policy * budget`` on listed
    vulnerabilities, spread in proportion to their unpatched instances or, with
    ``ranks_listed_by_score``, filling them one after another in ``patch_order``; then the ex-ante
    tier spends the rest plus the evidence tier's leftover in ``patch_order``. The ex-ante tier
    covers every published vulnerability, so its own leftover can only remain once everything
    published is patched. Returns [row] the instances the evidence tier patched.
    """
    unpatched *= np.where(is_published, 1.0 - BASELINE_PATCH_RATE, 1.0)

    evidence_budget = policy * budget
    if ranks_listed_by_score:
        evidence_spend = fill_listed_in_order(unpatched, evidence_budget, is_listed, patch_order)
    else:
        evidence_spend = spread_evidence_budget(unpatched, evidence_budget, is_listed)

    # (1 - θ)·budget plus the evidence leftover, written so an empty catalog leaves exactly
    # ``budget`` for every θ instead of a θ-dependent rounding tail.
    remaining_budget = budget - evidence_spend
    for index in patch_order:
        if not is_published[index]:
            continue
        spend = np.minimum(remaining_budget, unpatched[:, index])
        unpatched[:, index] -= spend
        remaining_budget -= spend
    return evidence_spend


def unpatched_by_period(
    instance, listing_periods_by_row, policy, adoption_share, ranks_listed_by_score=False,
    adopter_ranking_scores=None,
):
    """[row, period, vulnerability] instances both groups leave unpatched at the start of each period.

    After each period's start both groups patch: adopters with ``policy`` and, if
    ``ranks_listed_by_score``, an evidence tier that fills listed vulnerabilities in score order;
    the rest with the status-quo policy and a proportional evidence tier. Each group has its share
    of the budget and both see the same catalog. Adopters sort by ``adopter_ranking_scores`` when
    given and by the public scores otherwise; the rest always sort by the public scores.
    """
    row_count = len(listing_periods_by_row)
    public_score_order = ex_ante_order(instance.public_scores)
    adopter_order = public_score_order
    if adopter_ranking_scores is not None:
        adopter_order = ex_ante_order(adopter_ranking_scores)
    adopter_unpatched = np.tile(adoption_share * instance.exposed_counts, (row_count, 1))
    other_unpatched = np.tile((1.0 - adoption_share) * instance.exposed_counts, (row_count, 1))
    adopter_budget = adoption_share * instance.patch_budget
    other_budget = (1.0 - adoption_share) * instance.patch_budget

    unpatched = np.empty((row_count, HORIZON, instance.vulnerability_count))
    for period in range(HORIZON):
        unpatched[:, period, :] = adopter_unpatched + other_unpatched

        is_published = instance.publication_periods <= period
        is_listed = listing_periods_by_row <= period
        patch_group(
            adopter_unpatched, policy, adopter_budget, is_published, is_listed, adopter_order,
            ranks_listed_by_score,
        )
        patch_group(other_unpatched, STATUS_QUO_POLICY, other_budget, is_published, is_listed, public_score_order)
    return unpatched


def evidence_budget_shares(instance, listing_periods_by_row, policy):
    """[row, period] share of its per-period budget a group following ``policy`` spends in the evidence tier.

    A group's unpatched instances and budget both scale with its size, so the share is the same
    for a group of any size.
    """
    row_count = len(listing_periods_by_row)
    public_score_order = ex_ante_order(instance.public_scores)
    unpatched = np.tile(instance.exposed_counts, (row_count, 1))
    shares = np.empty((row_count, HORIZON))
    for period in range(HORIZON):
        is_published = instance.publication_periods <= period
        is_listed = listing_periods_by_row <= period
        evidence_spend = patch_group(
            unpatched, policy, instance.patch_budget, is_published, is_listed, public_score_order,
        )
        shares[:, period] = evidence_spend / instance.patch_budget
    return shares


def exploited_unit_payoffs(instance, development_periods_by_row):
    """[row, period, vulnerability] s_i where the row exploits vulnerability i in that period, else 0."""
    periods = np.arange(HORIZON)[np.newaxis, :, np.newaxis]
    is_exploited = development_periods_by_row[:, np.newaxis, :] <= periods
    return is_exploited * instance.unit_payoffs


def simulate_period_payoffs(
    instance, development_periods_by_row, listing_periods_by_row, policy, adoption_share,
    ranks_listed_by_score=False, adopter_ranking_scores=None,
):
    """[row, period, vulnerability] attack payoff for rows of (development periods, listing periods).

    Each period settles attack payoffs on the instances unpatched at its start, before that
    period's patching.
    """
    unpatched = unpatched_by_period(
        instance, listing_periods_by_row, policy, adoption_share, ranks_listed_by_score, adopter_ranking_scores,
    )
    return exploited_unit_payoffs(instance, development_periods_by_row) * unpatched


def own_calendar_losses(
    instance, development_periods_by_plan, listing_periods_by_plan, policy, adoption_share,
    ranks_listed_by_score=False, adopter_ranking_scores=None,
):
    """[plan] defender loss when each plan meets the listing calendar it triggers itself.

    Terms are added in the order pair_loss_matrix uses, so the values equal that matrix's
    diagonal bit for bit.
    """
    plan_count = len(development_periods_by_plan)
    payoff_weights = exploited_unit_payoffs(instance, development_periods_by_plan).reshape(plan_count, -1)
    unpatched = unpatched_by_period(
        instance, listing_periods_by_plan, policy, adoption_share, ranks_listed_by_score, adopter_ranking_scores,
    ).reshape(plan_count, -1)
    losses = np.zeros(plan_count)
    for term_index in range(payoff_weights.shape[1]):
        losses += payoff_weights[:, term_index] * unpatched[:, term_index]
    return losses


def pair_loss_matrix(instance, development_periods_by_plan, listing_periods_by_plan, policy, adoption_share):
    """[development plan, calendar plan] total attack payoff, which is also the defender's loss.

    Entry (d, c) adds, period by period and vulnerability by vulnerability, the unit payoff plan d
    exploits times the instances calendar c leaves unpatched.
    """
    plan_count = len(development_periods_by_plan)
    payoff_weights = exploited_unit_payoffs(instance, development_periods_by_plan).reshape(plan_count, -1)
    unpatched = unpatched_by_period(instance, listing_periods_by_plan, policy, adoption_share).reshape(plan_count, -1)
    pair_losses = np.zeros((plan_count, plan_count))
    for term_index in range(payoff_weights.shape[1]):
        pair_losses += np.multiply.outer(payoff_weights[:, term_index], unpatched[:, term_index])
    return pair_losses
