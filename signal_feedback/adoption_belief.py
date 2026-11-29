"""Rule losses when the attacker's believed adoption share differs from the actual one, and why they move.

ADOPTION_BELIEF_SPEC.md sections 2 and 3. Actual adoption is complete. An attacker that believes
a share a of organisations follows rule π values plan S at

    loss_status_quo(S) + a · (loss_rule(S) − loss_status_quo(S)) − cost(S),

because a group's exposure and budget scale with its size. Losses are settled under the rule
every organisation actually follows. Share 0 gives fixed-response replay and share 1 gives
policy-specific evaluation.

Rule axes are ordered as BELIEF_RULES and indexed by SCORE_FIRST and EVIDENCE_FIRST.
"""

from dataclasses import dataclass

import numpy as np

from signal_feedback.attacker_response import PlanTable, attacker_response
from signal_feedback.experiment_axes import development_cost_multiplier
from signal_feedback.instances import HORIZON, STATUS_QUO_POLICY
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, own_calendar_losses,
    simulate_period_payoffs,
)

BELIEF_RULES = (0.0, 1.0)
SCORE_FIRST = 0
EVIDENCE_FIRST = 1
FULL_ADOPTION = 1.0

MARGINS = ("count", "composition", "conditional_loss")
COUNT = 0
COMPOSITION = 1
CONDITIONAL_LOSS = 2


@dataclass(frozen=True)
class BeliefOutcomes:
    """One instance at one cost step.

    losses: [believed share, rule] loss of the rule when the attacker believes that share has adopted it.
    margins: [rule, margin] split of the rule's loss change from believed share 0 to believed share 1,
        ordered as MARGINS.
    """

    losses: np.ndarray
    margins: np.ndarray


def losses_by_vulnerability(instance, periods_by_plan, listing_by_plan, policy):
    """[plan, vulnerability] loss each vulnerability causes over the horizon when every organisation follows ``policy``."""
    period_payoffs = simulate_period_payoffs(instance, periods_by_plan, listing_by_plan, policy, FULL_ADOPTION)
    return period_payoffs.sum(axis=1)


def believed_response(status_quo_losses, rule_losses, plan_costs, believed_share, rationality, value_unit):
    """[plan] probabilities of an attacker that believes ``believed_share`` of organisations follow the rule."""
    # Written as a mix so that shares 0 and 1 return the two loss tables to the last bit.
    believed_losses = (1.0 - believed_share) * status_quo_losses + believed_share * rule_losses
    return attacker_response(PlanTable(believed_losses - plan_costs, rule_losses), rationality, value_unit)


def selection_margins(response_before, response_after, is_developed, vulnerability_losses):
    """[margin] split of the expected-loss change when plan probabilities move from ``response_before`` to ``response_after``.

    ``is_developed`` and ``vulnerability_losses`` are [plan, vulnerability]; a vulnerability a plan
    does not develop has zero loss there. With p_i the probability that vulnerability i is
    developed, m_i its mean loss given that it is developed, N = Σ p_i and w_i = p_i / N:

        count            (N_after − N_before) · Σ_i w_i_before · m_i_before
        composition      N_after · Σ_i (w_i_after − w_i_before) · m_i_before
        conditional loss Σ_i p_i_after · (m_i_after − m_i_before)

    The three add up to the change in expected loss. Conditional means are taken from the
    ``response_before`` side, so the split depends on which response is the reference.

    A response that develops nothing has no mix: its shares are taken as zero. The whole change is
    then the conditional-loss margin when ``response_before`` develops nothing, and the count
    margin when ``response_after`` develops nothing, and the three still add up.
    """
    developed_before = response_before @ is_developed
    developed_after = response_after @ is_developed
    conditional_before = conditional_mean_losses(response_before, developed_before, vulnerability_losses)
    conditional_after = conditional_mean_losses(response_after, developed_after, vulnerability_losses)

    count_before = developed_before.sum()
    count_after = developed_after.sum()
    shares_before = development_shares(developed_before, count_before)
    shares_after = development_shares(developed_after, count_after)

    margins = np.empty(len(MARGINS))
    margins[COUNT] = (count_after - count_before) * np.dot(shares_before, conditional_before)
    margins[COMPOSITION] = count_after * np.dot(shares_after - shares_before, conditional_before)
    margins[CONDITIONAL_LOSS] = np.dot(developed_after, conditional_after - conditional_before)
    return margins


def development_shares(developed_probabilities, developed_count):
    """[vulnerability] each vulnerability's share of the expected developments; zeros when nothing is developed."""
    if developed_count == 0:
        return np.zeros_like(developed_probabilities)
    return developed_probabilities / developed_count


def conditional_mean_losses(response, developed_probabilities, vulnerability_losses):
    """[vulnerability] mean loss of each vulnerability over the plans that develop it; 0 where none can."""
    expected_losses = response @ vulnerability_losses
    return np.divide(
        expected_losses, developed_probabilities, out=np.zeros_like(expected_losses), where=developed_probabilities > 0,
    )


def belief_outcomes(instance, capacity, listing_delay, rationality, cost_step, believed_shares):
    """BeliefOutcomes of one instance; ``capacity`` is the per-period development limit, None for no limit."""
    periods_by_plan = development_period_matrix(instance, capacity)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    is_developed = (periods_by_plan < HORIZON).astype(float)
    plan_costs = development_costs(instance, periods_by_plan, development_cost_multiplier(cost_step))
    status_quo_losses = own_calendar_losses(
        instance, periods_by_plan, listing_by_plan, STATUS_QUO_POLICY, FULL_ADOPTION,
    )

    losses = np.empty((len(believed_shares), len(BELIEF_RULES)))
    margins = np.empty((len(BELIEF_RULES), len(MARGINS)))
    for rule_index, policy in enumerate(BELIEF_RULES):
        vulnerability_losses = losses_by_vulnerability(instance, periods_by_plan, listing_by_plan, policy)
        rule_losses = own_calendar_losses(instance, periods_by_plan, listing_by_plan, policy, FULL_ADOPTION)
        for share_index, believed_share in enumerate(believed_shares):
            response = believed_response(
                status_quo_losses, rule_losses, plan_costs, believed_share, rationality, instance.value_unit,
            )
            losses[share_index, rule_index] = np.dot(response, rule_losses)

        unaware_response = believed_response(
            status_quo_losses, rule_losses, plan_costs, 0.0, rationality, instance.value_unit,
        )
        aware_response = believed_response(
            status_quo_losses, rule_losses, plan_costs, FULL_ADOPTION, rationality, instance.value_unit,
        )
        margins[rule_index] = selection_margins(unaware_response, aware_response, is_developed, vulnerability_losses)
    return BeliefOutcomes(losses, margins)


def evidence_first_minus_score_first(values_by_rule):
    """Evidence-first minus score-first along the last axis, which is ordered as BELIEF_RULES."""
    return values_by_rule[..., EVIDENCE_FIRST] - values_by_rule[..., SCORE_FIRST]


def sign_changes(believed_shares, mean_differences):
    """Believed shares at which a curve of mean differences changes sign.

    Between two adjacent grid points of opposite sign the change is placed by linear
    interpolation. Where the curve is exactly zero on one or more grid points between values of
    opposite sign, that counts as one change, placed at the middle of those zero points.
    """
    crossings = []
    previous_index = None
    for index, difference in enumerate(mean_differences):
        if difference == 0:
            continue
        if previous_index is not None and mean_differences[previous_index] * difference < 0:
            if index - previous_index > 1:
                first_zero = believed_shares[previous_index + 1]
                last_zero = believed_shares[index - 1]
                crossings.append(float(0.5 * (first_zero + last_zero)))
            else:
                before = mean_differences[previous_index]
                fraction = before / (before - difference)
                span = believed_shares[index] - believed_shares[previous_index]
                crossings.append(float(believed_shares[previous_index] + fraction * span))
        previous_index = index
    return crossings
