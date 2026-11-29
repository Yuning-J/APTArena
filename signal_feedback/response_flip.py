"""Losses and developed counts of three policies under the attacker's response to each of them.

RESPONSE_FLIP_SPEC.md section 2. The compared policies are score-first (θ = 0), the status quo
(θ_0) and evidence-first (θ = 1), all with a proportional evidence tier. Policy axes are ordered
as COMPARED_POLICIES and indexed by SCORE_FIRST, STATUS_QUO and EVIDENCE_FIRST.
"""

from dataclasses import dataclass
import math

import numpy as np

from signal_feedback.attacker_response import PlanTable, attacker_response
from signal_feedback.correctness_checks import best_response_margin, first_plan_by_schedule
from signal_feedback.experiment_axes import development_cost_multiplier
from signal_feedback.instances import HORIZON, STATUS_QUO_POLICY
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, own_calendar_losses,
)

COMPARED_POLICIES = (0.0, STATUS_QUO_POLICY, 1.0)
SCORE_FIRST = 0
STATUS_QUO = 1
EVIDENCE_FIRST = 2


@dataclass(frozen=True)
class CrossResponseOutcomes:
    """One instance at every cost level.

    losses: [cost, response policy, evaluated policy] defender loss of the evaluated policy when
        the attacker draws plans from its response to the response policy. Each plan keeps the
        listing calendar it triggers itself. The diagonal is each policy facing the response to it.
    developed_counts: [cost, response policy] expected number of vulnerabilities whose development
        completes within the horizon, under the response to the response policy.
    best_response_margin: smallest margin, in value units, by which a best response beats the
        differently scheduled plans.
    """

    losses: np.ndarray
    developed_counts: np.ndarray
    best_response_margin: float


def cross_response_outcomes(instance, capacity, adoption_share, listing_delay, rationality, cost_steps):
    """CrossResponseOutcomes of one instance; ``capacity`` is the per-period development limit, None for no limit."""
    periods_by_plan = development_period_matrix(instance, capacity)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    developed_by_plan = (periods_by_plan < HORIZON).sum(axis=1)
    first_plans = first_plan_by_schedule(periods_by_plan)
    losses_by_policy = []
    for policy in COMPARED_POLICIES:
        losses_by_policy.append(
            own_calendar_losses(instance, periods_by_plan, listing_by_plan, policy, adoption_share),
        )

    policy_count = len(COMPARED_POLICIES)
    losses = np.empty((len(cost_steps), policy_count, policy_count))
    developed_counts = np.empty((len(cost_steps), policy_count))
    smallest_margin = math.inf
    for cost_index, cost_step in enumerate(cost_steps):
        plan_costs = development_costs(instance, periods_by_plan, development_cost_multiplier(cost_step))
        for response_index, response_policy_losses in enumerate(losses_by_policy):
            table = PlanTable(response_policy_losses - plan_costs, response_policy_losses)
            smallest_margin = min(smallest_margin, best_response_margin(table, first_plans, instance.value_unit))
            response = attacker_response(table, rationality, instance.value_unit)
            developed_counts[cost_index, response_index] = np.dot(response, developed_by_plan)
            for evaluated_index, evaluated_policy_losses in enumerate(losses_by_policy):
                losses[cost_index, response_index, evaluated_index] = np.dot(response, evaluated_policy_losses)
    return CrossResponseOutcomes(losses, developed_counts, smallest_margin)


@dataclass(frozen=True)
class StackedOutcomes:
    """Outcomes of one configuration over its instances.

    cost_steps: the cost steps k along the first axis of both arrays.
    losses: [cost, instance, response policy, evaluated policy].
    developed_counts: [cost, instance, response policy].
    """

    cost_steps: tuple
    losses: np.ndarray
    developed_counts: np.ndarray

    def losses_at(self, cost_step):
        """[instance, response policy, evaluated policy] losses at one cost step."""
        return self.losses[self.cost_steps.index(cost_step)]

    def developed_counts_at(self, cost_step):
        """[instance, response policy] developed counts at one cost step."""
        return self.developed_counts[self.cost_steps.index(cost_step)]


def own_response_differences(losses):
    """D: evidence-first minus score-first loss, each facing the response to it.

    ``losses`` is [..., response policy, evaluated policy].
    """
    return losses[..., EVIDENCE_FIRST, EVIDENCE_FIRST] - losses[..., SCORE_FIRST, SCORE_FIRST]


def common_response_differences(losses, response_index):
    """Evidence-first minus score-first loss when both face the response to the policy at ``response_index``."""
    return losses[..., response_index, EVIDENCE_FIRST] - losses[..., response_index, SCORE_FIRST]


def developed_count_differences(developed_counts):
    """N_差: developed count under the response to evidence-first minus that under the response to score-first."""
    return developed_counts[..., EVIDENCE_FIRST] - developed_counts[..., SCORE_FIRST]
