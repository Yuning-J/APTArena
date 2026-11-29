"""Attacker responses over plans in the synthetic signal-feedback model (SPEC.md section 7).

A plan is a set of synthetic vulnerability indices, identified by its bitmask: plan k contains
vulnerability i exactly when bit i of k is set. Plan tables and response probabilities are both
indexed by that bitmask, so two arrays of the same length always refer to the same plans in the
same order. The environment supplies each plan's attacker net value and defender loss; this
module only turns those numbers into response probabilities and expected losses.
"""

from dataclasses import dataclass
import math

import numpy as np

MAX_VULNERABILITIES = 16


@dataclass(frozen=True)
class PlanOutcome:
    attacker_net_value: float
    defender_loss: float


@dataclass(frozen=True)
class PlanTable:
    """Outcomes of every plan under one defender policy and catalog, indexed by plan bitmask."""

    attacker_values: np.ndarray
    defender_losses: np.ndarray

    def __post_init__(self):
        plan_count = len(self.attacker_values)
        if plan_count == 0 or plan_count & (plan_count - 1):
            raise ValueError("a plan table needs one entry per plan, a power of two")
        if self.attacker_values.shape != (plan_count,) or self.defender_losses.shape != (plan_count,):
            raise ValueError("attacker values and defender losses must be one-dimensional and equally long")
        if not (np.all(np.isfinite(self.attacker_values)) and np.all(np.isfinite(self.defender_losses))):
            raise ValueError("plan table contains non-finite outcomes")


def plan_members(plan_mask, vulnerability_count):
    """Ascending vulnerability indices contained in the plan with this bitmask."""
    members = []
    for index in range(vulnerability_count):
        if plan_mask >> index & 1:
            members.append(index)
    return tuple(members)


def all_plans(vulnerability_count):
    """Member tuples of every plan, position k holding the plan with bitmask k."""
    if not 0 <= vulnerability_count <= MAX_VULNERABILITIES:
        raise ValueError(f"vulnerability_count must be between 0 and {MAX_VULNERABILITIES}")
    plans = []
    for plan_mask in range(1 << vulnerability_count):
        plans.append(plan_members(plan_mask, vulnerability_count))
    return tuple(plans)


def evaluate_plans(vulnerability_count, evaluate_plan):
    """Build a plan table by calling ``evaluate_plan(member tuple) -> PlanOutcome`` once per plan."""
    plans = all_plans(vulnerability_count)
    attacker_values = np.empty(len(plans))
    defender_losses = np.empty(len(plans))
    for plan_mask, plan in enumerate(plans):
        outcome = evaluate_plan(plan)
        attacker_values[plan_mask] = outcome.attacker_net_value
        defender_losses[plan_mask] = outcome.defender_loss
    return PlanTable(attacker_values, defender_losses)


def best_response(plan_table):
    """Probability one on the highest attacker value; ties go to the smallest bitmask."""
    probabilities = np.zeros(len(plan_table.attacker_values))
    probabilities[int(np.argmax(plan_table.attacker_values))] = 1.0
    return probabilities


def quantal_response(plan_table, rationality, value_scale):
    """Logit choice over plans: P(S) proportional to exp(rationality * (v(S) - max v) / value_scale).

    ``rationality`` 0 gives the uniform distribution. ``value_scale`` must be positive and must
    not depend on the defender policy (SPEC.md uses the instance's v_unit), so that a given
    rationality means the same sharpness under every policy.
    """
    if not (math.isfinite(rationality) and rationality >= 0):
        raise ValueError("rationality must be finite and non-negative; use best_response for the limit")
    if not (math.isfinite(value_scale) and value_scale > 0):
        raise ValueError("value_scale must be finite and positive")
    values = plan_table.attacker_values
    weights = np.exp(rationality * (values - values.max()) / value_scale)
    return weights / weights.sum()


def attacker_response(plan_table, rationality, value_scale):
    """Quantal response for finite rationality, best response for ``math.inf``."""
    if rationality == math.inf:
        return best_response(plan_table)
    return quantal_response(plan_table, rationality, value_scale)


def expected_defender_loss(probabilities, plan_table):
    """Defender loss when the attacker draws plans with ``probabilities`` and outcomes follow ``plan_table``.

    Passing the probabilities computed under the status-quo policy together with the table of a
    candidate policy gives the frozen-input evaluation of SPEC.md section 5.
    """
    if len(probabilities) != len(plan_table.defender_losses):
        raise ValueError("probabilities and plan_table cover different numbers of plans")
    return float(np.dot(probabilities, plan_table.defender_losses))
