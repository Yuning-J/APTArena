"""Defender groups of SPEC.md sections 5-6 built on response-loss matrices.

For one instance, catalog and rationality, the response-loss matrix C[k, j] is the defender's
expected loss under policy j when the attacker plays its response to policy k. Its diagonal is
the anticipating defender's objective, row k = status quo is the frozen-input objective, and
row k is what one retraining step from policy k minimises.

Stacked matrices put the instance on axis -5: [..., instance, catalog, rationality, k, j].
"""

from dataclasses import dataclass
import math

import numpy as np

from signal_feedback.attacker_response import PlanTable, attacker_response, expected_defender_loss
from signal_feedback.instances import STATUS_QUO_POLICY

POLICY_GRID = np.linspace(0.0, 1.0, 11)
STATUS_QUO_INDEX = int(np.argmin(np.abs(POLICY_GRID - STATUS_QUO_POLICY)))
RATIONALITY_LEVELS = (0.0, 1.0, 4.0, 16.0, math.inf)
CATALOGS = ("endogenous", "exogenous")
MAX_RETRAINING_STEPS = 20
TIE_RELATIVE_TOLERANCE = 1e-9


def endogenous_plan_table(pair_losses, plan_costs):
    """Plan table of the endogenous catalog, where each plan meets the calendar it triggers itself."""
    own_calendar_losses = np.diagonal(pair_losses).copy()
    return PlanTable(own_calendar_losses - plan_costs, own_calendar_losses)


def catalog_plan_tables(pair_losses_by_policy, plan_costs, rationality, value_unit):
    """Endogenous and exogenous plan tables for every policy at one rationality.

    ``pair_losses_by_policy[j]`` is the [development plan, calendar plan] loss matrix under
    policy j. The endogenous table pairs each plan with its own calendar; the exogenous table
    averages each plan's loss over calendars drawn from the endogenous status-quo response. The
    calendar-plan probabilities the exogenous tables use are returned for correctness check 3.
    """
    endogenous_tables = []
    for pair_losses in pair_losses_by_policy:
        endogenous_tables.append(endogenous_plan_table(pair_losses, plan_costs))
    calendar_probabilities = attacker_response(endogenous_tables[STATUS_QUO_INDEX], rationality, value_unit)

    exogenous_tables = []
    for pair_losses in pair_losses_by_policy:
        expected_losses = pair_losses @ calendar_probabilities
        exogenous_tables.append(PlanTable(expected_losses - plan_costs, expected_losses))
    return {
        "endogenous": endogenous_tables,
        "exogenous": exogenous_tables,
        "exogenous_calendar_plan_probabilities": calendar_probabilities,
    }


def response_loss_matrix(plan_tables, rationality, value_unit):
    """C[k, j] = expected loss under policy j against the response to policy k."""
    responses = []
    for plan_table in plan_tables:
        responses.append(attacker_response(plan_table, rationality, value_unit))
    policy_count = len(plan_tables)
    losses = np.empty((policy_count, policy_count))
    for response_index in range(policy_count):
        for policy_index in range(policy_count):
            losses[response_index, policy_index] = expected_defender_loss(
                responses[response_index], plan_tables[policy_index],
            )
    return losses


def instance_response_losses(pair_losses_by_policy, plan_costs, value_unit):
    """[catalog, rationality, k, j] response-loss matrices of one instance in one grid cell."""
    matrices = np.empty((len(CATALOGS), len(RATIONALITY_LEVELS), len(POLICY_GRID), len(POLICY_GRID)))
    for rationality_index, rationality in enumerate(RATIONALITY_LEVELS):
        tables_by_catalog = catalog_plan_tables(pair_losses_by_policy, plan_costs, rationality, value_unit)
        for catalog_index, catalog in enumerate(CATALOGS):
            matrices[catalog_index, rationality_index] = response_loss_matrix(
                tables_by_catalog[catalog], rationality, value_unit,
            )
    return matrices


def select_policy_index(mean_losses_by_policy):
    """Index of the lowest mean loss; ties go to the policy closest to θ_0, then the smaller θ.

    Losses whose difference from the lowest is within TIE_RELATIVE_TOLERANCE of the lowest's
    magnitude count as tied, so floating-point rounding between mathematically equal losses cannot
    bypass the tie rule. A lowest loss of exactly zero ties only with exact zeros. The difference is
    taken before comparing, because adding the tolerance to the lowest loss first would round the
    threshold and admit candidates just beyond it.
    """
    lowest_loss = mean_losses_by_policy.min()
    tie_width = TIE_RELATIVE_TOLERANCE * abs(lowest_loss)
    best_index = None
    for policy_index, mean_loss in enumerate(mean_losses_by_policy):
        if mean_loss - lowest_loss > tie_width:
            continue
        if best_index is None or abs(policy_index - STATUS_QUO_INDEX) < abs(best_index - STATUS_QUO_INDEX):
            best_index = policy_index
    return best_index


@dataclass(frozen=True)
class PolicyChoice:
    anticipating_index: int
    frozen_input_index: int
    retraining_path: tuple
    retraining_fixed_point_index: object
    retraining_cycles: bool


def choose_policies(mean_response_losses):
    """Anticipating, frozen-input and retraining policies from a selection-set mean C[k, j]."""
    anticipating_index = select_policy_index(np.diagonal(mean_response_losses))
    frozen_input_index = select_policy_index(mean_response_losses[STATUS_QUO_INDEX])

    retraining_path = [STATUS_QUO_INDEX]
    fixed_point_index = None
    cycles = False
    for _ in range(MAX_RETRAINING_STEPS):
        next_index = select_policy_index(mean_response_losses[retraining_path[-1]])
        if next_index == retraining_path[-1]:
            fixed_point_index = next_index
            break
        if next_index in retraining_path:
            retraining_path.append(next_index)
            cycles = True
            break
        retraining_path.append(next_index)
    return PolicyChoice(
        anticipating_index, frozen_input_index, tuple(retraining_path), fixed_point_index, cycles,
    )


def catalog_policy_choices(selection_losses):
    """{catalog: PolicyChoice} from the selection set's [instance, catalog, k, j] matrices of one cell."""
    choices_by_catalog = {}
    for catalog_index, catalog in enumerate(CATALOGS):
        choices_by_catalog[catalog] = choose_policies(selection_losses[:, catalog_index].mean(axis=0))
    return choices_by_catalog


def gap_values_by_quantity(evaluation_losses, choices_by_catalog):
    """{quantity: [instance]} Δ_endo, Δ_exo and their difference from [instance, catalog, k, j] matrices."""
    gaps_by_catalog = {}
    for catalog_index, catalog in enumerate(CATALOGS):
        gaps_by_catalog[catalog] = anticipation_gaps(evaluation_losses[:, catalog_index], choices_by_catalog[catalog])
    return {
        "endogenous_gap": gaps_by_catalog["endogenous"],
        "exogenous_gap": gaps_by_catalog["exogenous"],
        "catalog_contribution": gaps_by_catalog["endogenous"] - gaps_by_catalog["exogenous"],
    }


def anticipation_gaps(response_losses_by_instance, policy_choice):
    """[instance] Δ_j = loss_j(θ_F, R(θ_F)) − loss_j(θ*, R(θ*)) with policies fixed beforehand."""
    frozen_index = policy_choice.frozen_input_index
    anticipating_index = policy_choice.anticipating_index
    return (
        response_losses_by_instance[:, frozen_index, frozen_index]
        - response_losses_by_instance[:, anticipating_index, anticipating_index]
    )
