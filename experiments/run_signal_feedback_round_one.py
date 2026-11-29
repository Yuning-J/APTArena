"""Run the preregistered round-one grid of the signal-feedback model (docs/signal_feedback/SPEC.md v4.3).

Enforces the three correctness checks of SPEC.md §7 (the reference cross-check before the grid,
β = 0 gaps and the exogenous calendar distribution during it) and stops without writing a summary
if any fails. Writes the raw response-loss matrices (``response_losses.npz``) and the decision
summary (``round_one_summary.json``) to the output directory.

    python -m experiments.run_signal_feedback_round_one --output-directory <dir> [--workers 8]
"""

import argparse
from fractions import Fraction
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from signal_feedback.attacker_response import best_response, PlanTable
from signal_feedback.correctness_checks import (
    CALENDAR_PROBABILITY_TOLERANCE, CALENDAR_RELATIVE_TOLERANCE, check_forced_status_quo_gaps,
    check_zero_rationality_gaps, distinct_calendar_losses, exogenous_calendar_deviations, run_reference_cross_check,
)
from signal_feedback.instances import DEFAULT_VULNERABILITY_COUNT, HORIZON, generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, pair_loss_matrix, simulate_period_payoffs,
)
from signal_feedback.policy_evaluation import (
    CATALOGS, POLICY_GRID, RATIONALITY_LEVELS, STATUS_QUO_INDEX, catalog_policy_choices, gap_values_by_quantity,
    instance_response_losses,
)
from signal_feedback.round_one_decision import (
    QUANTITIES, bootstrap_resample_indices, classify_round_one, has_small_denominator,
    holding_delay_capacity_levels, is_satisfied, paired_interval,
)

EVALUATION_SEEDS = tuple(range(0, 50))
SELECTION_SEEDS = tuple(range(2000, 2050))
CALIBRATION_SEEDS = tuple(range(1000, 1050))
COST_LEVELS = (1.0, 0.25, 0.05)
ADOPTION_SHARES = (0.3, 1.0)
LISTING_DELAYS = (1, 3)
CAPACITIES = (None, 1)
CALIBRATION_TARGET_SHARE = Fraction(1, 10)
CALIBRATION_GRID = tuple(2.0 ** (step / 4) for step in range(-24, 25))


def calibration_developed_counts(seed):
    """[calibration cost] number of vulnerabilities the best response develops under the setting of SPEC.md §8."""
    instance = generate_instance(seed)
    periods_by_plan = development_period_matrix(instance, None)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, 1)
    own_calendar_losses = simulate_period_payoffs(
        instance, periods_by_plan, listing_by_plan, POLICY_GRID[STATUS_QUO_INDEX], 1.0,
    ).sum(axis=(1, 2))
    developed_counts = []
    for cost_multiplier in CALIBRATION_GRID:
        costs = development_costs(instance, periods_by_plan, cost_multiplier)
        chosen_plan = int(np.argmax(best_response(PlanTable(own_calendar_losses - costs, own_calendar_losses))))
        developed_counts.append(int((periods_by_plan[chosen_plan] < HORIZON).sum()))
    return developed_counts


def calibrate_reference_cost():
    """F_0: the calibration-grid cost whose mean developed share is closest to 10%; ties go to the larger F.

    Shares are exact fractions of developed vulnerabilities over all calibration vulnerabilities, so
    equal distances are recognised as ties and the ascending scan with ``<=`` keeps the larger F.
    """
    total_counts = [0] * len(CALIBRATION_GRID)
    for seed in CALIBRATION_SEEDS:
        for cost_index, developed_count in enumerate(calibration_developed_counts(seed)):
            total_counts[cost_index] += developed_count
    vulnerability_total = len(CALIBRATION_SEEDS) * DEFAULT_VULNERABILITY_COUNT
    best_index = None
    best_distance = None
    shares_by_cost = {}
    for cost_index, cost_multiplier in enumerate(CALIBRATION_GRID):
        share = Fraction(total_counts[cost_index], vulnerability_total)
        shares_by_cost[cost_multiplier] = float(share)
        distance = abs(share - CALIBRATION_TARGET_SHARE)
        if best_distance is None or distance <= best_distance:
            best_index = cost_index
            best_distance = distance
    return CALIBRATION_GRID[best_index], shares_by_cost


def cell_task_response_losses(task):
    """([cost level, catalog, rationality, k, j], [check-3 distribution gaps], [check-3 loss gaps]) for one instance at one (α, L, K)."""
    seed, adoption_share, listing_delay, capacity, reference_cost = task
    instance = generate_instance(seed)
    periods_by_plan = development_period_matrix(instance, capacity)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    pair_losses_by_policy = []
    for policy in POLICY_GRID:
        pair_losses_by_policy.append(
            pair_loss_matrix(instance, periods_by_plan, listing_by_plan, policy, adoption_share),
        )
    losses_by_calendar = distinct_calendar_losses(instance, periods_by_plan, listing_by_plan, adoption_share)
    losses_by_cost_level = []
    distribution_gaps = []
    loss_gaps = []
    for cost_level in COST_LEVELS:
        costs = development_costs(instance, periods_by_plan, cost_level * reference_cost)
        losses_by_cost_level.append(instance_response_losses(pair_losses_by_policy, costs, instance.value_unit))
        deviations = exogenous_calendar_deviations(
            pair_losses_by_policy, costs, instance.value_unit, listing_by_plan, losses_by_calendar,
        )
        distribution_gaps.append(deviations.distribution_gap)
        loss_gaps.append(deviations.relative_loss_gap)
    return np.stack(losses_by_cost_level), distribution_gaps, loss_gaps


def compute_response_losses(reference_cost, workers):
    """([cost, α, L, K, instance, catalog, rationality, k, j], largest check-3 distribution gap, largest loss gap).

    Instances are the selection seeds followed by the evaluation seeds.
    """
    seeds = SELECTION_SEEDS + EVALUATION_SEEDS
    tasks = []
    for adoption_share in ADOPTION_SHARES:
        for listing_delay in LISTING_DELAYS:
            for capacity in CAPACITIES:
                for seed in seeds:
                    tasks.append((seed, adoption_share, listing_delay, capacity, reference_cost))
    with Pool(workers) as pool:
        task_outputs = pool.map(cell_task_response_losses, tasks, chunksize=4)
    task_losses = []
    largest_distribution_gap = 0.0
    largest_loss_gap = 0.0
    for losses, distribution_gaps, loss_gaps in task_outputs:
        task_losses.append(losses)
        largest_distribution_gap = max([largest_distribution_gap] + distribution_gaps)
        largest_loss_gap = max([largest_loss_gap] + loss_gaps)
    stacked = np.stack(task_losses).reshape(
        len(ADOPTION_SHARES), len(LISTING_DELAYS), len(CAPACITIES), len(seeds), len(COST_LEVELS),
        len(CATALOGS), len(RATIONALITY_LEVELS), len(POLICY_GRID), len(POLICY_GRID),
    )
    return np.moveaxis(stacked, 4, 0), largest_distribution_gap, largest_loss_gap


def policy_choice_summary(policy_choice):
    fixed_point = policy_choice.retraining_fixed_point_index
    retraining_path = []
    for policy_index in policy_choice.retraining_path:
        retraining_path.append(float(POLICY_GRID[policy_index]))
    return {
        "anticipating_policy": float(POLICY_GRID[policy_choice.anticipating_index]),
        "frozen_input_policy": float(POLICY_GRID[policy_choice.frozen_input_index]),
        "retraining_path": retraining_path,
        "retraining_fixed_point": None if fixed_point is None else float(POLICY_GRID[fixed_point]),
        "retraining_cycles": policy_choice.retraining_cycles,
    }


def summarise_cell(cell_losses, no_patch_losses, resample_indices):
    """Per-rationality summary of one (F, α, L, K) cell from [instance, catalog, rationality, k, j]."""
    selection_count = len(SELECTION_SEEDS)
    selection_losses = cell_losses[:selection_count]
    evaluation_losses = cell_losses[selection_count:]
    no_patch_mean_loss = float(no_patch_losses.mean())
    summaries = {}
    for rationality_index, rationality in enumerate(RATIONALITY_LEVELS):
        choices_by_catalog = catalog_policy_choices(selection_losses[:, :, rationality_index])
        values_by_quantity = gap_values_by_quantity(evaluation_losses[:, :, rationality_index], choices_by_catalog)
        policies_by_catalog = {}
        for catalog in CATALOGS:
            policies_by_catalog[catalog] = policy_choice_summary(choices_by_catalog[catalog])
        status_quo_mean_loss = float(
            evaluation_losses[:, 0, rationality_index, STATUS_QUO_INDEX, STATUS_QUO_INDEX].mean(),
        )
        is_small = has_small_denominator(status_quo_mean_loss, no_patch_mean_loss)
        quantities = {}
        for quantity in QUANTITIES:
            point, lower, upper = paired_interval(values_by_quantity[quantity], resample_indices)
            quantities[quantity] = {
                "point": point,
                "lower": lower,
                "upper": upper,
                "percent_of_status_quo": None if is_small else 100.0 * point / status_quo_mean_loss,
                "satisfied": is_satisfied(point, lower, status_quo_mean_loss, is_small),
            }
        summaries[rationality_label(rationality)] = {
            "status_quo_mean_loss": status_quo_mean_loss,
            "no_patch_mean_loss": no_patch_mean_loss,
            "small_denominator": is_small,
            "policies": policies_by_catalog,
            "quantities": quantities,
        }
    return summaries


def rationality_label(rationality):
    return "inf" if rationality == math.inf else f"{rationality:g}"


def build_summary(response_losses, reference_cost, calibration_shares, correctness_checks):
    seeds = SELECTION_SEEDS + EVALUATION_SEEDS
    no_patch_losses = np.empty(len(EVALUATION_SEEDS))
    for position, seed in enumerate(EVALUATION_SEEDS):
        instance = generate_instance(seed)
        no_patch_losses[position] = instance.vulnerability_count * instance.value_unit
    resample_indices = bootstrap_resample_indices(len(EVALUATION_SEEDS))

    cells = []
    satisfied = {}
    small_denominator_counts = {}
    for rationality in RATIONALITY_LEVELS:
        small_denominator_counts[rationality_label(rationality)] = 0
    for cost_index, cost_level in enumerate(COST_LEVELS):
        for share_index, adoption_share in enumerate(ADOPTION_SHARES):
            for delay_index, listing_delay in enumerate(LISTING_DELAYS):
                for capacity_index, capacity in enumerate(CAPACITIES):
                    cell_losses = response_losses[cost_index, share_index, delay_index, capacity_index]
                    by_rationality = summarise_cell(cell_losses, no_patch_losses, resample_indices)
                    cells.append({
                        "cost_level": cost_level,
                        "adoption_share": adoption_share,
                        "listing_delay": listing_delay,
                        "capacity": capacity,
                        "by_rationality": by_rationality,
                    })
                    for rationality in RATIONALITY_LEVELS:
                        if by_rationality[rationality_label(rationality)]["small_denominator"]:
                            small_denominator_counts[rationality_label(rationality)] += 1
                        for quantity in QUANTITIES:
                            key = (quantity, rationality, cost_level, adoption_share, listing_delay, capacity)
                            satisfied[key] = by_rationality[rationality_label(rationality)]["quantities"][quantity][
                                "satisfied"
                            ]

    holds = {}
    holding_levels = {}
    for quantity in QUANTITIES:
        for rationality in RATIONALITY_LEVELS:
            satisfied_in_quantity = {}
            for cost_level in COST_LEVELS:
                for adoption_share in ADOPTION_SHARES:
                    for listing_delay in LISTING_DELAYS:
                        for capacity in CAPACITIES:
                            satisfied_in_quantity[(cost_level, adoption_share, listing_delay, capacity)] = satisfied[
                                (quantity, rationality, cost_level, adoption_share, listing_delay, capacity)
                            ]
            levels = holding_delay_capacity_levels(
                satisfied_in_quantity, COST_LEVELS, ADOPTION_SHARES, LISTING_DELAYS, CAPACITIES,
            )
            holds[(quantity, rationality)] = bool(levels)
            holding_levels[f"{quantity}@{rationality_label(rationality)}"] = levels

    calibration_table = []
    for cost_multiplier, share in calibration_shares.items():
        calibration_table.append({"cost_multiplier": cost_multiplier, "developed_share": share})
    return {
        "specification_tag": "freeze/signal-feedback-spec-v4.3",
        "correctness_checks": correctness_checks,
        "reference_cost": reference_cost,
        "calibration": calibration_table,
        "seeds": {"evaluation": list(EVALUATION_SEEDS), "selection": list(SELECTION_SEEDS),
                  "calibration": list(CALIBRATION_SEEDS)},
        "instance_count": len(seeds),
        "small_denominator_cell_counts": small_denominator_counts,
        "holding_delay_capacity_levels": holding_levels,
        "outcome": classify_round_one(holds),
        "cells": cells,
    }


def run_experiment(output_directory, workers):
    output_directory.mkdir(parents=True, exist_ok=False)

    rows_compared, reference_mismatches = run_reference_cross_check()
    if reference_mismatches:
        raise AssertionError("check 2 fails: " + "; ".join(reference_mismatches[:5]))

    reference_cost, calibration_shares = calibrate_reference_cost()
    response_losses, largest_distribution_gap, largest_loss_gap = compute_response_losses(
        reference_cost, workers,
    )
    check_zero_rationality_gaps(response_losses)
    forced_cases_checked = check_forced_status_quo_gaps(response_losses, len(SELECTION_SEEDS))
    if largest_distribution_gap > CALENDAR_PROBABILITY_TOLERANCE:
        raise AssertionError(f"check 3 fails: calendar distributions differ by {largest_distribution_gap:.3g}")
    if largest_loss_gap > CALENDAR_RELATIVE_TOLERANCE:
        raise AssertionError(f"check 3 fails: rebuilt exogenous losses differ by {largest_loss_gap:.3g}")
    np.savez_compressed(output_directory / "response_losses.npz", response_losses=response_losses)

    correctness_checks = {
        "zero_rationality_gaps_exactly_zero": True,
        "forced_status_quo_cases_with_zero_gaps": forced_cases_checked,
        "reference_rows_compared": rows_compared,
        "reference_mismatches": 0,
        "largest_calendar_probability_gap": largest_distribution_gap,
        "largest_rebuilt_exogenous_loss_relative_gap": largest_loss_gap,
    }
    summary = build_summary(response_losses, reference_cost, calibration_shares, correctness_checks)
    summary_path = output_directory / "round_one_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"F_0 = {reference_cost:.6g}; outcome {summary['outcome']}; written to {output_directory}")



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    run_experiment(arguments.output_directory, arguments.workers)


if __name__ == "__main__":
    main()
