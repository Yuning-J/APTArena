"""Run the preregistered score-quality grid (docs/signal_feedback/SCORE_QUALITY_SPEC.md v5).

Enforces the correctness checks of section 7 before and after the grid and stops without writing
a summary if any fails. Writes the raw matrices (``score_quality_matrices.npz``) and the decision
summary (``score_quality_summary.json``) to the output directory.

    python -m experiments.run_signal_feedback_score_quality --output-directory <dir> \\
        --round-one-matrices <sealed v4.3 response_losses.npz> [--workers 8]
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path
import unittest

import numpy as np

from signal_feedback.attacker_response import attacker_response
from signal_feedback.correctness_checks import (
    BEST_RESPONSE_MARGIN_FLOOR, CALENDAR_PROBABILITY_TOLERANCE, CALENDAR_RELATIVE_TOLERANCE,
    check_forced_status_quo_gaps, check_shared_score_noise, check_unresponsive_timeliness,
    check_zero_rationality_gaps, distinct_calendar_losses, exogenous_calendar_deviations, first_plan_by_schedule,
    reproduction_mismatches, run_reference_cross_check, run_reference_timeliness_check,
    smallest_best_response_margin,
)
from signal_feedback.evidence_timeliness import LONG_LISTING_DELAY, SHORT_LISTING_DELAY, status_quo_timeliness
from signal_feedback.instances import HORIZON, generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, pair_loss_matrix,
)
from signal_feedback.policy_evaluation import (
    CATALOGS, POLICY_GRID, RATIONALITY_LEVELS, STATUS_QUO_INDEX, anticipation_gaps, catalog_policy_choices,
    endogenous_plan_table, gap_values_by_quantity, instance_response_losses,
)
from signal_feedback.round_one_decision import (
    QUANTITIES, bootstrap_resample_indices, has_small_denominator, is_satisfied, paired_interval,
)
from signal_feedback.score_quality_decision import (
    BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, WINDOW_WIDTH, classify_score_quality, has_adjacent_positive_pair,
    select_cost_window,
)

SPECIFICATION_TAG = "freeze/signal-feedback-spec-v5.1"
EVALUATION_SEEDS = tuple(range(30000, 30200))
SELECTION_SEEDS = tuple(range(31000, 31200))
NOISE_SCALE_BY_QUALITY = {0.55: 6.358716, 0.70: 1.483250, 0.90: 0.527066, 1.00: 0.0}
SCORE_QUALITIES = tuple(NOISE_SCALE_BY_QUALITY)
SCORE_NOISE_SCALES = tuple(NOISE_SCALE_BY_QUALITY.values())
REFERENCE_COST = 2.0 ** 0.25
COST_LEVELS = tuple(2.0 ** (step / 2) for step in range(-4, 5))
ANCHOR_COST_INDEX = COST_LEVELS.index(1.0)
ADOPTION_SHARES = (0.3, 1.0)
LISTING_DELAYS = (SHORT_LISTING_DELAY, LONG_LISTING_DELAY)
CAPACITIES = (None, 1)
ENDOGENOUS_INDEX = CATALOGS.index("endogenous")
ZERO_RATIONALITY_INDEX = RATIONALITY_LEVELS.index(0.0)

TIMELINESS_COMPONENTS = ("total", "fixed_behaviour", "response_shift")

MAIN_QUALITY = 0.70
DIRECTION_QUALITY = 0.55
EXACT_QUALITY = 1.00
MAIN_ADOPTION_SHARE = 0.3
MAIN_RATIONALITY = 4.0
MAIN_DELAY_INDEX = LISTING_DELAYS.index(SHORT_LISTING_DELAY)
SCOPE_CONDITIONS = ((1.0, 4.0), (0.3, math.inf), (1.0, math.inf))

ROUND_ONE_SEALED_SHA256 = "e9941fc3922fd9c2f7c216185d8b6d7cb2d6a41d7dcf91cc3068160fd77f5cce"
ROUND_ONE_COST_LEVELS = (1.0, 0.25, 0.05)
ROUND_ONE_SEEDS = tuple(range(2000, 2010)) + tuple(range(0, 10))
ROUND_ONE_SEALED_POSITIONS = tuple(range(0, 10)) + tuple(range(50, 60))
ROUND_ONE_SELECTION_COUNT = 10

TEST_MODULES = (
    "tests.test_signal_feedback_attacker_response",
    "tests.test_signal_feedback_development_schedule",
    "tests.test_signal_feedback_plan_simulation",
    "tests.test_signal_feedback_policy_evaluation",
    "tests.test_signal_feedback_round_one_decision",
    "tests.test_signal_feedback_reference_trace",
    "tests.test_signal_feedback_correctness_checks",
    "tests.test_signal_feedback_evidence_timeliness",
    "tests.test_signal_feedback_score_quality_decision",
)


@dataclass(frozen=True)
class InstanceTask:
    seed: int
    noise_scale: float
    adoption_share: float
    capacity: object
    cost_multipliers: tuple


@dataclass(frozen=True)
class InstanceOutputs:
    """One instance at one (σ, α, K).

    response_losses: [listing delay, cost, catalog, rationality, k, j].
    event_shares: [listing delay, cost, rationality, 2], the expected share of developed
        vulnerabilities and the probability of developing any, under the status-quo response.
    timeliness: [cost, rationality, 3], the total, fixed-behaviour and response-shift values.
    best_response_margin: the smallest margin, in value units, by which a best response at β = ∞
        beats the differently scheduled plans, over every listing delay, cost, policy and catalog.
    """

    response_losses: np.ndarray
    event_shares: np.ndarray
    timeliness: np.ndarray
    calendar_distribution_gap: float
    rebuilt_loss_gap: float
    best_response_margin: float


@dataclass(frozen=True)
class GridOutputs:
    """Instance outputs stacked over the grid, instances in the order of the seeds given.

    response_losses: [σ, α, K, listing delay, cost, instance, catalog, rationality, k, j].
    event_shares: [σ, α, K, listing delay, cost, instance, rationality, 2].
    timeliness: [σ, α, K, cost, instance, rationality, 3].
    """

    response_losses: np.ndarray
    event_shares: np.ndarray
    timeliness: np.ndarray
    largest_calendar_distribution_gap: float
    largest_rebuilt_loss_gap: float
    smallest_best_response_margin: float


def status_quo_event_shares(status_quo_table, developed_counts, instance):
    """[rationality, 2] developed share and probability of any development under the status-quo response.

    ``developed_counts`` is the number of vulnerabilities each plan develops within the horizon.
    """
    shares = np.empty((len(RATIONALITY_LEVELS), 2))
    for rationality_index, rationality in enumerate(RATIONALITY_LEVELS):
        status_quo_response = attacker_response(status_quo_table, rationality, instance.value_unit)
        shares[rationality_index, 0] = np.dot(status_quo_response, developed_counts) / instance.vulnerability_count
        shares[rationality_index, 1] = np.dot(status_quo_response, developed_counts > 0)
    return shares


def instance_task_outputs(task):
    """InstanceOutputs for one task; also measures correctness checks 3 and 9 at every listing delay and cost."""
    instance = generate_instance(task.seed, score_noise_scale=task.noise_scale)
    periods_by_plan = development_period_matrix(instance, task.capacity)
    developed_counts = (periods_by_plan < HORIZON).sum(axis=1)
    first_plans = first_plan_by_schedule(periods_by_plan)
    best_response_margin = math.inf
    policy_count = len(POLICY_GRID)
    cost_count = len(task.cost_multipliers)
    response_losses = np.empty(
        (len(LISTING_DELAYS), cost_count, len(CATALOGS), len(RATIONALITY_LEVELS), policy_count, policy_count),
    )
    event_shares = np.empty((len(LISTING_DELAYS), cost_count, len(RATIONALITY_LEVELS), 2))
    timeliness = np.empty((cost_count, len(RATIONALITY_LEVELS), 3))
    status_quo_pair_losses_by_delay = []
    calendar_distribution_gap = 0.0
    rebuilt_loss_gap = 0.0

    for delay_index, listing_delay in enumerate(LISTING_DELAYS):
        listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
        pair_losses_by_policy = []
        for policy in POLICY_GRID:
            pair_losses_by_policy.append(
                pair_loss_matrix(instance, periods_by_plan, listing_by_plan, policy, task.adoption_share),
            )
        status_quo_pair_losses_by_delay.append(pair_losses_by_policy[STATUS_QUO_INDEX])
        losses_by_calendar = distinct_calendar_losses(instance, periods_by_plan, listing_by_plan, task.adoption_share)
        for cost_index, cost_multiplier in enumerate(task.cost_multipliers):
            costs = development_costs(instance, periods_by_plan, cost_multiplier)
            response_losses[delay_index, cost_index] = instance_response_losses(
                pair_losses_by_policy, costs, instance.value_unit,
            )
            deviations = exogenous_calendar_deviations(
                pair_losses_by_policy, costs, instance.value_unit, listing_by_plan, losses_by_calendar,
            )
            calendar_distribution_gap = max(calendar_distribution_gap, deviations.distribution_gap)
            rebuilt_loss_gap = max(rebuilt_loss_gap, deviations.relative_loss_gap)
            best_response_margin = min(
                best_response_margin,
                smallest_best_response_margin(pair_losses_by_policy, costs, instance.value_unit, first_plans),
            )
            event_shares[delay_index, cost_index] = status_quo_event_shares(
                endogenous_plan_table(pair_losses_by_policy[STATUS_QUO_INDEX], costs), developed_counts, instance,
            )

    short_delay_pair_losses, long_delay_pair_losses = status_quo_pair_losses_by_delay
    for cost_index, cost_multiplier in enumerate(task.cost_multipliers):
        costs = development_costs(instance, periods_by_plan, cost_multiplier)
        for rationality_index, rationality in enumerate(RATIONALITY_LEVELS):
            values = status_quo_timeliness(
                short_delay_pair_losses, long_delay_pair_losses, costs, rationality, instance.value_unit,
            )
            timeliness[cost_index, rationality_index] = (values.total, values.fixed_behaviour, values.response_shift)
    return InstanceOutputs(
        response_losses, event_shares, timeliness, calendar_distribution_gap, rebuilt_loss_gap, best_response_margin,
    )


def compute_grid(seeds, noise_scales, cost_multipliers, workers):
    """GridOutputs over every (σ, α, K, seed), each task covering both listing delays and every cost."""
    grid_shape = (len(noise_scales), len(ADOPTION_SHARES), len(CAPACITIES), len(seeds))
    tasks = []
    for noise_scale in noise_scales:
        for adoption_share in ADOPTION_SHARES:
            for capacity in CAPACITIES:
                for seed in seeds:
                    tasks.append(InstanceTask(seed, noise_scale, adoption_share, capacity, tuple(cost_multipliers)))

    policy_count = len(POLICY_GRID)
    cost_count = len(cost_multipliers)
    response_losses = np.empty(
        grid_shape + (len(LISTING_DELAYS), cost_count, len(CATALOGS), len(RATIONALITY_LEVELS), policy_count, policy_count),
    )
    event_shares = np.empty(grid_shape + (len(LISTING_DELAYS), cost_count, len(RATIONALITY_LEVELS), 2))
    timeliness = np.empty(grid_shape + (cost_count, len(RATIONALITY_LEVELS), 3))
    largest_distribution_gap = 0.0
    largest_loss_gap = 0.0
    smallest_margin = math.inf
    with Pool(workers) as pool:
        ordered_outputs = pool.imap(instance_task_outputs, tasks, chunksize=4)
        for task_index, outputs in zip(np.ndindex(grid_shape), ordered_outputs):
            response_losses[task_index] = outputs.response_losses
            event_shares[task_index] = outputs.event_shares
            timeliness[task_index] = outputs.timeliness
            largest_distribution_gap = max(largest_distribution_gap, outputs.calendar_distribution_gap)
            largest_loss_gap = max(largest_loss_gap, outputs.rebuilt_loss_gap)
            smallest_margin = min(smallest_margin, outputs.best_response_margin)
    return GridOutputs(
        np.moveaxis(response_losses, 3, 5), np.moveaxis(event_shares, 3, 5), np.moveaxis(timeliness, 3, 4),
        largest_distribution_gap, largest_loss_gap, smallest_margin,
    )


def run_test_suite():
    """Run the unit tests, which hold the hand-computed cases of SCORE_QUALITY_SPEC.md §7 items 7 and 8."""
    suite = unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES)
    outcome = unittest.TextTestRunner(verbosity=0).run(suite)
    if not outcome.wasSuccessful():
        raise AssertionError("the signal-feedback test suite fails")
    return outcome.testsRun


def check_round_one_reproduction(sealed_matrices_path, workers):
    """SCORE_QUALITY_SPEC.md §7 item 4: exact scores reproduce the sealed v4.3 matrices and policy choices.

    Returns the number of sealed values compared.
    """
    digest = hashlib.sha256(sealed_matrices_path.read_bytes()).hexdigest()
    if digest != ROUND_ONE_SEALED_SHA256:
        raise AssertionError(f"check 4 fails: {sealed_matrices_path} is not the sealed v4.3 matrix file")
    with np.load(sealed_matrices_path, allow_pickle=False) as archive:
        reference = round_one_reference(archive)
    return check_round_one_reference(reference, workers)


def round_one_reference(archive):
    """Extract the v4.3 values used by check 4."""
    # Sealed axes: [cost, α, L, K, instance, catalog, rationality, k, j].
    return {"losses": archive["response_losses"][:, :, :, :, list(ROUND_ONE_SEALED_POSITIONS)]}


def check_round_one_reference(reference, workers):
    sealed_losses = reference["losses"]

    round_one_costs = []
    for cost_level in ROUND_ONE_COST_LEVELS:
        round_one_costs.append(cost_level * REFERENCE_COST)
    grid_outputs = compute_grid(ROUND_ONE_SEEDS, (0.0,), round_one_costs, workers)
    # Recomputed axes after dropping σ: [α, K, L, cost, instance, catalog, rationality, k, j].
    recomputed_losses = np.transpose(grid_outputs.response_losses[0], (3, 0, 2, 1, 4, 5, 6, 7, 8))

    mismatches = reproduction_mismatches(sealed_losses, recomputed_losses, ROUND_ONE_SELECTION_COUNT)
    if mismatches:
        raise AssertionError("check 4 fails: " + "; ".join(mismatches[:5]))
    return int(sealed_losses.size)


@dataclass(frozen=True)
class CellEvaluations:
    """Selection-set choices and evaluation-set values of every (σ, α, K, L, cost, rationality) cell.

    policy_choices: {cell index: {catalog: PolicyChoice}}.
    gaps_by_quantity: {quantity: [σ, α, K, L, cost, rationality, evaluation instance]}.
    selection_endogenous_gaps: [σ, α, K, L, cost, rationality] mean Δ_endo on the selection set.
    status_quo_mean_losses: [σ, α, K, L, cost, rationality] on the evaluation set, endogenous catalog.
    """

    policy_choices: dict
    gaps_by_quantity: dict
    selection_endogenous_gaps: np.ndarray
    status_quo_mean_losses: np.ndarray


def evaluate_cells(response_losses, selection_count):
    """Choose every cell's policies on the selection instances and evaluate them on the rest."""
    grid_shape = response_losses.shape[:5]
    cell_shape = grid_shape + (len(RATIONALITY_LEVELS),)
    evaluation_count = response_losses.shape[5] - selection_count
    gaps_by_quantity = {}
    for quantity in QUANTITIES:
        gaps_by_quantity[quantity] = np.empty(cell_shape + (evaluation_count,))
    policy_choices = {}
    selection_endogenous_gaps = np.empty(cell_shape)
    status_quo_mean_losses = np.empty(cell_shape)

    for grid_index in np.ndindex(grid_shape):
        selection_losses = response_losses[grid_index][:selection_count]
        evaluation_losses = response_losses[grid_index][selection_count:]
        for rationality_index in range(len(RATIONALITY_LEVELS)):
            cell_index = grid_index + (rationality_index,)
            choices_by_catalog = catalog_policy_choices(selection_losses[:, :, rationality_index])
            values_by_quantity = gap_values_by_quantity(evaluation_losses[:, :, rationality_index], choices_by_catalog)
            for quantity in QUANTITIES:
                gaps_by_quantity[quantity][cell_index] = values_by_quantity[quantity]
            policy_choices[cell_index] = choices_by_catalog
            selection_endogenous_gaps[cell_index] = anticipation_gaps(
                selection_losses[:, ENDOGENOUS_INDEX, rationality_index], choices_by_catalog["endogenous"],
            ).mean()
            status_quo_mean_losses[cell_index] = evaluation_losses[
                :, ENDOGENOUS_INDEX, rationality_index, STATUS_QUO_INDEX, STATUS_QUO_INDEX,
            ].mean()
    return CellEvaluations(policy_choices, gaps_by_quantity, selection_endogenous_gaps, status_quo_mean_losses)


def cost_window_starts(selection_endogenous_gaps):
    """[σ, α, K, L, rationality] first cost index of each configuration's window."""
    configuration_shape = selection_endogenous_gaps.shape[:4] + (selection_endogenous_gaps.shape[5],)
    window_starts = np.empty(configuration_shape, dtype=int)
    for quality_index, share_index, capacity_index, delay_index, rationality_index in np.ndindex(configuration_shape):
        window_starts[quality_index, share_index, capacity_index, delay_index, rationality_index] = select_cost_window(
            selection_endogenous_gaps[quality_index, share_index, capacity_index, delay_index, :, rationality_index],
            ANCHOR_COST_INDEX,
        )
    return window_starts


def window_cells(window_starts, quality_index, share_index, rationality_index):
    """(K index, cost index) of both capacities' windows at the short listing delay."""
    cells = []
    for capacity_index in range(len(CAPACITIES)):
        first_cost_index = int(window_starts[quality_index, share_index, capacity_index, MAIN_DELAY_INDEX, rationality_index])
        for cost_index in range(first_cost_index, first_cost_index + WINDOW_WIDTH):
            cells.append((capacity_index, cost_index))
    return cells


def every_cost_cell():
    """(K index, cost index) of every capacity and cost level."""
    cells = []
    for capacity_index in range(len(CAPACITIES)):
        for cost_index in range(len(COST_LEVELS)):
            cells.append((capacity_index, cost_index))
    return cells


def mean_over_cells(values_by_cell, quality_index, share_index, rationality_index, cells):
    """Equal-weight mean over ``cells`` at the short listing delay.

    ``values_by_cell`` is [σ, α, K, L, cost, rationality] with any trailing axes kept, so the mean
    is per instance for instance-level values and a number for cell-level ones.
    """
    total = 0.0
    for capacity_index, cost_index in cells:
        total = total + values_by_cell[
            quality_index, share_index, capacity_index, MAIN_DELAY_INDEX, cost_index, rationality_index,
        ]
    return total / len(cells)


def rationality_label(rationality):
    return "inf" if rationality == math.inf else f"{rationality:g}"


def capacity_label(capacity_index):
    return "inf" if CAPACITIES[capacity_index] is None else str(CAPACITIES[capacity_index])


def cell_labels(cells):
    labels = []
    for capacity_index, cost_index in cells:
        labels.append({"capacity": capacity_label(capacity_index), "cost_level": COST_LEVELS[cost_index]})
    return labels


def interval_record(values_by_instance, resample_indices):
    point, lower, upper = paired_interval(values_by_instance, resample_indices)
    return {"point": point, "lower": lower, "upper": upper}


def materiality_record(values_by_instance, denominator, no_patch_mean_loss, resample_indices):
    """Interval of a mean together with the 'satisfied' flag of SCORE_QUALITY_SPEC.md §6."""
    record = interval_record(values_by_instance, resample_indices)
    is_small = has_small_denominator(denominator, no_patch_mean_loss)
    record["denominator"] = float(denominator)
    record["small_denominator"] = bool(is_small)
    record["percent_of_status_quo"] = None if is_small else 100.0 * record["point"] / float(denominator)
    record["satisfied"] = bool(is_satisfied(record["point"], record["lower"], denominator, is_small))
    return record


def window_aggregate_record(
    evaluations, quantity, quality_index, share_index, rationality_index, cells, no_patch_mean_loss, resample_indices,
):
    """Aggregate of ``quantity`` over ``cells``, against the mean status-quo loss of the same cells."""
    values_by_instance = mean_over_cells(
        evaluations.gaps_by_quantity[quantity], quality_index, share_index, rationality_index, cells,
    )
    denominator = mean_over_cells(evaluations.status_quo_mean_losses, quality_index, share_index, rationality_index, cells)
    record = materiality_record(values_by_instance, denominator, no_patch_mean_loss, resample_indices)
    record["cells"] = cell_labels(cells)
    return record


def main_cell_records(evaluations, quality_index, share_index, rationality_index, cells, resample_indices):
    """Point estimate and interval of Δ_endo in each of the main test's cells."""
    records = []
    for capacity_index, cost_index in cells:
        record = interval_record(
            evaluations.gaps_by_quantity["endogenous_gap"][
                quality_index, share_index, capacity_index, MAIN_DELAY_INDEX, cost_index, rationality_index,
            ],
            resample_indices,
        )
        record["capacity"] = capacity_label(capacity_index)
        record["cost_level"] = COST_LEVELS[cost_index]
        records.append(record)
    return records


def gain_spans_adjacent_costs(cell_records):
    """H1c: some capacity's window has two neighbouring cost levels with positive point estimates."""
    for capacity_index in range(len(CAPACITIES)):
        window_points = []
        for record in cell_records:
            if record["capacity"] == capacity_label(capacity_index):
                window_points.append(record["point"])
        if has_adjacent_positive_pair(window_points):
            return True
    return False


def quality_difference_records(evaluations, share_index, rationality_index, resample_indices):
    """H2 and its companions: Δ_endo at each noisy quality minus exact scores, over every capacity and cost."""
    exact_index = SCORE_QUALITIES.index(EXACT_QUALITY)
    cells = every_cost_cell()
    endogenous_gaps = evaluations.gaps_by_quantity["endogenous_gap"]
    exact_values = mean_over_cells(endogenous_gaps, exact_index, share_index, rationality_index, cells)
    records = {}
    for quality_index, quality in enumerate(SCORE_QUALITIES):
        if quality == EXACT_QUALITY:
            continue
        noisy_values = mean_over_cells(endogenous_gaps, quality_index, share_index, rationality_index, cells)
        record = interval_record(noisy_values - exact_values, resample_indices)
        record["lower_bound_above_zero"] = bool(record["lower"] > 0)
        records[f"{quality:.2f}"] = record
    return records


def build_tests(evaluations, window_starts, no_patch_mean_loss, resample_indices):
    """The preregistered tests H1 to H3, the exploratory scope conditions and the outcome."""
    main_quality_index = SCORE_QUALITIES.index(MAIN_QUALITY)
    direction_quality_index = SCORE_QUALITIES.index(DIRECTION_QUALITY)
    share_index = ADOPTION_SHARES.index(MAIN_ADOPTION_SHARE)
    rationality_index = RATIONALITY_LEVELS.index(MAIN_RATIONALITY)
    main_cells = window_cells(window_starts, main_quality_index, share_index, rationality_index)

    main_test = window_aggregate_record(
        evaluations, "endogenous_gap", main_quality_index, share_index, rationality_index, main_cells,
        no_patch_mean_loss, resample_indices,
    )
    main_test["cell_estimates"] = main_cell_records(
        evaluations, main_quality_index, share_index, rationality_index, main_cells, resample_indices,
    )
    direction_test = interval_record(
        mean_over_cells(
            evaluations.gaps_by_quantity["endogenous_gap"], direction_quality_index, share_index, rationality_index,
            main_cells,
        ),
        resample_indices,
    )
    direction_test["point_above_zero"] = bool(direction_test["point"] > 0)
    attribution_test = window_aggregate_record(
        evaluations, "catalog_contribution", main_quality_index, share_index, rationality_index, main_cells,
        no_patch_mean_loss, resample_indices,
    )

    scope_conditions = []
    for adoption_share, rationality in SCOPE_CONDITIONS:
        scope_share_index = ADOPTION_SHARES.index(adoption_share)
        scope_rationality_index = RATIONALITY_LEVELS.index(rationality)
        scope_cells = window_cells(window_starts, main_quality_index, scope_share_index, scope_rationality_index)
        record = window_aggregate_record(
            evaluations, "endogenous_gap", main_quality_index, scope_share_index, scope_rationality_index, scope_cells,
            no_patch_mean_loss, resample_indices,
        )
        record["adoption_share"] = adoption_share
        record["rationality"] = rationality_label(rationality)
        scope_conditions.append(record)

    spans_adjacent_costs = gain_spans_adjacent_costs(main_test["cell_estimates"])
    outcome = classify_score_quality(
        main_test["satisfied"], direction_test["point_above_zero"], spans_adjacent_costs,
        any(record["satisfied"] for record in scope_conditions),
    )
    return {
        "H1_main": main_test,
        "H1b_direction": direction_test,
        "H1c_spans_adjacent_costs": spans_adjacent_costs,
        "H2_quality_difference": quality_difference_records(evaluations, share_index, rationality_index, resample_indices),
        "H3_attribution": attribution_test,
        "scope_conditions": scope_conditions,
        "outcome": {"label": outcome.label, "description": outcome.description},
    }


def timeliness_summary(evaluation_timeliness, resample_indices):
    """Fixed-behaviour and response-shift values per quality at the main adoption share and rationality.

    ``evaluation_timeliness`` is [σ, α, K, cost, evaluation instance, rationality, 3]; each value is
    an equal-weight mean over both capacities and every cost level.
    """
    share_index = ADOPTION_SHARES.index(MAIN_ADOPTION_SHARE)
    rationality_index = RATIONALITY_LEVELS.index(MAIN_RATIONALITY)
    values_by_quality = {}
    for quality_index, quality in enumerate(SCORE_QUALITIES):
        values_by_quality[quality] = evaluation_timeliness[quality_index, share_index, :, :, :, rationality_index, :].mean(
            axis=(0, 1),
        )
    summary = {"by_quality": {}, "lowest_quality_minus_exact": {}}
    for quality in SCORE_QUALITIES:
        records = {}
        for component_index, component in enumerate(TIMELINESS_COMPONENTS):
            records[component] = interval_record(values_by_quality[quality][:, component_index], resample_indices)
        summary["by_quality"][f"{quality:.2f}"] = records
    for component_index, component in enumerate(TIMELINESS_COMPONENTS):
        difference = (
            values_by_quality[DIRECTION_QUALITY][:, component_index] - values_by_quality[EXACT_QUALITY][:, component_index]
        )
        summary["lowest_quality_minus_exact"][component] = interval_record(difference, resample_indices)
    return summary


def timeliness_map(evaluation_timeliness, resample_indices):
    """One record per (σ, α, K, cost, rationality) with the three timeliness values and their intervals.

    ``evaluation_timeliness`` is [σ, α, K, cost, evaluation instance, rationality, 3].
    """
    records = []
    cell_shape = evaluation_timeliness.shape[:4] + (len(RATIONALITY_LEVELS),)
    for quality_index, share_index, capacity_index, cost_index, rationality_index in np.ndindex(cell_shape):
        record = {
            "score_quality": SCORE_QUALITIES[quality_index],
            "adoption_share": ADOPTION_SHARES[share_index],
            "capacity": capacity_label(capacity_index),
            "cost_level": COST_LEVELS[cost_index],
            "rationality": rationality_label(RATIONALITY_LEVELS[rationality_index]),
        }
        for component_index, component in enumerate(TIMELINESS_COMPONENTS):
            record[component] = interval_record(
                evaluation_timeliness[
                    quality_index, share_index, capacity_index, cost_index, :, rationality_index, component_index,
                ],
                resample_indices,
            )
        records.append(record)
    return records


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


def condition_map(evaluations, window_starts, evaluation_event_shares, no_patch_mean_loss, resample_indices):
    """(one record per cell and rationality, number of cells flagged 'satisfied' per quantity)."""
    records = []
    satisfied_counts = {}
    for quantity in QUANTITIES:
        satisfied_counts[quantity] = 0
    for cell_index in np.ndindex(evaluations.status_quo_mean_losses.shape):
        quality_index, share_index, capacity_index, delay_index, cost_index, rationality_index = cell_index
        status_quo_mean_loss = float(evaluations.status_quo_mean_losses[cell_index])
        quantities = {}
        for quantity in QUANTITIES:
            quantities[quantity] = materiality_record(
                evaluations.gaps_by_quantity[quantity][cell_index], status_quo_mean_loss, no_patch_mean_loss,
                resample_indices,
            )
            satisfied_counts[quantity] += int(quantities[quantity]["satisfied"])
        policies = {}
        for catalog in CATALOGS:
            policies[catalog] = policy_choice_summary(evaluations.policy_choices[cell_index][catalog])
        first_window_cost_index = int(window_starts[quality_index, share_index, capacity_index, delay_index, rationality_index])
        mean_event_shares = evaluation_event_shares[
            quality_index, share_index, capacity_index, delay_index, cost_index, :, rationality_index,
        ].mean(axis=0)
        records.append({
            "score_quality": SCORE_QUALITIES[quality_index],
            "adoption_share": ADOPTION_SHARES[share_index],
            "capacity": capacity_label(capacity_index),
            "listing_delay": LISTING_DELAYS[delay_index],
            "cost_level": COST_LEVELS[cost_index],
            "rationality": rationality_label(RATIONALITY_LEVELS[rationality_index]),
            "in_cost_window": first_window_cost_index <= cost_index < first_window_cost_index + WINDOW_WIDTH,
            "status_quo_mean_loss": status_quo_mean_loss,
            "selection_endogenous_gap": float(evaluations.selection_endogenous_gaps[cell_index]),
            "developed_share": float(mean_event_shares[0]),
            "any_development_probability": float(mean_event_shares[1]),
            "policies": policies,
            "quantities": quantities,
        })
    return records, satisfied_counts


def build_summary(grid_outputs, correctness_checks):
    selection_count = len(SELECTION_SEEDS)
    no_patch_losses = []
    for seed in EVALUATION_SEEDS:
        instance = generate_instance(seed)
        no_patch_losses.append(instance.vulnerability_count * instance.value_unit)
    no_patch_mean_loss = float(np.mean(no_patch_losses))
    resample_indices = bootstrap_resample_indices(len(EVALUATION_SEEDS), BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    noise_scales_by_label = {}
    for quality, noise_scale in NOISE_SCALE_BY_QUALITY.items():
        noise_scales_by_label[f"{quality:.2f}"] = noise_scale

    evaluations = evaluate_cells(grid_outputs.response_losses, selection_count)
    window_starts = cost_window_starts(evaluations.selection_endogenous_gaps)
    cells, satisfied_counts = condition_map(
        evaluations, window_starts, grid_outputs.event_shares[:, :, :, :, :, selection_count:], no_patch_mean_loss,
        resample_indices,
    )
    evaluation_timeliness = grid_outputs.timeliness[:, :, :, :, selection_count:]
    return {
        "specification_tag": SPECIFICATION_TAG,
        "correctness_checks": correctness_checks,
        "reference_cost": REFERENCE_COST,
        "score_noise_scales": noise_scales_by_label,
        "seeds": {"evaluation": [EVALUATION_SEEDS[0], EVALUATION_SEEDS[-1]],
                  "selection": [SELECTION_SEEDS[0], SELECTION_SEEDS[-1]]},
        "no_patch_mean_loss": no_patch_mean_loss,
        "tests": build_tests(evaluations, window_starts, no_patch_mean_loss, resample_indices),
        "timeliness": timeliness_summary(evaluation_timeliness, resample_indices),
        "cell_count": len(cells),
        "satisfied_cell_counts": satisfied_counts,
        "cells": cells,
        "timeliness_cells": timeliness_map(evaluation_timeliness, resample_indices),
    }


def run_experiment(output_directory, workers, check_predecessor):
    output_directory.mkdir(parents=True, exist_ok=False)

    tests_run = run_test_suite()
    rows_compared, reference_mismatches = run_reference_cross_check()
    if reference_mismatches:
        raise AssertionError("check 2 fails: " + "; ".join(reference_mismatches[:5]))
    timeliness_cases_compared, timeliness_mismatches = run_reference_timeliness_check()
    if timeliness_mismatches:
        raise AssertionError("check 8 fails: " + "; ".join(timeliness_mismatches[:5]))
    seeds = SELECTION_SEEDS + EVALUATION_SEEDS
    check_shared_score_noise(seeds, SCORE_NOISE_SCALES)
    sealed_values_compared = check_predecessor()

    cost_multipliers = []
    for cost_level in COST_LEVELS:
        cost_multipliers.append(cost_level * REFERENCE_COST)
    grid_outputs = compute_grid(seeds, SCORE_NOISE_SCALES, cost_multipliers, workers)
    check_zero_rationality_gaps(grid_outputs.response_losses)
    forced_cases_checked = check_forced_status_quo_gaps(grid_outputs.response_losses, len(SELECTION_SEEDS))
    if grid_outputs.largest_calendar_distribution_gap > CALENDAR_PROBABILITY_TOLERANCE:
        raise AssertionError(
            f"check 3 fails: calendar distributions differ by {grid_outputs.largest_calendar_distribution_gap:.3g}",
        )
    if grid_outputs.largest_rebuilt_loss_gap > CALENDAR_RELATIVE_TOLERANCE:
        raise AssertionError(f"check 3 fails: rebuilt exogenous losses differ by {grid_outputs.largest_rebuilt_loss_gap:.3g}")
    if not grid_outputs.smallest_best_response_margin >= BEST_RESPONSE_MARGIN_FLOOR:
        raise AssertionError(
            f"check 9 fails: a best response leads by only {grid_outputs.smallest_best_response_margin:.3g} value units",
        )
    check_unresponsive_timeliness(
        grid_outputs.timeliness[..., ZERO_RATIONALITY_INDEX, 2],
        grid_outputs.response_losses[
            :, :, :, MAIN_DELAY_INDEX, :, :, ENDOGENOUS_INDEX, ZERO_RATIONALITY_INDEX, STATUS_QUO_INDEX, STATUS_QUO_INDEX,
        ],
    )
    np.savez_compressed(
        output_directory / "score_quality_matrices.npz", response_losses=grid_outputs.response_losses,
        event_shares=grid_outputs.event_shares, timeliness=grid_outputs.timeliness,
    )

    correctness_checks = {
        "unit_tests_run": tests_run,
        "zero_rationality_gaps_exactly_zero": True,
        "forced_status_quo_cases_with_zero_gaps": forced_cases_checked,
        "reference_rows_compared": rows_compared,
        "reference_mismatches": 0,
        "reference_timeliness_cases_compared": timeliness_cases_compared,
        "largest_calendar_probability_gap": grid_outputs.largest_calendar_distribution_gap,
        "largest_rebuilt_exogenous_loss_relative_gap": grid_outputs.largest_rebuilt_loss_gap,
        "sealed_round_one_values_reproduced": sealed_values_compared,
        "score_noise_shared_across_qualities": True,
        "zero_rationality_response_shift_is_zero": True,
        "smallest_best_response_margin_in_value_units": grid_outputs.smallest_best_response_margin,
    }
    summary = build_summary(grid_outputs, correctness_checks)
    summary_path = output_directory / "score_quality_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    outcome = summary["tests"]["outcome"]
    print(f"outcome {outcome['label']} ({outcome['description']}); written to {output_directory}")



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--round-one-matrices", type=Path, required=True,
                        help="the sealed v4.3 response_losses.npz that check 4 reproduces")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    run_experiment(
        arguments.output_directory, arguments.workers,
        lambda: check_round_one_reproduction(arguments.round_one_matrices, arguments.workers),
    )


if __name__ == "__main__":
    main()
