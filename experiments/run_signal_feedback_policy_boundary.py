"""Run the preregistered policy-boundary grid (docs/signal_feedback/POLICY_BOUNDARY_SPEC.md v6).

Enforces the correctness checks of section 8 before and after the grid and stops without writing
a summary if any fails. Writes the raw loss arrays (``policy_boundary_losses.npz``) and the
summary (``policy_boundary_summary.json``) to the output directory.

    python -m experiments.run_signal_feedback_policy_boundary --output-directory <dir> \\
        --score-quality-matrices <sealed v5.1 score_quality_matrices.npz> [--workers 8]
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from signal_feedback.attacker_response import PlanTable, attacker_response
from signal_feedback.correctness_checks import (
    BEST_RESPONSE_MARGIN_FLOOR, best_response_margin, check_shared_score_noise, first_plan_by_schedule,
    run_reference_cross_check, run_unit_tests, value_reproduction_mismatches,
)
from signal_feedback.experiment_axes import (
    NOISE_SCALE_BY_QUALITY, REFERENCE_COST, capacity_label, development_cost_multiplier, no_patch_mean_loss,
    rationality_label,
)
from signal_feedback.instances import (
    BUDGET_SHARE_OF_EXPOSURE, DEFAULT_VULNERABILITY_COUNT, HORIZON, generate_instance,
)
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, own_calendar_losses,
)
from signal_feedback.policy_boundary_decision import (
    MAIN_TESTS, ORDERING_TESTS, GridAxes, Setting, classify_boundary, evaluate_registered_test, interval_record,
    resample_weights, reversal_summary,
)
from signal_feedback.policy_evaluation import (
    CATALOGS, POLICY_GRID, RATIONALITY_LEVELS, STATUS_QUO_INDEX, select_policy_index,
)

SPECIFICATION_TAG = "freeze/signal-feedback-spec-v6.1"
SEEDS = tuple(range(40000, 40400))
COST_STEPS = tuple(range(-12, 9))
ADOPTION_SHARES = (1.0, 0.3)
LISTING_DELAYS = (1, 3)
CAPACITIES = (None, 1)
MAIN_SETTING = Setting(adoption_share=1.0, listing_delay=1, rationality=4.0)


@dataclass(frozen=True)
class Policy:
    label: str
    evidence_share: float
    ranks_listed_by_score: bool


def compared_policies():
    """The eleven evidence shares with a proportional evidence tier, then evidence-with-score."""
    policies = []
    for evidence_share in POLICY_GRID:
        policies.append(Policy(f"theta_{evidence_share:.1f}", float(evidence_share), False))
    policies.append(Policy("evidence_with_score", 1.0, True))
    return tuple(policies)


POLICIES = compared_policies()
SCORE_FIRST_INDEX = 0
EVIDENCE_FIRST_INDEX = len(POLICY_GRID) - 1
EVIDENCE_WITH_SCORE_INDEX = len(POLICY_GRID)


@dataclass(frozen=True)
class Variant:
    """A model setting of section 7 together with the part of the grid it is computed on."""

    label: str
    vulnerability_count: int
    budget_share: float
    qualities: tuple
    cost_steps: tuple


TEST_QUALITIES = (0.55, 0.70, 1.00)
TEST_COST_STEPS = (-8, -6, -4, -2, 0, 2, 4)
BASE_VARIANT = Variant(
    "base", DEFAULT_VULNERABILITY_COUNT, BUDGET_SHARE_OF_EXPOSURE, tuple(NOISE_SCALE_BY_QUALITY), COST_STEPS,
)
ROBUSTNESS_VARIANTS = (
    Variant("twelve_vulnerabilities", 12, BUDGET_SHARE_OF_EXPOSURE, TEST_QUALITIES, TEST_COST_STEPS),
    Variant("tight_budget", DEFAULT_VULNERABILITY_COUNT, 0.025, TEST_QUALITIES, TEST_COST_STEPS),
    Variant("loose_budget", DEFAULT_VULNERABILITY_COUNT, 0.10, TEST_QUALITIES, TEST_COST_STEPS),
)
IN_GRID_VARIANT_SETTINGS = (
    ("adoption_share_0.3", Setting(0.3, 1, 4.0)),
    ("listing_delay_3", Setting(1.0, 3, 4.0)),
    ("rationality_1", Setting(1.0, 1, 1.0)),
    ("rationality_16", Setting(1.0, 1, 16.0)),
    ("rationality_inf", Setting(1.0, 1, math.inf)),
)

SCORE_QUALITY_SEALED_SHA256 = "f8789e59a663e93779fc6ea5ea3bb6fe352f37fa27c4554fe02f42baf86ed654"
SCORE_QUALITY_QUALITIES = (0.55, 0.70, 0.90, 1.00)
SCORE_QUALITY_ADOPTION_SHARES = (0.3, 1.0)
SCORE_QUALITY_COST_STEPS = tuple(range(-8, 9, 2))
SCORE_QUALITY_SEEDS = tuple(range(31000, 31010)) + tuple(range(30000, 30010))
SCORE_QUALITY_SEALED_POSITIONS = tuple(range(0, 10)) + tuple(range(200, 210))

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
    "tests.test_signal_feedback_policy_boundary_decision",
)


@dataclass(frozen=True)
class InstanceTask:
    seed: int
    noise_scale: float
    capacity: object
    vulnerability_count: int
    budget_share: float
    cost_steps: tuple


@dataclass(frozen=True)
class InstanceLosses:
    """One instance at one (σ, K).

    own_response_losses: [adoption share, listing delay, cost, rationality, policy], each policy
        facing the attacker's response to it.
    common_response_losses: same shape, each policy facing the response to the status-quo policy.
    event_shares: [adoption share, listing delay, cost, rationality, 2], the expected share of
        developed vulnerabilities and the probability of developing any, under the status quo.
    best_response_margin: smallest margin, in value units, by which a best response at β = ∞ beats
        the differently scheduled plans.
    """

    own_response_losses: np.ndarray
    common_response_losses: np.ndarray
    event_shares: np.ndarray
    best_response_margin: float


@dataclass(frozen=True)
class GridLosses:
    """Instance losses stacked as [quality, adoption share, capacity, listing delay, cost, instance, rationality, ...]."""

    own_response_losses: np.ndarray
    common_response_losses: np.ndarray
    event_shares: np.ndarray
    smallest_best_response_margin: float
    axes: GridAxes


def policy_losses_by_plan(instance, periods_by_plan, listing_by_plan, adoption_share):
    """[policy][plan] defender loss of every plan under each compared policy, in the endogenous catalog."""
    losses_by_policy = []
    for policy in POLICIES:
        losses_by_policy.append(own_calendar_losses(
            instance, periods_by_plan, listing_by_plan, policy.evidence_share, adoption_share,
            policy.ranks_listed_by_score,
        ))
    return losses_by_policy


def policy_plan_tables(losses_by_policy, plan_costs):
    """One endogenous plan table per compared policy at one development cost."""
    tables = []
    for losses in losses_by_policy:
        tables.append(PlanTable(losses - plan_costs, losses))
    return tables


def instance_task_losses(task):
    """InstanceLosses for one task."""
    instance = generate_instance(task.seed, task.vulnerability_count, task.noise_scale, task.budget_share)
    periods_by_plan = development_period_matrix(instance, task.capacity)
    developed_counts = (periods_by_plan < HORIZON).sum(axis=1)
    first_plans = first_plan_by_schedule(periods_by_plan)
    loss_shape = (
        len(ADOPTION_SHARES), len(LISTING_DELAYS), len(task.cost_steps), len(RATIONALITY_LEVELS), len(POLICIES),
    )
    own_response_losses = np.empty(loss_shape)
    common_response_losses = np.empty(loss_shape)
    event_shares = np.empty(loss_shape[:4] + (2,))
    smallest_margin = math.inf

    for share_index, adoption_share in enumerate(ADOPTION_SHARES):
        for delay_index, listing_delay in enumerate(LISTING_DELAYS):
            listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
            losses_by_policy = policy_losses_by_plan(instance, periods_by_plan, listing_by_plan, adoption_share)
            for cost_index, cost_step in enumerate(task.cost_steps):
                tables = policy_plan_tables(
                    losses_by_policy,
                    development_costs(instance, periods_by_plan, development_cost_multiplier(cost_step)),
                )
                for table in tables:
                    smallest_margin = min(smallest_margin, best_response_margin(table, first_plans, instance.value_unit))
                for rationality_index, rationality in enumerate(RATIONALITY_LEVELS):
                    cell_index = (share_index, delay_index, cost_index, rationality_index)
                    status_quo_response = attacker_response(tables[STATUS_QUO_INDEX], rationality, instance.value_unit)
                    event_shares[cell_index] = (
                        np.dot(status_quo_response, developed_counts) / instance.vulnerability_count,
                        np.dot(status_quo_response, developed_counts > 0),
                    )
                    for policy_index, table in enumerate(tables):
                        own_response = attacker_response(table, rationality, instance.value_unit)
                        own_response_losses[cell_index + (policy_index,)] = np.dot(own_response, table.defender_losses)
                        common_response_losses[cell_index + (policy_index,)] = np.dot(
                            status_quo_response, table.defender_losses,
                        )
    return InstanceLosses(own_response_losses, common_response_losses, event_shares, smallest_margin)


def compute_grid(seeds, variant, workers):
    """GridLosses of one variant over every (quality, K, seed); each task covers every α, L, cost and β."""
    grid_shape = (len(variant.qualities), len(CAPACITIES), len(seeds))
    tasks = []
    for quality in variant.qualities:
        for capacity in CAPACITIES:
            for seed in seeds:
                tasks.append(InstanceTask(
                    seed, NOISE_SCALE_BY_QUALITY[quality], capacity, variant.vulnerability_count,
                    variant.budget_share, variant.cost_steps,
                ))

    cell_shape = (len(ADOPTION_SHARES), len(LISTING_DELAYS), len(variant.cost_steps), len(RATIONALITY_LEVELS))
    own_response_losses = np.empty(grid_shape + cell_shape + (len(POLICIES),))
    common_response_losses = np.empty(grid_shape + cell_shape + (len(POLICIES),))
    event_shares = np.empty(grid_shape + cell_shape + (2,))
    smallest_margin = math.inf
    with Pool(workers) as pool:
        ordered_losses = pool.imap(instance_task_losses, tasks, chunksize=4)
        for task_index, instance_losses in zip(np.ndindex(grid_shape), ordered_losses):
            own_response_losses[task_index] = instance_losses.own_response_losses
            common_response_losses[task_index] = instance_losses.common_response_losses
            event_shares[task_index] = instance_losses.event_shares
            smallest_margin = min(smallest_margin, instance_losses.best_response_margin)
    # Task axes [quality, K, instance, α, L, cost, rationality, ...] → [quality, α, K, L, cost, instance, rationality, ...].
    stacked_order = (0, 3, 1, 4, 5, 2, 6, 7)
    axes = GridAxes(variant.qualities, ADOPTION_SHARES, CAPACITIES, LISTING_DELAYS, variant.cost_steps, RATIONALITY_LEVELS)
    return GridLosses(
        np.transpose(own_response_losses, stacked_order), np.transpose(common_response_losses, stacked_order),
        np.transpose(event_shares, stacked_order), smallest_margin, axes,
    )


def check_losses_ignore_cost_at_zero_rationality(grid_losses):
    """§8 item 3: a uniform attacker ignores the development cost, so losses are identical at every cost level."""
    zero_index = grid_losses.axes.rationality_levels.index(0.0)
    for losses in (grid_losses.own_response_losses, grid_losses.common_response_losses):
        zero_rationality_losses = losses[..., zero_index, :]
        first_cost_losses = zero_rationality_losses[:, :, :, :, :1]
        if not np.array_equal(np.broadcast_to(first_cost_losses, zero_rationality_losses.shape), zero_rationality_losses):
            raise AssertionError("check 3 fails: losses at β = 0 vary with the development cost")


def check_score_quality_reproduction(sealed_matrices_path, workers):
    """§8 item 4: the eleven evidence shares reproduce the sealed v5.1 losses on the shared cells.

    Returns the number of sealed values compared.
    """
    digest = hashlib.sha256(sealed_matrices_path.read_bytes()).hexdigest()
    if digest != SCORE_QUALITY_SEALED_SHA256:
        raise AssertionError(f"check 4 fails: {sealed_matrices_path} is not the sealed v5.1 matrix file")
    with np.load(sealed_matrices_path, allow_pickle=False) as archive:
        reference = score_quality_reference(archive)
    return check_score_quality_reference(reference, workers)


def score_quality_reference(archive):
    """Extract just the v5.1 own-policy losses on the shared configurations."""
    # Sealed axes: [quality, α, K, L, cost, instance, catalog, rationality, k, j].
    sealed_matrices = archive["response_losses"][
        :, :, :, :, :, list(SCORE_QUALITY_SEALED_POSITIONS), CATALOGS.index("endogenous"),
    ]
    policy_indices = np.arange(len(POLICY_GRID))
    sealed_own_policy_losses = sealed_matrices[..., policy_indices, policy_indices]
    sealed_share_positions = []
    for adoption_share in ADOPTION_SHARES:
        sealed_share_positions.append(SCORE_QUALITY_ADOPTION_SHARES.index(adoption_share))
    return {"losses": sealed_own_policy_losses[:, sealed_share_positions]}


def check_score_quality_reference(reference, workers):
    sealed_losses = reference["losses"]
    shared_variant = Variant(
        "score_quality_cells", DEFAULT_VULNERABILITY_COUNT, BUDGET_SHARE_OF_EXPOSURE, SCORE_QUALITY_QUALITIES,
        SCORE_QUALITY_COST_STEPS,
    )
    recomputed_losses = compute_grid(SCORE_QUALITY_SEEDS, shared_variant, workers).own_response_losses[
        ..., :len(POLICY_GRID),
    ]
    mismatches = value_reproduction_mismatches(sealed_losses, recomputed_losses)
    if mismatches:
        raise AssertionError("check 4 fails: " + "; ".join(mismatches))
    return int(sealed_losses.size)


@dataclass(frozen=True)
class PolicyDifferences:
    """Evidence-first minus score-first loss, [quality, α, K, L, cost, instance, rationality].

    own_response: each policy facing the attacker's response to it (D).
    common_response: both policies facing the response to the status-quo policy.
    status_quo_losses: the loss under the status-quo policy, the scale of every aggregate.
    """

    own_response: np.ndarray
    common_response: np.ndarray
    status_quo_losses: np.ndarray


def policy_differences(grid_losses):
    own_losses = grid_losses.own_response_losses
    common_losses = grid_losses.common_response_losses
    return PolicyDifferences(
        own_losses[..., EVIDENCE_FIRST_INDEX] - own_losses[..., SCORE_FIRST_INDEX],
        common_losses[..., EVIDENCE_FIRST_INDEX] - common_losses[..., SCORE_FIRST_INDEX],
        own_losses[..., STATUS_QUO_INDEX],
    )


def registered_test_records(tests, differences, axes, setting, no_patch_mean_loss, weights):
    records = []
    for test in tests:
        records.append(evaluate_registered_test(
            test, differences.own_response, differences.common_response, differences.status_quo_losses, axes,
            setting, no_patch_mean_loss, weights,
        ))
    return records


def setting_test_summary(differences, axes, setting, no_patch_mean_loss, weights):
    """The eight registered aggregates at one setting, with the verdict and the ordering result."""
    main_records = registered_test_records(MAIN_TESTS, differences, axes, setting, no_patch_mean_loss, weights)
    ordering_records = registered_test_records(ORDERING_TESTS, differences, axes, setting, no_patch_mean_loss, weights)
    satisfied_by_label = {}
    for record in main_records:
        satisfied_by_label[record["label"]] = record["own_response"]["satisfied"]
    return {
        "main_tests": main_records,
        "verdict": classify_boundary(satisfied_by_label),
        "ordering_tests": ordering_records,
        "ordering_satisfied": all(record["own_response"]["satisfied"] for record in ordering_records),
    }


def configuration_labels(axes, configuration_index):
    quality_index, share_index, capacity_index, delay_index, rationality_index = configuration_index
    return {
        "score_quality": axes.qualities[quality_index],
        "adoption_share": axes.adoption_shares[share_index],
        "capacity": capacity_label(axes.capacities[capacity_index]),
        "listing_delay": axes.listing_delays[delay_index],
        "rationality": rationality_label(axes.rationality_levels[rationality_index]),
    }


def reversal_records(differences, event_shares, axes, weights):
    """§6 items 2 and 3 for every (quality, α, K, L, β): reversal locations under both responses."""
    records = []
    configuration_shape = differences.own_response.shape[:4] + (differences.own_response.shape[6],)
    for configuration_index in np.ndindex(configuration_shape):
        quality_index, share_index, capacity_index, delay_index, rationality_index = configuration_index
        cost_slice = (quality_index, share_index, capacity_index, delay_index)
        record = configuration_labels(axes, configuration_index)
        record["own_response"] = reversal_summary(
            differences.own_response[cost_slice][:, :, rationality_index].T, axes.cost_steps, weights,
        )
        record["common_response"] = reversal_summary(
            differences.common_response[cost_slice][:, :, rationality_index].T, axes.cost_steps, weights,
        )
        developed_shares = event_shares[cost_slice][:, :, rationality_index, 0].mean(axis=1)
        for reversal in record["own_response"]["reversals"]:
            reversal["developed_share_at_positive_level"] = float(
                developed_shares[axes.cost_steps.index(reversal["positive_cost_step"])],
            )
            reversal["developed_share_at_negative_level"] = float(
                developed_shares[axes.cost_steps.index(reversal["negative_cost_step"])],
            )
        records.append(record)
    return records


def cell_records(grid_losses, differences, weights):
    """§6 items 1, 4, 5 and 6: one record per (quality, α, K, L, cost, β)."""
    axes = grid_losses.axes
    own_losses = grid_losses.own_response_losses
    records = []
    cell_shape = own_losses.shape[:5] + (own_losses.shape[6],)
    for cell_index in np.ndindex(cell_shape):
        quality_index, share_index, capacity_index, delay_index, cost_index, rationality_index = cell_index
        instance_slice = (quality_index, share_index, capacity_index, delay_index, cost_index, slice(None), rationality_index)
        policy_losses = own_losses[instance_slice]
        mean_losses_by_share = policy_losses[:, :len(POLICY_GRID)].mean(axis=0)
        lowest_loss_index = select_policy_index(mean_losses_by_share)
        mean_event_shares = grid_losses.event_shares[instance_slice].mean(axis=0)
        evidence_with_score_losses = policy_losses[:, EVIDENCE_WITH_SCORE_INDEX]

        record = configuration_labels(
            axes, (quality_index, share_index, capacity_index, delay_index, rationality_index),
        )
        record["cost_step"] = axes.cost_steps[cost_index]
        record["status_quo_mean_loss"] = float(policy_losses[:, STATUS_QUO_INDEX].mean())
        record["developed_share"] = float(mean_event_shares[0])
        record["any_development_probability"] = float(mean_event_shares[1])
        record["own_response_difference"] = interval_record(differences.own_response[instance_slice], weights)
        record["common_response_difference"] = interval_record(differences.common_response[instance_slice], weights)
        record["response_part"] = interval_record(
            differences.own_response[instance_slice] - differences.common_response[instance_slice], weights,
        )
        record["lowest_loss_evidence_share"] = float(POLICY_GRID[lowest_loss_index])
        record["evidence_first_minus_lowest"] = float(
            mean_losses_by_share[EVIDENCE_FIRST_INDEX] - mean_losses_by_share[lowest_loss_index],
        )
        record["score_first_minus_lowest"] = float(
            mean_losses_by_share[SCORE_FIRST_INDEX] - mean_losses_by_share[lowest_loss_index],
        )
        record["evidence_first_minus_evidence_with_score"] = interval_record(
            policy_losses[:, EVIDENCE_FIRST_INDEX] - evidence_with_score_losses, weights,
        )
        record["score_first_minus_evidence_with_score"] = interval_record(
            policy_losses[:, SCORE_FIRST_INDEX] - evidence_with_score_losses, weights,
        )
        records.append(record)
    return records


def build_summary(base_losses, losses_by_variant, correctness_checks):
    weights = resample_weights(len(SEEDS))
    base_differences = policy_differences(base_losses)
    base_no_patch_mean_loss = no_patch_mean_loss(SEEDS, BASE_VARIANT.vulnerability_count)

    robustness = {}
    for variant in ROBUSTNESS_VARIANTS:
        variant_losses = losses_by_variant[variant.label]
        robustness[variant.label] = setting_test_summary(
            policy_differences(variant_losses), variant_losses.axes, MAIN_SETTING,
            no_patch_mean_loss(SEEDS, variant.vulnerability_count), weights,
        )
    for label, setting in IN_GRID_VARIANT_SETTINGS:
        robustness[label] = setting_test_summary(
            base_differences, base_losses.axes, setting, base_no_patch_mean_loss, weights,
        )

    noise_scales_by_label = {}
    for quality, noise_scale in NOISE_SCALE_BY_QUALITY.items():
        noise_scales_by_label[f"{quality:.2f}"] = noise_scale
    policy_labels = []
    for policy in POLICIES:
        policy_labels.append(policy.label)
    return {
        "specification_tag": SPECIFICATION_TAG,
        "correctness_checks": correctness_checks,
        "reference_cost": REFERENCE_COST,
        "score_noise_scales": noise_scales_by_label,
        "cost_steps": list(COST_STEPS),
        "policies": policy_labels,
        "seeds": [SEEDS[0], SEEDS[-1]],
        "no_patch_mean_loss": base_no_patch_mean_loss,
        "primary": setting_test_summary(
            base_differences, base_losses.axes, MAIN_SETTING, base_no_patch_mean_loss, weights,
        ),
        "robustness": robustness,
        "reversals": reversal_records(base_differences, base_losses.event_shares, base_losses.axes, weights),
        "cells": cell_records(base_losses, base_differences, weights),
    }


def run_experiment(output_directory, workers, check_predecessor):
    output_directory.mkdir(parents=True, exist_ok=False)

    tests_run = run_unit_tests(TEST_MODULES)
    rows_compared, reference_mismatches = run_reference_cross_check()
    if reference_mismatches:
        raise AssertionError("check 2 fails: " + "; ".join(reference_mismatches[:5]))
    check_shared_score_noise(SEEDS, tuple(NOISE_SCALE_BY_QUALITY.values()))
    sealed_values_compared = check_predecessor()

    base_losses = compute_grid(SEEDS, BASE_VARIANT, workers)
    losses_by_variant = {}
    for variant in ROBUSTNESS_VARIANTS:
        losses_by_variant[variant.label] = compute_grid(SEEDS, variant, workers)

    smallest_margin = base_losses.smallest_best_response_margin
    check_losses_ignore_cost_at_zero_rationality(base_losses)
    for variant_losses in losses_by_variant.values():
        check_losses_ignore_cost_at_zero_rationality(variant_losses)
        smallest_margin = min(smallest_margin, variant_losses.smallest_best_response_margin)
    if not smallest_margin >= BEST_RESPONSE_MARGIN_FLOOR:
        raise AssertionError(f"check 6 fails: a best response leads by only {smallest_margin:.3g} value units")

    saved_arrays = {
        "own_response_losses": base_losses.own_response_losses,
        "common_response_losses": base_losses.common_response_losses,
        "event_shares": base_losses.event_shares,
    }
    for label, variant_losses in losses_by_variant.items():
        saved_arrays[f"{label}_own_response_losses"] = variant_losses.own_response_losses
        saved_arrays[f"{label}_common_response_losses"] = variant_losses.common_response_losses
    np.savez_compressed(output_directory / "policy_boundary_losses.npz", **saved_arrays)

    correctness_checks = {
        "unit_tests_run": tests_run,
        "reference_rows_compared": rows_compared,
        "reference_mismatches": 0,
        "zero_rationality_losses_ignore_cost": True,
        "sealed_score_quality_values_reproduced": sealed_values_compared,
        "score_noise_shared_across_qualities": True,
        "smallest_best_response_margin_in_value_units": smallest_margin,
    }
    summary = build_summary(base_losses, losses_by_variant, correctness_checks)
    summary_path = output_directory / "policy_boundary_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    primary = summary["primary"]
    print(f"verdict {primary['verdict']}; ordering satisfied: {primary['ordering_satisfied']}; "
          f"written to {output_directory}")



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--score-quality-matrices", type=Path, required=True,
                        help="the sealed v5.1 score_quality_matrices.npz that check 4 reproduces")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    run_experiment(
        arguments.output_directory, arguments.workers,
        lambda: check_score_quality_reproduction(arguments.score_quality_matrices, arguments.workers),
    )


if __name__ == "__main__":
    main()
