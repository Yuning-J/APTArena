"""Run the preregistered response-flip test (docs/signal_feedback/RESPONSE_FLIP_SPEC.md v7.1).

Enforces the correctness checks of section 6 and stops without writing a summary if any fails.
Writes the raw arrays (``response_flip_outcomes.npz``) and the summary
(``response_flip_summary.json``) to the output directory. ``--pilot`` runs the ten pilot seeds
instead of the registered ones. Run from the repository root:

    python -m experiments.run_signal_feedback_response_flip --output-directory <dir> \\
        --policy-boundary-losses <sealed v6.1 policy_boundary_losses.npz> [--workers 8] [--pilot]
"""

import argparse
import dataclasses
from dataclasses import dataclass
import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from signal_feedback.correctness_checks import (
    BEST_RESPONSE_MARGIN_FLOOR, check_shared_score_noise, difference_reproduction_mismatches,
    run_reference_cross_check, run_unit_tests, value_reproduction_mismatches,
)
from signal_feedback.experiment_axes import (
    NOISE_SCALE_BY_QUALITY, REFERENCE_COST, capacity_label, no_patch_mean_loss, rationality_label,
)
from signal_feedback.instances import DEFAULT_VULNERABILITY_COUNT, generate_instance
from signal_feedback.policy_boundary_decision import resample_weights
from signal_feedback.policy_evaluation import POLICY_GRID, RATIONALITY_LEVELS
from signal_feedback.response_flip import (
    COMPARED_POLICIES, EVIDENCE_FIRST, SCORE_FIRST, STATUS_QUO, StackedOutcomes, common_response_differences,
    cross_response_outcomes, own_response_differences,
)
from signal_feedback.response_flip_decision import (
    BOOTSTRAP_SEED, FLIP_TESTS, cost_level_record, flip_summary, flip_test_record, mechanism_record,
)

SPECIFICATION_TAG = "freeze/signal-feedback-spec-v7.1"
SEEDS = tuple(range(42000, 43600))
PILOT_SEEDS = tuple(range(49100, 49110))
COST_STEPS = tuple(range(-12, 9))
BOOTSTRAP_RESAMPLES = 5_000
REFERENCE_CAPACITIES = (None, 1, 2, 3)


@dataclass(frozen=True)
class Configuration:
    """One model setting; ``capacity`` is the per-period development limit, None for no limit."""

    label: str
    quality: float
    capacity: object
    adoption_share: float
    listing_delay: int
    rationality: float
    every_vulnerability_listable: bool


REGISTERED = Configuration(
    "registered", quality=0.70, capacity=None, adoption_share=1.0, listing_delay=1, rationality=4.0,
    every_vulnerability_listable=False,
)
MIDDLE_COST_TEST = FLIP_TESTS[0]
# §5 item 2: (configuration, cost step) of the middle cell at each neighbouring score quality, where
# the directions expected of F1 are described.
NEIGHBOURING_QUALITY_CELLS = (
    (dataclasses.replace(REGISTERED, label="quality_0.60", quality=0.60), -6),
    (dataclasses.replace(REGISTERED, label="quality_0.80", quality=0.80), -1),
)
ONE_CHANGE_VARIANTS = (
    dataclasses.replace(REGISTERED, label="capacity_1", capacity=1),
    dataclasses.replace(REGISTERED, label="capacity_2", capacity=2),
    dataclasses.replace(REGISTERED, label="capacity_3", capacity=3),
    dataclasses.replace(REGISTERED, label="adoption_share_0.3", adoption_share=0.3),
    dataclasses.replace(REGISTERED, label="listing_delay_3", listing_delay=3),
    dataclasses.replace(REGISTERED, label="rationality_1", rationality=1.0),
    dataclasses.replace(REGISTERED, label="rationality_16", rationality=16.0),
    dataclasses.replace(REGISTERED, label="rationality_inf", rationality=math.inf),
)
EVERY_VULNERABILITY_LISTABLE = dataclasses.replace(
    REGISTERED, label="every_vulnerability_listable", every_vulnerability_listable=True,
)
ZERO_RATIONALITY = dataclasses.replace(REGISTERED, label="zero_rationality", rationality=0.0)
# §5 item 4: the policies whose response replaces the status-quo response as the common one.
ALTERNATIVE_COMMON_RESPONSES = (
    ("response_to_evidence_first", EVIDENCE_FIRST),
    ("response_to_score_first", SCORE_FIRST),
)

POLICY_BOUNDARY_SEALED_SHA256 = "2f1381cb1754dd13e89ca9747486b07b5c0bcdc46443a62464f7179e085a4946"
# Axes of the sealed v6.1 loss arrays, [quality, α, K, L, cost, instance, rationality, policy]; the
# policy axis starts with the evidence shares of POLICY_GRID and the first instances are these seeds.
SEALED_QUALITIES = tuple(NOISE_SCALE_BY_QUALITY)
SEALED_ADOPTION_SHARES = (1.0, 0.3)
SEALED_CAPACITIES = (None, 1)
SEALED_LISTING_DELAYS = (1, 3)
SEALED_COST_STEPS = tuple(range(-12, 9))
SEALED_SEEDS = tuple(range(40000, 40010))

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
    "tests.test_signal_feedback_response_flip",
    "tests.test_signal_feedback_response_flip_decision",
)


@dataclass(frozen=True)
class InstanceTask:
    seed: int
    configuration: Configuration
    cost_steps: tuple


@dataclass(frozen=True)
class GridOutcomes:
    """StackedOutcomes of every computed configuration by label, with the smallest best-response margin."""

    outcomes_by_label: dict
    smallest_best_response_margin: float


def configured_instance(seed, configuration):
    """The seed's instance at the configuration's score quality, with every vulnerability given a remedy if asked."""
    instance = generate_instance(seed, score_noise_scale=NOISE_SCALE_BY_QUALITY[configuration.quality])
    if configuration.every_vulnerability_listable:
        instance = dataclasses.replace(instance, has_remedy=np.ones_like(instance.has_remedy))
    return instance


def instance_task_outcomes(task):
    """CrossResponseOutcomes of one seed at one configuration."""
    configuration = task.configuration
    return cross_response_outcomes(
        configured_instance(task.seed, configuration), configuration.capacity, configuration.adoption_share,
        configuration.listing_delay, configuration.rationality, task.cost_steps,
    )


def compute_outcomes(seeds, configurations, cost_steps, workers):
    """GridOutcomes of the configurations over the seeds."""
    tasks = []
    for configuration in configurations:
        for seed in seeds:
            tasks.append(InstanceTask(seed, configuration, cost_steps))

    policy_count = len(COMPARED_POLICIES)
    losses = np.empty((len(configurations), len(seeds), len(cost_steps), policy_count, policy_count))
    developed_counts = np.empty((len(configurations), len(seeds), len(cost_steps), policy_count))
    smallest_margin = math.inf
    with Pool(workers) as pool:
        ordered_outcomes = pool.imap(instance_task_outcomes, tasks, chunksize=8)
        for task_index, instance_outcomes in zip(np.ndindex(len(configurations), len(seeds)), ordered_outcomes):
            losses[task_index] = instance_outcomes.losses
            developed_counts[task_index] = instance_outcomes.developed_counts
            smallest_margin = min(smallest_margin, instance_outcomes.best_response_margin)

    outcomes_by_label = {}
    for configuration_index, configuration in enumerate(configurations):
        # [instance, cost, ...] → [cost, instance, ...], copied so the layout does not depend on the stacking.
        outcomes_by_label[configuration.label] = StackedOutcomes(
            cost_steps,
            np.ascontiguousarray(np.swapaxes(losses[configuration_index], 0, 1)),
            np.ascontiguousarray(np.swapaxes(developed_counts[configuration_index], 0, 1)),
        )
    return GridOutcomes(outcomes_by_label, smallest_margin)


def check_losses_ignore_cost_at_zero_rationality(losses):
    """§6 item 3: a uniform attacker ignores the development cost, so losses are identical at every cost step.

    ``losses`` is [cost, instance, response policy, evaluated policy], which holds both the
    own-response and the common-response losses.
    """
    if not np.array_equal(np.broadcast_to(losses[:1], losses.shape), losses):
        raise AssertionError("check 3 fails: losses at β = 0 vary with the development cost")


def sealed_registered_losses(sealed_losses, cost_steps):
    """[cost, instance, compared policy] slice of one sealed v6.1 loss array at the registered configuration."""
    registered_cell = sealed_losses[
        SEALED_QUALITIES.index(REGISTERED.quality),
        SEALED_ADOPTION_SHARES.index(REGISTERED.adoption_share),
        SEALED_CAPACITIES.index(REGISTERED.capacity),
        SEALED_LISTING_DELAYS.index(REGISTERED.listing_delay),
    ]
    cost_positions = []
    for cost_step in cost_steps:
        cost_positions.append(SEALED_COST_STEPS.index(cost_step))
    policy_positions = []
    for policy in COMPARED_POLICIES:
        policy_positions.append(int(np.flatnonzero(POLICY_GRID == policy)[0]))
    rationality_position = RATIONALITY_LEVELS.index(REGISTERED.rationality)
    return registered_cell[cost_positions][:, :len(SEALED_SEEDS), rationality_position][:, :, policy_positions]


def check_policy_boundary_reproduction(sealed_losses_path):
    """§6 item 4: the registered configuration reproduces the sealed v6.1 losses and their differences.

    Returns the number of sealed losses compared.
    """
    digest = hashlib.sha256(sealed_losses_path.read_bytes()).hexdigest()
    if digest != POLICY_BOUNDARY_SEALED_SHA256:
        raise AssertionError(f"check 4 fails: {sealed_losses_path} is not the sealed v6.1 loss file")
    with np.load(sealed_losses_path, allow_pickle=False) as archive:
        reference = policy_boundary_reference(archive)
    return check_policy_boundary_reference(reference)


def policy_boundary_reference(archive):
    """Extract the v6.1 losses used to check the three registered cost levels."""
    cost_steps = tuple(test.cost_step for test in FLIP_TESTS)
    return {
        "own_response_losses": sealed_registered_losses(archive["own_response_losses"], cost_steps),
        "common_response_losses": sealed_registered_losses(archive["common_response_losses"], cost_steps),
    }


def check_policy_boundary_reference(reference):
    sealed_own_losses = reference["own_response_losses"]
    sealed_common_losses = reference["common_response_losses"]
    test_cost_steps = tuple(test.cost_step for test in FLIP_TESTS)
    losses_by_seed = []
    for seed in SEALED_SEEDS:
        losses_by_seed.append(instance_task_outcomes(InstanceTask(seed, REGISTERED, tuple(test_cost_steps))).losses)
    recomputed_losses = np.stack(losses_by_seed, axis=1)

    mismatches = value_reproduction_mismatches(
        sealed_own_losses, np.diagonal(recomputed_losses, axis1=2, axis2=3),
    )
    mismatches += value_reproduction_mismatches(sealed_common_losses, recomputed_losses[:, :, STATUS_QUO])
    mismatches += difference_reproduction_mismatches(
        sealed_own_losses[..., EVIDENCE_FIRST], sealed_own_losses[..., SCORE_FIRST],
        own_response_differences(recomputed_losses),
    )
    mismatches += difference_reproduction_mismatches(
        sealed_common_losses[..., EVIDENCE_FIRST], sealed_common_losses[..., SCORE_FIRST],
        common_response_differences(recomputed_losses, STATUS_QUO),
    )
    if mismatches:
        raise AssertionError("check 4 fails: " + "; ".join(mismatches))
    return int(sealed_own_losses.size + sealed_common_losses.size)


def configuration_labels(configuration):
    return {
        "score_quality": configuration.quality,
        "capacity": capacity_label(configuration.capacity),
        "adoption_share": configuration.adoption_share,
        "listing_delay": configuration.listing_delay,
        "rationality": rationality_label(configuration.rationality),
        "every_vulnerability_listable": configuration.every_vulnerability_listable,
    }


def build_summary(seeds, outcomes_by_label, correctness_checks):
    weights = resample_weights(len(seeds), BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    mean_no_patch_loss = no_patch_mean_loss(seeds, DEFAULT_VULNERABILITY_COUNT)
    registered_outcomes = outcomes_by_label[REGISTERED.label]

    registered = flip_summary(registered_outcomes, STATUS_QUO, mean_no_patch_loss, weights)
    registered["configuration"] = configuration_labels(REGISTERED)
    registered["mechanism_test"] = mechanism_record(registered_outcomes, weights)
    registered["cost_levels"] = []
    for cost_step in COST_STEPS:
        registered["cost_levels"].append(cost_level_record(registered_outcomes, cost_step, weights))

    neighbouring_qualities = []
    for configuration, cost_step in NEIGHBOURING_QUALITY_CELLS:
        middle_cell_test = dataclasses.replace(MIDDLE_COST_TEST, label=configuration.label, cost_step=cost_step)
        record = flip_test_record(
            middle_cell_test, outcomes_by_label[configuration.label], STATUS_QUO, mean_no_patch_loss, weights,
        )
        record["configuration"] = configuration_labels(configuration)
        neighbouring_qualities.append(record)

    one_change_variants = {}
    for configuration in ONE_CHANGE_VARIANTS:
        variant = flip_summary(outcomes_by_label[configuration.label], STATUS_QUO, mean_no_patch_loss, weights)
        variant["configuration"] = configuration_labels(configuration)
        one_change_variants[configuration.label] = variant

    alternative_common_responses = {}
    for label, response_index in ALTERNATIVE_COMMON_RESPONSES:
        alternative_common_responses[label] = flip_summary(
            registered_outcomes, response_index, mean_no_patch_loss, weights,
        )

    listable_outcomes = outcomes_by_label[EVERY_VULNERABILITY_LISTABLE.label]
    every_vulnerability_listable = flip_summary(listable_outcomes, STATUS_QUO, mean_no_patch_loss, weights)
    every_vulnerability_listable["configuration"] = configuration_labels(EVERY_VULNERABILITY_LISTABLE)
    every_vulnerability_listable["mechanism_test"] = mechanism_record(listable_outcomes, weights)

    return {
        "specification_tag": SPECIFICATION_TAG,
        "correctness_checks": correctness_checks,
        "seeds": [seeds[0], seeds[-1]],
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "reference_cost": REFERENCE_COST,
        "cost_steps": list(COST_STEPS),
        "compared_policies": list(COMPARED_POLICIES),
        "no_patch_mean_loss": mean_no_patch_loss,
        "registered": registered,
        "neighbouring_qualities": neighbouring_qualities,
        "one_change_variants": one_change_variants,
        "alternative_common_responses": alternative_common_responses,
        "every_vulnerability_listable": every_vulnerability_listable,
    }


def run_experiment(output_directory, workers, check_predecessor, *, pilot=False):
    seeds = PILOT_SEEDS if pilot else SEEDS
    output_directory.mkdir(parents=True, exist_ok=False)

    tests_run = run_unit_tests(TEST_MODULES)
    rows_compared, reference_mismatches = run_reference_cross_check(REFERENCE_CAPACITIES)
    if reference_mismatches:
        raise AssertionError("check 2 fails: " + "; ".join(reference_mismatches[:5]))
    described_configurations = (REGISTERED, EVERY_VULNERABILITY_LISTABLE) + ONE_CHANGE_VARIANTS
    for configuration, _ in NEIGHBOURING_QUALITY_CELLS:
        described_configurations += (configuration,)
    noise_scales = set()
    for configuration in described_configurations:
        noise_scales.add(NOISE_SCALE_BY_QUALITY[configuration.quality])
    check_shared_score_noise(seeds, sorted(noise_scales))
    sealed_losses_compared = check_predecessor()

    grid_outcomes = compute_outcomes(
        seeds, described_configurations + (ZERO_RATIONALITY,), COST_STEPS, workers,
    )
    outcomes_by_label = grid_outcomes.outcomes_by_label
    check_losses_ignore_cost_at_zero_rationality(outcomes_by_label[ZERO_RATIONALITY.label].losses)
    smallest_margin = grid_outcomes.smallest_best_response_margin
    if not smallest_margin >= BEST_RESPONSE_MARGIN_FLOOR:
        raise AssertionError(f"check 5 fails: a best response leads by only {smallest_margin:.3g} value units")

    saved_arrays = {}
    for label, outcomes in outcomes_by_label.items():
        saved_arrays[f"{label}_losses"] = outcomes.losses
        saved_arrays[f"{label}_developed_counts"] = outcomes.developed_counts
    np.savez_compressed(output_directory / "response_flip_outcomes.npz", **saved_arrays)

    correctness_checks = {
        "unit_tests_run": tests_run,
        "reference_rows_compared": rows_compared,
        "reference_mismatches": 0,
        "zero_rationality_losses_ignore_cost": True,
        "sealed_policy_boundary_losses_reproduced": sealed_losses_compared,
        "score_noise_shared_across_qualities": True,
        "smallest_best_response_margin_in_value_units": smallest_margin,
    }
    summary = build_summary(seeds, outcomes_by_label, correctness_checks)
    summary["pilot"] = pilot
    summary_path = output_directory / "response_flip_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    registered = summary["registered"]
    print(f"verdict {registered['verdict']}; mechanism: {registered['mechanism_test']['wording']}; "
          f"written to {output_directory}")



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--policy-boundary-losses", type=Path, required=True,
                        help="the sealed v6.1 policy_boundary_losses.npz that check 4 reproduces")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true", help="run the ten pilot seeds instead of the registered ones")
    arguments = parser.parse_args()
    run_experiment(
        arguments.output_directory, arguments.workers,
        lambda: check_policy_boundary_reproduction(arguments.policy_boundary_losses), pilot=arguments.pilot,
    )


if __name__ == "__main__":
    main()
