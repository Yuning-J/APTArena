"""Paired bootstrap and the preregistered round-one decision rule (SPEC.md section 9)."""

import math

import numpy as np

BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 20261126
MATERIALITY_SHARE = 0.02
SMALL_DENOMINATOR_SHARE = 0.01
QUANTITIES = ("catalog_contribution", "endogenous_gap", "exogenous_gap")


def bootstrap_resample_indices(instance_count, resample_count=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """[resample, draw] instance indices shared by every quantity and cell, so all intervals are paired."""
    generator = np.random.default_rng(seed)
    return generator.integers(0, instance_count, size=(resample_count, instance_count))


def paired_interval(values_by_instance, resample_indices):
    """Mean over instances and its 95% percentile bootstrap interval."""
    resampled_means = values_by_instance[resample_indices].mean(axis=1)
    lower, upper = np.percentile(resampled_means, [2.5, 97.5])
    return float(values_by_instance.mean()), float(lower), float(upper)


def has_small_denominator(status_quo_mean_loss, no_patch_mean_loss):
    return status_quo_mean_loss < SMALL_DENOMINATOR_SHARE * no_patch_mean_loss


def is_satisfied(point, lower, status_quo_mean_loss, is_small_denominator):
    """A cell satisfies a quantity when its interval excludes zero and the effect is material."""
    if is_small_denominator:
        return False
    return lower > 0 and point >= MATERIALITY_SHARE * status_quo_mean_loss


def has_adjacent_satisfied_pair(satisfied_by_cost_level):
    """True when two neighbouring development-cost levels both satisfy."""
    for level_index in range(len(satisfied_by_cost_level) - 1):
        if satisfied_by_cost_level[level_index] and satisfied_by_cost_level[level_index + 1]:
            return True
    return False


def holding_delay_capacity_levels(satisfied, cost_levels, adoption_shares, listing_delays, capacities):
    """(L, K) levels at which every adoption share has two adjacent satisfying cost levels.

    ``satisfied`` maps (cost level, adoption share, listing delay, capacity) to a bool. The
    quantity holds at a rationality level when this list is non-empty.
    """
    holding_levels = []
    for listing_delay in listing_delays:
        for capacity in capacities:
            holds_for_every_share = True
            for adoption_share in adoption_shares:
                satisfied_by_cost_level = []
                for cost_level in cost_levels:
                    satisfied_by_cost_level.append(satisfied[(cost_level, adoption_share, listing_delay, capacity)])
                if not has_adjacent_satisfied_pair(satisfied_by_cost_level):
                    holds_for_every_share = False
            if holds_for_every_share:
                holding_levels.append((listing_delay, capacity))
    return holding_levels


def classify_round_one(holds):
    """Outcome A, B or C from ``holds[(quantity, rationality)] -> bool``."""
    if holds[("catalog_contribution", math.inf)] and holds[("catalog_contribution", 4.0)]:
        return "A"
    if any(holds[(quantity, math.inf)] for quantity in QUANTITIES):
        return "B"
    return "C"
