"""Registered tests, reversal locations and the verdict of POLICY_BOUNDARY_SPEC.md sections 5 and 6.

Loss arrays here are [quality, adoption share, capacity, listing delay, cost, instance,
rationality], with the cost axis in ascending order and described by GridAxes.
"""

from dataclasses import dataclass

import numpy as np

from signal_feedback.experiment_axes import COST_STEPS_PER_DOUBLING, capacity_label
from signal_feedback.round_one_decision import MATERIALITY_SHARE, has_small_denominator

BOOTSTRAP_RESAMPLES = 5_000
BOOTSTRAP_SEED = 20261129
VERDICT_CONFIRMED = "确认"
VERDICT_PARTLY_CONFIRMED = "部分确认"
VERDICT_NOT_CONFIRMED = "未确认"
WORDING_REVERSES = "策略性回应翻转了这一处的规则优劣"
WORDING_RESIZES = "策略性回应改变了差值的大小，没有改变方向"
WORDING_RESIZES_WITH_POINT_DIRECTION = "策略性回应改变了差值的大小，两个差值的点估计方向相同"
WORDING_CHANGES_WITHOUT_CONFIRMED_REVERSAL = "策略性回应改变了差值，规则优劣是否翻转未获确认"
WORDING_NO_EFFECT = "没有发现策略性回应的影响"


@dataclass(frozen=True)
class GridAxes:
    """Values along the leading axes of a loss array; ``cost_steps`` are the integers k of F = F_0 · 2^(k/4)."""

    qualities: tuple
    adoption_shares: tuple
    capacities: tuple
    listing_delays: tuple
    cost_steps: tuple
    rationality_levels: tuple


@dataclass(frozen=True)
class RegisteredTest:
    """One test of section 5: the sign expected of evidence-first minus score-first loss in its cells."""

    label: str
    quality: float
    cost_steps: tuple
    expected_sign: int


@dataclass(frozen=True)
class Setting:
    adoption_share: float
    listing_delay: int
    rationality: float


MAIN_TESTS = (
    RegisteredTest("C1", 1.00, (-8, -6, -4), 1),
    RegisteredTest("C2", 1.00, (2, 4), -1),
    RegisteredTest("C3a", 1.00, (-2,), 1),
    RegisteredTest("C3b", 0.55, (-2,), -1),
)
ORDERING_TESTS = (
    RegisteredTest("S1", 0.70, (-8,), 1),
    RegisteredTest("S2", 0.70, (0,), -1),
    RegisteredTest("S3", 1.00, (0,), 1),
    RegisteredTest("S4", 1.00, (2,), -1),
)


def resample_weights(instance_count, resample_count=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """[resample, instance] share of each resample's draws that fall on each instance.

    One set of weights serves every quantity and cell, so all intervals are paired.
    """
    drawn_instances = np.random.default_rng(seed).integers(0, instance_count, size=(resample_count, instance_count))
    weights = np.empty((resample_count, instance_count))
    for resample_index in range(resample_count):
        weights[resample_index] = np.bincount(drawn_instances[resample_index], minlength=instance_count)
    return weights / instance_count


def mean_interval(values_by_instance, weights):
    """Mean over instances and its 95% percentile bootstrap interval."""
    lower, upper = np.percentile(weights @ values_by_instance, [2.5, 97.5])
    return float(values_by_instance.mean()), float(lower), float(upper)


def interval_excludes_zero(lower, upper):
    return lower > 0 or upper < 0


def is_satisfied_in_direction(point, lower, upper, denominator, expected_sign, is_small_denominator):
    """Section 5's 'satisfied': the interval lies on the expected side of zero and the effect is material."""
    if is_small_denominator:
        return False
    lies_on_expected_side = lower > 0 if expected_sign > 0 else upper < 0
    return bool(lies_on_expected_side and abs(point) >= MATERIALITY_SHARE * denominator)


def mean_over_test_cells(values, axes, test, setting, capacity_indices):
    """Equal-weight mean of ``values`` over the test's cost levels and the given capacities.

    ``values`` is [quality, adoption share, capacity, listing delay, cost, ...]; trailing axes after
    the rationality axis are kept, so instance-level values give one number per instance.
    """
    quality_index = axes.qualities.index(test.quality)
    share_index = axes.adoption_shares.index(setting.adoption_share)
    delay_index = axes.listing_delays.index(setting.listing_delay)
    rationality_index = axes.rationality_levels.index(setting.rationality)
    total = 0.0
    for capacity_index in capacity_indices:
        for cost_step in test.cost_steps:
            cost_index = axes.cost_steps.index(cost_step)
            total = total + values[quality_index, share_index, capacity_index, delay_index, cost_index][
                ..., rationality_index,
            ]
    return total / (len(capacity_indices) * len(test.cost_steps))


def interval_record(values_by_instance, weights):
    point, lower, upper = mean_interval(values_by_instance, weights)
    return {"point": point, "lower": lower, "upper": upper}


def loss_difference_record(values_by_instance, denominator, no_patch_mean_loss, weights):
    """Interval of a mean loss difference with its share of the status-quo loss ``denominator``.

    The share is omitted when the denominator is small.
    """
    record = interval_record(values_by_instance, weights)
    is_small = bool(has_small_denominator(denominator, no_patch_mean_loss))
    record["denominator"] = float(denominator)
    record["small_denominator"] = is_small
    record["percent_of_status_quo"] = None if is_small else 100.0 * record["point"] / float(denominator)
    return record


def directed_record(values_by_instance, denominator, expected_sign, no_patch_mean_loss, weights):
    """A loss-difference record with the 'satisfied' flag for the expected direction."""
    record = loss_difference_record(values_by_instance, denominator, no_patch_mean_loss, weights)
    record["satisfied"] = is_satisfied_in_direction(
        record["point"], record["lower"], record["upper"], denominator, expected_sign, record["small_denominator"],
    )
    return record


def strategic_response_wording(own_response_record, common_response_record, response_part_record):
    """Section 5.3's fixed wording from the three intervals of one aggregate.

    A reversal needs both differences off zero with opposite signs. Otherwise the response part
    must be off zero for any effect to be reported, and the wording then says how far the two
    differences' directions are established: by both intervals, by the point estimates only, or
    not at all.
    """
    own_point = own_response_record["point"]
    common_point = common_response_record["point"]
    both_exclude_zero = (
        interval_excludes_zero(own_response_record["lower"], own_response_record["upper"])
        and interval_excludes_zero(common_response_record["lower"], common_response_record["upper"])
    )
    if both_exclude_zero and own_point * common_point < 0:
        return WORDING_REVERSES
    if not interval_excludes_zero(response_part_record["lower"], response_part_record["upper"]):
        return WORDING_NO_EFFECT
    if both_exclude_zero:
        return WORDING_RESIZES
    if own_point * common_point > 0:
        return WORDING_RESIZES_WITH_POINT_DIRECTION
    return WORDING_CHANGES_WITHOUT_CONFIRMED_REVERSAL


def evaluate_registered_test(
    test, own_response_differences, common_response_differences, status_quo_losses, axes, setting,
    no_patch_mean_loss, weights,
):
    """Record of one registered test: the capacity-averaged aggregate, each capacity, and the strategic part.

    The two difference arrays and ``status_quo_losses`` are [quality, adoption share, capacity,
    listing delay, cost, instance, rationality].
    """
    every_capacity = tuple(range(len(axes.capacities)))
    status_quo_mean_losses = status_quo_losses.mean(axis=5)
    record = {"label": test.label, "quality": test.quality, "cost_steps": list(test.cost_steps),
              "expected_sign": test.expected_sign}

    own_values = mean_over_test_cells(own_response_differences, axes, test, setting, every_capacity)
    common_values = mean_over_test_cells(common_response_differences, axes, test, setting, every_capacity)
    denominator = mean_over_test_cells(status_quo_mean_losses, axes, test, setting, every_capacity)
    record["own_response"] = directed_record(own_values, denominator, test.expected_sign, no_patch_mean_loss, weights)
    record["common_response"] = interval_record(common_values, weights)
    record["response_part"] = interval_record(own_values - common_values, weights)
    record["strategic_response_wording"] = strategic_response_wording(
        record["own_response"], record["common_response"], record["response_part"],
    )

    record["by_capacity"] = []
    for capacity_index, capacity in enumerate(axes.capacities):
        capacity_values = mean_over_test_cells(own_response_differences, axes, test, setting, (capacity_index,))
        capacity_denominator = mean_over_test_cells(status_quo_mean_losses, axes, test, setting, (capacity_index,))
        capacity_record = directed_record(
            capacity_values, capacity_denominator, test.expected_sign, no_patch_mean_loss, weights,
        )
        capacity_record["capacity"] = capacity_label(capacity)
        record["by_capacity"].append(capacity_record)
    return record


def classify_boundary(satisfied_by_label):
    """Section 5.1's verdict from {test label: satisfied} of C1, C2, C3a and C3b."""
    reverses_across_costs = satisfied_by_label["C1"] and satisfied_by_label["C2"]
    if not reverses_across_costs:
        return VERDICT_NOT_CONFIRMED
    if satisfied_by_label["C3a"] and satisfied_by_label["C3b"]:
        return VERDICT_CONFIRMED
    return VERDICT_PARTLY_CONFIRMED


def positive_to_negative_reversals(differences_by_cost):
    """[(index of the positive level, index of the negative level)] for each reversal, in cost order.

    A reversal is a positive difference followed, with only exact zeros in between, by a negative one.
    """
    reversals = []
    last_nonzero_index = None
    for cost_index, difference in enumerate(differences_by_cost):
        if difference == 0:
            continue
        if last_nonzero_index is not None and differences_by_cost[last_nonzero_index] > 0 and difference < 0:
            reversals.append((last_nonzero_index, cost_index))
        last_nonzero_index = cost_index
    return reversals


def reversal_category(differences_by_cost):
    """Section 6 item 2's label for a sequence of differences along the cost axis."""
    reversal_count = len(positive_to_negative_reversals(differences_by_cost))
    if reversal_count == 1:
        return "one_reversal"
    if reversal_count > 1:
        return "multiple_reversals"
    has_positive = any(difference > 0 for difference in differences_by_cost)
    has_negative = any(difference < 0 for difference in differences_by_cost)
    if has_positive and has_negative:
        return "only_negative_to_positive"
    if has_positive:
        return "all_positive"
    if has_negative:
        return "all_negative"
    return "all_zero"


def reversal_log_cost(differences_by_cost, cost_steps, positive_index, negative_index):
    """log2(F*/F_0) of one reversal.

    Adjacent levels are interpolated linearly in log cost. With exact zeros in between, the
    location is the middle of the zero levels in log cost: the level itself when there is one.
    """
    if negative_index - positive_index == 1:
        positive_difference = differences_by_cost[positive_index]
        negative_difference = differences_by_cost[negative_index]
        crossing_share = positive_difference / (positive_difference - negative_difference)
        crossing_step = cost_steps[positive_index] + crossing_share * (
            cost_steps[negative_index] - cost_steps[positive_index]
        )
    else:
        crossing_step = (cost_steps[positive_index + 1] + cost_steps[negative_index - 1]) / 2
    return crossing_step / COST_STEPS_PER_DOUBLING


def reversal_summary(differences_by_instance, cost_steps, weights):
    """Category, reversal intervals and the conditional bootstrap interval of the lowest-cost reversal.

    ``differences_by_instance`` is [instance, cost]. The bootstrap interval uses only the resamples
    that contain a positive-to-negative reversal, whose share is reported with it.
    """
    mean_differences = differences_by_instance.mean(axis=0)
    reversals = positive_to_negative_reversals(mean_differences)
    reversal_records = []
    for positive_index, negative_index in reversals:
        reversal_records.append({
            "positive_cost_step": cost_steps[positive_index],
            "negative_cost_step": cost_steps[negative_index],
            "zero_cost_steps": list(cost_steps[positive_index + 1:negative_index]),
            "log2_cost_ratio": reversal_log_cost(mean_differences, cost_steps, positive_index, negative_index),
        })

    resampled_differences = weights @ differences_by_instance
    resampled_log_costs = []
    for resampled_row in resampled_differences:
        resampled_reversals = positive_to_negative_reversals(resampled_row)
        if resampled_reversals:
            positive_index, negative_index = resampled_reversals[0]
            resampled_log_costs.append(reversal_log_cost(resampled_row, cost_steps, positive_index, negative_index))
    summary = {
        "category": reversal_category(mean_differences),
        "reversals": reversal_records,
        "resamples_with_reversal_share": len(resampled_log_costs) / len(resampled_differences),
        "conditional_log2_cost_ratio_interval": None,
    }
    if resampled_log_costs:
        lower, upper = np.percentile(resampled_log_costs, [2.5, 97.5])
        summary["conditional_log2_cost_ratio_interval"] = [float(lower), float(upper)]
    return summary
