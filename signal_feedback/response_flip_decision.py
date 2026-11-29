"""Registered tests, the verdict and the summaries of RESPONSE_FLIP_SPEC.md sections 4 and 5.

Every function takes the StackedOutcomes of one configuration. The denominator of a difference is
the status-quo policy's mean loss under the response to it, at the same cost step.
"""

from dataclasses import dataclass

from signal_feedback.policy_boundary_decision import directed_record, interval_record
from signal_feedback.response_flip import (
    EVIDENCE_FIRST, SCORE_FIRST, STATUS_QUO, common_response_differences, developed_count_differences,
    own_response_differences,
)

BOOTSTRAP_SEED = 20261130
VERDICT_FULLY_CONFIRMED = "完整确认"
VERDICT_FLIP_CONFIRMED = "确认翻转"
VERDICT_OPPOSITE_BUT_SMALL = "方向相反、幅度不足"
VERDICT_NOT_CONFIRMED = "未确认"
MECHANISM_CONFIRMED = "在中间成本档，攻击方面对证据优先时开发的漏洞更多"
MECHANISM_OPPOSITE = "开发数量的差别与预期方向相反"
MECHANISM_NOT_CONFIRMED = "没有确认开发数量的差别"


@dataclass(frozen=True)
class FlipTest:
    """One test of section 4: the signs expected of D and of D_共同 at one cost step."""

    label: str
    cost_step: int
    own_response_sign: int
    common_response_sign: int


FLIP_TESTS = (
    FlipTest("F1", -3, 1, -1),
    FlipTest("F2", -10, 1, 1),
    FlipTest("F3", 0, -1, -1),
)
MECHANISM_COST_STEP = -3


def flip_test_record(test, outcomes, common_response_index, no_patch_mean_loss, weights):
    """Record of one test: D and the common-response difference with their 'satisfied' flags, and N_差.

    The common response is the response to the policy at ``common_response_index``.
    """
    level_losses = outcomes.losses_at(test.cost_step)
    status_quo_mean_loss = level_losses[:, STATUS_QUO, STATUS_QUO].mean()
    own_record = directed_record(
        own_response_differences(level_losses), status_quo_mean_loss, test.own_response_sign, no_patch_mean_loss,
        weights,
    )
    common_record = directed_record(
        common_response_differences(level_losses, common_response_index), status_quo_mean_loss,
        test.common_response_sign, no_patch_mean_loss, weights,
    )
    return {
        "label": test.label,
        "cost_step": test.cost_step,
        "expected_own_response_sign": test.own_response_sign,
        "expected_common_response_sign": test.common_response_sign,
        "own_response": own_record,
        "common_response": common_record,
        "satisfied": own_record["satisfied"] and common_record["satisfied"],
        "developed_count_difference": interval_record(
            developed_count_differences(outcomes.developed_counts_at(test.cost_step)), weights,
        ),
    }


def classify_response_flip(records_by_label):
    """Section 4's verdict from the F1, F2 and F3 records."""
    flip_record = records_by_label["F1"]
    if flip_record["satisfied"]:
        if records_by_label["F2"]["satisfied"] and records_by_label["F3"]["satisfied"]:
            return VERDICT_FULLY_CONFIRMED
        return VERDICT_FLIP_CONFIRMED
    own_record = flip_record["own_response"]
    common_record = flip_record["common_response"]
    # With both intervals on their expected sides and an adequate denominator, F1 can only have
    # failed because a point estimate is below the materiality bar.
    if not own_record["small_denominator"] and own_record["lower"] > 0 and common_record["upper"] < 0:
        return VERDICT_OPPOSITE_BUT_SMALL
    return VERDICT_NOT_CONFIRMED


def flip_summary(outcomes, common_response_index, no_patch_mean_loss, weights):
    """F1 to F3 and the verdict they give, with the common response taken from one policy."""
    records = []
    records_by_label = {}
    for test in FLIP_TESTS:
        record = flip_test_record(test, outcomes, common_response_index, no_patch_mean_loss, weights)
        records.append(record)
        records_by_label[test.label] = record
    return {"tests": records, "verdict": classify_response_flip(records_by_label)}


def mechanism_wording(lower, upper):
    """Section 4.1's wording from the interval of the developed-count difference."""
    if lower > 0:
        return MECHANISM_CONFIRMED
    if upper < 0:
        return MECHANISM_OPPOSITE
    return MECHANISM_NOT_CONFIRMED


def mechanism_record(outcomes, weights):
    """M1: expected developed counts against the two end policies at MECHANISM_COST_STEP and their difference."""
    level_counts = outcomes.developed_counts_at(MECHANISM_COST_STEP)
    difference_record = interval_record(developed_count_differences(level_counts), weights)
    return {
        "cost_step": MECHANISM_COST_STEP,
        "developed_against_evidence_first": float(level_counts[:, EVIDENCE_FIRST].mean()),
        "developed_against_score_first": float(level_counts[:, SCORE_FIRST].mean()),
        "difference": difference_record,
        "wording": mechanism_wording(difference_record["lower"], difference_record["upper"]),
    }


def cost_level_record(outcomes, cost_step, weights):
    """Section 5's description of one cost step: D, D_共同 under the status-quo response, and N_差."""
    level_losses = outcomes.losses_at(cost_step)
    level_counts = outcomes.developed_counts_at(cost_step)
    return {
        "cost_step": cost_step,
        "status_quo_mean_loss": float(level_losses[:, STATUS_QUO, STATUS_QUO].mean()),
        "own_response_difference": interval_record(own_response_differences(level_losses), weights),
        "common_response_difference": interval_record(
            common_response_differences(level_losses, STATUS_QUO), weights,
        ),
        "developed_against_evidence_first": float(level_counts[:, EVIDENCE_FIRST].mean()),
        "developed_against_score_first": float(level_counts[:, SCORE_FIRST].mean()),
        "developed_count_difference": interval_record(developed_count_differences(level_counts), weights),
    }
