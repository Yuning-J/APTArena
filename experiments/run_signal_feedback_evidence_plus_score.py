"""Repeat the replay comparison with the evidence tier that repairs listed vulnerabilities in score order.

EVIDENCE_PLUS_SCORE_SPEC.md. A descriptive supplement to RESPONSE_FLIP_SPEC.md v7.1 on fresh
instances: the registered configuration, with evidence-plus-score set against score-first next
to proportional evidence-first against score-first. It adds no test and changes no verdict.

Run from the repository root:

    python -m experiments.run_signal_feedback_evidence_plus_score --output-dir /path/to/new/directory
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.run_signal_feedback_empirical_shares import gap_record
from experiments.run_signal_feedback_response_flip import REGISTERED, configured_instance
from signal_feedback.attacker_response import PlanTable, attacker_response
from signal_feedback.experiment_axes import development_cost_multiplier
from signal_feedback.instances import HORIZON, STATUS_QUO_POLICY
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, own_calendar_losses,
)
from signal_feedback.policy_boundary_decision import has_small_denominator, resample_weights

SPECIFICATION = "EVIDENCE_PLUS_SCORE_SPEC.md v1, descriptive supplement to freeze/signal-feedback-spec-v7.1"
SEEDS = tuple(range(88000, 88800))
PILOT_SEEDS = tuple(range(89400, 89410))
COST_STEPS = tuple(range(-12, 9))
FULL_ADOPTION = 1.0
GAPS = (
    "evidence_first_minus_score_first_replay", "evidence_first_minus_score_first_policy_specific",
    "evidence_plus_score_minus_score_first_replay", "evidence_plus_score_minus_score_first_policy_specific",
    "evidence_plus_score_minus_evidence_first_policy_specific",
)


@dataclass(frozen=True)
class InstanceGaps:
    """One instance at every cost step.

    gaps: [cost, gap] ordered as GAPS.
    status_quo_losses, developed_share: [cost], both under the status-quo response.
    no_patch_loss: loss with no patching and development at publication for every vulnerability.
    """

    gaps: np.ndarray
    status_quo_losses: np.ndarray
    developed_share: np.ndarray
    no_patch_loss: float


def instance_gaps(seed):
    instance = configured_instance(seed, REGISTERED)
    periods_by_plan = development_period_matrix(instance, REGISTERED.capacity)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, REGISTERED.listing_delay)
    developed_by_plan = (periods_by_plan < HORIZON).sum(axis=1)

    status_quo_losses = own_calendar_losses(instance, periods_by_plan, listing_by_plan, STATUS_QUO_POLICY, FULL_ADOPTION)
    score_first_losses = own_calendar_losses(instance, periods_by_plan, listing_by_plan, 0.0, FULL_ADOPTION)
    evidence_first_losses = own_calendar_losses(instance, periods_by_plan, listing_by_plan, 1.0, FULL_ADOPTION)
    evidence_plus_score_losses = own_calendar_losses(
        instance, periods_by_plan, listing_by_plan, 1.0, FULL_ADOPTION, ranks_listed_by_score=True,
    )

    gaps = np.empty((len(COST_STEPS), len(GAPS)))
    status_quo_loss_by_cost = np.empty(len(COST_STEPS))
    developed_share = np.empty(len(COST_STEPS))
    for cost_index, cost_step in enumerate(COST_STEPS):
        plan_costs = development_costs(instance, periods_by_plan, development_cost_multiplier(cost_step))
        responses = []
        for losses in (status_quo_losses, score_first_losses, evidence_first_losses, evidence_plus_score_losses):
            responses.append(
                attacker_response(PlanTable(losses - plan_costs, losses), REGISTERED.rationality, instance.value_unit),
            )
        to_status_quo, to_score_first, to_evidence_first, to_evidence_plus_score = responses

        score_first_own = np.dot(to_score_first, score_first_losses)
        evidence_first_own = np.dot(to_evidence_first, evidence_first_losses)
        evidence_plus_score_own = np.dot(to_evidence_plus_score, evidence_plus_score_losses)
        gaps[cost_index] = (
            np.dot(to_status_quo, evidence_first_losses - score_first_losses),
            evidence_first_own - score_first_own,
            np.dot(to_status_quo, evidence_plus_score_losses - score_first_losses),
            evidence_plus_score_own - score_first_own,
            evidence_plus_score_own - evidence_first_own,
        )
        status_quo_loss_by_cost[cost_index] = np.dot(to_status_quo, status_quo_losses)
        developed_share[cost_index] = np.dot(to_status_quo, developed_by_plan) / instance.vulnerability_count
    return InstanceGaps(gaps, status_quo_loss_by_cost, developed_share, instance.vulnerability_count * instance.value_unit)


def cost_level_records(gaps_by_instance, weights):
    """One record per cost step from the InstanceGaps of every instance."""
    instance_count = len(gaps_by_instance)
    gaps = np.empty((instance_count, len(COST_STEPS), len(GAPS)))
    status_quo_losses = np.empty((instance_count, len(COST_STEPS)))
    developed_share = np.empty((instance_count, len(COST_STEPS)))
    no_patch_losses = np.empty(instance_count)
    for instance_index, instance_record in enumerate(gaps_by_instance):
        gaps[instance_index] = instance_record.gaps
        status_quo_losses[instance_index] = instance_record.status_quo_losses
        developed_share[instance_index] = instance_record.developed_share
        no_patch_losses[instance_index] = instance_record.no_patch_loss
    no_patch_mean_loss = float(no_patch_losses.mean())

    records = []
    for cost_index, cost_step in enumerate(COST_STEPS):
        status_quo_mean_loss = float(status_quo_losses[:, cost_index].mean())
        is_small = bool(has_small_denominator(status_quo_mean_loss, no_patch_mean_loss))
        record = {
            "cost_step": cost_step,
            "relative_cost": 2 ** (cost_step / 4),
            "status_quo_mean_loss": status_quo_mean_loss,
            "small_denominator": is_small,
            "developed_share_under_status_quo": float(developed_share[:, cost_index].mean()),
        }
        for gap_index, gap_name in enumerate(GAPS):
            record[gap_name] = gap_record(gaps[:, cost_index, gap_index], status_quo_mean_loss, is_small, weights)
        records.append(record)
    return records


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Repeat the replay comparison with evidence-plus-score.")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the summary")
    parser.add_argument("--pilot", action="store_true", help="use the ten pilot seeds")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    seeds = PILOT_SEEDS if arguments.pilot else SEEDS
    if arguments.output_dir.exists():
        raise FileExistsError(arguments.output_dir)
    with Pool(arguments.workers) as pool:
        gaps_by_instance = list(pool.imap(instance_gaps, seeds, chunksize=8))

    summary = {
        "specification": SPECIFICATION,
        "pilot": arguments.pilot,
        "seeds": [seeds[0], seeds[-1]],
        "gaps": "first rule's loss minus second rule's loss; negative favors the first rule",
        "cost_levels": cost_level_records(gaps_by_instance, resample_weights(len(seeds))),
    }
    arguments.output_dir.mkdir(parents=True)
    summary_path = arguments.output_dir / "evidence_plus_score_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    checksum_line = f"{sha256_of(summary_path)}  {summary_path.name}"
    (arguments.output_dir / "evidence_plus_score_outputs.sha256").write_text(checksum_line + "\n")
    print(checksum_line)


if __name__ == "__main__":
    main()
