"""Repeat the two replay comparisons on instances whose attribute shares follow published vulnerability records.

EMPIRICAL_SHARES_SPEC.md. A descriptive supplement to RESPONSE_FLIP_SPEC.md v7.1 and
EXPLOIT_PREDICTION_SPEC.md v8: the registered configuration with two instance-generation shares
replaced by shares counted in public records, on fresh instances. It adds no test and changes no
verdict. Development costs, exposure counts and score quality stay synthetic.

Run from the repository root:

    python -m experiments.run_signal_feedback_empirical_shares --output-dir /path/to/new/directory
"""

import argparse
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.run_signal_feedback_exploit_prediction import REGISTERED, RULE_PROBABILITY
from experiments.run_signal_feedback_retraining import (
    CONCORDANCE_UNDER_OWN_ADOPTION, CONCORDANCE_WITH_FITTING_TARGET, POLICY_SPECIFIC_GAIN, REPLAY_GAIN, EvaluationTask,
    evaluation_measures, fit_every_round,
)
from signal_feedback import response_flip
from signal_feedback.exploit_prediction_decision import defined_mean_record
from signal_feedback.experiment_axes import NOISE_SCALE_BY_QUALITY
from signal_feedback.instances import generate_instance
from signal_feedback.policy_boundary_decision import has_small_denominator, interval_record, resample_weights
from signal_feedback.response_flip import (
    common_response_differences, cross_response_outcomes, own_response_differences,
)

SPECIFICATION = "EMPIRICAL_SHARES_SPEC.md v1, descriptive supplement to the v7.1 and v8 specifications"
# Shares counted among CVEs published 2021-04-14 to 2026-10-26; EMPIRICAL_SHARES_SPEC.md section 2.
INTERNET_FACING_SHARE = 0.74
AUTOMATABLE_SHARE = 0.23
FIT_SEEDS = tuple(range(86000, 86400))
EVALUATION_SEEDS = tuple(range(87000, 87800))
PILOT_FIT_SEEDS = tuple(range(89200, 89210))
PILOT_EVALUATION_SEEDS = tuple(range(89300, 89310))
COST_STEPS = tuple(range(-12, 9))
CONFIGURATION = dataclasses.replace(
    REGISTERED, label="empirical_shares", internet_facing_share=INTERNET_FACING_SHARE,
    automatable_share=AUTOMATABLE_SHARE, cost_steps=COST_STEPS, rules=(RULE_PROBABILITY,), has_extras=False,
)
FIRST_FIT = 0


@dataclass(frozen=True)
class InstanceMeasures:
    """One evaluation instance at every cost step.

    rule_gaps: [cost, 2] evidence-first minus score-first loss under replay and under policy-specific responses.
    developed_share: [cost] expected share of vulnerabilities developed under the status-quo response.
    prediction_measures: [cost, measure] of the probability-only rule, ordered as the retraining runner's MEASURES.
    status_quo_losses: [cost].
    no_patch_loss: loss with no patching and development at publication for every vulnerability.
    """

    rule_gaps: np.ndarray
    developed_share: np.ndarray
    prediction_measures: np.ndarray
    status_quo_losses: np.ndarray
    no_patch_loss: float


def instance_measures(task):
    """InstanceMeasures of one evaluation seed; ``task`` is the retraining runner's EvaluationTask."""
    configuration = task.configuration
    instance = generate_instance(
        task.seed, configuration.vulnerability_count, NOISE_SCALE_BY_QUALITY[configuration.quality],
        internet_facing_share=configuration.internet_facing_share, remedy_share=configuration.remedy_share,
        automatable_share=configuration.automatable_share,
    )
    outcomes = cross_response_outcomes(
        instance, configuration.capacity, configuration.adoption_share, configuration.listing_delay,
        configuration.rationality, configuration.cost_steps,
    )
    rule_gaps = np.stack(
        [common_response_differences(outcomes.losses, response_flip.STATUS_QUO), own_response_differences(outcomes.losses)],
        axis=1,
    )
    developed_share = outcomes.developed_counts[:, response_flip.STATUS_QUO] / instance.vulnerability_count
    prediction_measures, status_quo_losses = evaluation_measures(task)
    return InstanceMeasures(
        rule_gaps, developed_share, prediction_measures[:, FIRST_FIT], status_quo_losses,
        instance.vulnerability_count * instance.value_unit,
    )


def gap_record(values_by_instance, status_quo_mean_loss, is_small_denominator, weights):
    record = interval_record(values_by_instance, weights)
    record["percent_of_status_quo_loss"] = None if is_small_denominator else 100.0 * record["point"] / status_quo_mean_loss
    return record


def cost_level_records(measures_by_instance, weights):
    """One record per cost step from the InstanceMeasures of every evaluation instance."""
    instance_count = len(measures_by_instance)
    rule_gaps = np.empty((instance_count, len(COST_STEPS), 2))
    developed_share = np.empty((instance_count, len(COST_STEPS)))
    prediction_measures = np.empty((instance_count,) + measures_by_instance[0].prediction_measures.shape)
    status_quo_losses = np.empty((instance_count, len(COST_STEPS)))
    no_patch_losses = np.empty(instance_count)
    for instance_index, measures in enumerate(measures_by_instance):
        rule_gaps[instance_index] = measures.rule_gaps
        developed_share[instance_index] = measures.developed_share
        prediction_measures[instance_index] = measures.prediction_measures
        status_quo_losses[instance_index] = measures.status_quo_losses
        no_patch_losses[instance_index] = measures.no_patch_loss
    no_patch_mean_loss = float(no_patch_losses.mean())

    records = []
    for cost_index, cost_step in enumerate(COST_STEPS):
        status_quo_mean_loss = float(status_quo_losses[:, cost_index].mean())
        is_small = bool(has_small_denominator(status_quo_mean_loss, no_patch_mean_loss))
        prediction = prediction_measures[:, cost_index]
        records.append({
            "cost_step": cost_step,
            "relative_cost": 2 ** (cost_step / 4),
            "status_quo_mean_loss": status_quo_mean_loss,
            "small_denominator": is_small,
            "developed_share_under_status_quo": float(developed_share[:, cost_index].mean()),
            "evidence_first_minus_score_first": {
                "replay": gap_record(rule_gaps[:, cost_index, 0], status_quo_mean_loss, is_small, weights),
                "policy_specific": gap_record(rule_gaps[:, cost_index, 1], status_quo_mean_loss, is_small, weights),
            },
            "probability_only_gain_over_score_first": {
                "replay": gap_record(prediction[:, REPLAY_GAIN], status_quo_mean_loss, is_small, weights),
                "policy_specific": gap_record(prediction[:, POLICY_SPECIFIC_GAIN], status_quo_mean_loss, is_small, weights),
            },
            "predictor_concordance_with_fitting_target": defined_mean_record(
                prediction[:, CONCORDANCE_WITH_FITTING_TARGET], weights,
            ),
            "predictor_concordance_under_own_adoption": defined_mean_record(
                prediction[:, CONCORDANCE_UNDER_OWN_ADOPTION], weights,
            ),
        })
    return records


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Repeat the replay comparisons with attribute shares from public records.")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the summary")
    parser.add_argument("--pilot", action="store_true", help="use the ten pilot seeds of each kind")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    fit_seeds = PILOT_FIT_SEEDS if arguments.pilot else FIT_SEEDS
    evaluation_seeds = PILOT_EVALUATION_SEEDS if arguments.pilot else EVALUATION_SEEDS
    if arguments.output_dir.exists():
        raise FileExistsError(arguments.output_dir)

    with Pool(arguments.workers) as pool:
        scorers_by_round = fit_every_round(CONFIGURATION, fit_seeds, FIRST_FIT, pool)
        tasks = []
        for seed in evaluation_seeds:
            tasks.append(EvaluationTask(seed, CONFIGURATION, scorers_by_round))
        measures_by_instance = list(pool.imap(instance_measures, tasks, chunksize=4))

    summary = {
        "specification": SPECIFICATION,
        "pilot": arguments.pilot,
        "fit_seeds": [fit_seeds[0], fit_seeds[-1]],
        "evaluation_seeds": [evaluation_seeds[0], evaluation_seeds[-1]],
        "instance_shares": {"internet_facing": INTERNET_FACING_SHARE, "automatable": AUTOMATABLE_SHARE},
        "gaps": "evidence-first minus score-first loss (positive favors score-first); "
                "gain of probability-only over score-first (positive favors probability-only)",
        "intervals": "pointwise 95% bootstrap over evaluation instances, conditional on the fitted scorer",
        "cost_levels": cost_level_records(measures_by_instance, resample_weights(len(evaluation_seeds))),
    }
    arguments.output_dir.mkdir(parents=True)
    summary_path = arguments.output_dir / "empirical_shares_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    checksum_line = f"{sha256_of(summary_path)}  {summary_path.name}"
    (arguments.output_dir / "empirical_shares_outputs.sha256").write_text(checksum_line + "\n")
    print(checksum_line)


if __name__ == "__main__":
    main()
