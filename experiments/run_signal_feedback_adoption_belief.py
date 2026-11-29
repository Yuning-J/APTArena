"""Describe how the evidence-first versus score-first loss gap moves with the attacker's believed adoption share.

ADOPTION_BELIEF_SPEC.md. A descriptive supplement to RESPONSE_FLIP_SPEC.md v7.1: it reuses that
specification's registered configuration, instances and bootstrap, adds no test and changes no
verdict. Run from the repository root:

    python -m experiments.run_signal_feedback_adoption_belief --output-dir /path/to/new/directory

Add --pilot to run on the ten pilot seeds instead of the registered instances.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.run_signal_feedback_response_flip import (
    BOOTSTRAP_RESAMPLES, PILOT_SEEDS, REGISTERED, SEEDS, configured_instance,
)
from signal_feedback.adoption_belief import (
    BELIEF_RULES, EVIDENCE_FIRST, MARGINS, SCORE_FIRST, belief_outcomes, evidence_first_minus_score_first,
    sign_changes,
)
from signal_feedback.policy_boundary_decision import interval_record, resample_weights
from signal_feedback.response_flip_decision import BOOTSTRAP_SEED, FLIP_TESTS

SPECIFICATION = "ADOPTION_BELIEF_SPEC.md v1, descriptive supplement to freeze/signal-feedback-spec-v7.1"
RESULTS_DIRECTORY = Path(__file__).resolve().parents[1] / "docs/signal_feedback/results"
SEALED_SUMMARY = RESULTS_DIRECTORY / "response_flip_summary.json"
SEALED_CHECKSUMS = RESULTS_DIRECTORY / "response_flip_outputs.sha256"
ENDPOINT_TOLERANCE = 1e-9
MARGIN_IDENTITY_TOLERANCE = 1e-6
BELIEVED_SHARES = (
    0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
)
RULE_LABELS = ("score_first", "evidence_first")
INTERVAL_FIELDS = ("point", "lower", "upper")


@dataclass(frozen=True)
class InstanceTask:
    seed: int
    cost_steps: tuple


def instance_task_outcomes(task):
    """BeliefOutcomes of one seed at each cost step, in the registered configuration."""
    instance = configured_instance(task.seed, REGISTERED)
    outcomes_by_cost = []
    for cost_step in task.cost_steps:
        outcomes_by_cost.append(
            belief_outcomes(
                instance, REGISTERED.capacity, REGISTERED.listing_delay, REGISTERED.rationality, cost_step,
                BELIEVED_SHARES,
            ),
        )
    return outcomes_by_cost


def compute_outcomes(seeds, cost_steps, workers):
    """losses [cost, instance, believed share, rule] and margins [cost, instance, rule, margin]."""
    tasks = []
    for seed in seeds:
        tasks.append(InstanceTask(seed, cost_steps))

    losses = np.empty((len(cost_steps), len(seeds), len(BELIEVED_SHARES), len(BELIEF_RULES)))
    margins = np.empty((len(cost_steps), len(seeds), len(BELIEF_RULES), len(MARGINS)))
    with Pool(workers) as pool:
        for instance_index, outcomes_by_cost in enumerate(pool.imap(instance_task_outcomes, tasks, chunksize=8)):
            for cost_index, outcomes in enumerate(outcomes_by_cost):
                losses[cost_index, instance_index] = outcomes.losses
                margins[cost_index, instance_index] = outcomes.margins
    return losses, margins


def curve_records(differences, weights):
    """One record per believed share: the mean evidence-first minus score-first loss with its interval."""
    records = []
    for share_index, believed_share in enumerate(BELIEVED_SHARES):
        record = {"believed_share": believed_share}
        record.update(interval_record(differences[:, share_index], weights))
        records.append(record)
    return records


def sign_change_record(differences, weights):
    """Where the mean curve changes sign, and how that varies over the bootstrap resamples."""
    mean_curve = differences.mean(axis=0)
    resampled_curves = weights @ differences

    first_changes = []
    resamples_by_change_count = {}
    for resampled_curve in resampled_curves:
        changes = sign_changes(BELIEVED_SHARES, resampled_curve)
        change_count = len(changes)
        resamples_by_change_count[change_count] = resamples_by_change_count.get(change_count, 0) + 1
        if changes:
            first_changes.append(changes[0])

    record = {
        "believed_shares_at_sign_changes": sign_changes(BELIEVED_SHARES, mean_curve),
        "resamples_by_number_of_sign_changes": dict(sorted(resamples_by_change_count.items())),
        "first_sign_change_interval": None,
    }
    if first_changes:
        lower, upper = np.percentile(first_changes, [2.5, 97.5])
        record["first_sign_change_interval"] = {
            "lower": float(lower), "upper": float(upper), "resamples_with_a_sign_change": len(first_changes),
        }
    return record


def margin_records(margins, losses, weights):
    """Intervals of each rule's margins, of their evidence-first minus score-first difference, and the identity check."""
    record = {"rules": {}, "evidence_first_minus_score_first": {}}
    for rule_index, rule_label in enumerate(RULE_LABELS):
        rule_record = {}
        for margin_index, margin_label in enumerate(MARGINS):
            rule_record[margin_label] = interval_record(margins[:, rule_index, margin_index], weights)
        rule_record["total"] = interval_record(margins[:, rule_index].sum(axis=1), weights)
        record["rules"][rule_label] = rule_record

    margin_differences = evidence_first_minus_score_first(np.swapaxes(margins, 1, 2))
    for margin_index, margin_label in enumerate(MARGINS):
        record["evidence_first_minus_score_first"][margin_label] = interval_record(
            margin_differences[:, margin_index], weights,
        )
    record["evidence_first_minus_score_first"]["total"] = interval_record(margin_differences.sum(axis=1), weights)

    loss_changes = losses[:, -1, :] - losses[:, 0, :]
    record["largest_gap_between_margins_and_loss_change"] = float(np.abs(margins.sum(axis=2) - loss_changes).max())
    return record


def verified_sealed_summary(summary_path, checksums_path):
    """The sealed summary, after checking the file against the digest its checksum list records for it."""
    recorded_digest = None
    for line in checksums_path.read_text().splitlines():
        digest, recorded_path = line.split(maxsplit=1)
        if Path(recorded_path).name == summary_path.name:
            recorded_digest = digest
    if recorded_digest is None:
        raise ValueError(f"{checksums_path} records no digest for {summary_path.name}")
    if sha256_of(summary_path) != recorded_digest:
        raise ValueError(f"{summary_path} does not match the digest recorded in {checksums_path}")
    return json.loads(summary_path.read_text())


def sealed_endpoint_record(cost_step):
    """The sealed replay and policy-specific gaps at one cost step of the registered configuration."""
    sealed_summary = verified_sealed_summary(SEALED_SUMMARY, SEALED_CHECKSUMS)
    for level in sealed_summary["registered"]["cost_levels"]:
        if level["cost_step"] == cost_step:
            return {"replay": level["common_response_difference"], "policy_specific": level["own_response_difference"]}
    raise KeyError(cost_step)


def largest_endpoint_deviation(curve, cost_step):
    """Largest absolute gap between the curve's two ends and the sealed replay and policy-specific intervals."""
    sealed = sealed_endpoint_record(cost_step)
    largest_deviation = 0.0
    for curve_record, sealed_record in ((curve[0], sealed["replay"]), (curve[-1], sealed["policy_specific"])):
        for field in INTERVAL_FIELDS:
            largest_deviation = max(largest_deviation, abs(curve_record[field] - sealed_record[field]))
    return largest_deviation


def build_summary(seeds, cost_steps, losses, margins, is_pilot):
    weights = resample_weights(len(seeds), BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    cost_levels = []
    for cost_index, cost_step in enumerate(cost_steps):
        differences = evidence_first_minus_score_first(losses[cost_index])
        curve = curve_records(differences, weights)
        level = {
            "cost_step": cost_step,
            "curve": curve,
            "sign_changes": sign_change_record(differences, weights),
            "margins": margin_records(margins[cost_index], losses[cost_index], weights),
        }
        if not is_pilot:
            level["largest_deviation_from_sealed_endpoints"] = largest_endpoint_deviation(curve, cost_step)
        cost_levels.append(level)

    return {
        "specification": SPECIFICATION,
        "seeds": [seeds[0], seeds[-1]],
        "pilot": is_pilot,
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "configuration": {
            "score_quality": REGISTERED.quality, "capacity": "inf", "actual_adoption_share": REGISTERED.adoption_share,
            "listing_delay": REGISTERED.listing_delay, "rationality": REGISTERED.rationality,
        },
        "believed_shares": list(BELIEVED_SHARES),
        "rules": list(RULE_LABELS),
        "margins": list(MARGINS),
        "difference": "evidence-first minus score-first loss; positive favors score-first",
        "cost_levels": cost_levels,
    }


def correctness_failures(summary):
    """Descriptions of every correctness check of ADOPTION_BELIEF_SPEC.md section 5 the summary fails.

    A value that is not a number fails its check.
    """
    failures = []
    for level in summary["cost_levels"]:
        identity_gap = level["margins"]["largest_gap_between_margins_and_loss_change"]
        if not identity_gap <= MARGIN_IDENTITY_TOLERANCE:
            failures.append(f"cost step {level['cost_step']}: margins miss the loss change by {identity_gap}")
        if summary["pilot"]:
            continue
        endpoint_deviation = level["largest_deviation_from_sealed_endpoints"]
        if not endpoint_deviation <= ENDPOINT_TOLERANCE:
            failures.append(f"cost step {level['cost_step']}: endpoints miss the sealed values by {endpoint_deviation}")
    return failures


def registered_cost_steps():
    """The cost steps of the three registered tests of RESPONSE_FLIP_SPEC.md, in their order."""
    cost_steps = []
    for test in FLIP_TESTS:
        cost_steps.append(test.cost_step)
    return tuple(cost_steps)


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Describe the loss gap along the attacker's believed adoption share.")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the arrays and the summary")
    parser.add_argument("--pilot", action="store_true", help="use the ten pilot seeds")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    seeds = PILOT_SEEDS if arguments.pilot else SEEDS
    cost_steps = registered_cost_steps()
    if arguments.output_dir.exists():
        raise FileExistsError(arguments.output_dir)

    losses, margins = compute_outcomes(seeds, cost_steps, arguments.workers)
    summary = build_summary(seeds, cost_steps, losses, margins, arguments.pilot)
    failures = correctness_failures(summary)
    if failures:
        raise ValueError("correctness checks failed, nothing written: " + "; ".join(failures))

    arguments.output_dir.mkdir(parents=True)
    arrays_path = arguments.output_dir / "adoption_belief_outcomes.npz"
    np.savez_compressed(arrays_path, losses=losses, margins=margins, cost_steps=np.array(cost_steps), seeds=np.array(seeds))
    summary_path = arguments.output_dir / "adoption_belief_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    checksum_lines = []
    for path in (arrays_path, summary_path):
        checksum_lines.append(f"{sha256_of(path)}  {path.name}")
    (arguments.output_dir / "adoption_belief_outputs.sha256").write_text("\n".join(checksum_lines) + "\n")
    print("\n".join(checksum_lines))


if __name__ == "__main__":
    main()
