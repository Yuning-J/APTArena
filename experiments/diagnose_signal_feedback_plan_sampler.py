"""Check that the plan sampler has converged on the exploratory larger instances.

For every instance, cost and target policy, half of the chains start from the empty plan and
half from the plan that develops everything. Split R-hat and the effective sample size are
computed for two quantities per draw: the defender loss under the target policy and the number
of vulnerabilities developed. The two loss gaps are recomputed from these chains so that they
can be set against the gaps of experiments.explore_signal_feedback_large_instances, whose
chains start from uniformly drawn plans.

Exploratory, on the same seeds as that script. Run from the repository root:

    python -m experiments.diagnose_signal_feedback_plan_sampler --vulnerability-count 32 --output /path/to/diagnostics.json
"""

import argparse
import json
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.explore_signal_feedback_large_instances import (
    BURN_IN_SWEEPS, CHAIN_COUNT, COST_STEPS, EVIDENCE_FIRST, EXPLORATION_SEEDS, LISTING_DELAY, RATIONALITY,
    SAMPLE_SWEEPS, SCORE_FIRST, SCORE_QUALITY,
)
from signal_feedback.chain_diagnostics import effective_sample_size, split_r_hat
from signal_feedback.experiment_axes import NOISE_SCALE_BY_QUALITY, development_cost_multiplier
from signal_feedback.instances import STATUS_QUO_POLICY, generate_instance
from signal_feedback.plan_sampling import plan_losses, sample_plan_chains

TARGET_POLICIES = (STATUS_QUO_POLICY, EVIDENCE_FIRST, SCORE_FIRST)
DIAGNOSED_QUANTITIES = ("loss_under_target", "developed_count")
SAMPLER_SEED_OFFSET = 2_000_000


@dataclass(frozen=True)
class DiagnosticTask:
    seed: int
    vulnerability_count: int
    burn_in_sweeps: int
    sample_sweeps: int


@dataclass(frozen=True)
class InstanceDiagnostics:
    """One instance at every cost step.

    r_hats, sample_sizes: [cost, target policy, diagnosed quantity].
    gaps: [cost, 2] evidence-first minus score-first loss under replay and under policy-specific responses.
    seconds: wall-clock time spent on the instance.
    """

    r_hats: np.ndarray
    sample_sizes: np.ndarray
    gaps: np.ndarray
    seconds: float


def dispersed_starts(vulnerability_count):
    """[chain, vulnerability] starting plans: the first half of the chains empty, the second half complete."""
    starts = np.zeros((CHAIN_COUNT, vulnerability_count), dtype=bool)
    starts[CHAIN_COUNT // 2:] = True
    return starts


def losses_by_draw(instance, samples, policy):
    """[sweep, chain] defender loss under ``policy`` of every sampled plan."""
    sweep_count, chain_count, vulnerability_count = samples.shape
    pooled = samples.reshape(sweep_count * chain_count, vulnerability_count)
    return plan_losses(instance, pooled, LISTING_DELAY, policy).reshape(sweep_count, chain_count)


def instance_diagnostics(task):
    started = time.perf_counter()
    instance = generate_instance(
        task.seed, vulnerability_count=task.vulnerability_count, score_noise_scale=NOISE_SCALE_BY_QUALITY[SCORE_QUALITY],
    )
    generator = np.random.default_rng(SAMPLER_SEED_OFFSET + task.seed)
    starts = dispersed_starts(task.vulnerability_count)

    r_hats = np.empty((len(COST_STEPS), len(TARGET_POLICIES), len(DIAGNOSED_QUANTITIES)))
    sample_sizes = np.empty_like(r_hats)
    gaps = np.empty((len(COST_STEPS), 2))
    for cost_index, cost_step in enumerate(COST_STEPS):
        cost_multiplier = development_cost_multiplier(cost_step)
        samples_by_policy = {}
        for policy_index, policy in enumerate(TARGET_POLICIES):
            samples = sample_plan_chains(
                instance, LISTING_DELAY, RATIONALITY, cost_multiplier, policy, starts, task.burn_in_sweeps,
                task.sample_sweeps, generator,
            )
            samples_by_policy[policy] = samples
            traces = (losses_by_draw(instance, samples, policy), samples.sum(axis=2).astype(float))
            for quantity_index, trace in enumerate(traces):
                r_hats[cost_index, policy_index, quantity_index] = split_r_hat(trace)
                sample_sizes[cost_index, policy_index, quantity_index] = effective_sample_size(trace)

        status_quo_samples = samples_by_policy[STATUS_QUO_POLICY]
        gaps[cost_index, 0] = (
            losses_by_draw(instance, status_quo_samples, EVIDENCE_FIRST)
            - losses_by_draw(instance, status_quo_samples, SCORE_FIRST)
        ).mean()
        gaps[cost_index, 1] = (
            losses_by_draw(instance, samples_by_policy[EVIDENCE_FIRST], EVIDENCE_FIRST).mean()
            - losses_by_draw(instance, samples_by_policy[SCORE_FIRST], SCORE_FIRST).mean()
        )
    return InstanceDiagnostics(r_hats, sample_sizes, gaps, time.perf_counter() - started)


def quantity_record(r_hats, sample_sizes):
    """Summary over instances and target policies of one diagnosed quantity at one cost."""
    is_finite = np.isfinite(r_hats)
    finite_r_hats = r_hats[is_finite]
    return {
        "chains_diagnosed": int(r_hats.size),
        "r_hat_not_finite": int((~is_finite).sum()),
        "share_r_hat_at_most_1.05": float((finite_r_hats <= 1.05).sum() / r_hats.size),
        "share_r_hat_at_most_1.10": float((finite_r_hats <= 1.10).sum() / r_hats.size),
        "median_r_hat": float(np.median(finite_r_hats)),
        "largest_finite_r_hat": float(finite_r_hats.max()),
        "median_effective_sample_size": float(np.median(sample_sizes)),
        "fifth_percentile_effective_sample_size": float(np.percentile(sample_sizes, 5)),
    }


def archived_gaps_by_cost(summary_path):
    """{cost step: (replay gap, policy-specific gap)} point estimates of an archived exploration summary."""
    gaps = {}
    for level in json.loads(summary_path.read_text())["sampled"]:
        gaps[level["cost_step"]] = (level["replay_gap"]["point"], level["policy_specific_gap"]["point"])
    return gaps


def main():
    parser = argparse.ArgumentParser(description="Check the convergence of the plan sampler on larger instances.")
    parser.add_argument("--vulnerability-count", type=int, required=True)
    parser.add_argument("--instances", type=int, default=60)
    parser.add_argument("--burn-in-sweeps", type=int, default=BURN_IN_SWEEPS)
    parser.add_argument("--sample-sweeps", type=int, default=SAMPLE_SWEEPS)
    parser.add_argument("--compare", type=Path, help="archived exploration summary to set the gaps against")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True, help="path for the diagnostics JSON")
    arguments = parser.parse_args()

    seeds = EXPLORATION_SEEDS[:arguments.instances]
    tasks = []
    for seed in seeds:
        tasks.append(DiagnosticTask(seed, arguments.vulnerability_count, arguments.burn_in_sweeps, arguments.sample_sweeps))
    with Pool(arguments.workers) as pool:
        diagnostics_by_instance = list(pool.imap(instance_diagnostics, tasks))

    r_hats = np.empty((len(seeds), len(COST_STEPS), len(TARGET_POLICIES), len(DIAGNOSED_QUANTITIES)))
    sample_sizes = np.empty_like(r_hats)
    gaps = np.empty((len(seeds), len(COST_STEPS), 2))
    seconds = np.empty(len(seeds))
    for instance_index, diagnostics in enumerate(diagnostics_by_instance):
        r_hats[instance_index] = diagnostics.r_hats
        sample_sizes[instance_index] = diagnostics.sample_sizes
        gaps[instance_index] = diagnostics.gaps
        seconds[instance_index] = diagnostics.seconds

    archived_gaps = archived_gaps_by_cost(arguments.compare) if arguments.compare else {}
    cost_levels = []
    for cost_index, cost_step in enumerate(COST_STEPS):
        level = {
            "cost_step": cost_step,
            "relative_cost": 2 ** (cost_step / 4),
            "replay_gap": float(gaps[:, cost_index, 0].mean()),
            "policy_specific_gap": float(gaps[:, cost_index, 1].mean()),
        }
        for quantity_index, quantity in enumerate(DIAGNOSED_QUANTITIES):
            level[quantity] = quantity_record(
                r_hats[:, cost_index, :, quantity_index], sample_sizes[:, cost_index, :, quantity_index],
            )
        if cost_step in archived_gaps:
            level["replay_gap_with_uniform_starts"] = archived_gaps[cost_step][0]
            level["policy_specific_gap_with_uniform_starts"] = archived_gaps[cost_step][1]
        cost_levels.append(level)

    summary = {
        "exploratory": True,
        "seeds": [seeds[0], seeds[-1]],
        "vulnerability_count": arguments.vulnerability_count,
        "sampler": {
            "chains": CHAIN_COUNT, "burn_in_sweeps": arguments.burn_in_sweeps, "sample_sweeps": arguments.sample_sweeps,
            "starts": "half of the chains from the empty plan, half from the plan that develops everything",
            "draws_per_target": CHAIN_COUNT * arguments.sample_sweeps,
        },
        "diagnostics": "split R-hat and effective sample size per instance, cost and target policy",
        "mean_seconds_per_instance": float(seconds.mean()),
        "cost_levels": cost_levels,
    }
    arguments.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(arguments.output)


if __name__ == "__main__":
    main()
