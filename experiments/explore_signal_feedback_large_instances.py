"""Explore whether the replay and policy-specific loss gaps keep their pattern on instances with more vulnerabilities.

Exploratory: nothing here is a test, and the seeds it opens (EXPLORATION_SEEDS) cannot serve a
registered stage afterwards. The configuration is the registered one of RESPONSE_FLIP_SPEC.md
v7.1 (q = 0.70, no development limit, full adoption, β = 4, listing delay 1) with a different
number of vulnerabilities per instance. Plans are sampled with signal_feedback.plan_sampling
instead of enumerated; with --exact the enumerated values are computed as well, which is feasible
up to 16 vulnerabilities.

Run from the repository root:

    python -m experiments.explore_signal_feedback_large_instances --vulnerability-count 32 --output /path/to/summary.json
"""

import argparse
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from signal_feedback.attacker_response import PlanTable, quantal_response
from signal_feedback.experiment_axes import NOISE_SCALE_BY_QUALITY, development_cost_multiplier
from signal_feedback.instances import HORIZON, STATUS_QUO_POLICY, generate_instance
from signal_feedback.plan_sampling import plan_losses, sample_plans
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, own_calendar_losses,
)
from signal_feedback.policy_boundary_decision import interval_record, resample_weights

EXPLORATION_SEEDS = tuple(range(81000, 81100))
COST_STEPS = (-10, -6, -3, -2, 0, 3, 6)
SCORE_QUALITY = 0.70
RATIONALITY = 4.0
LISTING_DELAY = 1
EVIDENCE_FIRST = 1.0
SCORE_FIRST = 0.0
CHAIN_COUNT = 32
BURN_IN_SWEEPS = 15
SAMPLE_SWEEPS = 30
SAMPLER_SEED_OFFSET = 1_000_000
QUANTITIES = (
    "replay_gap", "policy_specific_gap", "status_quo_loss", "developed_under_status_quo",
    "developed_under_evidence_first", "developed_under_score_first",
)


@dataclass(frozen=True)
class InstanceTask:
    seed: int
    vulnerability_count: int
    cost_steps: tuple
    with_exact_values: bool


def sampled_quantities(instance, cost_multiplier, generator):
    """[quantity] values of QUANTITIES for one instance at one cost, from sampled plans."""
    plans_by_policy = {}
    for policy in (STATUS_QUO_POLICY, EVIDENCE_FIRST, SCORE_FIRST):
        plans_by_policy[policy] = sample_plans(
            instance, LISTING_DELAY, RATIONALITY, cost_multiplier, policy, CHAIN_COUNT, BURN_IN_SWEEPS,
            SAMPLE_SWEEPS, generator,
        )
    status_quo_plans = plans_by_policy[STATUS_QUO_POLICY]
    replay_gap = (
        plan_losses(instance, status_quo_plans, LISTING_DELAY, EVIDENCE_FIRST)
        - plan_losses(instance, status_quo_plans, LISTING_DELAY, SCORE_FIRST)
    ).mean()
    policy_specific_gap = (
        plan_losses(instance, plans_by_policy[EVIDENCE_FIRST], LISTING_DELAY, EVIDENCE_FIRST).mean()
        - plan_losses(instance, plans_by_policy[SCORE_FIRST], LISTING_DELAY, SCORE_FIRST).mean()
    )
    return np.array([
        replay_gap,
        policy_specific_gap,
        plan_losses(instance, status_quo_plans, LISTING_DELAY, STATUS_QUO_POLICY).mean(),
        status_quo_plans.sum(axis=1).mean(),
        plans_by_policy[EVIDENCE_FIRST].sum(axis=1).mean(),
        plans_by_policy[SCORE_FIRST].sum(axis=1).mean(),
    ])


def exact_quantities(instance, cost_multiplier):
    """[quantity] values of QUANTITIES for one instance at one cost, from the enumerated plan table."""
    periods_by_plan = development_period_matrix(instance, None)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, LISTING_DELAY)
    developed_by_plan = (periods_by_plan < HORIZON).sum(axis=1)
    costs = development_costs(instance, periods_by_plan, cost_multiplier)

    losses_by_policy = {}
    response_by_policy = {}
    for policy in (STATUS_QUO_POLICY, EVIDENCE_FIRST, SCORE_FIRST):
        losses = own_calendar_losses(instance, periods_by_plan, listing_by_plan, policy, 1.0)
        losses_by_policy[policy] = losses
        response_by_policy[policy] = quantal_response(PlanTable(losses - costs, losses), RATIONALITY, instance.value_unit)

    status_quo_response = response_by_policy[STATUS_QUO_POLICY]
    return np.array([
        np.dot(status_quo_response, losses_by_policy[EVIDENCE_FIRST] - losses_by_policy[SCORE_FIRST]),
        np.dot(response_by_policy[EVIDENCE_FIRST], losses_by_policy[EVIDENCE_FIRST])
        - np.dot(response_by_policy[SCORE_FIRST], losses_by_policy[SCORE_FIRST]),
        np.dot(status_quo_response, losses_by_policy[STATUS_QUO_POLICY]),
        np.dot(status_quo_response, developed_by_plan),
        np.dot(response_by_policy[EVIDENCE_FIRST], developed_by_plan),
        np.dot(response_by_policy[SCORE_FIRST], developed_by_plan),
    ])


def instance_task_quantities(task):
    """(sampled [cost, quantity], exact [cost, quantity] or None) for one seed."""
    instance = generate_instance(
        task.seed, vulnerability_count=task.vulnerability_count, score_noise_scale=NOISE_SCALE_BY_QUALITY[SCORE_QUALITY],
    )
    generator = np.random.default_rng(SAMPLER_SEED_OFFSET + task.seed)
    sampled = np.empty((len(task.cost_steps), len(QUANTITIES)))
    exact = np.empty((len(task.cost_steps), len(QUANTITIES))) if task.with_exact_values else None
    for cost_index, cost_step in enumerate(task.cost_steps):
        cost_multiplier = development_cost_multiplier(cost_step)
        sampled[cost_index] = sampled_quantities(instance, cost_multiplier, generator)
        if task.with_exact_values:
            exact[cost_index] = exact_quantities(instance, cost_multiplier)
    return sampled, exact


def cost_level_records(quantities, vulnerability_count, weights):
    """One record per cost step from [instance, cost, quantity] values."""
    records = []
    for cost_index, cost_step in enumerate(COST_STEPS):
        level = quantities[:, cost_index]
        status_quo_mean_loss = float(level[:, QUANTITIES.index("status_quo_loss")].mean())
        record = {
            "cost_step": cost_step,
            "relative_cost": 2 ** (cost_step / 4),
            "status_quo_mean_loss": status_quo_mean_loss,
            "replay_gap": interval_record(level[:, QUANTITIES.index("replay_gap")], weights),
            "policy_specific_gap": interval_record(level[:, QUANTITIES.index("policy_specific_gap")], weights),
        }
        for response in ("status_quo", "evidence_first", "score_first"):
            developed = level[:, QUANTITIES.index(f"developed_under_{response}")].mean()
            record[f"developed_share_under_{response}"] = float(developed / vulnerability_count)
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description="Explore the loss gaps on instances with more vulnerabilities.")
    parser.add_argument("--vulnerability-count", type=int, required=True)
    parser.add_argument("--instances", type=int, default=len(EXPLORATION_SEEDS))
    parser.add_argument("--exact", action="store_true", help="also enumerate every plan (up to 16 vulnerabilities)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True, help="path for the summary JSON")
    arguments = parser.parse_args()

    seeds = EXPLORATION_SEEDS[:arguments.instances]
    tasks = []
    for seed in seeds:
        tasks.append(InstanceTask(seed, arguments.vulnerability_count, COST_STEPS, arguments.exact))

    sampled = np.empty((len(seeds), len(COST_STEPS), len(QUANTITIES)))
    exact = np.empty_like(sampled) if arguments.exact else None
    with Pool(arguments.workers) as pool:
        for instance_index, (sampled_values, exact_values) in enumerate(pool.imap(instance_task_quantities, tasks)):
            sampled[instance_index] = sampled_values
            if arguments.exact:
                exact[instance_index] = exact_values

    weights = resample_weights(len(seeds))
    summary = {
        "exploratory": True,
        "seeds": [seeds[0], seeds[-1]],
        "vulnerability_count": arguments.vulnerability_count,
        "configuration": {
            "score_quality": SCORE_QUALITY, "capacity": "inf", "adoption_share": 1.0, "rationality": RATIONALITY,
            "listing_delay": LISTING_DELAY,
        },
        "sampler": {"chains": CHAIN_COUNT, "burn_in_sweeps": BURN_IN_SWEEPS, "sample_sweeps": SAMPLE_SWEEPS},
        "gap": "evidence-first minus score-first loss; positive favors score-first",
        "sampled": cost_level_records(sampled, arguments.vulnerability_count, weights),
    }
    if arguments.exact:
        summary["exact"] = cost_level_records(exact, arguments.vulnerability_count, weights)
        summary["largest_mean_gap_between_sampled_and_exact"] = float(
            np.abs(sampled.mean(axis=0) - exact.mean(axis=0))[:, :2].max(),
        )
    arguments.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(arguments.output)


if __name__ == "__main__":
    main()
