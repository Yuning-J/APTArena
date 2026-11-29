"""Deliverable 3 of docs/signal_feedback/SPEC.md: how the best response and the catalog move with θ.

Descriptive only, computed after the frozen grid. For one grid cell at β = ∞ it prints, per catalog
and policy, the evaluation-set means of the developed and listed vulnerability counts, the share
of instances whose best-response plan differs from the status-quo plan, and the defender loss.

    python -m experiments.describe_signal_feedback_mechanism --reference-cost 1.189207115002721
"""

import argparse
import math

import numpy as np

from signal_feedback.attacker_response import best_response
from signal_feedback.instances import HORIZON, generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, listing_period_matrix, pair_loss_matrix,
)
from signal_feedback.policy_evaluation import CATALOGS, POLICY_GRID, STATUS_QUO_INDEX, catalog_plan_tables

EVALUATION_SEEDS = tuple(range(0, 50))


def instance_mechanism_rows(seed, reference_cost, adoption_share, listing_delay, capacity):
    """{(catalog, policy index): (developed, listed, plan differs from status quo, loss)} for one instance."""
    instance = generate_instance(seed)
    periods_by_plan = development_period_matrix(instance, capacity)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    pair_losses_by_policy = []
    for policy in POLICY_GRID:
        pair_losses_by_policy.append(
            pair_loss_matrix(instance, periods_by_plan, listing_by_plan, policy, adoption_share),
        )
    costs = development_costs(instance, periods_by_plan, reference_cost)
    tables = catalog_plan_tables(pair_losses_by_policy, costs, math.inf, instance.value_unit)
    status_quo_plan = int(np.argmax(best_response(tables["endogenous"][STATUS_QUO_INDEX])))

    rows = {}
    for catalog in CATALOGS:
        for policy_index in range(len(POLICY_GRID)):
            plan = int(np.argmax(best_response(tables[catalog][policy_index])))
            calendar_plan = plan if catalog == "endogenous" else status_quo_plan
            rows[(catalog, policy_index)] = (
                int((periods_by_plan[plan] < HORIZON).sum()),
                int((listing_by_plan[calendar_plan] < HORIZON).sum()),
                int(plan != status_quo_plan),
                float(tables[catalog][policy_index].defender_losses[plan]),
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-cost", type=float, required=True, help="F_0 from the round-one summary")
    parser.add_argument("--cost-level", type=float, default=1.0)
    parser.add_argument("--adoption-share", type=float, default=1.0)
    parser.add_argument("--listing-delay", type=int, default=1)
    parser.add_argument("--unit-capacity", action="store_true", help="K = 1 instead of K = ∞")
    arguments = parser.parse_args()
    capacity = 1 if arguments.unit_capacity else None

    values_by_key = {}
    for seed in EVALUATION_SEEDS:
        instance_rows = instance_mechanism_rows(
            seed, arguments.cost_level * arguments.reference_cost, arguments.adoption_share,
            arguments.listing_delay, capacity,
        )
        for key, row in instance_rows.items():
            values_by_key.setdefault(key, []).append(row)

    print("| 目录 | θ | 开发数 | 收录数 | 计划不同于现状 | 防守方损失 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for (catalog, policy_index), rows in values_by_key.items():
        means = np.array(rows, dtype=float).mean(axis=0)
        print(f"| {catalog} | {POLICY_GRID[policy_index]:.1f} | {means[0]:.2f} | {means[1]:.2f} | "
              f"{means[2]:.2f} | {means[3]:.1f} |")


if __name__ == "__main__":
    main()
