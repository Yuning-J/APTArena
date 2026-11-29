"""Sample attacker plans from the logit response, for instances too large to enumerate.

Without a per-period development limit a plan is the set of vulnerabilities it develops, each at
its publication period. A Metropolis sampler over these sets, proposing to add or drop one
vulnerability at a time, targets

    P(S) ∝ exp(β · (loss(S) − cost(S)) / v_unit),

the same distribution ``attacker_response.quantal_response`` computes exactly from a full plan
table. Several chains run side by side so that each proposal costs one batched simulation.
"""

import numpy as np

from signal_feedback.instances import HORIZON
from signal_feedback.plan_simulation import development_costs, listing_period_matrix, own_calendar_losses

FULL_ADOPTION = 1.0


def development_periods_of(instance, is_selected):
    """[plan, vulnerability] development period: the publication period where selected, HORIZON elsewhere."""
    return np.where(is_selected, instance.publication_periods, HORIZON)


def plan_losses(instance, is_selected, listing_delay, policy):
    """[plan] defender loss of each plan when every organisation follows ``policy``."""
    periods_by_plan = development_periods_of(instance, is_selected)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    return own_calendar_losses(instance, periods_by_plan, listing_by_plan, policy, FULL_ADOPTION)


def plan_attacker_values(instance, is_selected, listing_delay, policy, cost_multiplier):
    """[plan] attacker net value under ``policy``: the defender loss minus the development cost."""
    losses = plan_losses(instance, is_selected, listing_delay, policy)
    return losses - development_costs(instance, development_periods_of(instance, is_selected), cost_multiplier)


def sample_plan_chains(
    instance, listing_delay, rationality, cost_multiplier, policy, initial_selection, burn_in_sweeps, sample_sweeps,
    generator,
):
    """[sweep, chain, vulnerability] plans of parallel chains targeting the logit response to ``policy``.

    ``initial_selection`` is [chain, vulnerability], the plan each chain starts from. One sweep
    proposes, in random order, to flip each vulnerability once in every chain. The state of every
    chain is kept after each of the ``sample_sweeps`` sweeps that follow the burn-in. Sweeps of
    one chain are correlated.
    """
    is_selected = initial_selection.copy()
    chain_count, vulnerability_count = is_selected.shape
    values = plan_attacker_values(instance, is_selected, listing_delay, policy, cost_multiplier)

    samples = np.empty((sample_sweeps, chain_count, vulnerability_count), dtype=bool)
    for sweep in range(burn_in_sweeps + sample_sweeps):
        for index in generator.permutation(vulnerability_count):
            proposal = is_selected.copy()
            proposal[:, index] = ~proposal[:, index]
            proposal_values = plan_attacker_values(instance, proposal, listing_delay, policy, cost_multiplier)

            log_acceptance = rationality * (proposal_values - values) / instance.value_unit
            is_accepted = np.log(generator.random(chain_count)) < log_acceptance
            is_selected[is_accepted] = proposal[is_accepted]
            values[is_accepted] = proposal_values[is_accepted]
        if sweep >= burn_in_sweeps:
            samples[sweep - burn_in_sweeps] = is_selected
    return samples


def sample_plans(
    instance, listing_delay, rationality, cost_multiplier, policy, chain_count, burn_in_sweeps, sample_sweeps, generator,
):
    """[sample, vulnerability] plans drawn from the logit response to ``policy``.

    Every chain starts from a plan that holds each vulnerability with probability one half. The
    result pools the chains: ``sample_sweeps * chain_count`` rows.
    """
    initial_selection = generator.random((chain_count, instance.vulnerability_count)) < 0.5
    samples = sample_plan_chains(
        instance, listing_delay, rationality, cost_multiplier, policy, initial_selection, burn_in_sweeps, sample_sweeps,
        generator,
    )
    return samples.reshape(sample_sweeps * chain_count, instance.vulnerability_count)
