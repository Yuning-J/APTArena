"""Convergence diagnostics for parallel Markov chains: split R-hat and effective sample size.

Both follow Gelman et al., Bayesian Data Analysis (3rd ed.), section 11.4 and 11.5. Traces are
[draw, chain] values of one scalar quantity, recorded after the burn-in.
"""

import numpy as np


def split_chains(traces):
    """[half draw, 2 * chain] the first and second halves of every chain as separate chains."""
    half_length = traces.shape[0] // 2
    return np.concatenate([traces[:half_length], traces[half_length:2 * half_length]], axis=1)


def pooled_variance_estimate(chains):
    """(within-chain variance W, marginal variance estimate var+) of [draw, chain] values."""
    draw_count = chains.shape[0]
    within_variance = chains.var(axis=0, ddof=1).mean()
    between_variance = draw_count * chains.mean(axis=0).var(ddof=1)
    return within_variance, (draw_count - 1) / draw_count * within_variance + between_variance / draw_count


def split_r_hat(traces):
    """Potential scale reduction of the split chains; 1.0 when every draw of every chain is the same value.

    Values near 1 mean the chains agree with each other and with their own halves. A quantity
    that is constant within every chain but differs between chains gives infinity.
    """
    chains = split_chains(traces)
    within_variance, marginal_variance = pooled_variance_estimate(chains)
    if within_variance == 0:
        return 1.0 if marginal_variance == 0 else float("inf")
    return float(np.sqrt(marginal_variance / within_variance))


def effective_sample_size(traces):
    """Effective number of independent draws in the split chains, from their autocorrelations.

    Autocorrelations are summed in pairs until a pair sums to a negative value. A quantity that
    never varies carries no autocorrelation information and is given the full number of draws.
    """
    chains = split_chains(traces)
    draw_count, chain_count = chains.shape
    total_draws = draw_count * chain_count
    _, marginal_variance = pooled_variance_estimate(chains)
    if marginal_variance == 0:
        return float(total_draws)

    autocorrelations = []
    for lag in range(1, draw_count):
        variogram = ((chains[lag:] - chains[:-lag]) ** 2).mean()
        autocorrelations.append(1.0 - variogram / (2.0 * marginal_variance))

    autocorrelation_sum = 0.0
    for pair_start in range(0, len(autocorrelations) - 1, 2):
        pair_sum = autocorrelations[pair_start] + autocorrelations[pair_start + 1]
        if pair_sum < 0:
            break
        autocorrelation_sum += pair_sum
    return float(total_draws / (1.0 + 2.0 * autocorrelation_sum))
