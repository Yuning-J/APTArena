"""Grid values and labels shared by the registered signal-feedback experiments.

Score qualities and their noise scales are SCORE_QUALITY_SPEC.md section 3 and
POLICY_BOUNDARY_SPEC.md section 4. Development-cost levels are the integer steps k of
F = F_0 · 2^(k/4).
"""

import math

import numpy as np

from signal_feedback.instances import generate_instance

NOISE_SCALE_BY_QUALITY = {0.55: 6.358716, 0.60: 3.138309, 0.70: 1.483250, 0.80: 0.882668, 0.90: 0.527066, 1.00: 0.0}
REFERENCE_COST = 2.0 ** 0.25
COST_STEPS_PER_DOUBLING = 4


def development_cost_multiplier(cost_step):
    """F at cost step k."""
    return REFERENCE_COST * 2.0 ** (cost_step / COST_STEPS_PER_DOUBLING)


def no_patch_mean_loss(seeds, vulnerability_count):
    """Mean over instances of n · v_unit, the loss when nothing is ever patched."""
    no_patch_losses = []
    for seed in seeds:
        instance = generate_instance(seed, vulnerability_count)
        no_patch_losses.append(instance.vulnerability_count * instance.value_unit)
    return float(np.mean(no_patch_losses))


def rationality_label(rationality):
    return "inf" if rationality == math.inf else f"{rationality:g}"


def capacity_label(capacity):
    """Label of a per-period development limit, where None means no limit."""
    return "inf" if capacity is None else str(capacity)
