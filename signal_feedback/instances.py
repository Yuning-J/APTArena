"""Synthetic instances and fixed model constants of the signal-feedback model.

The model is SPEC.md sections 3-4; the public score is SCORE_QUALITY_SPEC.md section 3.

The vulnerabilities here are abstract tuples of numbers drawn from fixed distributions; they do
not describe any real vulnerability, product or exploitation technique.
"""

from dataclasses import dataclass

import numpy as np

HORIZON = 8
DEFAULT_VULNERABILITY_COUNT = 8
AUTOMATION_BONUS = 1.0
INTERNET_REACH = 1.0
INTERNAL_REACH = 0.25
BASELINE_PATCH_RATE = 0.05
BUDGET_SHARE_OF_EXPOSURE = 0.05
OBSERVATION_DELAY = 1
STATUS_QUO_POLICY = 0.8
SCORE_NOISE_SPAWN_KEY = 1
INTERNET_FACING_SHARE = 0.3
AUTOMATABLE_SHARE = 0.3
REMEDY_SHARE = 0.8


@dataclass(frozen=True)
class Instance:
    """One synthetic instance; every array has one entry per vulnerability."""

    publication_periods: np.ndarray
    exposed_counts: np.ndarray
    reach_fractions: np.ndarray
    is_automatable: np.ndarray
    development_difficulties: np.ndarray
    has_remedy: np.ndarray
    score_noise: np.ndarray
    score_noise_scale: float
    budget_share: float = BUDGET_SHARE_OF_EXPOSURE

    @property
    def vulnerability_count(self):
        return len(self.publication_periods)

    @property
    def unit_payoffs(self):
        """s_i: attack payoff, and so defender loss, per unpatched instance per period."""
        return self.reach_fractions * (1.0 + AUTOMATION_BONUS * self.is_automatable)

    @property
    def public_scores(self):
        """ŝ_i = s_i · exp(σ ε_i): the public score both groups' ex-ante tiers sort by.

        A zero noise scale gives exactly s_i.
        """
        return self.unit_payoffs * np.exp(self.score_noise_scale * self.score_noise)

    @property
    def value_unit(self):
        """v_unit: mean no-patch payoff of one vulnerability developed at publication."""
        no_patch_payoffs = self.unit_payoffs * self.exposed_counts * (HORIZON - self.publication_periods)
        return float(no_patch_payoffs.sum() / self.vulnerability_count)

    @property
    def patch_budget(self):
        """B: instances the whole population can patch per period beyond the baseline rate."""
        return self.budget_share * float(self.exposed_counts.sum())

    @property
    def opening_values(self):
        """Single-period payoff at publication, used to order development within a period."""
        return self.unit_payoffs * self.exposed_counts


def generate_instance(
    seed, vulnerability_count=DEFAULT_VULNERABILITY_COUNT, score_noise_scale=0.0,
    budget_share=BUDGET_SHARE_OF_EXPOSURE, internet_facing_share=INTERNET_FACING_SHARE,
    remedy_share=REMEDY_SHARE, automatable_share=AUTOMATABLE_SHARE,
):
    """Draw an instance from the distributions of SPEC.md section 3.1, in the order listed there.

    ``internet_facing_share``, ``remedy_share`` and ``automatable_share`` are the probabilities that
    a vulnerability is internet-facing, has a remedy and can be exploited automatically; they
    change only the thresholds applied to the same uniform draws. The score noise ε comes from a separate stream of the same seed, so the other
    attributes do not depend on it and every ``score_noise_scale`` σ of one seed shares the same ε.
    """
    generator = np.random.default_rng(seed)
    publication_periods = generator.integers(0, 4, size=vulnerability_count)
    exposed_counts = generator.integers(20, 101, size=vulnerability_count)
    is_internet_facing = generator.random(vulnerability_count) < internet_facing_share
    is_automatable = (generator.random(vulnerability_count) < automatable_share).astype(float)
    development_difficulties = generator.uniform(0.5, 1.5, size=vulnerability_count)
    has_remedy = generator.random(vulnerability_count) < remedy_share
    reach_fractions = np.where(is_internet_facing, INTERNET_REACH, INTERNAL_REACH)
    noise_generator = np.random.default_rng(
        np.random.SeedSequence(entropy=seed, spawn_key=(SCORE_NOISE_SPAWN_KEY,)),
    )
    return Instance(
        publication_periods=publication_periods,
        exposed_counts=exposed_counts.astype(float),
        reach_fractions=reach_fractions,
        is_automatable=is_automatable,
        development_difficulties=development_difficulties,
        has_remedy=has_remedy,
        score_noise=noise_generator.standard_normal(vulnerability_count),
        score_noise_scale=score_noise_scale,
        budget_share=budget_share,
    )
