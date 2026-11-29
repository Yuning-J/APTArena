import unittest

import numpy as np

from signal_feedback.chain_diagnostics import effective_sample_size, split_r_hat

DRAWS = 400
CHAINS = 8


class SplitRHatTest(unittest.TestCase):
    def test_independent_draws_from_one_distribution_give_a_value_close_to_one(self):
        traces = np.random.default_rng(3).standard_normal((DRAWS, CHAINS))

        self.assertLess(split_r_hat(traces), 1.02)

    def test_chains_centred_at_different_values_give_a_value_well_above_one(self):
        traces = np.random.default_rng(3).standard_normal((DRAWS, CHAINS)) + 3.0 * np.arange(CHAINS)

        self.assertGreater(split_r_hat(traces), 2.0)

    def test_a_chain_that_drifts_gives_a_value_above_one_through_its_two_halves(self):
        drift = np.linspace(0.0, 6.0, DRAWS)[:, np.newaxis]
        traces = np.random.default_rng(3).standard_normal((DRAWS, CHAINS)) + drift

        self.assertGreater(split_r_hat(traces), 1.5)

    def test_a_quantity_that_never_varies_gives_exactly_one(self):
        self.assertEqual(split_r_hat(np.full((DRAWS, CHAINS), 2.5)), 1.0)

    def test_constant_chains_at_different_values_give_infinity(self):
        traces = np.tile(np.arange(CHAINS, dtype=float), (DRAWS, 1))

        self.assertEqual(split_r_hat(traces), float("inf"))


class EffectiveSampleSizeTest(unittest.TestCase):
    def test_independent_draws_keep_most_of_their_number(self):
        traces = np.random.default_rng(5).standard_normal((DRAWS, CHAINS))

        self.assertGreater(effective_sample_size(traces), 0.8 * DRAWS * CHAINS)

    def test_strongly_autocorrelated_draws_keep_a_small_fraction_of_their_number(self):
        generator = np.random.default_rng(5)
        traces = np.empty((DRAWS, CHAINS))
        traces[0] = generator.standard_normal(CHAINS)
        for draw in range(1, DRAWS):
            traces[draw] = 0.95 * traces[draw - 1] + np.sqrt(1 - 0.95 ** 2) * generator.standard_normal(CHAINS)

        self.assertLess(effective_sample_size(traces), 0.15 * DRAWS * CHAINS)

    def test_a_quantity_that_never_varies_counts_every_draw(self):
        self.assertEqual(effective_sample_size(np.full((DRAWS, CHAINS), 2.5)), float(DRAWS * CHAINS))


if __name__ == "__main__":
    unittest.main()
