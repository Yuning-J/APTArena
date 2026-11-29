import unittest

from signal_feedback.score_quality_decision import (
    OUTCOME_LOCAL_OR_CONDITIONAL, OUTCOME_NO_USABLE_GAIN, OUTCOME_PROCEED, classify_score_quality,
    has_adjacent_positive_pair, select_cost_window,
)

ANCHOR_INDEX = 4


class SelectCostWindowTest(unittest.TestCase):
    def test_the_three_adjacent_levels_with_the_largest_summed_gap_are_selected(self):
        selection_gaps = [0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 4.0, 3.0, 0.0]

        self.assertEqual(select_cost_window(selection_gaps, ANCHOR_INDEX), 5)

    def test_all_zero_gaps_give_the_window_centred_on_the_anchor(self):
        self.assertEqual(select_cost_window([0.0] * 9, ANCHOR_INDEX), 3)

    def test_tied_windows_go_to_the_one_whose_middle_is_closest_to_the_anchor(self):
        selection_gaps = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]

        self.assertEqual(select_cost_window(selection_gaps, ANCHOR_INDEX), 4)

    def test_distance_to_the_anchor_is_counted_in_cost_levels_not_in_cost(self):
        # With levels 2^(k/2), k = -4..4, the tied windows have middles 2^(-3/2) ≈ 0.354 (three
        # levels below the anchor, 0.646 away in cost) and 2 (two levels above, 1 away in cost).
        selection_gaps = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0]

        self.assertEqual(select_cost_window(selection_gaps, ANCHOR_INDEX), 5)

    def test_windows_equally_far_from_the_anchor_go_to_the_lower_cost_one(self):
        selection_gaps = [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]

        self.assertEqual(select_cost_window(selection_gaps, ANCHOR_INDEX), 2)

    def test_rounding_differences_between_window_sums_count_as_ties(self):
        selection_gaps = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 + 1e-13, 0.0]

        self.assertEqual(select_cost_window(selection_gaps, ANCHOR_INDEX), 3)


class AdjacentPositivePairTest(unittest.TestCase):
    def test_two_neighbouring_positive_estimates_form_a_pair(self):
        self.assertTrue(has_adjacent_positive_pair([0.0, 1.5, 0.2]))

    def test_positive_estimates_separated_by_a_zero_do_not_form_a_pair(self):
        self.assertFalse(has_adjacent_positive_pair([1.5, 0.0, 0.2]))

    def test_a_single_positive_estimate_does_not_form_a_pair(self):
        self.assertFalse(has_adjacent_positive_pair([0.0, 4.0, -1.0]))


class ClassifyScoreQualityTest(unittest.TestCase):
    def test_all_three_main_conditions_give_the_proceed_outcome(self):
        outcome = classify_score_quality(True, True, True, False)

        self.assertEqual(outcome.label, OUTCOME_PROCEED)

    def test_a_main_test_without_a_consistent_direction_is_a_local_gain(self):
        outcome = classify_score_quality(True, False, True, True)

        self.assertEqual(outcome.label, OUTCOME_LOCAL_OR_CONDITIONAL)
        self.assertEqual(outcome.description, "局部收益")

    def test_a_main_test_carried_by_a_single_cell_is_a_local_gain(self):
        outcome = classify_score_quality(True, True, False, False)

        self.assertEqual(outcome.label, OUTCOME_LOCAL_OR_CONDITIONAL)
        self.assertEqual(outcome.description, "局部收益")

    def test_only_a_scope_condition_is_an_exploratory_conditional_gain(self):
        outcome = classify_score_quality(False, True, True, True)

        self.assertEqual(outcome.label, OUTCOME_LOCAL_OR_CONDITIONAL)
        self.assertEqual(outcome.description, "探索性的适用条件，需另行检验")

    def test_neither_the_main_test_nor_a_scope_condition_gives_no_usable_gain(self):
        outcome = classify_score_quality(False, True, True, False)

        self.assertEqual(outcome.label, OUTCOME_NO_USABLE_GAIN)


if __name__ == "__main__":
    unittest.main()
