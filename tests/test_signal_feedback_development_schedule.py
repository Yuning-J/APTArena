import unittest

from signal_feedback.development_schedule import development_periods

PUBLICATION_PERIODS = [0, 0, 1, 3]
OPENING_VALUES = [2.0, 5.0, 9.0, 1.0]


class DevelopmentPeriodsTest(unittest.TestCase):
    def test_unlimited_capacity_develops_each_member_at_publication(self):
        periods = development_periods((0, 1, 2, 3), PUBLICATION_PERIODS, OPENING_VALUES, None, horizon=8)

        self.assertEqual(periods, {0: 0, 1: 0, 2: 1, 3: 3})

    def test_unit_capacity_queues_members_by_publication_then_opening_value(self):
        periods = development_periods((0, 1, 2, 3), PUBLICATION_PERIODS, OPENING_VALUES, 1, horizon=8)

        self.assertEqual(periods, {1: 0, 0: 1, 2: 2, 3: 3})

    def test_equal_opening_values_fall_back_to_index_order(self):
        periods = development_periods((0, 1), [0, 0], [4.0, 4.0], 1, horizon=8)

        self.assertEqual(periods, {0: 0, 1: 1})

    def test_members_without_a_period_before_the_horizon_are_left_out(self):
        periods = development_periods((0, 1, 2), [0, 0, 0], [3.0, 2.0, 1.0], 1, horizon=2)

        self.assertEqual(periods, {0: 0, 1: 1})

    def test_members_outside_the_plan_are_not_scheduled(self):
        periods = development_periods((2,), PUBLICATION_PERIODS, OPENING_VALUES, 1, horizon=8)

        self.assertEqual(periods, {2: 1})

    def test_non_positive_capacity_is_rejected(self):
        with self.assertRaises(ValueError):
            development_periods((0,), [0], [1.0], 0, horizon=8)


if __name__ == "__main__":
    unittest.main()
