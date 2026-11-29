"""Cost windows and the preregistered outcome rule of SCORE_QUALITY_SPEC.md section 6."""

from dataclasses import dataclass

from signal_feedback.policy_evaluation import TIE_RELATIVE_TOLERANCE

BOOTSTRAP_RESAMPLES = 5_000
BOOTSTRAP_SEED = 20261127
WINDOW_WIDTH = 3
OUTCOME_PROCEED = "甲"
OUTCOME_LOCAL_OR_CONDITIONAL = "乙"
OUTCOME_NO_USABLE_GAIN = "丙"


def select_cost_window(selection_gaps_by_cost_level, anchor_index):
    """First index of the WINDOW_WIDTH adjacent cost levels with the largest summed selection-set gap.

    Sums within TIE_RELATIVE_TOLERANCE of the largest count as tied; ties go to the window whose
    middle level is the fewest cost levels away from ``anchor_index`` (the level of F_0), then to
    the lower-cost window. Cost levels are in ascending order and equally spaced in log cost, so
    counting levels measures the distance in log cost.
    """
    window_sums = []
    for first_index in range(len(selection_gaps_by_cost_level) - WINDOW_WIDTH + 1):
        window_sums.append(float(sum(selection_gaps_by_cost_level[first_index:first_index + WINDOW_WIDTH])))
    largest_sum = max(window_sums)
    tie_width = TIE_RELATIVE_TOLERANCE * abs(largest_sum)
    best_first_index = None
    for first_index, window_sum in enumerate(window_sums):
        if largest_sum - window_sum > tie_width:
            continue
        distance = abs(first_index + WINDOW_WIDTH // 2 - anchor_index)
        if best_first_index is None or distance < abs(best_first_index + WINDOW_WIDTH // 2 - anchor_index):
            best_first_index = first_index
    return best_first_index


def has_adjacent_positive_pair(point_estimates_by_cost_level):
    """True when two neighbouring cost levels both have a positive point estimate."""
    for level_index in range(len(point_estimates_by_cost_level) - 1):
        if point_estimates_by_cost_level[level_index] > 0 and point_estimates_by_cost_level[level_index + 1] > 0:
            return True
    return False


@dataclass(frozen=True)
class ScoreQualityOutcome:
    label: str
    description: str


def classify_score_quality(
    main_test_satisfied, direction_is_consistent, gain_spans_adjacent_costs, scope_condition_satisfied,
):
    """Outcome 甲, 乙 or 丙 from H1, H1b, H1c and whether any exploratory scope condition is satisfied."""
    if main_test_satisfied and direction_is_consistent and gain_spans_adjacent_costs:
        return ScoreQualityOutcome(OUTCOME_PROCEED, "主检验、方向一致和不靠单格三项都成立")
    if main_test_satisfied:
        return ScoreQualityOutcome(OUTCOME_LOCAL_OR_CONDITIONAL, "局部收益")
    if scope_condition_satisfied:
        return ScoreQualityOutcome(OUTCOME_LOCAL_OR_CONDITIONAL, "探索性的适用条件，需另行检验")
    return ScoreQualityOutcome(OUTCOME_NO_USABLE_GAIN, "在这组设定下，降低评分质量没有带来可用的预判收益")
