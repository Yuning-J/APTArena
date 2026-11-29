"""Value of listing evidence two periods earlier (SCORE_QUALITY_SPEC.md section 5).

All inputs describe the endogenous catalog under the status-quo policy and are indexed by plan
bitmask. A plan's exploitation events do not depend on the listing delay, so applying the
long-delay losses to the short-delay response isolates what later listing costs when the
attacker's behaviour stays the same.
"""

from dataclasses import dataclass

import numpy as np

from signal_feedback.attacker_response import attacker_response
from signal_feedback.policy_evaluation import endogenous_plan_table

SHORT_LISTING_DELAY = 1
LONG_LISTING_DELAY = 3

@dataclass(frozen=True)
class TimelinessValues:
    """``total`` = ``fixed_behaviour`` + ``response_shift``, each a loss the shorter delay avoids."""

    total: float
    fixed_behaviour: float
    response_shift: float


def evidence_timeliness(short_delay_response, short_delay_losses, long_delay_response, long_delay_losses):
    """Split the loss difference between the long and the short listing delay.

    ``fixed_behaviour`` keeps the short-delay plan distribution and changes only the listing
    calendar; ``response_shift`` is the remainder, caused by the attacker re-planning under the
    longer delay.
    """
    short_delay_loss = float(np.dot(short_delay_response, short_delay_losses))
    long_delay_loss = float(np.dot(long_delay_response, long_delay_losses))
    total = long_delay_loss - short_delay_loss
    fixed_behaviour = float(np.dot(short_delay_response, long_delay_losses - short_delay_losses))
    return TimelinessValues(total, fixed_behaviour, total - fixed_behaviour)


def status_quo_timeliness(short_delay_pair_losses, long_delay_pair_losses, plan_costs, rationality, value_unit):
    """TimelinessValues from the two delays' status-quo [development plan, calendar plan] loss matrices."""
    short_delay_table = endogenous_plan_table(short_delay_pair_losses, plan_costs)
    long_delay_table = endogenous_plan_table(long_delay_pair_losses, plan_costs)
    return evidence_timeliness(
        attacker_response(short_delay_table, rationality, value_unit), short_delay_table.defender_losses,
        attacker_response(long_delay_table, rationality, value_unit), long_delay_table.defender_losses,
    )
