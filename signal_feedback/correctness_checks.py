"""Correctness checks the grid runners enforce before they write any outcome.

Checks 1 to 3 are SPEC.md section 7; the score-noise, timeliness and reproduction checks are
SCORE_QUALITY_SPEC.md section 7. Stacked response-loss matrices put the instance on axis -5:
[..., instance, catalog, rationality, k, j].
"""

from dataclasses import dataclass
import math
import unittest

import numpy as np

from signal_feedback.attacker_response import attacker_response, best_response, plan_members
from signal_feedback.evidence_timeliness import LONG_LISTING_DELAY, SHORT_LISTING_DELAY, status_quo_timeliness
from signal_feedback.instances import HORIZON, generate_instance
from signal_feedback.plan_simulation import (
    development_costs, development_period_matrix, ex_ante_order, listing_period_matrix, pair_loss_matrix,
    simulate_period_payoffs,
)
from signal_feedback.policy_evaluation import (
    CATALOGS, POLICY_GRID, RATIONALITY_LEVELS, STATUS_QUO_INDEX, anticipation_gaps, catalog_plan_tables,
    choose_policies, endogenous_plan_table,
)
from signal_feedback.reference_trace import reference_timeliness, reference_trace

REFERENCE_SEEDS = (3, 11)
REFERENCE_VULNERABILITY_COUNT = 6
REFERENCE_CALENDAR_PLANS = (0, 5, 18, 27, 40, 49, 58, 63)
REFERENCE_CAPACITIES = (None, 1)
REFERENCE_POLICY_SETTINGS = ((0.0, 1.0), (1.0, 0.3), (0.5, 0.3))
REFERENCE_EVIDENCE_TIERS = (False, True)
REFERENCE_COST_MULTIPLIER = 0.7
REFERENCE_SCORE_NOISE_SCALES = (0.0, 1.48325)
REFERENCE_TIMELINESS_COST_MULTIPLIERS = (0.3, 0.7, 1.2)
REFERENCE_TIMELINESS_ADOPTION_SHARES = (1.0, 0.3)
PAYOFF_TOLERANCE = 1e-9
CALENDAR_PROBABILITY_TOLERANCE = 1e-12
CALENDAR_RELATIVE_TOLERANCE = 1e-9
REPRODUCTION_RELATIVE_TOLERANCE = 1e-12
UNRESPONSIVE_SHIFT_RELATIVE_TOLERANCE = 1e-12
BEST_RESPONSE_MARGIN_FLOOR = 1e-11


def run_unit_tests(test_modules):
    """Run the named unit-test modules and return the number of tests; a failing suite stops the run."""
    suite = unittest.defaultTestLoader.loadTestsFromNames(test_modules)
    outcome = unittest.TextTestRunner(verbosity=0).run(suite)
    if not outcome.wasSuccessful():
        raise AssertionError("the signal-feedback test suite fails")
    return outcome.testsRun


def check_zero_rationality_gaps(response_losses):
    """Check 1 at β = 0: every response is uniform, so every row of C equals the status-quo row and Δ is exactly 0."""
    zero_index = RATIONALITY_LEVELS.index(0.0)
    zero_rationality_losses = response_losses[..., zero_index, :, :]
    status_quo_rows = zero_rationality_losses[..., STATUS_QUO_INDEX:STATUS_QUO_INDEX + 1, :]
    if not np.array_equal(np.broadcast_to(status_quo_rows, zero_rationality_losses.shape), zero_rationality_losses):
        raise AssertionError("β = 0 responses vary with policy; the Δ = 0 check fails")


def check_forced_status_quo_gaps(response_losses, selection_count):
    """Check 1 under a forced response: both groups choose the same policy and Δ = 0.

    Every row of every matrix is replaced by its status-quo row; the first ``selection_count``
    instances then choose the policies and the rest evaluate them, as the summary does. Covers
    every cell, catalog and rationality level and returns the number of cases checked.
    """
    cases_checked = 0
    for cell_index in np.ndindex(response_losses.shape[:-5]):
        cell_losses = response_losses[cell_index]
        for catalog_index in range(len(CATALOGS)):
            for rationality_index in range(len(RATIONALITY_LEVELS)):
                status_quo_rows = cell_losses[:, catalog_index, rationality_index, STATUS_QUO_INDEX, :]
                forced = np.repeat(status_quo_rows[:, np.newaxis, :], len(POLICY_GRID), axis=1)
                policy_choice = choose_policies(forced[:selection_count].mean(axis=0))
                if policy_choice.anticipating_index != policy_choice.frozen_input_index:
                    raise AssertionError(f"check 1 fails: forced response selects different policies in cell {cell_index}")
                gaps = anticipation_gaps(forced[selection_count:], policy_choice)
                if np.any(gaps != 0.0):
                    raise AssertionError(f"check 1 fails under a forced status-quo response in cell {cell_index}")
                cases_checked += 1
    return cases_checked


def periods_below_horizon(periods_row):
    """{index: period} for entries below the horizon, the reference implementation's dictionary form."""
    present = {}
    for index, period in enumerate(periods_row):
        if period < HORIZON:
            present[index] = int(period)
    return present


def reference_rows(instance, capacity, listing_delay):
    """(development periods, listing periods, (development plan, calendar plan)) of the compared rows."""
    periods_by_plan = development_period_matrix(instance, capacity)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    development_rows = []
    listing_rows = []
    row_plans = []
    for development_plan in range(len(periods_by_plan)):
        for calendar_plan in REFERENCE_CALENDAR_PLANS:
            development_rows.append(periods_by_plan[development_plan])
            listing_rows.append(listing_by_plan[calendar_plan])
            row_plans.append((development_plan, calendar_plan))
    return np.array(development_rows), np.array(listing_rows), row_plans


def reference_mismatches(
    instance, capacity, listing_delay, policy, adoption_share, ranks_listed_by_score=False,
    adopter_ranking_scores=None,
):
    """Descriptions of every (development plan, calendar plan) row where the simulation and reference disagree."""
    vulnerability_count = instance.vulnerability_count
    periods_by_plan = development_period_matrix(instance, capacity)
    listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
    costs = development_costs(instance, periods_by_plan, REFERENCE_COST_MULTIPLIER)
    development_rows, listing_rows, row_plans = reference_rows(instance, capacity, listing_delay)
    period_payoffs = simulate_period_payoffs(
        instance, development_rows, listing_rows, policy, adoption_share, ranks_listed_by_score,
        adopter_ranking_scores,
    )

    mismatches = []
    for row_index, (development_plan, calendar_plan) in enumerate(row_plans):
        trace = reference_trace(
            instance, plan_members(development_plan, vulnerability_count),
            plan_members(calendar_plan, vulnerability_count), policy, adoption_share,
            REFERENCE_COST_MULTIPLIER, listing_delay, capacity, ranks_listed_by_score=ranks_listed_by_score,
            adopter_ranking_scores=adopter_ranking_scores,
        )
        label = f"plans ({development_plan}, {calendar_plan})"
        if periods_below_horizon(periods_by_plan[development_plan]) != trace.development_periods:
            mismatches.append(f"{label}: development periods differ")
        if periods_below_horizon(listing_by_plan[calendar_plan]) != trace.listing_periods:
            mismatches.append(f"{label}: listing periods differ")
        if not np.allclose(period_payoffs[row_index], np.array(trace.period_payoffs), rtol=0, atol=PAYOFF_TOLERANCE):
            mismatches.append(f"{label}: period payoffs differ")
        if abs(costs[development_plan] - trace.development_cost) > PAYOFF_TOLERANCE:
            mismatches.append(f"{label}: development costs differ")
    return mismatches


def run_reference_cross_check(capacities=REFERENCE_CAPACITIES, reverses_adopter_ranking=False):
    """Check 2 over the fixed n = 6 settings; returns (rows compared, mismatch descriptions).

    ``capacities`` are the per-period development limits compared, None meaning no limit. With
    ``reverses_adopter_ranking`` the adopters sort by the negated public scores, the reverse of
    the order the rest keep. Covers exact and noisy public scores and both evidence tiers. Three
    things count as a mismatch because a path would otherwise go untested: comparing no instance
    whose public-score order differs from its true-score order, comparing no setting in which the
    score-ranked evidence tier changes a payoff, and reversing the adopters' ranking without
    changing a compared payoff.
    """
    rows_compared = 0
    reordered_instances = 0
    settings_changed_by_score_ranking = 0
    settings_changed_by_adopter_ranking = 0
    mismatches = []
    for seed in REFERENCE_SEEDS:
        for noise_scale in REFERENCE_SCORE_NOISE_SCALES:
            instance = generate_instance(
                seed, vulnerability_count=REFERENCE_VULNERABILITY_COUNT, score_noise_scale=noise_scale,
            )
            if not np.array_equal(ex_ante_order(instance.public_scores), ex_ante_order(instance.unit_payoffs)):
                reordered_instances += 1
            adopter_ranking_scores = None
            if reverses_adopter_ranking:
                adopter_ranking_scores = -instance.public_scores
            for capacity in capacities:
                for listing_delay in (SHORT_LISTING_DELAY, LONG_LISTING_DELAY):
                    development_rows, listing_rows, _ = reference_rows(instance, capacity, listing_delay)
                    for policy, adoption_share in REFERENCE_POLICY_SETTINGS:
                        for ranks_listed_by_score in REFERENCE_EVIDENCE_TIERS:
                            setting_mismatches = reference_mismatches(
                                instance, capacity, listing_delay, policy, adoption_share, ranks_listed_by_score,
                                adopter_ranking_scores,
                            )
                            for mismatch in setting_mismatches:
                                mismatches.append(
                                    f"seed {seed}, σ={noise_scale}, K={capacity}, L={listing_delay}, θ={policy}, "
                                    f"α={adoption_share}, score-ranked tier {ranks_listed_by_score}: {mismatch}",
                                )
                            rows_compared += (1 << REFERENCE_VULNERABILITY_COUNT) * len(REFERENCE_CALENDAR_PLANS)
                        proportional_payoffs = simulate_period_payoffs(
                            instance, development_rows, listing_rows, policy, adoption_share,
                        )
                        score_ranked_payoffs = simulate_period_payoffs(
                            instance, development_rows, listing_rows, policy, adoption_share, True,
                        )
                        settings_changed_by_score_ranking += int(
                            not np.array_equal(proportional_payoffs, score_ranked_payoffs),
                        )
                        adopter_ranked_payoffs = simulate_period_payoffs(
                            instance, development_rows, listing_rows, policy, adoption_share,
                            adopter_ranking_scores=adopter_ranking_scores,
                        )
                        settings_changed_by_adopter_ranking += int(
                            not np.array_equal(proportional_payoffs, adopter_ranked_payoffs),
                        )
    if reverses_adopter_ranking and settings_changed_by_adopter_ranking == 0:
        mismatches.append("reversing the adopters' ranking changes no compared payoff")
    if reordered_instances == 0:
        mismatches.append("no compared instance has a public-score order different from its true-score order")
    if settings_changed_by_score_ranking == 0:
        mismatches.append("the score-ranked evidence tier changes no compared payoff")
    return rows_compared, mismatches


def reference_timeliness_mismatches(instance, capacity, adoption_share, cost_multiplier):
    """(mismatch descriptions, whether the best plan's schedule changes with the listing delay) at β = ∞.

    Plans are compared by their development schedules, so two bitmasks that schedule the same
    developments count as the same plan.
    """
    periods_by_plan = development_period_matrix(instance, capacity)
    costs = development_costs(instance, periods_by_plan, cost_multiplier)
    status_quo_policy = POLICY_GRID[STATUS_QUO_INDEX]
    pair_losses_by_delay = {}
    best_plan_by_delay = {}
    for listing_delay in (SHORT_LISTING_DELAY, LONG_LISTING_DELAY):
        listing_by_plan = listing_period_matrix(instance, periods_by_plan, listing_delay)
        pair_losses = pair_loss_matrix(instance, periods_by_plan, listing_by_plan, status_quo_policy, adoption_share)
        pair_losses_by_delay[listing_delay] = pair_losses
        best_plan_by_delay[listing_delay] = int(np.argmax(best_response(endogenous_plan_table(pair_losses, costs))))
    timeliness = status_quo_timeliness(
        pair_losses_by_delay[SHORT_LISTING_DELAY], pair_losses_by_delay[LONG_LISTING_DELAY], costs, math.inf,
        instance.value_unit,
    )
    reference = reference_timeliness(instance, cost_multiplier, adoption_share, capacity)

    short_delay_schedule = periods_by_plan[best_plan_by_delay[SHORT_LISTING_DELAY]]
    long_delay_schedule = periods_by_plan[best_plan_by_delay[LONG_LISTING_DELAY]]
    mismatches = []
    if not np.array_equal(short_delay_schedule, periods_by_plan[reference.short_delay_plan]):
        mismatches.append("short-delay best plans schedule different developments")
    if not np.array_equal(long_delay_schedule, periods_by_plan[reference.long_delay_plan]):
        mismatches.append("long-delay best plans schedule different developments")
    compared_values = (
        ("total", timeliness.total, reference.total),
        ("fixed-behaviour", timeliness.fixed_behaviour, reference.fixed_behaviour),
        ("response-shift", timeliness.response_shift, reference.response_shift),
    )
    for label, value, reference_value in compared_values:
        if not abs(value - reference_value) <= PAYOFF_TOLERANCE:
            mismatches.append(f"{label} values differ: {value!r} against {reference_value!r}")
    return mismatches, not np.array_equal(short_delay_schedule, long_delay_schedule)


def run_reference_timeliness_check():
    """Timeliness decomposition against the independent reference; returns (cases compared, mismatches).

    Comparing no case whose best plan's schedule changes with the listing delay counts as a
    mismatch, because the response-shift term would then be zero everywhere and go untested.
    """
    cases_compared = 0
    cases_with_shifted_plan = 0
    mismatches = []
    for seed in REFERENCE_SEEDS:
        for noise_scale in REFERENCE_SCORE_NOISE_SCALES:
            instance = generate_instance(
                seed, vulnerability_count=REFERENCE_VULNERABILITY_COUNT, score_noise_scale=noise_scale,
            )
            for capacity in (None, 1):
                for adoption_share in REFERENCE_TIMELINESS_ADOPTION_SHARES:
                    for cost_multiplier in REFERENCE_TIMELINESS_COST_MULTIPLIERS:
                        case_mismatches, plan_shifts = reference_timeliness_mismatches(
                            instance, capacity, adoption_share, cost_multiplier,
                        )
                        for mismatch in case_mismatches:
                            mismatches.append(
                                f"seed {seed}, σ={noise_scale}, K={capacity}, α={adoption_share}, "
                                f"F={cost_multiplier}: {mismatch}",
                            )
                        cases_compared += 1
                        cases_with_shifted_plan += int(plan_shifts)
    if cases_with_shifted_plan == 0:
        mismatches.append("no compared case has differently scheduled best plans under the two listing delays")
    return cases_compared, mismatches


def check_shared_score_noise(seeds, noise_scales):
    """Every noise scale of a seed shares one ε, and a zero scale leaves the public score equal to s."""
    for seed in seeds:
        exact_instance = generate_instance(seed)
        if not np.array_equal(exact_instance.public_scores, exact_instance.unit_payoffs):
            raise AssertionError(f"seed {seed}: a zero noise scale changes the public scores")
        for noise_scale in noise_scales:
            instance = generate_instance(seed, score_noise_scale=noise_scale)
            if not np.array_equal(instance.score_noise, exact_instance.score_noise):
                raise AssertionError(f"seed {seed}: score noise differs at scale {noise_scale}")
            if not np.array_equal(instance.unit_payoffs, exact_instance.unit_payoffs):
                raise AssertionError(f"seed {seed}: true unit payoffs differ at scale {noise_scale}")


def first_plan_by_schedule(periods_by_plan):
    """[plan] smallest bitmask that schedules the same developments as the plan."""
    first_plan_of_schedule = {}
    first_plans = np.empty(len(periods_by_plan), dtype=int)
    for plan, schedule in enumerate(periods_by_plan):
        first_plans[plan] = first_plan_of_schedule.setdefault(tuple(schedule.tolist()), plan)
    return first_plans


def best_response_margin(plan_table, first_plans, value_unit):
    """Net value, in value units, by which the best plan beats every differently scheduled plan.

    Rounding in a plan's net value is around 1e-13 value units. A margin near that size means
    floating point cannot tell which of two different behaviours is the best response; plans
    sharing the best plan's schedule are the same behaviour and are left out. Infinite when every
    plan shares one schedule.
    """
    net_values = plan_table.attacker_values
    best_plan = int(np.argmax(net_values))
    is_scheduled_differently = first_plans != first_plans[best_plan]
    if not is_scheduled_differently.any():
        return math.inf
    return float(net_values[best_plan] - net_values[is_scheduled_differently].max()) / value_unit


def smallest_best_response_margin(pair_losses_by_policy, plan_costs, value_unit, first_plans):
    """Smallest best_response_margin over every policy's table in both catalogs at β = ∞."""
    tables = catalog_plan_tables(pair_losses_by_policy, plan_costs, math.inf, value_unit)
    smallest_margin = math.inf
    for catalog in CATALOGS:
        for plan_table in tables[catalog]:
            smallest_margin = min(smallest_margin, best_response_margin(plan_table, first_plans, value_unit))
    return smallest_margin


def check_unresponsive_timeliness(response_shifts, status_quo_losses):
    """At β = 0 the attacker does not respond to the listing delay, so the response-shift term vanishes.

    Both arrays have one entry per case: the response-shift term and the short-delay status-quo
    loss it is measured against.
    """
    if not np.all(np.isfinite(response_shifts)):
        raise AssertionError("non-finite timeliness values at β = 0")
    if np.any(np.abs(response_shifts) > UNRESPONSIVE_SHIFT_RELATIVE_TOLERANCE * status_quo_losses):
        raise AssertionError("the response-shift term is not zero at β = 0")


def value_reproduction_mismatches(sealed_values, recomputed_values):
    """Ways ``recomputed_values`` fails to reproduce ``sealed_values`` of the same shape.

    Values must be finite, exactly zero wherever the sealed value is zero, and otherwise within
    REPRODUCTION_RELATIVE_TOLERANCE of it.
    """
    if sealed_values.shape != recomputed_values.shape:
        return [f"shapes differ: {sealed_values.shape} against {recomputed_values.shape}"]
    if not (np.all(np.isfinite(sealed_values)) and np.all(np.isfinite(recomputed_values))):
        return ["non-finite response losses"]

    mismatches = []
    is_sealed_zero = sealed_values == 0.0
    if np.any(recomputed_values[is_sealed_zero] != 0.0):
        mismatches.append("a sealed zero is reproduced as a non-zero value")
    relative_gaps = np.abs(recomputed_values - sealed_values)[~is_sealed_zero] / np.abs(sealed_values[~is_sealed_zero])
    if relative_gaps.size and relative_gaps.max() > REPRODUCTION_RELATIVE_TOLERANCE:
        mismatches.append(f"largest relative difference {relative_gaps.max():.3g} exceeds the tolerance")
    return mismatches


def difference_reproduction_mismatches(sealed_minuends, sealed_subtrahends, recomputed_differences):
    """Ways ``recomputed_differences`` fails to reproduce ``sealed_minuends - sealed_subtrahends``.

    Subtracting two close losses magnifies their relative rounding, so the tolerance is absolute:
    REPRODUCTION_RELATIVE_TOLERANCE times the summed magnitudes of the two sealed losses.
    """
    if not np.all(np.isfinite(recomputed_differences)):
        return ["non-finite loss differences"]
    gaps = np.abs(recomputed_differences - (sealed_minuends - sealed_subtrahends))
    allowed_gaps = REPRODUCTION_RELATIVE_TOLERANCE * (np.abs(sealed_minuends) + np.abs(sealed_subtrahends))
    if np.any(gaps > allowed_gaps):
        return [f"a loss difference is off by {gaps.max():.3g}, beyond the tolerance"]
    return []


def reproduction_mismatches(sealed_losses, recomputed_losses, selection_count):
    """Ways ``recomputed_losses`` fails to reproduce ``sealed_losses``, including the policies they select.

    Beyond value_reproduction_mismatches, the first ``selection_count`` instances must select
    identical policies from both arrays in every cell, catalog and rationality level, since a
    difference inside the tolerance can still cross a tie boundary.
    """
    mismatches = value_reproduction_mismatches(sealed_losses, recomputed_losses)
    if sealed_losses.shape != recomputed_losses.shape or "non-finite response losses" in mismatches:
        return mismatches

    for cell_index in np.ndindex(sealed_losses.shape[:-5]):
        for catalog_index in range(len(CATALOGS)):
            for rationality_index in range(len(RATIONALITY_LEVELS)):
                case = cell_index + (slice(0, selection_count), catalog_index, rationality_index)
                sealed_choice = choose_policies(sealed_losses[case].mean(axis=0))
                recomputed_choice = choose_policies(recomputed_losses[case].mean(axis=0))
                if sealed_choice != recomputed_choice:
                    mismatches.append(
                        f"policies differ in cell {cell_index}, catalog {catalog_index}, rationality {rationality_index}",
                    )
    return mismatches


def calendar_distribution(plan_probabilities, listing_by_plan):
    """{listing calendar: probability} realised when plans are drawn with ``plan_probabilities``."""
    distribution = {}
    for plan_mask, probability in enumerate(plan_probabilities):
        if probability == 0.0:
            continue
        calendar = tuple(listing_by_plan[plan_mask].tolist())
        distribution[calendar] = distribution.get(calendar, 0.0) + probability
    return distribution


def distinct_calendar_losses(instance, periods_by_plan, listing_by_plan, adoption_share):
    """{listing calendar: [development plan] status-quo loss}, simulated once per distinct calendar."""
    calendars = []
    for listing_row in listing_by_plan:
        calendar = tuple(listing_row.tolist())
        if calendar not in calendars:
            calendars.append(calendar)
    plan_count = len(periods_by_plan)
    development_rows = np.tile(periods_by_plan, (len(calendars), 1))
    listing_rows = np.repeat(np.array(calendars), plan_count, axis=0)
    period_payoffs = simulate_period_payoffs(
        instance, development_rows, listing_rows, POLICY_GRID[STATUS_QUO_INDEX], adoption_share,
    )
    losses = period_payoffs.sum(axis=(1, 2)).reshape(len(calendars), plan_count)
    losses_by_calendar = {}
    for calendar_index, calendar in enumerate(calendars):
        losses_by_calendar[calendar] = losses[calendar_index]
    return losses_by_calendar


def calendar_distribution_gap(first_distribution, second_distribution):
    """Largest absolute probability difference over the union of calendars in two distributions.

    Raises ValueError on a non-finite difference, which ``max`` would otherwise silently drop.
    """
    largest_gap = 0.0
    for calendar in set(first_distribution) | set(second_distribution):
        gap = abs(first_distribution.get(calendar, 0.0) - second_distribution.get(calendar, 0.0))
        if not math.isfinite(gap):
            raise ValueError(f"non-finite calendar probability difference for calendar {calendar}")
        largest_gap = max(largest_gap, gap)
    return largest_gap


@dataclass(frozen=True)
class CalendarCheckDeviations:
    distribution_gap: float
    relative_loss_gap: float


def exogenous_calendar_deviations(pair_losses_by_policy, plan_costs, value_unit, listing_by_plan, losses_by_calendar):
    """Check 3 at every rationality level, in two steps.

    ``distribution_gap``: the calendar distribution the exogenous tables use, against the one the
    endogenous status-quo response realises, compared calendar by calendar.
    ``relative_loss_gap``: the exogenous status-quo table, against the same table rebuilt by
    weighting one simulation per distinct calendar with the exogenous calendar distribution.
    """
    largest_distribution_gap = 0.0
    largest_loss_gap = 0.0
    for rationality in RATIONALITY_LEVELS:
        tables = catalog_plan_tables(pair_losses_by_policy, plan_costs, rationality, value_unit)
        realised_response = attacker_response(tables["endogenous"][STATUS_QUO_INDEX], rationality, value_unit)
        realised_distribution = calendar_distribution(realised_response, listing_by_plan)
        exogenous_distribution = calendar_distribution(
            tables["exogenous_calendar_plan_probabilities"], listing_by_plan,
        )
        largest_distribution_gap = max(
            largest_distribution_gap, calendar_distribution_gap(realised_distribution, exogenous_distribution),
        )

        rebuilt_losses = np.zeros(len(plan_costs))
        for calendar, probability in exogenous_distribution.items():
            rebuilt_losses += probability * losses_by_calendar[calendar]
        exogenous_losses = tables["exogenous"][STATUS_QUO_INDEX].defender_losses
        if not np.all(np.isfinite(rebuilt_losses)):
            raise ValueError("non-finite rebuilt exogenous losses")
        scale = max(float(np.abs(exogenous_losses).max()), 1.0)
        largest_loss_gap = max(largest_loss_gap, float(np.abs(rebuilt_losses - exogenous_losses).max()) / scale)
    return CalendarCheckDeviations(largest_distribution_gap, largest_loss_gap)
