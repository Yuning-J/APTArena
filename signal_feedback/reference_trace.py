"""Independent period-by-period reference trace of the signal-feedback model.

Serves SPEC.md section 7, check 2, SCORE_QUALITY_SPEC.md section 7, checks 2 and 8,
POLICY_BOUNDARY_SPEC.md section 8, check 2, and EXPLOIT_PREDICTION_SPEC.md section 7, check 2.
Written from SPEC.md sections 3, 3.1, 4, 6 and 7, SCORE_QUALITY_SPEC.md sections 3 and 5,
POLICY_BOUNDARY_SPEC.md section 3 and EXPLOIT_PREDICTION_SPEC.md section 2.3 alone, as plain
scalar loops, so that its attack payoffs, development cost, listing periods and
evidence-timeliness decomposition can be compared against the main implementation on n = 6
instances.

Reading choices where the specification leaves room (each is the most literal reading):
- Plans are sets of vulnerability indices; the order and any repetition inside the tuple are ignored.
- Scheduling is greedy in the section 7 sort order: each vulnerability, in turn, takes the earliest
  period >= its publication period that still has a development slot; earlier placements are
  never revisited.
- The calendar plan is scheduled with the same capacity K as the development plan. A calendar-plan
  vulnerability that does not fit within the horizon is never listed.
- U_i(t) is the unpatched count of both groups at the start of period t, before that period's
  patching. A vulnerability that is not developed, or developed later than t, pays 0 in period t.
- Baseline patching, the evidence tier and the ex-ante tier are applied by each group in that order,
  each group on its own unpatched counts with its own budget. The proportional evidence tier splits
  its budget in proportion to the group's post-baseline unpatched counts of the listed
  vulnerabilities.
- With alpha = 1 the status-quo group holds zero instances and zero budget.
- The ex-ante tier of each group orders vulnerabilities by that group's ranking score descending,
  compared as exact floating-point values, equal scores by the smaller index. The status-quo
  group always ranks by the public score (Instance.public_scores, s_i * exp(sigma * epsilon_i)).
  The adopting group ranks by adopter_ranking_scores when they are given and by the public score
  otherwise. Payoffs, v_unit, the scheduling order (s_i * N_i) and development cost use the true
  s_i; the proportional evidence tier uses no score.
- Adopter ranking scores (EXPLOIT_PREDICTION_SPEC.md section 2.3): the caller supplies the
  finished score of each vulnerability, the predicted probability for the probability rule and
  its product with the public score for the product rule. The trace only sorts by it and applies
  no tolerance, so two scores tie only when they are the same floating-point value.
- Adopter ranking scores: EXPLOIT_PREDICTION_SPEC.md uses them at theta = 0 (section 2.3) and at
  theta = 0.8 with the proportional evidence tier (section 6, item 4), never with the
  score-ranked evidence tier. The trace accepts them under every policy, and with
  ranks_listed_by_score it ranks the listed vulnerabilities by the same scores, so that the
  adopting group follows one order in both tiers.
- Score-ranked evidence tier (ranks_listed_by_score): the adopting group spends theta * budget on
  the listed vulnerabilities in the order of its ex-ante tier, each patched completely before the
  next, and the unspent part joins (1 - theta) * budget in the ex-ante tier. With theta = 1 and
  the public-score order this is the policy "evidence plus score" (证据加评分) of
  POLICY_BOUNDARY_SPEC.md section 3. The specification defines that policy at theta = 1 only; for
  any other theta the trace keeps the two-tier budget split. The status-quo group always uses the
  proportional tier.
- Score-ranked evidence tier: "published and listed" is read as listed, because a listed
  vulnerability is always published (lambda_i = w_i + D_obs + L with w_i >= tau_i).
- Score-ranked evidence tier: the policy's second pass, over "the remaining published
  vulnerabilities in the same order", is the ex-ante tier run over all published vulnerabilities.
  At theta = 1 that tier holds only evidence-tier leftover, and leftover exists only once every
  listed vulnerability is fully patched, so the listed ones take nothing from it.
- Timeliness: the plan table of each listing delay is taken in the endogenous catalog (every plan
  is its own calendar plan) with both groups on theta_0, so adoption_share only splits instances
  and budget between two groups that follow the same policy.
- Timeliness: the best response at beta = infinity is the plan with the largest net value under
  exact floating-point comparison; among exactly equal values the smallest bitmask wins. The 1e-9
  tie tolerance of SPEC.md section 5 is stated for the defender's argmin and is not applied to the
  attacker.
- Timeliness: a plan's loss adds its period payoffs in period order and, within a period, in index
  order. V_response is computed as V_total - V_fixed, not as a separate difference of losses.
"""

from dataclasses import dataclass

from signal_feedback.instances import (
    BASELINE_PATCH_RATE,
    HORIZON,
    OBSERVATION_DELAY,
    STATUS_QUO_POLICY,
)

SHORT_LISTING_DELAY = 1
LONG_LISTING_DELAY = 3


@dataclass(frozen=True)
class ReferenceTrace:
    """Outcome of one attacker plan against one defender configuration.

    development_periods: {vulnerability index: development period w_i}, developed vulnerabilities only.
    listing_periods: {vulnerability index: listing period lambda_i}, only those listed before the horizon.
    period_payoffs: period_payoffs[t][i] is the attack payoff from vulnerability i in period t.
    development_cost: sum over developed vulnerabilities of F * c_i * v_unit.
    """

    development_periods: dict
    listing_periods: dict
    period_payoffs: list
    development_cost: float


@dataclass(frozen=True)
class ReferenceTimeliness:
    """Evidence-timeliness decomposition at beta = infinity under the status-quo policy.

    With l_L(S) the defender loss of plan S at listing delay L, and S_1, S_3 the attacker's best
    responses at L = 1 and L = 3 (SCORE_QUALITY_SPEC.md section 5):

    total: V_total = l_3(S_3) - l_1(S_1).
    fixed_behaviour: V_fixed = l_3(S_1) - l_1(S_1).
    response_shift: V_response = V_total - V_fixed.
    short_delay_plan: bitmask of S_1; bit i is set exactly when the plan contains vulnerability i.
    long_delay_plan: bitmask of S_3, in the same encoding.
    """

    total: float
    fixed_behaviour: float
    response_shift: float
    short_delay_plan: int
    long_delay_plan: int


def schedule_development(instance, plan, capacity_per_period):
    """Return {vulnerability index: development period} for the plan under the section 7 rule.

    Vulnerabilities are ordered by publication period, then by s_i * N_i descending, then by index.
    Each takes the earliest period >= tau_i with fewer than capacity_per_period developments
    (no limit when capacity_per_period is None). One that finds no period below the horizon is
    left out of the result, i.e. it is not developed.
    """
    unit_payoffs = instance.unit_payoffs
    sort_keys = []
    for vulnerability in sorted(set(plan)):
        publication_period = int(instance.publication_periods[vulnerability])
        opening_value = float(unit_payoffs[vulnerability]) * float(instance.exposed_counts[vulnerability])
        sort_keys.append((publication_period, -opening_value, vulnerability))
    sort_keys.sort()

    developments_per_period = [0] * HORIZON
    development_periods = {}
    for publication_period, _negative_opening_value, vulnerability in sort_keys:
        for period in range(publication_period, HORIZON):
            has_slot = capacity_per_period is None or developments_per_period[period] < capacity_per_period
            if has_slot:
                developments_per_period[period] += 1
                development_periods[vulnerability] = period
                break
    return development_periods


def listing_periods_from_schedule(instance, development_periods, listing_delay):
    """Return {vulnerability index: lambda_i} with lambda_i = w_i + D_obs + L, for m_i = 1 and lambda_i < T."""
    listing_periods = {}
    for vulnerability, development_period in development_periods.items():
        if not bool(instance.has_remedy[vulnerability]):
            continue
        listing_period = development_period + OBSERVATION_DELAY + listing_delay
        if listing_period < HORIZON:
            listing_periods[vulnerability] = listing_period
    return listing_periods


def order_by_descending_score(ranking_scores):
    """Vulnerability indices by ranking score descending, ties broken by index ascending.

    ranking_scores holds one score per vulnerability, indexed by vulnerability.
    """
    sort_keys = []
    for vulnerability, ranking_score in enumerate(ranking_scores):
        sort_keys.append((-float(ranking_score), vulnerability))
    sort_keys.sort()
    ordered_vulnerabilities = []
    for _negative_ranking_score, vulnerability in sort_keys:
        ordered_vulnerabilities.append(vulnerability)
    return ordered_vulnerabilities


def ex_ante_order(instance):
    """Vulnerability indices by public score descending, ties broken by index ascending."""
    return order_by_descending_score(instance.public_scores)


def patch_in_order(unpatched_counts, ordered_vulnerabilities, budget):
    """Patch the given vulnerabilities one after another, updating unpatched_counts in place.

    Each vulnerability is patched completely before the next one receives anything. Returns the
    budget that remains, which is positive only when every given vulnerability ends fully patched.
    """
    remaining_budget = budget
    for vulnerability in ordered_vulnerabilities:
        instances_patched = min(remaining_budget, unpatched_counts[vulnerability])
        unpatched_counts[vulnerability] -= instances_patched
        remaining_budget -= instances_patched
    return remaining_budget


def patch_listed_proportionally(unpatched_counts, evidence_budget, period, listing_periods):
    """Split the evidence budget over the listed vulnerabilities in proportion to their unpatched counts.

    Updates unpatched_counts in place and returns the evidence-tier leftover: a budget that covers
    every listed instance patches them all and leaves the excess, a smaller one is spent in full.
    """
    listed_vulnerabilities = []
    for vulnerability, listing_period in listing_periods.items():
        if listing_period <= period:
            listed_vulnerabilities.append(vulnerability)
    listed_unpatched_total = 0.0
    for vulnerability in listed_vulnerabilities:
        listed_unpatched_total += unpatched_counts[vulnerability]

    if evidence_budget >= listed_unpatched_total:
        for vulnerability in listed_vulnerabilities:
            unpatched_counts[vulnerability] = 0.0
        return evidence_budget - listed_unpatched_total
    for vulnerability in listed_vulnerabilities:
        share = unpatched_counts[vulnerability] / listed_unpatched_total
        unpatched_counts[vulnerability] -= evidence_budget * share
    return 0.0


def patch_listed_by_score(unpatched_counts, evidence_budget, period, listing_periods, patch_order):
    """Spend the evidence budget on the listed vulnerabilities one after another in patch_order.

    Updates unpatched_counts in place and returns the evidence-tier leftover.
    """
    listed_in_patch_order = []
    for vulnerability in patch_order:
        listing_period = listing_periods.get(vulnerability)
        if listing_period is not None and listing_period <= period:
            listed_in_patch_order.append(vulnerability)
    return patch_in_order(unpatched_counts, listed_in_patch_order, evidence_budget)


def patch_group_for_period(
    instance,
    unpatched_counts,
    policy,
    group_budget,
    period,
    listing_periods,
    patch_order,
    ranks_listed_by_score=False,
):
    """Apply one period's patching for one organisation group, updating unpatched_counts in place.

    Order: baseline patching of published vulnerabilities, then the evidence tier (policy * budget
    over the listed vulnerabilities: one after another in patch_order when ranks_listed_by_score,
    otherwise in proportion to their unpatched counts), then the ex-ante tier ((1 - policy) * budget
    plus the evidence-tier leftover, filled by patch_order over published vulnerabilities). Budget
    left after both tiers is discarded.
    """
    published_in_patch_order = []
    for vulnerability in patch_order:
        if period >= int(instance.publication_periods[vulnerability]):
            published_in_patch_order.append(vulnerability)

    for vulnerability in published_in_patch_order:
        unpatched_counts[vulnerability] *= 1.0 - BASELINE_PATCH_RATE

    evidence_budget = policy * group_budget
    if ranks_listed_by_score:
        evidence_leftover = patch_listed_by_score(
            unpatched_counts, evidence_budget, period, listing_periods, patch_order
        )
    else:
        evidence_leftover = patch_listed_proportionally(unpatched_counts, evidence_budget, period, listing_periods)

    ex_ante_budget = (1.0 - policy) * group_budget + evidence_leftover
    patch_in_order(unpatched_counts, published_in_patch_order, ex_ante_budget)


def reference_trace(
    instance,
    development_plan,
    calendar_plan,
    policy,
    adoption_share,
    cost_multiplier,
    listing_delay,
    capacity_per_period,
    *,
    ranks_listed_by_score=False,
    adopter_ranking_scores=None,
):
    """Simulate the event chain period by period and return the reference trace.

    development_plan decides which vulnerabilities are exploited and from when; calendar_plan decides
    the listing calendar through its own development schedule. policy is theta of the adopting group
    (share adoption_share of every vulnerability's instances and of the budget); the remaining group
    uses STATUS_QUO_POLICY. cost_multiplier is F, listing_delay is L, capacity_per_period is K
    (None for unlimited). ranks_listed_by_score selects the adopting group's evidence tier: False
    splits its budget in proportion to unpatched counts, True patches the listed vulnerabilities one
    after another in the adopting group's order. The remaining group's evidence tier is always
    proportional.

    adopter_ranking_scores sets the adopting group's order: one score per vulnerability, sorted
    descending with equal scores by the smaller index, used by its ex-ante tier and by its
    score-ranked evidence tier. None puts the adopting group on the public-score order. The
    remaining group orders by the public score in every case.
    """
    vulnerability_count = instance.vulnerability_count
    unit_payoffs = instance.unit_payoffs
    total_budget = instance.patch_budget

    development_periods = schedule_development(instance, development_plan, capacity_per_period)
    calendar_development_periods = schedule_development(instance, calendar_plan, capacity_per_period)
    listing_periods = listing_periods_from_schedule(instance, calendar_development_periods, listing_delay)

    development_cost = 0.0
    for vulnerability in development_periods:
        development_cost += (
            cost_multiplier * float(instance.development_difficulties[vulnerability]) * instance.value_unit
        )

    public_score_order = ex_ante_order(instance)
    if adopter_ranking_scores is None:
        adopter_patch_order = public_score_order
    else:
        adopter_patch_order = order_by_descending_score(adopter_ranking_scores)

    group_shares = [adoption_share, 1.0 - adoption_share]
    group_policies = [policy, STATUS_QUO_POLICY]
    group_ranks_listed_by_score = [ranks_listed_by_score, False]
    group_patch_orders = [adopter_patch_order, public_score_order]
    group_unpatched_counts = []
    for group_share in group_shares:
        unpatched_counts = []
        for vulnerability in range(vulnerability_count):
            unpatched_counts.append(group_share * float(instance.exposed_counts[vulnerability]))
        group_unpatched_counts.append(unpatched_counts)

    period_payoffs = []
    for period in range(HORIZON):
        payoffs_this_period = []
        for vulnerability in range(vulnerability_count):
            development_period = development_periods.get(vulnerability)
            if development_period is None or development_period > period:
                payoffs_this_period.append(0.0)
                continue
            unpatched_total = 0.0
            for unpatched_counts in group_unpatched_counts:
                unpatched_total += unpatched_counts[vulnerability]
            payoffs_this_period.append(float(unit_payoffs[vulnerability]) * unpatched_total)
        period_payoffs.append(payoffs_this_period)

        for group_index in range(len(group_shares)):
            patch_group_for_period(
                instance,
                group_unpatched_counts[group_index],
                group_policies[group_index],
                group_shares[group_index] * total_budget,
                period,
                listing_periods,
                group_patch_orders[group_index],
                ranks_listed_by_score=group_ranks_listed_by_score[group_index],
            )

    return ReferenceTrace(
        development_periods=development_periods,
        listing_periods=listing_periods,
        period_payoffs=period_payoffs,
        development_cost=development_cost,
    )


def plan_from_bitmask(plan_bitmask, vulnerability_count):
    """Vulnerability indices whose bit is set in plan_bitmask, in ascending order."""
    plan = []
    for vulnerability in range(vulnerability_count):
        if (plan_bitmask >> vulnerability) & 1:
            plan.append(vulnerability)
    return tuple(plan)


def total_attack_payoff(trace):
    """Defender loss of a trace: its attack payoffs summed over all periods and vulnerabilities."""
    total_payoff = 0.0
    for payoffs_this_period in trace.period_payoffs:
        for payoff in payoffs_this_period:
            total_payoff += payoff
    return total_payoff


def status_quo_plan_table(instance, cost_multiplier, adoption_share, listing_delay, capacity_per_period):
    """Return (defender_losses, attacker_net_values) over all 2^n plans, each indexed by plan bitmask.

    Every plan is traced in the endogenous catalog (it is its own calendar plan) with both groups on
    STATUS_QUO_POLICY. A plan's defender loss is its total attack payoff; its attacker net value is
    that loss minus its development cost.
    """
    vulnerability_count = instance.vulnerability_count
    defender_losses = []
    attacker_net_values = []
    for plan_bitmask in range(2**vulnerability_count):
        plan = plan_from_bitmask(plan_bitmask, vulnerability_count)
        trace = reference_trace(
            instance,
            plan,
            plan,
            STATUS_QUO_POLICY,
            adoption_share,
            cost_multiplier,
            listing_delay,
            capacity_per_period,
        )
        defender_loss = total_attack_payoff(trace)
        defender_losses.append(defender_loss)
        attacker_net_values.append(defender_loss - trace.development_cost)
    return defender_losses, attacker_net_values


def best_response_plan(attacker_net_values):
    """Bitmask of the plan with the highest net value; among equal values the smallest bitmask."""
    best_plan = 0
    for plan_bitmask in range(1, len(attacker_net_values)):
        if attacker_net_values[plan_bitmask] > attacker_net_values[best_plan]:
            best_plan = plan_bitmask
    return best_plan


def reference_timeliness(instance, cost_multiplier, adoption_share, capacity_per_period):
    """Return the evidence-timeliness decomposition of the instance at full rationality.

    Both organisation groups follow STATUS_QUO_POLICY in the endogenous catalog. Under each of the
    two listing delays the attacker best-responds over all 2^n plans, and the decomposition compares
    the losses of the two best responses as defined on ReferenceTimeliness. cost_multiplier is F,
    adoption_share is alpha and capacity_per_period is K (None for unlimited).
    """
    short_delay_losses, short_delay_net_values = status_quo_plan_table(
        instance, cost_multiplier, adoption_share, SHORT_LISTING_DELAY, capacity_per_period
    )
    long_delay_losses, long_delay_net_values = status_quo_plan_table(
        instance, cost_multiplier, adoption_share, LONG_LISTING_DELAY, capacity_per_period
    )
    short_delay_plan = best_response_plan(short_delay_net_values)
    long_delay_plan = best_response_plan(long_delay_net_values)

    total = long_delay_losses[long_delay_plan] - short_delay_losses[short_delay_plan]
    fixed_behaviour = long_delay_losses[short_delay_plan] - short_delay_losses[short_delay_plan]
    return ReferenceTimeliness(
        total=total,
        fixed_behaviour=fixed_behaviour,
        response_shift=total - fixed_behaviour,
        short_delay_plan=short_delay_plan,
        long_delay_plan=long_delay_plan,
    )
