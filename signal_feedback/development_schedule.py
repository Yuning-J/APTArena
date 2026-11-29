"""Map an attacker plan to development periods under the fixed ordering rule of SPEC.md section 7."""


def development_periods(plan, publication_periods, opening_values, capacity_per_period, horizon):
    """Return {vulnerability index: development period} for the members of ``plan``.

    Members are ordered by publication period, then by descending opening value (the
    single-period payoff at publication supplied by the environment), then by index.
    Each member takes the earliest period at or after its publication that still has
    capacity. Members that find no period before ``horizon`` are left out, which the
    environment treats as not developed.

    ``capacity_per_period`` is a positive integer, or None for no limit.
    """
    if capacity_per_period is not None and capacity_per_period < 1:
        raise ValueError("capacity_per_period must be a positive integer or None")

    ordered_members = sorted(
        plan,
        key=lambda index: (publication_periods[index], -opening_values[index], index),
    )
    developments_per_period = [0] * horizon
    periods_by_vulnerability = {}
    for index in ordered_members:
        period = publication_periods[index]
        while period < horizon and capacity_per_period is not None and (
            developments_per_period[period] >= capacity_per_period
        ):
            period += 1
        if period < horizon:
            developments_per_period[period] += 1
            periods_by_vulnerability[index] = period
    return periods_by_vulnerability
