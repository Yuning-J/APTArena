# Evidence-first versus score-first, specification v6

> English translation prepared after the freeze. The Chinese original is held in the private project archive.
>
> - **Freeze tag** `freeze/signal-feedback-spec-v6.1`
> - **Frozen commit** `aea800ea935988c8e95fe40c2fe93bae49e06e25`
> - **Original path** `docs/signal_feedback/POLICY_BOUNDARY_SPEC.md`
> - **SHA-256 of the original file bytes** `df90e437e360fb9a9dba623f519195280766cbe3e6ab987ea2e8bf84a1dedfb1`

**Status.** Version v6.1 was frozen before computing any losses on the registered seeds. Section 12 records the revisions.

This is a separate test on new synthetic instances, without empirical data or language-model inference. It preserves the specifications, results, and conclusions of v4.3 and v5.1.

## 1. Research questions

> As exploit development becomes cheaper, does patching listed vulnerabilities first lose to patching by public score below some cost? At a fixed cost, does the better rule depend on score quality? How much does the attacker's response to each rule affect the comparison?

- The tests use cells and hypothesized directions identified in Section 8 of the v5.1 results, an analysis conducted after those results were opened. This test uses fresh seeds.
- Earlier rounds compared anticipating and fixed-input selectors whose policies were chosen on a selection set. This round compares fixed rules, so it has no selection set.
- The test concerns the ordering of the two rules. Section 6 describes intermediate budget shares separately.
- CISA replaced BOD 22-01 with BOD 26-04 in 2026. The new directive uses KEV status together with asset exposure, exploit automatability, and technical impact. This motivates the question. The experiment compares rules in a synthetic model.

## 2. Inherited model

Use Sections 3, 4, and 7 of `SPEC.md` and Section 3 of `SCORE_QUALITY_SPEC.md` for the event sequence, budget, baseline repair, two-tier policies, attack plans, quantal response, and noisy public scores.

Use only the endogenous catalog. Evaluate every plan with its own listing calendar, so the full plan-by-calendar matrices are unnecessary. The study has no fixed-input, anticipating, or repeated-refitting selector.

## 3. Policies and estimands

| Policy | Definition |
| --- | --- |
| Evidence-first | θ = 1. Allocate the budget first to listed vulnerabilities in proportion to remaining unpatched counts, repairing the same fraction of each. Spend any remainder in publication-score order on the remaining vulnerabilities. |
| Score-first | θ = 0. Spend the entire budget in publication-score order, regardless of listing. |
| Evidence-plus-score | After baseline repair, the adopting group uses its own budget to fill published, listed vulnerabilities in descending publication-score order, then other published vulnerabilities in the same order. Break score ties by index. |
| Status quo | θ = 0.8. Provides the loss scale and the common response. |

- The nonadopting group always uses the status quo θ_0 = 0.8.
- Evidence-plus-score is new to this round and has no observations from earlier rounds. Its comparisons are prespecified and descriptive (Section 6).
- Calculate all 11 shares θ ∈ {0, 0.1, …, 1} to describe the lowest-loss share in each cell.

Write ℓ_π(S) for defender loss under policy π when plan S uses its own calendar. Let P_π be the attacker's response distribution to π. Use subscripts E, S, and 0 for evidence-first, score-first, and the status quo.

| Estimand | Definition | Interpretation |
| --- | --- | --- |
| D | Σ_S P_E(S) ℓ_E(S) − Σ_S P_S(S) ℓ_S(S) | Difference when each rule faces its own response |
| D_common | Σ_S P_0(S) · [ℓ_E(S) − ℓ_S(S)] | Difference under a common distribution, the response to the status quo |
| D_response | D − D_common | Contribution of allowing the attacker to respond separately to each rule |

Positive D favors score-first and negative D favors evidence-first. D_common preserves how development cost affects event frequency under the reference policy and holds that response fixed across candidates.

## 4. Grid

| Dimension | Values |
| --- | --- |
| Score quality q | 0.55, 0.60, 0.70, 0.80, 0.90, 1.00 |
| Development cost F | F_0 · 2^(k/4) for integer k = −12, …, 8, giving 21 levels from 0.125 F_0 to 4 F_0 |
| Adoption share α | 1, 0.3 |
| Listing delay L | 1, 3 |
| Development capacity K | ∞, 1 |
| Response sensitivity β | 0, 1, 4, 16, ∞ |

- Specify cost levels by integer k.
- The noise standard deviations for qualities 0.55, 0.70, 0.90, and 1.00 are the v5.1 values 6.358716, 1.483250, 0.527066, and 0. The same formula gives 3.138309 and 0.882668 for the new qualities 0.60 and 0.80.
- Retain F_0 = 2^(1/4) without recalibration.
- All 400 instances with seeds 40000–40399 are for evaluation. Implementation pilots use only 49000–49009. These seeds do not overlap earlier runs.
- The main setting is α = 1, β = 4, L = 1. Full adoption addresses which rule the whole population should use. The finite β = 4 setting follows v5.1.

## 5. Prespecified tests

Use 5,000 paired bootstrap resamples of instances with seed 20261129 and 95% percentile intervals. Within a resample draw the same instances across all cells of a contrast.

Average the specified cells within each instance, weighting K ∈ {∞, 1} equally. The denominator is the mean status-quo loss in those cells. If it is below 1% of mean no-patching loss, report the difference in loss units only and classify the contrast as failing.

A contrast **meets the criterion** if its interval excludes 0 in the prespecified direction and the absolute point estimate is at least 2% of the denominator. The 2% threshold applies to the point estimate. Intervals are pointwise.

All tests use D in the main setting. Report the estimate and interval for each K separately as well.

### 5.1 Primary tests

| ID | Quality | Cost levels k | Direction | Interpretation |
| --- | --- | --- | --- | --- |
| C1 | 1.00 | −8, −6, −4 (0.25–0.5 F_0) | D > 0 | Score-first does better at low cost |
| C2 | 1.00 | 2, 4 (1.414 and 2 F_0) | D < 0 | With sparse development, evidence-first does better even at exact score quality |
| C3a | 1.00 | −2 (0.707 F_0) | D > 0 | At the fixed cost, score-first does better with exact scores |
| C3b | 0.55 | −2 (0.707 F_0) | D < 0 | At the same cost, evidence-first does better with poor scores |

Higher costs are excluded from C2 because development is rare and status-quo loss is near 0.

- **Confirmed.** All four pass. Report a reversal across cost ranges at exact score quality and a change in the preferred rule with score quality at a fixed cost.
- **Partially confirmed.** C1 and C2 pass, but C3a or C3b fails. Report the reversal across cost ranges without confirmation of the score-quality effect.
- **Not confirmed.** C1 or C2 fails.

A confirmed outcome in 5.1 does not establish that the crossing moves with score quality. All four tests can pass even if evidence-first is preferred across the grid at quality 0.55, with no identifiable crossing there. Test the ordering of crossing brackets separately in 5.2.

### 5.2 Additional test of the order of reversal brackets

| ID | Quality | Cost level k | Direction |
| --- | --- | --- | --- |
| S1 | 0.70 | −8 (0.25 F_0) | D > 0 |
| S2 | 0.70 | 0 (F_0) | D < 0 |
| S3 | 1.00 | 0 (F_0) | D > 0 |
| S4 | 1.00 | 2 (1.414 F_0) | D < 0 |

- If all four meet the criterion, report a reversal between 0.25 F_0 and F_0 at quality 0.70, and between F_0 and 1.414 F_0 at quality 1.00. The first bracket is below the second.
- If any fails, describe the result under 5.1 without claiming that the boundary moves with score quality.
- Report this test separately. It leaves the three possible outcomes of 5.1 unchanged.

### 5.3 Effect of strategic response, a prespecified secondary analysis

For each aggregate C1 through C3b and S1 through S4, report point estimates and pointwise 95% intervals for D_common and D_response. There were no prior data for these quantities, so specify no expected direction. Use these reporting rules:

1. If both D and D_common exclude 0 with opposite signs, report “Strategic response reversed the ranking of the rules in this contrast.”
2. Otherwise, if D_response excludes 0:
   - If both D and D_common exclude 0, their signs agree. Report “Strategic response changed the magnitude of the difference while its direction remained the same.”
   - If the signs of the point estimates agree and at least one interval includes 0, report “Strategic response changed the magnitude of the difference. Both point estimates have the same direction.”
   - If the point estimates have opposite signs or one is 0, report “Strategic response changed the difference. A reversal of the ranking was not confirmed.”
3. If the interval for D_response includes 0, report “No effect of strategic response was detected.”

These secondary intervals have no multiple-comparison adjustment.

## 6. Prespecified descriptive outputs

Report all cells, including zeros and negative values. Report items 1 and 2 side by side for D and D_common. These outputs do not enter the decision rule.

1. **Full grid.** Plot point estimates and intervals over q, F, K, α, L, and β.
2. **Crossings.** For each (q, K, α, L, β), order point estimates by increasing cost and classify them as follows.
   - A positive-to-negative crossing consists of a positive point followed by a negative point with only zeros, if any, in between.
   - For a single crossing, report the two bracketing cost levels. With no zeros between them, interpolate linearly in log F to estimate F*. With exactly one zero grid point, use that F. With consecutive zero grid points, report their range and plot its geometric midpoint.
   - For multiple positive-to-negative crossings, list them all, mark the result as multiple crossings, and plot the lowest-cost crossing.
   - Otherwise distinguish all-zero values, only one sign (report which), and negative-to-positive crossings only.
   - Compute the bootstrap interval conditional on the resample having a positive-to-negative crossing, taking the lowest-cost one. Also report the share of resamples containing a crossing.
   - At β = ∞, losses can jump across zero. Interpolated F* is for plotting only.
3. **Relation to an observable quantity.** At the two costs that bracket a crossing, report the share developed under the status quo. Synthetic development and empirically observed exploitation have different definitions and can be presented alongside each other.
4. **Lowest-loss θ in each cell.** Among the 11 values choose the lowest mean loss on the 400 evaluation instances and report the differences from the two endpoint policies. This in-sample minimum is descriptive.
5. **Evidence-plus-score.** Report its loss differences relative to evidence-first and score-first, with intervals. Each policy faces its own response.
6. **Event frequency.** Report both quantities from Section 5 of v5.1.

## 7. Robustness variants

Change one feature at a time, retain the other main settings, and reuse the same seeds. For each variant report the signs and intervals of the eight aggregates C1 through C3b and S1 through S4. These comparisons describe sensitivity and are outside the decision rule.

| Variant | Change |
| --- | --- |
| Instance size | 12 vulnerabilities per instance (base 8) |
| Tight budget | B = 0.025 · ΣN (base 0.05) |
| Loose budget | B = 0.10 · ΣN |
| Adoption share | α = 0.3 |
| Listing delay | L = 3 |
| Response sensitivity | β = 1, 16, and ∞ separately |

The last three rows are already in the grid in Section 4. Report their eight aggregates separately.

## 8. Correctness checks

Enforce all checks in the runner. Abort without writing results on failure.

1. **Unit tests.** Run before computation. Include a hand-worked aggregation covering both directions, equal weighting of the two K levels, small-denominator handling, and the confirmed, partially confirmed, and not confirmed outcomes.
2. **Independent reference.** Extend the reference to evidence-plus-score and check attack payoff, development cost, and listing period by period on n = 6 instances, including noisy scores. A separate hand-worked case checks that evidence-plus-score repairs the highest-scoring listed vulnerability first.
3. **Losses invariant to F at β = 0.** Plans are drawn uniformly and the attacker cost cannot affect defense loss. Require bitwise-identical losses for each policy over all cost levels.
4. **v5.1 recovery, a code check.**
   - Verify SHA-256 of the sealed v5.1 matrices.
   - The sealed instance axis contains 200 selection seeds followed by 200 evaluation seeds. Compare positions 0–9 (seeds 31000–31009) and 200–209 (seeds 30000–30009).
   - The sealed adoption order (0.3, 1) is reversed relative to this protocol. Align by value.
   - Compare shared cells at qualities 0.55, 0.70, 0.90, 1.00 and k = −8, −6, …, 8 for all α, L, K, β, and the 11 θ values. Extract the endogenous own-policy diagonal from the sealed matrices and compare it with the new loss calculation.
   - Reject nonfinite values. When the sealed value is 0, require exactly 0. For other values relative difference must be at most 10^-12.
5. **Common random numbers.** Share the noise draw for each instance across qualities.
6. **Best-response margin.** At β = ∞ the best plan under every policy must exceed the net payoff of plans with a different schedule by at least 10^-11 v_unit. Abort on failure and report the minimum margin in the summary.
7. **Calculation-path agreement.** Unit tests require bitwise agreement between the own-calendar loss and the diagonal of the paired loss matrix on small instances. Cover different calendars, both K values, and partial adoption.

## 9. Deliverables

1. Implementation and tests with all checks in Section 8 passing.
2. A JSON summary of the four tests and conclusion from 5.1, the results of 5.2 and 5.3, the descriptive quantities from Section 6, and the variants from Section 7. Store raw loss arrays outside the repository and record their hashes.
3. The classification as confirmed, partially confirmed, or not confirmed, with the outcome of 5.2 stated separately.
4. Side-by-side diagrams of D and D_common with development cost on the horizontal axis and score quality on the vertical axis, marking signs and crossing positions.

## 10. Implementation and workflow

Use the v5.1 division into a primary implementation, independent specification-only reference, and review. Review the specification, freeze and tag it, implement, review the implementation, and run. Open results only after all checks pass.

## 11. Scope

- Evidence-first allocates in proportion to remaining counts and patches the same fraction of each listed vulnerability. The test applies to its loss relative to score-first. If evidence-plus-score outperforms the two endpoint policies broadly, a reversal between those endpoints remains a valid comparison of them. Report the policy implications alongside the performance of evidence-plus-score.
- The publication score measures a noisy version of the unit loss weight. It is closer to a severity score than to an exploitation forecast such as EPSS.
- The score qualities and development-cost scale are synthetic. Applying the results operationally requires identifying both development costs and the accuracy of scores as rankings of loss weights.
- This round compares fixed rules. The first two rounds address gains to defenders from anticipating attacker response.
- The test cells were motivated by v5.1 and all evaluation seeds are new.

## 12. Revisions before computing losses on the registered seeds

### Draft → v6

The reviewed draft was commit 2e80991.

1. Define “confirmed” using the two tested propositions. Add separate 5.2 for the ordering of reversal brackets.
2. Add D_common and D_response and the wording rules in 5.3. The draft had only the policy-specific loss difference, which could not isolate the effect of strategic response.
3. Specify crossing classification, treatment of exact zeros, and the conditional bootstrap.
4. Specify v5.1 positions and adoption order in check 4 of Section 8, a hand-worked aggregate in check 1, and coverage of the unit test in check 7.
5. Specify cost levels using integer k. Give the two K levels equal aggregate weight and report them separately.
6. Define evidence-plus-score precisely and distinguish synthetic development from observed exploitation in Section 11.

### v6 → v6.1

The implementation reviewed was 6e39d3d. The v6 tag was never run on the registered seeds.

1. Complete the wording rules in 5.3. The v6 wording could report no effect if D_response excluded 0 but D and D_common were not both significant in the same direction. It missed cases with evidence that the difference changed but the reversal was unconfirmed. Version v6.1 gives five mutually exclusive cases. Sections 5.1 and 5.2 are unchanged.
2. Record zero-valued grid points between the positive and negative brackets, as required when reporting the zero range in item 2 of Section 6.
