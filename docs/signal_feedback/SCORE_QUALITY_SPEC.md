# Publication-score quality and the value of anticipation, specification v5

> English translation prepared after the freeze. The Chinese original is held in the private project archive.
>
> - **Freeze tag** `freeze/signal-feedback-spec-v5.1`
> - **Frozen commit** `1e0bd855275f61b09b0e4a2486f8894f6d1c6622`
> - **Original path** `docs/signal_feedback/SCORE_QUALITY_SPEC.md`
> - **SHA-256 of the original file bytes** `1bbee1aa2432b3c1e3d135c49dba10fbbb8cc6a3331be9e4cca97799396b0f8f`
> - **Wording** Planning notes that named unpublished work were reworded in this translation.

**Status.** Version v5.1 was frozen before computing any losses on the registered seeds. Section 12 records the revisions.

This is a separate test on fresh synthetic instances. The v4.3 protocol (`SPEC.md`, 53ae4c0), first-round results, and outcome C remain in the development record (`ROUND_ONE_RESULTS.md`). This study uses no empirical data or language-model inference.

## 1. Research questions

> When a public publication score only partially reflects a vulnerability's loss weight, does anticipating attacker response help defenders choose a better budget split? Does the gain vary with score quality, and can it be attributed to catalog feedback?

- In the first round, the ex ante tier ranked directly by the true unit loss weight s_i. Section 5 of the first-round report proposed after seeing the results that noisier scores might increase the value of the catalog and of anticipation. This specification tests that hypothesis on new seeds.
- A weaker score may increase the value of receiving evidence sooner without increasing the value of anticipating a response. Sections 5 and 6 give separate estimands for these effects.

## 2. Components carried over from v4.3

The model follows Sections 3–7 of `SPEC.md` apart from the public score in Section 3. The inherited components are:

- The players, 8 periods, 8 vulnerabilities per instance, event sequence, within-period order, and generation distributions (Section 3).
- The budget, baseline repair, two-tier policy family θ ∈ {0, 0.1, …, 1}, and adopting and nonadopting groups (Section 4).
- The status quo, fixed-input selector, anticipating selector, repeated refitting, tie-breaking, and separate selection and evaluation sets (Section 5).
- The endogenous and exogenous catalog definitions and limits on interpreting their comparison (Section 6).
- Development plans and scheduling, quantal response, and exact enumeration (Section 7).

## 3. Public publication score

- Each vulnerability has public score ŝ_i = s_i · exp(σ ε_i), with independent standard normal ε_i.
- Both groups' ex ante queues rank by descending ŝ_i, breaking ties by index. Gross attack payoff, defender loss, v_unit, the s_i · N_i scheduling order, development cost, and the evidence tier continue to use the original model with true s_i.
- Both groups use the same ŝ. The attacker observes the realized score as well, and its plan tables account for the resulting repair order.
- As in v4.3, selectors choose θ using mean true loss on the selection instances, analogous to tuning a policy parameter using historical losses available in hindsight. They have identical information. The fixed-input selector holds the response at R_β(θ_0). Noise limits the information used in routine ranking.
- Draw the full length-n ε vector from `numpy.random.default_rng(numpy.random.SeedSequence(entropy=seed, spawn_key=(1,)))`. Generate the other attributes with `default_rng(seed)` exactly as in v4.3. For a given instance use the same ε at all qualities and vary σ.

**Score quality q** is the probability that the public score correctly orders a randomly drawn pair of population vulnerabilities with unequal s. The distribution in Section 3.1 of `SPEC.md` gives:

- The s values 0.25, 0.5, 1, and 2 have probabilities 0.49, 0.21, 0.21, and 0.09.
- The weights for pairs with unequal s separated by k doublings are w_1 = 0.3318, w_2 = 0.2436, and w_3 = 0.0882.
- q(σ) = Σ_k w_k · Φ(k · ln 2 / (σ √2)) / 0.6636.

| Quality q | 0.55 | 0.70 | 0.90 | 1.00 |
| --- | --- | --- | --- | --- |
| σ | 6.358716 | 1.483250 | 0.527066 | 0 |

Use the constants in the table directly. At q = 1.00, ŝ = s and the model reduces to v4.3. These four levels are synthetic (Section 10).

## 4. Grid

| Dimension | Values |
| --- | --- |
| Score quality q | 0.55, 0.70, 0.90, 1.00 |
| F / F_0 | 2^(k/2) for k = −4, …, 4, giving 9 levels from 0.25 to 4 |
| Adoption share α | 0.3, 1 |
| Listing delay L | 1, 3 |
| Development capacity K | ∞, 1 |
| Catalog | Endogenous, exogenous |
| Response sensitivity β | 0, 1, 4, 16, ∞ |

- Use F_0 = 2^(1/4), the v4.3 synthetic anchor, without recalibration.
- A configuration is (q, α, L, K, β). A cell adds one F level.
- Evaluation uses seeds 30000–30199 and selection uses 31000–31199, with 200 instances in each set. Implementation pilots use only 39000–39009 and produce no study results. The seed ranges do not overlap those used in v4.3 or those named in the draft discussed in Section 11.

## 5. Cell-level outputs

Report each quantity in every cell, including zeros and negative values. Together these records are the condition map.

**Outputs inherited from v4.3.** For both catalogs report θ*, θ_F, the repeated-refitting path, Δ_endo, Δ_exo, the catalog contribution Δ_endo − Δ_exo, and mean status-quo loss.

**Event frequency.** On the evaluation set under the endogenous status-quo response, report the expected share of vulnerabilities developed and the probability of developing at least one, averaged across instances. These identify two sources of zero gains: both selectors make the same choice despite development, or development is too sparse for the policy to matter.

**Value of timely evidence.** Use the endogenous catalog and status quo θ_0 for each (q, α, K, F, β). Let P_L be the distribution of plans in response to θ_0 at delay L. Let ℓ_L(S) be loss under θ_0 and delay L for plan S.

| Quantity | Definition | Interpretation |
| --- | --- | --- |
| V_total | Σ_S P_3(S) ℓ_3(S) − Σ_S P_1(S) ℓ_1(S) | Total effect of listing two periods earlier |
| V_fixed | Σ_S P_1(S) · (ℓ_3(S) − ℓ_1(S)) | Benefit of seeing the same evidence two periods earlier at fixed attacker behavior |
| V_response | V_total − V_fixed | Contribution of the change in plans when listing is delayed |

The development schedule is independent of L. A fixed plan S produces the same exploitation events at both delays, with listing calendars shifted by two periods. Both groups read the same catalog, which acts through the evidence tier. Holding the events fixed and shifting when defenders read the catalog by two periods is therefore equivalent to using the L = 3 calendar under the L = 1 plan distribution. This is V_fixed. Compute all three quantities without choosing a new policy. Identify the status quo and the short-delay response as the references.

## 6. Prespecified aggregates and decision rules

Base conclusions on the following prespecified aggregates. The many cell-level markers in the condition map are descriptive.

**Inference.** Use 5,000 paired bootstrap resamples of evaluation instances with seed 20261127 and 95% percentile intervals. Draw one set of instances per resample for all cells and score qualities in an aggregate. Keep the policies and windows selected on the selection set fixed.

**Cost window.** Choose windows on the selection set and test on the evaluation set.

- For each configuration compute selection-set Δ_endo at every F level. It is nonnegative by construction.
- Choose the 3 adjacent levels whose Δ_endo values have the largest sum. Break ties by the fewest grid steps from the middle level to F_0, then by lower F. Equal log-cost spacing makes distance in grid steps equivalent to distance on the log-cost scale. Use the tolerance in Section 5 of `SPEC.md`.
- Use the same window for the catalog contribution.

**Aggregate.** For a given (q, α, β, L), average within each instance over 6 cells, the 3 window levels for each capacity K ∈ {∞, 1}. Use the average of the 6 cell-specific mean losses on the evaluation set under the endogenous θ_0 as denominator. If it is below 1% of mean no-patching loss, report the gap in loss units only and classify the aggregate as failing the criterion.

An estimate **meets the criterion** if its lower interval endpoint is greater than 0 and its point estimate is at least 2% of the denominator.

**Prespecified tests.** Use L = 1, α = 0.3, and β = 4 unless specified otherwise.

| ID | Quantity | Criterion |
| --- | --- | --- |
| H1 (primary) | Aggregate Δ_endo at q = 0.70 | Meets the criterion |
| H1b (same direction) | Aggregate Δ_endo at q = 0.55 on the same 6 K and F cells used for H1 | Point estimate greater than 0 |
| H1c (support beyond one cell) | Evaluation-set point estimates in the 6 H1 cells | For at least one K, two adjacent F levels within that capacity's H1 window have point estimates greater than 0 |
| H2 (dependence on quality) | Paired difference in Δ_endo between q = 0.70 and q = 1.00, equally weighting both K levels and all 9 F levels, for 18 cells | Lower interval endpoint greater than 0 |
| H3 (attribution) | Aggregate catalog contribution at q = 0.70 on the 6 H1 cells | Meets the criterion |

- Partial adoption α = 0.3 and finite response sensitivity β = 4 are prespecified and showed no effect in the first round. Their real-world representativeness has not been calibrated.
- Report the point estimate and interval for each of the 6 H1 cells.
- H2 uses the same costs for both score qualities to avoid mixing differences in quality with differences in cost. Also report the contrasts of q = 0.55 and q = 0.90 with q = 1.00 on the same basis.
- If H3 meets the criterion, report that anticipation gains change with the catalog mechanism under the registered decoupling definition. Otherwise report that this comparison did not establish an additional catalog contribution. Because the exogenous catalog matches only the reference calendar's marginal distribution, failure of H3 does not establish that the gains arise entirely from general strategic patching.

**Exploratory scope conditions.** At q = 0.70 and L = 1, report the aggregate Δ_endo in each of (α = 1, β = 4), (α = 0.3, β = ∞), and (α = 1, β = ∞). Use each configuration's own windows. Report whether each meets the criterion without multiple-comparison correction.

- **A.** H1 meets the criterion and H1b and H1c both hold. This supports proposing an algorithm study. Report attribution using the H3 wording.
- **B — Localized or conditional gains.** A fails, but H1 meets the criterion or at least one of the 3 exploratory scope conditions meets it. Report “localized gain” if H1 meets the criterion and H1b or H1c fails. If only an exploratory scope condition meets the criterion, report “exploratory scope condition requiring a separate test.” Neither case warrants starting algorithm development.
- **C.** H1 and all scope conditions fail. Report that lower score quality did not yield a usable anticipation gain in these settings.

Report H2 separately under all three classifications. It directly tests whether score quality changes the value of anticipation.

**Timely evidence.** Report descriptively at each q the means and intervals for V_fixed and V_response, at α = 0.3 and β = 4, equally weighting both K levels and all 9 F levels. Report the difference between q = 0.55 and q = 1.00. These contrasts are outside the decision rule.

**Cell markers.** Apply the cellwise criterion for descriptive marking only. State the total number of cells.

## 7. Correctness checks

The runner enforces all checks and stops without writing results on failure.

For β = ∞, continue to choose the smallest plan index as specified in Section 7 of `SPEC.md`, with no attacker tie tolerance. Plans with identical schedules are alternative indices for the same behavior and must have bitwise-identical losses and costs. Accumulate losses and costs term by term in a fixed order. This avoids implementation-dependent linear algebra reduction orders when comparing plans with different behavior.

1. **Zero anticipation gap under invariant response.** At β = 0 and under responses forced to the θ_0 distribution the two selectors must agree and Δ = 0. Check every cell and both catalogs, as in check 1 of Section 7 of `SPEC.md`.
2. **Independent reference.** A separate implementer who has not seen the primary code extends the reference using only `SPEC.md` and this protocol. For n = 6 and σ > 0, check attack payoff, development cost, and listing period by period as in check 2 of `SPEC.md`.
3. **Exogenous calendar distribution.** Apply check 3 of `SPEC.md` at every score quality.
4. **v4.3 recovery, a code check.**
   - Verify the SHA-256 of the sealed v4.3 `response_losses.npz`.
   - At q = 1.00 use the v4.3 grid, with F / F_0 equal to 1, 0.25, and 0.05 and two levels each of α, L, and K. The sealed instance axis contains 50 selection seeds followed by 50 evaluation seeds. Compare positions 0–9 (selection seeds 2000–2009) and 50–59 (evaluation seeds 0–9).
   - Compare the full slices in the sealed axis order. Reject nonfinite values. When the sealed value is 0, require exactly 0. For all other values the relative difference must be at most 10^-12.
   - Using the 10 selection seeds, require θ*, θ_F, and the repeated-refitting path to match exactly between the sealed and recomputed slices. A difference within numerical tolerance can still cross a policy tie boundary.
5. **Common random numbers.** Share ε across the four score qualities. At q = 1.00 the ex ante order must match v4.3.
6. **Degenerate timing comparison.** At β = 0 the response is invariant. Require |V_response| at most 10^-12 of the corresponding status-quo loss.
7. **Nondegenerate public-score checks.**
   - A hand-worked example reverses the priority of two vulnerabilities. Both groups' ex ante allocations must change and loss must still use true s.
   - At least one instance in check 2 must have a public-score order different from the s order.
8. **Nondegenerate timing checks.**
   - A hand-worked example with P_1 ≠ P_3 checks all three quantities. Swapping P_1 and P_3 must fail the test.
   - At n = 6 and β = ∞, independently calculate all three values from period traces and require a difference at most 10^-9. Compare best responses by their schedules. At least one checked case must have different best-response schedules at the two L values.
9. **Best-response margin.** At β = ∞ require the highest net payoff in every plan table across policies and catalogs to exceed that of any plan with a different schedule by at least 10^-11 v_unit. Rounding is of order 10^-13 v_unit, so margins near that scale cannot settle which behavior is optimal. On failure stop and use exact arithmetic before continuing. Report the smallest margin over the grid.

The hand-worked examples for checks 7 and 8 are in the test suite. Run the suite before the grid and stop on failure.

## 8. Deliverables

1. Implementation and tests, with all checks in Section 7 passing.
2. A condition map with estimates, intervals, selected policies, and event frequencies for each cell, plus a JSON summary. Keep raw loss matrices outside the repository and record their hashes in it.
3. Classification A, B, or C, with the H2 result reported separately.
4. A descriptive analysis after the grid showing the adopting group's actual share of each period's budget spent on evidence under the anticipating and fixed-input policies in the H1 cells. This analysis is outside the decision rule.

## 9. Implementation and workflow

The primary implementation, independent specification-only reference, and review have separate roles. Review the protocol, freeze and tag it, implement, review the implementation, and run. Open results only after all checks pass. Resolve issues before results are opened and preserve the specification and decision rules thereafter.

## 10. Scope

- The four score qualities are synthetic. A future comparison could use ranking concordance measured on empirical scores.
- ε is independent of all other attributes. Systematic score bias is outside this setup.
- Selectors use true losses on the selection set. The question is whether tuning a policy parameter under noisy ranking requires anticipating responses. Uncertainty about losses at selection time is outside this setup.
- The catalog contribution uses the decoupling interpretation in Section 6 of `SPEC.md`.
- The first-round results informed the primary test setting. All test instances use fresh seeds.
- The timing decomposition holds the status quo fixed and uses the short-delay response as reference. Other policies need separate decompositions.

## 11. Alternative design considered

Commit 32b5f6b drafted a study with a specified transition kernel and feedback strength in place of strategic attack response and with sequential defender replanning. The design changed score quality, the feedback mechanism, and adjustment rights simultaneously. Its gains could not be attributed to a single change and would mainly depend on the chosen kernel. It remains a possible algorithm stress test for misspecified feedback. The draft is retained in Git history.

## 12. Revisions before computing losses on the registered seeds

### Draft → v5

The reviewed draft was commit 76c9784.

1. Pair H2 across all 9 cost levels with equal weights. The draft used separate quality-specific windows, confounding score and cost differences.
2. Use the H1 cells for H1b. Add H1c to require support beyond one cell.
3. Classify an H1 pass with a failed H1b or H1c as B. In the draft that result could be classified as C. Mark the three scope conditions as exploratory.
4. Specify the v4.3 grid, slices, numeric tolerance, and matching policy choices in check 4 of Section 7. Add the nondegenerate checks 7 and 8.
5. Clarify the H3 interpretation and the scope of α = 0.3, β = 4.

### v5 → v5.1

The implementation reviewed was 2a6356d. The v5 tag was never run on the registered seeds.

1. Specify distance in grid steps for window ties (Section 6). Distance in the level of F can select a different window, and the lower-F tie-break is meaningful for the grid-step distance.
2. Specify fixed-order accumulation and bitwise equality for identically scheduled plans in Section 7. Compare schedules in check 8 and require nondegenerate schedule coverage. Add the margin in check 9 for plans with different schedules.
3. Include cell-level V_total, V_fixed, and V_response with intervals in the condition map, as required in Section 5. The v5 implementation gave only the aggregates.
