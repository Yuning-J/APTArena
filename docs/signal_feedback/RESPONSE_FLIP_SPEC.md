# Does strategic response change which rule ranks first? Specification v7

> English translation prepared after the freeze. The Chinese original is held in the private project archive.
>
> - **Freeze tag** `freeze/signal-feedback-spec-v7.1`
> - **Frozen commit** `08f295671e3f309aea409ae894d2a70a4e25e421`
> - **Original path** `docs/signal_feedback/RESPONSE_FLIP_SPEC.md`
> - **SHA-256 of the original file bytes** `1aa421cdecac19dbd2693e6d9059955639e7b71f540c2aeee5e30c743c8132fb`

**Status.** Version v7.1 was frozen before computing any losses on the registered seeds. Section 9 records the revisions.

This is a separate small test on new synthetic instances, without empirical data or language-model inference. It preserves the protocols, results, and conclusions of v4.3, v5.1, and v6.1.

## 1. Research question

> At the same development cost, does letting the attacker respond separately to each rule reverse the ranking obtained under a common response?

- In fixed-response replay, use the plan distribution generated under the model's status quo θ_0 = 0.8. Keep each plan's associated listing calendar and recalculate losses under each candidate rule. Each cost level has its own status-quo plan distribution.
- In policy-specific evaluation, the model predicts each rule's loss when deployed and facing its own response.
- Both estimands are model-based. The comparison asks whether replaying the status-quo record and evaluating deployment separately lead to the same choice of rule.
- The candidates come from Section 3 of the v6.1 results report. Of the 252 main-setting cells, 22 had opposite point-estimate signs and 11 of those had both pointwise intervals excluding 0. These were descriptive observations used to nominate a configuration and cost levels for the new test.
- The test uses signs at three prespecified costs without relying on interpolated crossing locations.

## 2. Inherited model and estimands

Use the model, policies, and estimands in Sections 2 and 3 of `POLICY_BOUNDARY_SPEC.md`.

- D is evidence-first loss (θ = 1) minus score-first loss (θ = 0), with each rule facing its own response.
- D_common is the same loss difference when both rules face the attacker response to θ_0 = 0.8 at the same cost level. Each plan retains its own listing calendar.
- Positive values favor score-first and negative values favor evidence-first.
- Status-quo loss is the loss of the status quo facing its own response. It is the denominator for relative magnitudes.

The development count of a plan is the number of vulnerabilities whose development completes within T. Count neither developments excluded by the per-period cap nor developments scheduled outside the horizon. For each instance, compute expected counts under the evidence-first and score-first responses. Define N_diff as the former minus the latter. Bootstrap the paired instance-level differences.

## 3. Registered configuration

| Item | Value |
| --- | --- |
| Score quality q | 0.70 |
| Per-period development cap K | Unlimited (K = ∞) |
| Adoption share α | 1 |
| Response sensitivity β | 4 |
| Listing delay L | 1 |
| Low-cost anchor | k = −10 (0.177 F_0) |
| Intermediate cost | k = −3 (0.595 F_0) |
| High-cost anchor | k = 0 (F_0) |

- Use integer cost indices k with F = F_0 · 2^(k/4) and F_0 = 2^(1/4).
- K = ∞ removes the per-period count cap. Development costs, publication dates, and the finite horizon still apply.
- The configuration and cost levels come from the 400 v6.1 instances. In ascending cost order their D values were +86.7, +38.2, and −73.9. Their D_common values were +39.1, −22.8, and −48.3.
- Among the v6.1 cells with opposite point-estimate signs, the intermediate cell had the most balanced relative magnitudes: D was 4.87% of status-quo loss and D_common had magnitude 2.905%. The common-response side was closest to the 2% threshold.
- Approximate the chance of meeting F1 in two ways using the old sample and a normal approximation. Both estimates treat the denominator as fixed and omit the optimism from selecting this cell using the old data.
  - The old standard error of D_common was 0.738 percentage points of status-quo loss. Increasing the sample size from 400 to 1,600 halves it to 0.369.
  - **Plug-in estimate.** Treat the old point estimate as truth. The chance of exceeding 2% is Φ((2.905 − 2) / 0.369) ≈ 99.3%.
  - **Predictive estimate.** Include the sampling uncertainty of the old estimate. This gives standard deviation √(0.738² + 0.369²) ≈ 0.825 and probability Φ(0.905 / 0.825) ≈ 86%.
  - On the D side, the old estimate of 4.87% and standard error 1.035 give a predictive probability of about 99%. The predictive estimate for both sides passing is about 85%.
  - The plug-in estimate assumes the old estimate is the true value. The predictive estimate includes uncertainty in that estimate.
- Register only K = ∞. The old K = 1 sample provided no clear candidate interval at quality 0.70. The policy-specific point estimates showed no reversal, though about half the resamples did.
- All 1,600 new instances with seeds 42000–43599 are for evaluation. Implementation pilots use only 49100–49109. These ranges do not overlap earlier runs.

## 4. Tests and conclusions

Use 5,000 paired bootstrap resamples of instances with seed 20261130 and 95% percentile intervals. Use the same draws for all quantities.

A quantity **meets the criterion** if its interval excludes 0 in the expected direction and the absolute point estimate is at least 2% of status-quo loss in that cell.

If a cell's status-quo loss is below 1% of mean no-patching loss, classify both quantities as failing the criterion. Report their directions and differences in loss units only.

| ID | Cost level | Expected D | Expected D_common | Interpretation |
| --- | --- | --- | --- | --- |
| F1 | k = −3 | Positive | Negative | The two evaluations rank the rules in opposite orders at the same cost |
| F2 | k = −10 | Positive | Positive | Both evaluations favor score-first at the low-cost anchor |
| F3 | k = 0 | Negative | Negative | Both evaluations favor evidence-first at the high-cost anchor |

Every test requires both D and D_common to meet the criterion. Requiring agreement at both anchors is stronger than establishing an order for the two reversal intervals alone.

- **Fully confirmed.** F1, F2, and F3 hold. Report that strategic response reverses the intermediate-cost ranking in the registered configuration. The common-response ranking reverses at least once between 0.177 F_0 and 0.595 F_0, and the policy-specific ranking reverses at least once between 0.595 F_0 and F_0.
- **Reversal confirmed.** F1 holds and F2 or F3 fails. Report that the intermediate-cost reversal is confirmed and the ordering of the two reversal intervals is unconfirmed.
- **Opposite directions, insufficient magnitude.** F1 fails, the denominator at k = −3 is not too small, the interval for D is wholly positive, the interval for D_common is wholly negative, and at least one absolute point estimate is below 2% of status-quo loss. Report that the signs differ but at least one gap is below 2%.
- **Not confirmed.** All other cases, including a small denominator at k = −3.

The conclusion applies to the single registered configuration.

### 4.1 Mechanism test, a prespecified secondary analysis

| ID | Cost level | Expected N_diff |
| --- | --- | --- |
| M1 | k = −3 | Positive. The attacker develops more in response to evidence-first. |

- If the interval is wholly positive, report that at the intermediate cost the attacker develops more vulnerabilities under evidence-first.
- If it is wholly negative, report that the count difference is opposite to the expected direction.
- If it includes 0, report that the count difference was not confirmed.
- The expectation comes from exploratory analysis on the opened v6.1 seeds, recorded in Section 8 of the policy-boundary results. The two expected counts were 3.65 and 3.15 in this cell.
- Passing M1 establishes a change in development count. The contributions of count, vulnerability composition, and the timing of development and listing require other analyses.
- This test does not enter the four-way classification. Its interval is pointwise.

## 5. Prespecified descriptive outputs

Reuse the same seeds and report estimates and pointwise intervals without multiple-comparison correction. The main decision always uses the status-quo response as the common response.

1. D, D_common, and N_diff at all 21 costs (k = −12 through 8) in the registered configuration.
2. Intermediate costs at nearby score qualities, k = −6 for q = 0.60 and k = −1 for q = 0.80.
3. F1 through F3 and N_diff after changing one setting at a time in the registered configuration: K = 1, 2, or 3, α = 0.3, L = 3, or β = 1, 16, or ∞. Keep the instances and three costs fixed.
4. Recalculate F1 through F3 with each alternative common response, the response to evidence-first and the response to score-first. Replace only the shared plan distribution in D_common. Keep D unchanged. This describes sensitivity to the policy that supplies the replay.
5. Make every vulnerability eligible for listing by giving it a remedy. Keep the observation and listing delays and recompute the responses to each policy. Recalculate F1 through F3 and M1.

## 6. Correctness checks

Enforce the following checks in the runner. Abort without writing results on failure.

1. Run the unit tests before computation. Include a hand-worked decision example covering all four outcomes and the case where both signs hold but the denominator is too small.
2. Extend the v6.1 period-by-period reference check to per-period development caps of unlimited, 1, 2, and 3.
3. **Cost invariance at β = 0.** Under the registered configuration with β changed to 0, require loss to be invariant across costs under both policy-specific and common responses.
4. Recover v6.1 as a code check.
   - Verify the sealed v6.1 loss-array file's SHA-256.
   - In `own_response_losses` and `common_response_losses`, select q = 0.70, α = 1, K = ∞, L = 1, and β = 4 by value. Positions 0–9 correspond to old seeds 40000–40009.
   - Compare losses at registered costs k = −10, −3, 0 and policies θ = 0, 0.8, 1. Reject nonfinite values. When the sealed value is 0, require exactly 0. For other values require relative difference at most 10^-12.
   - Compare D and D_common from the new calculation to differences computed directly from the sealed losses. For each instance require absolute error no greater than 10^-12 times the sum of the absolute values of the two sealed losses being subtracted. An absolute bound accounts for the relative error amplification when subtracting nearly equal losses.
5. Check common random numbers and require a best-response margin of at least 10^-11 v_unit.

## 7. Deliverables and workflow

Provide a JSON summary, hashes for the raw loss arrays, and a conclusion. Review the protocol, freeze and tag it, implement, review the implementation, and run. Open results only after all checks pass.

## 8. Scope

- The conclusions apply to the configuration with q = 0.70, an unlimited per-period development count, full adoption, β = 4, and a listing delay of 1 period.
- Both evaluations are model-based. D_common replays plans generated by the model's status quo. D predicts each rule's loss under its own deployment. Validation using real historical records or deployments is outside the experiment.
- The unlimited per-period cap is a permissive setting. All 11 v6.1 cells with opposite signs and both pointwise intervals excluding 0 were at K = ∞. The old data did not establish a reversal under tighter capacity. Item 3 in Section 5 treats capacities descriptively, so full confirmation does not establish a reversal under limited development.
- F1 tests an existence claim about one registered condition. The 11 v6.1 cells are about 4% of the 252 main-setting cells. That count is descriptive, based on pointwise intervals, and concentrated between the two evaluations' crossing locations.
- The common response comes from the status quo. Section 5 item 4 describes how D_common changes with two other reference policies.
- Ranking the two endpoint policies is a narrower question than choosing a policy to deploy. In v6.1, evidence-plus-score had lower loss than proportional evidence-first in 201 of 252 cells by pointwise intervals.
- The model scope in Section 11 of `POLICY_BOUNDARY_SPEC.md` applies. Evidence-first allocates in proportion to counts. Scores measure loss weights. Costs and score quality are uncalibrated.
- The configuration and cost levels were motivated by v6.1. Evaluation uses entirely fresh seeds.

## 9. Revisions before computing losses on the registered seeds

### Draft → v7

The reviewed drafts were commits 65c7d6a and c6c3304. The changes from the second draft were:

1. Define D_common as the model-based replay comparison and D as the model's prediction after separate deployment.
2. State the counting convention for development, the three M1 reporting cases, and what M1 cannot separate.
3. Specify one-change descriptive variants, a common-response comparison that changes only the shared distribution, and the all-eligible variant that changes only eligibility.
4. State the capacity assumption as an unlimited per-period development count.
5. Add caps of 2 and 3 to check 2 in Section 6 and use an absolute tolerance for differences in check 4.
6. Add the estimates of the chance of passing to Section 3.

### v7 → v7.1

The implementation reviewed was 680091d. Tests, criteria, seeds, and checks are unchanged.

1. Explain the calculation behind the roughly 85% estimate in Section 3, giving equations for the approximately 99.3% plug-in estimate and the approximately 85% predictive estimate.
