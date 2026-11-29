# Public-signal feedback game: first-round protocol

> English translation prepared after the freeze. The Chinese original is held in the private project archive.
>
> - **Freeze tag** `freeze/signal-feedback-spec-v4.3`
> - **Frozen commit** `53ae4c005bb899e5048403c9b00e11cd564ca4fc`
> - **Original path** `docs/signal_feedback/SPEC.md`
> - **SHA-256 of the original file bytes** `6081fb3572fad714e9df5ef3637618160a819e67878598fa61aa84118a22b756`
> - **Wording** Planning notes that named unpublished work were reworded in this translation.

**Status.** The first-round protocol was frozen before computation. The first round uses small synthetic instances without empirical calibration or language-model inference. A vulnerability in this model is a collection of abstract synthetic values. It has no corresponding CVE, real system, or exploitation technique. Section 13 records the revisions.

## 1. Research question

> Under what conditions does a public catalog change the optimal patching policy when evidence of exploitation triggers listing and listing accelerates patching?

Gianini et al. (ICTRC 2015) show that concentrating patching on high-priority vulnerabilities can make lower-priority vulnerabilities relatively more attractive. Their model includes both parties' resource constraints and the timing of their actions. Bono (arXiv:2605.04336) discusses AI investment, heterogeneous defenders, and risk displacement. This study focuses on an endogenous catalog. Observed exploitation determines listing, which in turn changes patching. We make no claim to being the first to study attack displacement or strategic patching.

## 2. First-round questions

1. **Correctness.** The anticipation gap must be exactly zero when the attacker response is policy-invariant, either at β = 0 or when the response is forced to be the status-quo response.
2. **Catalog contribution.** Compare endogenous and exogenous listing to determine whether the catalog mechanism changes the optimal policy or the anticipation gap.
3. **Partial adoption.** Determine whether the catalog contribution in item 2 holds when only some organizations adopt the policy.

The planned second round considers continuous reductions in development cost F once all three questions have been answered, subject to the rule in Section 10.

## 3. Players, time, and event sequence

- Time is discrete, t = 0, …, T − 1, with T = 8. Each instance has n = 8 vulnerabilities. The independent implementation in Section 11 checks n = 6.
- Vulnerability i has publication period τ_i, exposed vulnerability–host instances N_i, exposure class e_i ∈ {internet-facing, internal} determining reachability ρ_i, automatability a_i ∈ {0, 1}, development difficulty c_i, and remedy availability m_i ∈ {0, 1}.
- Unit payoff is s_i = ρ_i · (1 + κ a_i), with κ = 1. It is visible at publication and is the score used by the defender's ex ante queue.
- All event times in the first round are deterministic.
  1. The attacker completes development in period w_i ≥ τ_i under the plan and scheduling rule in Section 7. Exploitation starts that period.
  2. Evidence is recorded after D_obs = 1 period of exploitation.
  3. After another L periods, a vulnerability with m_i = 1 is listed in period λ_i = w_i + D_obs + L. Values λ_i ≥ T fall outside the horizon.
  4. Adopting organizations apply the policy to catalog listings from their listing period onward.
- Within period t, attack payoff is assessed before patching. For w_i ≤ t, vulnerability i contributes s_i · U_i(t), where U_i(t) is the total unpatched count across the two groups at the start of the period.
- Defender loss is total gross attack payoff. Attacker net payoff subtracts the cost F · c_i · v_unit for each completed development (see Section 3.1). Development costs enter only the attacker payoff.
- The no-patching loss is n · v_unit, obtained by developing every vulnerability at publication with no repairs.

### 3.1 Instance generation

An integer seed initializes `numpy.random.default_rng(seed)`. In the following order, draw one vector of length n for each attribute.

| Attribute | Distribution |
| --- | --- |
| τ_i | Uniform integers on {0, 1, 2, 3} |
| N_i | Uniform integers on {20, …, 100} |
| e_i | Internet-facing with probability 0.3. Reachability is ρ_internet = 1 and ρ_internal = 0.25. |
| a_i | Bernoulli(0.3) |
| c_i | Uniform(0.5, 1.5) |
| m_i | Bernoulli(0.8) |

The payoff scale is v_unit = Σ_i s_i N_i (T − τ_i) / n. It is the mean gross payoff per vulnerability when every development occurs at publication and no patches are applied. By construction v_unit > 0, so the scale requires no sample exclusions. The distributions are fixed before computation. Sensitivity to them is reserved for the planned second round.

## 4. Patching budget, policy, and adoption

- The adopting group has α N_i instances of each vulnerability and executes candidate policy θ. The remaining group has (1 − α) N_i and executes the status quo θ_0. Their per-period budgets are α B and (1 − α) B in vulnerability–host instances. Both groups see the same catalog.
- The per-period budget is B = 0.05 · Σ_i N_i.
- At the start of the repair phase in each period, each group repairs a fraction h_0 = 0.05 of its remaining instances of every published vulnerability (t ≥ τ_i). This baseline repair uses none of the budget.
- Each group then allocates its budget using its own θ ∈ {0, 0.1, …, 1}.
  1. The evidence tier receives θ times the budget and allocates it to listed vulnerabilities (λ_i ≤ t) in proportion to their remaining unpatched instances in that group. It repairs all listed instances if the tier's budget covers them.
  2. The ex ante tier receives (1 − θ) times the budget plus any unused evidence-tier budget. It fills the remaining counts of published vulnerabilities in descending order of s_i, breaking ties by index.
  3. The ex ante tier covers all published vulnerabilities, so a surplus means all published instances have been patched. The evidence tier has no remaining use for this surplus. Unspent budget expires at the end of the period.

## 5. Defender comparisons

Hold F, α, L, K, β, and the catalog environment fixed. Write R_β(θ) for the distribution over attacker plans calculated in Section 7.

- Choose one population policy θ per configuration by minimizing expected loss averaged across instances.
- Choose θ*, θ_F, and θ_PS on selection seeds 2000–2049. Fix those choices and estimate the anticipation gap and its interval on evaluation seeds 0–49. The independent evaluation set avoids the optimism associated with using the same instances for both tasks.
- The status quo is θ_0 = 0.8.
- The fixed-input selector uses the known status-quo plan distribution R_β(θ_0) for every candidate. It sets θ_F = argmin_θ mean loss(θ | plan distribution fixed to R_β(θ_0)).
- The anticipating selector sets θ* = argmin_θ mean loss(θ, R_β(θ)).
- Repeated refitting starts from θ_0 and iterates θ_{k+1} = the fixed-input optimum under R_β(θ_k), for at most 20 steps. Report convergence to a fixed point θ_PS and any cycles. The term “performatively stable” applies only when a fixed point is found, as defined by Perdomo et al. (2020).
- Ties in the minimization go to the θ closest to θ_0, then to the smaller θ. A candidate is tied if its difference from the minimum is at most 10^-9 times the absolute value of that minimum. With a minimum of 0, require exact equality. Compute the difference before comparing it with the tolerance.
- On evaluation instance j, Δ_j = loss_j(θ_F, R_β(θ_F)) − loss_j(θ*, R_β(θ*)). Let Δ be the mean. Report loss units and the percentage of mean status-quo loss. Because selection precedes evaluation, Δ can be negative.

## 6. Catalog environments

- In the endogenous catalog, listing follows the plan actually executed, as in Section 3.
- In the exogenous catalog, draw a calendar independently of the current plan. Draw a plan S_0 from the endogenous status-quo response R_β^endo(θ_0) at the same F and β, then use the listing calendar it produces in the endogenous environment. The attacker evaluates each candidate plan in expectation over that calendar distribution. At β = ∞ the distribution is concentrated on one plan, equivalent to using the listing dates realized by the status quo.
- This construction matches the marginal distribution of listing calendars under the endogenous status quo. Decoupling permits the attacker response, the joint distribution of calendars and plans, and mean loss to differ even under θ_0. Interpret the catalog contribution as the change induced by this decoupling.
- The repair budget, policy family, and reference setting are the same in both environments. Listing dates are fully determined by the development schedule. Repairs do not enter the calendar rule.

Compute anticipation gaps Δ_endo and Δ_exo for the two environments. The catalog contribution is Δ_endo − Δ_exo, paired by evaluation instance. Compare θ* across environments as well. If Δ_endo ≈ Δ_exo, any gain is evidence for general strategic patching of the kind studied by Gianini et al. A change in the gap with the catalog mechanism is required to attribute a contribution to public-signal feedback.

## 7. Attacker response and exact enumeration

Vulnerabilities interact through the shared patching budget. Listing one uses repair capacity and changes exposure to the others. This dependence holds even with unlimited development capacity.

- **Plans.** Each plan is a subset indexed by a bit mask. Plan k includes vulnerability i exactly when bit i of k is 1. For scheduling, order by publication period, then descending s_i · N_i within a period, then by index. Assign each vulnerability to the earliest period no earlier than its publication with unused capacity. The limit K ∈ {∞, 1} allows at most one new development per period when K = 1. Any development that does not fit in T periods is treated as uncompleted and incurs no development cost.
- **Plan tables.** For each θ and catalog environment, enumerate the 2^n masks and compute attacker net payoff v(S) and defender loss ℓ(S). Exogenous tables average over the listing-calendar distribution.
- **Quantal response.** Select S with probability proportional to exp(β · (v(S) − max v) / v_unit). Thus at β = 1, a payoff difference of v_unit gives an odds ratio of e. Use β ∈ {0, 1, 4, 16, ∞}.
  - At β = 0 all plans have equal probability.
  - At β = ∞ use an exact best response. Break payoff ties by the smallest mask, with the empty plan indexed by 0.
  Quantal response models bounded rationality in security games and is consistent with the reluctance to switch tools discussed by Allodi et al.
- **Defender loss in expectation.** Compute Σ_S P(S) · ℓ(S). The fixed-input selector combines the plan probabilities under θ_0 with the plan losses under candidate θ. Probabilities and losses are both indexed by bit mask.
- Enumerate all 11 values of θ. A policy's table is reused across β wherever the calendar is unchanged. In the exogenous setting the calendar distribution depends on β and the expectations are computed separately.

**Mandatory correctness checks.** Run check 2 before the grid and check 3 for every instance and grid cell during the calculation. Apply both cases of check 1 after computing the matrices for every cell, catalog, and β. Abort without writing results if any check fails.

1. At β = 0, and when all attacker responses are forcibly set to the distribution under θ_0, the two selectors must choose the same policy and Δ must equal 0.
2. Check gross attack payoff period by period, development costs, and listing dates on n = 6 instances against an independent implementation written from this specification alone by an implementer who has not seen the primary implementation.
3. Under θ_0, the exogenous listing-calendar distribution must match the realized endogenous distribution. At β = ∞ the two calendars must be identical. (a) For every calendar compare the two probabilities, allowing a difference of at most 10^-12. (b) Simulate each distinct calendar separately and reweight using the exogenous distribution from (a). Verify that the reconstructed exogenous status-quo plan table matches the primary calculation to within a relative difference of 10^-9.

## 8. First-round grid

| Dimension | Values |
| --- | --- |
| F relative to synthetic anchor F_0 | 1, 0.25, 0.05 |
| Adoption share α | 0.3, 1 |
| Listing delay L | Short (1 period), long (3 periods) |
| Development capacity K | ∞, 1 |
| Catalog | Endogenous, exogenous |
| Response sensitivity β | 0, 1, 4, 16, ∞ |

- The disjoint seed sets are 0–49 for evaluation, 2000–2049 for selection, and 1000–1049 for F_0 calibration. All cells reuse the same sets.
- For F_0 use the endogenous catalog, θ_0, β = ∞, K = ∞, L = 1, and α = 1 on the calibration instances. On F ∈ {2^(k/4) : k = −24, …, 24}, choose the F with mean developed share closest to 10%, breaking ties toward the larger F. Compare exact fractions of developments over all calibration vulnerabilities so rounding cannot change a tie. This is a synthetic anchor.
  - The 6.4% in EPSS v3 measures CVEs with observed exploitation in a particular period. It does not estimate potential development.
  - RAND's 22 days is development time measured from discovery of an exploitable vulnerability. It does not measure time from CVE publication to first exploitation.

## 9. Prespecified decision criteria

- The denominator for Δ_endo, Δ_exo, and the catalog contribution is mean evaluation loss under θ_0 in the endogenous catalog at the same β.
- When that denominator is below 1% of mean no-patching loss, report the gap in loss units without a percentage. Count such cells separately by β and classify them as failing the criterion.
- Use 2,000 paired bootstrap resamples of evaluation instances with seed 20261126 and 95% percentile intervals. Keep the policies selected on the selection set fixed during resampling.
- A quantity **meets the criterion** in a cell if the lower interval endpoint is greater than 0 and the point estimate is at least 2% of the cell's mean status-quo loss.
- A quantity **holds** at a given β if there is a common pair (L, K) such that at both α = 0.3 and α = 1, at least 2 adjacent values among the 3 F values meet the criterion. Report the qualifying L and K.
- **A — Catalog feedback holds.** The catalog contribution Δ_endo − Δ_exo holds at both β = ∞ and β = 4. Proceed to the planned second round.
- **B — General strategic patching or a result at exact best response only.** A fails, but at least one of the catalog contribution, Δ_endo, or Δ_exo holds at β = ∞. State which quantity holds and the applicable scope. Review these results before deciding whether to continue.
- **C — Neither criterion holds.** Report that the gains from anticipation are limited in this model and policy family. Use “performatively stable” only if repeated refitting finds a fixed point.
- Use β = 0 for correctness and report results at all β. The 2% threshold governs the decision to continue the study. Report estimated differences and intervals in the public results.

## 10. Planned second round if the first round yields A

- Refine the F grid to study reductions in development cost from AI and the hypothesis that anticipation gaps arise in the middle of the cost range.
- Study stochastic delays, one exploit development per product, larger instances with approximation error checked on small instances, and sensitivity to the distributions and budget in Sections 3.1 and 4.
- Seek propositions characterizing when an endogenous catalog changes the optimal policy.
- Consider using dated public vulnerability records to calibrate delays, such as the time from evidence of exploitation to KEV listing, and annotating automatability where labels are missing.

## 11. First-round deliverables

1. A standalone implementation and tests, independent of empirical data and the existing simulator, with all three checks in Section 7 passing.
2. For every cell and β, a table of Δ_endo, Δ_exo, the catalog contribution, θ*, θ_F, and θ_PS with nonconvergence marked as appropriate. Include differences in loss units, percentages, intervals, and F_0.
3. A descriptive examination of changes in the development set and listing dates across θ in the cell with the largest catalog contribution. Compute this after the grid is frozen and keep it outside the decision rule.
4. A statement of which outcome in Section 9 applies: A, B, or C.

The protocol calls for publishing the criteria and grid to the remote repository before computation and suggests a private OSF registration for a third-party timestamp.

## 12. Implementation and review roles

- The primary implementation covers attacker response, development scheduling, instance generation, the event chain and repair, both catalog environments, defender comparisons, paired statistics, and the grid runner.
- A separate implementer uses only this specification to produce the period-by-period calculation for n = 6, including gross attack payoff, development cost, and listing dates. This is the reference for check 2 of Section 7.
- Review covers defender budgets, adoption, the listing clock, and paired statistics. Correct and commit any issues before computation without changing the protocol after inspecting results.

## 13. Revisions made before any grid results were produced

<details>
<summary>Protocol revision history</summary>

### v3 → v4

1. Section 6 defines an exogenous calendar distribution for finite β. Version v3 specified a single frozen calendar, leaving the estimator ambiguous for a distributed status-quo response. The v4 calendar is drawn from the status-quo plan distribution and agrees with v3 at β = ∞. Section 7 check 3 now tests agreement of distributions.
2. Version v3 scaled quantal response by total no-patching payoff. At β = 4 a one-typical-vulnerability difference gave an odds ratio of approximately e^0.5, making the response close to uniform. Version v4 uses mean no-patching payoff per vulnerability, v_unit.
3. Section 5 adds separate selection and evaluation sets to limit selection optimism.
4. Set the remaining parameters before computation, including n, generation distributions, budget, baseline repair, D_obs, within-period order, tie-breaking, the F_0 calibration, bootstrap seed, percentage denominator, the treatment of K, and the full wording of outcome B.
5. Index the plan table by mask. The prior length-only interface could silently misalign rows.
6. Assign the environment and defender to the main implementation and the reference implementation to a separate, specification-only implementer.

### v4 → v4.1

The v4 grid was started once and stopped before producing results. Its empty output directory was removed.

1. Calibrate F_0 with exact fractional distances to enforce the rule that ties favor the larger F (Section 8).
2. Express the ex ante budget as the budget minus actual evidence-tier spending. With an empty catalog every θ gives identical repairs. Add a 10^-9 relative tie tolerance (Section 5).
3. Enforce all three checks in the runner and check the listing distribution directly (Section 7).
4. Count small-denominator cells separately by β (Section 9).
5. State the limits on interpreting the exogenous catalog comparison (Section 6).

### v4.1 → v4.2

Version v4.1 completed the full grid and passed the three checks as implemented at that time. Its unopened output was invalidated. Files and SHA-256 records under `apt3_simulation_results/signal-feedback-round-one-20261126-v4.1*` are retained for audit only.

1. Apply the forced status-quo response check to all cells in the runner in addition to the unit checks (Section 7).
2. Compare probabilities for each calendar. Checking expected losses alone could miss a discrepancy when different calendars produce the same loss.
3. Make the tie tolerance strictly relative. The previous tolerance was wider than specified at minimum losses below 1 (Section 5).

### v4.2 → v4.3

Version v4.2 completed the full grid. Its unopened output was invalidated and files and SHA-256 records are retained under `apt3_simulation_results/signal-feedback-round-one-20261126-v4.2*` for audit only. The v4.3 changes leave the loss-matrix calculation intact. Reproduction requires the v4.3 `response_losses.npz` to match the v4.2 file byte for byte.

1. Compute the difference before comparing with the tie tolerance. Adding the tolerance to the minimum first could round a candidate just outside the tolerance into a tie (Section 5).
2. Require the same selected policy as well as Δ = 0 in the forced-response check (Section 7).
3. Fail immediately on nonfinite values in check 3, which the previous maximum operation could silently ignore (Section 7).

</details>
