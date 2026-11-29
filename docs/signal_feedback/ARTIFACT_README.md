# Supplementary artifact

This bundle holds English translations of the frozen specifications, the source code, the tests
and the archived result summaries behind the manuscript's synthetic patching game. `MANIFEST.sha256` lists the SHA-256
digest of every file and names the source revision the bundle was built from.

The same files live in the source repository, where the paths below are relative to its root.
`experiments.build_signal_feedback_artifact` packs them into the bundle, with this file as
`README.md` and a generated `MANIFEST.sha256`.

## Contents

| Path | What it is |
| --- | --- |
| `signal_feedback/` | The model and the analysis code: instance generation, plan simulation, attacker response, decision rules for each experiment. |
| `experiments/` | Runners for the registered comparisons and descriptive supplements, plus the figure scripts. |
| `tests/` | Unit tests, including the hand-worked cases and the cross-check against an independent reference implementation. |
| `docs/signal_feedback/SPEC.md`, `docs/signal_feedback/*_SPEC.md` | English translations of the five study protocols, including the criteria and seeds specified before evaluation. |
| `docs/signal_feedback/results/` | Result summaries (JSON), the SHA-256 lists of each run's outputs, and the figures. |

The manuscript presents the model, registered comparisons and results. This guide maps them
to the code and outputs. Each translation identifies the frozen commit and the file digest
of the Chinese original held in the private project archive.

## Requirements

Python 3.12 with `numpy` 2.5.5 and `matplotlib` 3.11.2 (see `requirements.txt`). No other
dependency and no network access is needed.

## Running the tests

From the bundle's root:

    python -m unittest discover -s tests -p 'test_signal_feedback_*.py'

## Experiments

Each specification records the freeze tag, commit, and checksum of the original protocol. The GitHub release version identifies the artifact bundle.

| Manuscript | Specification | Runner | Summary | Instances (seeds) |
| --- | --- | --- | --- | --- |
| Model | [First-round protocol](SPEC.md) | `experiments.run_signal_feedback_round_one` | `round_one_summary.json` | calibration 1000–1049, selection 2000–2049, evaluation 0–49 |
| Policy selection | [Score quality](SCORE_QUALITY_SPEC.md) | `experiments.run_signal_feedback_score_quality` | `score_quality_summary.json` | selection 31000–31199, evaluation 30000–30199 |
| Rule choice across costs and score qualities | [Policy boundary](POLICY_BOUNDARY_SPEC.md) | `experiments.run_signal_feedback_policy_boundary` | `policy_boundary_summary.json` | 40000–40399 |
| Evidence-first versus score-first in replay and after adoption | [Response-dependent ranking reversal](RESPONSE_FLIP_SPEC.md) | `experiments.run_signal_feedback_response_flip` | `response_flip_summary.json` | 42000–43599 |
| Ranking by predicted exploitation probability | [Exploitation prediction](EXPLOIT_PREDICTION_SPEC.md) | `experiments.run_signal_feedback_exploit_prediction` | `exploit_prediction_summary.json` | fit 62000–62399, evaluation 64000–65599 |

### Reproduce the registered experiments

From a clean checkout or an extracted bundle with the listed dependencies installed, run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.reproduce_signal_feedback_registered \
    --output-directory ./registered-reproduction --workers 8
```

Use a fresh output directory. This command runs all five rounds on the registered seeds, including
the registered runners' correctness checks and their scheduled variants. It needs no external
archives or data. The output contains each round's arrays and summary, plus a `verification.json`
that records the checks completed at each stage. Allow at least 2 GiB of disk space for the outputs.
With 8 workers on an arm64 machine the recorded run took about 1 hour 42 minutes.

The four bundled slices in `docs/signal_feedback/results/reproduction/` contain only the
archived values checked by the successor rounds. The manifest records their shapes, SHA-256
digests and the original archive digests. At each link the runner compares the newly generated
predecessor slice with the archived slice and runs the successor's original cross-round check
against that same archived slice. The slice checks keep the registered relative tolerance of
`1e-12`, exact zeros and the original comparison rules for loss differences. The runner compares
each full statistical summary using relative tolerance `1e-12` and absolute tolerance `1e-10`
for floating-point quantities. Policy selections and retraining paths, test decisions, labels
and all other discrete outcomes must match exactly. Two diagnostic counts, unit tests and
reference trace rows, may increase as coverage expands. The verification report records both
the archived and reproduced counts.

The original runners still accept the original full predecessor arrays with strict SHA-256
checks. Their digests are in `docs/signal_feedback/results/*_outputs.sha256`. The public runner
uses a separate entry point so numerically equivalent reruns can be verified across environments
without weakening the original archive checks.

## Identifiers in the specifications

Freeze tags (`freeze/signal-feedback-spec-*`), commit identifiers and some filenames in the
protocols refer to the private development archive. The source SHA-256 in each translation
identifies the original Chinese file as stored at its frozen commit. The translations were
prepared after the freeze. The bundle's `MANIFEST.sha256` identifies the files distributed
here, including the English translations and the archived JSON summaries.

## Other items

| Item | Where |
| --- | --- |
| Worked two-vulnerability example of the adoption-belief section | `tests/test_signal_feedback_two_vulnerability_example.py` |
| Scaling of partial-adoption losses (Lemma 1) | `AdoptionShareScalingTest` in `tests/test_signal_feedback_plan_simulation.py` |
| Figure of the loss gaps over the cost grid | `experiments.plot_signal_feedback_replay_reversal` |
| Figure of predictor concordance and rule gain | `experiments.plot_signal_feedback_prediction_quality` |
| Figure of rule rankings across costs and score qualities | `experiments.plot_signal_feedback_policy_boundary` |
| Round-by-round refit of the predictor, with pooled and damped refits and the product rule (descriptive) | `experiments.run_signal_feedback_retraining`, `retraining_summary.json`, `retraining_pooled_summary.json`, `retraining_damped_summary.json`, `retraining_product_summary.json`; fit seeds 82000–82399, evaluation 83000–83799 |
| Replay comparison for the score-ranked evidence tier (descriptive) | `experiments.run_signal_feedback_evidence_plus_score`, `evidence_plus_score_summary.json`; seeds 88000–88799 |
| Variant with attribute shares counted in public records (descriptive) | `experiments.run_signal_feedback_empirical_shares`, `empirical_shares_summary.json`; fit seeds 86000–86399, evaluation 87000–87799 |
| Figure of the gain after each refit round | `experiments.plot_signal_feedback_retraining` |
| Believed adoption share and the split of the loss change (descriptive) | `experiments.run_signal_feedback_adoption_belief`, `adoption_belief_summary.json`, `experiments.plot_signal_feedback_adoption_belief` |
| Sampled attacker response and the exploration with 16 and 32 vulnerabilities | `signal_feedback/plan_sampling.py`, `experiments.explore_signal_feedback_large_instances`, `large_instances_16_exploration.json`, `large_instances_32_exploration.json`; seeds 81000–81059. |
| Dispersed-start diagnostics for the 32-vulnerability sampler (Appendix B) | `experiments.diagnose_signal_feedback_plan_sampler`, `large_instances_32_sampler_diagnostics.json` (seeds 81000–81059), and `large_instances_32_sampler_diagnostics_long.json` (81000–81019). |

### Believed adoption

The descriptive sweep reuses the 1,600 instances and three prespecified cost settings from the
registered response-flip experiment. Actual adoption is fixed at 1. The attacker's believed
adoption share varies from 0 to 1 in increments of 0.05. The endpoints reproduce fixed-response
replay and policy-specific evaluation. The sweep uses paired, pointwise 95% bootstrap intervals
and adds no confirmatory test.

Run `python -m experiments.run_signal_feedback_adoption_belief --output-dir <new-directory>`.
The summary records the curves, sign changes, loss decomposition and endpoint checks.

### Predictor refits and the score-ranked evidence tier

The refit analysis evaluates ten successive refits at relative costs 0.177, 0.707 and 1.682,
using separate fitting and evaluation seeds. To reproduce the four archived summaries, run
`python -m experiments.run_signal_feedback_retraining --output-dir <new-directory>` with each
pair of `--update` and `--rule` values below. Pooling, damping and the product-rule comparison
were added after the latest-round probability-only run.

| Update | Rule |
| --- | --- |
| `latest` | `probability` |
| `pooled` | `probability` |
| `damped` | `probability` |
| `latest` | `probability_times_public_score` |

Run `python -m experiments.run_signal_feedback_evidence_plus_score --output-dir <new-directory>`
for the score-ranked evidence tier comparison. It uses 800 new instances and the response-flip
configuration over all 21 cost levels. The evidence-plus-score rule ranks listed vulnerabilities
by score first, then spends any remaining budget on unlisted vulnerabilities in score order.
Both supplements report unadjusted pointwise intervals.

### Larger instances and sampler diagnostics

To compare exact enumeration with sampling on the 60-instance panel, run:

```sh
python -m experiments.explore_signal_feedback_large_instances \
    --vulnerability-count 16 --instances 60 --exact --output <file>
```

Use `--vulnerability-count 32 --instances 60` without `--exact` for the larger sampled
comparison. For the short diagnostics run `experiments.diagnose_signal_feedback_plan_sampler`
with `--vulnerability-count 32 --instances 60`, and pass
`docs/signal_feedback/results/large_instances_32_exploration.json` to `--compare`.
For the longer diagnostics use
`--vulnerability-count 32 --instances 20 --burn-in-sweeps 60 --sample-sweeps 120`.
Use `--output` to write each summary to a fresh path. The `sampler` field records the starts,
burn-in and retained sweeps. Wall times are specific to each run.

## Public-record input counts

Run `python -m experiments.summarize_signal_feedback_public_records` from the bundle root.
It recomputes the publication-cohort counts, both attribute shares and the KEV listing-lag
quartiles from the bundled monthly counts and lag histogram. The snapshot filenames, source
URLs, retrieval times and digests are in `docs/signal_feedback/EMPIRICAL_SHARES_INPUTS.tsv`.
The counting rules are:

1. Keep the latest NVD record per CVE by `lastModified`. On timestamp ties, later feeds in the
   manifest win, with the modified feed processed last. After merging, retain records with
   UTC publication dates from April 14, 2021 through October 26, 2026 and exclude rejected CVEs.
2. For CVSS v3, prefer Primary entries, then v3.1, then the first entry in feed order. Among
   CVEs with a selected vector, count how many have `AV:N`.
3. For SSVC, keep the latest assessment recorded by NVD with exactly one valid Automatable
   value (yes/no). Prefer dated assessments to undated assessments and use feed order to
   break timestamp ties. Count the yes decisions among CVEs with a selected assessment.
4. Join the retained CVEs to CISA's KEV CSV and count entries with `dateAdded` on or before the
   cutoff. Listing-lag quartiles use linear interpolation on the differences between KEV
   listing dates and NVD publication dates.

Add `--source-dir <historical-feed-directory>` to verify the original files and recount.
The URLs identify the sources, whose current downloads can differ from the dated snapshot.
Run `python -m experiments.run_signal_feedback_empirical_shares --output-dir <new-directory>`
to reproduce the descriptive variant with the archived shares of 0.74 and 0.23. The model's
other parameters are those of the registered comparison.
