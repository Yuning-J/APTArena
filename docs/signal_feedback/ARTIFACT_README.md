# Supplementary artifact

This bundle holds the frozen specifications, the source code, the tests and the archived result
summaries behind the manuscript's synthetic patching game. `MANIFEST.sha256` lists the SHA-256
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
| `docs/signal_feedback/*_SPEC.md` | Versioned specifications. The registered specifications give the tests, decision rules and seeds fixed before evaluation. Descriptive supplements identify any post hoc choices. |
| `docs/signal_feedback/*_RESULTS.md` | The result notes written after each run. |
| `docs/signal_feedback/results/` | Result summaries (JSON), the SHA-256 lists of each run's outputs, and the figures. |

The specifications and result notes are written in Chinese. The manuscript's evaluation-design
subsection states every registered test in English, and the JSON summaries use English keys.

## Requirements

Python 3.12 with `numpy` 2.5.5 and `matplotlib` 3.11.2 (see `requirements.txt`). No other
dependency and no network access is needed.

## Running the tests

From the bundle's root:

    python -m unittest discover -s tests -p 'test_signal_feedback_*.py'

## Experiments

| Manuscript | Specification | Runner | Summary | Instances (seeds) |
| --- | --- | --- | --- | --- |
| Model | `SPEC.md` (v4.3) | `experiments.run_signal_feedback_round_one` | `round_one_summary.json` | calibration 1000–1049, selection 2000–2049, evaluation 0–49 |
| Policy selection | `SCORE_QUALITY_SPEC.md` (v5.1) | `experiments.run_signal_feedback_score_quality` | `score_quality_summary.json` | selection 31000–31199, evaluation 30000–30199 |
| Rule choice across costs and score qualities | `POLICY_BOUNDARY_SPEC.md` (v6.1) | `experiments.run_signal_feedback_policy_boundary` | `policy_boundary_summary.json` | 40000–40399 |
| Evidence-first versus score-first in replay and after adoption | `RESPONSE_FLIP_SPEC.md` (v7.1) | `experiments.run_signal_feedback_response_flip` | `response_flip_summary.json` | 42000–43599 |
| Ranking by predicted exploitation probability | `EXPLOIT_PREDICTION_SPEC.md` (v8) | `experiments.run_signal_feedback_exploit_prediction` | `exploit_prediction_summary.json` | fit 62000–62399, evaluation 64000–65599 |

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

The specifications, result notes and runners name freeze tags (`freeze/signal-feedback-spec-*`)
and short commit identifiers. They refer to the development history in which each specification
was fixed before its evaluation run. That history is not distributed with these files, which are
its final state, so the tags and identifiers cannot be looked up here.

## Other items

| Item | Where |
| --- | --- |
| Worked two-vulnerability example of the adoption-belief section | `tests/test_signal_feedback_two_vulnerability_example.py` |
| Scaling of partial-adoption losses (Lemma 1) | `AdoptionShareScalingTest` in `tests/test_signal_feedback_plan_simulation.py` |
| Figure of the loss gaps over the cost grid | `experiments.plot_signal_feedback_replay_reversal` |
| Figure of predictor concordance and rule gain | `experiments.plot_signal_feedback_prediction_quality` |
| Figure of rule rankings across costs and score qualities | `experiments.plot_signal_feedback_policy_boundary` |
| Round-by-round refit of the predictor, with pooled and damped refits and the product rule (descriptive) | `RETRAINING_SPEC.md`, `RETRAINING_RESULTS.md`, `experiments.run_signal_feedback_retraining`, `retraining_summary.json`, `retraining_pooled_summary.json`, `retraining_damped_summary.json`, `retraining_product_summary.json`; fit seeds 82000–82399, evaluation 83000–83799 |
| Replay comparison for the score-ranked evidence tier (descriptive) | `EVIDENCE_PLUS_SCORE_SPEC.md`, `EVIDENCE_PLUS_SCORE_RESULTS.md`, `experiments.run_signal_feedback_evidence_plus_score`, `evidence_plus_score_summary.json`; seeds 88000–88799 |
| Variant with attribute shares counted in public records (descriptive) | `EMPIRICAL_SHARES_SPEC.md`, `EMPIRICAL_SHARES_RESULTS.md`, `experiments.run_signal_feedback_empirical_shares`, `empirical_shares_summary.json`; fit seeds 86000–86399, evaluation 87000–87799 |
| Figure of the gain after each refit round | `experiments.plot_signal_feedback_retraining` |
| Believed adoption share and the split of the loss change (descriptive, on the instances of the evidence-first versus score-first experiment) | `ADOPTION_BELIEF_SPEC.md`, `ADOPTION_BELIEF_RESULTS.md`, `experiments.run_signal_feedback_adoption_belief`, `adoption_belief_summary.json`, `experiments.plot_signal_feedback_adoption_belief` |
| Sampled attacker response and the exploration with 16 and 32 vulnerabilities | `signal_feedback/plan_sampling.py`, `experiments.explore_signal_feedback_large_instances`, `LARGE_INSTANCES_EXPLORATION.md`, `large_instances_16_exploration.json`, `large_instances_32_exploration.json`; seeds 81000–81059. |
| Dispersed-start diagnostics for the 32-vulnerability sampler (Appendix B) | `experiments.diagnose_signal_feedback_plan_sampler`, `large_instances_32_sampler_diagnostics.json` (seeds 81000–81059), and `large_instances_32_sampler_diagnostics_long.json` (81000–81019). |

The sampler diagnostics' `sampler` field records the starts, burn-in, and retained sweeps.
For the 60-instance run, use `--vulnerability-count 32` and pass the archived
`large_instances_32_exploration.json` to `--compare`. For the longer run, use
`--vulnerability-count 32 --instances 20 --burn-in-sweeps 60 --sample-sweeps 120`.
Use `--output` to write to a fresh path. Wall times are specific to each run.

## Public-record input counts

Run `python -m experiments.summarize_signal_feedback_public_records` from the bundle root.
It recomputes the publication-cohort counts, both attribute shares and the KEV listing-lag
quartiles from the bundled monthly counts and lag histogram. The snapshot filenames, source
URLs, retrieval times and digests are in `docs/signal_feedback/EMPIRICAL_SHARES_INPUTS.tsv`.
The selection rules for duplicate CVEs, CVSS vectors and SSVC assessments are in Section 2
of `EMPIRICAL_SHARES_SPEC.md`. To verify the original sources and rebuild the bundled totals,
add `--source-dir <historical-feed-directory>`. The source URLs serve as provenance for a
dated snapshot. They may now serve newer files.
