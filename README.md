# When Replay Misranks Vulnerability Patching Rules

Code, frozen specifications and archived result summaries for the manuscript
*When Replay Misranks Vulnerability Patching Rules: A Game-Theoretic Analysis of Attacker Response*.

**Start here:** [reproduce the registered experiments](#rerunning-an-experiment) ·
[artifact guide](docs/signal_feedback/ARTIFACT_README.md) · [run the tests](#running-the-tests)

The manuscript studies a synthetic leader–follower patching game. Defenders commit to a budgeted
patching rule, an attacker observes it and chooses which exploits to develop at a cost, and observed
exploitation triggers delayed catalog listing. Two evaluations of a candidate rule are compared:
fixed-response replay, which keeps the attacker's response to the status quo, and policy-specific
evaluation, which lets the attacker respond to the rule itself.

![A synthetic instance feeds the plan simulation and the attacker's response; their outputs give the two evaluations of a candidate rule, fixed-response replay and policy-specific evaluation. Specifications fixed before each run drive the runners, which evaluate the model and pass losses to the registered tests and the archived results.](docs/architecture.svg)

## Contents

| Path | What it is |
| --- | --- |
| `signal_feedback/` | The model and the analysis code: instance generation, plan simulation, attacker response, decision rules for each experiment. |
| `experiments/` | Runners for the registered comparisons and the descriptive supplements, plus the figure scripts. |
| `tests/` | Unit tests, including hand-worked cases and a cross-check against an independent reference implementation. |
| `docs/signal_feedback/` | Versioned specifications (`*_SPEC.md`), the result notes written after each run (`*_RESULTS.md`), and `results/` with the JSON summaries, SHA-256 lists and figures. |

[`docs/signal_feedback/ARTIFACT_README.md`](docs/signal_feedback/ARTIFACT_README.md) maps each part of
the manuscript to its specification, runner, summary file and instance seeds.

The specifications and result notes are written in Chinese. The manuscript states every registered
test in English, and the JSON summaries use English keys.

## Requirements

Python 3.12 with the packages pinned in `requirements.txt` (`numpy` and `matplotlib`). No network
access is needed.

## Running the tests

From the repository root:

    python -m unittest discover -s tests -p 'test_signal_feedback_*.py'

## Rerunning an experiment

From the repository root, run all five registered rounds and verify the archived summaries:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.reproduce_signal_feedback_registered --output-directory ./registered-reproduction --workers 8

The command needs only this checkout and the dependencies above. With 8 workers on an arm64 machine the
recorded run took about 1 hour 42 minutes; allow 2 GiB of disk space for its outputs. It validates small archived
slices at every transition and compares the full summaries, with exact checks for policy
choices and study decisions. The [artifact guide](docs/signal_feedback/ARTIFACT_README.md#reproduce-the-registered-experiments)
describes the tolerances and output. The individual runners retain strict SHA-256 verification
of the full frozen input arrays for archival runs.

The public-record inputs can be checked with the bundled aggregate data:

    python -m experiments.summarize_signal_feedback_public_records

The [counting rules](docs/signal_feedback/EMPIRICAL_SHARES_SPEC.md#2-从公开记录数出的比例)
and [source digests](docs/signal_feedback/EMPIRICAL_SHARES_INPUTS.tsv) describe how to
recount from the dated NVD and KEV files.

## License

MIT, see [LICENSE](LICENSE).
