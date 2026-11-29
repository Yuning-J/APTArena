"""Refit the exploitation predictor round after round and follow the rule that ranks by it.

RETRAINING_SPEC.md. A descriptive supplement to EXPLOIT_PREDICTION_SPEC.md v8: it reuses that
specification's registered configuration and its fitting and evaluation code on fresh instances,
adds no test and changes no verdict. Round 0 fits the predictor on status-quo exploitation
probabilities. Each later round fits it on probabilities induced when adopters rank by earlier
predictors: by the previous one alone, by all of them pooled, or by a damped mix.

Run from the repository root:

    python -m experiments.run_signal_feedback_retraining --output-dir /path/to/new/directory
"""

import argparse
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.run_signal_feedback_exploit_prediction import (
    REGISTERED, RULE_PROBABILITY, RULE_PRODUCT, prepared_instance, scorer_parameters,
)
from signal_feedback.exploit_prediction import fit_exploit_scorer, pairwise_concordance
from signal_feedback.exploit_prediction_decision import defined_mean_record
from signal_feedback.exploit_prediction_outcomes import adopted_rule_response, cost_baseline
from signal_feedback.policy_boundary_decision import interval_record, resample_weights

SPECIFICATION = "RETRAINING_SPEC.md v2, descriptive supplement to freeze/signal-feedback-spec-v8"
FIT_SEEDS = tuple(range(82000, 82400))
EVALUATION_SEEDS = tuple(range(83000, 83800))
PILOT_FIT_SEEDS = tuple(range(89000, 89010))
PILOT_EVALUATION_SEEDS = tuple(range(89100, 89110))
COST_STEPS = (-10, -2, 3)
REFIT_ROUNDS = 10
CONFIGURATION = dataclasses.replace(
    REGISTERED, label="retraining", cost_steps=COST_STEPS, rules=(RULE_PROBABILITY,), has_extras=False,
)
UPDATE_LATEST = "latest"
UPDATE_POOLED = "pooled"
UPDATE_DAMPED = "damped"
UPDATES = (UPDATE_LATEST, UPDATE_POOLED, UPDATE_DAMPED)
DAMPING_WEIGHT = 0.5
FEATURE_NAMES = (
    "publication_period", "log_exposed_count", "log_public_score", "has_remedy", "log_relative_public_value",
)
MEASURES = ("policy_specific_gain", "replay_gain", "concordance_with_fitting_target", "concordance_under_own_adoption")
POLICY_SPECIFIC_GAIN = 0
REPLAY_GAIN = 1
CONCORDANCE_WITH_FITTING_TARGET = 2
CONCORDANCE_UNDER_OWN_ADOPTION = 3


@dataclass(frozen=True)
class LabelTask:
    """One fitting seed; ``scorers`` holds one scorer per cost step, or is empty for the status quo."""

    seed: int
    configuration: object
    scorers: tuple
    rule: str


@dataclass(frozen=True)
class EvaluationTask:
    """One evaluation seed at one configuration, with every round's scorers (one scorer per cost step each)."""

    seed: int
    configuration: object
    scorers_by_round: tuple
    rule: str = RULE_PROBABILITY


def ranking_scores(rule, predictions, public_scores):
    """The scores adopters sort by: the predictions, or the predictions times the public scores."""
    if rule == RULE_PRODUCT:
        return predictions * public_scores
    return predictions


def induced_labels(task):
    """(features [vulnerability, feature], exploitation probabilities [cost, vulnerability]) of one fitting seed.

    The probabilities are those under the status-quo response, or with scorers in the task, under
    the response to adopters that rank by those scorers.
    """
    configuration = task.configuration
    prepared = prepared_instance(task.seed, configuration)
    probabilities = np.empty((len(configuration.cost_steps), configuration.vulnerability_count))
    for cost_index, cost_step in enumerate(configuration.cost_steps):
        baseline = cost_baseline(prepared, cost_step, configuration.rationality)
        response = baseline.status_quo
        if task.scorers:
            predictions = task.scorers[cost_index].predict(prepared.features)
            response = adopted_rule_response(
                prepared, baseline, configuration.rationality,
                ranking_scores(task.rule, predictions, prepared.instance.public_scores),
            )
        probabilities[cost_index] = response.exploitation_probabilities
    return prepared.features, probabilities


def pooled_labels(configuration, fit_seeds, scorers, rule, pool):
    """(features [row, feature], probabilities [cost, row]) over the fitting seeds, rows in seed order."""
    tasks = []
    for seed in fit_seeds:
        tasks.append(LabelTask(seed, configuration, scorers, rule))
    features_by_instance = []
    probabilities_by_instance = []
    for features, probabilities in pool.imap(induced_labels, tasks, chunksize=4):
        features_by_instance.append(features)
        probabilities_by_instance.append(probabilities)
    return np.concatenate(features_by_instance), np.concatenate(probabilities_by_instance, axis=1)


def fitted_scorers(features, fitting_targets):
    """One scorer per cost step, fitted to ``fitting_targets`` [cost, row]."""
    scorers = []
    for cost_targets in fitting_targets:
        scorers.append(fit_exploit_scorer(features, cost_targets))
    return tuple(scorers)


def next_fitting_targets(update, previous_targets, induced_by_round):
    """The probabilities the next predictor is fitted to, from the label sets induced so far.

    ``induced_by_round`` starts with the status-quo labels and ends with the labels induced by
    the latest predictor. ``latest`` uses that last set alone, ``pooled`` the mean of all sets,
    ``damped`` an even mix of the previous fitting targets and the last set.
    """
    if update == UPDATE_POOLED:
        return np.mean(induced_by_round, axis=0)
    if update == UPDATE_DAMPED:
        return (1.0 - DAMPING_WEIGHT) * previous_targets + DAMPING_WEIGHT * induced_by_round[-1]
    return induced_by_round[-1]


def fit_every_round(configuration, fit_seeds, refit_rounds, pool, update=UPDATE_LATEST, rule=RULE_PROBABILITY):
    """Scorers of rounds 0 to ``refit_rounds``, each a tuple holding one scorer per cost step."""
    features, status_quo_labels = pooled_labels(configuration, fit_seeds, (), rule, pool)
    induced_by_round = [status_quo_labels]
    fitting_targets = status_quo_labels
    scorers = fitted_scorers(features, fitting_targets)
    scorers_by_round = [scorers]
    for _ in range(refit_rounds):
        _, induced = pooled_labels(configuration, fit_seeds, scorers, rule, pool)
        induced_by_round.append(induced)
        fitting_targets = next_fitting_targets(update, fitting_targets, induced_by_round)
        scorers = fitted_scorers(features, fitting_targets)
        scorers_by_round.append(scorers)
    return tuple(scorers_by_round)


def evaluation_measures(task):
    """(measures [cost, round, measure] ordered as MEASURES, status-quo losses [cost]) of one evaluation seed.

    Gains are the score-first loss minus the rule's loss, so positive values favor the rule. The
    concordance with the fitting target compares a round's predictions with the status-quo
    exploitation probabilities in round 0 and with the probabilities under the response to the
    previous round's rule afterwards.
    """
    configuration = task.configuration
    cost_steps = configuration.cost_steps
    prepared = prepared_instance(task.seed, configuration)
    public_scores = prepared.instance.public_scores
    measures = np.empty((len(cost_steps), len(task.scorers_by_round), len(MEASURES)))
    status_quo_losses = np.empty(len(cost_steps))
    for cost_index, cost_step in enumerate(cost_steps):
        baseline = cost_baseline(prepared, cost_step, configuration.rationality)
        status_quo_losses[cost_index] = baseline.status_quo.own_loss
        previous_probabilities = baseline.status_quo.exploitation_probabilities
        for round_index, scorers in enumerate(task.scorers_by_round):
            predictions = scorers[cost_index].predict(prepared.features)
            response = adopted_rule_response(
                prepared, baseline, configuration.rationality, ranking_scores(task.rule, predictions, public_scores),
            )
            round_measures = measures[cost_index, round_index]
            round_measures[POLICY_SPECIFIC_GAIN] = baseline.score_first.own_loss - response.own_loss
            round_measures[REPLAY_GAIN] = np.dot(
                baseline.status_quo.plan_probabilities, baseline.score_first.losses - response.losses,
            )
            round_measures[CONCORDANCE_WITH_FITTING_TARGET] = pairwise_concordance(predictions, previous_probabilities)
            round_measures[CONCORDANCE_UNDER_OWN_ADOPTION] = pairwise_concordance(
                predictions, response.exploitation_probabilities,
            )
            previous_probabilities = response.exploitation_probabilities
    return measures, status_quo_losses


def largest_parameter_change(scorer, previous_scorer):
    """Largest absolute change of any standardisation or regression parameter between two scorers."""
    largest_change = 0.0
    for parameter, previous_parameter in zip(scorer_parameters(scorer), scorer_parameters(previous_scorer)):
        largest_change = max(largest_change, float(np.abs(parameter - previous_parameter).max()))
    return largest_change


def predictor_record(scorer):
    """Intercept and the weight of each standardised feature."""
    weights = {}
    for feature_name, weight in zip(FEATURE_NAMES, scorer.weights):
        weights[feature_name] = float(weight)
    return {"intercept": float(scorer.intercept), "weights": weights}


def round_records(cost_index, measures, status_quo_mean_loss, scorers_by_round, weights):
    """One record per round at one cost step from [instance, round, measure] values."""
    records = []
    for round_index, scorers in enumerate(scorers_by_round):
        values = measures[:, round_index]
        policy_specific_gain = interval_record(values[:, POLICY_SPECIFIC_GAIN], weights)
        record = {
            "round": round_index,
            "policy_specific_gain": policy_specific_gain,
            "policy_specific_gain_percent_of_status_quo_loss": 100.0 * policy_specific_gain["point"] / status_quo_mean_loss,
            "replay_gain": interval_record(values[:, REPLAY_GAIN], weights),
            "concordance_with_fitting_target": defined_mean_record(values[:, CONCORDANCE_WITH_FITTING_TARGET], weights),
            "concordance_under_own_adoption": defined_mean_record(values[:, CONCORDANCE_UNDER_OWN_ADOPTION], weights),
            "largest_parameter_change_from_previous_round": None,
            "predictor": predictor_record(scorers[cost_index]),
        }
        if round_index > 0:
            record["largest_parameter_change_from_previous_round"] = largest_parameter_change(
                scorers[cost_index], scorers_by_round[round_index - 1][cost_index],
            )
        records.append(record)
    return records


def build_summary(fit_seeds, evaluation_seeds, measures, status_quo_losses, scorers_by_round, is_pilot, update, rule):
    """Summary from measures [instance, cost, round, measure] and status-quo losses [instance, cost]."""
    weights = resample_weights(len(evaluation_seeds))
    cost_levels = []
    for cost_index, cost_step in enumerate(COST_STEPS):
        status_quo_mean_loss = float(status_quo_losses[:, cost_index].mean())
        cost_levels.append({
            "cost_step": cost_step,
            "relative_cost": 2 ** (cost_step / 4),
            "status_quo_mean_loss": status_quo_mean_loss,
            "rounds": round_records(cost_index, measures[:, cost_index], status_quo_mean_loss, scorers_by_round, weights),
        })
    return {
        "specification": SPECIFICATION,
        "pilot": is_pilot,
        "rule": rule,
        "update": update,
        "fit_seeds": [fit_seeds[0], fit_seeds[-1]],
        "evaluation_seeds": [evaluation_seeds[0], evaluation_seeds[-1]],
        "refit_rounds": REFIT_ROUNDS,
        "gain": "score-first loss minus the rule's loss; positive favors the rule",
        "intervals": "pointwise 95% bootstrap over evaluation instances, conditional on the fitted scorers",
        "cost_levels": cost_levels,
    }


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Refit the predictor round after round and follow the rule that uses it.")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the arrays and the summary")
    parser.add_argument("--update", choices=UPDATES, default=UPDATE_LATEST, help="which induced labels each refit uses")
    parser.add_argument("--rule", choices=(RULE_PROBABILITY, RULE_PRODUCT), default=RULE_PROBABILITY)
    parser.add_argument("--pilot", action="store_true", help="use the ten pilot seeds of each kind")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    fit_seeds = PILOT_FIT_SEEDS if arguments.pilot else FIT_SEEDS
    evaluation_seeds = PILOT_EVALUATION_SEEDS if arguments.pilot else EVALUATION_SEEDS
    if arguments.output_dir.exists():
        raise FileExistsError(arguments.output_dir)

    measures = np.empty((len(evaluation_seeds), len(COST_STEPS), REFIT_ROUNDS + 1, len(MEASURES)))
    status_quo_losses = np.empty((len(evaluation_seeds), len(COST_STEPS)))
    with Pool(arguments.workers) as pool:
        scorers_by_round = fit_every_round(
            CONFIGURATION, fit_seeds, REFIT_ROUNDS, pool, arguments.update, arguments.rule,
        )
        tasks = []
        for seed in evaluation_seeds:
            tasks.append(EvaluationTask(seed, CONFIGURATION, scorers_by_round, arguments.rule))
        for instance_index, (instance_measures, instance_losses) in enumerate(
            pool.imap(evaluation_measures, tasks, chunksize=4),
        ):
            measures[instance_index] = instance_measures
            status_quo_losses[instance_index] = instance_losses

    summary = build_summary(
        fit_seeds, evaluation_seeds, measures, status_quo_losses, scorers_by_round, arguments.pilot, arguments.update,
        arguments.rule,
    )
    arguments.output_dir.mkdir(parents=True)
    arrays_path = arguments.output_dir / "retraining_outcomes.npz"
    np.savez_compressed(arrays_path, measures=measures, status_quo_losses=status_quo_losses, cost_steps=np.array(COST_STEPS))
    summary_path = arguments.output_dir / "retraining_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    checksum_lines = []
    for path in (arrays_path, summary_path):
        checksum_lines.append(f"{sha256_of(path)}  {path.name}")
    (arguments.output_dir / "retraining_outputs.sha256").write_text("\n".join(checksum_lines) + "\n")
    print("\n".join(checksum_lines))


if __name__ == "__main__":
    main()
