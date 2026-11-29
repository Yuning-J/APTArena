"""Draw the probability-only rule's gain over score-first after each refit round, from the archived summaries.

One panel per development cost. Refits that use the latest round's labels alone are shown with
their policy-specific gain and their replay gain; refits that pool the labels of every round
so far are shown with their policy-specific gain. Gains are shares of that cost's status-quo
loss, with pointwise 95% intervals.

Run from the repository root:

    python -m experiments.plot_signal_feedback_retraining --output /tmp/retraining_rounds.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRECTORY = Path(__file__).resolve().parents[1] / "docs/signal_feedback/results"
DEFAULT_SUMMARY = RESULTS_DIRECTORY / "retraining_summary.json"
DEFAULT_POOLED_SUMMARY = RESULTS_DIRECTORY / "retraining_pooled_summary.json"
REPLAY_COLOR = "#1baf7a"
POLICY_SPECIFIC_COLOR = "#6250d6"
POOLED_COLOR = "#eb6834"
AXIS_COLOR = "#898781"
GRID_COLOR = "#e5e4e0"
SECONDARY_INK = "#52514e"
PRIMARY_INK = "#0b0b0b"
INTERVAL_FIELDS = ("point", "lower", "upper")


def percent_rows(rounds, key, status_quo_mean_loss):
    """[round, 3] point, lower and upper of one gain as percentages of the status-quo loss."""
    rows = []
    for record in rounds:
        row = []
        for field in INTERVAL_FIELDS:
            row.append(100.0 * record[key][field] / status_quo_mean_loss)
        rows.append(row)
    return np.array(rows)


def draw_series(axis, round_numbers, rows, color, marker, linestyle, label):
    axis.fill_between(round_numbers, rows[:, 1], rows[:, 2], color=color, alpha=0.14, linewidth=0)
    axis.plot(
        round_numbers, rows[:, 0], color=color, linewidth=1.6, linestyle=linestyle, marker=marker, markersize=4.2,
        markeredgecolor="white", markeredgewidth=0.8, label=label, solid_capstyle="round",
    )


def draw_panel(axis, level, pooled_level):
    rounds = level["rounds"]
    round_numbers = np.arange(len(rounds))
    status_quo_mean_loss = level["status_quo_mean_loss"]

    axis.axhline(0.0, color=AXIS_COLOR, linewidth=0.8, zorder=1)
    draw_series(
        axis, round_numbers, percent_rows(rounds, "replay_gain", status_quo_mean_loss), REPLAY_COLOR, "o", (0, (4, 2)),
        "Fixed-response replay, latest-round refits",
    )
    draw_series(
        axis, round_numbers, percent_rows(rounds, "policy_specific_gain", status_quo_mean_loss), POLICY_SPECIFIC_COLOR,
        "s", "-", "Policy-specific evaluation, latest-round refits",
    )
    draw_series(
        axis, round_numbers, percent_rows(pooled_level["rounds"], "policy_specific_gain", status_quo_mean_loss),
        POOLED_COLOR, "^", (0, (1, 1.5)), "Policy-specific evaluation, pooled refits",
    )

    axis.set_title(f"Relative cost $\\kappa$ = {level['relative_cost']:.3g}", fontsize=8.2, color=PRIMARY_INK, loc="left", pad=5)
    axis.set_xticks(round_numbers[::2])
    axis.set_xlabel("Refit round", fontsize=7.4, color=SECONDARY_INK)
    axis.tick_params(axis="both", labelsize=7, colors=SECONDARY_INK, length=2.5, width=0.6)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS_COLOR)
        axis.spines[side].set_linewidth(0.6)


def plot_retraining(summary, pooled_summary, output):
    cost_levels = summary["cost_levels"]
    figure, axes = plt.subplots(1, len(cost_levels), figsize=(7.16, 2.35))
    for axis, level, pooled_level in zip(axes, cost_levels, pooled_summary["cost_levels"]):
        draw_panel(axis, level, pooled_level)
    axes[0].set_ylabel("Gain over score-first\n(% of status-quo loss)", fontsize=7.4, color=SECONDARY_INK)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=6.6, handlelength=2.4, columnspacing=1.2,
        bbox_to_anchor=(0.5, 1.0),
    )
    figure.subplots_adjust(left=0.085, right=0.995, bottom=0.19, top=0.78, wspace=0.24)
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Draw the rule's gain over score-first after each refit round.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="summary of the latest-round refits")
    parser.add_argument("--pooled-summary", type=Path, default=DEFAULT_POOLED_SUMMARY, help="summary of the pooled refits")
    parser.add_argument("--output", type=Path, required=True, help="path for the output PNG")
    arguments = parser.parse_args()

    plot_retraining(
        json.loads(arguments.summary.read_text()), json.loads(arguments.pooled_summary.read_text()), arguments.output,
    )
    print(arguments.output)


if __name__ == "__main__":
    main()
