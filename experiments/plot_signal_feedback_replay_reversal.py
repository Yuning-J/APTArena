"""Draw the replay and policy-specific loss gaps over the cost grid from the two archived summaries.

Left panel: evidence-first minus score-first loss (v7.1). Right panel: gain of probability-only
ranking over score-first (v8). Each panel shows the gap under fixed-response replay and under
policy-specific responses with pointwise 95% intervals, and shades the cost cells where the two
point estimates have opposite signs.

Run from the repository root:

    python -m experiments.plot_signal_feedback_replay_reversal --output /tmp/replay_reversal_cost_grid.png
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRECTORY = Path(__file__).resolve().parents[1] / "docs/signal_feedback/results"
DEFAULT_RESPONSE_FLIP_SUMMARY = RESULTS_DIRECTORY / "response_flip_summary.json"
DEFAULT_EXPLOIT_PREDICTION_SUMMARY = RESULTS_DIRECTORY / "exploit_prediction_summary.json"
COST_STEPS_PER_DOUBLING = 4

REPLAY_COLOR = "#1baf7a"
POLICY_SPECIFIC_COLOR = "#6250d6"
OPPOSITE_SIGN_SHADE = "#ecebe7"
AXIS_COLOR = "#898781"
GRID_COLOR = "#e5e4e0"
SECONDARY_INK = "#52514e"
PRIMARY_INK = "#0b0b0b"
RELATIVE_COST_TICKS = (0.25, 0.5, 1.0, 2.0, 4.0)
RELATIVE_COST_TICK_LABELS = ("0.25", "0.5", "1", "2", "4")


@dataclass(frozen=True)
class GapCurves:
    """One panel: the gap between two rules at every cost step, under both evaluations.

    Each of ``replay`` and ``policy_specific`` is [cost step, 3] holding point, lower and upper.
    """

    title: str
    above_zero_label: str
    below_zero_label: str
    above_zero_label_side: str
    cost_steps: tuple
    replay: np.ndarray
    policy_specific: np.ndarray
    registered_cost_steps: tuple


def interval_rows(interval_records):
    """[record, 3] point, lower and upper of each interval record."""
    rows = []
    for record in interval_records:
        rows.append((record["point"], record["lower"], record["upper"]))
    return np.array(rows)


def evidence_first_curves(summary):
    levels = summary["registered"]["cost_levels"]
    cost_steps = []
    replay_records = []
    policy_specific_records = []
    for level in levels:
        cost_steps.append(level["cost_step"])
        replay_records.append(level["common_response_difference"])
        policy_specific_records.append(level["own_response_difference"])
    registered_cost_steps = []
    for test in summary["registered"]["tests"]:
        registered_cost_steps.append(test["cost_step"])
    return GapCurves(
        title="Evidence-first minus score-first loss",
        above_zero_label="score-first has lower loss",
        below_zero_label="evidence-first has lower loss",
        above_zero_label_side="right",
        cost_steps=tuple(cost_steps),
        replay=interval_rows(replay_records),
        policy_specific=interval_rows(policy_specific_records),
        registered_cost_steps=tuple(registered_cost_steps),
    )


def probability_only_curves(summary):
    registered = summary["registered"]
    cost_steps = []
    replay_records = []
    policy_specific_records = []
    for level in registered["cost_levels"]["probability"]:
        cost_steps.append(level["cost_step"])
        replay_records.append(level["replay_gain"])
        policy_specific_records.append(level["adopted_gain"])
    return GapCurves(
        title="Gain of probability-only over score-first",
        above_zero_label="probability-only has lower loss",
        below_zero_label="score-first has lower loss",
        above_zero_label_side="left",
        cost_steps=tuple(cost_steps),
        replay=interval_rows(replay_records),
        policy_specific=interval_rows(policy_specific_records),
        registered_cost_steps=(registered["R1"]["cost_step"], registered["R2"]["cost_step"]),
    )


def log2_relative_cost(cost_step):
    return cost_step / COST_STEPS_PER_DOUBLING


def draw_series(axis, positions, rows, color, marker, linestyle, label):
    axis.fill_between(positions, rows[:, 1], rows[:, 2], color=color, alpha=0.14, linewidth=0)
    axis.plot(
        positions, rows[:, 0], color=color, linewidth=1.6, linestyle=linestyle, marker=marker, markersize=4.2,
        markeredgecolor="white", markeredgewidth=0.8, label=label, solid_capstyle="round",
    )


def draw_panel(axis, curves):
    positions = np.array(curves.cost_steps) / COST_STEPS_PER_DOUBLING
    half_cell = 0.5 / COST_STEPS_PER_DOUBLING

    has_opposite_signs = curves.replay[:, 0] * curves.policy_specific[:, 0] < 0
    for position, is_opposite in zip(positions, has_opposite_signs):
        if is_opposite:
            axis.axvspan(position - half_cell, position + half_cell, color=OPPOSITE_SIGN_SHADE, linewidth=0, zorder=0)

    axis.axhline(0.0, color=AXIS_COLOR, linewidth=0.8, zorder=1)
    draw_series(axis, positions, curves.replay, REPLAY_COLOR, "o", (0, (4, 2)), "Fixed-response replay")
    draw_series(axis, positions, curves.policy_specific, POLICY_SPECIFIC_COLOR, "s", "-", "Policy-specific evaluation")

    lowest = min(curves.replay[:, 1].min(), curves.policy_specific[:, 1].min())
    highest = max(curves.replay[:, 2].max(), curves.policy_specific[:, 2].max())
    margin = 0.16 * (highest - lowest)
    axis.set_ylim(lowest - margin, highest + margin)
    for cost_step in curves.registered_cost_steps:
        axis.plot(
            [log2_relative_cost(cost_step)], [highest + 0.62 * margin], marker="v", markersize=4.5, color=SECONDARY_INK,
            linestyle="none", clip_on=False,
        )

    above_zero_label_position = {"left": 0.02, "right": 0.985}[curves.above_zero_label_side]
    axis.text(above_zero_label_position, 0.90, curves.above_zero_label + " ↑", transform=axis.transAxes,
              ha=curves.above_zero_label_side, va="top", fontsize=6.6, color=SECONDARY_INK)
    axis.text(0.985, 0.035, curves.below_zero_label + " ↓", transform=axis.transAxes, ha="right", va="bottom",
              fontsize=6.6, color=SECONDARY_INK)

    axis.set_title(curves.title, fontsize=8.2, color=PRIMARY_INK, loc="left", pad=5)
    axis.set_xlim(positions[0] - 2 * half_cell, positions[-1] + 2 * half_cell)
    axis.set_xticks(np.log2(RELATIVE_COST_TICKS))
    axis.set_xticklabels(RELATIVE_COST_TICK_LABELS)
    axis.set_xlabel("Relative development cost $\\kappa = F/F_0$ (log scale)", fontsize=7.4, color=SECONDARY_INK)
    axis.tick_params(axis="both", labelsize=7, colors=SECONDARY_INK, length=2.5, width=0.6)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS_COLOR)
        axis.spines[side].set_linewidth(0.6)


def plot_replay_reversal(response_flip_summary, exploit_prediction_summary, output):
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))
    draw_panel(axes[0], evidence_first_curves(response_flip_summary))
    draw_panel(axes[1], probability_only_curves(exploit_prediction_summary))
    axes[0].set_ylabel("Loss gap (loss points)", fontsize=7.4, color=SECONDARY_INK)

    handles, labels = axes[0].get_legend_handles_labels()
    shade_handle = plt.Rectangle((0, 0), 1, 1, color=OPPOSITE_SIGN_SHADE)
    marker_handle = plt.Line2D([], [], marker="v", markersize=4.5, color=SECONDARY_INK, linestyle="none")
    figure.legend(
        handles + [shade_handle, marker_handle],
        labels + ["Point estimates have opposite signs", "Registered test"],
        loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=2.6, columnspacing=1.4,
        bbox_to_anchor=(0.5, 1.0),
    )
    figure.subplots_adjust(left=0.075, right=0.995, bottom=0.165, top=0.80, wspace=0.17)
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Draw the replay and policy-specific loss gaps over the cost grid.")
    parser.add_argument("--response-flip-summary", type=Path, default=DEFAULT_RESPONSE_FLIP_SUMMARY)
    parser.add_argument("--exploit-prediction-summary", type=Path, default=DEFAULT_EXPLOIT_PREDICTION_SUMMARY)
    parser.add_argument("--output", type=Path, required=True, help="path for the output PNG")
    arguments = parser.parse_args()

    response_flip_summary = json.loads(arguments.response_flip_summary.read_text())
    exploit_prediction_summary = json.loads(arguments.exploit_prediction_summary.read_text())
    plot_replay_reversal(response_flip_summary, exploit_prediction_summary, arguments.output)
    print(arguments.output)


if __name__ == "__main__":
    main()
