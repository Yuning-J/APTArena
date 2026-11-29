"""Draw, for the three rules that rank by a predicted probability, how the predictor's concordance and the rule's gain move.

Both panels are read from the archived v8 summary at the registered intermediate cost. Left: the
predictor's pairwise concordance under the response to score-first and under the response to the
rule that uses it. Right: the rule's gain over score-first under fixed-response replay and under
policy-specific responses.

Run from the repository root:

    python -m experiments.plot_signal_feedback_prediction_quality --output /tmp/prediction_quality_and_gain.png
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

DEFAULT_SUMMARY = (
    Path(__file__).resolve().parents[1] / "docs/signal_feedback/results/exploit_prediction_summary.json"
)
RULES = (
    ("probability", "Probability-only"),
    ("probability_times_public_score", "Probability ×\npublication score"),
    ("exact_probability", "Exact status-quo\nprobability (idealized)"),
)

REPLAY_COLOR = "#1baf7a"
POLICY_SPECIFIC_COLOR = "#6250d6"
BEFORE_COLOR = "#898781"
AFTER_COLOR = "#0b0b0b"
CONNECTOR_COLOR = "#c3c2b7"
AXIS_COLOR = "#898781"
GRID_COLOR = "#e5e4e0"
SECONDARY_INK = "#52514e"
PRIMARY_INK = "#0b0b0b"
MARKER_SIZE = 6.5


@dataclass(frozen=True)
class BeforeAfterRow:
    label: str
    before: float
    after: float


def level_at(levels, cost_step):
    for level in levels:
        if level["cost_step"] == cost_step:
            return level
    raise KeyError(cost_step)


def concordance_rows(registered, cost_step):
    rows = []
    for rule_key, rule_label in RULES:
        level = level_at(registered["cost_levels"][rule_key], cost_step)
        rows.append(
            BeforeAfterRow(
                rule_label, level["concordance_under_score_first"]["point"], level["concordance_under_rule"]["point"],
            ),
        )
    return rows


def gain_rows(registered, cost_step):
    rows = []
    for rule_key, rule_label in RULES:
        level = level_at(registered["cost_levels"][rule_key], cost_step)
        rows.append(BeforeAfterRow(rule_label, level["replay_gain"]["point"], level["adopted_gain"]["point"]))
    return rows


def style_axis(axis, row_count):
    axis.set_ylim(row_count - 0.45, -0.75)
    axis.tick_params(axis="x", labelsize=7, colors=SECONDARY_INK, length=2.5, width=0.6)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(AXIS_COLOR)
    axis.spines["bottom"].set_linewidth(0.6)


def draw_before_after(axis, rows, before_color, after_color, value_format):
    """One row per rule: a connector from the before value to the after value, both labelled."""
    for row_index, row in enumerate(rows):
        axis.annotate(
            "", xy=(row.after, row_index), xytext=(row.before, row_index),
            arrowprops={"arrowstyle": "-|>", "color": CONNECTOR_COLOR, "linewidth": 1.6, "shrinkA": 3.5, "shrinkB": 3.5},
            zorder=2,
        )
        axis.plot(
            [row.before], [row_index], marker="o", markersize=MARKER_SIZE, color=before_color, linestyle="none",
            markeredgecolor="white", markeredgewidth=1.0, zorder=3,
        )
        axis.plot(
            [row.after], [row_index], marker="s", markersize=MARKER_SIZE, color=after_color, linestyle="none",
            markeredgecolor="white", markeredgewidth=1.0, zorder=3,
        )
        leftmost_is_after = row.after < row.before
        for value, is_left in ((row.after, leftmost_is_after), (row.before, not leftmost_is_after)):
            axis.annotate(
                value_format.format(value).replace("-", "−"), xy=(value, row_index),
                xytext=(-6 if is_left else 6, 0),
                textcoords="offset points", ha="right" if is_left else "left", va="center", fontsize=6.8,
                color=PRIMARY_INK,
            )


def plot_prediction_quality(summary, output):
    registered = summary["registered"]
    cost_step = registered["R1"]["cost_step"]
    concordances = concordance_rows(registered, cost_step)
    gains = gain_rows(registered, cost_step)

    figure, (concordance_axis, gain_axis) = plt.subplots(1, 2, figsize=(7.16, 2.05), sharey=True)

    draw_before_after(concordance_axis, concordances, BEFORE_COLOR, AFTER_COLOR, "{:.3f}")
    style_axis(concordance_axis, len(concordances))
    concordance_axis.set_xlim(0.50, 1.0)
    concordance_axis.set_yticks(range(len(concordances)))
    concordance_axis.set_yticklabels([row.label for row in concordances], fontsize=7.4, color=PRIMARY_INK)
    concordance_axis.set_title("Predictor's pairwise concordance", fontsize=8.2, color=PRIMARY_INK, loc="left", pad=16)
    concordance_axis.set_xlabel("Concordance with exploitation probabilities", fontsize=7.4, color=SECONDARY_INK)
    concordance_handles = [
        plt.Line2D([], [], marker="o", markersize=MARKER_SIZE, color=BEFORE_COLOR, linestyle="none"),
        plt.Line2D([], [], marker="s", markersize=MARKER_SIZE, color=AFTER_COLOR, linestyle="none"),
    ]
    concordance_axis.legend(
        concordance_handles, ["Response to score-first", "Response to the rule itself"],
        loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=6.8, handletextpad=0.2,
        columnspacing=1.0, borderaxespad=0.1,
    )

    gain_axis.axvline(0.0, color=AXIS_COLOR, linewidth=0.8, zorder=1)
    draw_before_after(gain_axis, gains, REPLAY_COLOR, POLICY_SPECIFIC_COLOR, "{:+.1f}")
    style_axis(gain_axis, len(gains))
    gain_axis.set_xlim(-135, 245)
    gain_axis.set_title("Rule's gain over score-first", fontsize=8.2, color=PRIMARY_INK, loc="left", pad=16)
    gain_axis.set_xlabel("Loss points (positive: the rule has lower loss)", fontsize=7.4, color=SECONDARY_INK)
    gain_handles = [
        plt.Line2D([], [], marker="o", markersize=MARKER_SIZE, color=REPLAY_COLOR, linestyle="none"),
        plt.Line2D([], [], marker="s", markersize=MARKER_SIZE, color=POLICY_SPECIFIC_COLOR, linestyle="none"),
    ]
    gain_axis.legend(
        gain_handles, ["Fixed-response replay", "Policy-specific evaluation"],
        loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=6.8, handletextpad=0.2,
        columnspacing=1.0, borderaxespad=0.1,
    )

    figure.subplots_adjust(left=0.20, right=0.985, bottom=0.21, top=0.76, wspace=0.08)
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Draw predictor concordance and rule gain for the probability-ranked rules.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="exploit_prediction_summary.json input")
    parser.add_argument("--output", type=Path, required=True, help="path for the output PNG")
    arguments = parser.parse_args()

    plot_prediction_quality(json.loads(arguments.summary.read_text()), arguments.output)
    print(arguments.output)


if __name__ == "__main__":
    main()
