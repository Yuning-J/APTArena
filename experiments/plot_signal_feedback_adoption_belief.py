"""Draw the loss gap along the attacker's believed adoption share and the split of each rule's loss change.

Both panels are read from the archived summary. Left: evidence-first minus score-first loss
against the believed share at the three registered costs, with pointwise 95% intervals. Right:
at the registered intermediate cost, how each rule's loss changes from believed share 0 to
believed share 1, split into the three margins and their total.

Run from the repository root:

    python -m experiments.plot_signal_feedback_adoption_belief --output /tmp/adoption_belief.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_SUMMARY = Path(__file__).resolve().parents[1] / "docs/signal_feedback/results/adoption_belief_summary.json"
INTERMEDIATE_COST_STEP = -3
HIGHLIGHT_COLOR = "#6250d6"
CONTEXT_COLOR = "#898781"
EVIDENCE_FIRST_COLOR = "#CF795B"
SCORE_FIRST_COLOR = "#528DBC"
AXIS_COLOR = "#898781"
GRID_COLOR = "#e5e4e0"
SECONDARY_INK = "#52514e"
PRIMARY_INK = "#0b0b0b"
MARGIN_ROWS = (
    ("count", "Number developed"),
    ("composition", "Which are developed"),
    ("conditional_loss", "Loss per development"),
    ("total", "Total change"),
)
RULE_BARS = (("evidence_first", "Evidence-first", EVIDENCE_FIRST_COLOR), ("score_first", "Score-first", SCORE_FIRST_COLOR))
BAR_HEIGHT = 0.34


def style_axis(axis):
    axis.tick_params(axis="both", labelsize=7, colors=SECONDARY_INK, length=2.5, width=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS_COLOR)
        axis.spines[side].set_linewidth(0.6)


def draw_curves(axis, cost_levels):
    axis.axhline(0.0, color=AXIS_COLOR, linewidth=0.8, zorder=1)
    for level in cost_levels:
        shares = np.array([record["believed_share"] for record in level["curve"]])
        points = np.array([record["point"] for record in level["curve"]])
        lower = np.array([record["lower"] for record in level["curve"]])
        upper = np.array([record["upper"] for record in level["curve"]])
        is_highlighted = level["cost_step"] == INTERMEDIATE_COST_STEP
        color = HIGHLIGHT_COLOR if is_highlighted else CONTEXT_COLOR
        axis.fill_between(shares, lower, upper, color=color, alpha=0.14, linewidth=0)
        axis.plot(shares, points, color=color, linewidth=1.8 if is_highlighted else 1.2, solid_capstyle="round")
        axis.annotate(
            f"$\\kappa$ = {2 ** (level['cost_step'] / 4):.3g}", xy=(1.0, upper[-1]), xytext=(-3, 2),
            textcoords="offset points", ha="right", va="bottom", fontsize=6.8, color=PRIMARY_INK,
        )
        for sign_change in level["sign_changes"]["believed_shares_at_sign_changes"]:
            axis.plot([sign_change], [0.0], marker="o", markersize=5.5, color=color, markeredgecolor="white",
                      markeredgewidth=1.0, zorder=4)
            axis.annotate(
                f"ranking changes at {sign_change:.2f}", xy=(sign_change, 0.0), xytext=(6, -11),
                textcoords="offset points", ha="left", va="top", fontsize=6.8, color=PRIMARY_INK,
            )

    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(-100.0, 108.0)
    axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    for share, endpoint_name, alignment in ((0.0, "replay", "left"), (1.0, "policy-specific", "right")):
        axis.annotate(
            endpoint_name, xy=(share, 0.0), xycoords=("data", "axes fraction"), xytext=(0, -15),
            textcoords="offset points", ha=alignment, va="top", fontsize=6.8, color=SECONDARY_INK,
        )
    axis.set_xlabel("Adoption share the attacker believes", fontsize=7.4, color=SECONDARY_INK, labelpad=13)
    axis.set_ylabel("Evidence-first minus score-first loss\n(loss points)", fontsize=7.4, color=SECONDARY_INK)
    axis.set_title("Loss gap along the believed adoption share", fontsize=8.2, color=PRIMARY_INK, loc="left", pad=16)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.6, zorder=0)
    style_axis(axis)


def draw_margins(axis, level):
    rules = level["margins"]["rules"]
    row_positions = np.arange(len(MARGIN_ROWS))
    axis.axvline(0.0, color=AXIS_COLOR, linewidth=0.8, zorder=1)
    for bar_index, (rule_key, rule_label, color) in enumerate(RULE_BARS):
        offsets = row_positions + (bar_index - 0.5) * (BAR_HEIGHT + 0.04)
        values = np.array([rules[rule_key][margin_key]["point"] for margin_key, _ in MARGIN_ROWS])
        axis.barh(offsets, values, height=BAR_HEIGHT, color=color, label=rule_label, zorder=2)
        for offset, value in zip(offsets, values):
            is_negative = value < 0
            axis.annotate(
                f"{value:+.1f}".replace("-", "−"), xy=(value, offset), xytext=(-3 if is_negative else 3, 0),
                textcoords="offset points", ha="right" if is_negative else "left", va="center", fontsize=6.6,
                color=PRIMARY_INK,
            )

    axis.set_yticks(row_positions)
    axis.set_yticklabels([row_label for _, row_label in MARGIN_ROWS], fontsize=7.2, color=PRIMARY_INK)
    axis.set_ylim(len(MARGIN_ROWS) - 0.45, -0.6)
    axis.set_xlim(-128, 122)
    axis.set_xlabel("Change in the rule's loss (loss points)", fontsize=7.4, color=SECONDARY_INK)
    axis.set_title(
        f"Change in each rule's loss, $\\kappa$ = {2 ** (level['cost_step'] / 4):.3g}", fontsize=8.2, color=PRIMARY_INK,
        loc="left", pad=16,
    )
    axis.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=6.8, handlelength=1.2,
        columnspacing=1.2, borderaxespad=0.1,
    )
    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.6, zorder=0)
    style_axis(axis)
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)


def intermediate_level(cost_levels):
    for level in cost_levels:
        if level["cost_step"] == INTERMEDIATE_COST_STEP:
            return level
    raise KeyError(INTERMEDIATE_COST_STEP)


def plot_adoption_belief(summary, output):
    figure, (curve_axis, margin_axis) = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw={"width_ratios": (1.0, 1.0)})
    draw_curves(curve_axis, summary["cost_levels"])
    draw_margins(margin_axis, intermediate_level(summary["cost_levels"]))
    figure.subplots_adjust(left=0.105, right=0.985, bottom=0.2, top=0.85, wspace=0.6)
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Draw the loss gap along the believed adoption share and the margin split.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="adoption_belief_summary.json input")
    parser.add_argument("--output", type=Path, required=True, help="path for the output PNG")
    arguments = parser.parse_args()

    plot_adoption_belief(json.loads(arguments.summary.read_text()), arguments.output)
    print(arguments.output)


if __name__ == "__main__":
    main()
