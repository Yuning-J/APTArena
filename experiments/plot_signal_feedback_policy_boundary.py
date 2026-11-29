"""Recreate the v6.1 policy-boundary figure from its archived summary JSON.

Run from the repository root:

    python -m experiments.plot_signal_feedback_policy_boundary --output /tmp/policy_boundary_comparison.png

Use --summary to supply an explicit path to the summary JSON.
Use --manuscript-label for the relative-cost notation in the manuscript.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


DEFAULT_SUMMARY = (
    Path(__file__).resolve().parents[1] / "docs/signal_feedback/results/policy_boundary_summary.json"
)
MAIN_SETTING = (1.0, "4", 1)
CAPACITY_ROWS = (("inf", "Unbounded capacity"), ("1", "One development per period"))
RESPONSE_COLUMNS = (
    ("own_response", "Each rule faces its own response"),
    ("common_response", "Both rules face the status-quo response"),
)
COST_STEPS_PER_DOUBLING = 4
ARCHIVED_COST_LABEL = r"Development cost / $F_0$"
MANUSCRIPT_COST_LABEL = r"Relative development cost $\kappa = F/F_0$ (log scale)"


def plot_comparison(summary, output, cost_label=ARCHIVED_COST_LABEL):
    """Plot the registered main setting for both capacities and both response conditions."""
    qualities = sorted(float(key) for key in summary["score_noise_scales"])
    costs = summary["cost_steps"]
    cell_map = {
        (entry["capacity"], entry["score_quality"], entry["cost_step"]): entry
        for entry in summary["cells"]
        if (entry["adoption_share"], entry["rationality"], entry["listing_delay"]) == MAIN_SETTING
    }
    reversal_map = {
        (entry["capacity"], entry["score_quality"]): entry
        for entry in summary["reversals"]
        if (entry["adoption_share"], entry["rationality"], entry["listing_delay"]) == MAIN_SETTING
    }
    color_evidence = "#CF795B"
    color_score = "#528DBC"
    color_zero = "#E5E4E0"
    cmap = ListedColormap([color_evidence, color_zero, color_score])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)
    extent = (
        (costs[0] - 0.5) / COST_STEPS_PER_DOUBLING,
        (costs[-1] + 0.5) / COST_STEPS_PER_DOUBLING,
        -0.5,
        len(qualities) - 0.5,
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    for row, (capacity, cap_label) in enumerate(CAPACITY_ROWS):
        for col, (key, title) in enumerate(RESPONSE_COLUMNS):
            ax = axes[row, col]
            differences = np.array([
                [cell_map[capacity, quality, cost][f"{key}_difference"]["point"] for cost in costs]
                for quality in qualities
            ])
            ax.imshow(np.sign(differences), cmap=cmap, norm=norm, origin="lower", aspect="auto", extent=extent)
            for quality_index, quality in enumerate(qualities):
                for crossing in reversal_map[capacity, quality][key]["reversals"]:
                    ax.scatter(
                        crossing["log2_cost_ratio"], quality_index, marker="o", s=32, linewidth=1.4,
                        zorder=4, edgecolors="#202026", facecolors="white",
                    )
            ax.set_title(title if row == 0 else "", fontsize=11, pad=8)
            if col == 0:
                ax.set_ylabel(f"{cap_label}\nScore quality", fontsize=10)
            ax.set_yticks(range(len(qualities)), [f"{q:.2f}" for q in qualities])
            ax.axvline(0, color="#FFFFFF", alpha=0.6, linewidth=0.9, zorder=3)
            ax.tick_params(labelsize=9, length=0)
            for spine in ax.spines.values():
                spine.set_color("#C6C6C0")
            if row == 1:
                ax.set_xticks(range(-3, 3), ["0.125", "0.25", "0.5", "1", "2", "4"])
                ax.set_xlabel(cost_label, fontsize=10)
    fig.suptitle("Rule ranking across score quality and development cost", fontsize=15, x=0.5, y=0.97)
    legend_handles = [
        Patch(facecolor=color_evidence, label="Evidence-first lower loss"),
        Patch(facecolor=color_score, label="Score-first lower loss"),
        Patch(facecolor=color_zero, label="Equal point estimate"),
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#202026",
            label="Interpolated positive-to-negative reversal",
        ),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.042), ncol=4, frameon=False, fontsize=8,
    )
    fig.text(
        0.5, 0.022, r"Registered main setting: full adoption, $\beta=4$, listing delay of one period.",
        ha="center", fontsize=9, color="#50504F",
    )
    fig.subplots_adjust(left=0.095, right=0.99, top=0.88, bottom=0.17, wspace=0.07, hspace=0.16)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Recreate the v6.1 policy-boundary figure.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="policy_boundary_summary.json input")
    parser.add_argument("--output", type=Path, required=True, help="path for the output PNG")
    parser.add_argument("--manuscript-label", action="store_true", help="use the manuscript's relative-cost notation")
    args = parser.parse_args()
    cost_label = MANUSCRIPT_COST_LABEL if args.manuscript_label else ARCHIVED_COST_LABEL
    plot_comparison(json.loads(args.summary.read_text(encoding="utf-8")), args.output, cost_label)


if __name__ == "__main__":
    main()
