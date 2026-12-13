"""Draw the retained-gain comparison for both delivery figures."""
import csv
from pathlib import Path

from matplotlib.ticker import PercentFormatter

PLAN_STYLES = {
    "nominal_5": ("5 km plan", "#245e9c", "--", "o"),
    "mean_3": ("Mean-optimal plan", "#555061", ":", "s"),
    "robust_3": ("Max–min plan", "#06796e", "-", "D"),
}
COMPARISON = Path(__file__).resolve().parents[1] / "results/extended/plan_comparison.csv"
RADII = range(3, 9)


def plot_retention(ax):
    with COMPARISON.open(encoding="utf-8", newline="") as file:
        plans = {row["plan"]: row for row in csv.DictReader(file)}
    for radius in (4, 6, 7):
        ax.axvspan(radius - .15, radius + .15, color="#e9f1f6", zorder=0)
    for key, (label, color, line, marker) in PLAN_STYLES.items():
        ax.plot(RADII, [float(plans[key][f"km{r}"]) for r in RADII],
                label=label, color=color, linestyle=line, marker=marker,
                lw=1.9, ms=4, markeredgecolor="white", markeredgewidth=.45)
    ax.set(xticks=list(RADII), xlim=(2.87, 8.13), ylim=(.70, 1.035),
           xlabel="Service radius (km)", ylabel="Share of radius-specific best gain")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#d7e3e9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", frameon=False, fontsize=8.5, ncol=3,
              handlelength=2, columnspacing=1.1)
