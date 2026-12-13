"""Build the budget analysis figure and the LaTeX insert from the experiment CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/depth"
INK, BLUE, TEAL, AMBER = "#132a3d", "#246594", "#008479", "#a9641d"


def load():
    with (OUT / "solutions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (OUT / "compression.csv").open(encoding="utf-8", newline="") as handle:
        compression = list(csv.DictReader(handle))
    return rows, compression


def figures(rows):
    site_count = [r for r in rows if r["radius_km"] == "5" and r["scenario"] == "site_count"]
    main = [r for r in rows if r["radius_km"] == "5" and r["scenario"] == "upgrade_effort"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.3, 3.05), layout="constrained")
    k = [int(row["budget"]) for row in site_count]
    covered = [float(row["optimum"])/1000 for row in site_count]
    left.bar(k, [v-p for p,v in zip([0, *covered], covered)], color=BLUE, width=.72)
    left.set(xlabel="Sites allowed at 5 km", ylabel="Marginal residents reached (thousands)",
             xticks=[1, 5, 10, 15, 20])
    left.set_title("Equal-cost budget", loc="left", weight="bold", fontsize=11)
    budget = [int(row["budget"]) for row in main]
    for key, label, color, marker in (
        ("best_simple_gap_pct", "Best heuristic shortfall", TEAL, "o"),
        ("lp_gap_pct", "LP upper-bound gap", AMBER, "s"),
    ):
        right.plot(budget, [max(0, float(row[key])) for row in main],
                   color=color, label=label, marker=marker, markersize=4)
    right.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    right.set(xlabel="Upgrade-effort budget at 5 km", ylabel="Gap relative to exact optimum",
              xticks=[4, 8, 12, 16, 20, 24], ylim=(-.10, 6.3))
    right.legend(frameon=False, loc="upper right", fontsize=8)
    right.set_title("Unequal upgrade effort", loc="left", weight="bold", fontsize=11)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e2e8", linewidth=.65)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"budget_depth.{ext}", dpi=210)
    plt.close(fig)


def tex(rows, compression):
    def key(row):
        return row["radius_km"], row["scenario"], row["budget"]

    by_case = {key(row): row for row in rows}
    scenarios = [("5", "upgrade_effort", "12"),("5","upgrade_effort","18"),
                 ("8","upgrade_effort","22"),("5","effort_step_20","20")]
    table = []
    for case in scenarios:
        r = by_case[case]
        delta = 20 if case[1]=="effort_step_20" else 30
        vals = ["/".join(map(str, (r["radius_km"], delta, r["budget"]))),
                *[f"{float(r[n])/1000:.2f}" for n in ("best_simple","optimum","lp_upper_bound")],
                f"{float(r['best_simple_gap_pct']):.2f}"]
        table.append(" & ".join(vals) + r" \\")
    (ROOT/"paper_depth_rows.tex").write_text("\n".join(table)+r"""
\bottomrule
""", encoding="utf-8")
    lines = []
    for r in compression:
        lines.append(" & ".join([r["radius_km"],r["reachable_cells"],r["distinct_neighborhoods"],
                                 r["links_before"],r["links_after"],
                                 f"{float(r['compression_pct']):.1f}"])+r" \\")
    (ROOT/"paper_compression_rows.tex").write_text("\n".join(lines)+r"""
\bottomrule
""", encoding="utf-8")


if __name__ == "__main__":
    rows, groups = load()
    figures(rows)
    tex(rows, groups)
