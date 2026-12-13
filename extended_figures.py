"""Generate the plan comparison figure and extended manuscript tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evcover.plan_plot import plot_retention

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXT = RESULTS / "extended"
INK, GRAY = "#112538", "#4d6172"


def read(name):
    with (EXT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def render():
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY})
    fig, ax = plt.subplots(figsize=(5.35, 3.2), layout="constrained")
    plot_retention(ax)
    fig.savefig(RESULTS / "scenario_transfer.pdf")
    plt.close(fig)


def table(path, rows):
    path.write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows) + r"\bottomrule" + "\n", encoding="utf-8")


def tex_tables():
    plan_labels = {"nominal_3": "3 km plan", "nominal_5": "5 km plan", "nominal_8": "8 km plan",
                   "robust": "Max--min plan", "exchange": "One-exchange heuristic",
                   "single_upgrade_loss": "One-loss MILP at 5 km"}
    data = read("cross_evaluation")
    table(ROOT / "paper_cross.tex", [
        [label, *[f"{float(r['fraction_of_optimum']):.1%}".replace("%", r"\%")
                  for r in sorted((x for x in data if x["budget"] == "5" and x["plan"] == plan),
                                  key=lambda x: int(x["radius_km"]))]]
        for plan, label in plan_labels.items()
    ])
    table(ROOT / "paper_robust.tex", [
        [r["budget"], *[f"{100*float(r[val]):.2f}" for val in ("nominal_5km_worst", "robust_worst", "exchange_worst")]]
        for r in read("robust")
    ])
    labels = {"Kaş": r"Ka\c{s}"}
    table(ROOT / "paper_robust_sites.tex", [
        [r["station_id"], labels.get(r["district"], r["district"]), f"{float(r['latitude']):.4f}",
         f"{float(r['longitude']):.4f}", f"{float(r['power_kw']):.0f}"]
        for r in read("plans") if r["budget"] == "5" and r["plan"] == "robust"
    ])
    table(ROOT / "paper_outage.tex", [
        [plan_labels[r["plan"]], f"{float(r['intact_gain']):,.0f}", f"{float(r['worst_gain']):,.0f}"]
        for r in read("single_upgrade_outage") if r["radius_km"] == "5"
        and r["plan"] in {"nominal_5", "robust", "single_upgrade_loss"}
    ])
    table(ROOT / "paper_power.tex", [
        [r["power_kw"], r["existing"], r["candidates"], f"{float(r['baseline_pct']):.2f}",
         f"{float(r['nominal_gain']):,.0f}"]
        for r in read("sensitivity") if float(r["setback_km"]) == .25
    ])


if __name__ == "__main__":
    tex_tables()
    render()
