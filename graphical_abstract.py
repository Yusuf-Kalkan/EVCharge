"""Render the canonical graphical abstract and the separate portfolio risk exhibit."""
import csv
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INVESTMENT = ROOT / "investment/results"
PALETTE = ("#0c6961", "#5a6f92", "#b05d43")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e9e8")


def main():
    portfolio = {r["scenario"]: r for r in read(INVESTMENT / "portfolio_decisions.csv")
                 if r["budget_tl"] == "9000000"}
    cross = {(r["plan"], int(r["radius_km"])): float(r["fraction_of_optimum"])
             for r in read(ROOT / "results/extended/cross_evaluation.csv") if r["budget"] == "5"}
    retention = [min(cross[key, radius] for radius in range(3, 9)) * 100
                 for key in ("nominal_5", "robust")]
    fig, (access, finance) = plt.subplots(1, 2, figsize=(11.4, 4.7), layout="constrained")
    fig.get_layout_engine().set(h_pad=.12)
    fig.suptitle("EV charging investment in Antalya", x=.035, ha="left", fontsize=20, weight="bold")
    access.barh([1, 0], retention, color=[PALETTE[1], PALETTE[0]], height=.5)
    access.set_yticks([1, 0], ["5 km plan", "Max–min plan"])
    access.set_xlim(0, 100)
    access.set_xlabel("Worst share of optimal gain across six radii (%)")
    access.set_title("Residential access · WorldPop", loc="left", weight="bold")
    for i, value in zip([1, 0], retention):
        access.text(value+2, i, f"{value:.1f}%", va="center")
    audited = {r["scenario"]: r for r in read(INVESTMENT / "utilization_portfolios.csv")
               if r["budget_tl"] == "9000000"}
    keys = ("cautious_existing_reference_national", "cautious_existing_reference_uk_hpc",
            "cautious_existing_reference_stress25", "cautious_existing_reference_stress30",
            "registry_upper_exclude_route_endpoints_stress30")
    labels = ("National DC · 8.7%", "UK 150 kW+ · 12.8%", "25% stress",
              "30% · cautious", "30% · upper, endpoints out")
    values = [int(audited[key]["npv_tl"]) / 1e6 for key in keys]
    positions = list(range(4, -1, -1))
    finance.barh(positions, values, color=PALETTE[0], height=.50)
    finance.axvline(0, color="#141c23", linewidth=.8)
    finance.set_yticks(positions, labels)
    finance.set_xlim(0, 1.35)
    finance.set_title("Investment with utilization limits", loc="left", weight="bold")
    finance.set_xlabel("Best 10-year NPV (million TL) · 9m TL budget")
    for i, value in zip(positions, values):
        finance.text(value + .04, i, f"+{value:.2f}" if value else "Defer", va="center")
    for ax in (access, finance):
        style(ax)
    fig.supxlabel("29 routes · 58 directions   |   Utilization limits are stress inputs · 4 TL/kWh net contribution",
                  fontsize=10)
    for extension in ("pdf", "png"):
        fname = f"graphical_abstract.{extension}"
        fig.savefig(ROOT / fname, dpi=190)
        copyfile(ROOT / fname, ROOT / "results" / fname)
    plt.close(fig)

    risk = read(INVESTMENT / "portfolio_tornado.csv")
    risk.sort(key=lambda r: abs(int(r["npv_high_tl"]) - int(r["npv_low_tl"])))
    fig, ax = plt.subplots(figsize=(8.8, 4.7), layout="constrained")
    benchmark = int(portfolio["reference"]["npv_tl"]) / 1e6
    names = dict(margin="Net contribution / kWh", capex_scale="Capital cost", fixed_scale="Fixed cost",
                 local_daily_sessions="Local demand pool", transit_multiplier="Transit demand",
                 minutes_per_session="Session duration", availability="Availability")
    for index, row in enumerate(risk):
        for key, color in zip(("npv_low_tl", "npv_high_tl"), (PALETTE[2], PALETTE[0])):
            delta = int(row[key]) / 1e6 - benchmark
            ax.barh(index, delta, left=benchmark, color=color, height=.62,
                    label=key.replace("npv_", "").replace("_tl", " input") if index == 0 else None)
    ax.set_yticks(range(len(risk)), [names[r["parameter"]] for r in risk])
    ax.axvline(benchmark, color="#141c23", linestyle="--", linewidth=1, label="Reference NPV")
    ax.axvline(0, color="#141c23", linewidth=.8)
    ax.set_title("Sensitivity of the uncapped two-site portfolio", loc="left", weight="bold")
    ax.set_xlabel("10-year incremental NPV (million TL)")
    ax.legend(loc="lower right", frameon=False)
    style(ax)
    fig.savefig(INVESTMENT / "antalya_yatirim_karsilastirma.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
