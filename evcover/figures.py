"""Make the comparative site map, frontier, and single-message graphical abstract."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from extended import load_demand
from run import ROOT, prep, station_data

from .plan_plot import PLAN_STYLES, plot_retention

OUT = ROOT/"results/extended"
INK = "#193448"
TEAL = "#06796e"
ORANGE = "#ba6220"
MUTED = "#5a6974"
BG = "#f7fafb"
PAPER_MAP = {"nominal_3": ("3 km plan", "#75538e"),
             "nominal_5": PLAN_STYLES["nominal_5"][:2],
             "nominal_8": ("8 km plan", ORANGE),
             "robust_3": PLAN_STYLES["robust_3"][:2]}
GRAPHIC_MAP = {plan: style[:2] for plan, style in PLAN_STYLES.items()}


def read(name):
    with (OUT/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def map_grid(fig, spec, locations, xy, hubs, plans, columns):
    for i, (plan, (title, color)) in enumerate(plans.items()):
        ax = fig.add_subplot(spec[i//columns, i%columns])
        ax.set_facecolor(BG)
        ax.scatter(xy[:, 1], xy[:, 0], s=.55, color="#d5e2e8", lw=0, rasterized=True)
        ax.scatter([p["longitude"] for p in hubs], [p["latitude"] for p in hubs],
                   color="#6f8897", s=6, alpha=.78, lw=0)
        sites = locations[plan]
        ax.scatter([float(p["longitude"]) for p in sites], [float(p["latitude"]) for p in sites],
                   color=color, marker="*", s=112, edgecolor="white", linewidth=.65, zorder=5)
        ax.set(xlim=(29.22, 32.65), ylim=(36.02, 37.54))
        ax.set_aspect(1.25)
        ax.set_title(title, fontsize=10, color=color, loc="left", weight="bold", pad=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#d9e5ea")


def render():
    plt.rcParams.update({"pdf.fonttype": 42, "font.family":"DejaVu Sans", "text.color":INK,
                         "axes.labelcolor":INK, "xtick.color":MUTED, "ytick.color":MUTED})
    locations = defaultdict(list)
    for record in read("mapped_sites.csv"):
        locations[record["plan"]].append(record)
    xy, _, _ = load_demand()
    hubs, _ = prep(station_data()[0])
    comparison = {r["plan"]:r for r in read("plan_comparison.csv")}
    points = {(float(row["worst"]),float(row["mean"])) for row in read("pareto_samples.csv")}
    points = sorted(points)
    fig, ax = plt.subplots(figsize=(4.7,3.1), layout="constrained")
    worst, mean = zip(*points)
    ax.plot(worst, mean, color=TEAL, marker="o", linestyle=":", linewidth=1.8)
    ax.annotate("Mean-optimal", (worst[0], mean[0]), xytext=(4,-12), textcoords="offset points")
    ax.annotate("Max–min", (worst[-1], mean[-1]), xytext=(-7,9), textcoords="offset points", ha="right")
    ax.set(xlabel="Worst retained gain", ylabel="Mean retained gain")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color="#e1e8eb")
    fig.savefig(OUT/"pareto.pdf")
    plt.close(fig)

    fig = plt.figure(figsize=(7.2,4.05), layout="constrained", facecolor="white")
    map_grid(fig, fig.add_gridspec(2,2), locations, xy, hubs, PAPER_MAP, 2)
    fig.savefig(OUT/"selected_sites_map.pdf", dpi=220)
    plt.close(fig)

    fig = plt.figure(figsize=(12.8,6.95), facecolor=BG)
    fig.text(.055,.91,"Which five EV sites should Antalya upgrade?",fontsize=26,weight="bold")
    fig.text(.055,.861,"Five sites selected per plan  |  Stars: upgrades   Dots: existing 150 kW+ sites",
             fontsize=12,color=MUTED)
    gs = fig.add_gridspec(1,3,left=.055,right=.945,bottom=.557,top=.817,wspace=.105)
    map_grid(fig,gs,locations,xy,hubs,GRAPHIC_MAP,3)
    ax = fig.add_axes([.112,.207,.80,.304], facecolor=BG)
    plot_retention(ax)
    maximum, average, nominal = (comparison[key] for key in ("robust_3", "mean_3", "nominal_5"))
    worst_diff = 100 * (float(maximum["min_all"]) - float(average["min_all"]))
    mean_diff = 100 * (float(average["mean_all"]) - float(maximum["mean_all"]))
    fig.text(.055,.095,
             f"Worst case: {float(maximum['min_all']):.1%} max–min, "
             f"{float(average['min_all']):.1%} mean-optimal, {float(nominal['min_all']):.1%} 5 km plan.",
             color=TEAL,fontsize=14,weight="bold")
    fig.text(.055,.057,
             f"Vs. mean-optimal: max–min gains {worst_diff:.2f} points in the worst case "
             f"and gives up {mean_diff:.2f} points on average across six radii.",
             color=MUTED,fontsize=11)
    fig.text(.055,.023,"EVCharge / VeriApi.Pro station inventory  |  WorldPop population estimates",
             color=MUTED,fontsize=9.2)
    for fmt in ("png","pdf"):
        fig.savefig(ROOT/"results"/f"graphical_abstract.{fmt}",dpi=220,facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    render()
