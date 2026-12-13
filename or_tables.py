"""Generate journal figures and manuscript values from the archived OR replay."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CORRIDOR = ROOT / "corridor/joint/results"
FINANCE = ROOT / "investment/results"


def read(directory, name):
    with (directory / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def latex_file(name, lines):
    (ROOT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    summary = {(int(r["budget_index"]), r["portfolio"]): r for r in read(CORRIDOR, "milp_summary")}
    cases = {(int(r["budget_index"]), r["portfolio"], int(r["case"])): float(r["share"])
             for r in read(CORRIDOR, "milp_cases")}
    budgets = (75, 100, 140)
    labels = ("archived_best", "robust_search", "shortlist", "expanded")
    names = ("Archive", "Heuristic", "MILP (61)", "MILP (expanded)")
    colors = ("#767676", "#B05D36", "#007987", "#173658")
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.42, 1.67), layout="constrained")
    tied = all(np.isclose(float(summary[b, "shortlist"]["score"]), float(summary[b, "expanded"]["score"]),
                          rtol=0, atol=1e-9) for b in budgets)
    for tag, name, color in zip(labels, names, colors):
        if tied and tag == "expanded":
            continue
        if tied and tag == "shortlist":
            name = "MILP (both pools)"
        y = [100 * float(summary[b, tag]["score"]) for b in budgets]
        left.plot(budgets, y, marker="o", ms=2.5, lw=1, label=name, color=color,
                  ls="--" if tag == "expanded" else "-",
                  markerfacecolor="none" if tag == "expanded" else color)
    left.set(xlabel="Budget index", ylabel="Planning score / 100", xticks=budgets)
    handles, legend_labels = left.get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, fontsize=5.6, loc="outside upper center",
               ncol=len(handles), handlelength=1.4, columnspacing=1)
    winner = max(("shortlist", "expanded"),
                 key=lambda p: (float(summary[100, p]["score"]), -float(summary[100, p]["spend"])))
    for offset, tag in ((-.17, "robust_search"), (.17, winner)):
        color = colors[labels.index(tag)]
        right.bar(np.arange(1, 7) + offset, [100 * cases[100, tag, i] for i in range(1, 7)],
                  width=.32, color=color)
    right.set(xlabel="Planning scenario", ylabel="Joint service (%)", ylim=(0, 105), xticks=range(1, 7))
    fig.savefig(ROOT / "results/corridor_milp.pdf")
    plt.close(fig)

    frontier = read(FINANCE, "utilization_margin_frontier")
    dynamic = read(FINANCE, "dynamic_utilization_years")
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.42, 1.67), layout="constrained")
    x = np.array([float(r["utilization_pct"]) for r in frontier])
    y = np.array([float(r["break_even_margin_tl_kwh"]) for r in frontier])
    left.plot(x, y, lw=1.25, color=colors[2])
    left.fill_between(x, y, 14, where=y <= 14, color=colors[2], alpha=.12)
    left.axhline(4, lw=.7, ls="--", color=colors[1])
    left.set(xlim=(7, 35), ylim=(2, 14), xlabel="Annual time use (%)", ylabel="Net TL/kWh")
    left.text(20, 10.5, "NPV > 0", color=colors[2], fontsize=6)
    for growth, color in zip(("10.0", "15.0", "20.0"), colors[1:]):
        curve = [r for r in dynamic if r["growth_pct"] == growth]
        right.plot([int(r["year"]) for r in curve], [float(r["utilization_pct"]) for r in curve],
                   lw=1.05, color=color, label=f'{float(growth):.0f}%')
    right.set(xlabel="Operating year", ylabel="Annual time use (%)", xticks=(1, 4, 7, 10))
    handles, legend_labels = right.get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, fontsize=5.6, loc="outside upper center",
               ncol=3, title="Annual growth", title_fontsize=5.6, handlelength=1.4)
    fig.savefig(ROOT / "results/finance_frontier.pdf")
    plt.close(fig)

    cross = read(FINANCE, "cross_pillar_footprints")
    cross_labels = {"local": "Residential", "corridor": "Corridor", "finance": "Financial"}
    latex_file("paper_cross_pillar_rows.tex", [
        f'{cross_labels[r["footprint"]]} & {r["sites"]} ({r["outside_antalya"]}) & {int(r["gain_5km_adnks"]):,} & '
        f'{float(r["corridor_score_pct"]):.1f} & {int(r["npv_12_8_tl"]) / 1e6:+.2f} & '
        f'{int(r["npv_30_tl"]) / 1e6:+.2f} ' + r"\\" for r in cross] + [r"\bottomrule"])

    former = {(r["study"], r["portfolio"]): float(r["joint_pct"]) for r in
              read(ROOT / "external/results", "portfolio_replay") if
              (r["day"], r["hour"], r["shock"], r["capacity_case"]) ==
              ("holiday_departure", "9", "compound_heat_area_road", "cautious_existing")}
    stress = read(CORRIDOR, "milp_stress_replay")
    stress_labels = ("36.1 min", "D685 + 36.1 min", "D685 + 44.8 min", "D685 + 60 min")
    latex_file("paper_milp_stress_rows.tex", [
        " & ".join([label, *[f'{former[r["study"], p]:.1f}' for p in
                             ("archived_best", "robust_search", "berrak_swap")], f'{float(r["joint_pct"]):.1f}']) + r" \\"
        for label, r in zip(stress_labels, stress)] + [r"\bottomrule"])

    runs = [r for r in read(CORRIDOR, "milp_driver_replay") if
            (r["day"], r["disruption"], r["strategy"]) ==
            ("holiday_departure", "compound_heat_area_road", "adaptive_reroute")]
    prior = [r for r in runs if r["portfolio"] == "heuristic"]
    runs = [r for r in runs if r["portfolio"] == "milp"]
    completion = 100 * sum(int(r["completed"]) for r in runs) / sum(int(r["drivers"]) for r in runs)
    total_stops = sum(int(r["charge_stops"]) for r in runs)
    wait = sum(float(r["mean_stop_wait_min"]) * int(r["charge_stops"]) for r in runs) / total_stops
    prior_wait = sum(float(r["mean_stop_wait_min"]) * int(r["charge_stops"]) for r in prior) / sum(
        int(r["charge_stops"]) for r in prior)
    floor = cases[100, "robust_search", 5]
    scope = {(r["footprint"], r["scope"], r["cap_pct"]): r for r in read(FINANCE, "cross_pillar_finance_scope")}
    audit = read(CORRIDOR, "nearby_sites_audit")
    pair = next((r for r in audit if (r["site_a"], r["site_b"]) == ("9776", "17908")), None)
    pool_note = ""
    if tied:
        pool_note = (
            "Both pools tie at all tested budgets. The observed shortlisting is effective on these instances. "
            f'At 100 and 140 the expanded incumbents spend {float(summary[100, "expanded"]["spend"]):.2f} '
            f'and {float(summary[140, "expanded"]["spend"]):.2f} index units versus '
            f'{float(summary[100, "shortlist"]["spend"]):.2f} and {float(summary[140, "shortlist"]["spend"]):.2f}.')
    pair_note = ""
    if pair:
        without_a = f'{float(pair["without_a"]):.2f}'
        without_b = f'{float(pair["without_b"]):.2f}'
        drop_result = (f"{without_a} in either case" if without_a == without_b
                       else f"{without_a} or {without_b}, respectively")
        pair_note = (
            f'Sites 9776 and 17908 are {float(pair["distance_m"]):.0f} m apart, above the 150 m spatial link '
            f'threshold. They belong to distinct modeled groups and have {pair["only_a_approaches"]} and '
            f'{pair["only_b_approaches"]} exclusive route approaches. Dropping either from the fixed plan '
            f'reduces the score to {drop_result}. '
            + ("The shortlist attains the same score without this pair. "
               if pair["alternative_contains_both"] == "False" and
               np.isclose(float(pair["original_score"]), float(pair["alternative_score"]), rtol=0, atol=1e-7) else "")
            + "Physical connection independence remains unverified.")
    macros = dict(
        ORShortScore=f'{100 * float(summary[100, "shortlist"]["score"]):.2f}',
        ORShortGap=f'{float(summary[100, "shortlist"]["gap_pct"]):.4f}',
        ORMILPScore=f'{100 * float(summary[100, winner]["score"]):.2f}',
        ORExpandedCount=summary[100, "expanded"]["pool_count"],
        ORExpandedGap=f'{float(summary[100, "expanded"]["gap_pct"]):.4f}',
        ORShortGaps=", ".join(f'{float(summary[b, "shortlist"]["gap_pct"]):.4f}\\%' for b in budgets),
        ORBroadGaps=", ".join(f'{float(summary[b, "expanded"]["gap_pct"]):.4f}\\%' for b in budgets),
        ORFloor=f"{100 * floor:.2f}", ORCautHeur=f'{100 * float(summary[100, "robust_search"]["cautious_score"]):.2f}',
        ORCautMILP=f'{100 * float(summary[100, winner]["cautious_score"]):.2f}',
        ORTrips=f"{completion:.1f}", ORWait=f"{wait:.1f}", ORHeuristicWait=f"{prior_wait:.1f}",
        ORPoolNote=pool_note, ORPairNote=pair_note,
        ORCorridorInsideNPV=f'{int(scope["corridor", "antalya_actions_only", "30.0"]["npv_tl"]) / 1e6:.2f}',
    )
    latex_file("paper_or_values.tex", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()])


if __name__ == "__main__":
    main()
