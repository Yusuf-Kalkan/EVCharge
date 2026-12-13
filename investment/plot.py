"""Render the reference decision and its endpoint and downside sensitivity."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from investment_screen import OUTPUT
from population import table


def main():
    rows = table(OUTPUT / "site_scenarios.csv")
    decisions = table(OUTPUT / "decisions.csv")
    reference = [r for r in decisions if r["budget_tl"] == "9000000" and r["scope"] == "all"]
    financial, service = reference
    sensitivity = {
        (r["scenario"], r["site_id"], r["added_ports"]): float(r["npv_tl"]) / 1e6 for r in rows
    }
    scenario_names = ("reference", "exclude_route_endpoints", "downside")
    scenario_labels = ("Referans", "Uç noktalar hariç", "Olumsuz talep ve maliyet")
    colors = ("#086d65", "#b85b32")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    fig.suptitle("Antalya EVCharge | 9 milyon TL yatırım bütçesi", x=.045, ha="left", weight="bold")
    positions = (0, 1)
    site_labels = tuple(
        r["name"].removeprefix("GIOev - ").removeprefix("BioGreen: ").removesuffix(" - 22 kW AC")
        + f"\n{r['added_ports']} DC"
        for r in (financial, service)
    )
    local = [float(r["increment_local_day"]) for r in (financial, service)]
    transit = [float(r["increment_transit_day"]) for r in (financial, service)]
    axes[0].barh(positions, local, color="#086d65", label="Yerel")
    axes[0].barh(positions, transit, left=local, color="#88b8b2", label="Transit")
    axes[0].set_yticks(positions, site_labels)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", frameon=False)
    axes[0].set_xlabel("Tahmini ek seans / gün")
    axes[1].axvline(0, color="#4a5155", linewidth=.9)
    for j, (row, label, color) in enumerate(zip((financial, service), site_labels, colors)):
        values = [sensitivity[case, row["site_id"], row["added_ports"]] for case in scenario_names]
        axes[1].barh([i + j * .31 for i in range(3)], values, height=.31, color=color, label=label.replace("\n", " / "))
    axes[1].set_yticks([.155, 1.155, 2.155], scenario_labels)
    axes[1].invert_yaxis()
    axes[1].legend(loc="lower left", frameon=False, bbox_to_anchor=(0, 1), fontsize=8, ncols=2)
    axes[1].set_xlabel("10 yıllık artımlı net bugünkü değer (milyon TL)")
    for ax in axes:
        ax.grid(axis="x", color="#e3e7e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        ax.tick_params(axis="y", length=0)
    fig.savefig(OUTPUT / "antalya_yatirim_karsilastirma.png", dpi=190)


if __name__ == "__main__":
    main()
