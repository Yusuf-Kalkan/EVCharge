"""Generate a summary figure from the reproducible CSVs."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig")))

def main():
    fig,axes = plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    labels = {
        "neutral_weekday": "Hafta içi",
        "summer_weekend": "Yaz hafta sonu",
        "holiday_departure": "Bayram çıkışı",
        "holiday_return": "Bayram dönüşü",
    }
    colors = ["#6374A6","#157C75","#AB622E","#923C62"]
    demand = defaultdict(lambda:defaultdict(float))
    for row in read(ROOT/"demand/results/hourly_demand.csv"):
        demand[row["scenario"]][int(row["hour"])] += float(row["arrivals_per_hour"])
    for (key,label),color in zip(labels.items(),colors):
        axes[0].plot(range(24),[demand[key][h] for h in range(24)],label=label,color=color,linewidth=2)
    axes[0].set(title="Saatlik şarj talebi senaryoları",xlabel="Yerel saat",ylabel="Varsayılan geliş / saat",
                xticks=[0,6,12,18,23],ylim=(0,78))
    axes[0].legend(frameon=False)
    rows = read(ROOT/"joint/results/investment_summary.csv")
    for j,(policy,label,color) in enumerate((("archived_best","Önceki en iyi","#A4B4C6"),
                                            ("robust_search","Yeniden seçilen","#157C75"))):
        values = [100*float(row["planning_score"]) for row in rows if row["portfolio"]==policy]
        axes[1].bar([i+(j-.5)*.32 for i in range(3)],values,width=.32,label=label,color=color)
    axes[1].set(title="Bütçeye göre dayanıklılık puanı",xlabel="Ek yatırım bütçesi (endeks)",
                ylabel="Birleşik puan / 100",xticks=[0,1,2],xticklabels=[75,100,140],ylim=(0,60))
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"joint/results/senaryo_ozeti.png",dpi=175)
    plt.close(fig)

if __name__=="__main__":
    main()
