"""Rebuild corridor evidence rows for the article from the frozen delivery data."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    data = read("external/results/portfolio_replay.csv")
    plans = ("archived_best", "robust_search", "berrak_swap")
    cases = (
        ("epdk_baseline", "EPDK (36.1 min)"),
        ("derebogazi_holiday", "D685 holiday demand"),
        ("joint_matching_energy_mean", "D685 + 44.8 min"),
        ("joint_tail_60_min", "D685 + 60 min"),
    )
    selected = {}
    for row in data:
        if (row["day"], row["hour"], row["shock"], row["capacity_case"]) == (
                "holiday_departure", "9", "compound_heat_area_road", "cautious_existing"):
            key = row["study"],row["portfolio"]
            if key in selected:
                raise ValueError(f"Duplicate replay key: {key}")
            selected[key] = float(row["joint_pct"])
    lines = []
    for code,label in cases:
        values = [selected[code,plan] for plan in plans]
        lines.append(" & ".join([label,*[f"{v:.2f}" for v in values]]) + r" \\")
    assert selected["epdk_baseline","robust_search"] > selected["epdk_baseline","archived_best"]
    assert selected["joint_tail_60_min","robust_search"] < selected["joint_tail_60_min","archived_best"]
    (ROOT/"paper_corridor_rows.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")

    rows = read("corridor/site_examples/alternative_route_results.csv")
    directions = read("corridor/site_examples/directional_detours.csv")
    site_lines = []
    for option,id_,scenario in (("Site E (fuel station)","-1","municipal_new_elmas"),
                                ("Site T (roadside host)","-2","municipal_new_toros")):
        pair = [r for r in rows if (r["route_id"],r["threshold_kw"],r["offset_limit_m"],r["scenario"]) ==
                ("konya_akseki","150","2000",scenario)]
        access = [float(r["route_difference_sec"])/60 for r in directions
                  if (r["route_id"],r["station_id"])==("konya_akseki",id_)]
        assert {r["direction"] for r in pair}=={"forward","reverse"} and len(access)==2
        max_gap,max_loss = [max(float(r[k]) for r in pair) for k in ("max_normal_gap_km","max_outage_gap_km")]
        start, end = f"{min(access):.1f}", f"{max(access):.1f}"
        detour = start if start == end else f"{start}--{end}"
        site_lines.append(f"{option} & {max_gap:.1f} & {max_loss:.1f} & {detour} " + chr(92)*2)
    (ROOT/"paper_new_site_rows.tex").write_text("\n".join(site_lines)+"\n",encoding="utf-8")

if __name__ == "__main__":
    main()
