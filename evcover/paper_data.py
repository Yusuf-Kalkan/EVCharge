"""Generate manuscript tables and commands from preserved experiment outputs."""
import csv
from statistics import median

from extended_figures import table
from run import ROOT


def read(path):
    with (ROOT/"results"/path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def generate():
    labels = {"nominal_5": "5 km nominal", "mean_3": "Mean-optimal (3 radii)",
              "robust_3": "Max--min (3 radii)", "robust_6": "Max--min (6 radii)"}
    values = read("extended/plan_comparison.csv")
    columns = ("min_design", "mean_design", "min_all", "mean_all")
    table(ROOT/"paper_plan_compare.tex", [
        [labels[r["plan"]], *(f"{float(r[key])*100:.2f}" for key in columns)]
        for r in values if r["plan"] in labels
    ])
    validation = read("depth/highs_verification.csv")
    lp_diff = max(float(row["lp_abs_diff"]) for row in validation)
    ip_diff = max(float(row["milp_abs_diff"]) for row in validation)
    stats = {}
    stats["VerifiedCases"] = len(validation)
    stats["VerificationTolerance"] = "0.00001"
    if max(lp_diff, ip_diff) > 1e-5:
        raise RuntimeError("Cross-verification fails its reported tolerance.")
    routes = read("extended/road_audit.csv")
    valid = [r for r in routes if r["route_status"] == "ok"]
    near = [r for r in valid if float(r["straight_km"]) <= 5]
    if not valid or not near:
        raise RuntimeError("Missing qualifying route pairs in the audit archive.")
    stats.update(RoadAttempts=len(routes), RoadValid=len(valid), RoadNearN=len(near),
                 RoadNearUnder=sum(float(r["minutes"]) <= 10 for r in near),
                 RoadRatio=f'{median(float(r["road_km"])/float(r["straight_km"]) for r in valid):.2f}',
                 RoadNearTime=f'{median(float(r["minutes"]) for r in near):.1f}')
    table(ROOT/"paper_road_rows.tex", [
        [band, len(sample), len(usable),
         f'{median(float(r["minutes"]) for r in usable):.1f}' if usable else "--"]
        for band in ("1-3", "3-5", "5-8")
        for sample in [[r for r in routes if r["band_km"] == band]]
        for usable in [[r for r in sample if r["route_status"] == "ok"]]
    ])
    (ROOT/"paper_validation.tex").write_text(
        "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in stats.items()),
        encoding="utf-8")
    power = [[r["power_kw"], r["existing"], r["candidates"], f'{float(r["baseline_pct"]):.2f}',
              f'{float(r["nominal_gain"]):,.0f}']
             for r in read("extended/sensitivity.csv") if float(r["setback_km"]) == .25]
    low = next(r for r in read("depth/eligibility.csv") if r["profile"] == "public_dc_100")
    table(ROOT/"paper_power.tex", [[100, low["existing"],low["candidates"],
        f'{float(low["baseline_pct"]):.2f}',f'{float(low["optimum"]):,.0f}'], *power])


if __name__ == "__main__":
    generate()
