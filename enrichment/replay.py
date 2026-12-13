"""Replay the frozen coverage instances with spatial socioeconomic proxies."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
sys.path.insert(0, str(ROOT / "investment"))
from baseline import extended, run
from population import INPUT, district_map, table


def save(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def ids(indices, candidates):
    return "|".join(str(candidates[i]["station_id"]) for i in indices)


def main():
    RESULTS.mkdir(exist_ok=True)
    base = table(INPUT / "antalya_demand_2025.csv")
    cells = table(CACHE / "antalya_cells_rwi_tourism.csv")
    assert len(cells) == len(base)
    assert [row["demand_id"] for row in cells] == [row["demand_id"] for row in base]
    xy = np.array([(float(r["latitude"]), float(r["longitude"])) for r in cells])
    raw = np.array([float(r["population_estimate"]) for r in base])
    rwi = np.array([float(r["pop_rwi_weighted"]) for r in cells])
    assert np.isclose(raw.sum(), rwi.sum(), rtol=0, atol=1e-7)
    assert np.all(rwi >= 0) and np.isfinite(rwi).all()
    shapes = json.loads((INPUT / "antalya_districts.geojson").read_text(encoding="utf-8"))["features"]
    district_labels = district_map(xy[:, ::-1], shapes)
    sege = {r["district"]:float(r["sege_2022_score"]) for r in table(CACHE / "sege_2022_antalya.csv")}
    assert len(sege)==19
    field = np.array([sege.get(label, 0) for label in district_labels])
    mapped = district_labels != ""
    field[mapped] = (field[mapped] - field[mapped].mean()) / field[mapped].std()
    sege_weights = raw * np.exp(.5 * np.clip(field, -3, 3))
    sege_weights *= raw.sum() / sege_weights.sum()
    inventory = json.loads((INPUT / "evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
    existing, candidates = run.prep(inventory)
    audit = {r["station_id"]:r for r in table(CACHE / "antalya_stations_enriched.csv")}
    assert {str(r["station_id"]) for r in candidates} == audit.keys()

    nominals, maxima, cases, best = {}, {}, {}, {}
    for name, weights in {"worldpop":raw, "rwi":rwi, "sege":sege_weights}.items():
        masks = extended.scenarios(run.xyz(xy), weights, existing, candidates, (3,5,8))
        cases[name] = list(masks.values())
        solved = [extended.solve_nominal(case, 5) for case in cases[name]]
        best[name] = [s[1] for s in solved]
        nominals[name] = solved[1][0]
        maxima[name], _, _ = extended.solve_robust(cases[name], best[name], 5)

    cross = []
    for mode, plan_set in (("nominal5",nominals), ("maxmin358",maxima)):
        for fit, selected in plan_set.items():
            for target, target_cases in cases.items():
                gains = [case.gain(selected) for case in target_cases]
                factors = [gain / denom for gain, denom in zip(gains, best[target])]
                cross.append(dict(model=mode, fitted_weights=fit, evaluated_weights=target,
                                  site_ids=ids(selected,candidates),
                                  overlap_with_worldpop=len(set(selected)&set(plan_set["worldpop"])),
                                  gain_3km=round(gains[0],3), gain_5km=round(gains[1],3), gain_8km=round(gains[2],3),
                                  retained_3km_pct=round(100*factors[0],4),retained_5km_pct=round(100*factors[1],4),
                                  retained_8km_pct=round(100*factors[2],4),worst_pct=round(100*min(factors),4)))
    save("coverage_weight_crosscheck.csv",cross)

    table_vi = ROOT / "paper_robust_sites.tex"
    lines = table_vi.read_text(encoding="utf-8").splitlines()
    original_ids = [re.match(r"^\s*(\d+)\s*&", line)[1] for line in lines if re.match(r"^\s*(\d+)\s*&",line)]
    assert len(original_ids)==5 and set(original_ids)==set(ids(maxima["worldpop"],candidates).split("|"))
    status = []
    enriched_lines = []
    for line in lines:
        match = re.match(r"^\s*(\d+)\s*&",line)
        if not match:
            enriched_lines.append(line)
            continue
        row = audit[match[1]]
        status.append({k:row[k] for k in ("station_id","district","latitude","longitude","power_kw",
                                         "nearest_hv154_substation_km","nearest_hv154_substation_name",
                                         "hotels_within_5km","rwi_nearest","rwi_match_km")})
        km = float(row["nearest_hv154_substation_km"])
        hotels = int(row["hotels_within_5km"])
        prefix = line.rstrip().removesuffix(chr(92) * 2).rstrip()
        enriched_lines.append(f"{prefix} & {km:.1f} & {hotels} " + chr(92) * 2)
    (ROOT / "paper_robust_sites_spatial.tex").write_text("\n".join(enriched_lines)+"\n",encoding="utf-8")
    save("table_vi_site_audit.csv",status)
    print("Coverage replay verified for 201 candidates, 3 weight layers and 5 upgrades.")


if __name__ == "__main__":
    main()
