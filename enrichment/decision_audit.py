"""Audit subsidy thresholds, district representation and directional range offline."""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from replay import ROOT, INPUT, RESULTS, save, table

sys.path.insert(0, str(ROOT))
import extended
import run
from investment.population import calibrated_population, canonical, district_map


def grants():
    designs = {(r["kind"], r["added_ports"]): int(r["capex_tl"])
               for r in table(INPUT / "designs.csv")}
    rows = []
    for row in table(ROOT / "investment/results/utilization_financial_ceiling.csv"):
        capital = designs[row["kind"], row["added_ports"]]
        npv = int(row["maximum_npv_tl"])
        grant = max(0, -npv)
        rows.append(dict(**row, design_capex_tl=capital, minimum_grant_tl=grant,
                         break_even_grant_pct=round(100 * grant / capital, 3),
                         capex_only_grant_sufficient=grant <= capital,
                         npv_after_full_capex_grant_tl=npv + capital))
    save("capex_grant_threshold.csv", rows)
    return {r["case"]: r for r in rows if (r["kind"], r["added_ports"]) == ("upgrade", "2")}


def equity():
    xy, raw, calibrated, shapes, _ = calibrated_population()
    records = json.loads((INPUT / "evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
    existing, candidates = run.prep(records)
    districts = sorted(table(INPUT / "adnks_antalya_2025.csv"), key=lambda r: int(r["population"]))
    quota_groups = {"none": set(), "smallest_five": {r["district"] for r in districts[:5]},
                    "smallest_three": {r["district"] for r in districts[:3]}}
    site_xy = np.array([(float(r["longitude"]), float(r["latitude"])) for r in candidates])
    candidate_districts = district_map(site_xy, shapes)
    official = {canonical(r["district"]): r["district"] for r in districts}
    for i in np.flatnonzero(candidate_districts == ""):
        candidate_districts[i] = official.get(canonical(candidates[i]["district"]), "")
    if any(not d for d in candidate_districts):
        raise ValueError("District assignment incomplete for candidate sites")
    labels = district_map(xy, shapes)
    mapped = labels != ""
    nearest = cKDTree(xy[mapped]).query(xy[~mapped])[1]
    labels[~mapped] = labels[mapped][nearest]
    xyz = run.xyz(xy[:, ::-1])
    baseline = cKDTree(run.points(existing)).query(xyz)[0] <= run.chord(5)
    incidence = run.coverage(xyz, run.points(candidates), 5)
    district_rows, summary = [], []
    for weights_name, weights in (("worldpop", raw), ("adnks", calibrated)):
        cases = list(extended.scenarios(xyz, weights, existing, candidates, (3, 5, 8)).values())
        references = [extended.solve_nominal(case, 5) for case in cases]
        totals = {d: float(weights[labels == d].sum()) for d in set(labels)}
        baseline_pct = {d: 100 * weights[baseline & (labels == d)].sum() / n for d, n in totals.items()}
        bottom = sorted(totals, key=lambda d: (baseline_pct[d], d))[:5]
        for quota, districts_in_group in quota_groups.items():
            group = np.isin(candidate_districts, sorted(districts_in_group)) if districts_in_group else None
            nominal, _, _ = extended.solve_nominal(cases[1], 5, group) if group is not None else references[1]
            maximum, ratio, _ = extended.solve_robust(cases, [r[1] for r in references], 5, group)
            for label, selected in (("nominal5", nominal), ("maxmin358", maximum)):
                if group is not None and not group[selected].any():
                    raise ValueError("Quota failed in returned portfolio")
                added = run.union(incidence, selected) & ~baseline
                total_gain = float(weights[added].sum())
                if not np.isclose(total_gain, cases[1].gain(selected)):
                    raise ValueError("District gains do not sum to the coverage result")
                coverage_pct = {}
                for d, n in sorted(totals.items()):
                    gain = float(weights[added & (labels == d)].sum())
                    coverage_pct[d] = baseline_pct[d] + 100 * gain / n
                    district_rows.append(dict(weights=weights_name, model=label, quota=quota, district=d,
                                              modeled_population=round(n, 3), quota_group=d in districts_in_group,
                                              bottom_five_at_baseline=d in bottom, baseline_pct=round(baseline_pct[d], 4),
                                              after_pct=round(coverage_pct[d], 4), newly_covered=round(gain, 3)))
                summary.append(dict(weights=weights_name, model=label, quota=quota,
                                    selected_ids="|".join(str(candidates[i]["station_id"]) for i in selected),
                                    selected_quota_districts="|".join(sorted(set(candidate_districts[selected]) & districts_in_group)),
                                    gain_5km=round(total_gain, 3),
                                    worst_358_pct=round(100 * ratio, 4) if label == "maxmin358" else "",
                                    bottom5_baseline_pct=round(float(np.mean([baseline_pct[d] for d in bottom])), 4),
                                    bottom5_after_pct=round(float(np.mean([coverage_pct[d] for d in bottom])), 4)))
    save("district_coverage_audit.csv", district_rows)
    save("district_quota_summary.csv", summary)
    return summary


def corridor():
    sys.path.insert(0, str(ROOT / "corridor/joint"))
    from model import ALL, KEYS, RESULTS as NETWORK_RESULTS, ROUTES, Network, load_capacity, load_demand, read
    from flow import allocate, route_gaps
    from simulation import FLEET, TERRAIN, cumulative_energy

    network = Network(load_capacity(), load_demand())
    case = network.peak["holiday_departure"]
    loading = "cautious_existing"
    total, _ = network.traffic(case, "normal")
    vehicle = FLEET["standard"]
    # Energy-equivalent kilometres in mild, flat conditions are a screening unit.
    reference_kwh_per_km = float(vehicle["consumption_kwh_per_100km"]) / 100 * 1.12
    numerator = {i: cumulative_energy(i, vehicle, "normal") for i in ALL}
    winter = {i: cumulative_energy(i, vehicle, "winter_mountain") for i in ALL}
    terrain = [TERRAIN["|".join(key)] for key in KEYS]
    if any(not np.isclose(points[-1][0], r["length"], atol=1, rtol=0) for points, r in zip(terrain, ROUTES)):
        raise ValueError("Terrain profiles do not span their route geometry")
    plans = {"existing": (), "search": tuple(sorted((int(r["site_id"]), int(r["ports"]))
             for r in read(NETWORK_RESULTS / "investment_sites.csv")
             if r["budget_index"] == "100" and r["portfolio"] == "robust_search"))}
    if not plans["search"]:
        raise ValueError("Frozen search portfolio missing")
    by_route, summary = [], []
    for name, plan in plans.items():
        capacities, available = network.site_states(plan, case, loading, "normal")
        groups = []
        passes = {label: [] for label in ("distance", "uphill_80", "terrain", "terrain_cold")}
        for i, route in enumerate(ROUTES):
            points = network.active[i] | {sid: network.options[i][sid] for sid, _ in plan if sid in network.options[i]}
            groups.append({network.groups[sid] for sid,p in network.possible_route[i].items()
                           if sid in available and 10000 <= p[1] <= route["length"] - 10000})
            geometric, _ = route_gaps(route, points, network.groups)
            climb = terrain[i][-1][1] - terrain[i][0][1]
            limit = 80 if climb >= 500 else 100
            equivalent = []
            for energy in (numerator[i], winter[i]):
                def position(metres):
                    return 1000 * energy(metres) / reference_kwh_per_km
                translated = {sid: (p[0], position(p[1]), *p[2:]) for sid, p in points.items()}
                gap, _ = route_gaps(dict(route, length=position(route["length"])), translated, network.groups)
                equivalent.append(gap)
            by_route.append(dict(portfolio=name, route=KEYS[i][0], direction=KEYS[i][1],
                                 net_climb_m=round(climb, 2), max_gap_km=geometric, uphill_limit_km=limit,
                                 energy_eq_gap_km=equivalent[0], cold_energy_eq_gap_km=equivalent[1],
                                 distance_pass=geometric <= 100, uphill_80_pass=geometric <= limit,
                                 terrain_pass=equivalent[0] <= 100, terrain_cold_pass=equivalent[1] <= 100))
            for label, passed in zip(passes, (geometric <= 100, geometric <= limit,
                                              equivalent[0] <= 100, equivalent[1] <= 100)):
                if passed:
                    passes[label].append(i)
        for label, ids in passes.items():
            flow, _ = allocate(total, groups, capacities, [i for i in ids if total[i] > 0])
            if label == "distance":
                expected, _, _, count = network.score(plan, case, loading, "normal")
                if (flow, len(ids)) != (expected, count):
                    raise ValueError("Directional audit fails geometric baseline reconciliation")
            summary.append(dict(portfolio=name, screen=label, hour=case[1], passing_directions=len(ids),
                                total_directions=len(ROUTES), joint_service_pct=round(100 * flow / sum(total), 4)))
    save("directional_range_audit.csv", by_route)
    save("directional_range_summary.csv", summary)
    return summary, by_route


def main():
    RESULTS.mkdir(exist_ok=True)
    subsidy = grants()
    equity_rows = equity()
    directions, detailed = corridor()
    coverage = {(r["model"], r["quota"]): r for r in equity_rows if r["weights"] == "adnks"}
    nominal = coverage["nominal5", "none"]
    quota = coverage["nominal5", "smallest_three"]
    corridor_cases = {r["screen"]: r for r in directions if r["portfolio"] == "search"}
    akseki = {r["direction"]: r for r in detailed if r["portfolio"] == "search" and r["route"] == "konya_akseki"}
    macros = dict(
        GrantNational=f'{subsidy["national"]["break_even_grant_pct"]:.1f}',
        GrantUK=f'{subsidy["uk_hpc"]["break_even_grant_pct"]:.1f}',
        GrantTwentyFive=f'{subsidy["stress25"]["break_even_grant_pct"]:.1f}',
        GrantRemaining=f'{-subsidy["national"]["npv_after_full_capex_grant_tl"] / 1e6:.2f}',
        QuotaNominalLoss=f'{nominal["gain_5km"] - quota["gain_5km"]:,.0f}',
        QuotaBottomBefore=f'{nominal["bottom5_after_pct"]:.1f}',
        QuotaBottomAfter=f'{quota["bottom5_after_pct"]:.1f}',
        QuotaRobustBefore=f'{coverage["maxmin358", "none"]["worst_358_pct"]:.2f}',
        QuotaRobustAfter=f'{coverage["maxmin358", "smallest_three"]["worst_358_pct"]:.2f}',
        RangeGeometric=corridor_cases["distance"]["passing_directions"],
        RangeUphill=corridor_cases["uphill_80"]["passing_directions"],
        RangeTerrain=corridor_cases["terrain"]["passing_directions"],
        RangeCold=corridor_cases["terrain_cold"]["passing_directions"],
        AksekiForward=f'{akseki["forward"]["energy_eq_gap_km"]:.1f}',
        AksekiReverse=f'{akseki["reverse"]["energy_eq_gap_km"]:.1f}',
    )
    (ROOT / "paper_decision_audit.tex").write_text(
        "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in macros.items()), encoding="utf-8")
    print("Decision audit completed for 20 grant cases, 12 district plans and 58 route directions.")


if __name__ == "__main__":
    main()
