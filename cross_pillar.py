"""Compare the three selected footprints under a common two-added-port design."""
import json
import sys
from pathlib import Path

import numpy as np

import run
from evcover.geometry import chord, coverage, xyz
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "investment"))
from investment_screen import attraction, write_csv
from population import INPUT, calibrated_population, district_map, table
from portfolio import Market, finance

sys.path.insert(0, str(ROOT / "corridor/joint"))
from exact_milp import score
from model import SITES, Network, load_capacity, load_demand, rank_cases


def main():
    xy, _, weights, districts, _ = calibrated_population()
    inventory = json.loads((INPUT / "evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
    existing, candidates = run.prep(inventory)
    local = next(r for r in table(ROOT / "enrichment/results/coverage_weight_crosscheck.csv")
                 if (r["model"], r["fitted_weights"], r["evaluated_weights"]) == ("maxmin358", "worldpop", "worldpop"))
    finance_plan = next(r for r in table(ROOT / "investment/results/utilization_portfolios.csv")
                        if (r["scenario"], r["budget_tl"]) == ("cautious_existing_reference_stress30", "9000000"))
    corridor_summary = [r for r in table(ROOT / "corridor/joint/results/milp_summary.csv")
                        if r["budget_index"] == "100" and r["portfolio"] in ("shortlist", "expanded")]
    corridor_label = max(corridor_summary, key=lambda r: (float(r["score"]), -float(r["spend"])))["portfolio"]
    corridor_plan = [int(r["site_id"]) for r in table(ROOT / "corridor/joint/results/milp_sites.csv")
                     if r["budget_index"] == "100" and r["portfolio"] == corridor_label]
    footprints = {"local": list(map(int, local["site_ids"].split("|"))),
                  "corridor": corridor_plan, "finance": list(map(int, finance_plan["site_ids"].split("|")))}

    network = Network(load_capacity(), load_demand())
    market = Market(symmetric_attraction=True)
    settings = market.settings["reference"]
    duration = float(settings["minutes_per_session"])
    catalog = {int(r["station_id"]): (float(r["latitude"]), float(r["longitude"]))
               for r in existing + candidates}
    catalog.update({sid: (p["lat"], p["lon"]) for sid, p in SITES.items()})
    registered = {int(r["station_id"]): r for r in network.capacity["cautious_existing"].values()}
    types = {r["kind"]: r for r in table(INPUT / "designs.csv") if r["added_ports"] == "2"}
    available = set().union(*network.possible_route)
    locations = sorted(set().union(*map(set, footprints.values())))
    district_by_site = dict(zip(locations, district_map(
        np.array([catalog[sid][::-1] for sid in locations]), districts), strict=True))
    previous = {sid: int(registered.get(sid, {}).get("ports", 0)) for sid in locations}
    for sid in locations:
        if sid not in market.installed and previous[sid] > 0:
            lat, lon = catalog[sid]
            strength = attraction(market.cells, np.array([[lon, lat]]), market.radius, market.decay)[:, 0]
            market.local_market += strength * min(previous[sid], 4) ** market.exponent
            market.installed[sid] = previous[sid]

    demand = xyz(xy[:, ::-1])
    existing_points = run.points(existing)
    baseline = cKDTree(existing_points).query(demand)[0] <= chord(5)
    nearest, _ = cKDTree(existing_points).query(xyz([catalog[sid] for sid in locations]))
    nearest_km = dict(zip(locations, 6371.0088 * 2 * np.arcsin(nearest / 2), strict=True))
    summary, site_audit, finance_audit = [], [], []
    for name, ids in footprints.items():
        # Standards compare footprints at 2 added ports; native designs and
        # dissimilar capital budgets remain in their own model outputs.
        candidate_cover = coverage(demand[~baseline], xyz([catalog[sid] for sid in ids]), 5)
        local_gain = weights[~baseline] @ np.asarray(candidate_cover.getnnz(axis=1) > 0)
        actions = tuple(sorted((sid, previous[sid] + 2) for sid in ids if sid in available))
        ratios = [j / total for j, _, total, _ in (network.score(actions, *c, True) for c in rank_cases(network))]
        financial, inside = [], []
        for i, sid in enumerate(ids):
            lat, lon = catalog[sid]
            place = SITES.get(sid)
            kind = "new_dc" if place and place["kind"] in ("committed", "new_hypothetical_dc") else "upgrade"
            tariff = types[kind]
            financial.append(dict(site_id=sid, added_ports=2, previous_ports=previous[sid], latitude=lat, longitude=lon,
                                  capex_tl=int(tariff["capex_tl"]), annual_fixed_tl=int(tariff["annual_fixed_tl"])))
            if district_by_site[sid]:
                inside.append(financial[-1])
            site_audit.append(dict(footprint=name, site_id=sid, antalya_district=district_by_site[sid],
                                   in_antalya=bool(district_by_site[sid]), lat=lat, lon=lon,
                                   nearest_antalya_150_kw_km=round(nearest_km[sid], 4),
                                   new_5km_population_if_alone=round(float(
                                       weights[~baseline] @ (candidate_cover[:, i].toarray().ravel() > 0)), 3)))
        capital = sum(r["capex_tl"] for r in financial)
        npvs = []
        for cap in (.128, .30):
            for scope, actions_in_scope in (("full_footprint", financial), ("antalya_actions_only", inside)):
                local_sessions, transit = market.flows(actions_in_scope, "reference", dict(settings, utilization_cap=cap))
                capex = sum(r["capex_tl"] for r in actions_in_scope)
                fixed = sum(r["annual_fixed_tl"] for r in actions_in_scope)
                npv = finance(capex, fixed, local_sessions + transit, 4, 2 * len(actions_in_scope), duration)["npv_tl"]
                finance_audit.append(dict(footprint=name, scope=scope, cap_pct=100 * cap,
                                          sites=len(actions_in_scope), capex_tl=capex,
                                          increment_antalya_sessions_day=round(float(local_sessions), 4),
                                          increment_transit_sessions_day=round(float(transit), 4), npv_tl=npv))
                if scope == "full_footprint":
                    npvs.append(npv)
        summary.append(dict(footprint=name, sites=len(ids), outside_antalya=len(ids) - len(inside),
                            mapped_corridor_sites=len(actions),
                            site_ids="|".join(map(str, ids)), gain_5km_adnks=round(local_gain),
                            corridor_score_pct=round(100 * score(ratios), 4), indicative_capex_tl=capital,
                            npv_12_8_tl=npvs[0], npv_30_tl=npvs[1]))
    write_csv("cross_pillar_footprints", summary)
    write_csv("cross_pillar_site_scope", site_audit)
    write_csv("cross_pillar_finance_scope", finance_audit)


if __name__ == "__main__":
    main()
