"""Compare one existing-site expansion or one new DC site at a common budget."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evcover.geometry import xyz
from flow import TICKS, cluster, route_gaps, throughput
from hosts import insert_hosts
from population import INPUT, calibrated_population, coverage_replay, district_map, robust_replay, table

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
YEARS = 10
REAL_DISCOUNT = 0.12
ENERGY_PER_SESSION = 29.25
REAL_ANNUITY = sum((1 + REAL_DISCOUNT) ** -year for year in range(1, YEARS + 1))
DEMAND_CASES = ("neutral_weekday", "summer_weekend", "holiday_departure", "holiday_return")
LOCAL_HOUR_WEIGHTS = np.array([.25]*6 + [.9]*4 + [1.35]*7 + [1.55]*5 + [.65]*2)
LOCAL_HOUR_WEIGHTS /= LOCAL_HOUR_WEIGHTS.sum()
BUDGETS = (4_000_000, 6_000_000, 9_000_000, 12_000_000)


def write_csv(name, rows):
    with (OUTPUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def route_hours(routes):
    indices = {(r["route"], r["direction"]): i for i, r in enumerate(routes)}
    profiles = np.zeros((len(DEMAND_CASES), len(routes), 24))
    seen = set()
    for row in table(INPUT / "hourly_demand.csv"):
        if row["scenario"] not in DEMAND_CASES:
            continue
        index = (DEMAND_CASES.index(row["scenario"]),
                 indices[row["route"], row["direction"]], int(row["hour"]))
        if index in seen:
            raise ValueError(f"Duplicate route-hour {index}")
        seen.add(index)
        profiles[index] = float(row["arrivals_per_hour"])
    if len(seen) != profiles.size:
        raise ValueError("Incomplete demand data")
    return profiles


def coords(rows):
    return np.array([(r["longitude"], r["latitude"]) for r in rows])


def attraction(residents, place, radius=10, decay=2.5):
    # xyz uses [latitude, longitude] on a unit sphere.
    a = xyz(residents[:, ::-1])
    b = xyz(place[:, ::-1])
    chords = np.sqrt(np.clip(2 - 2 * (a @ b.T), 0, 4))
    distance = 12742.0176 * np.arcsin(chords / 2)
    return np.where(distance <= radius, np.exp(-distance / decay), 0)


def capture(old_strength, new_strength, others):
    return old_strength / (others + old_strength), new_strength / (others + new_strength)


def geography(network, active_ports, exponent=.5, detour_decay=240, fallback=.18):
    routes = network["routes"]
    sites = {int(site): place for site, place in network["sites"].items()}
    groups = cluster(sites, set(sites))
    links = defaultdict(list)
    for index, route in enumerate(routes):
        points = {p[0]: p for p in route["active"] if active_ports.get(p[0], 0) > 0}
        groups_at_route = {site: groups[site] for site in points}
        base_gap = route_gaps(route, points, groups_at_route)[0]
        options = points | {p[0]: p for p in route["options"]}
        strengths = {}
        for site, point in points.items():
            observed = route["detour"].get(str(site))
            penalty = float(observed) if observed is not None else point[2] * fallback
            strengths[site] = min(active_ports[site], 4) ** exponent * np.exp(-max(0, penalty) / detour_decay)
        competitor_total = 1 + sum(strengths.values())
        for site, point in options.items():
            observed = route["detour"].get(str(site))
            if observed is not None and float(observed) > 300:
                continue
            if observed is None and point[2] > 2000:
                continue
            penalty = float(observed) if observed is not None else point[2] * fallback
            strength = np.exp(-max(0, penalty) / detour_decay)
            old = strengths.get(site, 0)
            new_gap = route_gaps(route, points | {site: point},
                                 groups_at_route | {site: groups[site]})[0]
            links[site].append((index, strength, old, competitor_total - old,
                                base_gap, new_gap, observed is not None, point[2] <= 250,
                                5000 < point[1] < route["length"] - 5000))
    return links


def session_totals(local, transit, ports, duration, available):
    capacity = available * throughput(ports, duration) / TICKS if ports else 0
    scale = np.minimum(1, capacity / np.maximum(local + transit, 1e-12))
    return local * scale, transit * scale


def mark_pareto(rows):
    measures = np.array([[r["increment_local_day"], r["increment_transit_day"],
                          r["npv_tl"], -r["capex_tl"]] for r in rows])
    for row, value in zip(rows, measures):
        dominates = np.all(measures >= value, axis=1) & np.any(measures > value, axis=1)
        row["pareto"] = not np.any(dominates)


def evaluate():
    coordinates, raw, adjusted, features, audit = calibrated_population()
    stations = json.loads((INPUT / "evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
    network = json.loads((INPUT / "network.json").read_text(encoding="utf-8"))
    insert_hosts(network, features)
    candidates = [r | dict(site_id=int(r["station_id"]), kind="upgrade", origin="existing_public_dc")
                  for r in stations]
    for site_id, site in network["sites"].items():
        if site["kind"] == "new_hypothetical_dc":
            candidates.append(dict(site_id=int(site_id), name=site["name"], kind="new_dc",
                                   latitude=site["lat"], longitude=site["lon"],
                                   origin=site.get("origin", "archived_corridor_candidate")))
    candidate_coords = coords(candidates)
    districts = district_map(candidate_coords, features)
    # Registered Antalya stations are kept when a simplified coastal polygon misses their point.
    candidates = [r | {"district": d or r.get("district", "")}
                  for r, d in zip(candidates, districts) if d or r["kind"] == "upgrade"]
    capacities = {
        int(r["station_id"]): int(r["ports"]) for r in table(INPUT / "station_capacity.csv")
        if r["scenario"] == "cautious_existing"
    }
    active_ports = {int(r["station_id"]): max(1, capacities.get(int(r["station_id"]), 0))
                    for r in stations}
    route_ports = {site: ports for site, ports in capacities.items() if ports > 0}
    links = geography(network, route_ports)
    existing_attraction = attraction(coordinates, coords(stations))
    local_strength = {int(r["station_id"]): existing_attraction[:, i]
                      for i, r in enumerate(stations)}
    existing_weights = np.sqrt([min(active_ports[int(r["station_id"])], 4) for r in stations])
    market = 1 + existing_attraction @ existing_weights
    profiles = route_hours(network["routes"])
    designs = table(INPUT / "designs.csv")
    scenarios = table(INPUT / "scenarios.csv")
    stations_by_position = defaultdict(list)
    for station in stations:
        stations_by_position[(station["latitude"], station["longitude"])].append(int(station["station_id"]))

    rows = []
    for candidate in candidates:
        site = candidate["site_id"]
        previous_ports = active_ports.get(site, 0)
        local = local_strength.get(site)
        if local is None:
            local = attraction(coordinates, coords([candidate]))[:, 0]
        nearby_other_id = len(stations_by_position[candidate["latitude"], candidate["longitude"]]) > (site > 0)
        local_old = local * min(previous_ports, 4) ** .5
        local_market = market - local_old
        site_links = links[site]
        for design in designs:
            if design["kind"] != candidate["kind"]:
                continue
            added = int(design["added_ports"])
            final_ports = previous_ports + added
            # Additional connectors are modelled at 160 kW each; connection is unverified.
            if final_ports > 8:
                continue
            local_before, local_after = capture(local_old, local * final_ports ** .5, local_market)
            overlap = int(sum(link[6] for link in site_links))
            route_indices = [link[0] for link in site_links]
            before_routes, after_routes, tight_routes, interior_routes = [], [], [], []
            for _, strength, old, other, _, _, observed, close, interior in site_links:
                before, after = capture(old, max(old, strength * final_ports ** .5), other)
                before_routes.append(before)
                after_routes.append(after)
                tight_routes.append(observed or close)
                interior_routes.append(interior)
            trans_before = np.einsum("drh,r->dh", profiles[:, route_indices], before_routes)
            trans_after = np.einsum("drh,r->dh", profiles[:, route_indices], after_routes)
            tight_after = np.einsum(
                "drh,r->dh", profiles[:, route_indices], np.where(tight_routes, after_routes, before_routes)
            )
            interior_after = np.einsum(
                "drh,r->dh", profiles[:, route_indices], np.where(interior_routes, after_routes, before_routes)
            )
            base_route_volume = profiles[0].sum(axis=1)
            gap_weight = sum(base_route_volume[i] for i in route_indices)
            relief = sum(base_route_volume[i] * (base - new)
                         for i, _, _, _, base, new, _, _, _ in site_links)
            for scenario in scenarios:
                name = scenario["scenario"]
                n_summer, n_holiday = int(scenario["summer_days"]), int(scenario["holiday_days"])
                days = np.array([365 - n_summer - n_holiday, n_summer, n_holiday / 2, n_holiday / 2])
                local_daily = float(scenario["local_daily_sessions"])
                local_weights = raw if name == "reference_worldpop" else adjusted
                population_mix = local_weights / local_weights.sum()
                demand_before = local_daily * (local_before @ population_mix) * LOCAL_HOUR_WEIGHTS
                demand_after = local_daily * (local_after @ population_mix) * LOCAL_HOUR_WEIGHTS
                transit_factor = float(scenario["transit_multiplier"])
                duration = float(scenario["minutes_per_session"])
                availability = float(scenario["availability"])
                local0, transit0 = session_totals(demand_before, transit_factor * trans_before,
                                                  previous_ports, duration, availability)
                offered_transit = {"tight_access": tight_after,
                                   "exclude_route_endpoints": interior_after}.get(name, trans_after)
                local1, transit1 = session_totals(demand_after, transit_factor * offered_transit,
                                                  final_ports, duration, availability)
                increment_local = float(days @ (local1 - local0).sum(axis=1) / 365)
                increment_transit = float(days @ (transit1 - transit0).sum(axis=1) / 365)
                session_delta = increment_local + increment_transit
                capex = float(design["capex_tl"]) * float(scenario["capex_multiplier"])
                fixed = float(design["annual_fixed_tl"]) * float(scenario["opex_multiplier"])
                unit = ENERGY_PER_SESSION * float(scenario["margin_tl_kwh"])
                annual = session_delta * 365 * unit - fixed
                rows.append(dict(
                    scenario=name, site_id=site, name=candidate["name"], district=candidate["district"],
                    latitude=candidate["latitude"], longitude=candidate["longitude"],
                    kind=candidate["kind"], origin=candidate["origin"], added_ports=added,
                    previous_ports=previous_ports,
                    additional_dc_kw=160 * added, verified_connection=False,
                    same_coordinates_as_other_dc=nearby_other_id,
                    route_directions=len(site_links), directions_with_archived_detour=overlap,
                    traffic_weighted_gap_relief_km=round(relief / gap_weight if gap_weight else 0, 2),
                    increment_local_day=round(increment_local, 5),
                    increment_transit_day=round(increment_transit, 5),
                    increment_total_day=round(session_delta, 5),
                    capex_tl=round(capex), annual_fixed_tl=round(fixed),
                    npv_tl=round(REAL_ANNUITY * annual - capex),
                    breakeven_incremental_daily_sessions=round((fixed + capex / REAL_ANNUITY) / (365 * unit), 2),
                    breakeven_margin_tl_kwh=(round((fixed + capex / REAL_ANNUITY) /
                                                   (365 * session_delta * ENERGY_PER_SESSION), 2)
                                              if session_delta > 0 else ""),
                    max_supported_capex_tl=round(REAL_ANNUITY * annual),
                ))
    write_csv("district_calibration", audit)
    write_csv("coverage_replay", coverage_replay(coordinates, raw, adjusted, stations))
    write_csv("robust_coverage_replay", robust_replay(coordinates, raw, adjusted, stations))
    return rows


def decisions(rows):
    reference = [r for r in rows if r["scenario"] == "reference"]
    output = []
    for budget in BUDGETS:
        eligible = [r for r in reference if r["capex_tl"] <= budget and not r["same_coordinates_as_other_dc"]]
        for scope in ("all", "new_dc", "upgrade"):
            screened = [r.copy() for r in eligible if scope == "all" or r["kind"] == scope]
            if not screened:
                continue
            mark_pareto(screened)
            local_best = max(1e-9, max(r["increment_local_day"] for r in screened))
            transit_best = max(1e-9, max(r["increment_transit_day"] for r in screened))
            for row in screened:
                row["balance"] = round(min(row["increment_local_day"] / local_best,
                                           row["increment_transit_day"] / transit_best), 6)
            profit = max(screened, key=lambda r: r["npv_tl"])
            balanced = max(screened, key=lambda r: (r["balance"], r["npv_tl"]))
            for objective, row in (("best_financial_if_built", profit), ("balanced_service", balanced)):
                output.append(dict(budget_tl=budget, scope=scope, objective=objective,
                                   eligible_designs=len(screened), build_beats_no_build=row["npv_tl"] > 0,
                                   **row))
    write_csv("decisions", output)
    ranking = []
    for scenario in sorted({r["scenario"] for r in rows}):
        for budget in BUDGETS:
            eligible = [r for r in rows if r["scenario"] == scenario and r["capex_tl"] <= budget
                        and not r["same_coordinates_as_other_dc"]]
            if eligible:
                best = max(eligible, key=lambda r: r["npv_tl"])
                ranking.append(dict(budget_tl=budget, build_beats_no_build=best["npv_tl"] > 0, **best))
    write_csv("scenario_winners", ranking)
    grouped = defaultdict(list)
    active_cases = {r["scenario"] for r in rows if r["scenario"] != "reference_worldpop"}
    for row in rows:
        if row["scenario"] in active_cases and not row["same_coordinates_as_other_dc"]:
            grouped[row["site_id"], row["added_ports"]].append(row)
    robust = []
    for budget in BUDGETS:
        feasible = [cases for cases in grouped.values() if len(cases) == len(active_cases)
                    and max(r["capex_tl"] for r in cases) <= budget]
        if feasible:
            best = max(feasible, key=lambda cases: min(r["npv_tl"] for r in cases))
            worst = min(best, key=lambda r: r["npv_tl"])
            robust.append(dict(budget_tl=budget, build_beats_no_build_in_all=worst["npv_tl"] > 0,
                               feasible_designs=len(feasible), **worst))
    write_csv("robust_winners", robust)
    options = []
    for budget in BUDGETS:
        eligible = [r for r in reference if r["capex_tl"] <= budget and not r["same_coordinates_as_other_dc"]]
        for margin in (2, 3, 4, 5, 6):
            for fixed_share in (0.75, 1, 1.5):
                def value(row):
                    annual = (row["increment_total_day"] * 365 * ENERGY_PER_SESSION * margin
                              - fixed_share * row["annual_fixed_tl"])
                    return round(REAL_ANNUITY * annual - row["capex_tl"])
                winner = max(eligible, key=value)
                net_value = value(winner)
                options.append(dict(budget_tl=budget, margin_tl_kwh=margin, fixed_cost_multiplier=fixed_share,
                                    site_id=winner["site_id"], name=winner["name"],
                                    added_ports=winner["added_ports"], npv_tl=net_value,
                                    build_beats_no_build=net_value > 0))
    write_csv("finance_sensitivity", options)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    results = evaluate()
    write_csv("site_scenarios", results)
    decisions(results)
