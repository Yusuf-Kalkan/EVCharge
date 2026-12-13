"""Check modeled October DC energy under alternative provincial AC/DC shares."""
import json

import numpy as np
from scipy.optimize import brentq

from hosts import insert_hosts
from investment_screen import (ENERGY_PER_SESSION, LOCAL_HOUR_WEIGHTS, OUTPUT, attraction, coords,
                               geography, route_hours, session_totals, write_csv)
from population import INPUT, calibrated_population, table
from portfolio import Market, finance


def compare(capacity_case):
    cells, _, population, boundaries, _ = calibrated_population()
    registry = json.loads((INPUT / "evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
    network = json.loads((INPUT / "network.json").read_text(encoding="utf-8"))
    insert_hosts(network, boundaries)
    observed = {int(r["station_id"]): int(r["ports"]) for r in table(INPUT / "station_capacity.csv")
                if r["scenario"] == capacity_case and int(r["ports"]) > 0}
    installed = [max(1, observed.get(int(r["station_id"]), 0)) for r in registry]
    links = geography(network, observed)
    departure = route_hours(network["routes"])[0]
    strength = attraction(cells, coords(registry)) * np.sqrt(np.minimum(installed, 4))
    market = 1 + strength.sum(axis=1)
    local_share = (population / population.sum() / market) @ strength
    baseline_transit = np.zeros((len(registry), 24))
    for index, station in enumerate(registry):
        for route, _, old, others, *_ in links[int(station["station_id"])]:
            baseline_transit[index] += (old / (old + others)) * departure[route]
    reference = next(r for r in table(INPUT / "scenarios.csv") if r["scenario"] == "reference")
    duration = float(reference["minutes_per_session"])
    available = float(reference["availability"])
    official = next(r for r in table(INPUT / "usage_monthly.csv")
                    if r["month"] == "2026-10" and r["geography"] == "TR-07")
    days, total_mwh = int(official["days"]), float(official["energy_mwh"])

    def energy(pool):
        sessions = 0.
        hourly = local_share[:, None] * pool * LOCAL_HOUR_WEIGHTS
        for demand, transit, ports in zip(hourly, baseline_transit, installed):
            local, routes = session_totals(demand, transit, ports, duration, available)
            sessions += local.sum() + routes.sum()
        return sessions * ENERGY_PER_SESSION * days / 1000

    result = []
    reference_pool = float(reference["local_daily_sessions"])
    reference_mwh = energy(reference_pool)
    winning = next(r for r in table(OUTPUT / "portfolio_decisions.csv")
                   if r["scenario"] == "reference" and r["budget_tl"] == "9000000")
    keys = set(zip(winning["site_ids"].split("|"), winning["added_ports"].split("|")))
    plans = [r for r in table(OUTPUT / "site_scenarios.csv")
             if r["scenario"] == "reference" and (r["site_id"], r["added_ports"]) in keys]
    evaluation = Market(capacity_case=capacity_case, symmetric_attraction=True)
    for share in (.60, .8101, .95):
        target = total_mwh * share
        if not energy(0) <= target <= energy(100_000):
            fitted = None
        else:
            fitted = brentq(lambda pool: energy(pool) - target, 0, 100_000)
        row = dict(capacity_case=capacity_case, modeled_registry_sites=len(installed),
                   modeled_registry_ports=sum(installed), assumed_dc_energy_share=share,
                   provincial_ac_plus_dc_mwh=total_mwh,
                   conditional_target_dc_mwh=round(target, 2), reference_model_dc_mwh=round(reference_mwh, 2),
                   modeled_reference_kwh_per_port_day=round(reference_mwh * 1000 / days / sum(installed), 3),
                   modeled_reference_time_use_pct=round(reference_mwh * 1000 / days / sum(installed)
                                                       / ENERGY_PER_SESSION * duration / 1440 * 100, 3),
                   conditional_local_pool_daily=round(fitted, 2) if fitted is not None else "",
                   within_previous_900_to_2400=fitted is not None and 900 <= fitted <= 2400)
        if fitted is not None:
            conf = dict(reference, local_daily_sessions=fitted)
            local, transit = evaluation.flows(plans, "reference", conf)
            costs = sum(int(r["capex_tl"]) for r in plans)
            fixed = sum(int(r["annual_fixed_tl"]) for r in plans)
            slots = sum(int(r["added_ports"]) for r in plans)
            row["fixed_reference_pair_npv_tl"] = finance(costs, fixed, local + transit, 4, slots, duration)["npv_tl"]
        else:
            row["fixed_reference_pair_npv_tl"] = ""
        result.append(row)
    return result


if __name__ == "__main__":
    write_csv("epdk_energy_benchmark", [row for regime in ("cautious_existing", "registry_upper")
                                        for row in compare(regime)])
