"""Exact multi-site selection under a shared demand-choice denominator."""
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, milp

from hosts import insert_hosts
from investment_screen import (BUDGETS, ENERGY_PER_SESSION, LOCAL_HOUR_WEIGHTS, REAL_ANNUITY,
                               REAL_DISCOUNT, YEARS, OUTPUT, attraction, coords, geography,
                               route_hours, session_totals, write_csv)
from population import INPUT, calibrated_population, table

CASES = ("reference", "exclude_route_endpoints", "downside")


class Market:
    def __init__(self, radius=10, decay=2.5, exponent=.5, detour_decay=240, fallback=.18, peak=1,
                 capacity_case="cautious_existing", symmetric_attraction=False):
        cells, _, population, boundaries, _ = calibrated_population()
        registry = json.loads((INPUT / "evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
        network = json.loads((INPUT / "network.json").read_text(encoding="utf-8"))
        insert_hosts(network, boundaries)
        ports = {int(r["station_id"]): int(r["ports"]) for r in table(INPUT / "station_capacity.csv")
                 if r["scenario"] == capacity_case}
        self.links = geography(network, {k: v for k, v in ports.items() if v > 0},
                               exponent, detour_decay, fallback)
        self.hours = route_hours(network["routes"])
        self.cells = cells
        self.population = population / population.sum()
        self.radius, self.decay, self.exponent = radius, decay, exponent
        self.symmetric_attraction = symmetric_attraction
        self.local_hours = LOCAL_HOUR_WEIGHTS ** peak
        self.local_hours /= self.local_hours.sum()
        strengths = attraction(cells, coords(registry), radius, decay)
        self.installed = {int(r["station_id"]): max(1, ports.get(int(r["station_id"]), 0)) for r in registry}
        weights = np.array([min(value, 4) ** exponent for value in self.installed.values()])
        self.local_market = 1 + strengths @ weights
        self.route_market = np.ones(self.hours.shape[1])
        for links in self.links.values():
            for index, _, old, other, *_ in links:
                self.route_market[index] = old + other
        self.settings = {r["scenario"]: r for r in table(INPUT / "scenarios.csv")}
        self.selected = {}

    def load_design(self, row, scenario):
        key = int(row["site_id"]), int(row["added_ports"]), scenario
        if key in self.selected:
            return self.selected[key]
        site, added, _ = key
        previous = self.installed.get(site, 0) if self.symmetric_attraction else int(row["previous_ports"])
        final = previous + added
        local = attraction(self.cells, np.array([[float(row["longitude"]), float(row["latitude"])]]),
                           self.radius, self.decay)[:, 0]
        old_local = local * min(previous, 4) ** self.exponent
        attraction_ports = min(final, 4) if self.symmetric_attraction else final
        new_local = local * attraction_ports ** self.exponent
        old_route = np.zeros(self.hours.shape[1])
        new_route = old_route.copy()
        for index, strength, old, _, _, _, _, _, interior in self.links[site]:
            old_route[index] = old
            new_route[index] = (old if scenario == "exclude_route_endpoints" and not interior
                                else max(old, strength * attraction_ports ** self.exponent))
        result = previous, final, old_local, new_local, old_route, new_route
        self.selected[key] = result
        return result

    def flows(self, plan, case, settings=None):
        if not plan:
            return np.zeros(2)
        configured = self.settings[case] if settings is None else settings
        designs = [self.load_design(row, case) for row in plan]
        competitors_local = self.local_market + sum(d[3] - d[2] for d in designs)
        competitors_route = self.route_market + sum(d[5] - d[4] for d in designs)
        local_daily = float(configured["local_daily_sessions"])
        scale = float(configured["transit_multiplier"])
        duration = float(configured["minutes_per_session"])
        availability = float(configured["availability"])
        summer, holiday = int(configured["summer_days"]), int(configured["holiday_days"])
        season_days = np.array([365 - summer - holiday, summer, holiday / 2, holiday / 2])
        result = np.zeros(2)
        for previous, final, local0, local1, route0, route1 in designs:
            baseline_local = local_daily * (local0 / self.local_market @ self.population) * self.local_hours
            projected_local = local_daily * (local1 / competitors_local @ self.population) * self.local_hours
            baseline_route = scale * np.einsum("drh,r->dh", self.hours, route0 / self.route_market)
            projected_route = scale * np.einsum("drh,r->dh", self.hours, route1 / competitors_route)
            before = session_totals(baseline_local, baseline_route, previous, duration, availability)
            after = session_totals(projected_local, projected_route, final, duration, availability)
            increment = np.array([season_days @ (post - pre).sum(axis=1) / 365
                                  for pre, post in zip(before, after)])
            cap = float(configured.get("utilization_cap", 1)) * (final - previous) * 1440 / duration
            if self.symmetric_attraction and increment.sum() > cap:
                increment *= cap / increment.sum()
            result += increment
        return result


def finance(capex, fixed, daily, margin, ports, service_minutes):
    annual = daily * 365 * ENERGY_PER_SESSION * margin - fixed
    npv = REAL_ANNUITY * annual - capex
    num_days = (fixed + capex / REAL_ANNUITY) / (365 * ENERGY_PER_SESSION * margin)
    payback = next((year for year in range(1, YEARS + 1)
                    if sum(annual / (1 + REAL_DISCOUNT) ** t for t in range(1, year + 1)) >= capex), "")
    irr = (brentq(lambda rate: sum(annual / (1 + rate) ** t for t in range(1, YEARS + 1)) - capex,
                  -.99, max(1, annual / capex + 1)) if annual > 0 and capex > 0 else "")
    return dict(npv_tl=round(npv), annual_operating_contribution_tl=round(annual),
                irr_pct=round(100 * irr, 2) if irr != "" else "", discounted_payback_year=payback if capex else "",
                npv_per_capex=round(npv / capex, 4) if capex else "",
                added_port_kwh_day=round(daily * ENERGY_PER_SESSION / ports, 2) if ports else "",
                incremental_socket_hour_equiv_pct=round(daily * service_minutes / (1440 * ports) * 100, 2) if ports else "",
                breakeven_daily=round(num_days, 2) if ports else "",
                breakeven_socket_hour_equiv_pct=round(num_days * service_minutes / (1440 * ports) * 100, 2) if ports else "")


def key(row):
    return row["site_id"], row["added_ports"]


def separable_upper(rows, budget):
    """HiGHS bound that credits every selected design its independent sales."""
    if not rows:
        return 0
    costs = [int(r["capex_tl"]) for r in rows]
    identities = sorted({r["site_id"] for r in rows})
    con = np.array([costs] + [[r["site_id"] == site for r in rows] for site in identities])
    fit = milp(-np.array([int(r["npv_tl"]) for r in rows]), integrality=np.ones(len(rows)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(con, -np.inf, [budget] + [1]*len(identities)),
               options={"mip_rel_gap": 0})
    if not fit.success:
        raise RuntimeError(fit.message)
    return round(-fit.fun)


def solve(market, rows, case):
    screened = [r for r in rows if r["scenario"] == case and r["same_coordinates_as_other_dc"] == "False"]
    positive = []
    # Nonpositive singleton NPV can never increase portfolio NPV under this choice model.
    for design in screened:
        if int(design["npv_tl"]) > 0:
            positive.append(design)
        elif int(design["npv_tl"]) == 0:
            raise ValueError("A rounded-zero design needs an unrounded sign check")
    settings = market.settings[case]
    margin = float(settings["margin_tl_kwh"])
    minutes = float(settings["minutes_per_session"])
    min_cost = min(int(r["capex_tl"]) for r in screened)
    best = {b: ((), np.zeros(2), finance(0, 0, 0, margin, 0, minutes)) for b in BUDGETS}
    examined = defaultdict(int)
    for count in range(1, max(BUDGETS) // min_cost + 1):
        for plan in combinations(positive, count):
            if len({r["site_id"] for r in plan}) < count:
                continue
            if len({(r["latitude"], r["longitude"]) for r in plan}) < count:
                continue
            capex = sum(int(r["capex_tl"]) for r in plan)
            comparable = [b for b in BUDGETS if b >= capex]
            if not comparable:
                continue
            local, transit = market.flows(plan, case)
            fixed = sum(int(r["annual_fixed_tl"]) for r in plan)
            metrics = finance(capex, fixed, local + transit, margin,
                              sum(int(r["added_ports"]) for r in plan), minutes)
            standalone = sum(int(r["npv_tl"]) for r in plan)
            if metrics["npv_tl"] > standalone + count:
                raise ValueError("Competitive portfolio exceeds the singleton upper bound")
            if count == 1 and abs(metrics["npv_tl"] - standalone) > 1:
                raise ValueError(f"Singleton replay differs for {key(plan[0])}")
            for budget in comparable:
                examined[budget] += 1
                if metrics["npv_tl"] > best[budget][2]["npv_tl"]:
                    best[budget] = (plan, (local, transit), metrics)
    result = []
    for budget, (plan, (local, transit), metrics) in best.items():
        standalone = sum(int(r["npv_tl"]) for r in plan)
        upper = separable_upper(positive, budget)
        if metrics["npv_tl"] > upper + len(plan):
            raise ValueError("Independent HiGHS bound failed")
        result.append(dict(scenario=case, budget_tl=budget, positive_singletons=len(positive),
                           valid_designs=len(screened), evaluated_nonempty_portfolios=examined[budget],
                           sites=len(plan), site_ids="|".join(r["site_id"] for r in plan),
                           added_ports="|".join(r["added_ports"] for r in plan),
                           capex_tl=sum(int(r["capex_tl"]) for r in plan),
                           increment_local_day=round(float(local), 4),
                           increment_transit_day=round(float(transit), 4),
                           singleton_sum_npv_tl=standalone, highs_separable_upper_tl=upper,
                           competition_loss_tl=max(0, standalone - metrics["npv_tl"]), **metrics))
    return result


def main():
    rows = table(OUTPUT / "site_scenarios.csv")
    market = Market()
    results = [row for case in CASES for row in solve(market, rows, case)]
    write_csv("portfolio_decisions", results)
    print(f"Exact portfolio results for {len(results)} budget and scenario pairs")


if __name__ == "__main__":
    main()
