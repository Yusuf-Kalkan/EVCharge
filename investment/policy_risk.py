"""Re-optimize a declared finalist set in correlated market draws."""
from itertools import combinations

import numpy as np
from scipy.stats import norm, triang

from investment_screen import ENERGY_PER_SESSION, OUTPUT, REAL_ANNUITY, write_csv
from population import table
from portfolio import Market
from utilization import REGIMES

BUDGET = 9_000_000
DRAWS = 128
SEED = 20261212


def main():
    deterministic = table(OUTPUT / "utilization_portfolios.csv")
    keys = sorted({(site, ports) for row in deterministic
                   if int(row["budget_tl"]) == BUDGET and int(row["sites"]) > 0
                   for site, ports in zip(row["site_ids"].split("|"), row["added_ports"].split("|"))})
    original = {(r["site_id"], r["added_ports"]): r for r in table(OUTPUT / "site_scenarios.csv")
                if r["scenario"] == "reference"}
    finalists = [original[key] for key in keys]
    choices = [()]
    max_sites = int(BUDGET // (.8 * min(int(r["capex_tl"]) for r in finalists)))
    for count in range(1, max_sites + 1):
        for plan in combinations(finalists, count):
            if (len({r["site_id"] for r in plan}) == count
                    and len({(r["latitude"], r["longitude"]) for r in plan}) == count
                    and .8 * sum(int(r["capex_tl"]) for r in plan) <= BUDGET):
                choices.append(plan)
    capex = np.array([sum(int(r["capex_tl"]) for r in plan) for plan in choices])
    fixed = np.array([sum(int(r["annual_fixed_tl"]) for r in plan) for plan in choices])
    markets = {r: Market(capacity_case=r, symmetric_attraction=True) for r in REGIMES}
    # Independent latent factors enter several marginals. Coefficients are stress assumptions.
    generator = np.random.default_rng(SEED)
    factors = generator.standard_normal((DRAWS, 8))
    mixed = np.column_stack((
        .6*factors[:, 0] + .8*factors[:, 2], .65*factors[:, 1] + np.sqrt(1-.65**2)*factors[:, 3],
        .6*factors[:, 0] + .8*factors[:, 4], .65*factors[:, 0] + np.sqrt(1-.65**2)*factors[:, 5],
        -.45*factors[:, 0] + np.sqrt(1-.45**2)*factors[:, 6], factors[:, 7],
    ))
    ranges = ((2, 4, 6), (.8, 1, 1.35), (900, 1750, 2400), (.65, 1, 1.45), (32, 36.1, 60), (.087, .20, .38))
    parameters = np.column_stack([
        triang.ppf(norm.cdf(mixed[:, i]), (mode-low)/(high-low), loc=low, scale=high-low)
        for i, (low, mode, high) in enumerate(ranges)
    ])
    values = np.full((DRAWS, len(choices)), -np.inf)
    for index, (margin, multiplier, local, transit, minutes, cap) in enumerate(parameters):
        market = markets[REGIMES[index % 2]]
        case = "reference" if index % 4 < 2 else "exclude_route_endpoints"
        settings = dict(market.settings["reference"], local_daily_sessions=local, transit_multiplier=transit,
                        minutes_per_session=round(minutes, 1), utilization_cap=cap)
        for j, plan in enumerate(choices):
            if capex[j] * multiplier <= BUDGET:
                daily = sum(market.flows(plan, case, settings))
                values[index, j] = REAL_ANNUITY * (daily * 365 * ENERGY_PER_SESSION * margin - fixed[j]) - capex[j]*multiplier
    hindsight = values.max(axis=1)
    regret = np.max(hindsight[:, None] - values, axis=0)
    winner = int(np.argmin(regret))
    summary = [
        dict(policy="reoptimized_by_draw", sites="", percent_positive=round(100*np.mean(hindsight > 0), 2),
             mean_npv_tl=round(hindsight.mean()), max_regret_tl=0),
        dict(policy="minimax_regret_fixed", sites="|".join(r["site_id"] for r in choices[winner]),
             percent_positive=round(100*np.mean(values[:, winner] > 0), 2),
             mean_npv_tl=round(values[:, winner].mean()), max_regret_tl=round(regret[winner])),
        dict(policy="always_defer", sites="", percent_positive=0, mean_npv_tl=0,
             max_regret_tl=round(hindsight.max())),
    ]
    for row in summary:
        row.update(draws=DRAWS, seed=SEED, budget_tl=BUDGET, finalist_designs=len(finalists), candidate_plans=len(choices))
    write_csv("utilization_policy_risk", summary)
    write_csv("utilization_policy_shortlist", [dict(site_id=s, added_ports=p) for s,p in keys])


if __name__ == "__main__":
    main()
