"""Conditional risk and one-factor stresses for the 9m-TL reference portfolio."""
import numpy as np

from investment_screen import ENERGY_PER_SESSION, OUTPUT, REAL_ANNUITY, REAL_DISCOUNT, YEARS, write_csv
from population import table
from portfolio import Market

SEED = 20261212
DRAWS = 1024


def main():
    reference = next(r for r in table(OUTPUT / "portfolio_decisions.csv")
                     if r["scenario"] == "reference" and r["budget_tl"] == "9000000")
    keys = set(zip(reference["site_ids"].split("|"), reference["added_ports"].split("|")))
    plan = [r for r in table(OUTPUT / "site_scenarios.csv")
            if r["scenario"] == "reference" and (r["site_id"], r["added_ports"]) in keys]
    market = Market()
    base = market.settings["reference"]
    capex = int(reference["capex_tl"])
    fixed = sum(int(r["annual_fixed_tl"]) for r in plan)

    def npv(config, margin=4, capex_scale=1, fixed_scale=1, network=market,
            case="reference", growth=0, competition=0, ramp=False, renewal_share=0):
        sessions = sum(network.flows(plan, case, config))
        annual_volume = sessions * 365 * ENERGY_PER_SESSION
        if not any((growth, competition, ramp, renewal_share)):
            return REAL_ANNUITY * (annual_volume * margin - fixed * fixed_scale) - capex * capex_scale
        pv = 0
        for year in range(1, YEARS + 1):
            demand_scale = (1 + growth) ** (year - 1) * (1 - competition) ** (year - 1)
            demand_scale *= (0.65 if year == 1 else 0.85 if year == 2 else 1) if ramp else 1
            adjusted = dict(config,
                            local_daily_sessions=float(config["local_daily_sessions"]) * demand_scale,
                            transit_multiplier=float(config["transit_multiplier"]) * demand_scale)
            annual_volume = sum(network.flows(plan, case, adjusted)) * 365 * ENERGY_PER_SESSION
            renewal = renewal_share * capex * capex_scale if year == 7 else 0
            pv += (annual_volume * margin - fixed * fixed_scale - renewal) / (1 + REAL_DISCOUNT) ** year
        return pv - capex * capex_scale

    tornado = []
    for name, low, high in (("margin", 2, 6), ("capex_scale", .8, 1.35), ("fixed_scale", .85, 1.25),
                            ("local_daily_sessions", 900, 2400), ("transit_multiplier", .65, 1.45),
                            ("minutes_per_session", 32, 60), ("availability", .90, .98)):
        if name in base and name not in ("margin", "capex_scale", "fixed_scale"):
            values = [npv(dict(base, **{name: limit})) for limit in (low, high)]
        else:
            values = [npv(base, **{name: limit}) for limit in (low, high)]
        tornado.append(dict(parameter=name, low=low, high=high,
                            npv_low_tl=round(values[0]), npv_high_tl=round(values[1])))
    write_csv("portfolio_tornado", tornado)

    behavior = []
    for name, nominal in (("radius", 10), ("decay", 2.5), ("exponent", .5),
                          ("detour_decay", 240), ("fallback", .18), ("peak", 1)):
        for multiplier in (.5, 1.5):
            value = nominal * multiplier
            network = Market(**{name: value})
            for case in ("reference", "exclude_route_endpoints"):
                behavior.append(dict(parameter=name, value=value, multiplier=multiplier, scenario=case,
                                     npv_tl=round(npv(base, network=network, case=case))))
    write_csv("portfolio_behavior", behavior)

    operating = []
    for name, options in (
        ("reference", {}), ("ramp_and_renewal", dict(ramp=True, renewal_share=.25)),
        ("growth", dict(growth=.08, ramp=True, renewal_share=.25)),
        ("growth_and_competition", dict(growth=.08, competition=.10, ramp=True, renewal_share=.25)),
    ):
        operating.append(dict(operating_case=name, npv_tl=round(npv(base, **options))))
    write_csv("portfolio_operating_paths", operating)

    # Marginal follow-on capacity at the best reference single-site investment.
    ledger = table(OUTPUT / "site_scenarios.csv")
    site = max((r for r in ledger if r["scenario"] == "reference"),
               key=lambda r: int(r["npv_tl"]))["site_id"]
    years_left = 7
    remaining_factor = sum((1 + REAL_DISCOUNT) ** -t for t in range(1, years_left + 1))
    staging = []
    for case in ("reference", "exclude_route_endpoints", "downside", "upside"):
        lookup = {int(r["added_ports"]): r for r in ledger if r["scenario"] == case and r["site_id"] == site}
        small, large = lookup[2], lookup[4]
        marginal_capex = int(large["capex_tl"]) - int(small["capex_tl"])
        marginal_fixed = int(large["annual_fixed_tl"]) - int(small["annual_fixed_tl"])
        unit = ENERGY_PER_SESSION * float(market.settings[case]["margin_tl_kwh"])
        sessions = float(large["increment_total_day"]) - float(small["increment_total_day"])
        threshold = (marginal_fixed + marginal_capex / remaining_factor) / (365 * unit)
        year3_value = remaining_factor * (365 * unit * sessions - marginal_fixed) - marginal_capex
        staging.append(dict(scenario=case, site_id=site, years_remaining=years_left,
                            marginal_capex_tl=marginal_capex, marginal_fixed_tl_per_year=marginal_fixed,
                            model_added_daily_sessions=round(sessions, 2),
                            trigger_daily_sessions=round(threshold, 2),
                            npv_at_expansion_date_tl=round(year3_value)))
    write_csv("portfolio_staging_trigger", staging)

    rng = np.random.default_rng(SEED)
    ranges = ((2, 4, 6), (.8, 1, 1.35), (.85, 1, 1.25), (900, 1750, 2400),
              (.65, 1, 1.45), (32, 36.1, 60), (.90, .96, .98))
    samples = zip(*(rng.triangular(*values, DRAWS) for values in ranges))
    all_npv = {case: [] for case in ("reference", "exclude_route_endpoints")}
    for margin, capex_scale, fixed_scale, local, transit, minutes, availability in samples:
        config = dict(base, local_daily_sessions=local, transit_multiplier=transit,
                      minutes_per_session=minutes, availability=availability)
        # The Erlang lookup cache uses rounded durations to avoid redundant solves.
        config["minutes_per_session"] = round(minutes, 1)
        for case, values in all_npv.items():
            values.append(npv(config, margin, capex_scale, fixed_scale, case=case))
    summary = []
    for case, values in all_npv.items():
        distribution = np.array(values)
        p05, p50, p95 = np.quantile(distribution, [.05, .50, .95])
        summary.append(dict(scenario=case, draws=DRAWS, seed=SEED,
                            conditional_positive_share=round(float(np.mean(distribution > 0)), 5),
                            p05_tl=round(p05), median_tl=round(p50), p95_tl=round(p95)))
    write_csv("portfolio_monte_carlo", summary)


if __name__ == "__main__":
    main()
