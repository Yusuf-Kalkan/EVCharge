"""Occupancy-constrained re-optimization and independent financial ceilings."""
import math

from investment_screen import ENERGY_PER_SESSION, OUTPUT, REAL_ANNUITY, write_csv
from population import INPUT, table
from portfolio import Market, finance, solve

REGIMES = ("cautious_existing", "registry_upper")
EPDK_ENERGY_MWH = 68492
EPDK_SOCKETS = 21628
EPDK_SESSION_KWH = 29.33
EPDK_SESSION_HOURS = .60
EPDK_KWH_PER_DAY = EPDK_ENERGY_MWH * 1000 / EPDK_SOCKETS / 31
NATIONAL = EPDK_KWH_PER_DAY / EPDK_SESSION_KWH * EPDK_SESSION_HOURS / 24
CAPS = (("national", NATIONAL), ("uk_hpc", .128), ("stress20", .20),
        ("stress25", .25), ("stress30", .30), ("uncapped", 1))


def design_financials(rows, minutes, margin, cap):
    output = []
    for row in rows:
        added = int(row["added_ports"])
        capex, fixed = int(row["capex_tl"]), int(row["annual_fixed_tl"])
        cap_daily = added * 1440 * cap / minutes
        operating = finance(capex, fixed, cap_daily, margin, added, minutes)
        threshold = (fixed + capex / REAL_ANNUITY) / (365 * cap_daily * ENERGY_PER_SESSION)
        output.append((operating["npv_tl"], threshold))
    return output


def main():
    original = table(OUTPUT / "site_scenarios.csv")
    designs = [r for r in original if r["scenario"] == "reference"
               and r["same_coordinates_as_other_dc"] == "False"]
    views, summary, singles, arithmetic = [], [], [], []
    neutral = [dict(kind=r["kind"], added_ports=r["added_ports"],
                    capex_tl=r["capex_tl"], annual_fixed_tl=r["annual_fixed_tl"])
               for r in table(INPUT / "designs.csv")]
    for cap_name, cap in CAPS[:-1]:
        for row, (value, required_margin) in zip(neutral, design_financials(neutral, 36.1, 4, cap)):
            arithmetic.append(dict(case=cap_name, utilization_pct=round(cap * 100, 4),
                                   kind=row["kind"], added_ports=row["added_ports"],
                                   maximum_npv_tl=value, minimum_net_margin_tl_kwh=round(required_margin, 4)))
    write_csv("utilization_financial_ceiling", arithmetic)
    pricing = []
    for label, retail, temporary_months in (("illustrative_base", 13.50, 0),
                                            ("temporary_price_stress", 11.50, 3)):
        energy, loss, host, payment = 6.80, .50, 1.75, .45
        stressed_margin = retail - energy - loss - host - payment
        annualized = (4 * (12 - temporary_months) + stressed_margin * temporary_months) / 12
        for cap_name, cap in CAPS[:5]:
            base = neutral[2]
            result = design_financials([base], 36.1, annualized, cap)[0]
            pricing.append(dict(case=label, retail_ex_tax_tl_kwh=retail, grid_energy_tl_kwh=energy,
                                losses_tl_kwh=loss, host_share_tl_kwh=host, payment_tl_kwh=payment,
                                months_per_year_stressed=temporary_months, annualized_margin_tl_kwh=annualized,
                                utilization_case=cap_name, utilization_pct=round(cap*100, 4),
                                two_port_upgrade_npv_ceiling_tl=result[0]))
    write_csv("utilization_price_stress", pricing)
    for regime in REGIMES:
        market = Market(capacity_case=regime, symmetric_attraction=True)
        baseline = market.settings["reference"]
        minutes = float(baseline["minutes_per_session"])
        for endpoint_case in ("reference", "exclude_route_endpoints"):
            # Demand choice and queueing are evaluated once per case. A cap applies to the
            # site's annual net increment, so stand-alone capped ledgers can be derived exactly.
            uncapped = [market.flows((row,), endpoint_case) for row in designs]
            for cap_name, cap in CAPS:
                name = f"{regime}_{endpoint_case}_{cap_name}"
                configuration = dict(baseline, utilization_cap=cap)
                revised = []
                for row, raw in zip(designs, uncapped):
                    added = int(row["added_ports"])
                    cost, fixed = int(row["capex_tl"]), int(row["annual_fixed_tl"])
                    increment = min(raw.sum(), 1440 * added / minutes * cap)
                    value = REAL_ANNUITY * (increment * 365 * ENERGY_PER_SESSION * 4 - fixed) - cost
                    revised.append(dict(row, scenario=name, npv_tl=str(round(value))))
                    singles.append(dict(scenario=name, site_id=row["site_id"], added_ports=added,
                                        annual_avg_increment_sessions_day=round(float(increment), 6),
                                        npv_tl=round(value)))
                # Keep capacity scenarios separate from the endpoint behaviour in the evaluator.
                market.settings[endpoint_case] = configuration
                for row in revised:
                    row["scenario"] = endpoint_case
                chosen = solve(market, revised, endpoint_case)
                market.settings[endpoint_case] = baseline
                ceiling = max(a[0] for a in design_financials(designs, minutes, 4, cap))
                best_singleton = max(int(row["npv_tl"]) for row in revised)
                summary.append(dict(case=name, capacity_case=regime, endpoint_case=endpoint_case,
                                    cap_pct=round(cap * 100, 4), maximum_standalone_ceiling_npv_tl=ceiling,
                                    best_actual_singleton_npv_tl=best_singleton,
                                    matched_existing_sites=len(market.installed),
                                    modeled_matched_existing_ports=sum(market.installed.values())))
                for result in chosen:
                    result["scenario"] = name
                    views.append(dict(capacity_case=regime, endpoint_case=endpoint_case,
                                      cap_pct=round(cap * 100, 4), **result))
                    assert int(result["npv_tl"]) >= 0
                    if cap <= .25:
                        assert result["sites"] == 0
    write_csv("utilization_portfolios", views)
    write_csv("utilization_case_summary", summary)
    write_csv("utilization_singletons", singles)
    assert math.isclose(NATIONAL * 100, 8.7, abs_tol=.1)
    print(f"Utilization: {len(views)} portfolio decisions, {len(singles)} single-design checks.")


if __name__ == "__main__":
    main()
