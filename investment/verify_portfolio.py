"""Verify selected portfolio results against the independent single-site ledger."""
import math

from investment_screen import BUDGETS, ENERGY_PER_SESSION, OUTPUT, REAL_ANNUITY
from population import INPUT, table
from portfolio import CASES


def main():
    design_rows = {(r["scenario"], r["site_id"], r["added_ports"]): r
                   for r in table(OUTPUT / "site_scenarios.csv")}
    settings = {r["scenario"]: r for r in table(INPUT / "scenarios.csv")}
    decisions = table(OUTPUT / "portfolio_decisions.csv")
    assert {(r["scenario"], int(r["budget_tl"])) for r in decisions} == {
        (case, budget) for case in CASES for budget in BUDGETS
    }
    for case in CASES:
        previous = 0
        for row in sorted((r for r in decisions if r["scenario"] == case), key=lambda r: int(r["budget_tl"])):
            count = int(row["sites"])
            plan = [design_rows[(case, site, ports)] for site, ports in
                    zip(row["site_ids"].split("|"), row["added_ports"].split("|"))] if count else []
            assert len(plan) == count
            assert len({r["site_id"] for r in plan}) == count
            assert len({(r["latitude"], r["longitude"]) for r in plan}) == count
            assert not any(r["same_coordinates_as_other_dc"] == "True" for r in plan)
            capex = sum(int(r["capex_tl"]) for r in plan)
            fixed = sum(int(r["annual_fixed_tl"]) for r in plan)
            value = int(row["npv_tl"])
            assert capex == int(row["capex_tl"]) <= int(row["budget_tl"])
            assert previous <= value <= int(row["highs_separable_upper_tl"]) + count
            assert int(row["singleton_sum_npv_tl"]) == sum(int(r["npv_tl"]) for r in plan)
            assert int(row["competition_loss_tl"]) == max(0, int(row["singleton_sum_npv_tl"]) - value)
            daily = float(row["increment_local_day"]) + float(row["increment_transit_day"])
            contribution = float(settings[case]["margin_tl_kwh"]) * ENERGY_PER_SESSION
            assert math.isclose(value, REAL_ANNUITY * (365 * contribution * daily - fixed) - capex, abs_tol=30)
            previous = value
    print("Portfolio audit passed for all 12 budget/case combinations.")


if __name__ == "__main__":
    main()
