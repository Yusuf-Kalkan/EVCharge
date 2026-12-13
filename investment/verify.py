"""Check that frozen outputs reconcile across population, demand and finances."""
import math

from investment_screen import ENERGY_PER_SESSION, OUTPUT, REAL_ANNUITY
from population import INPUT, table


def main():
    results = table(OUTPUT / "site_scenarios.csv")
    scenarios = {row["scenario"]: row for row in table(INPUT / "scenarios.csv")}
    keys = {(r["site_id"], r["added_ports"], r["scenario"]) for r in results}
    assert len(keys) == len(results)
    assert all(sum(r["scenario"] == case for r in results) == len(results) // len(scenarios)
               for case in scenarios)

    for row in results:
        local, transit, total = (float(row[k]) for k in
                                ("increment_local_day", "increment_transit_day", "increment_total_day"))
        assert abs(local + transit - total) <= 0.00002
        cost, fixed, npv = (float(row[k]) for k in ("capex_tl", "annual_fixed_tl", "npv_tl"))
        contribution = ENERGY_PER_SESSION * float(scenarios[row["scenario"]]["margin_tl_kwh"])
        assert abs(REAL_ANNUITY * (total * 365 * contribution - fixed) - cost - npv) < 4
        assert math.isclose((fixed + cost / REAL_ANNUITY) / (365 * contribution),
                            float(row["breakeven_incremental_daily_sessions"]), abs_tol=.0051)

    for winner in table(OUTPUT / "scenario_winners.csv"):
        comparable = [int(row["npv_tl"]) for row in results
                      if row["scenario"] == winner["scenario"]
                      and row["same_coordinates_as_other_dc"] == "False"
                      and int(row["capex_tl"]) <= int(winner["budget_tl"])]
        assert int(winner["npv_tl"]) == max(comparable)
        assert (int(winner["npv_tl"]) > 0) == (winner["build_beats_no_build"] == "True")
    districts = table(OUTPUT / "district_calibration.csv")
    assert len(districts) == 19 and sum(int(d["adnks"]) for d in districts) == 2777677
    assert abs(sum(float(d["worldpop"]) for d in districts) - 2701671) < 2
    assert len(table(OUTPUT / "robust_coverage_replay.csv")) == 24
    print(f"Verified {len(results):,} rows, the financial winners, and both population controls.")


if __name__ == "__main__":
    main()
