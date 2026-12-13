"""Discounted utilization paths and break-even surface for the reference retrofit."""
import numpy as np
from scipy.optimize import brentq

from investment_screen import ENERGY_PER_SESSION, REAL_ANNUITY, REAL_DISCOUNT, YEARS, write_csv
from population import INPUT, table
from utilization import NATIONAL


def main():
    design = next(r for r in table(INPUT / "designs.csv") if (r["kind"], r["added_ports"]) == ("upgrade", "2"))
    capital, fixed = int(design["capex_tl"]), int(design["annual_fixed_tl"])
    energy = 2 * 1440 / 36.1 * 365 * ENERGY_PER_SESSION
    discount = (1 + REAL_DISCOUNT) ** -np.arange(1, YEARS + 1, dtype=float)

    def value(utilization, margin):
        return (np.asarray(utilization) * energy * margin - fixed) @ discount - capital

    rows, years = [], []
    for growth in (0, .10, .15, .20):
        path = np.minimum(.30, NATIONAL * (1 + growth) ** np.arange(YEARS))
        rows.append(dict(growth_pct=100 * growth, initial_pct=round(100 * path[0], 4),
                         year10_pct=round(100 * path[-1], 4), npv_tl=round(value(path, 4))))
        years.extend(dict(growth_pct=100 * growth, year=i, utilization_pct=round(100 * u, 5))
                     for i, u in enumerate(path, 1))

    def growth_threshold(margin):
        ceiling = np.r_[NATIONAL, np.full(YEARS - 1, .30)]
        maximum = value(ceiling, margin)
        if maximum < 0:
            return "", maximum
        if value(np.full(YEARS, NATIONAL), margin) >= 0:
            return 0, maximum
        fast = .30 / NATIONAL - 1
        rate = brentq(lambda g: value(np.minimum(.30, NATIONAL * (1 + g) ** np.arange(YEARS)), margin),
                      0, fast)
        return 100 * rate, maximum

    thresholds = []
    for margin in (4, 5, 6):
        growth, ceiling = growth_threshold(margin)
        thresholds.append(dict(margin_tl_kwh=margin, growth_threshold_pct=round(growth, 4) if growth != "" else "",
                               npv_instant_year2_ceiling_tl=round(ceiling)))

    surface = []
    for u in sorted({NATIONAL, .128, .20, .25, .30, *np.linspace(.05, .45, 81)}):
        m = (fixed + capital / REAL_ANNUITY) / (u * energy)
        if not np.isclose(value(np.full(YEARS, u), m), 0, atol=1e-6):
            raise ValueError("Break-even surface does not reproduce zero NPV")
        surface.append(dict(utilization_pct=round(100 * u, 5), break_even_margin_tl_kwh=round(m, 5),
                            npv_at_4_tl=round(value(np.full(YEARS, u), 4))))
    write_csv("dynamic_utilization", rows)
    write_csv("dynamic_utilization_years", years)
    write_csv("dynamic_growth_threshold", thresholds)
    write_csv("utilization_margin_frontier", surface)


if __name__ == "__main__":
    main()
