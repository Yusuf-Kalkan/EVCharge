"""Demonstrate EVCharge model primitives without the Antalya study archive."""
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csc_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "investment")]

from corridor.joint.flow import allocate, throughput
from extended import Scenario, solve_nominal, solve_robust
from portfolio import finance


def main():
    weights = np.array([9.0, 8.0, 7.0])
    cases = [
        Scenario(3, csc_matrix([[1, 0], [1, 0], [0, 1]]), weights, 0.0),
        Scenario(8, csc_matrix([[1, 1], [0, 1], [0, 1]]), weights, 0.0),
    ]
    budget = 1
    optima = [solve_nominal(case, budget)[1] for case in cases]
    sites, worst_retained, _ = solve_robust(cases, optima, budget)
    print(f"Coverage: radius-specific optima {optima}")
    print(f"Robust coverage: site {int(sites[0]) + 1}, worst retention {worst_retained:.1%}")

    capacity = throughput(ports=2, minutes=30)
    served, _ = allocate([2500, 2500], [{0}, {0}], {0: capacity}, [0, 1])
    print(f"Corridor: two routes share one charging group, {served / 1000:.3f} of 5 vehicles/hour served")

    for daily in (8, 24):
        result = finance(capex=3_200_000, fixed=380_000, daily=daily, margin=4, ports=2, service_minutes=36.1)
        value = float(result["npv_tl"])
        decision = "invest" if value > 0 else "defer"
        print(f"Finance: {daily} incremental sessions/day, NPV {value:,.0f} TL ({decision})")


if __name__ == "__main__":
    main()
