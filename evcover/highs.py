"""Independent sparse LP and MILP models for budgeted coverage."""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack

from depth import ROOT, data, gain, write_csv


def solve(matrix, weights, costs, budget):
    """Use raw, unaggregated coverage without custom dominance or pruning."""
    rows, sites = matrix.shape
    cover = hstack((-csc_matrix(matrix, dtype=float), eye(rows)), format="csc")
    budget_row = csc_matrix(np.r_[costs, np.zeros(rows)][None, :])
    constraints = vstack((cover, budget_row), format="csc")
    rhs = np.r_[np.zeros(rows), budget]
    objective = np.r_[np.zeros(sites), -weights]
    integrality = np.r_[np.ones(sites), np.zeros(rows)]
    relaxation = linprog(objective, A_ub=constraints, b_ub=rhs, bounds=(0, 1), method="highs")
    exact = milp(objective, integrality=integrality, bounds=Bounds(0, 1),
                 constraints=LinearConstraint(constraints, -np.inf, rhs),
                 options={"mip_rel_gap": 0})
    if not relaxation.success or not exact.success or exact.mip_gap > 1e-9:
        raise RuntimeError(f"HiGHS LP: {relaxation.message}. MILP: {exact.message}")
    chosen = np.flatnonzero(exact.x[:sites] > .5)
    if costs[chosen].sum() > budget or abs(gain(matrix, weights, chosen) + exact.fun) > 1e-5:
        raise RuntimeError("HiGHS solution failed direct feasibility/coverage check")
    return -float(relaxation.fun), -float(exact.fun), chosen, float(exact.mip_gap)


def verify(out: Path):
    with (out / "solutions.csv").open(encoding="utf-8", newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["scenario"] != "site_count"]
    with (out / "selected_sites.csv").open(encoding="utf-8", newline="") as f:
        custom = defaultdict(list)
        for row in csv.DictReader(f):
            custom[row["radius_km"], row["scenario"], row["budget"]].append(row["station_id"])
    records = []
    for radius in (3, 5, 8):
        candidates, matrix, weights, _ = data(radius, 150, .25)
        indices = {r["station_id"]: j for j, r in enumerate(candidates)}
        for row in (r for r in cases if int(r["radius_km"]) == radius):
            label = row["scenario"]
            step = 30 if label == "upgrade_effort" else int(label.rsplit("_", 1)[1])
            costs = np.array([1 + math.ceil((150-r["power_kw"])/step) for r in candidates])
            budget = int(row["budget"])
            lp, optimum, selected, gap = solve(matrix, weights, costs, budget)
            original = [indices[s] for s in custom[str(radius), label, str(budget)]]
            check = gain(matrix, weights, original)
            if costs[original].sum() > budget or abs(check - optimum) > 1e-5:
                raise RuntimeError(f"Custom plan validation failed at {(radius, label, budget)}")
            lp_diff = abs(lp-float(row["lp_upper_bound"]))
            ip_diff = abs(optimum-float(row["optimum"]))
            if max(lp_diff, ip_diff) > 1e-5:
                raise RuntimeError(f"Custom and HiGHS values differ at {(radius, label, budget)}")
            records.append(dict(radius_km=radius, scenario=label, budget=budget, lp_highs=lp,
                                milp_highs=optimum, custom_plan_gain=check, lp_abs_diff=lp_diff,
                                milp_abs_diff=ip_diff, highs_gap=gap,
                                highs_station_ids="|".join(candidates[j]["station_id"] for j in selected)))
    write_csv(out / "highs_verification.csv", records)
    print(f"HiGHS LP and MILP agree on all {len(records)} effort instances")


if __name__ == "__main__":
    verify(ROOT / "results/depth")
