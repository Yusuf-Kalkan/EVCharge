"""Compare shared plans and generate an epsilon-constraint frontier."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_diag, csc_matrix, eye, hstack, vstack

from extended import load_demand, scenarios, solve_nominal, solve_robust
from run import ROOT, csvout, prep, station_data, xyz


def maximize_mean(cases, optima, budget, minimum=0.0):
    """Maximize uniform mean retention, optionally enforcing a per-radius floor."""
    sites = cases[0].matrix.shape[1]
    incidence, normalized = [], []
    for case, best in zip(cases, optima, strict=True):
        active = case.matrix.getnnz(axis=1) > 0
        incidence.append(case.matrix[active])
        normalized.append(case.weights[active] / best)
    n = sum(map(len, normalized))
    coverage = hstack((-vstack(incidence), eye(n)), format="csc")
    budget_row = csc_matrix(np.r_[np.ones(sites), np.zeros(n)][None, :])
    floors = hstack((csc_matrix((len(cases), sites)),
                     block_diag([w[None, :] for w in normalized])), format="csc")
    cost = np.r_[np.zeros(sites), -np.concatenate(normalized)/len(cases)]
    fit = milp(cost, integrality=np.r_[np.ones(sites), np.zeros(n)], bounds=Bounds(0, 1),
               constraints=[LinearConstraint(coverage, -np.inf, 0),
                            LinearConstraint(budget_row, budget, budget),
                            LinearConstraint(floors, minimum, np.inf)],
               options={"mip_rel_gap": 1e-9})
    if not fit.success or fit.mip_gap > 1e-9:
        raise RuntimeError(fit.message)
    picks = np.flatnonzero(fit.x[:sites] > .5)
    ratios = [case.gain(picks)/best for case, best in zip(cases, optima, strict=True)]
    if len(picks) != budget or min(ratios) + 1e-7 < minimum or abs(np.mean(ratios)+fit.fun) > 1e-7:
        raise RuntimeError("Direct mean/floor validation failed")
    return picks


def experiment():
    out = ROOT/"results/extended"
    xyz_degrees, weights, _ = load_demand()
    existing, candidates = prep(station_data()[0])
    radii = tuple(range(3, 9))
    cases = list(scenarios(xyz(xyz_degrees), weights, existing, candidates, radii).values())
    nominal = [solve_nominal(case, 5)[:2] for case in cases]
    optima = [result[1] for result in nominal]
    core = [0, 2, 5]
    core_cases, core_optima = [cases[i] for i in core], [optima[i] for i in core]
    mean = maximize_mean(core_cases, core_optima, 5)
    robust, _, _ = solve_robust(core_cases, core_optima, 5)
    all_radii, _, _ = solve_robust(cases, optima, 5)
    plans = {"nominal_3": nominal[0][0], "nominal_5": nominal[2][0], "nominal_8": nominal[5][0],
             "mean_3": mean, "robust_3": robust, "robust_6": all_radii}
    rows, selected = [], []
    for name, picks in plans.items():
        ratios = [case.gain(picks)/best for case, best in zip(cases, optima)]
        rows.append(dict(plan=name, **{f"km{r}": v for r, v in zip(radii, ratios)},
                         min_design=min(ratios[i] for i in core),
                         mean_design=np.mean([ratios[i] for i in core]), min_all=min(ratios),
                         mean_all=np.mean(ratios)))
        selected.extend(dict(plan=name, **candidates[j]) for j in picks)
    csvout(out/"plan_comparison.csv", rows)
    csvout(out/"mapped_sites.csv", selected)
    low, high = rows[3]["min_design"], rows[4]["min_design"]
    frontier = []
    for epsilon in np.linspace(low, high, 11):
        chosen = maximize_mean(core_cases, core_optima, 5, minimum=max(0, epsilon-1e-9))
        ratios = [case.gain(chosen)/best for case, best in zip(core_cases, core_optima)]
        frontier.append(dict(epsilon=epsilon, worst=min(ratios), mean=np.mean(ratios),
                             station_ids="|".join(candidates[j]["station_id"] for j in chosen)))
    csvout(out/"pareto_samples.csv", frontier)
    print(*rows, sep="\n")


if __name__ == "__main__":
    experiment()
