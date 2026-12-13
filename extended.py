"""Reproduce the robust and validation experiments using the frozen inputs."""
import argparse
import csv
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_diag, csc_matrix, eye, hstack, vstack
from scipy.spatial import cKDTree

from run import ROOT, BUDGETS, RADII, REPS, SEED, chord, coverage, csvout, solve_cardinality_milp, greedy
from run import points, prep, station_data, union, xyz


@dataclass
class Scenario:
    radius: int
    matrix: csc_matrix
    weights: np.ndarray
    baseline: float

    def gain(self, indices):
        return float(self.weights @ union(self.matrix, indices))


def load_demand():
    with (ROOT / "data/antalya_demand_2025.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len({row["demand_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate demand identifiers.")
    xy = np.array([(float(row["latitude"]), float(row["longitude"])) for row in rows])
    weights = np.array([float(row["population_estimate"]) for row in rows])
    if not np.isfinite(xy).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Invalid demand data.")
    active = weights > 0
    if not active.any():
        raise ValueError("No positive population weight.")
    return xy[active], weights[active], int((~active).sum())


def scenarios(demand, weights, existing, candidates, radii):
    distance = (cKDTree(points(existing)).query(demand)[0]
                if existing else np.full(len(demand), np.inf))
    sites = points(candidates) if candidates else np.empty((0, 3))
    values = {}
    for radius in radii:
        existing_mask = distance <= chord(radius)
        uncovered = ~existing_mask
        values[radius] = Scenario(radius, coverage(demand[uncovered], sites, radius),
                                  weights[uncovered], float(weights[existing_mask].sum()))
    return values


def solve_nominal(scenario, budget, required_group=None):
    picks, result, seconds = solve_cardinality_milp(scenario.matrix, scenario.weights, budget, required_group)
    if result.status != 0 or result.mip_gap > 1e-7:
        raise RuntimeError(f"Nominal certificate missing at {scenario.radius} km: {result.message}")
    return picks, scenario.gain(picks), seconds


def solve_robust(scenarios, optima, budget, required_group=None):
    """Maximize the minimum fraction of scenario-specific optimal gain."""
    if len(scenarios) != len(optima) or any(v <= 0 for v in optima):
        raise ValueError("Each scenario needs a positive reference optimum.")
    n_sites = scenarios[0].matrix.shape[1]
    influence = []
    normalized = []
    for scenario, optimum in zip(scenarios, optima):
        active = (scenario.matrix.getnnz(axis=1) > 0) & (scenario.weights > 0)
        influence.append(scenario.matrix[active])
        normalized.append(scenario.weights[active] / optimum)

    n_cells = sum(map(len, normalized))
    # Variables in order: shared site decisions, scenario coverage, minimum ratio.
    cover = hstack((-vstack(influence), eye(n_cells), csc_matrix((n_cells, 1))))
    ratios = hstack((csc_matrix((len(optima), n_sites)),
                    block_diag([-v.reshape(1, -1) for v in normalized]),
                    np.ones((len(optima), 1))))
    count = hstack((np.ones((1, n_sites)), csc_matrix((1, n_cells + 1))))
    constraints = [LinearConstraint(vstack((cover, ratios)).tocsc(), -np.inf, 0),
                   LinearConstraint(count.tocsc(), budget, budget)]
    if required_group is not None:
        quota = csc_matrix(np.r_[required_group, np.zeros(n_cells + 1)].reshape(1, -1))
        constraints.append(LinearConstraint(quota, 1, np.inf))
    cost = np.zeros(n_sites + n_cells + 1)
    cost[-1] = -1
    integrality = np.zeros(len(cost), dtype=int)
    integrality[:n_sites] = 1
    started = time.perf_counter()
    result = milp(cost, integrality=integrality, bounds=Bounds(0, 1),
                  constraints=constraints, options={"mip_rel_gap": 1e-8, "time_limit": 60})
    seconds = time.perf_counter() - started
    if result.status != 0 or result.mip_gap > 1e-8:
        raise RuntimeError(f"Robust MILP failed certification: {result.message}")
    picks = np.flatnonzero(result.x[:n_sites] > .5)
    ratio = min(s.gain(picks) / v for s, v in zip(scenarios, optima))
    if len(picks) != budget or not np.isclose(ratio, -result.fun, atol=1e-7, rtol=0):
        raise RuntimeError("Returned sites fail the direct robustness check.")
    return picks, ratio, seconds


def solve_single_upgrade_loss(case, nominal, optimum, budget):
    """Maximize coverage surviving loss of any one selected upgrade."""
    pending = [case]
    known = set()
    picks = nominal
    upper = optimum
    while True:
        loss, surviving = min(
            ((int(j), case.gain([i for i in picks if i != j])) for j in picks),
            key=lambda item: item[1],
        )
        if np.isclose(surviving, upper, atol=.002, rtol=0):
            return picks, surviving, len(known)
        if loss in known:
            raise RuntimeError("Outage scenario separation did not converge.")
        known.add(loss)
        available = np.ones(case.matrix.shape[1])
        available[loss] = 0
        pending.append(replace(case, matrix=case.matrix.multiply(available).tocsc()))
        picks, ratio, _ = solve_robust(pending, [optimum] * len(pending), budget)
        upper = ratio * optimum


def robust_heuristic(cases, optima, nominal_plans, budget):
    """Improve the best nominal warm start through one-for-one site exchanges."""
    n_sites = cases[0].matrix.shape[1]

    def value(picks):
        ratios = [s.gain(picks) / v for s, v in zip(cases, optima)]
        return round(min(ratios), 12), round(float(np.mean(ratios)), 12)

    selected = tuple(sorted(max(nominal_plans, key=value)))
    score = value(selected)
    while True:
        best_score, best_plan = score, selected
        spare = set(range(n_sites)) - set(selected)
        for position in range(budget):
            kept = selected[:position] + selected[position + 1:]
            for j in sorted(spare):
                trial = tuple(sorted((*kept, j)))
                candidate_score = value(trial)
                if candidate_score > best_score:
                    best_score, best_plan = candidate_score, trial
        if best_plan == selected:
            return selected
        selected, score = best_plan, best_score


def experiment(out, replay=None):
    out.mkdir(parents=True, exist_ok=True)
    rows, source = station_data()
    if len({row["station_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate station identifiers.")
    xy, weights, zero_cells = load_demand()
    demand = xyz(xy)
    total = float(weights.sum())
    existing, candidates = prep(rows)
    radius_values = tuple(range(3, 9))
    cases = scenarios(demand, weights, existing, candidates, radius_values)
    core = [cases[radius] for radius in RADII]
    nominal, baseline_rows = {}, []
    for k in BUDGETS:
        for radius, case in cases.items():
            nominal[radius, k] = solve_nominal(case, k)
            if radius not in RADII:
                continue
            picks, gain, seconds = nominal[radius, k]
            standalone = np.asarray(case.matrix.T @ case.weights).ravel()
            ranked = np.argsort(-standalone, kind="stable")[:k]
            useful = np.flatnonzero(standalone > 0)
            rng = np.random.default_rng(np.random.SeedSequence([SEED, radius, k]))
            random_all = [case.gain(rng.choice(len(candidates), k, replace=False)) for _ in range(REPS)]
            rng = np.random.default_rng(np.random.SeedSequence([SEED, radius, k]))
            random_useful = [case.gain(rng.choice(useful, k, replace=False)) for _ in range(REPS)]
            baseline_rows.append(dict(radius_km=radius, budget=k, baseline_pct=100*case.baseline/total,
                                      useful_candidates=len(useful), milp_gain=gain,
                                      greedy_gain=case.gain(greedy(case.matrix, case.weights, k)),
                                      top_k_gain=case.gain(ranked), random_all_mean=np.mean(random_all),
                                      random_useful_mean=np.mean(random_useful), milp_s=seconds))

    robust_plans, robust_rows, best_sites, cross_rows, outage = {}, [], [], [], []
    for k in BUDGETS:
        reference = [nominal[radius, k][1] for radius in RADII]
        nominal_picks = [nominal[radius, k][0] for radius in RADII]
        picks, ratio, seconds = solve_robust(core, reference, k)
        local = robust_heuristic(core, reference, nominal_picks, k)
        robust_plans[k] = picks
        robust_rows.append(dict(budget=k, robust_worst=ratio, solve_seconds=seconds,
                                nominal_5km_worst=min(s.gain(nominal_picks[1])/v for s, v in zip(core, reference)),
                                exchange_worst=min(s.gain(local)/v for s, v in zip(core, reference))))
        for label, positions in zip(("nominal_3", "nominal_5", "nominal_8", "robust", "exchange"),
                                    [*nominal_picks, picks, local]):
            for j in positions:
                best_sites.append(dict(budget=k, plan=label, **candidates[j]))
            for radius, case in cases.items():
                gain = case.gain(positions)
                optimum = nominal[radius, k][1]
                cross_rows.append(dict(budget=k, plan=label, radius_km=radius,
                                       scenario_set="design" if radius in RADII else "held_out_radius",
                                       gain=gain, optimum=optimum, fraction_of_optimum=gain/optimum,
                                       total_coverage_pct=100*(case.baseline+gain)/total))
                if k == 5 and radius in RADII:
                    outcomes = [(int(j), case.gain([i for i in positions if i != j]))
                                for j in positions]
                    j, worst = min(outcomes, key=lambda item: item[1])
                    outage.append(dict(plan=label, radius_km=radius, intact_gain=gain,
                                       worst_gain=worst, worst_lost_site=candidates[j]["station_id"],
                                       fraction_retained=worst/gain if gain else None))

    n_one_picks, n_one_gain, n_one_cuts = solve_single_upgrade_loss(
        cases[5], *nominal[5, 5][:2], budget=5
    )
    for j in n_one_picks:
        best_sites.append(dict(budget=5, plan="single_upgrade_loss", **candidates[j]))
    for radius, case in cases.items():
        optimum = nominal[radius, 5][1]
        gain = case.gain(n_one_picks)
        cross_rows.append(dict(budget=5, plan="single_upgrade_loss", radius_km=radius,
                               scenario_set="design" if radius in RADII else "held_out_radius",
                               gain=gain, optimum=optimum, fraction_of_optimum=gain/optimum,
                               total_coverage_pct=100*(case.baseline+gain)/total))
        if radius in RADII:
            worst = min((case.gain([i for i in n_one_picks if i != j]), int(j))
                        for j in n_one_picks)
            outage.append(dict(plan="single_upgrade_loss", radius_km=radius, intact_gain=gain,
                               worst_gain=worst[0], worst_lost_site=candidates[worst[1]]["station_id"],
                               fraction_retained=worst[0]/gain))

    sensitivity = []
    settings = {(power, .25) for power in (120, 150, 180, 200)}
    settings.update((150, gap) for gap in (0, .5, 1))
    original_ids = {candidates[j]["station_id"] for j in robust_plans[5]}
    for power, gap in sorted(settings):
        incumbents, alternatives = prep(rows, power, gap)
        main = scenarios(demand, weights, incumbents, alternatives, (5,))[5]
        picks, gain, _ = solve_nominal(main, 5)
        selected = {alternatives[j]["station_id"] for j in picks}
        sensitivity.append(dict(power_kw=power, setback_km=gap, existing=len(incumbents),
                                candidates=len(alternatives), baseline_pct=100*main.baseline/total,
                                nominal_gain=gain, total_coverage_pct=100*(main.baseline+gain)/total,
                                overlap_with_main_robust=len(selected & original_ids)))

    for name, data in (("baselines", baseline_rows), ("robust", robust_rows),
                       ("cross_evaluation", cross_rows), ("plans", best_sites),
                       ("single_upgrade_outage", outage), ("sensitivity", sensitivity)):
        csvout(out / f"{name}.csv", data)
    metadata = dict(source_version=source["source_version"], station_rows=len(rows),
                    high_power_sites=len(existing), upgrade_candidates=len(candidates),
                    positive_population_cells=len(weights), zero_population_cells=zero_cells,
                    modeled_population=total, design_radii_km=list(RADII),
                    held_out_radii_km=sorted(set(radius_values) - set(RADII)),
                    budgets=list(BUDGETS), random_repetitions=REPS, random_seed=SEED,
                    single_loss_worst_gain=n_one_gain, single_loss_generated_scenarios=n_one_cuts)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if replay:
        snapshot = json.loads(replay.read_text(encoding="utf-8"))
        temporal_replay(out, snapshot, source["source_version"], demand, weights,
                        best_sites, total)
    for row in robust_rows:
        print(f'Budget {row["budget"]}: worst ratio {row["robust_worst"]:.4%}')


def temporal_replay(out, snapshot, training_version, demand, weights, plans, total):
    """Score frozen five-site plans against a compatible newer full inventory."""
    from datetime import datetime
    source_version = snapshot["provenance"]["source_version"]
    if datetime.fromisoformat(source_version) <= datetime.fromisoformat(training_version):
        raise ValueError("Temporal replay requires a strictly newer station snapshot.")
    rows = snapshot["records"]
    by_id = {row["station_id"]: row for row in rows}
    if not by_id or len(by_id) != len(rows):
        raise ValueError("Temporal snapshot has missing or duplicate station IDs.")
    existing, _ = prep(rows)
    output = []
    for label in ("nominal_5", "robust"):
        frozen = [p["station_id"] for p in plans if p["budget"] == 5 and p["plan"] == label]
        present = [by_id[sid] for sid in frozen if sid in by_id]
        pending = [p for p in present if p["power_kw"] < 150]
        for case in scenarios(demand, weights, existing, pending, RADII).values():
            gain = case.gain(list(range(len(pending))))
            output.append(dict(source_version=source_version, plan=label,
                               radius_km=case.radius, selected_missing=len(frozen)-len(present),
                               already_qualify=len(present)-len(pending),
                               baseline_pct=100*case.baseline/total, added_population=gain))
    csvout(out / "temporal_replay.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "extended")
    parser.add_argument("--replay", type=Path, help="A newer complete EVCharge station snapshot JSON")
    args = parser.parse_args()
    experiment(args.out, args.replay)
