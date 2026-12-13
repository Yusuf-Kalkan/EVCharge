"""Cost-constrained maximum coverage with independently checked LP bounds."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from evcover.geometry import coverage, xyz

ROOT = Path(__file__).resolve().parent


def record_points(records):
    return xyz([(float(p["latitude"]), float(p["longitude"])) for p in records])


def within(a, b, km):
    return coverage(a, b, km).toarray().astype(bool)


def data(radius, threshold, setback, records=None):
    with (ROOT / "data/antalya_demand_2025.csv").open(encoding="utf-8", newline="") as handle:
        cells = list(csv.DictReader(handle))
    if records is None:
        records = json.loads((ROOT / "data/evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
    existing = [r for r in records if r["power_kw"] >= threshold]
    lower = [r for r in records if r["power_kw"] < threshold]
    close = within(record_points(lower), record_points(existing), setback).any(axis=1) if setback else np.zeros(len(lower), bool)
    candidates, seen = [], set()
    for row, excluded in zip(lower, close):
        position = row["latitude"], row["longitude"]
        if not excluded and position not in seen:
            candidates.append(row)
            seen.add(position)
    coordinates = record_points(cells)
    w = np.array([float(c["population_estimate"]) for c in cells])
    covered = within(coordinates, record_points(existing), radius).any(axis=1)
    uncovered = ~covered & (w > 0)
    matrix = within(coordinates[uncovered], record_points(candidates), radius)
    valid = matrix.any(axis=1)
    return candidates, matrix[valid], w[uncovered][valid], {
        "existing": len(existing), "candidates": len(candidates),
        "cells": len(cells), "zero_weight_cells": int((w == 0).sum()),
        "uncovered_positive_cells": int(uncovered.sum()), "baseline_pct": float(100*w[covered].sum()/w.sum())
    }


def compress(matrix, weights):
    """Aggregate positive weighted cells with identical site neighborhoods."""
    unique, reverse = np.unique(matrix, axis=0, return_inverse=True)
    return unique, np.bincount(reverse, weights=weights)


def gain(matrix, weights, picked):
    return float(weights @ matrix[:, list(picked)].any(axis=1))


def heuristic(matrix, w, c, budget, *, density):
    remaining = np.ones(matrix.shape[0], dtype=bool)
    unused = set(range(matrix.shape[1]))
    chosen = []
    while unused:
        allowed = [j for j in sorted(unused) if c[j] <= budget]
        if not allowed:
            break
        marginals = w[remaining] @ matrix[remaining][:, allowed]
        ranks = marginals / c[allowed] if density else marginals
        position = int(np.argmax(ranks))
        if marginals[position] <= 0:
            break
        j = allowed[position]
        chosen.append(j)
        unused.remove(j)
        remaining &= ~matrix[:, j]
        budget -= c[j]
    return tuple(chosen)


def lp_relaxation(a, w, costs, budget):
    """Solve the explicit LP by primal simplex (all origin slacks feasible)."""
    n, m = a.shape
    width = n + m
    rhs = np.r_[np.zeros(n), budget, np.ones(width)]
    constraints = np.block([
        [-a.astype(float), np.eye(n)],
        [costs.reshape(1, -1), np.zeros((1, n))],
        [np.eye(width)[:, :m], np.eye(width)[:, m:]],
    ])
    rows = len(rhs)
    c = np.r_[np.zeros(m), w / w.sum()]
    tableau = np.zeros((rows + 1, width + rows + 1))
    tableau[:-1, :width] = constraints
    tableau[:-1, width:-1] = np.eye(rows)
    tableau[:-1, -1] = rhs
    tableau[-1, :width] = -c
    basis = np.arange(width, width + rows)
    for pivots in range(50_000):
        reduced = tableau[-1, :-1]
        entries = np.flatnonzero(reduced < -1e-10)
        if entries.size == 0:
            break
        entering = entries[0]
        column = tableau[:-1, entering]
        eligible = np.flatnonzero(column > 1e-10)
        if eligible.size == 0:
            raise RuntimeError("Unexpected unbounded LP.")
        ratios = np.maximum(tableau[eligible, -1], 0) / column[eligible]
        tied = eligible[np.isclose(ratios, ratios.min(), atol=1e-10, rtol=0)]
        leaving = tied[np.argmin(basis[tied])]
        tableau[leaving] /= tableau[leaving, entering]
        correction = tableau[:, entering].copy()
        correction[leaving] = 0
        tableau -= correction[:, None] * tableau[leaving]
        basis[leaving] = entering
    else:
        raise RuntimeError("LP iteration limit.")
    solution = np.zeros(width + rows)
    solution[basis] = tableau[:-1, -1]
    x = solution[:width]
    dual = tableau[-1, width:-1]
    value = float(rhs @ dual)
    if (np.max(constraints @ x - rhs) > 1e-7 or np.min(x) < -1e-7
            or np.min(dual) < -1e-7 or np.max(c - constraints.T @ dual) > 1e-7
            or abs(value - c @ x) > 1e-7):
        raise RuntimeError("LP primal-dual certificate failed.")
    fractional = int(np.sum((x[:m] > 1e-7) & (x[:m] < 1 - 1e-7)))
    return value*w.sum(), fractional, pivots


def solve_budget_branch_bound(a, w, costs, budget, initial, lp_bound=None):
    """Branch on site selection with a fractional-knapsack upper bound."""
    density_order = sorted(range(a.shape[1]), key=lambda j: (-float(w @ a[:, j])/costs[j], j))
    kept = []
    for j in density_order:
        if a[:, j].any() and costs[j] <= budget and not any(
            costs[q] <= costs[j] and np.all(~a[:, j] | a[:, q]) for q in kept
        ):
            kept.append(j)
    ca = a[:, kept].T
    cc = costs[kept]
    best = initial
    value = gain(a, w, initial)
    nodes = 0
    tolerance = 1e-6

    def visit(i, left, remaining, score, picks):
        nonlocal best, value, nodes
        nodes += 1
        if score > value + tolerance:
            best, value = tuple(kept[p] for p in picks), score
        if i == len(cc) or left <= 0:
            return
        eligible = np.flatnonzero(cc[i:] <= left) + i
        if not eligible.size:
            return
        marginal = ca[eligible] @ remaining
        density = marginal / cc[eligible]
        available = left
        upper = 0.
        for p in np.argsort(-density):
            used = min(available, cc[eligible[p]])
            upper += used*density[p]
            available -= used
            if available <= 0:
                break
        if min(upper, remaining.sum()) + score <= value + tolerance:
            return
        if cc[i] <= left:
            addition = float(ca[i] @ remaining)
            if addition > 0:
                visit(i+1, left-cc[i], remaining*~ca[i], score+addition, (*picks, i))
        visit(i+1, left, remaining, score, picks)

    if lp_bound is None or lp_bound > value + tolerance:
        visit(0, budget, w.copy(), 0., ())
    assert sum(costs[list(best)]) <= budget
    if lp_bound is not None and value > lp_bound + tolerance:
        raise RuntimeError("Integer objective exceeds the LP upper bound.")
    return best, value, nodes, len(kept)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def compare(a, w, costs, budget):
    raw = heuristic(a, w, costs, budget, density=False)
    ratio = heuristic(a, w, costs, budget, density=True)
    legal_sites = [(j,) for j,c in enumerate(costs) if c <= budget]
    best = max([raw, ratio, *legal_sites], key=lambda picks: gain(a, w, picks))
    started = perf_counter()
    upper, fractionals, iterations = lp_relaxation(a, w, costs, budget)
    lp_seconds = perf_counter() - started
    started = perf_counter()
    pick, optimum, nodes, kept = solve_budget_branch_bound(a, w, costs, budget, best, upper)
    return pick, dict(budget=budget, optimum=optimum,
                      absolute_greedy=gain(a,w,raw), density_greedy=gain(a,w,ratio),
                      best_simple=gain(a,w,best), lp_upper_bound=upper,
                      lp_gap_pct=100*(upper-optimum)/optimum,
                      density_gap_pct=100*(optimum-gain(a,w,ratio))/optimum,
                      best_simple_gap_pct=100*(optimum-gain(a,w,best))/optimum,
                      fractional_x=fractionals, lp_pivots=iterations, lp_seconds=lp_seconds,
                      search_nodes=nodes, search_seconds=perf_counter()-started,
                      useful_undominated_sites=kept, selected_cost=int(sum(costs[list(pick)])))


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    detail, sites, structure = [], [], []
    for radius in (3, 5, 8):
        candidates, raw, weights, meta = data(radius, 150, .25)
        a, w = compress(raw, weights)
        assert math.isclose(w.sum(), weights.sum())
        structure.append(dict(radius_km=radius, **meta, reachable_cells=len(weights),
                              distinct_neighborhoods=len(w), compression_pct=100*(1-len(w)/len(weights)),
                              links_before=int(raw.sum()), links_after=int(a.sum())))
        for scenario, costs, budgets in (
            ("site_count", np.ones(len(candidates), dtype=int), range(1, 21) if radius == 5 else [3, 5, 10]),
            ("upgrade_effort", np.array([1+math.ceil((150-r["power_kw"])/30) for r in candidates]), range(4,25,2)),
            *((f"effort_step_{step}", np.array([1+math.ceil((150-r["power_kw"])/step) for r in candidates]), [8, 12, 16, 20])
              for step in (20, 50) if radius == 5),
        ):
            for budget in budgets:
                pick, row = compare(a, w, costs, budget)
                detail.append(dict(radius_km=radius, scenario=scenario, **row))
                for j in pick:
                    sites.append(dict(radius_km=radius, scenario=scenario, budget=budget,
                                      cost=int(costs[j]), **candidates[j]))
                print(radius, scenario, budget, round(row["best_simple_gap_pct"], 3), flush=True)
    write_csv(out/"solutions.csv", detail)
    write_csv(out/"selected_sites.csv", sites)
    write_csv(out/"compression.csv", structure)


def benchmark_compression(out):
    """Compare one run of each LP representation at 5 km and effort budget 12."""
    candidates, raw, weights, _ = data(5, 150, .25)
    costs = np.array([1+math.ceil((150-r["power_kw"])/30) for r in candidates])
    results = []
    for label, a, w in (("aggregated", *compress(raw, weights)), ("unaggregated", raw, weights)):
        started = perf_counter()
        upper, fractional, pivots = lp_relaxation(a,w,costs,12)
        results.append(dict(representation=label, rows=len(w), upper=upper,
                            fractional_site_decisions=fractional, pivots=pivots,
                            elapsed_seconds=perf_counter()-started))
    if not math.isclose(results[0]["upper"], results[1]["upper"], rel_tol=1e-10):
        raise RuntimeError("Compression altered the LP objective.")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"compression_benchmark.csv", results)
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark_compression(args.out)
    else:
        run(args.out)
