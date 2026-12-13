"""Exhaustively replay adds, drops, resizes and swaps within the archived plan union."""
import csv

from model import RESULTS, Network, cost, load_capacity, load_demand, portfolio_tuple, rank_cases, read


def main():
    records = read(RESULTS / "investment_sites.csv")
    base = {int(r["site_id"]): int(r["ports"]) for r in records
            if r["budget_index"] == "100" and r["portfolio"] == "robust_search"}
    sites = {int(r["site_id"]) for r in records if r["budget_index"] == "100"}
    sites.add(18838)
    if not base:
        raise ValueError("Archived 100-index search result is missing")
    network = Network(load_capacity(), load_demand())
    cases = rank_cases(network)
    permutations = {portfolio_tuple(base)}
    for removed in [None, *base]:
        remaining = {site: n for site, n in base.items() if site != removed}
        permutations.add(portfolio_tuple(remaining))
        for target in sorted(sites):
            if removed is not None and target != removed and target in remaining:
                continue
            for ports in (2, 3, 4):
                permutations.add(portfolio_tuple(remaining | {target: ports}))
    evaluated = []
    for plan in sorted(permutations):
        spend = sum(cost(site, ports) for site, ports in plan)
        if spend <= 100 + 1e-7:
            shares = [joint / demand if demand else 0
                      for joint, _, demand, _ in (network.score(plan, *case, True) for case in cases)]
            value = .5 * (min(shares) + sum(shares) / len(shares))
            evaluated.append((value, -spend, plan))
    original = next(r for r in evaluated if r[2] == portfolio_tuple(base))
    best = max(evaluated)
    with (RESULTS / "neighborhood_audit.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_sites", "evaluated", "original_score_pct", "best_score_pct",
                         "best_cost_index", "best_plan"])
        writer.writerow([len(sites), len(evaluated), round(100 * original[0], 6),
                         round(100 * best[0], 6), -best[1],
                         "|".join(f"{site}:{ports}" for site, ports in best[2])])
    print(f"Corridor neighborhood: {len(evaluated)} feasible moves, {original[0]:.6f} -> {best[0]:.6f}")


if __name__ == "__main__":
    main()
