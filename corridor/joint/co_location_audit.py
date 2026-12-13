"""Audit nearby interventions and tied alternatives in archived portfolios."""
from collections import defaultdict
from itertools import combinations

from exact_milp import score
from model import ALL, RESULTS, ROUTES, SITES, Network, cost, km, load_capacity, load_demand, read, rank_cases, write


def main():
    network = Network(load_capacity(), load_demand())
    cases = rank_cases(network)
    plans = defaultdict(list)
    for row in read(RESULTS / "milp_sites.csv"):
        plans[int(row["budget_index"]), row["portfolio"]].append((int(row["site_id"]), int(row["ports"])))
    incumbent = tuple(sorted(plans[100, "expanded"]))
    short = tuple(sorted(plans[100, "shortlist"]))

    def evaluate(plan):
        values = [n / t for n, _, t, _ in (network.score(plan, *case, True) for case in cases)]
        return 100 * score(values)

    base, alternative = evaluate(incumbent), evaluate(short)
    capacities, _ = network.site_states(incumbent, *cases[0])
    rows = []
    for (a, na), (b, nb) in combinations(incumbent, 2):
        distance = km(SITES[a], SITES[b])
        if distance > 1:
            continue
        ga, gb = network.groups[a], network.groups[b]
        approaches = [{i for i in ALL if sid in network.possible_route[i] and
                       10000 <= network.possible_route[i][sid][1] <= ROUTES[i]["length"] - 10000}
                      for sid in (a, b)]

        def without(*sites):
            return evaluate(tuple((sid, n) for sid, n in incumbent if sid not in sites))

        rows.append(dict(site_a=a, site_b=b, ports_a=na, ports_b=nb, distance_m=round(distance * 1000, 2),
                         group_a=ga, group_b=gb, scenario_one_capacity_a_vph=capacities.get(ga, 0) / 1000,
                         scenario_one_capacity_b_vph=capacities.get(gb, 0) / 1000,
                         shared_approaches=len(approaches[0] & approaches[1]),
                         only_a_approaches=len(approaches[0] - approaches[1]),
                         only_b_approaches=len(approaches[1] - approaches[0]),
                         original_score=round(base, 8), without_a=round(without(a), 8),
                         without_b=round(without(b), 8), without_both=round(without(a, b), 8),
                         alternative_score=round(alternative, 8),
                         alternative_spend=round(sum(cost(sid, n) for sid, n in short), 6),
                         alternative_contains_both={a, b} <= set(dict(short))))
    if rows:
        write("nearby_sites_audit", rows)
    else:
        (RESULTS / "nearby_sites_audit.csv").write_text("site_a,site_b,distance_m\n", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
