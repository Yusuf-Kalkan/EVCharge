"""Replay the strongest archived MILP incumbent in independent stress tests."""
import sys
from collections import defaultdict
from itertools import product

from exact_milp import plans_at_budget
from model import RESULTS, Network, load_capacity, load_demand, read, write
from simulation import simulate

sys.path.insert(0, str(RESULTS.parents[2] / "external"))
from replay import Replay


def main():
    capacity, demand = load_capacity(), load_demand()
    candidates = [r for r in read(RESULTS / "milp_summary.csv")
                  if r["budget_index"] == "100" and r["portfolio"] in ("shortlist", "expanded")]
    winner = max(candidates, key=lambda r: (float(r["score"]), -float(r["spend"])))["portfolio"]
    plan = tuple(sorted((int(r["site_id"]), int(r["ports"])) for r in read(RESULTS / "milp_sites.csv")
                        if r["budget_index"] == "100" and r["portfolio"] == winner))
    heuristic = plans_at_budget()[100, "robust_search"]
    net = Network(capacity, demand)
    runs = []
    jobs = (("summer_weekend", "normal"), ("summer_weekend", "korkuteli_area_proxy"),
            ("holiday_departure", "coastal_road_closure"), ("holiday_return", "korkuteli_operator"),
            ("holiday_departure", "partial_port_heat"), ("neutral_weekday", "normal"),
            ("holiday_departure", "compound_heat_area_road"), ("neutral_weekday", "winter_mountain"))
    for (name, selected), (day, disruption), strategy, seed in product(
            (("heuristic", heuristic), ("milp", plan)), jobs,
            ("static", "adaptive", "adaptive_reroute"), (57, 83, 105)):
        observed = simulate(net, selected, day, "cautious_existing", disruption, strategy, seed)
        runs.append(dict(portfolio=name, source_pool=winner, day=day, disruption=disruption,
                         strategy=strategy, seed=seed, **observed))
    pairs = defaultdict(set)
    for row in runs:
        pairs[row["day"], row["disruption"], row["seed"]].add(row["drivers"])
    if len(pairs) != 24 or any(len(counts) != 1 for counts in pairs.values()):
        raise ValueError("Paired fleet replays used different arrival counts")
    write("milp_driver_replay", runs)
    summary = []
    stress = read(RESULTS.parents[2] / "external/results/korea_service.csv")
    analogue = next(r for r in stress if r["subset"] == "fast_25_to_35_kwh")
    for tag, duration, local in (("epdk_baseline", 36.09953, False), ("derebogazi_holiday", 36.09953, True),
                                 ("joint_matching_energy_mean", float(analogue["mean_minutes"]), True),
                                 ("joint_tail_60_min", float(analogue["p90_minutes"]), True)):
        replay = Replay(capacity, demand, duration, local, 640)
        case = replay.peak["holiday_departure"]
        joint, _, total, _ = replay.score(plan, case, "cautious_existing", "compound_heat_area_road")
        summary.append(dict(study=tag, portfolio=winner, minutes=duration, joint_pct=round(100 * joint / total, 4)))
    write("milp_stress_replay", summary)
    print(f"Replayed {winner} B=100 with {len(runs)} fleet-days and four duration/traffic stresses.")


if __name__ == "__main__":
    main()
