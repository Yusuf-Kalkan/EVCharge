"""MILP corridor portfolio model using the frozen shared-flow semantics."""
import argparse
from collections import defaultdict
from itertools import groupby

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

from flow import TICKS, throughput
from model import (ALL, RESULTS, ROUTES, SERVICE, SITES, Network, archive_plans, cost,
                   load_capacity, load_demand, rank_cases, read, write)


class Matrix:
    def __init__(self):
        self.low, self.high, self.integer = [], [], []
        self.ri, self.ci, self.values, self.rhs = [], [], [], []

    def var(self, upper=1, integer=False):
        i = len(self.high)
        self.low.append(0)
        self.high.append(upper)
        self.integer.append(integer)
        return i

    def le(self, terms, rhs=0):
        for index, value in terms:
            self.ri.append(len(self.rhs))
            self.ci.append(index)
            self.values.append(value)
        self.rhs.append(rhs)

    def constraint(self):
        shape = (len(self.rhs), len(self.high))
        matrix = coo_matrix((self.values, (self.ri, self.ci)), shape=shape).tocsc()
        return LinearConstraint(matrix, -np.inf, self.rhs)


def geometry_rows(net, i, failed, omit, selected, matrix):
    """Return indicators in all windows required by the maximum-gap rule.

    None represents an active constant. Each physical site's representative
    follows the archived offset, power and ID priority.
    """
    length = ROUTES[i]["length"]
    base, optional = net.active[i], net.options[i]
    grouped = defaultdict(list)
    for sid, point in (base | {sid: p for sid, p in optional.items() if sid in selected}).items():
        if sid in base and sid in optional and point != base[sid]:
            raise ValueError("Active and optional geometry differ at the same site")
        if net.groups[sid] in failed or (omit and sid < 0 and SITES[sid]["kind"] == "committed"):
            continue
        grouped[net.groups[sid]].append((point, None if sid in base else selected[sid]))

    marks = []
    for points in grouped.values():
        preceding = []
        for p, indicator in sorted(points, key=lambda pair: (pair[0][2], -pair[0][5], pair[0][0])):
            if preceding:
                rep = matrix.var()
                for other in preceding:
                    matrix.le([(rep, 1), (other, 1)], 1)
                present = [(rep, 1)]
                if indicator is not None:
                    matrix.le([(rep, 1), (indicator, -1)])
                    present.append((indicator, -1))
                matrix.le([(j, -v) for j, v in present] + [(j, -1) for j in preceding],
                          -1 if indicator is None else 0)
            else:
                rep = indicator
            marks.append((min(p[1], length), rep))
            if indicator is None:
                break
            preceding.append(indicator)
    return sorted(marks, key=lambda mark: mark[0])


def route_gate(net, i, shock, selected, matrix):
    failed = net.removed[shock]
    marks = geometry_rows(net, i, failed, shock == "no_prior_new_sites", selected, matrix)
    length = ROUTES[i]["length"]
    limit = 100 if shock == "normal" else 120
    # Every gap starts at 0 or at one of the potential positions. Testing
    # windows from inactive positions is redundant whenever the active gaps pass.
    windows = set()
    for start in sorted({0, *(p for p, _ in marks)}):
        if round((length - start) / 1000, 3) <= limit:
            break
        inside = [j for p, j in marks if p > start and round((p - start) / 1000, 3) <= limit]
        if None in inside:
            continue
        if not inside:
            return False, None
        windows.add(frozenset(inside))
    if not windows:
        return True, None
    gate = matrix.var()
    # Superset windows are implied by their smaller counterparts.
    minimal = []
    for window in sorted(windows, key=lambda w: (len(w), tuple(sorted(w)))):
        if any(other <= window for other in minimal):
            continue
        minimal.append(window)
        matrix.le([(gate, 1)] + [(j, -1) for j in sorted(window)])
    return True, gate


class CorridorMILP:
    def __init__(self, net, sites):
        self.net = net
        self.cases = rank_cases(net)
        self.m = m = Matrix()
        self.design = {(sid, n): m.var(integer=True) for sid in sites for n in (2, 3, 4)}
        self.selected = {}
        for sid in sites:
            marker = m.var()
            self.selected[sid] = marker
            terms = [(marker, 1)] + [(self.design[sid, n], -1) for n in (2, 3, 4)]
            m.le(terms)
            m.le([(j, -v) for j, v in terms])
        self.budget_row = len(m.rhs)
        m.le([(index, cost(sid, n)) for (sid, n), index in self.design.items()])
        self.worst = m.var()
        self.shares = [self.scenario(*case) for case in self.cases]
        for j in self.shares:
            m.le([(self.worst, 1), (j, -1)])
        self.constraints = m.constraint()
        self.objective = np.zeros(len(m.high))
        self.objective[self.worst] = -.5
        self.objective[self.shares] = -.5 / len(self.cases)

    def scenario(self, case, label, shock):
        m, net = self.m, self.net
        demand, closed = net.traffic(case, shock)
        baseline, incumbents, baseline_station = net.base_site_states(case[1], label, shock)
        heat = shock in ("partial_port_heat", "compound_heat_area_road")
        failed = net.removed[shock]
        actions, enabled = defaultdict(list), defaultdict(set)
        for (sid, n), j in self.design.items():
            group = net.groups[sid]
            if group in failed:
                continue
            rate = throughput(max(1, n - 1) if heat else n, SERVICE * (1.18 if heat else 1))
            if rate >= baseline_station.get(sid, 0):
                enabled[sid].add(j)
                if rate > baseline.get(group, 0):
                    actions[group].append((rate, j))

        by_group, flows = defaultdict(list), []
        for i in ALL:
            if i in closed or not demand[i]:
                continue
            possible, gate = route_gate(net, i, shock, self.selected, m)
            if not possible:
                continue
            approaches = defaultdict(list)
            for sid, p in net.possible_route[i].items():
                if 10000 <= p[1] <= ROUTES[i]["length"] - 10000 and (sid in incumbents or sid in enabled):
                    approaches[net.groups[sid]].append(sid)
            maximum = demand[i] / TICKS
            outgoing = []
            for group, sids in sorted(approaches.items()):
                cap = max([baseline.get(group, 0), *(rate for rate, _ in actions[group])]) / TICKS
                if not cap:
                    continue
                edge = m.var(min(maximum, cap))
                outgoing.append(edge)
                by_group[group].append(edge)
                if not any(sid in incumbents for sid in sids):
                    indicators = sorted({j for sid in sids for j in enabled[sid]})
                    m.le([(edge, 1)] + [(j, -min(maximum, cap)) for j in indicators])
            if outgoing:
                m.le([(j, 1) for j in outgoing] + ([(gate, -maximum)] if gate is not None else []),
                     0 if gate is not None else maximum)
                flows.extend(outgoing)

        for group, incoming in by_group.items():
            base = baseline.get(group, 0)
            # Layered upper envelopes encode the maximum, never a sum of
            # co-located ratings. A layer is credited if a design reaches it.
            items = sorted(actions[group], reverse=True)
            active, levels = [], []
            thresholds = [(rate, [j for _, j in pairs]) for rate, pairs in groupby(items, key=lambda x: x[0])]
            for k, (rate, ids) in enumerate(thresholds):
                active.extend(ids)
                next_rate = thresholds[k + 1][0] if k + 1 < len(thresholds) else base
                layer = m.var()
                m.le([(layer, 1)] + [(j, -1) for j in active])
                levels.append((layer, -(rate - next_rate) / TICKS))
            m.le([(j, 1) for j in incoming] + levels, base / TICKS)
        share = m.var()
        terms = [(share, 1)] + [(j, -TICKS / sum(demand)) for j in flows]
        m.le(terms)
        return share

    def verify(self, plan, budget, shares):
        exact = np.array([joint / total for joint, _, total, _ in
                          (self.net.score(plan, *case, True) for case in self.cases)])
        if not np.allclose(shares, exact, rtol=0, atol=1e-6):
            raise ValueError(f"MILP scenario shares differ from Dinic: {shares} vs {exact}")
        if sum(cost(sid, n) for sid, n in plan) > budget + 1e-7:
            raise ValueError("MILP exceeded budget")
        return exact

    def solve(self, budget, seconds, gap, incumbent=None):
        upper = self.constraints.ub.copy()
        upper[self.budget_row] = budget
        coefficients, lower = self.constraints.A, self.constraints.lb
        target = None
        if incumbent is not None:
            _, shares, _, _ = incumbent
            target = float(score(shares) * (1 + gap))
            coefficients = vstack((coefficients, coo_matrix(self.objective.reshape(1, -1))), format="csc")
            lower, upper = np.r_[lower, -np.inf], np.r_[upper, -target]
        constraint = LinearConstraint(coefficients, lower, upper)
        solved = milp(self.objective, integrality=self.m.integer, bounds=Bounds(self.m.low, self.m.high),
                      constraints=constraint, options={"time_limit": seconds, "mip_rel_gap": gap})
        if incumbent is not None:
            plan, shares, previous_upper, _ = incumbent
            dual = getattr(solved, "mip_dual_bound", None)
            if solved.status == 2:
                return plan, shares, min(previous_upper, target), 0
            if solved.x is None:
                upper = previous_upper if dual is None else min(previous_upper, max(target, -dual))
                return plan, shares, upper, 1
        if solved.x is None:
            raise RuntimeError(f"No corridor portfolio found: {solved.message}")
        plan = tuple(sorted(key for key, index in self.design.items() if solved.x[index] > .5))
        exact = self.verify(plan, budget, solved.x[self.shares])
        bound = -solved.mip_dual_bound
        if incumbent is not None:
            bound = min(incumbent[2], max(target, bound))
        return plan, exact, bound, solved.status

    def fixed(self, budget, plan):
        if not set(plan) <= self.design.keys():
            raise ValueError("Plan uses designs outside its recorded pool")
        chosen = set(plan)
        low, high = self.m.low.copy(), self.m.high.copy()
        for key, index in self.design.items():
            low[index] = high[index] = int(key in chosen)
        upper = self.constraints.ub.copy()
        upper[self.budget_row] = budget
        constraint = LinearConstraint(self.constraints.A, self.constraints.lb, upper)
        result = milp(self.objective, bounds=Bounds(low, high), constraints=constraint)
        if result.status != 0:
            raise ValueError(f"Fixed portfolio LP failed: {result.message}")
        return self.verify(plan, budget, result.x[self.shares])


def plans_at_budget():
    result = defaultdict(dict)
    for r in read(RESULTS / "investment_sites.csv"):
        result[int(r["budget_index"]), r["portfolio"]][int(r["site_id"])] = int(r["ports"])
    return {k: tuple(sorted(v.items())) for k, v in result.items()}


def score(shares):
    return .5 * min(shares) + .5 * np.mean(shares)


def verify_archive(network, pools):
    sites, scenarios = defaultdict(list), defaultdict(dict)
    for r in read(RESULTS / "milp_sites.csv"):
        sites[int(r["budget_index"]), r["portfolio"]].append((int(r["site_id"]), int(r["ports"])))
    for r in read(RESULTS / "milp_cases.csv"):
        scenarios[int(r["budget_index"]), r["portfolio"]][int(r["case"])] = float(r["share"])
    rows = read(RESULTS / "milp_summary.csv")
    for label, pool in pools:
        model = CorridorMILP(network, pool)
        for budget in (75, 100, 140):
            row = next(r for r in rows if (int(r["budget_index"]), r["portfolio"]) == (budget, label))
            key = budget, label
            plan = tuple(sorted(sites[key]))
            check = model.fixed(budget, plan)
            value = score(check)
            upper = float(row["upper"])
            cautious = score([share for share, (_, cap, _) in zip(check, model.cases) if cap == "cautious_existing"])
            gap = 100 * max(0, upper - value) / value
            if not np.allclose(check, [scenarios[key][i] for i in range(1, 7)], atol=1e-9, rtol=0):
                raise ValueError(f"Archived scenario service differs: {key}")
            if (abs(value - float(row["score"])) > 1e-9 or upper + 1e-9 < value
                    or abs(gap - float(row["gap_pct"])) > 1e-6
                    or abs(cautious - float(row["cautious_score"])) > 1e-9
                    or abs(sum(cost(sid, n) for sid, n in plan) - float(row["spend"])) > 1e-7
                    or int(row["pool_count"]) != len(pool)):
                raise ValueError(f"Archived budget result differs: {key}")
    print("Verified six MILP portfolios as fixed LPs against Dinic at 1e-6 tolerance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--gap", type=float, default=.0001)
    parser.add_argument("--refine-seconds", type=float, default=0,
                        help="Additional time to exclude portfolios above the requested gap")
    parser.add_argument("--pool", choices=("shortlist", "expanded", "both"), default="both")
    parser.add_argument("--verify", action="store_true", help="Replay the archived incumbents as fixed LPs")
    args = parser.parse_args()
    network = Network(load_capacity(), load_demand())
    old = plans_at_budget()
    short = network.candidates(archive_plans())
    expanded = sorted(set(short) | {sid for approach in network.options for sid in approach
                                   if SITES[sid]["kind"] != "committed"})
    pools = (("shortlist", short), ("expanded", expanded))
    if args.verify:
        verify_archive(network, pools)
        return
    results, details, cases = [], [], []

    def archive(budget, label, plan, shares, count="", upper="", state="archived"):
        value = score(shares)
        cautious = [share for share, (_, cap, _) in zip(shares, rank_cases(network)) if cap == "cautious_existing"]
        results.append(dict(budget_index=budget, portfolio=label, pool_count=count,
                            score=round(value, 10), cautious_score=round(score(cautious), 10),
                            upper=round(upper, 10) if upper != "" else "",
                            gap_pct=round(100 * max(0, upper - value) / value, 6) if upper != "" else "",
                            status=state, spend=round(sum(cost(sid, n) for sid, n in plan), 6)))
        details.extend(dict(budget_index=budget, portfolio=label, site_id=sid, ports=n) for sid, n in plan)
        cases.extend(dict(budget_index=budget, portfolio=label, case=i, share=round(s, 10))
                     for i, s in enumerate(shares, 1))
        return value

    for (budget, label), plan in sorted(old.items()):
        shares = [n / t for n, _, t, _ in (network.score(plan, *c, True) for c in rank_cases(network))]
        archive(budget, label, plan, shares)
    for label, sites in pools:
        if args.pool not in (label, "both"):
            continue
        model = CorridorMILP(network, sites)
        for budget in (75, 100, 140):
            plan, shares, upper, status = model.solve(budget, args.seconds, args.gap)
            if status == 1 and args.refine_seconds > 0:
                plan, shares, upper, status = model.solve(
                    budget, args.refine_seconds, args.gap, (plan, shares, upper, status))
            value = archive(budget, label, plan, shares, len(sites), upper, status)
            print(f"{label} ({len(sites)}) B={budget}: {value:.6f} <= {upper:.6f}, status={status}", flush=True)
            write("milp_summary", results)
            write("milp_sites", details)
            write("milp_cases", cases)
    write("milp_summary", results)
    write("milp_sites", details)
    write("milp_cases", cases)


if __name__ == "__main__":
    main()
