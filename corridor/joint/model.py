"""Hourly capacity assignment, correlated outage stresses, and portfolio search."""
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from flow import TICKS, allocate, cluster, route_gaps, screening, throughput

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
INPUTS = ROOT / "inputs"
RESULTS = ROOT / "results"
DATA = json.loads((INPUTS / "network.json").read_text(encoding="utf-8"))
ROUTES = DATA["routes"]
SITES = {int(k): v for k, v in DATA["sites"].items()}
KEYS = [(r["route"], r["direction"]) for r in ROUTES]
N = len(KEYS)
ALL = tuple(range(N))
POSSIBLE = {p[0] for r in ROUTES for p in r["options"]}
PRIOR = ("joint","100","640","central","tight_250m")
PLAN_FIELDS = ("policy","budget_index","assumed_envelope_kw","cost_case","optimization_access")
COST = {r["action"]:r for r in DATA["costs"] if r["scenario"]=="central"}
SERVICE = 36.09953
ESTABLISHED = {sid for sid in SITES if sid>0}
KORKUTELI = 3971

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (RESULTS / f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def km(a,b):
    return 111.195 * math.hypot(b["lat"]-a["lat"], (b["lon"]-a["lon"])*math.cos(math.radians((a["lat"]+b["lat"])/2)))

def load_demand():
    path = BASE/"demand/results/hourly_demand.csv"
    output = defaultdict(dict)
    for row in read(path):
        key = row["route"],row["direction"]
        case = row["scenario"],int(row["hour"])
        if key in output[case]:
            raise ValueError(f"Duplicate route demand {case} {key}")
        output[case][key] = float(row["arrivals_per_hour"])
    assert all(set(rows)==set(KEYS) for rows in output.values())
    return {case: tuple(1000 * rows[key] for key in KEYS) for case,rows in output.items()}

def load_capacity():
    files = BASE/"capacity/output/station_capacity.csv"
    out = defaultdict(dict)
    for row in read(files):
        site = int(row["station_id"])
        label = row["scenario"]
        assert site not in out[label]
        out[label][site] = row
    assert {"documented_floor","cautious_existing","registry_upper"} <= out.keys()
    return out

def archive_plans():
    plans = defaultdict(dict)
    for row in read(INPUTS/"portfolio_actions.csv"):
        key = tuple(row[field] for field in PLAN_FIELDS)
        plans[key][int(row["site_id"])] = int(row["ports"])
    return plans

def cost(site,ports):
    place = SITES[site]
    is_new = place["kind"] == "new_hypothetical_dc"
    cfg = COST["new_dc" if is_new else "upgrade"]
    credit = place["power"] if site in POSSIBLE and not is_new else 0
    new_kw = max(0,200*ports-credit)
    return round((float(cfg["fixed_capex_index"])+new_kw*float(cfg["capex_index_per_added_nominal_kw"]))
                 *(1+float(cfg["grid_capex_share"]))+5*float(cfg["annual_opex_index"]),6)

def portfolio_tuple(plan):
    return tuple(sorted(plan.items()))

class Network:
    def __init__(self, capacity, demand):
        self.capacity = capacity
        self.demand = demand
        self.groups = cluster(SITES,set(SITES))
        self.active = [screening(r,{},True) for r in ROUTES]
        self.options = [{sid:p for sid,p in screening(r,{s:2 for s in POSSIBLE},True).items() if sid in POSSIBLE}
                        for r in ROUTES]
        self.possible_route = [a | b for a,b in zip(self.options,self.active)]
        self.peak = {s: max((case for case in demand if case[0]==s),key=lambda case:sum(demand[case]))
                     for s in {case[0] for case in demand}}
        nearby = sorted((km(SITES[KORKUTELI],SITES[sid]),sid) for sid in ESTABLISHED
                        if sid in self.groups and self.groups[sid] != self.groups[KORKUTELI])
        label_rows = capacity["cautious_existing"]
        operator = label_rows.get(KORKUTELI,{}).get("operator","")
        operator_group = {self.groups[sid] for sid in ESTABLISHED if operator and
                          label_rows.get(sid,{}).get("operator","")==operator and km(SITES[KORKUTELI],SITES[sid])<=75}
        self.removed = {"normal":set(),"korkuteli_site":{self.groups[KORKUTELI]},
                        "korkuteli_area_proxy":{self.groups[KORKUTELI],*[self.groups[sid] for d,sid in nearby[:2]]},
                        "korkuteli_operator":operator_group | {self.groups[KORKUTELI]},
                        "coastal_road_closure":set(),"partial_port_heat":set(),"no_prior_new_sites":set()}
        self.removed["compound_heat_area_road"] = self.removed["korkuteli_area_proxy"].copy()
        self.removed["winter_mountain"] = set()
        self.coastal_closures = {"west_coastal_to_fethiye","mugla_coastal"}
        # Named substation proximity remains only a spatial proxy, even when explicit in the inputs.
        nearest = defaultdict(list)
        for row in read(INPUTS/"priority_grid_context.csv"):
            sid = int(row["station_id"])
            if sid in self.groups and row["osm_power"]=="substation":
                nearest[sid].append(row)
        shared = defaultdict(set)
        for sid, rows in nearest.items():
            row = min(rows,key=lambda r:float(r["distance_m"]))
            shared[row["osm_object"]].add(self.groups[sid])
        if any(len(g)>=2 for g in shared.values()):
            self.removed["mapped_substation_proxy"] = max(shared.values(),key=lambda g:(len(g),tuple(sorted(g))))

    @lru_cache(maxsize=25000)
    def geometry(self,i, portfolio, removed_key, omit_unbuilt=False):
        removed = set(removed_key)
        relevant = set(dict(portfolio))
        base = self.active[i]
        options = self.options[i]
        points = base | {sid:options[sid] for sid in relevant & options.keys()}
        points = {sid:p for sid,p in points.items() if self.groups[sid] not in removed and not (omit_unbuilt and sid<0 and SITES[sid]["kind"]=="committed")}
        normal,_ = route_gaps(ROUTES[i],points,self.groups)
        return normal

    def traffic(self,case,shock):
        demand = list(self.demand[case])
        closed = set()
        if shock in ("coastal_road_closure","compound_heat_area_road"):
            closed = {i for i in ALL if KEYS[i][0] in self.coastal_closures}
            for i in sorted(closed):
                alternatives = [j for j in ALL if j not in closed and KEYS[i][1]==KEYS[j][1]
                                and ROUTES[i]["destination"]==ROUTES[j]["destination"]]
                # Equal redistribution among remaining catalog routes. No alternatives means unserved.
                for j in alternatives:
                    demand[j] += demand[i]/len(alternatives)
                if alternatives:
                    demand[i] = 0
        return tuple(round(d) for d in demand),closed

    @lru_cache(maxsize=150000)
    def existing(self,label,hour,sid):
        row = self.capacity[label].get(sid)
        if row is None or sid<=0:
            return 0,0.,0,0.
        if str(hour) not in row["available_hours"].split("|"):
            return 0,0.,0,0.
        return (int(row["ports"]),float(row["effective_kw_per_port"] or 0),
                round(TICKS*float(row["vehicles_per_hour"])),float(row["service_minutes"] or SERVICE))

    @lru_cache(maxsize=512)
    def base_site_states(self,hour,label,shock):
        failed = self.removed[shock]
        partial = shock in ("partial_port_heat","compound_heat_area_road")
        capacities,by_station,by_capacity = {},{},{}
        for sid in SITES:
            group = self.groups[sid]
            if group in failed:
                continue
            ports,power,capacity,minutes = self.existing(label,hour,sid)
            if partial and ports:
                ports = max(1,ports-1)
                minutes *= 1.18
                power *= .85
                capacity = throughput(ports,max(minutes,1))
            if shock!="no_prior_new_sites" and sid<0 and SITES[sid]["kind"]=="committed":
                ports = 1 if partial else 2
                power = 136 if partial else 160
                capacity = throughput(ports,SERVICE*(1.18 if partial else 1))
            if ports and capacity:
                capacities[group] = max(capacities.get(group,0),capacity)
                by_station[sid] = ports,power
                by_capacity[sid] = capacity
        return capacities,by_station,by_capacity

    def site_states(self,portfolio,case,label,shock):
        base,base_stations,base_load=self.base_site_states(case[1],label,shock)
        capacities,by_station = base.copy(),base_stations.copy()
        partial = shock in ("partial_port_heat","compound_heat_area_road")
        for sid,n in portfolio:
            group = self.groups[sid]
            if group in self.removed[shock]:
                continue
            n = max(1,n-1) if partial else n
            planned = throughput(n,SERVICE*(1.18 if partial else 1))
            if planned>=base_load.get(sid,0):
                by_station[sid] = n,136 if partial else 160
                capacities[group] = max(capacities.get(group,0),planned)
        return capacities,by_station

    @lru_cache(maxsize=20000)
    def score(self,portfolio,case,label,shock,joint_only=False):
        total,closed = self.traffic(case,shock)
        failed = tuple(sorted(self.removed[shock]))
        capacities,available = self.site_states(portfolio,case,label,shock)
        groups = []
        passing = []
        for i,r in enumerate(ROUTES):
            groups.append({self.groups[sid] for sid,p in self.possible_route[i].items() if sid in available
                           and 10000<=p[1]<=r["length"]-10000})
            local = tuple((sid,p) for sid,p in portfolio if sid in self.possible_route[i])
            limit = 100 if shock=="normal" else 120
            if i not in closed and self.geometry(i,local,failed,shock=="no_prior_new_sites")<=limit:
                passing.append(i)
        joint,_ = allocate(total,groups,capacities,[i for i in passing if total[i]>0])
        if joint_only:
            return joint,joint,sum(total),len(passing)
        served,_ = allocate(total,groups,capacities,[i for i in ALL if i not in closed and total[i]>0])
        assert joint<=served<=sum(total)
        return joint,served,sum(total),len(passing)

    def candidates(self,plans):
        seeds = {sid for plan in plans.values() for sid in plan}
        strict = sorted({sid for points in self.possible_route for sid in points})
        ranked = []
        for sid in strict:
            if sid in seeds or SITES[sid]["kind"]=="committed":
                continue
            group = self.groups[sid]
            impact = [i for i,r in enumerate(ROUTES) if sid in self.possible_route[i] and 10000<=self.possible_route[i][sid][1]<=r["length"]-10000]
            loss = sum(len({r["route"] for r in ROUTES if r["destination"]==ROUTES[i]["destination"]})**-1 for i in impact)
            backup = sum(sid in self.possible_route[i] and group not in self.removed["korkuteli_area_proxy"]
                         for i in ALL if KORKUTELI in self.possible_route[i])
            if impact:
                ranked.append((loss,backup,sid))
        seeds |= {sid for _,_,sid in sorted(ranked,reverse=True)[:22]}
        seeds |= {sid for _,_,sid in sorted(ranked,key=lambda r:(r[1],r[0],r[2]),reverse=True)[:12]}
        return sorted(seeds & set(strict))

def rank_cases(network):
    scenarios = ("summer_weekend","holiday_departure","holiday_return")
    return [(network.peak[s],label,shock) for s,label,shock in (
        (scenarios[0],"cautious_existing","normal"),
        (scenarios[0],"cautious_existing","korkuteli_area_proxy"),
        (scenarios[1],"cautious_existing","coastal_road_closure"),
        (scenarios[2],"cautious_existing","korkuteli_operator"),
        (scenarios[1],"documented_floor","partial_port_heat"),
        (scenarios[0],"cautious_existing","no_prior_new_sites"),
    )]

def optimize(network,plans,candidates,budget):
    cases = rank_cases(network)

    def value(portfolio):
        scores = [network.score(portfolio,*args,True) for args in cases]
        shares = [j/total if total else 0 for j,_,total,_ in scores]
        return round(.5*min(shares)+.5*sum(shares)/len(shares),10)

    def spend(portfolio):
        return sum(cost(sid,n) for sid,n in portfolio)

    seeds = [(key,portfolio_tuple(plan)) for key,plan in plans.items()
             if key[2:4]==("640","central") and spend(portfolio_tuple(plan))<=budget+1e-7]
    seeds.append((("none","","","",""),()))
    initial = [(value(plan),-spend(plan),plan,key) for key,plan in seeds]
    old_score,_,best,source = max(initial)
    old_plan = best
    # Triage swaps on quick route-exposure proxies, then use network flow to score the shortlist.
    # The monotone acceptance test retains the strongest already screened portfolio.
    impact = {}
    peak = network.peak["holiday_departure"]
    for sid in candidates:
        group = network.groups[sid]
        hits = [i for i in ALL if sid in network.possible_route[i]
                and 10000 <= network.possible_route[i][sid][1] <= ROUTES[i]["length"]-10000]
        exposure = sum(network.demand[peak][i]/1000 for i in hits)
        backup = sum(network.demand[peak][i]/1000 for i in hits
                     if KORKUTELI in network.possible_route[i] and group not in network.removed["korkuteli_area_proxy"])
        impact[sid] = exposure + backup
    moves = [(sid,n) for sid in candidates for n in (2,3,4)]
    for step in range(4):
        chosen = dict(best)
        old_cost = spend(best)
        proposals = set()
        for sid,n in moves:
            old_n = chosen.get(sid)
            if old_n==n:
                continue
            delta = cost(sid,n)-(cost(sid,old_n) if old_n else 0)
            if old_cost+delta<=budget+1e-7:
                proposals.add(portfolio_tuple(chosen | {sid:n}))
            else:
                for other,m in chosen.items():
                    if other!=sid and old_cost+delta-cost(other,m)<=budget+1e-7:
                        proposals.add(tuple(sorted((key,p) for key,p in (chosen | {sid:n}).items() if key!=other)))
        current = value(best)
        if not proposals:
            break
        def exposure(plan):
            return sum(math.sqrt(impact.get(sid,0))*n for sid,n in plan)
        shortlist = sorted(proposals,key=lambda plan:(-exposure(plan),spend(plan),plan))[:28]
        # Reserve slots for spatially diverse one-site additions and resize moves.
        shortlist.extend(sorted(proposals,key=lambda plan:(len(set(dict(plan))^set(chosen)),-exposure(plan),plan))[:16])
        distinct = set(shortlist)
        result = max((value(plan),-spend(plan),plan) for plan in sorted(distinct))
        print(f"  budget {budget}, move {step+1}: {len(proposals)} feasible, {len(distinct)} flow-tested, score {result[0]:.5f}",flush=True)
        if result[0]<=current+1e-10:
            break
        best = result[2]
    assert spend(best)<=budget+1e-7 and value(best)>=old_score
    return old_plan,best,source,old_score,value(best)
