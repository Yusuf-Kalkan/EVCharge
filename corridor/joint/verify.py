"""Check result contracts and failure/flow invariants without recomputing the search."""
from collections import defaultdict

from flow import allocate, throughput
from model import KEYS, RESULTS, Network, cost, load_capacity, load_demand, portfolio_tuple, rank_cases, read

def main():
    assert allocate([5,5],[{1,2},{1}],{1:5,2:5},[0,1])[0]==10
    assert allocate([5,5],[{1,2},{1}],{1:5},[0,1])[0]==5
    assert allocate([5],[{1}],{1:5,2:999},[])[0]==0
    assert throughput(4,36.1)>throughput(2,36.1)>throughput(1,36.1)
    demand = load_demand()
    capacity = load_capacity()
    network = Network(capacity,demand)
    assert len(KEYS)==58 and len(demand)==144 and len(capacity["registry_upper"])==1068
    assert int(capacity["registry_upper"][3971]["ports"])==4
    assert capacity["registry_upper"][3971]["capacity_verified"]=="False"
    regional = network.removed["korkuteli_area_proxy"]
    assert len(regional)==3 and network.removed["korkuteli_site"]<=regional
    assert network.removed["compound_heat_area_road"]==regional
    budgets = defaultdict(float)
    plans = defaultdict(dict)
    for r in read(RESULTS/"investment_sites.csv"):
        key = r["budget_index"],r["portfolio"]
        plans[key][int(r["site_id"])]=int(r["ports"])
        budgets[key] += cost(int(r["site_id"]),int(r["ports"]))
    for (budget,_),price in budgets.items():
        assert price<=float(budget)+1e-7
    for r in read(RESULTS/"investment_summary.csv"):
        key = r["budget_index"],r["portfolio"]
        results = [network.score(portfolio_tuple(plans[key]),*case,True) for case in rank_cases(network)]
        rates = [joint/demand for joint,_,demand,_ in results]
        reproduced = round(.5*min(rates)+.5*sum(rates)/len(rates),10)
        assert reproduced == float(r["planning_score"]), (key,reproduced,r["planning_score"])
    for r in read(RESULTS/"hourly_network_results.csv"):
        assert 0<=float(r["distance_and_service_per_hour"])<=float(r["modeled_service_per_hour"])<=float(r["demand_per_hour"])
    paired = defaultdict(list)
    for r in read(RESULTS/"driver_simulation.csv"):
        counts = [int(r[k]) for k in ("completed","reserve_infeasible","closed_on_arrival","no_open_alternative")]
        assert sum(counts)==int(r["drivers"])
        key = tuple(r[k] for k in ("demand_scenario","disruption","seed"))
        paired[key].append(int(r["drivers"]))
    assert len(paired)==24 and all(len(n)==6 and len(set(n))==1 for n in paired.values())
    print("Demand, capacity, outage, budget, flow and paired simulation checks passed.")

if __name__=="__main__":
    main()
