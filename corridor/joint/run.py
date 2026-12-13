"""Run the staged analysis and produce comparison-ready CSVs."""
from itertools import product
import sys
from model import (
    ALL, KEYS, KORKUTELI, RESULTS, SITES, Network, archive_plans, cost, load_capacity,
    load_demand, optimize, portfolio_tuple, rank_cases, read, write,
)
from simulation import simulate

def checks(network):
    assert len(KEYS)==58 and len({key[0] for key in KEYS})==29
    for case in network.demand:
        before, _ = network.traffic(case,"normal")
        after, _ = network.traffic(case,"coastal_road_closure")
        assert abs(sum(after)-sum(before))<=len(KEYS)
    assert network.removed["korkuteli_site"] <= network.removed["korkuteli_area_proxy"]

def main():
    RESULTS.mkdir(exist_ok=True)
    network = Network(load_capacity(),load_demand())
    checks(network)
    plans = archive_plans()
    candidates = network.candidates(plans)
    print(f"Inputs ready: {len(network.demand)} scenario-hours, {len(candidates)} shortlisted sites",flush=True)
    selection, actions = [],[]
    portfolios = {}
    for budget in (() if "--reuse-search" in sys.argv else (75,100,140)):
        old,best,source,before,after = optimize(network,plans,candidates,budget)
        print(f"Budget {budget}: {before:.4f} -> {after:.4f} ({len(best)} actions)",flush=True)
        for policy,plan,score in (("archived_best",old,before),("robust_search",best,after)):
            portfolios[budget,policy] = plan
            selection.append(dict(budget_index=budget,portfolio=policy,planning_score=score,
                                  cost_index=round(sum(cost(sid,n) for sid,n in plan),6),actions=len(plan),
                                  prior_seed="|".join(source)))
            for sid,n in plan:
                site=SITES[sid]
                evidence=network.capacity["cautious_existing"].get(sid,{})
                actions.append(dict(budget_index=budget,portfolio=policy,site_id=sid,site=site["name"],
                                    lat=site["lat"],lon=site["lon"],ports=n,simultaneous_dc_kw=n*160,
                                    cost_index=cost(sid,n),site_kind=site["kind"],operator=evidence.get("operator",""),
                                    verified_capacity=evidence.get("capacity_verified","False"),
                                    feeder_id=evidence.get("feeder_id","")))
    if "--reuse-search" in sys.argv:
        for row in read(RESULTS/"investment_summary.csv"):
            portfolios[int(row["budget_index"]),row["portfolio"]] = {}
        for row in read(RESULTS/"investment_sites.csv"):
            portfolios[int(row["budget_index"]),row["portfolio"]][int(row["site_id"])] = int(row["ports"])
        portfolios = {key:portfolio_tuple(plan) for key,plan in portfolios.items()}
    else:
        write("investment_summary",selection)
        write("investment_sites",actions)
    focus = []
    for shock,groups in network.removed.items():
        for group in sorted(groups):
            for sid in sorted(network.groups):
                if network.groups[sid]==group:
                    focus.append(dict(shock=shock,physical_group=group,site_id=sid,site=SITES[sid]["name"],
                                      lat=SITES[sid]["lat"],lon=SITES[sid]["lon"]))
    write("outage_members",focus)
    hourly = []
    for ((budget,policy),plan),day,capacity,situation in product(
            portfolios.items(),sorted(network.peak),
            ("documented_floor","cautious_existing","registry_upper"),sorted(set(network.removed)-{"winter_mountain"})):
        # Full hourly sweep for the main comparison; surrounding budgets are evaluated at each scenario's peak.
        hours = range(24) if budget==100 else [network.peak[day][1]]
        for hour in hours:
            joint,served,total,directions = network.score(plan,(day,hour),capacity,situation)
            hourly.append(dict(budget_index=budget,portfolio=policy,demand_scenario=day,hour=hour,
                               existing_capacity=capacity,disruption=situation,demand_per_hour=total/1000,
                               modeled_service_per_hour=served/1000,distance_and_service_per_hour=joint/1000,
                               modeled_service_pct=round(100*served/total,3) if total else None,
                               distance_and_service_pct=round(100*joint/total,3) if total else None,
                               distance_passing_directions=directions))
            if len(hourly) % 1000 == 0:
                print(f"  {len(hourly)} hourly evaluations",flush=True)
    write("hourly_network_results",hourly)
    print(f"{len(hourly)} network checks; running event simulation",flush=True)
    jobs = [(day,shock) for day,shock in (
        ("summer_weekend","normal"),("summer_weekend","korkuteli_area_proxy"),
        ("holiday_departure","coastal_road_closure"),("holiday_return","korkuteli_operator"),
        ("holiday_departure","partial_port_heat"),("neutral_weekday","normal"),
        ("holiday_departure","compound_heat_area_road"),("neutral_weekday","winter_mountain"),
    )]
    dynamic = []
    for policy,(day,shock),strategy,seed in product(
            ("archived_best","robust_search"),jobs,("static","adaptive","adaptive_reroute"),(57,83,105)):
        row = simulate(network,portfolios[100,policy],day,"cautious_existing",shock,strategy,seed)
        dynamic.append(dict(portfolio=policy,demand_scenario=day,disruption=shock,stop_choice=strategy,seed=seed,**row))
        if len(dynamic) % 24 == 0:
            print(f"  {len(dynamic)} fleet-days evaluated",flush=True)
    write("driver_simulation",dynamic)
    print(f"Complete: {len(dynamic)} simulated fleet-days",flush=True)

if __name__=="__main__":
    main()
