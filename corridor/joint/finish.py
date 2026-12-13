"""Summarize paired simulations and turn model bottlenecks into field checks."""
from collections import defaultdict
import sys

from model import ALL, KORKUTELI, KEYS, RESULTS, ROUTES, SITES, Network, cost, km, load_capacity, load_demand, portfolio_tuple, read, write

def driver_summary():
    simulations = defaultdict(list)
    for row in read(RESULTS/"driver_simulation.csv"):
        key = tuple(row[k] for k in ("portfolio","demand_scenario","disruption","stop_choice"))
        simulations[key].append(row)
    aggregates = []
    for key,rows in simulations.items():
        trips = sum(int(r["drivers"]) for r in rows)
        stops = sum(int(r["charge_stops"]) for r in rows)
        completed = sum(int(r["completed"]) for r in rows)
        aggregates.append(dict(zip(("portfolio","demand_scenario","disruption","stop_choice"),key),
                               replications=len(rows),drivers=trips,completed_pct=round(100*completed/trips,3),
                               rerouted=sum(int(r["rerouted"]) for r in rows),
                               mean_wait_min=round(sum(float(r["mean_stop_wait_min"])*int(r["charge_stops"]) for r in rows)/stops,3) if stops else None,
                               wait_over_10_pct=round(100*sum(int(r["wait_over_10"]) for r in rows)/stops,3) if stops else None,
                               replication_p90_wait_range="|".join(format(x,".3f") for x in
                                   (min(float(r["p90_stop_wait_min"]) for r in rows),max(float(r["p90_stop_wait_min"]) for r in rows)))))
    write("driver_summary",aggregates)

def field_and_backup():
    network = Network(load_capacity(),load_demand())
    evidence = {int(r["station_id"]):r for r in read(RESULTS.parent.parent/"capacity/output/station_evidence.csv")}
    plan = portfolio_tuple({int(row["site_id"]):int(row["ports"]) for row in read(RESULTS/"investment_sites.csv")
                           if (row["budget_index"],row["portfolio"])==("100","robust_search")})
    affected = set(dict(plan)) | {3971}
    observations = []
    for sid in affected:
        shock = f"audit_{sid}"
        network.removed[shock] = {network.groups[sid]}
        losses = []
        for day in ("summer_weekend","holiday_departure","holiday_return"):
            case = network.peak[day]
            network.removed["audit_no_loss"] = set()
            base,_,total,_ = network.score(plan,case,"cautious_existing","audit_no_loss")
            after,_,_,_ = network.score(plan,case,"cautious_existing",shock)
            losses.append((100*(base-after)/total,day))
        impact,day = max(losses)
        ev = evidence.get(sid,{})
        check = "measured_two_way_access|simultaneous_dc_kw|independent_feeder|timestamped_status"
        if SITES[sid]["kind"]=="new_hypothetical_dc":
            check = "parcel|measured_two_way_access|land_rights|connection_offer"
        observations.append(dict(station_id=sid,site=SITES[sid]["name"],kind=SITES[sid]["kind"],
                                 funded_ports=dict(plan).get(sid,0),peak_day=day,
                                 maximum_loss_pct_points=round(impact,4),
                                 registry_dc_labels=ev.get("corroborated_dc_connector_labels") or ev.get("reported_dc_connector_labels",""),
                                 verified_concurrent_kw=ev.get("verified_simultaneous_dc_kw",""),
                                 feeder_id=ev.get("feeder_id",""),required_evidence=check))
    observations.sort(key=lambda r:(-r["maximum_loss_pct_points"],r["station_id"]))
    write("field_verification_order",observations)

    backup = []
    current = dict(plan)
    cases = [(network.peak[day],shock) for day,shock in (
        ("summer_weekend","korkuteli_site"),("summer_weekend","korkuteli_area_proxy"),
        ("holiday_return","korkuteli_operator"),("holiday_departure","compound_heat_area_road"),
    )]
    def evaluate_backup(actions):
        spend = round(sum(cost(sid,ports) for sid,ports in actions),6)
        normal_joint,_,total,_ = network.score(actions,network.peak["summer_weekend"],"cautious_existing","normal")
        stress = []
        for case,shock in cases:
            joint,_,demand,_ = network.score(actions,case,"cautious_existing",shock)
            stress.append(round(100*joint/demand,4))
        return spend,round(100*normal_joint/total,4),stress
    base_spend,base_normal,base_stress = evaluate_backup(plan)
    for sid,site in SITES.items():
        if sid in current or sid<=0 or km(site,SITES[KORKUTELI])>32:
            continue
        if not any(sid in network.possible_route[i] and KORKUTELI in network.possible_route[i] for i in ALL):
            continue
        ev = evidence.get(sid,{})
        for ports in (2,3,4):
            for drop in [None,*sorted(current)]:
                proposed = {i:n for i,n in current.items() if i!=drop} | {sid:ports}
                candidate = portfolio_tuple(proposed)
                raw_cost = sum(cost(i,n) for i,n in candidate)
                if raw_cost>(120 if drop is None else 100)+1e-7:
                    continue
                spend,normal,stress = evaluate_backup(candidate)
                backup.append(dict(site_id=sid,site=site["name"],operator=ev.get("operator",""),
                                   distance_from_korkuteli_km=round(km(site,SITES[KORKUTELI]),3),
                                   ports=ports,site_dc_design_kw=ports*160,
                                   dropped_site=drop,cost_index=spend,delta_cost=round(spend-base_spend,6),
                                   normal_joint_pct=normal,
                                   delta_normal_pp=round(normal-base_normal,4),
                                   delta_korkuteli_site_pp=round(stress[0]-base_stress[0],4),
                                   delta_korkuteli_area_pp=round(stress[1]-base_stress[1],4),
                                   delta_operator_outage_pp=round(stress[2]-base_stress[2],4),
                                   delta_compound_pp=round(stress[3]-base_stress[3],4),
                                   survives_area_proxy=network.groups[sid] not in network.removed["korkuteli_area_proxy"],
                                   verified_connection_kw=ev.get("verified_connection_kw",""),feeder_id=ev.get("feeder_id","")))
    backup.sort(key=lambda row:(-min(row[k] for k in ("delta_korkuteli_site_pp","delta_korkuteli_area_pp",
                                                      "delta_operator_outage_pp","delta_compound_pp")),
                                -row["delta_normal_pp"],row["cost_index"],row["site_id"]))
    if backup:
        write("korkuteli_backup_tradeoff",backup)
        access = []
        backup_ids = {r["site_id"] for r in backup} | {KORKUTELI}
        interest = {"west_inland_to_fethiye","west_inland_to_denizli","mugla_inland","izmir_via_denizli","usak_via_denizli"}
        for i,key in enumerate(KEYS):
            if key[0] not in interest:
                continue
            for sid in sorted(backup_ids):
                detour = ROUTES[i]["detour"].get(str(sid))
                point = network.possible_route[i].get(sid)
                access.append(dict(route=key[0],direction=key[1],station_id=sid,station=SITES[sid]["name"],
                                   routed_extra_seconds=detour,geometry_perpendicular_m=round(point[2],2) if point else None,
                                   screened_access=point is not None,
                                   evidence="prior_access_action_assumed" if detour is not None and detour>300 and point else
                                            "archived_routing" if detour is not None else "geometry_only" if point else "no_match"))
        write("korkuteli_backup_access",access)

if __name__=="__main__":
    if "--field-only" not in sys.argv:
        driver_summary()
    field_and_backup()
