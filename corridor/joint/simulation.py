"""Event simulation of finite-range EVs, adaptive stops, and shared queues."""
import bisect
import heapq
import json
import math
import random
from collections import defaultdict
from itertools import count

from model import ALL, KEYS, INPUTS, ROUTES, read

TERRAIN = json.loads((INPUTS/"terrain_profiles.json").read_text(encoding="utf-8"))["profiles"]
FLEET = {r["profile"]:r for r in read(INPUTS/"integrated_vehicle_scenarios.csv")}
BASE_DRIVE = {(r["route"],r["direction"]):float(r["drive_minutes"]) for r in read(INPUTS/"drive_times.csv")}

def cumulative_energy(route_index, vehicle, shock):
    samples = TERRAIN["|".join(KEYS[route_index])]
    positions = [float(p[0]) for p in samples]
    energy = [0.]
    consumption = float(vehicle["consumption_kwh_per_100km"]) / 100
    temperature_factor = 1.28 if shock=="winter_mountain" else (1.2 if shock in ("partial_port_heat","compound_heat_area_road") else 1.12)
    for (a,h),(b,k) in zip(samples,samples[1:]):
        potential = 1950*9.80665*(k-h)/3_600_000
        energy.append(energy[-1]+max(0,(b-a)/1000*consumption*temperature_factor+
                                     (potential/.89 if potential>=0 else potential*.58)))
    def at(location):
        j = bisect.bisect_left(positions,location)
        if j<=0:
            return energy[0]
        if j>=len(positions):
            return energy[-1]
        share = (location-positions[j-1])/(positions[j]-positions[j-1])
        return energy[j-1]+share*(energy[j]-energy[j-1])
    return at

def charge_minutes(energy, target, pack, power):
    if energy>=target:
        return 0.
    early = max(0,min(target,.6*pack)-energy)
    slow = target-energy-early
    return 3+60*(early/power+slow/(power*.55))

def plan_leg(nodes, current, stored, reserve, pack, target, vehicle_cap, now, travel_per_m, heaps, preference):
    """Re-plan a time-feasible leg using current queues and a reserve-safe suffix."""
    count_nodes = len(nodes)
    future = [math.inf]*count_nodes
    future[-1] = 0.
    for i in range(count_nodes-2,current,-1):
        for j in range(i+1,count_nodes):
            a,b = nodes[i],nodes[j]
            draw = b[1]-a[1]
            if draw>target-reserve+1e-8:
                break
            stop = 0 if b[2] is None else b[4]+charge_minutes(target-draw,target,pack,min(vehicle_cap,b[3]))
            future[i] = min(future[i],(b[0]-a[0])*travel_per_m+stop+future[j])
    best = (math.inf,None)
    a = nodes[current]
    for j in range(current+1,count_nodes):
        b = nodes[j]
        draw = b[1]-a[1]
        if draw>stored-reserve+1e-8:
            break
        drive = (b[0]-a[0])*travel_per_m
        if b[2] is None:
            value = drive
        else:
            arrival = now+drive+b[4]/2
            delay = max(0,heaps[b[2]][0]-arrival) if preference=="adaptive" else 0
            value = drive+b[4]+delay+charge_minutes(stored-draw,target,pack,min(vehicle_cap,b[3]))+future[j]
        if value<best[0]:
            best = value,j
    return best[1],best[0]

def poisson(rate,rng):
    limit = math.exp(-rate)
    p,k = 1.,0
    while p>limit:
        k += 1
        p *= rng.random()
    return max(0,k-1)

def simulate(network, portfolio, day, label, shock, preference, seed):
    rng = random.Random(seed)
    # Generate the fleet once for paired comparisons across policies.
    drivers = []
    for hour in range(24):
        demand,closed = network.traffic((day,hour),shock)
        for i in ALL:
            for _ in range(poisson(demand[i]/1000,rng)):
                profile = rng.choices(("compact","standard","high_consumption","long_range"),(25,40,20,15))[0]
                low_start = rng.random()<.3
                drivers.append((60*hour+60*rng.random(),i,profile,low_start,i in closed))
    heaps = {}
    seq = count()
    events = []
    statuses = defaultdict(int)
    drive_times,waits,energies = [],[],[]
    stops_by_group = defaultdict(int)
    caches = {}
    route_alternatives = [[j for j in ALL if ROUTES[j]["destination"]==r["destination"] and KEYS[j][1]==KEYS[i][1]]
                          for i,r in enumerate(ROUTES)]
    def node_list(i,profile,time):
        hour = int(time//60)%24
        key = i,profile,hour
        if key in caches:
            return caches[key]
        _,states = network.site_states(portfolio,(day,hour),label,shock)
        route = ROUTES[i]
        energy = cumulative_energy(i,FLEET[profile],shock)
        groups = {}
        for sid,p in network.possible_route[i].items():
            if sid not in states or not 1000<p[1]<route["length"]-1000:
                continue
            ports,kw = states[sid]
            group = network.groups[sid]
            detour = route["detour"].get(str(sid))
            extra = min(5,max(0,detour)/60) if detour is not None else 2.5
            if kw<=0:
                continue
            current = groups.get(group)
            candidate = (p[1],energy(p[1]),group,kw,extra,ports)
            if current is None or (ports,kw,-extra)>(current[5],current[3],-current[4]):
                groups[group] = candidate
            # A group uses the largest modeled port count, consistent with hourly allocation.
            if len(heaps.get(group,[]))<ports:
                queue = heaps.setdefault(group,[])
                for _ in range(ports-len(queue)):
                    heapq.heappush(queue,0.)
        out = [(0.,0.,None,0.,0.,0),*sorted(groups.values()),(route["length"],energy(route["length"]),None,0.,0.,0)]
        caches[key] = out
        return out

    for start,i,profile,low,closed in drivers:
        heapq.heappush(events,(start,next(seq),"start",(start,i,profile,low,closed)))
    while events:
        now,_,event,entry = heapq.heappop(events)
        if event=="start":
            start,i,profile,low,closed = entry
            if closed:
                statuses["no_open_alternative"]+=1
                continue
            vehicle = FLEET[profile]
            pack = float(vehicle["battery_kwh"])
            reserve = pack*float(vehicle["minimum_soc"])
            target = pack*float(vehicle["departure_soc"])
            stored = min(target,pack*(.48 if low else float(vehicle["start_soc"])))
            if preference=="adaptive_reroute":
                alternatives = []
                for candidate in route_alternatives[i]:
                    if shock in ("coastal_road_closure","compound_heat_area_road") and KEYS[candidate][0] in network.coastal_closures:
                        continue
                    nodes = node_list(candidate,profile,now)
                    travel = BASE_DRIVE[KEYS[candidate]] / ROUTES[candidate]["length"]
                    vehicle_kw = 105 if profile=="compact" else 145
                    _,minutes = plan_leg(nodes,0,stored,reserve,pack,target,vehicle_kw,now,travel,heaps,"adaptive")
                    alternatives.append((minutes + (12 if candidate!=i else 0),candidate!=i,candidate))
                if alternatives:
                    _,changed,i = min(alternatives)
                    statuses["rerouted"] += changed
            state = (start,i,profile,0.,stored,0.,0.,reserve,target,pack)
        elif event=="charge":
            state,node,draw = entry
            start,i,profile,_,stored,wait_total,kwh,reserve,target,pack = state
            location,_,group,power,detour,ports = node
            still_open = {n[2]:n for n in node_list(i,profile,now)}
            if group not in still_open:
                statuses["closed_on_arrival"]+=1
                continue
            vehicle_kw = 105 if profile=="compact" else 145
            # Rows sharing a group use the port count and power of the current scenario.
            begin = max(now,heapq.heappop(heaps[group]))
            duration = charge_minutes(stored-draw,target,pack,min(power,still_open[group][3],vehicle_kw))
            completion = begin+duration
            heapq.heappush(heaps[group],completion)
            waits.append(begin-now)
            stops_by_group[group]+=1
            state = (start,i,profile,location,target,wait_total+begin-now,kwh+max(0,target-stored+draw),reserve,target,pack)
            heapq.heappush(events,(completion+detour/2,next(seq),"leave",state))
            continue
        else:
            state = entry
        start,i,profile,location,stored,wait_total,kwh,reserve,target,pack = state
        energy = cumulative_energy(i,FLEET[profile],shock)
        roster = [n for n in node_list(i,profile,now) if n[0]>location+1e-6]
        nodes = [(location,energy(location),None,0.,0.,0),*roster]
        vehicle_kw = 105 if profile=="compact" else 145
        travel_per_m = BASE_DRIVE[KEYS[i]] / ROUTES[i]["length"]
        choice = "adaptive" if preference=="adaptive_reroute" else preference
        chosen,_ = plan_leg(nodes,0,stored,reserve,pack,target,vehicle_kw,now,travel_per_m,heaps,choice)
        if chosen is None:
            statuses["reserve_infeasible"]+=1
            continue
        node = nodes[chosen]
        drive = (node[0]-location)*travel_per_m
        if node[2] is None:
            statuses["completed"]+=1
            drive_times.append(now+drive-start)
            energies.append(kwh)
        else:
            heapq.heappush(events,(now+drive+node[4]/2,next(seq),"charge",(state,node,node[1]-nodes[0][1])))
    assert sum(v for k,v in statuses.items() if k!="rerouted")==len(drivers)
    sorted_waits = sorted(waits)
    p90 = sorted_waits[math.ceil(.9*len(waits))-1] if waits else 0.
    return dict(drivers=len(drivers),completed=statuses["completed"],rerouted=statuses["rerouted"],
                reserve_infeasible=statuses["reserve_infeasible"],
                closed_on_arrival=statuses["closed_on_arrival"],no_open_alternative=statuses["no_open_alternative"],
                charge_stops=len(waits),mean_stop_wait_min=round(sum(waits)/len(waits),3) if waits else 0,
                p90_stop_wait_min=round(p90,3),wait_over_10=sum(w>10 for w in waits),
                mean_completed_trip_minutes=round(sum(drive_times)/len(drive_times),3) if drive_times else None,
                mean_completed_purchased_kwh=round(sum(energies)/len(energies),3) if energies else None,
                busiest_group=max(stops_by_group,key=stops_by_group.get) if stops_by_group else None)
