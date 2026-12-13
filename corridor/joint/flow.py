"""Reused integer flow and corridor geometry from the shared-load analysis."""
import math
from collections import defaultdict, deque
from functools import lru_cache

TICKS = 1000
WAIT = 10

@lru_cache
def throughput(ports, minutes):
    """Largest flow on the grid satisfying Erlang C's mean waiting-time target."""
    low, high = 0, math.ceil(ports * 60 / minutes * TICKS)
    while high - low > 1:
        middle = (high + low) // 2
        rate = middle / TICKS
        load = rate * minutes / 60
        tail = load ** ports / (math.factorial(ports) * (1 - load / ports))
        p_wait = tail / (sum(load ** k / math.factorial(k) for k in range(ports)) + tail)
        if p_wait * 60 / (ports * 60 / minutes - rate) <= WAIT:
            low = middle
        else:
            high = middle
    return low


def allocate(demand, eligible, capacities, allowed_routes):
    """Integral Dinic flow with a residual min-cut certificate."""
    allowed_routes = tuple(allowed_routes)
    connected = set().union(*(eligible[i] for i in allowed_routes))
    capacities = {site:n for site,n in capacities.items() if site in connected}
    source, sink = 0, 1
    route_nodes = {i:j for j,i in enumerate(allowed_routes,2)}
    sites = {site:j for j,site in enumerate(sorted(capacities),2+len(route_nodes))}
    graph = [[] for _ in range(2+len(route_nodes)+len(sites))]
    original = []

    def link(a,b,capacity):
        edge = [b,len(graph[b]),capacity]
        graph[a].append(edge)
        graph[b].append([a,len(graph[a])-1,0])
        original.append((a,b,capacity))
        return edge

    for i,a in route_nodes.items():
        link(source,a,demand[i])
        for site in sorted(eligible[i] & capacities.keys()):
            link(a,sites[site],demand[i])
    sinks = {site:link(a,sink,capacities[site]) for site,a in sites.items()}
    total = 0
    while True:
        level = [-1]*len(graph)
        level[source] = 0
        queue = deque([source])
        while queue:
            a = queue.popleft()
            for b,_,remaining in graph[a]:
                if remaining and level[b]<0:
                    level[b] = level[a]+1
                    queue.append(b)
        if level[sink]<0:
            cut = sum(cap for a,b,cap in original if level[a]>=0 and level[b]<0)
            assert cut==total
            loads = {site:capacities[site]-edge[2] for site,edge in sinks.items()}
            assert sum(loads.values())==total
            return total,loads
        offsets = [0]*len(graph)

        def push(a, amount):
            if a==sink:
                return amount
            while offsets[a]<len(graph[a]):
                edge = graph[a][offsets[a]]
                b, reverse, remaining = edge
                if remaining and level[b]==level[a]+1:
                    sent = push(b,min(amount,remaining))
                    if sent:
                        edge[2]-=sent
                        graph[b][reverse][2]+=sent
                        return sent
                offsets[a]+=1
            return 0

        while sending:=push(source,sum(demand)):
            total+=sending


def cluster(sites, ids):
    parent = {sid: sid for sid in ids}
    def root(sid):
        while sid != parent[sid]:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid
    ordered = sorted(ids, key=lambda s: (sites[s]["lat"], s))
    for i, a in enumerate(ordered):
        for b in ordered[i+1:]:
            lat_a, lat_b = sites[a]["lat"], sites[b]["lat"]
            y = (lat_b - lat_a) * 111195
            if y > 150:
                break
            dx = (sites[a]["lon"] - sites[b]["lon"]) * 111195 * math.cos(math.radians((lat_a+lat_b)/2))
            if math.hypot(dx,y) <= 150:
                roots = sorted((root(a),root(b)))
                parent[roots[1]] = roots[0]
    return {sid: root(sid) for sid in ids}


def screening(route, selected, tight):
    def allowed(point, active):
        detour = route["detour"].get(str(point[0]))
        return (active or detour <= 300) if detour is not None else point[2] <= (250 if tight else 2000)
    points = {p[0]: p for p in route["active"] if allowed(p,True)}
    points.update({p[0]: p for p in route["options"] if p[0] in selected and allowed(p,False)})
    return points


def route_gaps(route, points, groups):
    positions = defaultdict(list)
    for sid, point in points.items():
        positions[groups[sid]].append(point)
    representatives = {gid: min(points, key=lambda p: (p[2],-p[5],p[0]))[1]
                       for gid, points in positions.items()}
    length = route["length"]
    ordered = sorted((min(position,length),gid) for gid,position in representatives.items())
    marks = [0,*[position for position,_ in ordered],length]
    gaps = [(b-a)/1000 for a,b in zip(marks,marks[1:])]
    normal = round(max(gaps),3)
    losses = {gid: max(normal,round(gaps[i]+gaps[i+1],3)) for i,(_,gid) in enumerate(ordered)}
    return normal, losses

