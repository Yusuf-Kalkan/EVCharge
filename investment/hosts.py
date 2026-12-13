"""Project screened prospective hosts onto the archived directional routes."""
import json

import numpy as np
from scipy.spatial import cKDTree

from evcover.geometry import chord, xyz
from population import INPUT, district_map, table


def insert_hosts(network, districts):
    hosts = table(INPUT / "prospective_hosts.csv")
    inventory = json.loads((INPUT / "antalya_eligibility_inventory.json").read_text(encoding="utf-8"))
    dc = [r for r in inventory["records"] if r["power_kw"]]
    points = np.array([(float(r["longitude"]), float(r["latitude"])) for r in hosts])
    labels = district_map(points, districts)
    dc_tree = cKDTree(xyz([(r["latitude"], r["longitude"]) for r in dc]))
    separation = dc_tree.query(xyz(points[:, ::-1]))[0]
    new_hosts = []
    for row, label, distance in zip(hosts, labels, separation):
        if not label or distance <= chord(.35):
            continue
        site = row["site_id"]
        place = dict(name=row["name"], lat=float(row["latitude"]), lon=float(row["longitude"]),
                     kind="new_hypothetical_dc", power=0, origin=row["origin"])
        if site in network["sites"]:
            raise ValueError(f"Duplicate candidate id: {site}")
        network["sites"][site] = place
        new_hosts.append((int(site), place))

    archive = json.loads((INPUT / "expanded_corridors.geojson").read_text(encoding="utf-8"))
    geometries = {(f["properties"]["route"], f["properties"]["direction"]): f["geometry"]["coordinates"]
                  for f in archive["features"]}
    for route in network["routes"]:
        geometry = np.array(geometries[route["route"], route["direction"]])
        scale = np.array([111195 * np.cos(np.radians(geometry[:, 1].mean())), 111195])
        xy = geometry * scale
        start = xy[:-1]
        segment = np.diff(xy, axis=0)
        lengths = np.linalg.norm(segment, axis=1)
        chain = np.r_[0, np.cumsum(lengths)]
        for site, place in new_hosts:
            offset = np.array([place["lon"], place["lat"]]) * scale - start
            fraction = np.clip((offset * segment).sum(axis=1) / np.maximum(lengths**2, 1e-9), 0, 1)
            distances = np.linalg.norm(offset - segment * fraction[:, None], axis=1)
            nearest = int(np.argmin(distances))
            # A mapped road within 500 m is a screen, not a verified junction or detour.
            if distances[nearest] <= 500:
                along = (chain[nearest] + fraction[nearest] * lengths[nearest]) / chain[-1]
                route["options"].append([site, along * route["length"], float(distances[nearest]),
                                         place["lat"], place["lon"], 0])
