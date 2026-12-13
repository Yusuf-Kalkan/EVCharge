"""Optional, stratified route check around the five robust sites using an OSRM backend."""
import argparse
import csv
from datetime import date
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from run import EARTH, ROOT, csvout, xyz


SEED = 20261205


def coordinate_fields(origin, site):
    return {f'{prefix}_{axis}': f'{float(row[axis]):.7f}'
            for prefix, row in (('origin', origin), ('site', site))
            for axis in ('latitude', 'longitude')}


def build_sample(demand, sites, per_band):
    demand_xyz = xyz([(float(d["latitude"]), float(d["longitude"])) for d in demand])
    site_xyz = xyz([(float(s["latitude"]), float(s["longitude"])) for s in sites])
    distance = 2 * EARTH * np.arcsin(np.clip(
        np.linalg.norm(demand_xyz[:, None] - site_xyz[None, :], axis=2) / 2, 0, 1
    ))
    nearest = np.argmin(distance, axis=1)
    rng = np.random.default_rng(SEED)
    for j, site in enumerate(sites):
        for low, high in ((1, 3), (3, 5), (5, 8)):
            eligible = np.flatnonzero((nearest == j) & (distance[:, j] >= low)
                                      & (distance[:, j] < high))
            draw = rng.choice(eligible, size=min(per_band, len(eligible)), replace=False)
            for i in sorted(draw):
                yield demand[i], site, float(distance[i, j]), f"{low}-{high}"


def route(base_url, origin, destination):
    coordinates = ";".join(f"{float(p['longitude']):.7f},{float(p['latitude']):.7f}"
                           for p in (origin, destination))
    url = f"{base_url.rstrip('/')}/route/v1/driving/{coordinates}?overview=false&steps=false"
    # OSRM serves a JSON error body for valid requests with no routable path.
    try:
        with urlopen(Request(url, headers={"User-Agent": "Antalya-EV-Coverage-Academic-Audit/1.0"}), timeout=15) as response:
            body = json.load(response)
    except HTTPError as error:
        if error.code != 400:
            raise
        body = json.load(error)
    if body["code"] in {"NoRoute", "NoSegment"}:
        return {"route_status": body["code"], "road_km": None, "minutes": None, "max_snap_m": None}
    if body["code"] != "Ok":
        raise ValueError(f"OSRM error: {body['code']}")
    result = body["routes"][0]
    return dict(route_status="ok", road_km=result["distance"]/1000, minutes=result["duration"]/60,
                max_snap_m=max(p["distance"] for p in body["waypoints"]))


def audit(base_url, output, per_band):
    with (ROOT / "data/antalya_demand_2025.csv").open(encoding="utf-8", newline="") as file:
        demand = [d for d in csv.DictReader(file) if float(d["population_estimate"]) > 0]
    with (ROOT / "results/extended/plans.csv").open(encoding="utf-8", newline="") as file:
        sites = [p for p in csv.DictReader(file) if p["budget"] == "5" and p["plan"] == "robust"]
    rows = []
    audit_date = date.today().isoformat()
    for origin, site, straight, band in build_sample(demand, sites, per_band):
        if rows:
            time.sleep(1.1)
        result = route(base_url, origin, site)
        if result["route_status"] == "ok" and result["max_snap_m"] > 500:
            result["route_status"] = "snap_over_500m"
        rows.append(dict(demand_id=origin["demand_id"], station_id=site["station_id"], band_km=band,
                         straight_km=straight, **coordinate_fields(origin, site),
                         sample_seed=SEED, per_band=per_band, audit_date=audit_date,
                         backend=base_url, **result))
    csvout(output, rows)
    valid = [r for r in rows if r["route_status"] == "ok"]
    if valid:
        ratios = [r["road_km"]/r["straight_km"] for r in valid]
        print(f"{len(valid)}/{len(rows)} valid routes. Median road/straight distance: "
              f"{np.median(ratios):.2f}. Sampled pairs only.")
    else:
        print(f"No valid routes among {len(rows)} sampled pairs; inspect {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osrm", required=True, help="Base URL of a permitted OSRM car backend")
    parser.add_argument("--out", type=Path, default=ROOT / "results/extended/road_audit.csv")
    parser.add_argument("--per-band", type=int, default=2)
    args = parser.parse_args()
    if args.per_band < 1:
        parser.error("--per-band must be positive")
    audit(args.osrm, args.out, args.per_band)
