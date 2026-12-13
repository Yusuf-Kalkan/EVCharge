"""Replay coverage, road-count changes and financial ceilings with new evidence."""
import argparse
import csv
import json
import math
import re
import sqlite3
import struct
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
KONTUR = ROOT / "kontur_antalya.csv"


def write(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def extract_kontur(bounds):
    """Use published 3857 hexagon envelope midpoints and retain Antalya centers."""
    from population import district_map
    source = ROOT / "kontur_population_TR_20261201.gpkg"
    with sqlite3.connect(source) as connection:
        assert connection.execute("select srs_id from gpkg_geometry_columns where table_name='population'").fetchone() == (3857,)
        rows = []
        for code, population, geom in connection.execute("select h3, population, geom from population where population>0"):
            if geom[:4] != bytes((71, 80, 0, 3)):
                raise ValueError("Unexpected Kontur GeoPackage geometry envelope")
            x0, x1, y0, y1 = struct.unpack_from("<4d", geom, 8)
            lon = math.degrees((x0 + x1) / (2 * 6378137))
            if not 29 <= lon <= 33:
                continue
            lat = math.degrees(math.atan(math.sinh((y0 + y1) / (2 * 6378137))))
            if 35.5 <= lat <= 38:
                rows.append((code, lat, lon, population))
    districts = district_map(np.array([(x[2], x[1]) for x in rows]), bounds)
    with KONTUR.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["h3", "lat", "lon", "population", "district"])
        writer.writerows((*r, d) for r, d in zip(rows, districts) if d)


def cover():
    from baseline import run
    from evcover.geometry import chord, coverage
    from population import INPUT, calibrated_population, table
    coords, _, world, bounds, _ = calibrated_population()
    if not KONTUR.exists():
        extract_kontur(bounds)
    rows = table(KONTUR)
    kontur = np.array([(float(r["lon"]), float(r["lat"])) for r in rows])
    weights = np.array([float(r["population"]) for r in rows])
    districts = np.array([r["district"] for r in rows])
    for row in table(INPUT / "adnks_antalya_2025.csv"):
        mask = districts == row["district"]
        weights[mask] *= int(row["population"]) / weights[mask].sum()
    assert abs(weights.sum() - world.sum()) < .001
    inventory = json.loads((INPUT / "evcharge_antalya_snapshot.json").read_text(encoding="utf-8"))["records"]
    existing, candidates = run.prep(inventory)
    site_index = cKDTree(run.points(existing))
    data = {"worldpop": (coords, world), "kontur": (kontur, weights)}
    result = []
    for radius in (3, 5, 8):
        instances, plans = {}, {}
        for name, (coords, weights) in data.items():
            points = run.xyz(coords[:, ::-1])
            unserved = site_index.query(points)[0] > chord(radius)
            matrix = coverage(points[unserved], run.points(candidates), radius)
            gain_weights = weights[unserved]
            chosen, solver, _ = run.solve_cardinality_milp(matrix, gain_weights, 5)
            if solver.status != 0:
                raise RuntimeError(solver.message)
            instances[name] = matrix, gain_weights, len(weights)
            plans[name] = chosen
        for name, plan in plans.items():
            for evaluation, (matrix, weights, count) in instances.items():
                gain = np.dot(weights, run.union(matrix, plan))
                best = np.dot(weights, run.union(matrix, plans[evaluation]))
                result.append(dict(radius_km=radius, chosen_with=name, evaluated_on=evaluation,
                                   cells=count, newly_covered=round(gain, 2),
                                   pct_of_evaluation_optimum=round(gain / best * 100, 4),
                                   identical_sites=len(set(plans["worldpop"]) & set(plans["kontur"])),
                                   station_ids="|".join(str(candidates[i]["station_id"]) for i in plan)))
    write("population_cross_check.csv", result)


def road_counts():
    from PyPDF2 import PdfReader
    code = r"695-09|695-10|350-04|350-05|400-09"
    number = r"\d{1,3}(?:\.\d{3})+|\d+"
    pattern = re.compile(rf"(?m)(?:^|\n)\s*(\d+)\s*ANTALYA\s+({code})\s+(\d+)\s+(\d+)\s+(\S+)\s+({number})\s+({number})")
    yearly = {}
    for year in (2024, 2025):
        report = PdfReader(ROOT / f"kgm_{year}_trafik_ulasim.pdf")
        rows = {}
        for page in (58, 159, 160, 161, 162, 163):
            for region, code, part, length, method, total, cars in pattern.findall(report.pages[page-1].extract_text()):
                record = tuple(int(x.replace(".", "")) for x in (total, cars))
                if not 0 < record[1] <= record[0] < 200000:
                    raise ValueError(f"Invalid KGM line {year} {code}/{part}: {record}")
                rows[region, code, part] = page, int(length), method, *record
        yearly[year] = rows
    combined = []
    for key in sorted(yearly[2024].keys() & yearly[2025].keys()):
        a, b = yearly[2024][key], yearly[2025][key]
        combined.append(dict(region=key[0], section=key[1], part=key[2], page_2024=a[0], page_2025=b[0],
                             km_2024=a[1], km_2025=b[1], method_2024=a[2], method_2025=b[2],
                             cars_2024=a[4], cars_2025=b[4], vehicles_2024=a[3], vehicles_2025=b[3],
                             car_change_pct=round(100*(b[4] / a[4] - 1), 3)))
    assert next(r for r in combined if r["region"]=="3" and r["section"]=="695-09")["cars_2025"]==3232
    write("kgm_matched_2024_2025.csv", combined)


def finance():
    from investment_screen import ENERGY_PER_SESSION, REAL_ANNUITY
    rows = []
    # User dossier prices; VAT, revenue-share base, loss and fee are scenario conventions.
    for supply, energy in (("AG", 5.93), ("OG", 4.81)):
        for host in (.10, .15):
            retail = 13.56 / 1.20
            margin = retail * (1 - host - .02) - energy / .95
            for capex in (3_200_000, 4_500_000):
                fixed = 380_000
                threshold = (fixed + capex / REAL_ANNUITY) / (365 * ENERGY_PER_SESSION * margin)
                for utilization in (.087074, .128, .20, .25, .30):
                    sessions = 2 * 1440 * utilization / 36.1
                    npv = REAL_ANNUITY * (365 * sessions * ENERGY_PER_SESSION * margin - fixed) - capex
                    rows.append(dict(supply_case=supply, host_revenue_share=host, energy_tl_kwh=energy,
                                     effective_margin_tl_kwh=round(margin,4), capex_tl=capex,
                                     utilization_pct=round(utilization*100,4),
                                     break_even_daily_increment=round(threshold,3),
                                     break_even_use_pct=round(threshold*36.1/2880*100,3),
                                     npv_ceiling_tl=round(npv)))
    write("financial_threshold_recheck.csv", rows)


def replay_traffic(project):
    from investment_screen import OUTPUT
    from population import INPUT, table
    from portfolio import Market, finance as cashflow
    measured = table(RESULTS / "kgm_matched_2024_2025.csv")
    directions = {(r["route"], r["direction"]): r["traffic_refs"].split("|")
                  for r in table(project / "corridor/demand/inputs/direction_capacity.csv")}
    routes = json.loads((INPUT / "network.json").read_text(encoding="utf-8"))["routes"]
    prior = next(r for r in table(OUTPUT / "portfolio_decisions.csv")
                 if r["scenario"] == "reference" and r["budget_tl"] == "9000000")
    pairs = set(zip(prior["site_ids"].split("|"), prior["added_ports"].split("|")))
    plan = [r for r in table(OUTPUT / "site_scenarios.csv")
            if r["scenario"] == "reference" and (r["site_id"], r["added_ports"]) in pairs]
    assert len(plan) == len(pairs) == 2
    capex = sum(int(r["capex_tl"]) for r in plan)
    fixed = sum(int(r["annual_fixed_tl"]) for r in plan)
    ports = sum(int(r["added_ports"]) for r in plan)
    market = Market(symmetric_attraction=True)
    original = market.hours.copy()
    output = []
    for road in ("none", "D350", "D400", "D695"):
        # Match the same subsection length and a stable automated count method.
        observations = [r for r in measured if r["section"].startswith(road[1:] + "-")
                        and r["km_2024"] == r["km_2025"] and r["method_2024"] == r["method_2025"]
                        and r["method_2024"].startswith(("OTSS", "TSS"))]
        proxy = (sum(int(r["cars_2025"])*int(r["km_2025"]) for r in observations) /
                 sum(int(r["cars_2024"])*int(r["km_2024"]) for r in observations)) if observations else 1
        matched = [i for i,r in enumerate(routes) if road in directions[r["route"],r["direction"]]]
        for summer in (1, 1.25, 1.35):
            market.hours = original.copy()
            market.hours[:, matched, :] *= proxy
            market.hours[1, :, :] *= summer
            for usage in (.25,.30):
                settings = dict(market.settings["reference"], utilization_cap=usage)
                local, transit = market.flows(plan, "reference", settings)
                value = cashflow(capex, fixed, local + transit, 4, ports, 36.1)
                output.append(dict(road_test=road, matched_kgm_subsections=len(observations),
                                   affected_route_directions=len(matched), road_factor=round(proxy,5),
                                   extra_summer_transit_multiplier=summer, utilization_pct=usage*100,
                                   incremental_local_daily=round(float(local),4),
                                   incremental_transit_daily=round(float(transit),4), npv_tl=value["npv_tl"]))
    write("traffic_fixed_portfolio_replay.csv",output)


def dundee():
    profile = ROOT / "dundee_aggregate_hourly.csv"
    if profile.exists() and not (ROOT / "dundee_2024.csv").exists():
        return
    hourly, metrics = [], []
    for year in (2024, 2025):
        with (ROOT / f"dundee_{year}.csv").open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        seen, hours = set(), Counter()
        energy, duration = [], []
        for row in records:
            if row["Connector Type"].strip().lower() not in {"rapid", "ultra_rapid"}:
                continue
            try:
                h, m, s = (int(v) for v in row["Duration"].split(":"))
                minutes = h*60 + m + s/60
                start = datetime.strptime(row["Start"], "%d/%m/%Y %H:%M")
                kwh = float(row["Consum(kWh)"])
            except (ValueError, TypeError):
                continue
            if start.year != year or not 0 < kwh <= 250 or not 0 < minutes <= 8*60 or row["SDR ID"] in seen:
                continue
            seen.add(row["SDR ID"])
            hours[start.hour] += 1
            energy.append(kwh)
            duration.append(minutes)
        assert sum(hours.values()) == len(duration) > 10000
        hourly.extend(dict(year=year, hour=hour, sessions=hours[hour]) for hour in range(24))
        metrics.append(dict(year=year, all_records=len(records), rapid_valid=len(duration),
                            median_kwh=round(float(np.median(energy)),3),
                            median_duration_min=round(float(np.median(duration)),3),
                            p75_duration_min=round(float(np.percentile(duration,75)),3)))
    write("dundee_summary.csv", metrics)
    write("dundee_aggregate_hourly.csv", hourly)


def replay_dundee():
    from investment_screen import OUTPUT
    from population import table
    from portfolio import Market, finance as cashflow
    previous = next(r for r in table(OUTPUT / "portfolio_decisions.csv")
                    if r["scenario"]=="reference" and r["budget_tl"]=="9000000")
    keys = set(zip(previous["site_ids"].split("|"), previous["added_ports"].split("|")))
    plan = [r for r in table(OUTPUT / "site_scenarios.csv")
            if r["scenario"]=="reference" and (r["site_id"],r["added_ports"]) in keys]
    cost = sum(int(r["capex_tl"]) for r in plan)
    fixed = sum(int(r["annual_fixed_tl"]) for r in plan)
    market = Market(symmetric_attraction=True)
    baseline = market.local_hours.copy()
    profiles = table(RESULTS / "dundee_aggregate_hourly.csv")
    summary = {r["year"]:r for r in table(RESULTS / "dundee_summary.csv")}
    rows=[]
    for year in ("model", "2024", "2025"):
        counts = np.array([int(r["sessions"]) for r in profiles if r["year"]==year])
        market.local_hours = baseline if year=="model" else counts/counts.sum()
        assert len(market.local_hours)==24
        durations = [(36.1,"reference")]
        if year in summary:
            durations.append((float(summary[year]["p75_duration_min"]),"external_p75_both_segments"))
        for minutes, scenario in durations:
            for cap in (.25,.30):
                settings = dict(market.settings["reference"], utilization_cap=cap, minutes_per_session=minutes)
                local, transit = market.flows(plan,"reference",settings)
                npv=cashflow(cost,fixed,local+transit,4,4,minutes)["npv_tl"]
                rows.append(dict(local_hour_profile=year,duration_case=scenario,minutes=minutes,
                                 utilization_pct=cap*100,local_daily=round(float(local),4),
                                 transit_daily=round(float(transit),4),npv_tl=npv))
    write("dundee_fixed_portfolio_replay.csv", rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=ROOT.parent / "EVCharge_Kullanim_Denetimi")
    parser.add_argument("--skip-road-extraction", action="store_true")
    parser.add_argument("--replay-archived", action="store_true")
    args=parser.parse_args()
    sys.path.insert(0, str(args.project.resolve() / "investment"))
    RESULTS.mkdir(exist_ok=True)
    if not (args.skip_road_extraction or args.replay_archived):
        road_counts()
    finance()
    cover()
    replay_traffic(args.project.resolve())
    if not args.replay_archived:
        dundee()
    replay_dundee()
