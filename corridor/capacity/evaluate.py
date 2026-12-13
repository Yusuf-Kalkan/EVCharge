"""Build auditable station-by-scenario availability and queue capacities."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
SCENARIOS = ("documented_floor", "cautious_existing", "registry_upper")
DC = {"CCS", "CCS2", "CCS1", "CHADEMO", "NACS", "GBTDC"}
RISKY_HOURS = {"otel", "avm", "kamu", "sanayi"}
ALL_HOURS = set(range(24))
DAYLIGHT_HOURS = set(range(6, 22))
GRID_SOURCES = "https://epdk.gov.tr/Detay/Icerik/1-3428/enerji-donusumuserbest-erisim-platformu--sarj%40tr"

def number(raw, fallback=None):
    try:
        result = float(raw)
        return result if math.isfinite(result) else fallback
    except (ValueError, TypeError):
        return fallback

def labels(site, corroboration):
    # Use the qualified replica match only. A moved location can retain a legal identifier.
    records = site["registry"]
    replica_safe = site["reconciliation"].get("status") == "in_both"
    replica = records[0] if len(records) == 1 and replica_safe else {}
    times = {x["opening_hours"] for x in site["osm_public"] if x["opening_hours"]}
    osm_hours = next(iter(times)) if len(times) == 1 else ""
    public_zes = [o for o in site["zes_public"] if o["reported_port_labels"]]
    reports = {r["reported_port_labels"] for r in public_zes}
    zes = max(public_zes, key=lambda r: r["observed_time_utc"]) if len(reports) == 1 else {}
    fields = {name: int(value) for name, value in re.findall(r"(?:^|\|)(dc|hpc):(\d+)", zes.get("reported_port_labels", ""))}
    operator = replica.get("operator") or (
        site["operator_archive"][0] if len(site["operator_archive"]) == 1 else "")
    sockets = int(number(replica.get("total_sockets"), 0))
    types = {re.sub(r"[^A-Z0-9]", "", str(t).upper()) for t in replica.get("types", [])}
    if fields and sum(fields.values()) > 0:
        upper_port_hint = sum(fields.values())
        port_source = "public_provider_dc_hpc_labels"
    elif corroboration:
        upper_port_hint = corroboration["dc_connector_labels"]
        port_source = "corroborated_secondary_register_dc_labels"
    elif types and types <= DC and sockets > 0:
        upper_port_hint = sockets
        port_source = "replica_dc_only_socket_labels"
    elif types & DC and sockets > 0:
        # Type listing contains an AC or unspecified type, so it cannot split the count.
        upper_port_hint = 1
        port_source = "mixed_replica_dc_count_unknown"
    else:
        upper_port_hint = 1
        port_source = "archive_has_dc_but_count_unknown"
    grid = site.get("grid", {})
    connection = number(grid.get("verified_connection_kw"))
    sources = [replica.get("source", ""), zes.get("source", "")]
    if corroboration:
        sources.extend(corroboration["sources"])
    sources.extend(f"https://www.openstreetmap.org/{x['osm_id']}" for x in site["osm_public"])
    return dict(
        station_id=site["id"], site_name=site["name"], latitude=site["lat"], longitude=site["lon"],
        asset_status="archived_public_dc" if site["id"] > 0 else "unbuilt_design_hypothesis",
        operator=operator, site_type=replica.get("site_type", ""),
        archive_nominal_dc_kw=number(site["power"], 0),
        registry_nominal_kw=number(replica.get("rated_kw")),
        registry_socket_count=sockets or None, registry_types="|".join(sorted(types)),
        registry_match=site["reconciliation"].get("status", "not_in_reconciliation"),
        registry_date=replica.get("source_date", ""),
        reported_dc_connector_labels=sum(fields.values()) if fields else None,
        corroborated_dc_connector_labels=corroboration.get("dc_connector_labels"),
        corroboration_status=corroboration.get("source_status", ""),
        provider_status=zes.get("public_status", "unknown"),
        provider_observed_utc=zes.get("observed_time_utc", ""),
        osm_opening_hours=osm_hours, feeder_id=grid.get("confirmed_feeder", ""),
        verified_connection_kw=connection if connection is not None and connection > 0 else None,
        verified_simultaneous_ports=None, verified_simultaneous_dc_kw=None,
        load_eligible_port_hint=upper_port_hint, port_count_evidence=port_source,
        source_urls="|".join(dict.fromkeys(v for v in sources if v)),
        core_evidence="archived_public_dc_inventory" if site["id"] > 0 else "unbuilt_no_observed_supply",
    )

def model_hours(raw):
    if raw == "24/7":
        return ALL_HOURS
    match = re.fullmatch(r"(\d\d):(\d\d)-(\d\d):(\d\d)", raw)
    if not match:
        return None
    h0, m0, h1, m1 = map(int, match.groups())
    if h0 > 23 or m0 > 59 or h1 > 24 or m1 > 59 or (h1 == 24 and m1 > 0):
        return None
    start = 60 * h0 + m0
    stop = 60 * h1 + m1
    if stop < start:
        stop += 1440
    if start == stop:
        return None
    return {h for h in range(24) if any(start <= h * 60 + offset <= stop - 60 for offset in (0, 1440))}

def wait_minutes(vehicles_per_hour, ports, service_minutes):
    if vehicles_per_hour == 0:
        return 0.0
    rate = 60 / service_minutes
    utilization = vehicles_per_hour / (ports * rate)
    if utilization >= 1:
        return math.inf
    load = vehicles_per_hour / rate
    term = 1.0
    prefix = 0.0
    for n in range(ports):
        prefix += term
        term *= load / (n + 1)
    tail = term / (1 - utilization)
    return 60 * tail / ((prefix + tail) * (ports * rate - vehicles_per_hour))

def throughput(ports, service_minutes):
    """Rounded down to the nearest 0.001 starts/hour with a ten-minute mean queue target."""
    if ports <= 0 or not service_minutes:
        return 0.0
    lo = 0
    hi = math.ceil(ports * 60000 / service_minutes)
    while lo + 1 < hi:
        guess = (lo + hi) // 2
        if wait_minutes(guess / 1000, ports, service_minutes) <= 10:
            lo = guess
        else:
            hi = guess
    return lo / 1000

def modeled_capacity(evidence, scenario, national_energy, national_minutes):
    observed_hours = model_hours(evidence["osm_opening_hours"])
    if observed_hours is not None:
        hours = observed_hours
        schedule = "osm_tag_unverified"
    elif scenario == "cautious_existing" and evidence["site_type"] in RISKY_HOURS:
        hours = DAYLIGHT_HOURS
        schedule = "daylight_only_hypothesis_closed_outside_06_22"
    else:
        hours = ALL_HOURS
        schedule = "all_hours_hypothesis"

    nominal = evidence["archive_nominal_dc_kw"]
    ports, total_kw, per_port, minutes = 0, 0.0, 0.0, None
    if evidence["asset_status"] == "archived_public_dc" and nominal > 0 and scenario != "documented_floor":
        # Use the smaller comparable DC rating if the stable replica and the archive differ.
        # For a mixed site the registry maximum does not identify a DC unit by itself.
        dc_types = set(filter(None, evidence["registry_types"].split("|")))
        second = evidence["registry_nominal_kw"]
        rated = min(nominal, second) if dc_types and dc_types <= DC and second and second > 0 else nominal
        if scenario == "cautious_existing":
            ports = 1
            total_kw = min(90, 0.55 * rated)
            minimum_minutes, overhead = national_minutes, 5.0
        else:
            ports = min(4, evidence["load_eligible_port_hint"])
            # One maximum rating is the common power budget used for this exploratory case.
            total_kw = min(ports * 160, 0.80 * rated)
            minimum_minutes, overhead = 0.85 * national_minutes, 3.0
        if evidence["verified_connection_kw"]:
            total_kw = min(total_kw, evidence["verified_connection_kw"])
        per_port = total_kw / ports
        minutes = round(max(minimum_minutes, national_energy * 60 / per_port) + overhead, 6)
    cap = throughput(ports, minutes)
    fields = ("station_id", "operator", "site_type", "feeder_id", "latitude", "longitude", "asset_status")
    return dict(**{key: evidence[key] for key in fields}, scenario=scenario, ports=ports,
                vehicles_per_hour=cap, effective_kw_per_port=round(per_port, 5),
                simultaneous_dc_kw=round(total_kw, 5), service_minutes=minutes,
                access_schedule=schedule, available_hours="|".join(map(str, sorted(hours))),
                source_type=evidence["port_count_evidence"], capacity_verified=False)

def funded_capacity(ports, simultaneous_dc_kw, energy_kwh, national_minutes=36.1):
    """Scenario capacity of an optional funded design, never an observed installation."""
    if ports <= 0 or simultaneous_dc_kw <= 0:
        return 0.0
    minutes = max(national_minutes, 60 * energy_kwh * ports / simultaneous_dc_kw)
    return throughput(ports, minutes)

def write(name, data):
    with (HERE / "output" / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def main():
    source = json.loads((HERE / "input" / "station_capacity_snapshot.json").read_text(encoding="utf-8"))
    months = [item for item in source["epdk_dc_monthly"]
              if item["counts_agree"].lower() == "true"]
    assert len(months) == 2
    sessions = sum(int(x["sessions"]) for x in months)
    energy = sum(1000 * float(x["energy_mwh"]) for x in months) / sessions
    minutes = 60 * sum(float(x["reported_charge_hours"]) for x in months) / sessions
    manual = json.loads((HERE / "input" / "connector_corroboration.json").read_text(encoding="utf-8-sig"))
    corroborated = {item["station_id"]: item for item in manual}
    assert len(corroborated) == len(manual)
    assert all(item["simultaneous_dc_kw"] is None and item["observed_availability"] is None for item in manual)
    evidence = [labels(site, corroborated.get(site["id"], {})) for site in source["sites"]]
    assert len({r["station_id"] for r in evidence}) == len(evidence) == 1068
    scenarios = [modeled_capacity(r, s, energy, minutes) for r in evidence for s in SCENARIOS]
    assert all(r["vehicles_per_hour"] == 0 and r["ports"] == 0 for r in scenarios
               if r["scenario"] == "documented_floor" or r["station_id"] < 0)
    assert all(wait_minutes(r["vehicles_per_hour"], r["ports"], r["service_minutes"]) <= 10
               for r in scenarios if r["ports"] > 0)
    by_key = {(r["station_id"], r["scenario"]): r for r in scenarios}
    assert all(by_key[i, "cautious_existing"]["vehicles_per_hour"] <=
               by_key[i, "registry_upper"]["vehicles_per_hour"]
               for i in {r["station_id"] for r in evidence})
    counter = Counter(r["registry_match"] for r in evidence)
    validation = dict(stations=len(evidence), rows=len(scenarios), e_epdk_kwh=energy, t_epdk_min=minutes,
                      epdk_sessions=sessions, months=[r["month"] for r in months], counts=dict(counter),
                      provider_dc_hpc_matches=sum(r["reported_dc_connector_labels"] is not None for r in evidence),
                      secondary_corroborated_connector_sites=len(corroborated),
                      sites_with_parseable_osm_hours=sum(model_hours(r["osm_opening_hours"]) is not None for r in evidence),
                      site_capacity_verified=0, confirmed_feeders=sum(bool(r["feeder_id"]) for r in evidence),
                      sources={"official_station_interface": GRID_SOURCES,
                               "official_market_index": "https://epdk.gov.tr/Detay/Icerik/3-0-222/sarj-hizmeti-piyasasi-istatistikler",
                               "epdk_releases": [r["source_url"] for r in months]},
                      summaries=[dict(scenario=s,
                                      sites_with_modeled_capacity=sum(r["ports"] > 0 for r in scenarios if r["scenario"] == s),
                                      modeled_ports=sum(r["ports"] for r in scenarios if r["scenario"] == s),
                                      median_vehicles_per_hour=median([r["vehicles_per_hour"] for r in scenarios
                                                                      if r["scenario"] == s and r["ports"] > 0] or [0]))
                                 for s in SCENARIOS])
    write("station_capacity.csv", scenarios)
    write("station_evidence.csv", evidence)
    (HERE / "output" / "capacity_validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")
    print(json.dumps(validation, ensure_ascii=True))

if __name__ == "__main__":
    main()
