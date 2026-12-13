"""Freeze the station evidence used by the capacity sensitivity model."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
NET = WORK / "EVCharge_Genisletilmis_Ag"
PREFIX = "https://esarjradar.com/api/il/"
MANIFEST = {}

def digest(path):
    raw = path.read_bytes()
    MANIFEST[path.relative_to(WORK).as_posix()] = sha256(raw).hexdigest()
    return raw.decode("utf-8-sig")

def rows(path):
    return list(csv.DictReader(digest(path).splitlines()))

def load_osm(path):
    tags = defaultdict(list)
    for item in rows(path):
        if item["evidence"] == "operator_and_distance" and item["strongest_id"]:
            tags[int(item["strongest_id"])].append(
                {k: item[k] for k in ("osm_id", "opening_hours", "access", "nearest_distance_m")})
    return tags

def load_registry(station_ids):
    found = defaultdict(list)
    folder = NET / "inputs" / "registry_replica"
    manifest = json.loads(digest(folder / "manifest.json"))
    for entry in manifest:
        slug = entry["province"]
        path = folder / f"{slug}.json"
        payload = json.loads(digest(path))
        if MANIFEST[path.relative_to(WORK).as_posix()] != entry["sha256"]:
            raise ValueError(f"Registry checksum mismatch: {slug}")
        for item in payload["istasyonlar"]:
            match = re.fullmatch(r"ŞRJ/(\d+)", item.get("epdkNo", ""))
            if match is None:
                continue
            key = int(match.group(1))
            if key not in station_ids:
                continue
            found[key].append(dict(
                name=item.get("ad"), operator=item.get("operator"), total_sockets=item.get("soketSayisi"),
                types=item.get("soketler"), rated_kw=item.get("gucKw"), site_type=item.get("mekanTuru"),
                lat=item.get("enlem"), lon=item.get("boylam"), source=PREFIX + f"{slug}.json",
                source_date=entry["publisher_date"]))
    return found

def prepare():
    network = json.loads(digest(WORK / "EVCharge_Ortak_Yuk" / "inputs" / "network.json"))
    inventory = {int(key): item for key, item in network["sites"].items()}
    known_operators = defaultdict(set)
    for item in rows(NET / "results" / "expanded_route_station_matches.csv"):
        if item["operator"]:
            known_operators[int(item["station_id"])].add(item["operator"])
    reconciliation = {int(r["station_id"]): r for r in rows(NET / "results" / "registry_reconciliation.csv")}
    retail = defaultdict(list)
    for item in rows(NET / "results" / "public_zes_station_observations.csv"):
        if item["epdk_id"]:
            retail[int(item["epdk_id"])].append({
                k: item[k] for k in ("reported_port_labels", "source", "public_status", "observed_time_utc")})
    osm = load_osm(NET / "results" / "independent_osm_inventory.csv")
    registry = load_registry(set(inventory))
    epdk = rows(WORK / "EVCharge_Tarihsel_Veriler" / "results" / "epdk_ac_dc_national.csv")
    sites = [{
        **info,
        "id": station_id,
        "registry": registry[station_id],
        "operator_archive": sorted(known_operators[station_id]),
        "zes_public": retail[station_id],
        "osm_public": osm[station_id],
        "reconciliation": reconciliation.get(station_id, {}),
    } for station_id, info in sorted(inventory.items())]
    snapshot = {"sites": sites, "epdk_dc_monthly": [r for r in epdk if r["technology"] == "DC"], "input_sha256": MANIFEST}
    (HERE / "input" / "station_capacity_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False,
                                                                              separators=(",", ":")), encoding="utf-8")

if __name__ == "__main__":
    prepare()
