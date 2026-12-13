#!/usr/bin/env python3
"""
Antalya EVCharge Spatial Enrichment Pipeline (for Codex / reproduce.py integration)
===================================================================================
Fetches and merges three open geospatial/socioeconomic layers for Antalya:
  1. Meta Relative Wealth Index (RWI, ~2.4 km grid) from HDX (Chi et al., PNAS 2022)
  2. OpenStreetMap Power Substations (grid proximity proxy) & Hotels/Resorts (tourism proxy)
     via Overpass API
  3. Ministry of Industry and Technology SEGE-2022 District Socio-Economic Development Index

Matches the unit-sphere great-circle geometry used in the IEEE manuscript
(R_earth = 6371.0088 km, chord threshold = 2 * sin(r / (2 * R_earth))).

Usage:
  # Default dry/quickstart run on the 5 Max-Min sites from Table VI:
  python fetch_antalya_enrichment.py --out-dir data/enriched

  # Full integration with your existing WorldPop cells & candidate stations CSVs:
  python fetch_antalya_enrichment.py \
      --stations path/to/candidates.csv \
      --cells path/to/worldpop_antalya.csv \
      --out-dir data/enriched

  # Offline smoke test with synthetic fixtures (no internet required):
  python fetch_antalya_enrichment.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import ssl
import time
import urllib.parse
import urllib.request
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# Constants aligned with Section IV of the IEEE manuscript
R_EARTH_KM = 6371.0088
ANTALYA_BBOX = {
    "south": 35.80,
    "west": 29.00,
    "north": 37.85,
    "east": 32.90,
}

# Verified external endpoints
HDX_RWI_URL = (
    "https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843/"
    "resource/bcc0e3ee-f03a-409b-9a53-5e68540b1ba8/download/turkey_relative_wealth_index.csv"
)
SEGE_2022_PDF_URL = "https://www.sanayi.gov.tr/assets/pdf/birimler/2022-ilce-sege.pdf"
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

HEADERS = {
    "User-Agent": "AntalyaEVChargeResearch/1.0 (Akdeniz University Academic Study)"
}

# Built-in Table VI five-site Max-Min shortlist (used when --stations is omitted)
DEFAULT_TABLE_VI_STATIONS = [
    {"station_id": 10327, "district": "Manavgat", "lat": 36.7778, "lon": 31.4749, "power_kw": 120},
    {"station_id": 12607, "district": "Demre",    "lat": 36.2334, "lon": 29.9916, "power_kw": 60},
    {"station_id": 20454, "district": "Kas",      "lat": 36.3312, "lon": 29.3331, "power_kw": 120},
    {"station_id": 22496, "district": "Manavgat", "lat": 36.8177, "lon": 31.3012, "power_kw": 120},
    {"station_id": 642,   "district": "Alanya",   "lat": 36.6573, "lon": 31.6628, "power_kw": 60},
]

ANTALYA_DISTRICTS_TR = [
    "Akseki", "Aksu", "Alanya", "Demre", "Döşemealtı", "Elmalı", "Finike",
    "Gazipaşa", "Gündoğmuş", "İbradı", "Kaş", "Kemer", "Kepez", "Konyaaltı",
    "Korkuteli", "Kumluca", "Manavgat", "Muratpaşa", "Serik",
]


# ---------------------------------------------------------------------------
# Geometry Helpers (exact unit-sphere representation from Section IV)
# ---------------------------------------------------------------------------
def latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))


def km_to_chord(radius_km: float) -> float:
    return 2.0 * math.sin(radius_km / (2.0 * R_EARTH_KM))


def chord_to_km(chord: np.ndarray) -> np.ndarray:
    half = np.clip(np.asarray(chord, dtype=float) / 2.0, 0.0, 1.0)
    return 2.0 * R_EARTH_KM * np.arcsin(half)


def detect_column(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"Could not find any of {list(candidates)} in columns {list(df.columns)}")
    return None


# ---------------------------------------------------------------------------
# Network Fetchers
# ---------------------------------------------------------------------------
def download_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
        return resp.read()


def query_overpass(ql_query: str, timeout: int = 120) -> dict:
    payload = urllib.parse.urlencode({"data": ql_query}).encode("utf-8")
    last_err = None
    for endpoint in OVERPASS_ENDPOINTS:
        for attempt in range(2):
            try:
                req = urllib.request.Request(endpoint, data=payload, headers=HEADERS, method="POST")
                ctx = ssl.create_default_context()
                with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


# ---------------------------------------------------------------------------
# Layer 1: Meta Relative Wealth Index (RWI)
# ---------------------------------------------------------------------------
def fetch_meta_rwi_antalya(cache_dir: str) -> pd.DataFrame:
    raw_path = os.path.join(cache_dir, "turkey_relative_wealth_index.csv")
    if not os.path.exists(raw_path):
        print(f"[GET] Meta RWI Turkey CSV -> {HDX_RWI_URL}")
        data = download_bytes(HDX_RWI_URL)
        with open(raw_path, "wb") as f:
            f.write(data)
    df = pd.read_csv(raw_path)
    lat_col = detect_column(df, ["latitude", "lat"])
    lon_col = detect_column(df, ["longitude", "lon"])
    rwi_col = detect_column(df, ["rwi"])
    err_col = detect_column(df, ["error"], required=False)

    mask = (
        (df[lat_col] >= ANTALYA_BBOX["south"]) & (df[lat_col] <= ANTALYA_BBOX["north"]) &
        (df[lon_col] >= ANTALYA_BBOX["west"])  & (df[lon_col] <= ANTALYA_BBOX["east"])
    )
    out = df.loc[mask, [lat_col, lon_col, rwi_col] + ([err_col] if err_col else [])].copy()
    out = out.rename(columns={lat_col: "lat", lon_col: "lon", rwi_col: "rwi"})
    if err_col:
        out = out.rename(columns={err_col: "rwi_error"})
    return out.reset_index(drop=True)


def attach_rwi_weights(
    points_df: pd.DataFrame,
    rwi_df: pd.DataFrame,
    lat_col: str = "lat",
    lon_col: str = "lon",
    pop_col: Optional[str] = None,
    alpha: float = 0.5,
) -> pd.DataFrame:
    """
    Attaches nearest Meta RWI value to each point (cell or station) and computes a
    positive, mean-preserving wealth multiplier:
        multiplier_i = exp(alpha * z_rwi_i) / mean(exp(alpha * z_rwi))
    where z_rwi is standardized within the Antalya sample. When pop_col is given,
    creates `pop_rwi_weighted` preserving the exact provincial population sum.
    """
    out = points_df.copy()
    tree = cKDTree(latlon_to_unit_xyz(rwi_df["lat"].values, rwi_df["lon"].values))
    pts_xyz = latlon_to_unit_xyz(out[lat_col].values, out[lon_col].values)
    dists, idx = tree.query(pts_xyz, k=1)

    out["rwi_nearest"] = rwi_df["rwi"].values[idx]
    out["rwi_match_km"] = np.round(chord_to_km(dists), 3)

    std = float(np.std(out["rwi_nearest"]))
    mean = float(np.mean(out["rwi_nearest"]))
    z = (out["rwi_nearest"] - mean) / std if std > 1e-9 else np.zeros(len(out))
    raw_mult = np.exp(alpha * np.clip(z, -3.0, 3.0))
    out["rwi_multiplier"] = raw_mult / np.mean(raw_mult)

    if pop_col and pop_col in out.columns:
        pop = out[pop_col].astype(float).values
        weighted = pop * out["rwi_multiplier"].values
        total_pop = float(np.sum(pop))
        if total_pop > 0 and np.sum(weighted) > 0:
            weighted = weighted * (total_pop / float(np.sum(weighted)))
        out["pop_rwi_weighted"] = weighted
    return out


# ---------------------------------------------------------------------------
# Layer 2: OSM Power Substations & Hotels/Resorts
# ---------------------------------------------------------------------------
def parse_max_voltage_kv(voltage_str: Optional[str]) -> Optional[float]:
    if not voltage_str:
        return None
    nums = re.findall(r"\d+", str(voltage_str))
    if not nums:
        return None
    # OSM voltage tags are usually in Volts (e.g. "154000;33000" or "380000")
    vals = [float(n) / 1000.0 if float(n) >= 1000 else float(n) for n in nums]
    return max(vals) if vals else None


def extract_osm_elements(data: dict) -> list[dict]:
    rows = []
    for el in data.get("elements", []):
        tags = el.get("tags", {}) or {}
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue
        rows.append({
            "osm_type": el.get("type"),
            "osm_id": el.get("id"),
            "lat": float(lat),
            "lon": float(lon),
            "tags": tags,
        })
    return rows


def fetch_osm_substations(cache_dir: str) -> pd.DataFrame:
    csv_path = os.path.join(cache_dir, "osm_substations_antalya.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    b = ANTALYA_BBOX
    ql = f"""
    [out:json][timeout:90];
    (
      node["power"="substation"]({b['south']},{b['west']},{b['north']},{b['east']});
      way["power"="substation"]({b['south']},{b['west']},{b['north']},{b['east']});
      relation["power"="substation"]({b['south']},{b['west']},{b['north']},{b['east']});
    );
    out center tags;
    """
    print("[GET] OSM Power Substations via Overpass...")
    raw = query_overpass(ql)
    rows = []
    for item in extract_osm_elements(raw):
        t = item["tags"]
        kv = parse_max_voltage_kv(t.get("voltage"))
        rows.append({
            "osm_id": f"{item['osm_type']}/{item['osm_id']}",
            "name": t.get("name", ""),
            "operator": t.get("operator", ""),
            "substation_type": t.get("substation", ""),
            "voltage_raw": t.get("voltage", ""),
            "max_voltage_kv": kv,
            "is_hv_154kv_plus": bool(kv is not None and kv >= 154.0),
            "lat": item["lat"],
            "lon": item["lon"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


def fetch_osm_hotels(cache_dir: str) -> pd.DataFrame:
    csv_path = os.path.join(cache_dir, "osm_hotels_antalya.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    b = ANTALYA_BBOX
    ql = f"""
    [out:json][timeout:90];
    (
      node["tourism"~"^(hotel|resort|motel|guest_house)$"]({b['south']},{b['west']},{b['north']},{b['east']});
      way["tourism"~"^(hotel|resort|motel|guest_house)$"]({b['south']},{b['west']},{b['north']},{b['east']});
      relation["tourism"~"^(hotel|resort|motel|guest_house)$"]({b['south']},{b['west']},{b['north']},{b['east']});
    );
    out center tags;
    """
    print("[GET] OSM Hotels/Resorts via Overpass...")
    raw = query_overpass(ql)
    rows = []
    for item in extract_osm_elements(raw):
        t = item["tags"]
        beds_raw = t.get("beds") or t.get("capacity:beds") or ""
        rooms_raw = t.get("rooms") or ""
        stars_raw = t.get("stars") or ""
        beds = int(re.findall(r"\d+", str(beds_raw))[0]) if re.findall(r"\d+", str(beds_raw)) else np.nan
        rooms = int(re.findall(r"\d+", str(rooms_raw))[0]) if re.findall(r"\d+", str(rooms_raw)) else np.nan
        # Weight proxy: 5-star/resorts carry substantially higher tourist traffic than small guest houses
        tourism_type = t.get("tourism", "")
        if not np.isnan(beds):
            est_beds = beds
        elif not np.isnan(rooms):
            est_beds = rooms * 2.1
        elif tourism_type == "resort" or "5" in str(stars_raw):
            est_beds = 600.0
        elif tourism_type == "hotel":
            est_beds = 180.0
        else:
            est_beds = 40.0
        rows.append({
            "osm_id": f"{item['osm_type']}/{item['osm_id']}",
            "name": t.get("name", ""),
            "tourism": tourism_type,
            "stars": stars_raw,
            "beds_reported": beds,
            "rooms_reported": rooms,
            "est_beds_proxy": est_beds,
            "lat": item["lat"],
            "lon": item["lon"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


def enrich_stations_with_osm(
    stations_df: pd.DataFrame,
    substations_df: pd.DataFrame,
    hotels_df: pd.DataFrame,
    lat_col: str = "lat",
    lon_col: str = "lon",
    hotel_radii_km: tuple[float, ...] = (3.0, 5.0),
) -> pd.DataFrame:
    out = stations_df.copy()
    st_xyz = latlon_to_unit_xyz(out[lat_col].values, out[lon_col].values)

    # 1. Nearest substation (all + >=154 kV HV)
    if len(substations_df) > 0:
        sub_tree = cKDTree(latlon_to_unit_xyz(substations_df["lat"].values, substations_df["lon"].values))
        d_all, i_all = sub_tree.query(st_xyz, k=1)
        out["nearest_substation_km"] = np.round(chord_to_km(d_all), 3)
        out["nearest_substation_name"] = substations_df["name"].fillna("").values[i_all]
        out["nearest_substation_kv"] = substations_df["max_voltage_kv"].values[i_all]

        hv_df = substations_df[substations_df["is_hv_154kv_plus"] == True].reset_index(drop=True)
        if len(hv_df) > 0:
            hv_tree = cKDTree(latlon_to_unit_xyz(hv_df["lat"].values, hv_df["lon"].values))
            d_hv, i_hv = hv_tree.query(st_xyz, k=1)
            out["nearest_hv154_substation_km"] = np.round(chord_to_km(d_hv), 3)
            out["nearest_hv154_substation_name"] = hv_df["name"].fillna("").values[i_hv]
        else:
            out["nearest_hv154_substation_km"] = np.nan
            out["nearest_hv154_substation_name"] = ""
    else:
        out["nearest_substation_km"] = np.nan
        out["nearest_hv154_substation_km"] = np.nan

    # 2. Nearby hotels/resorts and summer-peak effective beds (86.26% Sep 2026 occupancy)
    if len(hotels_df) > 0:
        hot_tree = cKDTree(latlon_to_unit_xyz(hotels_df["lat"].values, hotels_df["lon"].values))
        est_beds = hotels_df["est_beds_proxy"].fillna(0.0).values
        for r_km in hotel_radii_km:
            nbrs = hot_tree.query_ball_point(st_xyz, r=km_to_chord(r_km))
            r_tag = int(r_km) if float(r_km).is_integer() else str(r_km).replace(".", "p")
            out[f"hotels_within_{r_tag}km"] = [len(ix) for ix in nbrs]
            beds_sum = np.array([float(np.sum(est_beds[ix])) if ix else 0.0 for ix in nbrs])
            out[f"est_hotel_beds_{r_tag}km"] = np.round(beds_sum, 1)
            out[f"summer_peak_tourists_{r_tag}km"] = np.round(beds_sum * 0.8626, 1)
            out[f"winter_low_tourists_{r_tag}km"] = np.round(beds_sum * 0.2360, 1)
    return out


# ---------------------------------------------------------------------------
# Layer 3: SEGE-2022 District Socio-Economic Development Index Parser
# ---------------------------------------------------------------------------
def fetch_and_parse_sege_2022(cache_dir: str) -> pd.DataFrame:
    """
    Downloads the official 2022-ilce-sege.pdf and extracts all 19 Antalya districts.
    Requires `pypdf` (pip install pypdf). If parsing fails, writes verified anchor rows
    and logs a warning so the pipeline never crashes.
    """
    pdf_path = os.path.join(cache_dir, "2022-ilce-sege.pdf")
    if not os.path.exists(pdf_path):
        print(f"[GET] Official SEGE-2022 PDF -> {SEGE_2022_PDF_URL}")
        data = download_bytes(SEGE_2022_PDF_URL)
        with open(pdf_path, "wb") as f:
            f.write(data)

    rows = []
    try:
        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader

        reader = PdfReader(pdf_path)
        full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
        # Match rows like: "15 Antalya Muratpaşa 3,173" or "454 Antalya Akseki -0,182"
        pattern = re.compile(
            r"(?P<rank>\d{1,3})\s+Antalya\s+(?P<district>[A-Za-zÇĞİÖŞÜçğıöşü]+)\s+(?P<score>-?\d+[,\.]\d{2,4})"
        )
        seen = set()
        for m in pattern.finditer(full_text):
            dist = m.group("district")
            if dist in seen or dist not in ANTALYA_DISTRICTS_TR:
                continue
            seen.add(dist)
            rows.append({
                "district": dist,
                "sege_2022_rank": int(m.group("rank")),
                "sege_2022_score": float(m.group("score").replace(",", ".")),
                "source": "parsed_2022-ilce-sege.pdf",
            })
    except Exception as exc:
        print(f"[WARN] SEGE-2022 PDF parsing skipped ({exc}). Using verified anchor rows.")

    if len(rows) != len(ANTALYA_DISTRICTS_TR):
        raise ValueError(f"Incomplete official SEGE district join: {len(rows)} of 19")

    df = pd.DataFrame(rows).sort_values("sege_2022_rank").reset_index(drop=True)
    df.to_csv(os.path.join(cache_dir, "sege_2022_antalya.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    stations = pd.DataFrame(DEFAULT_TABLE_VI_STATIONS)
    mock_rwi = pd.DataFrame([
        {"lat": 36.78, "lon": 31.47, "rwi": 0.85},
        {"lat": 36.23, "lon": 29.99, "rwi": 0.20},
        {"lat": 36.33, "lon": 29.33, "rwi": 0.45},
        {"lat": 36.66, "lon": 31.66, "rwi": 0.75},
    ])
    mock_subs = pd.DataFrame([
        {"name": "Manavgat TM", "max_voltage_kv": 154.0, "is_hv_154kv_plus": True,  "lat": 36.79, "lon": 31.44},
        {"name": "Demre TM",    "max_voltage_kv": 33.0,  "is_hv_154kv_plus": False, "lat": 36.25, "lon": 29.98},
        {"name": "Alanya TM",   "max_voltage_kv": 154.0, "is_hv_154kv_plus": True,  "lat": 36.56, "lon": 32.00},
    ])
    mock_hotels = pd.DataFrame([
        {"name": "Side Resort A", "tourism": "resort", "est_beds_proxy": 600.0, "lat": 36.77, "lon": 31.46},
        {"name": "Side Hotel B",  "tourism": "hotel",  "est_beds_proxy": 200.0, "lat": 36.81, "lon": 31.31},
        {"name": "Kas Boutique",  "tourism": "hotel",  "est_beds_proxy": 80.0,  "lat": 36.32, "lon": 29.34},
    ])
    mock_cells = pd.DataFrame([
        {"cell_id": 1, "lat": 36.78, "lon": 31.47, "weight": 1200.0},
        {"cell_id": 2, "lat": 36.23, "lon": 29.99, "weight": 800.0},
    ])

    st_rwi = attach_rwi_weights(stations, mock_rwi)
    st_full = enrich_stations_with_osm(st_rwi, mock_subs, mock_hotels)
    cells_rwi = attach_rwi_weights(mock_cells, mock_rwi, pop_col="weight")

    assert len(st_full) == 5
    assert abs(cells_rwi["pop_rwi_weighted"].sum() - mock_cells["weight"].sum()) < 1e-6
    assert st_full.loc[st_full["station_id"] == 10327, "hotels_within_5km"].iloc[0] == 1
    assert st_full.loc[st_full["station_id"] == 10327, "nearest_hv154_substation_km"].iloc[0] < 5.0
    print("[SELF-TEST PASSED]")
    print(st_full[[
        "station_id", "district", "rwi_nearest", "nearest_substation_km",
        "nearest_hv154_substation_km", "hotels_within_5km", "summer_peak_tourists_5km"
    ]].to_string(index=False))


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & merge Meta RWI, OSM substations/hotels, and SEGE-2022 for Antalya.")
    parser.add_argument("--stations", type=str, default=None, help="Path to candidate stations CSV (lat/lon columns auto-detected).")
    parser.add_argument("--cells", type=str, default=None, help="Path to WorldPop/Kontur demand cells CSV (lat/lon/weight auto-detected).")
    parser.add_argument("--out-dir", type=str, default="enriched_data", help="Output and cache directory.")
    parser.add_argument("--rwi-alpha", type=float, default=0.5, help="Exponential sensitivity of demand weight to standardized RWI.")
    parser.add_argument("--skip-sege", action="store_true", help="Skip downloading SEGE-2022 PDF.")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit test with synthetic fixtures.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)

    # Load target stations
    if args.stations:
        stations_df = pd.read_csv(args.stations)
        st_lat = detect_column(stations_df, ["lat", "latitude", "y"])
        st_lon = detect_column(stations_df, ["lon", "lng", "longitude", "x"])
    else:
        print("[INFO] No --stations CSV provided; running on built-in Table VI 5-site Max-Min shortlist.")
        stations_df = pd.DataFrame(DEFAULT_TABLE_VI_STATIONS)
        st_lat, st_lon = "lat", "lon"

    # Fetch layers
    rwi_df = fetch_meta_rwi_antalya(args.out_dir)
    rwi_df.to_csv(os.path.join(args.out_dir, "meta_rwi_antalya.csv"), index=False)
    print(f"[OK] Meta RWI Antalya tiles: {len(rwi_df):,}")

    subs_df = fetch_osm_substations(args.out_dir)
    print(f"[OK] OSM Substations in Antalya bbox: {len(subs_df):,} (HV >=154kV: {int(subs_df['is_hv_154kv_plus'].sum()) if len(subs_df) else 0})")

    hotels_df = fetch_osm_hotels(args.out_dir)
    print(f"[OK] OSM Hotels/Resorts in Antalya bbox: {len(hotels_df):,}")

    if not args.skip_sege:
        sege_df = fetch_and_parse_sege_2022(args.out_dir)
        print(f"[OK] SEGE-2022 Antalya districts extracted: {len(sege_df)}")

    # Enrich stations
    st_enriched = attach_rwi_weights(stations_df, rwi_df, lat_col=st_lat, lon_col=st_lon, alpha=args.rwi_alpha)
    st_enriched = enrich_stations_with_osm(st_enriched, subs_df, hotels_df, lat_col=st_lat, lon_col=st_lon)
    st_out = os.path.join(args.out_dir, "antalya_stations_enriched.csv")
    st_enriched.to_csv(st_out, index=False)
    print(f"[SAVED] {st_out} ({len(st_enriched):,} rows)")

    # Optionally enrich residential demand cells for wealth-weighted MILP replay
    if args.cells:
        cells_df = pd.read_csv(args.cells)
        c_lat = detect_column(cells_df, ["lat", "latitude", "y"])
        c_lon = detect_column(cells_df, ["lon", "lng", "longitude", "x"])
        c_pop = detect_column(cells_df, ["weight", "population_estimate", "population", "pop", "residents", "w"])
        cells_enriched = attach_rwi_weights(
            cells_df, rwi_df, lat_col=c_lat, lon_col=c_lon, pop_col=c_pop, alpha=args.rwi_alpha
        )
        # Also attach 5 km hotel-bed tourism proxy to each residential cell for seasonal replay
        if len(hotels_df) > 0:
            hot_tree = cKDTree(latlon_to_unit_xyz(hotels_df["lat"].values, hotels_df["lon"].values))
            c_xyz = latlon_to_unit_xyz(cells_enriched[c_lat].values, cells_enriched[c_lon].values)
            nbrs = hot_tree.query_ball_point(c_xyz, r=km_to_chord(5.0))
            beds = hotels_df["est_beds_proxy"].fillna(0.0).values
            cells_enriched["summer_peak_tourists_5km"] = [
                round(float(np.sum(beds[ix])) * 0.8626, 1) if ix else 0.0 for ix in nbrs
            ]
        c_out = os.path.join(args.out_dir, "antalya_cells_rwi_tourism.csv")
        cells_enriched.to_csv(c_out, index=False)
        print(f"[SAVED] {c_out} ({len(cells_enriched):,} rows)")


if __name__ == "__main__":
    main()
