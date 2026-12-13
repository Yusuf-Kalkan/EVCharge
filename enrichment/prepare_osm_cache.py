"""Convert the archived OSM query response to the supplied betik's cache format."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_antalya_enrichment import extract_osm_elements, parse_max_voltage_kv

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"


def main():
    document = json.loads((CACHE / "osm_1.json").read_text(encoding="utf-8"))
    if document.get("remark"):
        raise RuntimeError(document["remark"])
    substations, hotels = [], []
    for item in extract_osm_elements(document):
        tags = item["tags"]
        shared = dict(osm_id=f'{item["osm_type"]}/{item["osm_id"]}', name=tags.get("name", ""),
                      lat=item["lat"], lon=item["lon"])
        if tags.get("power") == "substation":
            voltage = tags.get("voltage", "")
            kv = parse_max_voltage_kv(voltage)
            substations.append(dict(shared, voltage_raw=voltage, max_voltage_kv=kv,
                                    is_hv_154kv_plus=kv is not None and kv >= 154))
        elif tags.get("tourism") in {"hotel", "resort", "motel", "guest_house"}:
            bed_tag = tags.get("beds") or tags.get("capacity:beds") or ""
            beds = int(bed_tag) if re.fullmatch(r"\d+", bed_tag) else np.nan
            hotels.append(dict(shared, tourism=tags["tourism"], beds_reported=beds, est_beds_proxy=beds))
    assert len(substations) > 0 and len(hotels) > 0
    pd.DataFrame(substations).drop_duplicates("osm_id").to_csv(CACHE / "osm_substations_antalya.csv", index=False)
    pd.DataFrame(hotels).drop_duplicates("osm_id").to_csv(CACHE / "osm_hotels_antalya.csv", index=False)
    print(document["osm3s"]["timestamp_osm_base"],len(substations),len(hotels))


if __name__ == "__main__":
    main()
