"""District calibration and exact replay of the published coverage objective."""
import csv
import json
import unicodedata
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Polygon
from scipy.spatial import cKDTree

INPUT = Path(__file__).resolve().parent / "inputs"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def canonical(name):
    plain = unicodedata.normalize("NFKD", name.casefold().replace("ı", "i"))
    return plain.encode("ascii", "ignore").decode()


def within(coordinates, feature):
    geometry = feature["geometry"]
    polygons = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        polygons = [polygons]
    hits = np.zeros(len(coordinates), dtype=bool)
    for exterior, *holes in polygons:
        inside = Polygon(exterior).contains_points(coordinates)
        for hole in holes:
            inside &= ~Polygon(hole).contains_points(coordinates)
        hits |= inside
    return hits


def district_map(coordinates, features):
    labels = np.full(len(coordinates), "", dtype=object)
    for feature in features:
        hits = within(coordinates, feature)
        if np.any(hits & (labels != "")):
            raise ValueError("District polygons overlap at evaluated points")
        labels[hits] = feature["properties"]["district"]
    return labels


def calibrated_population():
    rows = table(INPUT / "antalya_demand_2025.csv")
    coordinates = np.array([(float(r["longitude"]), float(r["latitude"])) for r in rows])
    raw = np.array([float(r["population_estimate"]) for r in rows])
    features = json.loads((INPUT / "antalya_districts.geojson").read_text(encoding="utf-8"))["features"]
    labels = district_map(coordinates, features)
    outside = labels == ""
    mapped = ~outside
    nearest = cKDTree(coordinates[mapped]).query(coordinates[outside])[1]
    labels[outside] = labels[mapped][nearest]
    totals = table(INPUT / "adnks_antalya_2025.csv")
    if len(totals) != 19 or sum(int(r["population"]) for r in totals) != 2777677:
        raise ValueError("District counts fail the published province control")
    adjusted = raw.copy()
    audit = []
    for row in totals:
        district = row["district"]
        selected = labels == district
        before = raw[selected].sum()
        if before <= 0:
            raise ValueError(f"No raster population for {district}")
        after = int(row["population"])
        factor = after / before
        adjusted[selected] *= factor
        audit.append(dict(district=district, worldpop=round(before, 2), adnks=after,
                          factor=round(factor, 5), outside_cells=int(sum(selected & outside)),
                          outside_population=round(raw[selected & outside].sum(), 2)))
    if not np.isclose(adjusted.sum(), 2777677):
        raise ValueError("Calibrated population does not match the province control")
    return coordinates, raw, adjusted, features, audit


def coverage_replay(coordinates, raw, adjusted, station_rows):
    import baseline.run as previous
    from evcover.geometry import chord, coverage

    points = previous.xyz(coordinates[:, ::-1])
    existing, candidates = previous.prep(station_rows)
    near_existing = cKDTree(previous.points(existing)).query(points)[0]
    results = []
    for radius in (3, 5, 8):
        remaining = near_existing > chord(radius)
        matrix = coverage(points[remaining], previous.points(candidates), radius)
        choices = {}
        for label, weights in (("worldpop", raw), ("adnks_calibrated", adjusted)):
            chosen, solved, _ = previous.solve_cardinality_milp(matrix, weights[remaining], 5)
            if not solved.success:
                raise RuntimeError(solved.message)
            choices[label] = chosen
        for label, chosen in choices.items():
            is_served = previous.union(matrix, chosen)
            results.append(dict(
                radius_km=radius, selection_weights=label,
                station_ids="|".join(str(candidates[i]["station_id"]) for i in chosen),
                worldpop_gain=round(raw[remaining][is_served].sum(), 2),
                adnks_gain=round(adjusted[remaining][is_served].sum(), 2),
                overlap_of_five=len(set(choices["worldpop"]) & set(choices["adnks_calibrated"])),
            ))
    return results


def robust_replay(coordinates, raw, adjusted, station_rows):
    from baseline import extended, run

    points = run.xyz(coordinates[:, ::-1])
    existing, candidates = run.prep(station_rows)
    radii = (3, 4, 5, 6, 7, 8)
    tables = {}
    solutions = {}
    for label, weights in (("worldpop", raw), ("adnks_calibrated", adjusted)):
        runtime = extended.scenarios(points, weights, existing, candidates, radii)
        cases = list(runtime.values())
        optima = [extended.solve_nominal(case, 5)[1] for case in cases]
        selected, _, _ = extended.solve_robust(cases, optima, 5)
        tables[label] = (cases, optima)
        solutions[label] = selected
    results = []
    for plan, selected in solutions.items():
        for evaluation, (cases, optima) in tables.items():
            for case, optimum in zip(cases, optima):
                results.append(dict(plan=plan, evaluation=evaluation, radius_km=case.radius,
                                    gain=round(case.gain(selected), 2),
                                    retained_pct=round(case.gain(selected) / optimum * 100, 4),
                                    station_ids="|".join(candidates[i]["station_id"] for i in selected)))
    return results
