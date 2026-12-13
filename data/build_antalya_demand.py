"""Build a population-weighted demand CSV. Dependencies: GDAL Python bindings and NumPy."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr

gdal.UseExceptions()

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def build(raster, boundaries, output):
    src = gdal.Open(str(raster))
    gt = src.GetGeoTransform()
    srs = src.GetSpatialRef()
    assert srs.GetAuthorityCode(None) == "4326"
    assert gt[1] > 0 and gt[5] < 0 and gt[2] == gt[4] == 0

    geo = json.loads(Path(boundaries).read_text(encoding="utf-8"))
    province, = [f for f in geo["features"] if f["properties"]["shapeName"].casefold() == "antalya"]
    geom = ogr.CreateGeometryFromJson(json.dumps(province["geometry"]))
    assert geom.IsValid()
    west, east, south, north = geom.GetEnvelope()
    col = max(0, math.floor((west - gt[0]) / gt[1]))
    row = max(0, math.floor((north - gt[3]) / gt[5]))
    width = min(src.RasterXSize, math.ceil((east - gt[0]) / gt[1])) - col
    height = min(src.RasterYSize, math.ceil((south - gt[3]) / gt[5])) - row
    shifted = (gt[0] + col * gt[1], gt[1], 0, gt[3] + row * gt[5], 0, gt[5])

    vector = ogr.GetDriverByName("Memory").CreateDataSource("in_memory")
    layer = vector.CreateLayer("antalya", srs=srs, geom_type=geom.GetGeometryType())
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetGeometry(geom)
    layer.CreateFeature(feature)
    mask = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    mask.SetGeoTransform(shifted)
    mask.SetSpatialRef(srs)
    gdal.RasterizeLayer(mask, [1], layer, burn_values=[1], options=["ALL_TOUCHED=FALSE"])

    band = src.GetRasterBand(1)
    values = band.ReadAsArray(col, row, width, height)
    keep = (mask.ReadAsArray() == 1) & np.isfinite(values) & (values > 0)
    if band.GetNoDataValue() is not None:
        keep &= values != band.GetNoDataValue()
    rr, cc = np.where(keep)
    assert len(rr) > 0

    check = ogr.Geometry(ogr.wkbPoint)
    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["demand_id", "latitude", "longitude", "population_estimate"])
        for r, c in zip(rr, cc):
            lat = shifted[3] + (r + 0.5) * shifted[5]
            lon = shifted[0] + (c + 0.5) * shifted[1]
            check.SetPoint_2D(0, lon, lat)
            assert geom.Intersects(check)
            writer.writerow([f"wp2025_r{row+r}_c{col+c}", f"{lat:.8f}", f"{lon:.8f}", f"{values[r,c]:.8f}"])
    n = int(len(rr))
    pop = float(np.sum(values[keep], dtype=np.float64))
    with open(output, newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    assert len(records) == len({x["demand_id"] for x in records}) == n
    assert math.isclose(math.fsum(float(x["population_estimate"]) for x in records), pop, abs_tol=0.001)
    return {"positive_cells": n, "population_estimate_sum": pop, "cell_degrees": gt[1],
            "worldpop_sha256": sha256(raster), "boundary_sha256": sha256(boundaries)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worldpop", required=True)
    parser.add_argument("--boundaries", required=True)
    parser.add_argument("--output", default="antalya_demand_2025.csv")
    args = parser.parse_args()
    print(json.dumps(build(args.worldpop, args.boundaries, args.output), indent=2))
