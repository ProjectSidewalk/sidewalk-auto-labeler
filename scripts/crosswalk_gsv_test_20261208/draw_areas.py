"""Seeded draw of Project Sidewalk regions as the study area of the GSV Crosswalk test (2026-12-08).

Pre-registered in docs/crosswalk_gsv_test_20261208/PREREGISTRATION.md, section 1. No imagery is looked at: the only
inputs are the server's public region polygons and GSV coverage-scan pano counts (`main.py --scan-only`, which loads
no model and downloads no image).

Rule. Region ids sorted ascending, order = random.Random(SEED).sample(ids, len(ids)). Walk the order and add each
region's scanned pano count; stop as soon as the cumulative count is >= LOW. A region whose whole count would take
the cumulative count above HIGH is subdivided instead: a CELL_M grid (local equirectangular metres, origin at the
region's bbox south-west corner), cells clipped to the region; the cells holding >= 1 scanned pano, sorted by
(row, col), are ordered by random.Random(SEED + region_id).sample(...) and added until the cumulative count is >= LOW.

Usage (from anywhere; scans run with cwd = --scan-dir so their runs/ dirs stay out of the repo):
  python draw_areas.py --city teaneck --regions teaneck_regions.geojson --repo <labeler checkout> \
      --scan-dir <scratch>/scan --out-geojson example_geojson/teaneck_gsv_xwalk_2026-12.geojson \
      --out-record docs/crosswalk_gsv_test_20261208/areas_teaneck.json
"""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys

from shapely.geometry import box, mapping, shape

SEED = 20261208
LOW, HIGH = 2000, 4000
CELL_M = 500.0


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def scan(repo, scan_dir, name, geometry, python):
    """Run main.py --scan-only on one geometry; return (pano_count, [(pano_id, lat, lon)], scan meta)."""
    os.makedirs(scan_dir, exist_ok=True)
    gpath = os.path.join(scan_dir, f"{name}.geojson")
    with open(gpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"type": "Feature", "properties": {}, "geometry": geometry}, f)
    cache = os.path.join(scan_dir, "runs", name, "scan.json")
    if not os.path.exists(cache):
        subprocess.run([python, os.path.join(repo, "main.py"), gpath, "--name", name, "--scan-only"],
                       cwd=scan_dir, check=True)
    d = json.load(open(cache))
    if d["failed_tiles"]:
        raise SystemExit(f"{name}: {len(d['failed_tiles'])} coverage tiles failed; rescan before drawing")
    panos = [(p[0], p[1], p[2]) for p in d["panos"]]
    return d["pano_count"], panos, {"tile_count": d["tile_count"], "scanned_at": d["scanned_at"],
                                    "zoom": d["zoom"], "scan_json_sha256": sha(cache)}


def cells_of(region_geom, region_id, panos):
    """Clipped CELL_M cells of a region with their scanned pano counts, in the seeded order."""
    minx, miny, maxx, maxy = region_geom.bounds
    dlat = CELL_M / 110540.0
    dlon = CELL_M / (111320.0 * math.cos(math.radians(miny)))
    counts = {}
    for _, lat, lon in panos:
        key = (int((lat - miny) // dlat), int((lon - minx) // dlon))
        counts[key] = counts.get(key, 0) + 1
    keys = sorted(counts)
    order = random.Random(SEED + region_id).sample(keys, len(keys))
    out = []
    for row, col in order:
        cell = box(minx + col * dlon, miny + row * dlat, minx + (col + 1) * dlon, miny + (row + 1) * dlat)
        out.append({"row": row, "col": col, "panos": counts[(row, col)],
                    "geometry": region_geom.intersection(cell)})
    return out, {"cell_m": CELL_M, "origin_lng": minx, "origin_lat": miny, "dlon": dlon, "dlat": dlat,
                 "cells_with_panos": len(keys), "seed": SEED + region_id}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--regions", required=True, help="the server's /v3/api/regions response (saved)")
    ap.add_argument("--regions-url", default="")
    ap.add_argument("--repo", required=True, help="labeler checkout whose main.py runs the scans")
    ap.add_argument("--scan-dir", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out-geojson", required=True)
    ap.add_argument("--out-record", required=True)
    a = ap.parse_args()
    fc = json.load(open(a.regions, encoding="utf-8"))
    regions = {f["properties"]["region_id"]: f for f in fc["features"]}
    ids = sorted(regions)
    order = random.Random(SEED).sample(ids, len(ids))
    print(f"{a.city}: {len(ids)} regions; seeded order {order}", flush=True)
    cum, chosen, steps = 0, [], []
    for rid in order:
        if cum >= LOW:
            break
        f = regions[rid]
        geom = shape(f["geometry"])
        n, panos, meta = scan(a.repo, a.scan_dir, f"scan_{a.city}_r{rid}", f["geometry"], a.python)
        step = {"region_id": rid, "name": f["properties"]["name"], "panos": n, **meta}
        if cum + n <= HIGH:
            cum += n
            chosen.append({"type": "Feature", "properties": {"region_id": rid, "name": f["properties"]["name"],
                                                             "cell": None}, "geometry": f["geometry"]})
            step["taken"] = "whole"
        else:
            cells, grid = cells_of(geom, rid, panos)
            step["taken"] = "cells"; step["grid"] = grid; step["cells"] = []
            for c in cells:
                if cum >= LOW:
                    break
                cum += c["panos"]
                step["cells"].append({"row": c["row"], "col": c["col"], "panos": c["panos"]})
                chosen.append({"type": "Feature",
                               "properties": {"region_id": rid, "name": f["properties"]["name"],
                                              "cell": f"r{c['row']}c{c['col']}"},
                               "geometry": mapping(c["geometry"])})
        step["cumulative"] = cum
        steps.append(step)
        print(f"  region {rid} {f['properties']['name']!r}: {n} panos, taken {step['taken']}, cumulative {cum}",
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_geojson)), exist_ok=True)
    with open(a.out_geojson, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"type": "FeatureCollection", "features": chosen}, f)
    union = shape({"type": "FeatureCollection", "features": chosen}["features"][0]["geometry"])
    for c in chosen[1:]:
        union = union.union(shape(c["geometry"]))
    n_union, _, meta_union = scan(a.repo, a.scan_dir, f"scan_{a.city}_area", mapping(union), a.python)
    rec = {"city": a.city, "seed": SEED, "low": LOW, "high": HIGH, "cell_m": CELL_M,
           "regions_url": a.regions_url, "regions_sha256": sha(a.regions), "region_ids": ids, "order": order,
           "steps": steps, "cumulative_sum": cum, "area_scan_panos": n_union, "area_scan": meta_union,
           "area_geojson": os.path.basename(a.out_geojson), "area_geojson_sha256": sha(a.out_geojson),
           "area_km2_approx": round(union.area * 110540 * 111320 *
                                    math.cos(math.radians(union.centroid.y)) / 1e6, 2)}
    with open(a.out_record, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)
    print(f"{a.city}: area scan {n_union} panos (sum of parts {cum}); wrote {a.out_geojson}, {a.out_record}")


if __name__ == "__main__":
    main()
