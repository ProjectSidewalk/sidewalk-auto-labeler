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


def citywide_cells(a, regions):
    """Amendment 1 (2026-12-08, St. Louis): seeded order of populated CELL_M cells over the union of ALL regions.

    Grid origin = SW corner of the union's bbox; cells intersecting the union, sorted by (row, col), ordered by
    random.Random(SEED).sample(...); each clipped cell is scanned alone, empty cells are skipped, a cell that would
    take the cumulative count above HIGH is skipped, and the walk stops once the cumulative count is >= LOW."""
    from shapely.ops import unary_union
    shapes = {rid: shape(f["geometry"]).buffer(0) for rid, f in regions.items()}
    union = unary_union(list(shapes.values()))
    minx, miny, maxx, maxy = union.bounds
    dlat = CELL_M / 110540.0
    dlon = CELL_M / (111320.0 * math.cos(math.radians(miny)))
    nrow, ncol = int((maxy - miny) // dlat) + 1, int((maxx - minx) // dlon) + 1
    keys = []
    for row in range(nrow):
        for col in range(ncol):
            cell = box(minx + col * dlon, miny + row * dlat, minx + (col + 1) * dlon, miny + (row + 1) * dlat)
            if cell.intersects(union) and not cell.intersection(union).is_empty:
                keys.append((row, col))
    order = random.Random(SEED).sample(keys, len(keys))
    print(f"{a.city}: {len(keys)} grid cells intersect the union of {len(regions)} regions", flush=True)
    cum, chosen, steps = 0, [], []
    for row, col in order:
        if cum >= LOW:
            break
        cell = box(minx + col * dlon, miny + row * dlat, minx + (col + 1) * dlon, miny + (row + 1) * dlat)
        geom = union.intersection(cell)
        if geom.geom_type not in ("Polygon", "MultiPolygon"):   # keep only the polygonal part of the clip
            geom = unary_union([g for g in getattr(geom, "geoms", [geom])
                                if g.geom_type in ("Polygon", "MultiPolygon")])
        rids = sorted(rid for rid, s in shapes.items() if s.intersection(cell).area > 0)
        n, _, meta = scan(a.repo, a.scan_dir, f"scan_{a.city}_c{row}_{col}", mapping(geom), a.python)
        step = {"cell": f"r{row}c{col}", "row": row, "col": col, "region_ids": rids, "panos": n, **meta}
        if n == 0:
            step["taken"] = "skipped_empty"
        elif cum + n > HIGH:
            step["taken"] = "skipped_cap"
        else:
            cum += n
            step["taken"] = "cell"
            chosen.append({"type": "Feature", "properties": {"cell": f"r{row}c{col}", "region_ids": rids},
                           "geometry": mapping(geom)})
        step["cumulative"] = cum
        steps.append(step)
        print(f"  cell r{row}c{col} regions {rids}: {n} panos, {step['taken']}, cumulative {cum}", flush=True)
    grid = {"cell_m": CELL_M, "origin_lng": minx, "origin_lat": miny, "dlon": dlon, "dlat": dlat,
            "rows": nrow, "cols": ncol, "cells_intersecting_union": len(keys), "seed": SEED}
    return chosen, steps, cum, grid, order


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
    ap.add_argument("--citywide-cells", action="store_true",
                    help="Amendment 1 rule: seeded populated cells over the union of all regions")
    a = ap.parse_args()
    fc = json.load(open(a.regions, encoding="utf-8"))
    regions = {f["properties"]["region_id"]: f for f in fc["features"]}
    ids = sorted(regions)
    grid = None
    if a.citywide_cells:
        chosen, steps, cum, grid, order = citywide_cells(a, regions)
        order = [f"r{r}c{c}" for r, c in order]
        return finish(a, ids, order, steps, cum, chosen, grid)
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
    finish(a, ids, order, steps, cum, chosen, grid)


def finish(a, ids, order, steps, cum, chosen, grid):
    os.makedirs(os.path.dirname(os.path.abspath(a.out_geojson)), exist_ok=True)
    with open(a.out_geojson, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"type": "FeatureCollection", "features": chosen}, f)
    union = shape({"type": "FeatureCollection", "features": chosen}["features"][0]["geometry"])
    for c in chosen[1:]:
        union = union.union(shape(c["geometry"]))
    final = f"scan_{a.city}_area" + ("_a1" if a.citywide_cells else "")   # never reuse the first draw's scan
    n_union, _, meta_union = scan(a.repo, a.scan_dir, final, mapping(union), a.python)
    rec = {"city": a.city, "rule": "amendment_1_citywide_cells" if a.citywide_cells else "section_1_regions",
           "citywide_grid": grid, "seed": SEED, "low": LOW, "high": HIGH, "cell_m": CELL_M,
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
