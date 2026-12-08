"""GSV Crosswalk E1 test (St. Louis, Teaneck; 2026-12-08). Pre-registration: docs/crosswalk_gsv_test_20261208/
PREREGISTRATION.md. Run from anywhere with the labeler repo importable (--repo, default: two levels up).

Subcommands
  points   sendable s4 labels of one or more runs -> the E1 points CSV (pano_id, point_id, x, y), point_id = card id
           `<city>:<pano_id>:<det_index>`.
  sample   seeded 80 + 10 draw of one city's sendable labels -> sample.json (schema of xwalk_rate/richmond).
  fetch    the sample's panos, fetched as main.py does (sources.gsv + panorama.fetch_panorama, 4096x2048), and the
           candidates CSV for RampNet's `score_274.py cards`. Never displays an image.
  table    city-wide counts per 100 panos, as sent vs E1, per city and per GSV capture year.
  human    EXPLORATORY: agreement of sendable s4 labels with human Crosswalk labels (public rawLabels), before and
           after E1.

The freeze itself is scripts/overnight_20261208/day2_freeze.py, unchanged (it joins on card_id = point_id).

Examples
  python gsv_test.py points --city teaneck=runs/teaneck_gsv_xwalk/results.jsonl --out points.csv
  python gsv_test.py sample --city teaneck --results runs/teaneck_gsv_xwalk/results.jsonl --out std/teaneck/sample.json
  python gsv_test.py fetch --sample std/teaneck/sample.json --out-dir std/teaneck
  python gsv_test.py table --e1 e1_gsv --city teaneck=.../results.jsonl --city st-louis=... --out table.json
  python gsv_test.py human --e1 e1_gsv --city teaneck=<results.jsonl>,<rawLabels.csv>,<area.geojson> --out human.json
"""
import argparse
import collections
import csv
import gzip
import json
import math
import os
import random
import sys

SEED = 20261208
N_SAMPLE, N_RESERVE = 80, 10
KEEP_D = 0.02
AI_USER = "51b0b927-3c8a-45b2-93de-bd878d1e5cf4"     # SidewalkAI; its labels are not human labels
PANO_MATCH = 0.05                                    # normalized, x wrapped
WORLD_MATCH_M = 10.0


def add_repo(repo):
    sys.path.insert(0, os.path.abspath(repo))


def open_any(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def sendable_labels(results, city):
    """(panos {pid: pano block}, labels [dict]) in file order; labels are the Crosswalk send set."""
    from detectors import beyond_range_gate, on_camera_rig
    from detectors.registry import detections_of_type, spec_for
    spec = spec_for("Crosswalk")
    thr, gate = spec.operational_confidence, spec.min_depression_deg
    panos, labels = {}, []
    for line in open_any(results):
        r = json.loads(line)
        p = r["pano"]
        pid = p["panorama_id"]
        if pid in panos:
            raise SystemExit(f"{results}: pano {pid} appears twice")
        panos[pid] = p
        for i, d in enumerate(detections_of_type(r, "Crosswalk")):
            c, x, y = d["confidence"], d["x_normalized"], d["y_normalized"]
            if c < thr or on_camera_rig(y) or beyond_range_gate(y, gate):
                continue
            labels.append({"card_id": f"{city}:{pid}:{i}", "pano_id": pid, "det_index": i, "x": x, "y": y,
                           "conf": round(c, 4)})
    return panos, labels, {"operational_confidence": thr, "range_gate_deg": gate}


def cmd_points(a):
    n = 0
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pano_id", "point_id", "x", "y"])
        for spec in a.city:
            city, results = spec.split("=", 1)
            panos, labels, _ = sendable_labels(results, city)
            for L in labels:
                w.writerow([L["pano_id"], L["card_id"], L["x"], L["y"]])
            n += len(labels)
            print(f"{city}: {len(panos)} panos, {len(labels)} sendable labels on "
                  f"{len({L['pano_id'] for L in labels})} panos")
    print(f"{n} points -> {a.out}")


def cmd_sample(a):
    panos, labels, gate = sendable_labels(a.results, a.city)
    draw = random.Random(SEED).sample(labels, min(N_SAMPLE + N_RESERVE, len(labels)))
    for j, k in enumerate(draw):
        p = panos[k["pano_id"]]
        k.update({"order": j, "reserve": j >= N_SAMPLE, "stratum": "all", "make": p.get("camera_make"),
                  "model": p.get("camera_model"), "captured": p.get("capture_date"),
                  "image_w": p.get("width"), "image_h": p.get("height")})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out = {"city": a.city, "run": a.run or os.path.dirname(a.results), "seed": SEED, "n": N_SAMPLE,
           "reserve": N_RESERVE, "population": len(labels), "population_panos": len(panos), **gate,
           "stratified": False, "static_rule": None, "source": "gsv", "cards": draw}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(f"{a.city}: {len(panos)} panos, {len(labels)} sendable; drew {len(draw)} -> {a.out}")


def cmd_fetch(a):
    from concurrent.futures import ThreadPoolExecutor
    from sources import gsv as G
    from panorama import fetch_panorama
    data = json.load(open(a.sample, encoding="utf-8"))
    cards = [c for c in data["cards"] if a.include_reserve or not c["reserve"]]
    pano_dir = os.path.join(a.out_dir, "panos")
    os.makedirs(pano_dir, exist_ok=True)

    def fetch(pid):
        out = os.path.join(pano_dir, f"{pid}.jpg")
        if os.path.exists(out):
            return pid, "cached"
        meta, _ = G.fetch_metadata_with_retry(pid)
        if meta is None:
            return pid, "no_metadata"
        im = fetch_panorama(meta)
        if im is None:
            return pid, "download_failed"
        if im.size != (4096, 2048):
            return pid, f"unexpected size {im.size}"
        im.save(out + ".tmp", "JPEG", quality=92)
        os.replace(out + ".tmp", out)
        return pid, "fetched"
    pids = sorted({c["pano_id"] for c in cards})
    status = collections.Counter()
    with ThreadPoolExecutor(4) as ex:
        for pid, msg in ex.map(fetch, pids):
            status[msg.split(" ")[0]] += 1
            if msg not in ("fetched", "cached"):
                print(pid, msg, flush=True)
    with open(os.path.join(a.out_dir, "candidates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pano_id", "x", "y", "conf", "city", "stratum", "sample_card_id"],
                           lineterminator="\n")
        w.writeheader()
        for c in cards:
            w.writerow({"pano_id": c["pano_id"], "x": c["x"], "y": c["y"], "conf": c["conf"], "city": data["city"],
                        "stratum": c.get("stratum", ""), "sample_card_id": c["card_id"]})
    print(f"{len(cards)} cards, {len(pids)} panos {dict(status)} -> {a.out_dir}")


def e1_lookup(e1_dir, pids):
    """{pano_id: {point_id: xw_dist}} for panos with pixels; panos without pixels are absent."""
    out = {}
    for pid in pids:
        p = os.path.join(e1_dir, "panos", pid + ".json")
        if os.path.exists(p):
            rec = json.load(open(p))
            if not rec.get("missing"):
                out[pid] = {q["point_id"]: q["xw_dist"] for q in rec["points"]}
    return out


def keep_of(e1, L):
    """True / False, or None when the pano has no E1 pixels or the point was never sent."""
    d = e1.get(L["pano_id"])
    if d is None or L["card_id"] not in d:
        return None
    return d[L["card_id"]] is not None and d[L["card_id"]] <= KEEP_D


def cmd_table(a):
    res = {"keep_if_dist_le": KEEP_D, "cities": {}}
    for spec in a.city:
        city, results = spec.split("=", 1)
        panos, labels, _ = sendable_labels(results, city)
        e1 = e1_lookup(a.e1, {L["pano_id"] for L in labels})
        rows = collections.defaultdict(collections.Counter)
        for pid, p in panos.items():
            for key in ("ALL", f"year {str(p.get('capture_date'))[:4]}"):
                rows[key]["panos"] += 1
        for L in labels:
            yr = f"year {str(panos[L['pano_id']].get('capture_date'))[:4]}"
            k = keep_of(e1, L)
            for key in ("ALL", yr):
                r = rows[key]
                r["as_sent"] += 1
                r["e1_kept"] += k is True
                r["e1_no_pixels"] += k is None
        for key in rows:
            n = rows[key]["panos"]
            rows[key] = {**rows[key], "as_sent_per100": round(100 * rows[key]["as_sent"] / n, 1) if n else None,
                         "e1_kept_per100": round(100 * rows[key]["e1_kept"] / n, 1) if n else None}
        lab_panos = {L["pano_id"] for L in labels}
        rows["ALL"]["panos_with_label"] = len(lab_panos)
        res["cities"][city] = dict(sorted(rows.items()))
        print(city, json.dumps(rows["ALL"]))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def cmd_human(a):
    """EXPLORATORY ONLY (pre-registration section 8)."""
    import geo
    from shapely.geometry import Point, shape
    out = {"note": "exploratory, descriptive only", "pano_match": PANO_MATCH, "world_match_m": WORLD_MATCH_M,
           "excluded_user": "SidewalkAI", "cities": {}}
    for spec in a.city:
        city, rest = spec.split("=", 1)
        results, raw, area = rest.split(",")
        panos, labels, _ = sendable_labels(results, city)
        e1 = e1_lookup(a.e1, {L["pano_id"] for L in labels})
        gj = json.load(open(area, encoding="utf-8"))
        geoms = [shape(f["geometry"]) for f in gj["features"]] if gj.get("type") == "FeatureCollection" \
            else [shape(gj.get("geometry", gj))]
        area_shape = geoms[0]
        for g in geoms[1:]:
            area_shape = area_shape.union(g)
        humans = []
        for r in csv.DictReader(open(raw, encoding="utf-8")):
            if r["user_id"] == AI_USER or r["label_type"] != "Crosswalk":
                continue
            try:
                lat, lng = float(r["latitude"]), float(r["longitude"])
            except ValueError:
                continue
            humans.append({"uid": f"{city}:{r['label_id']}", "pano_id": r["pano_id"], "lat": lat, "lng": lng,
                           "x": float(r["pano_x"]) / float(r["pano_width"]) if r["pano_width"] else None,
                           "y": float(r["pano_y"]) / float(r["pano_height"]) if r["pano_height"] else None,
                           "correct": r["correct"], "in_area": area_shape.contains(Point(lng, lat))})
        uids = [h["uid"] for h in humans]
        assert len(uids) == len(set(uids)), "duplicate (city, label_id)"
        by_pano = collections.defaultdict(list)
        for h in humans:
            if h["x"] is not None:
                by_pano[h["pano_id"]].append(h)
        cell = 0.0002
        grid = collections.defaultdict(list)
        for h in humans:
            grid[(round(h["lat"] / cell), round(h["lng"] / cell))].append(h)

        def near_world(lat, lng):
            ci, cj = round(lat / cell), round(lng / cell)
            hits = []
            for di in range(-3, 4):
                for dj in range(-4, 5):
                    for h in grid.get((ci + di, cj + dj), ()):
                        if geo.haversine_m(lat, lng, h["lat"], h["lng"]) <= WORLD_MATCH_M:
                            hits.append(h)
            return hits

        def near_pano(L):
            hits = []
            for h in by_pano.get(L["pano_id"], ()):
                dx = abs(h["x"] - L["x"]); dx = min(dx, 1 - dx)
                if math.hypot(dx, h["y"] - L["y"]) <= PANO_MATCH:
                    hits.append(h)
            return hits
        c = collections.Counter()
        matched_h = {"as_sent": {"pano": set(), "world": set()}, "e1": {"pano": set(), "world": set()}}
        for L in labels:
            k = keep_of(e1, L)
            hp = near_pano(L)
            g = geo.detection_ground_point(geo.pano_pose(panos[L["pano_id"]]), L["x"], L["y"], apply_pose=False)
            hw = near_world(g.lat, g.lng) if g is not None else []
            stages = ["as_sent"] + (["e1"] if k else [])
            for st in stages:
                c[f"{st}_labels"] += 1
                c[f"{st}_pano_match"] += bool(hp)
                c[f"{st}_world_match"] += bool(hw)
                c[f"{st}_placeable"] += g is not None
                matched_h[st]["pano"].update(h["uid"] for h in hp)
                matched_h[st]["world"].update(h["uid"] for h in hw)
            c["e1_no_pixels"] += k is None
        in_area = [h for h in humans if h["in_area"]]
        on_run_panos = [h for h in humans if h["pano_id"] in panos]
        res = {"run_panos": len(panos), "human_labels_city": len(humans), "human_labels_in_area": len(in_area),
               "human_labels_on_run_panos": len(on_run_panos), **dict(c)}
        for st in ("as_sent", "e1"):
            n = c[f"{st}_labels"]
            res[f"{st}_share_with_pano_match"] = round(c[f"{st}_pano_match"] / n, 3) if n else None
            res[f"{st}_share_with_world_match"] = round(c[f"{st}_world_match"] / n, 3) if n else None
            res[f"human_in_area_with_world_match_{st}"] = sum(h["uid"] in matched_h[st]["world"] for h in in_area)
            res[f"human_on_run_panos_with_pano_match_{st}"] = sum(h["uid"] in matched_h[st]["pano"]
                                                                  for h in on_run_panos)
        out["cities"][city] = res
        print(city, json.dumps(res))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("points"); p.add_argument("--city", action="append", required=True); p.add_argument("--out", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--city", required=True); s.add_argument("--results", required=True)
    s.add_argument("--run", default=None); s.add_argument("--out", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--sample", required=True); f.add_argument("--out-dir", required=True)
    f.add_argument("--include-reserve", action="store_true")
    t = sub.add_parser("table")
    t.add_argument("--e1", required=True); t.add_argument("--city", action="append", required=True)
    t.add_argument("--out", required=True)
    h = sub.add_parser("human")
    h.add_argument("--e1", required=True); h.add_argument("--city", action="append", required=True)
    h.add_argument("--out", required=True)
    a = ap.parse_args()
    add_repo(a.repo)
    {"points": cmd_points, "sample": cmd_sample, "fetch": cmd_fetch, "table": cmd_table, "human": cmd_human}[a.cmd](a)


if __name__ == "__main__":
    main()
