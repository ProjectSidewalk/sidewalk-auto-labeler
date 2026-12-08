"""E2 variant on cities without votes: what share of static (suppressed) labels would a Mapillary crosswalk
polygon within 0.02 corroborate (and so rescue under "suppress only uncorroborated")? Compared with the same
share on non-static labels. Seeded random samples; Mapillary Graph API `/{image}/detections`, read-only, about
3 requests/s. Token from a .env path, never printed or written. Own cache file (the frozen probe caches in
xwalk_plan/mly_probe are not touched).

Usage: python e2_corroboration_sample.py <.env> <cache.json> <out.json> <e2_city.json>... [--n 100]
"""
import argparse
import base64
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request

import mapbox_vector_tile
from shapely.affinity import scale, translate
from shapely.geometry import Point, shape
from shapely.ops import unary_union

XW = ("construction--flat--crosswalk-plain", "marking--discrete--crosswalk-zebra")
SEED = 20261208


def polys(det):
    t = mapbox_vector_tile.decode(base64.b64decode(det["geometry"]), default_options={"y_coord_down": True})
    return [scale(shape(f["geometry"]), 1 / l["extent"], 1 / l["extent"], origin=(0, 0))
            for l in t.values() for f in l["features"]]


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env")
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("cities", nargs="+")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    tok = None
    for line in open(a.env):
        m = re.match(r"\s*MAPILLARY_ACCESS_TOKEN\s*=\s*(.+)", line)
        if m:
            tok = m.group(1).strip().strip("\"'")
    cache = json.load(open(a.cache)) if os.path.exists(a.cache) else {}

    def dets(pid):
        if pid in cache:
            return cache[pid]
        url = f"https://graph.mapillary.com/{pid}/detections?fields=value,geometry&access_token={tok}"
        for attempt in range(4):
            try:
                cache[pid] = json.load(urllib.request.urlopen(url, timeout=60)).get("data", [])
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(15 * (attempt + 1))
                    continue
                cache[pid] = {"err": e.code}
                break
            except Exception as e:  # noqa: BLE001
                cache[pid] = {"err": str(e)[:80]}
                break
        time.sleep(0.33)
        return cache[pid]

    res = {}
    for path in a.cities:
        city = os.path.basename(path).replace("e2_", "").replace(".json", "")
        labels = json.load(open(path))["labels"]
        st = [L for L in labels if L["h"] >= 3 and L["share"] >= 0.10]
        ns = [L for L in labels if not (L["h"] >= 3 and L["share"] >= 0.10)]
        rng = random.Random(f"{SEED}:{city}")
        out = {}
        for name, pool in (("static", st), ("non_static", ns)):
            samp = rng.sample(pool, min(a.n, len(pool)))
            k = n = err = 0
            by_rig = {}
            for L in samp:
                d = dets(L["pano"])
                if isinstance(d, dict):
                    err += 1
                    continue
                gs = [g.buffer(0) for det in d if det["value"] in XW for g in polys(det)]
                corr = False
                if gs:
                    u = unary_union(gs)
                    p = Point(L["x"], L["y"])
                    dist = min(u.distance(p), translate(u, 1, 0).distance(p), translate(u, -1, 0).distance(p))
                    corr = dist <= 0.02
                n += 1
                k += corr
                r = by_rig.setdefault(L["rig"], [0, 0])
                r[0] += corr
                r[1] += 1
            out[name] = {"pool": len(pool), "sampled": n, "errors": err, "corroborated": k,
                         "share": round(k / n, 3) if n else None, "wilson95": wilson(k, n), "by_rig": by_rig}
        res[city] = out
        json.dump(cache, open(a.cache, "w"))
        print(city, json.dumps(out), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
