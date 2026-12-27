"""Day 2 (2026-12-08), task 2: city-wide counts of the candidate Crosswalk send-path gate, by rig. No crops, no
ratings: counts and rates only.

Stages, per city and rig (labels, and labels per 100 panos of that rig in the run):
  S0 as sent: s4 >= 0.23, 49-deg rig mask, 5.625-deg range gate (static_breaker.sendable);
  S1 static suppressed unless E1-corroborated: E2 rule with its Juneau-frozen r 0.010 / S 0.10 (20 m thinning,
     h >= 3); a static label survives iff E1 keeps it;
  S2 E1 gate: keep iff an E1 crosswalk pixel lies within 0.02 (x wrapped). Since S1 only removes labels E1 does
     not keep, S2 equals the E1 gate alone; S1 is reported because it is the fallback when E1 has no pixels.
  The breaker (Q 0.30, >= 10 thinned frames) is a flag only: labels of S2 in tripped sequences are counted.
  A label whose pano has no E1 output (fetch failed) is counted separately and treated as not kept by E1.

Mapillary-gate agreement: on the seeded E2/E5 corroboration samples only (same seed and code as
e2_corroboration_sample.py, read from its caches; no new Graph calls).

Usage: python day2_city_table.py --e1 <e1_city dir> --out <json> [--points city_points_all.csv]
          --city <name>=<results.jsonl.gz>[,<mly cache json>] ...
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import static_breaker as sb  # noqa: E402

R, S, Q, KEEP_D = 0.010, 0.10, 0.30, 0.02
SEED = 20261208


def mly_corroborated(dets, x, y):
    """Same test as e2_corroboration_sample.py: a crosswalk polygon within 0.02, x wrapped by translation."""
    from shapely.affinity import translate
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from e2_corroboration_sample import XW, polys
    gs = [g.buffer(0) for det in dets if det["value"] in XW for g in polys(det)]
    if not gs:
        return False
    u = unary_union(gs)
    p = Point(x, y)
    return min(u.distance(p), translate(u, 1, 0).distance(p), translate(u, -1, 0).distance(p)) <= 0.02


def kappa(a, b, c, d):
    """a both keep, b only first, c only second, d neither."""
    n = a + b + c + d
    if not n:
        return None
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--city", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", help="the points CSV sent to klone: checks label order (city#i) matches")
    a = ap.parse_args()
    import csv
    sent = {r["point_id"]: (r["pano_id"], float(r["x"]), float(r["y"]))
            for r in csv.DictReader(open(a.points, encoding="utf-8"))} if a.points else None
    res = {"params": {"r": R, "S": S, "Q": Q, "keep_d": KEEP_D}, "cities": {}}
    for spec in a.city:
        city, rest = spec.split("=", 1)
        parts = rest.split(",")
        panos = sb.load_runs([parts[0]])
        labels, frames, _ = sb.score_labels(panos, R)
        brk = sb.breaker(labels, frames, Q)
        tripped = {s for s, v in brk.items() if v[2]}
        if sent is not None:
            for i, L in enumerate(labels):
                q = sent[f"{city}#{i}"]
                assert q[0] == L["pano"] and abs(q[1] - L["x"]) < 1e-6 and abs(q[2] - L["y"]) < 1e-6, (city, i)
            assert f"{city}#{len(labels)}" not in sent, city
        e1 = {}
        for pid in {L["pano"] for L in labels}:
            p = os.path.join(a.e1, "panos", pid + ".json")
            if os.path.exists(p):
                rec = json.load(open(p))
                if not rec.get("missing"):
                    e1[pid] = {q["point_id"]: q["xw_dist"] for q in rec["points"]}
        rig_panos = collections.Counter(p["rig"] for p in panos.values())
        rows = collections.defaultdict(lambda: collections.Counter())
        for i, L in enumerate(labels):
            d = e1.get(L["pano"], {}).get(f"{city}#{i}", "absent") if L["pano"] in e1 else "absent"
            L["e1"] = None if d == "absent" else d
            L["e1_keep"] = d != "absent" and d is not None and d <= KEEP_D
            st = sb.is_static(L, S)
            for rig in (L["rig"], "ALL"):
                r = rows[rig]
                r["S0"] += 1
                r["no_e1_pixels"] += d == "absent"
                r["static"] += st
                if not st or L["e1_keep"]:
                    r["S1"] += 1
                if L["e1_keep"]:
                    r["S2"] += 1
                    r["S2_in_tripped_seq"] += L["seq"] in tripped
        out_rows = {}
        for rig, r in rows.items():
            n = sum(rig_panos.values()) if rig == "ALL" else rig_panos[rig]
            out_rows[rig] = {"panos": n, **dict(r),
                             **{f"{k}_per100": round(100 * r[k] / n, 1) for k in ("S0", "S1", "S2")}}
        agree = None
        if len(parts) > 1 and os.path.exists(parts[1]):
            cache = json.load(open(parts[1]))
            rng = random.Random(f"{SEED}:{city}")
            st_pool = [L for L in labels if L["h"] >= 3 and L["share"] >= 0.10]
            ns_pool = [L for L in labels if not (L["h"] >= 3 and L["share"] >= 0.10)]
            agree = {}
            for name, pool in (("static", st_pool), ("non_static", ns_pool)):
                samp = rng.sample(pool, min(100, len(pool)))
                c = collections.Counter()
                for L in samp:
                    dets = cache.get(L["pano"])
                    if not isinstance(dets, list) or L["pano"] not in e1:
                        c["skipped"] += 1
                        continue
                    m = mly_corroborated(dets, L["x"], L["y"])
                    c[("both" if L["e1_keep"] else "mly_only") if m else ("e1_only" if L["e1_keep"] else "neither")] += 1
                c = dict(c)
                c["kappa"] = kappa(c.get("both", 0), c.get("e1_only", 0), c.get("mly_only", 0), c.get("neither", 0))
                agree[name] = c
        res["cities"][city] = {"by_rig": out_rows, "sequences_tripped": len(tripped),
                               "sequences_eligible": len(brk), "e1_vs_mapillary_sample": agree}
        print(city, json.dumps(out_rows["ALL"]), json.dumps(agree))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
