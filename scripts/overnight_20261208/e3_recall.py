"""E3 (overnight 2026-12-08): propose-then-verify recall on Juneau's recall285 marks (rule frozen in the overnight
results file before this ran).

Proposal sets (all matched to the 110 sure marks within 25 m with RampNet recall_check's exact matcher):
  P0 s4 >= 0.23 (baseline);  P1 s4 >= 0.10;
  P2 P0 + Mapillary crosswalk polygon points > 0.05 from every s4 >= 0.23 peak;
  P3 P0 + E1 (our Vistas) component points (area >= 50 mask px) > 0.05 from every s4 >= 0.23 peak;
  P4 P1 + the extra points of P2 and P3;
  V  P0 + every P4 extra whose round-3 validator verdict is Agree (p_correct >= 0.5), when predictions exist.

Usage: python e3_recall.py --verdicts <recall285_verdicts.json> --preds <s4_juneau_preds.jsonl>
          --mly-cache <recall_cache.json> [--e1 <e1 out dir>] [--validator <predictions csv> --candidates <csv>]
          --out <dir> [--write-candidates]
"""
import argparse
import base64
import csv
import json
import os
import sys

import mapbox_vector_tile
from shapely.affinity import scale
from shapely.geometry import shape
from shapely.ops import nearest_points

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import juneau_scoring as js  # noqa: E402

XW = ("construction--flat--crosswalk-plain", "marking--discrete--crosswalk-zebra")
MIN_AREA = 50
SEP = 0.05
W, H = 8000, 4000   # Juneau recall panos' native size; validator labels.csv wants pixels


def mly_points(dets):
    pts = []
    for det in dets:
        if det["value"] not in XW:
            continue
        t = mapbox_vector_tile.decode(base64.b64decode(det["geometry"]), default_options={"y_coord_down": True})
        for l in t.values():
            for f in l["features"]:
                g = scale(shape(f["geometry"]), 1 / l["extent"], 1 / l["extent"], origin=(0, 0)).buffer(0)
                if g.is_empty:
                    continue
                c = g.centroid
                p = c if g.contains(c) else nearest_points(g, c)[0]
                pts.append((p.x % 1.0, min(max(p.y, 0.0), 1.0)))
    return pts


def far_from(pts, ref):
    return [p for p in pts if all(js.wrap_dist(p[0], p[1], r[0], r[1]) > SEP for r in ref)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--mly-cache", required=True)
    ap.add_argument("--e1")
    ap.add_argument("--validator")
    ap.add_argument("--candidates")
    ap.add_argument("--write-candidates", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    marks = js.load_marks(a.verdicts, a.preds)
    V = json.load(open(a.verdicts, encoding="utf-8"))["panos"]
    cache = json.load(open(a.mly_cache))
    e1 = {}
    if a.e1:
        for pid in marks:
            p = os.path.join(a.e1, "panos", pid + ".json")
            if os.path.exists(p):
                e1[pid] = json.load(open(p))
    sets = {k: {} for k in ("P0", "P1", "P2", "P3", "P4")}
    extras = {}
    for pid, e in marks.items():
        p0 = [(x, y) for x, y, c in e["preds"] if c >= 0.23]
        p1 = [(x, y) for x, y, c in e["preds"] if c >= 0.10]
        d = cache.get(pid)
        mx = far_from(mly_points(d), p0) if isinstance(d, list) else []
        ex = []
        if pid in e1 and not e1[pid].get("missing"):
            ex = far_from([(c["x"], c["y"]) for c in e1[pid]["components"] if c["area"] >= MIN_AREA], p0)
        sets["P0"][pid] = p0
        sets["P1"][pid] = p1
        sets["P2"][pid] = p0 + mx
        sets["P3"][pid] = p0 + ex
        # P4 extras: s4 0.10-0.23 peaks, plus segmenter points not within SEP of any P1 point already kept
        sub = [(x, y) for x, y, c in e["preds"] if 0.10 <= c < 0.23]
        seg = far_from(mx + ex, p1)
        dedup = []
        for q in seg:
            if all(js.wrap_dist(q[0], q[1], r[0], r[1]) > 0.01 for r in dedup):
                dedup.append(q)
        sets["P4"][pid] = p1 + dedup
        extras[pid] = [("s4sub", q) for q in sub] + [("seg", q) for q in dedup]
    res = {"e1_panos": len(e1), "sets": {}}
    for k, s in sets.items():
        h, n = js.recall(marks, s)
        empty = [p for p, e in marks.items() if e["empty"]]
        fa = sum(len(s[p]) for p in empty)
        # proxy: proposals on marked panos matching no mark (sure or unsure) within 0.05
        unm = 0
        for p, e in marks.items():
            if e["empty"]:
                continue
            allm = [(m["x"], m["y"]) for m in V[p].get("missed", [])]
            unm += sum(1 for q in s[p] if all(js.wrap_dist(q[0], q[1], mx_, my_) > js.RADIUS for mx_, my_ in allm))
        res["sets"][k] = {"hit": h, "marks": n, "recall": round(h / n, 3), "proposals": sum(len(v) for v in s.values()),
                          "on_empty_panos": fa, "per_empty_pano": round(fa / len(empty), 2),
                          "unmatched_on_marked_panos_proxy": unm}
    if a.write_candidates:
        rows = []
        k = 0
        for pid, ex in extras.items():
            for kind, (x, y) in ex:
                k += 1
                lid = 9100000 + k
                rows.append({"label_uid": f"juneau-ak:{lid}", "city": "juneau-ak", "label_id": lid, "pano_id": pid,
                             "author": "ai", "pano_source": "mapillary", "label_class": "", "tier": "",
                             "expert_class": "", "round3_split": "", "severity": "", "tags": "",
                             "pano_x": round(x * W, 1), "pano_y": round(y * H, 1), "pano_width": float(W),
                             "pano_height": float(H), "camera_pitch": "", "camera_roll": "", "kind": kind})
        with open(os.path.join(a.out, "e3_candidates.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(a.out, "e3_validator_labels.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[c for c in rows[0] if c != "kind"])
            w.writeheader()
            w.writerows({c: r[c] for c in r if c != "kind"} for r in rows)
        res["candidates"] = len(rows)
    if a.validator and a.candidates:
        cand = list(csv.DictReader(open(a.candidates, encoding="utf-8")))
        pc = {r["label_uid"]: float(r["p_correct"]) for r in csv.DictReader(open(a.validator, encoding="utf-8"))
              if r.get("p_correct")}
        ver = {p: list(v) for p, v in sets["P0"].items()}
        by_kind = {}
        for r in cand:
            ok = pc.get(r["label_uid"])
            st = by_kind.setdefault(r["kind"], {"n": 0, "scored": 0, "agree": 0})
            st["n"] += 1
            if ok is None:
                continue
            st["scored"] += 1
            if ok >= 0.5:
                st["agree"] += 1
                ver[r["pano_id"]].append((float(r["pano_x"]) / W, float(r["pano_y"]) / H))
        h, n = js.recall(marks, ver)
        empty = [p for p, e in marks.items() if e["empty"]]
        res["verified"] = {"hit": h, "marks": n, "recall": round(h / n, 3), "candidates_by_kind": by_kind,
                           "on_empty_panos": sum(len(ver[p]) for p in empty),
                           "per_empty_pano": round(sum(len(ver[p]) for p in empty) / len(empty), 2)}
    json.dump(res, open(os.path.join(a.out, "e3_recall.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
