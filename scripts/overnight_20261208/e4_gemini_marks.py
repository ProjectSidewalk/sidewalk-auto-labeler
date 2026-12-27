"""E4 (overnight 2026-12-08): score the cached Gemini crosswalk legs (RampNet branch 274-crosswalk-gemini-legs,
raw per-view boxes) against Jon's recall285 Juneau marks. No model calls.

Hit rule (frozen in the overnight results file before scoring): a sure mark within 25 m is hit by a leg iff, in
at least one view where the mark projects inside the view, it lies inside a box grown by MARGIN of the view on
each side. Views: the leg's own `view` dict (yaw, pitch, fov). Same gnomonic math as RampNet equirect_tiling.

Usage: python e4_gemini_marks.py <recall285_verdicts.json> <s4_juneau_preds.jsonl> <out.json> <leg.jsonl>...
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import juneau_scoring as js  # noqa: E402

MARGIN = 0.02
THRESH = (0, 50, 70)


def to_view(x, y, v):
    lon, lat = (x - 0.5) * 2 * math.pi, (0.5 - y) * math.pi
    d = (math.cos(lat) * math.sin(lon), math.sin(lat), math.cos(lat) * math.cos(lon))
    yaw, pitch = math.radians(v["yaw_deg"]), math.radians(v["pitch_deg"])
    cp = math.cos(pitch)
    f = (cp * math.sin(yaw), math.sin(pitch), cp * math.cos(yaw))
    r = (f[2], 0.0, -f[0])                       # cross((0,1,0), f)
    n = math.hypot(r[0], r[2]) or 1.0
    r = (r[0] / n, 0.0, r[2] / n)
    up = (f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0])
    zc = sum(a * b for a, b in zip(d, f))
    if zc <= 1e-9:
        return None
    th = math.tan(math.radians(v["fov_h_deg"]) / 2)
    tv = math.tan(math.radians(v["fov_v_deg"]) / 2)
    u = (sum(a * b for a, b in zip(d, r)) / zc / th + 1) / 2
    w = (1 - sum(a * b for a, b in zip(d, up)) / zc / tv) / 2
    return (u, w) if 0 <= u <= 1 and 0 <= w <= 1 else None


def main():
    verd, preds, out_p = sys.argv[1:4]
    legs = sys.argv[4:]
    marks = js.load_marks(verd, preds)
    V = json.load(open(verd, encoding="utf-8"))["panos"]
    res = {}
    s4hit = {}
    for pid, e in marks.items():
        sure = [(x, y) for x, y, _ in e["marks"]]
        h, _ = js.match_one_to_one(sure, [(x, y) for x, y, c in e["preds"] if c >= 0.23])
        s4hit[pid] = h
    for leg_p in legs:
        leg = os.path.basename(leg_p).split(".")[0]
        views = {}
        for line in open(leg_p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("pano_id") not in marks or not r.get("pano_ok") or r.get("error"):
                continue
            views.setdefault(r["pano_id"], {})[r["view_index"]] = r
        out = {"panos_covered": len(views), "panos_needed": len(marks)}
        for t in THRESH:
            n = hit = hit_union = 0
            fa = 0
            for pid, e in marks.items():
                vs = views.get(pid, {})
                if e["empty"]:
                    fa += sum(1 for r in vs.values() for b in r.get("boxes") or [] if (b.get("score") or 0) >= t)
                    continue
                for i, (x, y, _) in enumerate(e["marks"]):
                    if y < js.Y_25M:
                        continue
                    n += 1
                    got = False
                    for r in vs.values():
                        uv = to_view(x, y, r["view"])
                        if uv is None:
                            continue
                        for b in r.get("boxes") or []:
                            if (b.get("score") or 0) < t:
                                continue
                            y0, x0, y1, x1 = [c / 1000 for c in b["box_2d"]]
                            if x0 - MARGIN <= uv[0] <= x1 + MARGIN and y0 - MARGIN <= uv[1] <= y1 + MARGIN:
                                got = True
                                break
                        if got:
                            break
                    hit += got
                    idx = [k for k, m in enumerate(e["marks"]) if m[2] == e["marks"][i][2]][0]
                    hit_union += got or (idx in s4hit[pid])
            n_empty = sum(1 for e in marks.values() if e["empty"])
            out[f"score>={t}"] = {"marks": n, "hit": hit, "recall": round(hit / n, 3) if n else None,
                                  "union_with_s4": hit_union, "union_recall": round(hit_union / n, 3) if n else None,
                                  "boxes_on_empty_panos": fa, "empty_panos": n_empty,
                                  "boxes_per_empty_pano": round(fa / n_empty, 2) if n_empty else None}
        res[leg] = out
        print(leg, json.dumps(out))
    json.dump(res, open(out_p, "w"), indent=1)


if __name__ == "__main__":
    main()
