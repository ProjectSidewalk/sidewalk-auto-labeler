"""E4 placebo: the same hit rule with every mark rotated in yaw by +90 and +180 deg (x + 0.25, x + 0.5), and
box size stats. High placebo hit rates would mean the box-containment rule is lenient.
Usage: python e4_placebo.py <recall285_verdicts.json> <s4_juneau_preds.jsonl> <out.json> <leg.jsonl>..."""
import json, os, sys, statistics
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import juneau_scoring as js
from e4_gemini_marks import to_view, MARGIN
verd, preds, out_p = sys.argv[1:4]
marks = js.load_marks(verd, preds)
res = {}
for leg_p in sys.argv[4:]:
    leg = os.path.basename(leg_p).split(".")[0]
    views = {}
    areas = []
    for line in open(leg_p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("pano_id") not in marks or not r.get("pano_ok") or r.get("error"):
            continue
        views.setdefault(r["pano_id"], {})[r["view_index"]] = r
        for b in r.get("boxes") or []:
            y0, x0, y1, x1 = [c / 1000 for c in b["box_2d"]]
            areas.append(max(0, x1 - x0) * max(0, y1 - y0))
    out = {"n_boxes_on_80": len(areas), "box_area_median": round(statistics.median(areas), 4) if areas else None,
           "box_area_p90": round(sorted(areas)[int(0.9 * (len(areas) - 1))], 4) if areas else None}
    for shift in (0.0, 0.25, 0.5):
        n = hit = 0
        for pid, e in marks.items():
            if e["empty"]:
                continue
            for x, y, _ in e["marks"]:
                if y < js.Y_25M:
                    continue
                n += 1; xs = (x + shift) % 1.0; got = False
                for r in views.get(pid, {}).values():
                    uv = to_view(xs, y, r["view"])
                    if uv is None:
                        continue
                    for b in r.get("boxes") or []:
                        y0, x0, y1, x1 = [c / 1000 for c in b["box_2d"]]
                        if x0 - MARGIN <= uv[0] <= x1 + MARGIN and y0 - MARGIN <= uv[1] <= y1 + MARGIN:
                            got = True; break
                    if got: break
                hit += got
        out[f"shift_{shift}"] = [hit, n]
    res[leg] = out; print(leg, out)
json.dump(res, open(out_p, "w"), indent=1)
