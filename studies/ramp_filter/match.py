"""Attach human verdicts to detector peaks on Project Sidewalk panoramas.

A peak is `fp` when its nearest settled label within R is a rejected CurbRamp or a confirmed NoCurbRamp and no
CurbRamp label that is confirmed or still open lies within 1.5 R; `tp` when its nearest label is a confirmed CurbRamp
and no such negative lies within R. Anything else stays unlabelled and is not used. R is the benchmark radius
(0.022 of the width, seam-wrapped). One row per (model, peak). GSV clicks are level-frame and peaks rig-frame; the
gap (camera tilt, a few degrees at most) is inside R (7.9 degrees).

Usage: python match.py DATA_DIR  -> DATA_DIR/peaks_labelled.csv.gz
"""
import glob, json, sys
import numpy as np, pandas as pd
from lib import load
R = 0.022
D = sys.argv[1]


def dist(x, y, X, Y):
    dx = np.abs(X - x); dx = np.minimum(dx, 1 - dx)
    return np.hypot(dx, (Y - y) / 2)


def main():
    P = {}
    for f in glob.glob(f"{D}/peaks/peaks_*.jsonl"):
        for l in open(f):
            r = json.loads(l); P[r["key"]] = r
    c, n = load(f"{D}/labels_CurbRamp.csv.gz"), load(f"{D}/labels_NoCurbRamp.csv.gz")
    c["role"] = c.cls.map({"confirmed": "tp", "rejected": "fp", "open": "open"}); c["why"] = "rejected_curbramp"
    n = n[n.cls == "confirmed"].copy(); n["role"] = "fp"; n["why"] = "confirmed_nocurbramp"
    L = pd.concat([c, n]); L["key"] = L.city + ":" + L.pano_id
    L = L[L.key.isin(P)]
    L["x"] = L.pano_x / L.pano_width; L["y"] = L.pano_y / L.pano_height
    out, hit = [], set()
    for key, g in L.groupby("key"):
        X, Y, role = g.x.values, g.y.values, g.role.values
        for m in ("rel", "s1"):
            for i, (x, y, s) in enumerate(P[key][m]):
                d = dist(x, y, X, Y); near = d < R
                if not near.any(): continue
                j = int(np.argmin(np.where(role == "open", 9, d) if (near & (role != "open")).any() else d))
                if role[j] == "fp" and not ((d < 1.5 * R) & np.isin(role, ["tp", "open"])).any(): lab = "fp"
                elif role[j] == "tp" and not (near & (role == "fp")).any(): lab = "tp"
                else: continue
                r = g.iloc[j]
                out.append(dict(uid=f"{key}:{m}:{i}", key=key, city=r.city, model=m, x=x, y=y, score=s, label=lab,
                                why=r.why if lab == "fp" else "", label_uid=r.label_uid, ai=r.ai, source=r.pano_source,
                                text=(str(r.comments) if isinstance(r.comments, str) else "")[:300]))
    o = pd.DataFrame(out); o.to_csv(f"{D}/peaks_labelled.csv.gz", index=False)
    for t in (0.05, 0.3, 0.55):
        q = o[o.score >= t]
        print("score >=", t); print(q.groupby(["model", "label", "why"]).agg(n=("uid", "size"), panos=("key", "nunique"), cities=("city", "nunique")))
    q = o[(o.score >= .3) & (o.model == "rel") & (o.label == "fp")]
    print(q.groupby(["why", "city"]).key.nunique().sort_values(ascending=False).to_string())


main()
