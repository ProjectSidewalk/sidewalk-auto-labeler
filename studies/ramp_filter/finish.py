"""Full counts after detection: weights check against stored caches, points available, and the rolled-curb estimate.
Usage: python finish.py DATA_DIR DINOV3_CHECK_DIR"""
import glob, json, sys
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
D, C = sys.argv[1:3]
P = {}
for f in glob.glob(f"{D}/peaks/peaks_*.jsonl"):
    for l in open(f): r = json.loads(l); P[r["key"]] = r
missing = set(pd.read_csv(f"{D}/panos.csv").key) - set(P); print("panos", len(P), "missing", len(missing))
for city, pat in (("laurens_mapillary", C + "/data/stored/{}/laurens_mapillary.json"), ("rio_linda", C + "/repo/docs/data/dinov3_rio_linda/caches/{}/rio_linda.json")):
    for m, d in (("rel", "released"), ("s1", "dino_s1")):
        n = a = b = 0; ds = [0.]; fl = 0
        for p in json.load(open(pat.format(d)))["panos"]:
            r = P.get(f"{city}:{p['pano']}")
            if r is None: continue
            n += 1; u = np.array([q for q in p["preds"] if q[2] >= .05]).reshape(-1, 3); v = np.array(r[m]).reshape(-1, 3); a += len(u); b += len(v)
            if len(u) and len(v):
                g = np.hypot(u[:, None, 0] - v[None, :, 0], u[:, None, 1] - v[None, :, 1]); i, j = linear_sum_assignment(g); ok = g[i, j] < .005
                ds += list(abs(u[i[ok], 2] - v[j[ok], 2])); fl += ((u[i[ok], 2] >= .3) != (v[j[ok], 2] >= .3)).sum()
        print(f"{city} {m}: panos {n}, stored peaks {a}, ours {b}, matched {len(ds)-1}, score diff max {max(ds):.4f}, crossing 0.30: {fl}")
q = pd.read_csv(f"{D}/peaks_labelled.csv.gz"); q = q[(q.score >= .3) & (q.label == "fp")]
N = q.drop_duplicates(["why", "label_uid"]); print("distinct human points hit at >= 0.30 by either model", len(N), "cities", N.city.nunique())
from scipy.stats import norm
z = norm.ppf(.975)
def wil(x, n):
    p = x / n; c = (p + z*z/2/n) / (1 + z*z/n); h = z * np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n); return c - h, c + h
tot = [0, 0, 0]
for g, x, n, a in (("ps", 2, 102, len(N)), ("ai", 2, 60, 240)):
    e = [x / n * a, wil(x, n)[0] * a, wil(x, n)[1] * a]; tot = [s + t for s, t in zip(tot, e)]; print(g, "available", a, "estimate %.0f [%.0f, %.0f]" % tuple(e))
print("sum of ends: %.0f [%.0f, %.0f]" % tuple(tot))
