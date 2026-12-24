"""Panoramas to run the detectors on: every staged one that carries a settled CurbRamp or NoCurbRamp label."""
import csv, gzip, sys
import pandas as pd
from lib import load
D = sys.argv[1]
path = {}
for l in gzip.open(f"{D}/panolist.txt.gz", "rt"):
    p = l.strip().split("/"); path.setdefault((p[-3], p[-1][:-4]), "/gscratch/scrubbed/jfroehli/" + l.strip())
want = {}
for t in ("CurbRamp", "NoCurbRamp"):
    d = load(f"{D}/labels_{t}.csv.gz"); d = d[d.cls != "open"]
    d["pix"] = [k in path for k in zip(d.city, d.pano_id)]
    print(t, d.groupby(["cls", "pix"]).agg(n=("label_uid", "size"), panos=("pano_id", "nunique"), cities=("city", "nunique")))
    for k in zip(d.city, d.pano_id):
        if k in path: want[k] = path[k]
with open(f"{D}/panos.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["key", "path"])
    for (c, p), q in sorted(want.items(), key=lambda x: x[0][1]): w.writerow([f"{c}:{p}", q])
print("panos", len(want))
