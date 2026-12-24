import sys, gzip, pandas as pd, re
from lib import load
D = sys.argv[1]
d = load(f"{D}/labels_CurbRamp.csv.gz")
pl = [l.strip() for l in gzip.open(f"{D}/panolist.txt.gz", "rt")]
have = {(p.split("/")[-3], p.split("/")[-1][:-4]) for p in pl}
d["pix"] = [(c, p) in have for c, p in zip(d.city, d.pano_id)]
print("labels", len(d), "cities", d.city.nunique()); print(d.cls.value_counts())
for a, g in d.groupby("ai"):
    print("\nAI-placed" if a else "\nhuman-placed")
    r = g[g.cls != "open"]
    print(r.groupby(["pano_source", "cls"]).agg(labels=("label_uid", "size"), panos=("pano_id", "nunique"), cities=("city", "nunique"), pixels=("pix", "sum")))
r = d[d.cls == "rejected"]
print(r.groupby(["ai", "city"]).agg(n=("label_uid", "size"), panos=("pano_id", "nunique"), pix=("pix", "sum"), lead=("lead_disagree", lambda s: (s > 0).sum())).sort_values("n", ascending=False).to_string())
q = d[d.pix & (d.cls == "rejected")]
print("rejected with pixels: labels", len(q), "panos", q.pano_id.nunique(), "cities", q.city.nunique(), "top share", q.city.value_counts(normalize=True).iloc[0])
txt = (d.description.fillna("") + " " + d.comments.fillna("")).str.lower()
for k in ["roll(ed)? ?curb|rolled|roll-?over|mountable", "slop", "driveway", "alley", "flush", "not a (curb )?ramp|no (curb )?ramp|isn.t a", "placement|misplaced|wrong (spot|place|location)", "duplicate|already"]:
    m = txt.str.contains(k, regex=True)
    print(f"{k:60s} all {m.sum():5d} rejected {(m & (d.cls == 'rejected')).sum():4d} with pixels {(m & d.pix & (d.cls == 'rejected')).sum()}")
m = txt.str.contains("roll", regex=False)
for _, x in d[m].head(60).iterrows(): print(x.label_uid, x.cls, x.agree, x.disagree, x.pix, "|", txt[_][:220].replace("\n", " "))
print("any text among rejected", (txt[d.cls == "rejected"].str.strip() != "").sum())
print("AI cities", d[d.ai == 1].groupby(["city", "cls"]).size().unstack())
