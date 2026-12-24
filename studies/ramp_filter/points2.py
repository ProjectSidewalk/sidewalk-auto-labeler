"""Plan 2: points to describe. Usage: python points2.py DATA OPENRIG VALID_S1 SPLIT_CSV"""
import json, sys
import numpy as np, pandas as pd
D, REL, S1, SPLIT = sys.argv[1:5]
OUT = {"gainesville-fl", "paterson-nj", "sao-paulo-brazil", "laurens-ia", "richmond-va", "juneau-ak", "vancouver-wa", "bend-or",
       "clovis-ca", "clovis-nm", "annapolis-md", "bayonne-nj", "morgantown-wv", "budapest", "budapest-hungary", "rio-linda-ca", "rio_linda", "lyon", "laurens_mapillary"}
DEV = "annapolis bayonne bend budapest_district5 clovis gainesville morgantown paterson sao_paulo manual_gold".split()
P = []
s = pd.read_csv(SPLIT); s = s[~s.city.isin(OUT) & (s.status == "ok") & (s.author == "human")]
K = "/gscratch/makelab/jfroehli/sidewalk-validator-ai/retrain-2026-10/CurbRamp/"
P.append(pd.DataFrame(dict(uid="r3:" + s.label_uid, path=K + s.crop_path, x=-1., y=-1., set="r3", town=s.city, pano=s.pano_id, y_=(s.label_class == "correct").astype(int), score=np.nan, model="")))
q = pd.read_csv(f"{D}/peaks_labelled.csv.gz"); q = q[(~q.city.isin(OUT)) & (~q.ai.astype(bool))]
path = pd.read_csv(f"{D}/panos.csv").set_index("key").path
q["r"] = q.key + "|" + q.x.round(2).astype(str) + "|" + q.y.round(2).astype(str)
q = q.sort_values("score", ascending=False).drop_duplicates(["key", "label_uid"])   # one peak per human point
f = q[q.label == "fp"]; t = q[q.label == "tp"].sample(n=min(5 * len(f), (q.label == "tp").sum()), random_state=1223); q = pd.concat([f, t])
P.append(pd.DataFrame(dict(uid="pk:" + q.uid, path=q.key.map(path), x=q.x, y=q.y, set="pk", town=q.city, pano=q.key.str.split(":", n=1).str[1], y_=(q.label == "tp").astype(int), score=q.score, model=q.model)))
for m, repo in (("rel", REL), ("s1", S1)):
    for c in DEV:
        r = json.load(open(f"{repo}/analysis_out/verifier_258/candidates/{c}.json"))["candidates"]
        v = json.load(open(f"{repo}/analysis_out/verifier_258/validator_scores/{c}.json"))["rows"]
        for i, (a, b) in enumerate(zip(r, v)):
            assert a["pano"] == b["pano"]
            if a["label"] == "ignored" or a["score"] < .3: continue
            P.append(pd.DataFrame([dict(uid=f"dv:{m}:{c}:{i}", path=f"/gscratch/makelab/jonf/rampnet_benchmark/{c}/panos/{a['pano']}.jpg", x=a["x"], y=a["y"], set="dev", town=c, pano=a["pano"], y_=int(a["label"] == "tp"), score=a["score"], model=m, val=b["p_correct"])]))
o = pd.concat(P); assert o.uid.is_unique and o.path.notna().all(); o.to_csv(f"{D}/points2.csv.gz", index=False)
print(o.groupby(["set", "model", "y_"]).agg(n=("uid", "size"), towns=("town", "nunique"), panos=("pano", "nunique")))
print(sorted(o[o.set != "dev"].town.unique()))
