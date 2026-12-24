"""Blind cause-reading deck: shuffled crops with no city, class or score on them.

Draws (seed 1223): Rio Linda, all 20 rolled corners, all 14 other false detections and 40 true ramps (the gate);
120 false points of the released detector at >= 0.30 on Project Sidewalk panoramas (one per panorama, at most 15 a city);
60 AI-placed labels that a person rejected. The key is written apart and is not opened until every card is read.
"""
import csv, json, random, sys
import pandas as pd
D = sys.argv[1]; rng = random.Random(1223)
cls = json.load(open(f"{D}/rio_class.json")); K = []
by = {}
for u, c in sorted(cls.items()): by.setdefault(c, []).append(u)
K += [(u, "rio", c, f"crops_rio|{u}") for c, n in (("ROLLED", 20), ("OTHER_FALSE", 15), ("TRUE", 40)) for u in (by[c] if len(by[c]) <= n else rng.sample(by[c], n))]
p = pd.read_csv(f"{D}/peaks_labelled.csv.gz"); p = p[(p.model == "rel") & (p.score >= .3) & (p.label == "fp")]
p = p.sample(frac=1, random_state=1223).drop_duplicates("key"); p = p[p.groupby("city").cumcount() < 15].head(120)
K += [(r.uid, "ps", r.why, f"crops_ps|{r.uid}") for r in p.itertuples()]
m = pd.read_csv(f"{D}/ai_manifest.csv", dtype=str); m = m[(m.label_class == "incorrect") & (m.status == "ok")].sample(60, random_state=1223)
K += [(r.label_uid, "ai", "rejected", f"ai|{r.crop_path}") for r in m.itertuples()]
rng.shuffle(K)
w = csv.writer(open(f"{D}/deck_key.csv", "w")); w.writerow(["card", "uid", "group", "cls", "src"])
for i, k in enumerate(K): w.writerow([i, *k])
print(pd.DataFrame(K, columns=["u", "g", "c", "s"]).groupby(["g", "c"]).size())
