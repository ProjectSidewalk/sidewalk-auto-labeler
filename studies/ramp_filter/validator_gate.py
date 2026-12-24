"""Plan 2, second question: is the existing validator safe as a per-source gate? Cutoffs come from the OTHER towns of the source.
Usage: python validator_gate.py RELEASED_REPO"""
import json, sys
import numpy as np
from existing_tools import lg
SRC = {"gsv": "bend gainesville laurens_gsv paterson sao_paulo".split(),
       "mapillary": "annapolis budapest_district5 clovis juneau laurens_mapillary morgantown richmond".split(), "panoramax": ["bayonne"]}
repo = sys.argv[1]; T = {}
for t in sum(SRC.values(), []):
    c = json.load(open(f"{repo}/analysis_out/verifier_258/candidates/{t}.json")); v = json.load(open(f"{repo}/analysis_out/verifier_258/validator_scores/{t}.json"))["rows"]
    r = [(a["label"] == "tp", lg(a["score"]), 1.1829 * lg(a["score"]) + .2004 * lg(b["p_correct"])) for a, b in zip(c["candidates"], v) if a["label"] != "ignored" and a["score"] >= .3]
    a = np.array(r, float); T[t] = dict(y=a[:, 0] > 0, z=(a[:, 1], a[:, 2]), n=c["n_gt"])


def cut(ts, k, how):
    def q(names, share):
        z = np.sort(np.concatenate([T[t]["z"][k][T[t]["y"]] for t in names])); return z[int(share * sum(T[t]["n"] for t in names))]
    return q(ts, .01) if how == "a" else min(q([t], .01) for t in ts)


rng = np.random.default_rng(1223)
for how in "ab":
    print("cutoff rule", how); R = {}
    for s, ts in SRC.items():
        for t in ts:
            o = [u for u in ts if u != t] or SRC["mapillary"]; row = []
            for k in (0, 1):
                c = cut(o, k, how); z, y = T[t]["z"][k], T[t]["y"]; row += [int((z[~y] < c).sum()), 100 * (z[y] < c).sum() / T[t]["n"]]
            f = int((~T[t]["y"]).sum()); R[t] = (s, f, *row)
            print(f"  {s:9s} {t:20s} false {f:3d} | threshold removes {row[0]:2d}, loses {row[1]:.1f} | validator removes {row[2]:2d}, loses {row[3]:.1f}{'  UNSAFE' if row[3] > 2 else ''}")
    for s in ("gsv", "mapillary", "all"):
        q = [r for r in R.values() if s in (r[0], "all") and (s != "all" or r[0] != "panoramax")]; a = np.array([[r[1], r[2], r[4]] for r in q], float)
        g = lambda m: (m[:, 2].sum() - m[:, 1].sum()) / m[:, 0].sum()
        b = [g(a[rng.integers(0, len(a), len(a))]) for _ in range(4000)]
        print(f"  == {s}: threshold {a[:,1].sum()/a[:,0].sum():.2f} validator {a[:,2].sum()/a[:,0].sum():.2f} gain {g(a):+.2f} town [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}] worst loss thr {max(r[3] for r in q):.1f} val {max(r[5] for r in q):.1f}")
