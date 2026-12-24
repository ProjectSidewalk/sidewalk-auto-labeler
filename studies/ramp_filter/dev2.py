"""Plan 2 development gate. Usage: python dev2.py DATA (needs feats2/*.npz, points2.csv.gz) OPENRIG S1REPO"""
import glob, json, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from existing_tools import lg
warnings.filterwarnings("ignore")
D = sys.argv[1]; REPO = dict(rel=sys.argv[2], s1=sys.argv[3])
TOWNS = "annapolis bayonne bend budapest_district5 clovis gainesville morgantown paterson".split()
p = pd.read_csv(f"{D}/points2.csv.gz"); Z = [np.load(f) for f in sorted(glob.glob(f"{D}/feats2/*.npz"))]
ix = {u: i for i, u in enumerate(np.concatenate([z["uid"] for z in Z]))}; F = np.concatenate([z["f"] for z in Z]).astype("f4")
print("features", F.shape, "points", len(p)); X = F[p.uid.map(ix).astype(int)]
tr = (p.set != "dev").values; g = p[tr]; yt = g.y_.values; w = np.zeros(len(g))
for s in ("r3", "pk"):
    for c in (0, 1): m = ((g.set == s) & (g.y_ == c)).values; w[m] = len(g) / 4 / m.sum()
sc = StandardScaler().fit(X[tr]); Xt = sc.transform(X[tr]); fit = lambda i, C: LogisticRegression(C=C, max_iter=500).fit(Xt[i], yt[i], sample_weight=w[i])
best = None
for C in (1e-5, 1e-4, 1e-3, 1e-2):
    o = np.zeros(len(g))
    for a, b in GroupKFold(5).split(Xt, yt, g.town): o[b] = fit(a, C).decision_function(Xt[b])
    r = {s: roc_auc_score(yt[g.set == s], o[g.set == s]) for s in ("r3", "pk")}; k = sum(r.values()) / 2; print("C", C, "left-out-city AUC", {a: round(b, 3) for a, b in r.items()}, flush=True)
    if best is None or k > best[0]: best = (k, C)
H = fit(np.arange(len(g)), best[1]); print("chosen C", best[1]); np.savez(f"{D}/head2.npz", coef=H.coef_, b=H.intercept_, mean=sc.mean_, scale=sc.scale_, C=best[1])
d = p[~tr].copy(); d["h"] = H.decision_function(sc.transform(X[~tr])); d["d"] = lg(d.score); d["v"] = lg(d.val); d["y"] = d.y_ == 1; d.to_csv(f"{D}/dev2_scores.csv", index=False)
ARMS = {"threshold": None, "baseline": None, "baseline refit": ["d", "v"], "A1": ["d", "h"], "A2": ["d", "h", "v"]}
lr = lambda a, c: LogisticRegression(C=1e6, max_iter=1000).fit(a[c], a.y)


def cut(q, k, lose): z = np.sort(q[k].values[q.y.values]); return z[min(lose, len(z) - 1)]


for m, name in (("rel", "released"), ("s1", "DINOv3 s1")):
    q = d[d.model == m].copy(); ngt = {t: json.load(open(f"{REPO[m]}/analysis_out/verifier_258/candidates/{t}.json"))["n_gt"] for t in TOWNS + ["manual_gold", "sao_paulo"]}
    q["threshold"] = q.d; q["baseline"] = 1.1829 * q.d + .2004 * q.v; fitpool = q[q.town.isin(TOWNS + ["sao_paulo"])]
    for k, c in ARMS.items():
        if c is None: continue
        q[k] = 0.
        for t in TOWNS + ["manual_gold"]: r = lr(fitpool[fitpool.town != t], c); i = q.town == t; q.loc[i, k] = r.decision_function(q.loc[i, c])
        print(name, k, "weights on all towns", dict(zip(c, lr(fitpool, c).coef_[0].round(3))))
    e = q[q.town.isin(TOWNS)]; print(f"\n{name}: 8 towns, false {(~e.y).sum()} true {e.y.sum()} ramps {sum(ngt[t] for t in TOWNS)}")
    print("AUC", {k: round(roc_auc_score(e.y, e[k]), 3) for k in ARMS}, "check alone", round(roc_auc_score(e.y, e.h), 3), "validator alone", round(roc_auc_score(e.y, e.v), 3))
    by = {t: e[e.town == t] for t in TOWNS}; Q = [(t, [x for _, x in by[t].groupby("pano")]) for t in TOWNS]
    AR = {t: {k: (np.sort(by[t][k][by[t].y]), np.sort(by[t][k][~by[t].y])) for k in ARMS} for t in TOWNS}
    def stat(ts, loss):
        N = int(loss * sum(ngt[t] for t in ts)); o = {}
        for k in ARMS:
            y = np.sort(np.concatenate([AR[t][k][0] for t in ts])); f = np.concatenate([AR[t][k][1] for t in ts]); o[k] = (f < y[N]).mean()
        return o
    rng = np.random.default_rng(1223)
    for loss in (.01, .02):
        a = stat(TOWNS, loss); base = max(("baseline", "baseline refit"), key=lambda k: a[k]); B = [stat(list(rng.choice(TOWNS, 8)), loss) for _ in range(2000)]
        P = []; cols = list(ARMS)
        arr = [[(x[cols].values, x.y.values) for x in v] for _, v in Q]
        for _ in range(1000):
            s = [z for v in arr for z in [v[j] for j in rng.integers(0, len(v), len(v))]]; V = np.concatenate([z[0] for z in s]); Y = np.concatenate([z[1] for z in s])
            N = int(loss * sum(ngt[t] for t in TOWNS) * Y.sum() / e.y.sum()); P.append({k: (V[~Y, i] < np.sort(V[Y, i])[N]).mean() for i, k in enumerate(cols)})
        for k in ARMS:
            c = cut(e, k, int(loss * sum(ngt[t] for t in TOWNS))); L = {t: 100 * (by[t][k][by[t].y] < c).sum() / ngt[t] for t in TOWNS}; wt = max(L, key=L.get)
            z = lambda S, l: "[%+.3f, %+.3f]" % tuple(np.percentile([b[k] - b[base] for b in S], [l, 100 - l]))
            print(f"  lose {loss:.0%} {k:15s} removed {a[k]:.3f} vs {base} {a[k]-a[base]:+.3f} town97.5 {z(B, 1.25)} town95 {z(B, 2.5)} pano95 {z(P, 2.5)} worst town {wt} -{L[wt]:.1f}")
            if loss == .01: print("       per town removed/false, lost:", "; ".join(f"{t[:9]} {(by[t][k][~by[t].y] < c).sum()}/{(~by[t].y).sum()} -{L[t]:.1f}" for t in TOWNS))
    e = q[q.town == "manual_gold"]
    for k in ARMS: print(f"  manual_gold lose 1% {k:15s} removed {(e[k][~e.y] < cut(e, k, int(.01 * ngt['manual_gold']))).mean():.3f} of {(~e.y).sum()}")
