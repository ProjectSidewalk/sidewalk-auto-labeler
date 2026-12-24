"""No training: how many false ramps the tools we already have remove, at equal recall, on RampNet's reviewed towns.

Arms: raise the detector's threshold; the site's CurbRamp validator fused with the detector score (RampNet issue 258's
published weights, fitted on Sao Paulo, which is left out here). Detections start at 0.30. Each arm's cut is the one
that loses at most LOSS of the reviewed ramps, chosen on the rows scored, and re-chosen in every resample.
Intervals: 2,000 resamples of panoramas within town, and of whole towns.
Usage: python existing_tools.py RELEASED_REPO DINO_S1_REPO
"""
import json, sys
import numpy as np
T = "annapolis bayonne bend budapest_district5 clovis gainesville juneau laurens_gsv laurens_mapillary morgantown paterson richmond".split()
OPEN = "annapolis bayonne budapest_district5 clovis juneau laurens_mapillary morgantown richmond".split()
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def rows(repo, towns):
    out = []; ngt = 0; panos = {}
    for t in towns:
        c = json.load(open(f"{repo}/analysis_out/verifier_258/candidates/{t}.json"))
        v = json.load(open(f"{repo}/analysis_out/verifier_258/validator_scores/{t}.json"))["rows"]
        ngt += c["n_gt"]
        for a, b in zip(c["candidates"], v):
            assert a["pano"] == b["pano"] and abs(a["x"] - b["x"]) < 1e-6
            if a["label"] == "ignored" or a["score"] < .30: continue
            s = lg(a["score"]); out.append((t, a["pano"], a["label"] == "tp", s, 1.1829 * s + .2004 * lg(b["p_correct"])))
    return out, ngt


def cut(y, z, lose):
    k = np.sort(z[y]); return (z[~y] < k[min(lose, len(k) - 1)]).mean()


def run(repo, towns, name):
    r, ngt = rows(repo, towns); t = np.array([x[0] for x in r]); p = np.array([x[0] + x[1] for x in r])
    y = np.array([x[2] for x in r]); s, f = np.array([x[3] for x in r]), np.array([x[4] for x in r])
    ip = [np.flatnonzero(p == q) for q in np.unique(p)]; tp = np.array([t[i[0]] for i in ip]); it = {q: np.flatnonzero(t == q) for q in towns}
    rng = np.random.default_rng(1223)
    for loss in (.01, .02):
        def stat(i):
            Y = y[i]; lose = int(loss * ngt * Y.sum() / y.sum()); return cut(Y, s[i], lose), cut(Y, f[i], lose)
        b = {"pano": [], "town": []}
        for _ in range(2000):
            b["pano"].append(stat(np.concatenate([ip[j] for q in towns for j in rng.choice(np.flatnonzero(tp == q), (tp == q).sum())])))
            b["town"].append(stat(np.concatenate([it[q] for q in rng.choice(towns, len(towns))])))
        a = stat(np.arange(len(y)))
        ci = lambda k, fn: "[%.2f, %.2f]" % tuple(np.percentile([fn(x) for x in b[k]], [2.5, 97.5]))
        print(f"{name}: false {(~y).sum()} true {y.sum()} ramps {ngt}, lose <= {loss:.0%} of ramps | threshold {a[0]:.3f} {ci('pano', lambda x: x[0])} "
              f"| fused {a[1]:.3f} {ci('pano', lambda x: x[1])} | gain {a[1]-a[0]:+.3f} pano {ci('pano', lambda x: x[1]-x[0])} town {ci('town', lambda x: x[1]-x[0])}")


if __name__ == "__main__":
    for repo, n in zip(sys.argv[1:], ("released", "DINOv3 s1")):
        run(repo, T, n + " 12 towns"); run(repo, OPEN, n + " open 8")
    r, ngt = rows(sys.argv[1], T); y = np.array([x[2] for x in r]); t = np.array([x[0] for x in r])
    print("\nreleased detector, one pooled cut at 1% of ramps: per town, false removed / false, recall points lost")
    for name, k in (("threshold", 3), ("fused", 4)):
        z = np.array([x[k] for x in r]); c = np.sort(z[y])[int(.01 * ngt)]
        for q in T:
            g = t == q; n = json.load(open(f"{sys.argv[1]}/analysis_out/verifier_258/candidates/{q}.json"))["n_gt"]
            print(f"  {name:9s} {q:20s} {(z[g & ~y] < c).sum():2d}/{(g & ~y).sum():2d}  -{100 * (z[g & y] < c).sum() / n:.1f}")
