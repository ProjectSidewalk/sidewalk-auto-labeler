"""Open the key and score the blind cause reading (READING_RULE.md)."""
import sys, pandas as pd
from scipy.stats import beta
D = sys.argv[1]; R = {}
for l in open(f"{D}/reads.txt"):
    a = l.split(); R.update({int(a[0]) + i: c for i, c in enumerate(a[1:])})
k = pd.read_csv(f"{D}/deck_key.csv"); k["read"] = k.card.map(R); assert k.read.notna().all() and len(R) == len(k)
print(pd.crosstab([k.group, k.cls], k["read"]))
r = k[k.group == "rio"]; s = r["read"] == "S"; t = r.cls == "ROLLED"
print("gate: sens", (s & t).sum(), t.sum(), "spec", (~s & ~t).sum(), (~t).sum(), "balanced acc", round(((s & t).sum() / t.sum() + (~s & ~t).sum() / (~t).sum()) / 2, 3))
k["city"] = k.uid.str.split(":").str[0]
for g in ("ps", "ai"):
    q = k[k.group == g]; n = len(q); x = (q["read"] == "S").sum()
    print(g, "S", x, n, "CP95", round(beta.ppf(.025, x, n - x + 1), 3) if x else 0, round(beta.ppf(.975, x + 1, n - x), 3), q[q["read"] == "S"].city.value_counts().to_dict())
