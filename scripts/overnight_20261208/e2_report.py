"""E2 step 2: report the frozen static/breaker rule (r 0.010, S 0.10, Q 0.30, chosen by e2_juneau.py) on all four
cities, and the Juneau vote/weighted numbers for the rule and its corroboration variant.

Usage: python e2_report.py <out_dir with e2_<city>.json + e2_juneau_labels.json> <votes csv> <juneau_probe.json>
       [<e1 out dir with panos/*.json>]
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import juneau_scoring as js  # noqa: E402

S, Q, MIN_H, MIN_FRAMES = 0.10, 0.30, 3, 10


def load(p):
    d = json.load(open(p))
    return d["labels"], d["by_rig"]


def breaker_stats(labels):
    mx, n = collections.defaultdict(float), {}
    for L in labels:
        if L["h"] >= MIN_H:
            mx[L["seq"]] = max(mx[L["seq"]], L["share"])
        n.setdefault(L["seq"], L["rig"])
    return mx, n


def main():
    out, votes_csv, mly_p = sys.argv[1:4]
    e1_dir = sys.argv[4] if len(sys.argv) > 4 else None
    rep = {}
    for city in ("juneau_labels", "rio_linda", "richmond", "evansdale"):
        labels, by_rig = load(os.path.join(out, f"e2_{city}.json"))
        mx, rig = breaker_stats(labels)
        per_rig = collections.defaultdict(list)
        for s, v in mx.items():
            per_rig[rig[s]].append(round(v, 2))
        rep[city] = {"by_rig": by_rig, "seq_max_share_by_rig": {k: sorted(v, reverse=True)[:12] for k, v in per_rig.items()}}
    # Juneau votes
    votes = js.load_votes(votes_csv)
    labels, _ = load(os.path.join(out, "e2_juneau_labels.json"))
    by_pano = collections.defaultdict(list)
    for L in labels:
        by_pano[L["pano"]].append(L)
    mx, _ = breaker_stats(labels)
    # sequences with >= MIN_FRAMES thinned frames: n_other + (own in T) >= MIN_FRAMES; approximate with max n + 1
    nfr = collections.defaultdict(int)
    for L in labels:
        nfr[L["seq"]] = max(nfr[L["seq"]], L["n"])
    tripped = {s for s, v in mx.items() if v > Q and nfr[s] + 1 >= MIN_FRAMES}
    mly = {r["label_uid"]: r for r in json.load(open(mly_p))}
    e1 = {}
    if e1_dir:
        for fn in os.listdir(os.path.join(e1_dir, "panos")):
            rec = json.load(open(os.path.join(e1_dir, "panos", fn)))
            for pt in rec.get("points", []):
                e1[pt["point_id"]] = pt
    rules = {}
    for v in votes:
        L = min(by_pano[v["pano_id"]], key=lambda L: js.wrap_dist(L["x"], L["y"], v["x"], v["y"]))
        st = L["h"] >= MIN_H and L["share"] >= S
        tr = L["seq"] in tripped
        m = mly.get(v["label_uid"])
        cm = bool(m and m.get("xw_dist") is not None and m["xw_dist"] <= 0.02)
        p1 = e1.get(v["label_uid"])
        ce = bool(p1 and p1.get("xw_dist") is not None and p1["xw_dist"] <= 0.02)
        u = v["label_uid"]
        rules.setdefault("static", {})[u] = not st
        rules.setdefault("static_or_tripped", {})[u] = not (st or tr)
        rules.setdefault("static_uncorroborated_mly", {})[u] = not (st and not cm)
        rules.setdefault("static_or_tripped_uncorroborated_mly", {})[u] = not ((st or tr) and not cm)
        if e1:
            rules.setdefault("static_uncorroborated_e1", {})[u] = not (st and not ce)
            rules.setdefault("static_or_tripped_uncorroborated_e1", {})[u] = not ((st or tr) and not ce)
    rep["juneau_votes"] = {k: {"weighted": js.weighted(votes, keep), "votes": js.vote_counts(votes, keep)}
                           for k, keep in rules.items()}
    # the Mapillary distance exists only for voted labels, so a city-wide kept count is unknown (as in e1_score.py)
    for k in rules:
        if k.endswith("_mly"):
            rep["juneau_votes"][k]["weighted"]["labels_kept"] = None
    rep["juneau_tripped_sequences"] = sorted(tripped)
    json.dump(rep, open(os.path.join(out, "e2_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
