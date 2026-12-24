"""E1 scoring: our Vistas segmenter gate vs the Mapillary-polygon gate on Jon's Juneau votes (rule frozen in the
overnight results file before the segmenter ran).

Usage: python e1_score.py <e1 out dir> <votes csv> <juneau_probe.json> <out.json>
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import juneau_scoring as js  # noqa: E402

GATE = 0.02


def main():
    e1_dir, votes_csv, mly_p, out_p = sys.argv[1:5]
    votes = js.load_votes(votes_csv)
    mly = {r["label_uid"]: r for r in json.load(open(mly_p))}
    pts, missing = {}, 0
    for fn in os.listdir(os.path.join(e1_dir, "panos")):
        rec = json.load(open(os.path.join(e1_dir, "panos", fn)))
        if rec.get("missing"):
            missing += 1
            continue
        for p in rec["points"]:
            pts[p["point_id"]] = p
    have = [v for v in votes if v["label_uid"] in pts]
    print(f"labels with an E1 result {len(have)} of {len(votes)}; missing panos {missing}")

    def e1d(u):
        p = pts.get(u)
        return None if p is None else p["xw_dist"]

    def mlyd(u):
        m = mly.get(u)
        return None if (m is None or m.get("err")) else m.get("xw_dist")

    def le(d, t):
        return d is not None and d <= t

    verdict = {v["label_uid"]: v["verdict"] for v in votes}
    rules = {
        "as_sent": lambda u: True,
        "mapillary<=0.02": lambda u: le(mlyd(u), GATE),
        "E1<=0.02 (frozen)": lambda u: le(e1d(u), GATE),
        "E1<=0.01": lambda u: le(e1d(u), 0.01),
        "E1<=0.05": lambda u: le(e1d(u), 0.05),
        "E1 and mapillary": lambda u: le(e1d(u), GATE) and le(mlyd(u), GATE),
        "E1 or mapillary": lambda u: le(e1d(u), GATE) or le(mlyd(u), GATE),
        "validator not Disagree": lambda u: verdict[u] != "Disagree",
        "E1 and validator not Disagree": lambda u: le(e1d(u), GATE) and verdict[u] != "Disagree",
    }
    res = {"missing_panos": missing, "labels_with_e1": len(have), "rules": {}}
    voted = [v for v in votes if v["validation_result"] in ("Agree", "Disagree")]
    for name, f in rules.items():
        keep = {v["label_uid"]: bool(f(v["label_uid"])) for v in votes}
        # the Mapillary distance exists only for voted labels; exact kept counts only for rules that do not use it
        res["rules"][name] = {"weighted": js.weighted(votes, keep), "votes": js.vote_counts(votes, keep)}
        if "mapillary" in name:
            res["rules"][name]["weighted"]["labels_kept"] = None
    # by class and rig on voted labels
    cls = collections.defaultdict(lambda: [0, 0, 0])
    for v in voted:
        k = v["fp_class"] or v["validation_result"]
        c = cls[k]
        c[0] += 1
        c[1] += le(e1d(v["label_uid"]), GATE)
        c[2] += le(mlyd(v["label_uid"]), GATE)
    res["by_class_n_e1kept_mlykept"] = dict(sorted(cls.items(), key=lambda kv: -kv[1][0]))
    rig = collections.defaultdict(lambda: [0, 0, 0, 0])
    for v in voted:
        a = v["validation_result"] == "Agree"
        r = rig[(v["camera_model"], "Agree" if a else "Disagree")]
        r[0] += 1
        r[1] += le(e1d(v["label_uid"]), GATE)
        r[2] += le(mlyd(v["label_uid"]), GATE)
    res["by_rig_vote_n_e1kept_mlykept"] = {f"{k[0]} | {k[1]}": v[:3] for k, v in rig.items()}
    # agreement between the gates on the voted labels
    tab = collections.Counter()
    for v in voted:
        tab[(le(e1d(v["label_uid"]), GATE), le(mlyd(v["label_uid"]), GATE))] += 1
    n = sum(tab.values())
    po = (tab[(True, True)] + tab[(False, False)]) / n
    pe1 = (tab[(True, True)] + tab[(True, False)]) / n
    pm = (tab[(True, True)] + tab[(False, True)]) / n
    pe = pe1 * pm + (1 - pe1) * (1 - pm)
    res["agreement_voted"] = {"both_keep": tab[(True, True)], "E1_only": tab[(True, False)],
                              "mly_only": tab[(False, True)], "neither": tab[(False, False)], "n": n,
                              "observed": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3)}
    disag = [{"label_uid": v["label_uid"], "vote": v["validation_result"], "fp_class": v["fp_class"],
              "e1": e1d(v["label_uid"]), "mly": mlyd(v["label_uid"]), "conf": v["conf"], "y": round(v["y"], 3),
              "model": v["camera_model"]}
             for v in voted if le(e1d(v["label_uid"]), GATE) != le(mlyd(v["label_uid"]), GATE)]
    res["disagreements"] = disag
    # all 3,579: exact E1 keep count
    res["all_labels_e1_kept"] = sum(1 for v in votes if le(e1d(v["label_uid"]), GATE))
    json.dump(res, open(out_p, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))


if __name__ == "__main__":
    main()
