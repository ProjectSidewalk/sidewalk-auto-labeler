"""Primary scoring of the GSV Crosswalk E1 test (PREREGISTRATION.md section 6).

Joins each rating page's export to the frozen E1 verdicts (``e1_freeze_gsv_2026-12-08.json``) on
(pano_id, x, y), then reports, per city and pooled: precision as sent, E1 precision (yes among E1-kept),
and the share of real crosswalks E1 keeps, each with a Wilson 95% interval. Unsure ratings are reported
and left out of every precision. One sensitivity line that was not pre-registered,
``precision_e1_unsure_as_no``, counts every unsure E1-kept card as not-crosswalk (the worst case).

Usage::

    python scripts/crosswalk_gsv_test_20261208/score.py \\
        --freeze docs/crosswalk_gsv_test_20261208/e1_freeze_gsv_2026-12-08.json \\
        --ratings teaneck=docs/crosswalk_gsv_test_20261208/ratings_teaneck.csv \\
        --ratings st-louis=docs/crosswalk_gsv_test_20261208/ratings_st-louis.csv \\
        --out docs/crosswalk_gsv_test_20261208/score.json
"""
import argparse
import csv
import json
import math
from collections import Counter

TOL = 1e-3  # the page export rounds x and y to 4 decimals
VERDICTS = {"crosswalk", "not_crosswalk", "unsure"}  # the rating page's three keys; anything else refuses


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials: (p, lo, hi), or Nones when n == 0."""
    if n == 0:
        return None, None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(p, 4), round(c - h, 4), round(c + h, 4)


def join(ratings_csv, cards):
    """One row per rated card: the freeze card id, its E1 verdict and the rating."""
    out = []
    for r in csv.DictReader(open(ratings_csv, encoding="utf-8")):
        hits = [c for c in cards if c["pano_id"] == r["pano_id"]
                and abs(c["x"] - float(r["x"])) < TOL and abs(c["y"] - float(r["y"])) < TOL]
        assert len(hits) == 1, (r["card_id"], len(hits))
        c = hits[0]
        assert not c["reserve"], c["card_id"]
        out.append({"card_id": c["card_id"], "verdict": r["verdict"], "note": r["note"], "conf": float(r["conf"]),
                    "e1_keep": c["e1_keep"], "e1_dist": c["e1_dist"]})
    bad = {o["verdict"] for o in out} - VERDICTS
    assert not bad, f"unexpected verdicts {bad}"
    ids = [o["card_id"] for o in out]
    assert len(ids) == 80 and len(set(ids)) == 80, "expected the 80 sample cards, each once"
    assert all(o["e1_keep"] is not None for o in out), "a card without pixels needs the reserve rule"
    return out


def metrics(rows):
    yes = [o for o in rows if o["verdict"] == "crosswalk"]
    no = [o for o in rows if o["verdict"] == "not_crosswalk"]
    kept = [o for o in rows if o["e1_keep"]]
    ky = sum(o["verdict"] == "crosswalk" for o in kept)
    kn = sum(o["verdict"] == "not_crosswalk" for o in kept)
    kn_worst = sum(o["verdict"] != "crosswalk" for o in kept)  # sensitivity: an unsure card counts as not-crosswalk
    return {
        "cards": len(rows), "verdicts": dict(Counter(o["verdict"] for o in rows)),
        "precision_as_sent": {"k": len(yes), "n": len(yes) + len(no), "wilson": wilson(len(yes), len(yes) + len(no))},
        "precision_e1": {"k": ky, "n": ky + kn, "kept_cards": len(kept), "wilson": wilson(ky, ky + kn)},
        "real_kept": {"k": sum(o["e1_keep"] for o in yes), "n": len(yes),
                      "wilson": wilson(sum(o["e1_keep"] for o in yes), len(yes))},
        "false_positives_removed": {"k": sum(not o["e1_keep"] for o in no), "n": len(no)},
        "unsure": [{k: o[k] for k in ("card_id", "e1_keep", "note")} for o in rows if o["verdict"] == "unsure"],
        "real_dropped": [{k: o[k] for k in ("card_id", "conf", "e1_dist", "note")}
                         for o in yes if not o["e1_keep"]],
        "false_positives_kept": [{k: o[k] for k in ("card_id", "conf", "e1_dist", "note")}
                                 for o in no if o["e1_keep"]],
        # Not pre-registered (added after review 1): the worst case for the unsure cards. The primary
        # precision_e1 above leaves them out, as section 6 says.
        "precision_e1_unsure_as_no": {"k": ky, "n": ky + kn_worst, "wilson": wilson(ky, ky + kn_worst)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--ratings", action="append", required=True, help="city=ratings export csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen = json.load(open(a.freeze, encoding="utf-8"))["cards"]
    res, pooled = {"freeze": a.freeze, "cities": {}}, []
    for spec in a.ratings:
        city, path = spec.split("=", 1)
        rows = join(path, [c for c in frozen if c["page"] == city])
        res["cities"][city] = {"ratings": path, **metrics(rows), "cards_detail": rows}
        pooled += rows
    res["pooled"] = metrics(pooled)
    for name, m in [*((c, v) for c, v in res["cities"].items()), ("pooled", res["pooled"])]:
        s, e, r = m["precision_as_sent"], m["precision_e1"], m["real_kept"]
        print(f"{name:<9} as sent {s['k']}/{s['n']} {s['wilson']}  E1 {e['k']}/{e['n']} {e['wilson']}  "
              f"real kept {r['k']}/{r['n']} {r['wilson']}  unsure {len(m['unsure'])}")
        w = m["precision_e1_unsure_as_no"]
        print(f"{'':<9} sensitivity, unsure counted as not-crosswalk: E1 {w['k']}/{w['n']} {w['wilson']}")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
