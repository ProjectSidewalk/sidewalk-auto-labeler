"""Day 2 (2026-12-08), task 1: freeze the E1 gate's verdict on every card of the two pending rating pages BEFORE
any rating exists, so the gate can later be scored prospectively.

Rule (frozen 2026-12-08 ~05:35Z for Juneau, applied unchanged): Vistas Mask2Former classes 8 + 23 from six 90-deg
views pitched -30 deg, projected to a 2048x1024 pano mask; keep a card iff a crosswalk pixel lies within 0.02 in
normalized (x/W, y/H), x wrapped at the seam. A card whose pano could not be fetched gets keep = null.

Reads only each page's sample.json (card ids and coordinates) and the E1 per-pano JSONs; never the crops, never
any rating. Writes one JSON and prints its sha256.

Usage: python day2_freeze.py --e1 <e1_rating dir> --page <sample.json> [--page ...] --gate-script
           <vistas_pano_gate.py> [--job <slurm id>] --out <frozen.json>
"""
import argparse
import hashlib
import json
import os

KEEP_D = 0.02


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--page", action="append", required=True)
    ap.add_argument("--job", default="")
    ap.add_argument("--gate-script", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.e1, "meta.json")))
    out = {"rule": {"segmenter": meta["checkpoint"], "revision": meta["revision"], "views": meta["views"],
                    "source_w": meta["source_w"], "grid": meta["grid"], "classes": meta["xw_ids"],
                    "keep_if_dist_le": KEEP_D, "x_wrapped": True,
                    "frozen": "2026-12-08 ~05:35Z on Juneau (overnight E1); applied unchanged"},
           "gate_script_sha256": sha(a.gate_script), "job": a.job, "pages": {}, "cards": []}
    for page in a.page:
        d = json.load(open(page, encoding="utf-8"))
        name = os.path.basename(os.path.dirname(os.path.abspath(page)))
        n = keep = drop = none = 0
        for c in d["cards"]:
            p = os.path.join(a.e1, "panos", c["pano_id"] + ".json")
            rec = json.load(open(p)) if os.path.exists(p) else {"missing": True}
            pt = next((q for q in rec.get("points", []) if q["point_id"] == c["card_id"]), None)
            if rec.get("missing") or pt is None:
                k, dist = None, None
            else:
                dist = pt["xw_dist"]
                k = dist is not None and dist <= KEEP_D
            n += 1
            keep += k is True
            drop += k is False
            none += k is None
            out["cards"].append({"page": name, "card_id": c["card_id"], "pano_id": c["pano_id"], "x": c["x"],
                                 "y": c["y"], "e1_dist": dist, "e1_keep": k,
                                 "fetch": rec.get("fetch"), "missing_pixels": bool(rec.get("missing"))})
        out["pages"][name] = {"sample_json_sha256": sha(page), "cards": n, "keep": keep, "drop": drop,
                              "no_pixels": none}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["pages"], indent=1))
    print("sha256", sha(a.out))


if __name__ == "__main__":
    main()
