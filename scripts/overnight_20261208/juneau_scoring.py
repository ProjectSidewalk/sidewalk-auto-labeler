"""Shared Juneau scoring for the overnight 2026-12-08 crosswalk experiments.

- Jon's votes on the 3,579 s4 Crosswalk labels sent to juneau-test (labeler PR 190 branch,
  `runs/juneau_crosswalk/validation/validator_r3_all_labels_scored.csv`).
- Unbiased precision of a keep-rule, weighted to all 3,579 through the seeded stratified random sample
  (`random_sample_2026-11-17.json`: 2,717 OSM-keep, 862 OSM-drop; 49 + 30 voted Agree/Disagree), with a
  stratified bootstrap CI. "Real kept" = weighted share of Agree labels the rule keeps.
- RampNet recall285 marks (Juneau, sure, within 25 m) matched exactly as RampNet
  `scripts/analysis/stage1_crosswalk_sdot_274/recall_check.py` does: wrap distance (x wrapped, y unscaled),
  greedy nearest-first one to one, radius 0.05.
"""
import csv
import json
import math
import random

POP = {"kept": 2717, "dropped": 862}
Y_25M = 0.532
RADIUS = 0.05


def load_votes(scored_csv):
    rows = list(csv.DictReader(open(scored_csv, encoding="utf-8")))
    for r in rows:
        r["x"] = float(r["pano_x"]) / float(r["width"])
        r["y"] = float(r["pano_y"]) / float(r["height"])
        r["conf"] = float(r["confidence"])
    return rows


def weighted(rows, keep, boot=2000, seed=20261208):
    """keep: label_uid -> bool. Returns dict(precision, ci, real_kept, ci_real, n_sample)."""
    samp = {s: [r for r in rows if r["random_sample"] == s and r["validation_result"] in ("Agree", "Disagree")]
            for s in POP}

    def est(draw):
        num = den = agr = agr_k = 0.0
        for s, rs in draw.items():
            if not rs:
                continue
            w = POP[s] / len(rs)
            for r in rs:
                k = keep[r["label_uid"]]
                a = r["validation_result"] == "Agree"
                den += w * k
                num += w * (k and a)
                agr += w * a
                agr_k += w * (k and a)
        return (num / den if den else float("nan")), (agr_k / agr if agr else float("nan"))

    p, rk = est(samp)
    rng = random.Random(seed)
    ps, rks = [], []
    for _ in range(boot):
        d = {s: [rng.choice(rs) for _ in rs] for s, rs in samp.items()}
        a, b = est(d)
        ps.append(a); rks.append(b)
    ps = sorted(x for x in ps if not math.isnan(x)); rks = sorted(x for x in rks if not math.isnan(x))

    def ci(v):
        return [round(v[int(0.025 * (len(v) - 1))], 3), round(v[int(0.975 * (len(v) - 1))], 3)] if v else None
    kept_n = sum(1 for r in rows if keep[r["label_uid"]])
    return {"precision": round(p, 3), "ci": ci(ps), "real_kept": round(rk, 3), "ci_real": ci(rks),
            "labels_kept": kept_n, "n_sample": sum(len(v) for v in samp.values())}


def vote_counts(rows, keep):
    a = [r for r in rows if r["validation_result"] == "Agree"]
    d = [r for r in rows if r["validation_result"] == "Disagree"]
    return {"agree_kept": sum(keep[r["label_uid"]] for r in a), "agree": len(a),
            "disagree_kept": sum(keep[r["label_uid"]] for r in d), "disagree": len(d)}


def wrap_dist(x1, y1, x2, y2):
    dx = abs(x1 - x2)
    return math.hypot(min(dx, 1.0 - dx), y1 - y2)


def match_one_to_one(marks, dets, radius=RADIUS):
    pairs = sorted((wrap_dist(mx, my, dx, dy), i, j) for i, (mx, my) in enumerate(marks)
                   for j, (dx, dy) in enumerate(dets))
    hit, used, pair = set(), set(), {}
    for d, i, j in pairs:
        if d > radius:
            break
        if i not in hit and j not in used:
            hit.add(i); used.add(j); pair[i] = j
    return hit, pair


def load_marks(verdicts_json, preds_jsonl, group="juneau-ak"):
    """pano -> dict(marks=[(x, y, idx)], near=[bool], preds=[(x, y, c)]) for panos with confirmed marks or none."""
    V = json.load(open(verdicts_json, encoding="utf-8"))["panos"]
    P = {}
    for line in open(preds_jsonl, encoding="utf-8"):
        r = json.loads(line)
        P[r["pano_id"]] = [tuple(p) for p in r["preds"]]
    out = {}
    for pid, v in V.items():
        if v.get("group") != group:
            continue
        ms = v.get("missed", [])
        if not ms and not v.get("no_missed"):
            continue
        sure = [(m["x"], m["y"], i) for i, m in enumerate(ms) if not m.get("unsure")]
        out[pid] = {"marks": sure, "empty": not ms, "preds": P.get(pid, [])}
    return out


def recall(marks_by_pano, dets_by_pano):
    """dets_by_pano: pano -> list of (x, y). Returns (hits, n) over sure marks within 25 m."""
    hits = n = 0
    for pid, e in marks_by_pano.items():
        sure = [(x, y) for x, y, _ in e["marks"]]
        h, _ = match_one_to_one(sure, dets_by_pano.get(pid, []))
        for i, (x, y) in enumerate(sure):
            if y >= Y_25M:
                n += 1
                hits += i in h
    return hits, n
