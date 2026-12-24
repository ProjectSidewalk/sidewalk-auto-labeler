"""E2 step 1: freeze the static-suppression parameters on Juneau ONLY (grid + selection rule frozen in the
overnight results file before this ran), and report what the chosen setting costs on Jon's votes and the
RampNet recall285 marks.

Usage (worktree root):
  python scripts/overnight_20261208/e2_juneau.py --results <juneau_crosswalk/results.jsonl> \
      <juneau_expansion_crosswalk/results.jsonl> --votes runs/juneau_crosswalk/validation/validator_r3_all_labels_scored.csv \
      --verdicts <recall285_verdicts.json> --preds <s4_juneau_preds.jsonl> --mly <juneau_probe.json> --out <dir>
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import static_breaker as sb  # noqa: E402
import juneau_scoring as js  # noqa: E402

R_GRID = (0.010, 0.015, 0.020)
S_GRID = (0.10, 0.15, 0.20, 0.30)
Q_GRID = tuple(round(0.15 + 0.05 * i, 2) for i in range(10))
ROOF = ("capture-car roof", "other car roof")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--votes", required=True)
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--mly", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    panos = sb.load_runs(a.results)
    votes = js.load_votes(a.votes)
    marks = js.load_marks(a.verdicts, a.preds)
    mly = {r["label_uid"]: r for r in json.load(open(a.mly))}
    in_run = sum(1 for p in marks if p in panos)
    print(f"panos {len(panos)}; votes rows {len(votes)}; recall panos {len(marks)} ({in_run} in the run)")

    # baseline recall (threshold 0.23, exact matcher)
    base_dets = {p: [(x, y) for x, y, c in e["preds"] if c >= 0.23] for p, e in marks.items()}
    h0, n0 = js.recall(marks, base_dets)
    print(f"baseline s4 recall on sure marks within 25 m: {h0}/{n0}")

    grid = []
    for r in R_GRID:
        extra = [(f"{p}|{j}", p, x, y) for p, e in marks.items() for j, (x, y, c) in enumerate(e["preds"]) if c >= 0.23]
        labels, frames, ext = sb.score_labels(panos, r, extra)
        if len(labels) != len(votes):
            print(f"WARNING sendable {len(labels)} != voted-file labels {len(votes)}")
        # join labels to votes by pano + nearest pixel
        by_pano = collections.defaultdict(list)
        for L in labels:
            by_pano[L["pano"]].append(L)
        lab_of = {}
        for v in votes:
            cands = by_pano.get(v["pano_id"], [])
            best = min(cands, key=lambda L: js.wrap_dist(L["x"], L["y"], v["x"], v["y"]), default=None)
            if best is None or js.wrap_dist(best["x"], best["y"], v["x"], v["y"]) > 0.002:
                raise SystemExit(f"no sendable label matches {v['label_uid']}")
            lab_of[v["label_uid"]] = best
        for S in S_GRID:
            st = {u: sb.is_static(L, S) for u, L in lab_of.items()}
            agree_sup = sum(st[v["label_uid"]] for v in votes if v["validation_result"] == "Agree")
            roof = [v for v in votes if v["fp_class"] in ROOF]
            roof_caught = sum(st[v["label_uid"]] for v in roof)
            dis_caught = sum(st[v["label_uid"]] for v in votes if v["validation_result"] == "Disagree")
            # marks lost: recompute matching without static preds
            dets = {}
            unk = 0
            for p, e in marks.items():
                keep = []
                for j, (x, y, c) in enumerate(e["preds"]):
                    if c < 0.23:
                        continue
                    s_ = ext.get(f"{p}|{j}")
                    if s_ is None:
                        unk += 1
                        keep.append((x, y))
                    elif not (s_[0] >= sb.MIN_H and s_[2] >= S):
                        keep.append((x, y))
                dets[p] = keep
            h1, _ = js.recall(marks, dets)
            grid.append({"r": r, "S": S, "static_labels": sum(1 for L in labels if sb.is_static(L, S)),
                         "agree_suppressed": agree_sup, "roof_caught": roof_caught, "roof": len(roof),
                         "disagree_caught": dis_caught, "marks_hit_after": h1, "marks_lost": h0 - h1,
                         "preds_not_in_run": unk})
            print(json.dumps(grid[-1]))
    ok = [g for g in grid if g["agree_suppressed"] <= 4 and g["marks_lost"] <= 1]
    ok.sort(key=lambda g: (-g["roof_caught"], -g["S"], g["r"]))
    chosen = ok[0] if ok else None
    print("CHOSEN", chosen)
    res = {"baseline_recall": [h0, n0], "grid": grid, "chosen": chosen}
    if chosen:
        r, S = chosen["r"], chosen["S"]
        labels, frames, _ = sb.score_labels(panos, r)
        brk = sb.breaker(labels, frames, 1.0)
        rig_of_seq = {p["seq"]: p["rig"] for p in panos.values()}
        trimble = [v[0] for s, v in brk.items() if rig_of_seq[s].startswith("Trimble")]
        Q = next((q for q in Q_GRID if all(m <= q for m in trimble)), None)
        res["Q"] = Q
        res["juneau_seq_max_share"] = sorted(([round(v[0], 3), v[1], rig_of_seq[s]] for s, v in brk.items()),
                                             reverse=True)[:15]
        res["juneau_by_rig"] = sb.summarize(panos, labels, frames, S, Q if Q is not None else 1.0)
        # voted labels by class: static, tripped
        brkQ = sb.breaker(labels, frames, Q if Q is not None else 1.0)
        tripped = {s for s, v in brkQ.items() if v[2]}
        by_pano = collections.defaultdict(list)
        for L in labels:
            by_pano[L["pano"]].append(L)
        cls = collections.defaultdict(lambda: [0, 0, 0, 0])   # n, static, tripped, mly-corroborated & static
        keep_static, keep_variant = {}, {}
        for v in votes:
            L = min(by_pano[v["pano_id"]], key=lambda L: js.wrap_dist(L["x"], L["y"], v["x"], v["y"]))
            st = sb.is_static(L, S)
            tr = L["seq"] in tripped
            m = mly.get(v["label_uid"])
            corr = bool(m and m.get("xw_dist") is not None and m["xw_dist"] <= 0.02)
            key = v["fp_class"] or ("Agree" if v["validation_result"] == "Agree" else v["validation_result"] or "unvoted")
            if v["validation_result"] or v["random_sample"]:
                c = cls[key]; c[0] += 1; c[1] += st; c[2] += tr; c[3] += st and corr
            keep_static[v["label_uid"]] = not st
            keep_variant[v["label_uid"]] = not st  # variant needs corroboration for every label; see below
        res["by_class"] = {k: dict(zip(("n", "static", "in_tripped_seq", "static_but_mly_corroborated"), v))
                           for k, v in sorted(cls.items(), key=lambda kv: -kv[1][0])}
        res["weighted_static_rule"] = js.weighted(votes, keep_static)
        res["vote_counts_static_rule"] = js.vote_counts(votes, keep_static)
        res["weighted_as_sent"] = js.weighted(votes, {v["label_uid"]: True for v in votes})
        json.dump([{"label_uid": v["label_uid"], "static": not keep_static[v["label_uid"]]} for v in votes],
                  open(os.path.join(a.out, "juneau_static_flags.json"), "w"))
    json.dump(res, open(os.path.join(a.out, "e2_juneau.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
