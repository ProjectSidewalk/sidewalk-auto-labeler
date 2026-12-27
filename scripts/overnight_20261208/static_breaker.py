"""E2 (overnight 2026-12-08): vehicle-frame static suppression + per-sequence quarantine breaker.

A capture vehicle's own parts (roof, hood, mount, glare) sit at a fixed (x, y) of a Mapillary equirect, because
the image is in the camera's frame and the camera is bolted to the vehicle. Real crosswalks move across the
frame as the vehicle drives. So, per sequence:

1. thin the sequence to frames >= THIN_M apart (by capture time, haversine on the pano positions);
2. for every sendable label (conf >= 0.23, 49-deg rig mask, 5.625-deg range gate: what send_to_ps sends),
   count the OTHER thinned frames with any stored detection within radius r of the label's (x, y)
   (x wrapped, Euclidean in (x/W, y/H));
3. static iff that count h >= MIN_H and h / (number of other thinned frames) >= S;
4. breaker: a sequence with >= MIN_FRAMES thinned frames trips when its largest label share exceeds Q.

Library + CLI. The CLI prints per-rig counts for one or more runs with frozen parameters:

  python static_breaker.py --r 0.015 --S 0.2 --Q 0.3 --out out.json <results.jsonl[.gz]>...

Rule and parameters are frozen in the overnight results file (xwalk_plan/OVERNIGHT_RESULTS_2026-12-08.md).
"""
import argparse
import collections
import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from detectors import on_camera_rig, beyond_range_gate  # noqa: E402
from detectors.registry import detections_of_type  # noqa: E402

THRESH, GATE_DEG = 0.23, 5.625
THIN_M, MIN_H, MIN_FRAMES = 20.0, 3, 10


def haversine_m(lat1, lng1, lat2, lng2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(a))


def sendable(x, y, c):
    return c >= THRESH and not on_camera_rig(y) and not beyond_range_gate(y, GATE_DEG)


def load_runs(paths):
    """pano_id -> dict(seq, t, lat, lng, rig, dets=[(x, y, c)]). Later files win on a duplicate pano id."""
    panos = {}
    for p in paths:
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pa = r["pano"]
                sm = pa.get("source_metadata") or {}
                creator = (sm.get("creator") or {}).get("username") or pa.get("copyright")
                dets = [(d["x_normalized"], d["y_normalized"], d["confidence"])
                        for d in detections_of_type(r, "Crosswalk")]
                panos[pa["panorama_id"]] = {
                    "seq": pa.get("sequence_id") or sm.get("sequence") or "?",
                    "t": sm.get("captured_at") or 0, "lat": pa["lat"], "lng": pa["lng"],
                    "rig": f"{pa.get('camera_model')} | {creator}", "dets": dets}
    return panos


def thin(panos):
    """sequence -> list of thinned frame pano ids (>= THIN_M apart, in capture order)."""
    by = collections.defaultdict(list)
    for pid, p in panos.items():
        by[p["seq"]].append(pid)
    out = {}
    for s, pids in by.items():
        pids.sort(key=lambda q: (panos[q]["t"], q))
        kept = []
        for q in pids:
            if not kept or haversine_m(panos[kept[-1]]["lat"], panos[kept[-1]]["lng"],
                                       panos[q]["lat"], panos[q]["lng"]) >= THIN_M:
                kept.append(q)
        out[s] = kept
    return out


def frame_arrays(panos, frames):
    """sequence -> (frame index array, x array, y array) of every stored detection on its thinned frames."""
    out = {}
    for s, fr in frames.items():
        fi, xs, ys = [], [], []
        for k, q in enumerate(fr):
            for x, y, _ in panos[q]["dets"]:
                fi.append(k); xs.append(x); ys.append(y)
        out[s] = (np.array(fi, int), np.array(xs), np.array(ys), {q: k for k, q in enumerate(fr)})
    return out


def label_share(arr, n_frames, pid, x, y, r):
    """(h, n_other, share) for a point (x, y) on pano pid against its sequence's thinned frames."""
    fi, xs, ys, index = arr
    own = index.get(pid)
    n_other = n_frames - (1 if own is not None else 0)
    if n_other <= 0 or len(fi) == 0:
        return 0, max(n_other, 0), 0.0
    dx = np.abs(xs - x); dx = np.minimum(dx, 1 - dx)
    near = np.sqrt(dx * dx + (ys - y) ** 2) <= r
    fr = set(fi[near].tolist())
    fr.discard(own)
    h = len(fr)
    return h, n_other, h / n_other


def score_labels(panos, r, extra_points=None):
    """Every sendable label -> (pano, x, y, conf, seq, rig, h, n_other, share). extra_points: optional list of
    (key, pano_id, x, y) scored against the same frames (e.g. benchmark preds on a pano of the run)."""
    frames = thin(panos)
    arrs = frame_arrays(panos, frames)
    out = []
    for pid, p in panos.items():
        for x, y, c in p["dets"]:
            if not sendable(x, y, c):
                continue
            h, n, sh = label_share(arrs[p["seq"]], len(frames[p["seq"]]), pid, x, y, r)
            out.append({"pano": pid, "x": x, "y": y, "conf": c, "seq": p["seq"], "rig": p["rig"],
                        "h": h, "n": n, "share": sh})
    extra = {}
    for key, pid, x, y in extra_points or []:
        if pid not in panos:
            extra[key] = None
            continue
        s = panos[pid]["seq"]
        extra[key] = label_share(arrs[s], len(frames[s]), pid, x, y, r)
    return out, frames, extra


def is_static(rec, S):
    return rec["h"] >= MIN_H and rec["share"] >= S


def breaker(labels, frames, Q):
    """sequence -> (max share, n frames, tripped) for sequences with >= MIN_FRAMES thinned frames."""
    mx = collections.defaultdict(float)
    for L in labels:
        mx[L["seq"]] = max(mx[L["seq"]], L["share"] if L["h"] >= MIN_H else 0.0)
    return {s: (mx[s], len(fr), mx[s] > Q) for s, fr in frames.items() if len(fr) >= MIN_FRAMES}


def summarize(panos, labels, frames, S, Q):
    brk = breaker(labels, frames, Q)
    tripped = {s for s, v in brk.items() if v[2]}
    pano_rig = collections.Counter(p["rig"] for p in panos.values())
    seq_rig = {}
    for p in panos.values():
        seq_rig[p["seq"]] = p["rig"]
    rows = {}
    for rig, n in pano_rig.most_common():
        L = [x for x in labels if x["rig"] == rig]
        st = [x for x in L if is_static(x, S)]
        q = [x for x in L if x["seq"] in tripped]
        either = [x for x in L if is_static(x, S) or x["seq"] in tripped]
        seqs = [s for s, rg in seq_rig.items() if rg == rig]
        rows[rig] = {"panos": n, "labels": len(L), "per100": round(100 * len(L) / n, 1),
                     "static": len(st), "static_share": round(len(st) / len(L), 3) if L else None,
                     "sequences": len(seqs), "seq_breaker_eligible": sum(1 for s in seqs if s in brk),
                     "seq_tripped": sum(1 for s in seqs if s in tripped),
                     "labels_in_tripped": len(q), "held_either": len(either),
                     "remaining": len(L) - len(either),
                     "remaining_per100": round(100 * (len(L) - len(either)) / n, 1)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--r", type=float, required=True)
    ap.add_argument("--S", type=float, required=True)
    ap.add_argument("--Q", type=float, required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    panos = load_runs(a.results)
    labels, frames, _ = score_labels(panos, a.r)
    rows = summarize(panos, labels, frames, a.S, a.Q)
    print(f"panos {len(panos)}, sendable labels {len(labels)}, sequences {len(frames)}")
    for rig, v in rows.items():
        print(f"  {rig:45s} {json.dumps(v)}")
    if a.out:
        json.dump({"params": {"r": a.r, "S": a.S, "Q": a.Q, "thin_m": THIN_M, "min_h": MIN_H,
                              "min_frames": MIN_FRAMES}, "by_rig": rows,
                   "labels": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in L.items()}
                              for L in labels]}, open(a.out, "w"))


if __name__ == "__main__":
    main()
