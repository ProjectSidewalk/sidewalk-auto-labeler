"""E5 (overnight 2026-12-08): counts and aggregates for the unseen-rig vault cities. Nobody looks at crops and
nothing is tuned here: the E2 rule runs with its Juneau-frozen parameters, and the outputs are per-rig numbers.

Per city and per rig (camera_model | creator): panos, capture years, Crosswalk labels as sent (conf >= 0.23,
49-deg rig mask, 5.625-deg range gate) per 100 panos, share of panos with at least one, confidence quartiles,
the E2 static/breaker counts (r 0.010, S 0.10, Q 0.30, 20 m thinning) and, when a CurbRamp run is given, CurbRamp
labels as sent (>= 0.30, rig mask) per 100 panos.

Usage: python e5_aggregate.py --xwalk <city>_crosswalk.results.jsonl.gz [--ramp <city>_curbramp...gz]
           --out <e5_city.json> [--labels-out <static_breaker-style labels json for e2_corroboration_sample>]
"""
import argparse
import collections
import gzip
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import static_breaker as sb  # noqa: E402
from detectors import OPERATIONAL_CONFIDENCE, on_camera_rig  # noqa: E402
from detectors.registry import detections_of_type  # noqa: E402

R, S, Q = 0.010, 0.10, 0.30   # frozen on Juneau (E2)


def read(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def rig_of(r):
    pa = r["pano"]
    sm = pa.get("source_metadata") or {}
    creator = (sm.get("creator") or {}).get("username") or pa.get("copyright")
    return f"{pa.get('camera_model')} | {creator}"


def year_of(r):
    d = r["pano"].get("capture_date") or r["pano"].get("captured_at") or ""
    return str(d)[:4] if d else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xwalk", required=True)
    ap.add_argument("--ramp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels-out")
    a = ap.parse_args()

    years = collections.defaultdict(collections.Counter)
    for r in read(a.xwalk):
        years[rig_of(r)][year_of(r)] += 1
    panos = sb.load_runs([a.xwalk])
    labels, frames, _ = sb.score_labels(panos, R)
    rows = sb.summarize(panos, labels, frames, S, Q)
    for rig, v in rows.items():
        L = [x for x in labels if x["rig"] == rig]
        v["years"] = dict(years[rig].most_common())
        v["panos_with_label_share"] = round(len({x["pano"] for x in L}) / v["panos"], 3)
        cs = sorted(x["conf"] for x in L)
        v["conf_quartiles"] = [round(q, 3) for q in statistics.quantiles(cs, n=4)] if len(cs) >= 4 else None
    out = {"city_run": os.path.basename(a.xwalk), "params": {"r": R, "S": S, "Q": Q},
           "panos": len(panos), "labels": len(labels),
           "per100": round(100 * len(labels) / max(len(panos), 1), 1),
           "static": sum(1 for x in labels if sb.is_static(x, S)), "by_rig": rows}
    if a.ramp:
        per = collections.defaultdict(lambda: [0, 0, 0])   # panos, labels as sent, rig-masked >= 0.30
        for r in read(a.ramp):
            p = per[rig_of(r)]
            p[0] += 1
            for d in detections_of_type(r, "CurbRamp"):
                if d["confidence"] >= OPERATIONAL_CONFIDENCE:
                    if on_camera_rig(d["y_normalized"]):
                        p[2] += 1
                    else:
                        p[1] += 1
        out["curbramp"] = {rig: {"panos": n, "labels": k, "per100": round(100 * k / n, 1), "rig_masked": m}
                           for rig, (n, k, m) in per.items()}
        tot = [sum(v[i] for v in per.values()) for i in range(3)]
        out["curbramp_total"] = {"panos": tot[0], "labels": tot[1], "per100": round(100 * tot[1] / max(tot[0], 1), 1),
                                 "rig_masked": tot[2]}
    json.dump(out, open(a.out, "w"), indent=1)
    if a.labels_out:
        json.dump({"params": {"r": R, "S": S, "Q": Q}, "labels": labels}, open(a.labels_out, "w"))
    print(json.dumps({k: v for k, v in out.items() if k != "by_rig"}, indent=1))
    for rig, v in rows.items():
        print(rig, json.dumps(v))


if __name__ == "__main__":
    main()
