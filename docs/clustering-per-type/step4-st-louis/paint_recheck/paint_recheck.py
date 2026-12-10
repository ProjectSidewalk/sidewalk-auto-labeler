"""Apply the paint re-check bar (PLAN_v3 section 4, heldout/FROZEN.md 'Pass bars') to FROZEN's St. Louis labels.

Inputs: ../heldout/st-louis-mo/frozen_reaimed/{anchored.csv, crosswalk_gate.json}, the gate built on klone over
results.jsonl beside them (write_frozen_reaimed.py; klone job gate_frozen_stlouis).

Bar, as fixed before any paint run: PASS iff
  keep   >= 0.90 of the re-aimed labels pass the gate, AND, re-scored on the kept labels only (6/4 primary):
  lost   rises by at most 1 crosswalk, AND
  split  rises by at most 2 crosswalks, AND
  at most 3% of objects lose every label (listed with their sending-pano counts).
10/8 is reported, not gated.

    python paint_recheck.py     # -> ../heldout/st-louis-mo/frozen_reaimed/paint_recheck.json
"""
import json, os
import numpy as np, pandas as pd
import pipe as P, rva_common as R
c = P.c
H = os.path.abspath(os.path.join(P.HERE, '..', 'heldout', 'st-louis-mo'))
D = os.path.join(H, 'frozen_reaimed')
P.CITIES['stlouis'] = dict(results=os.path.join(H, 'results.jsonl'), gate=os.path.join(H, 'crosswalk_gate.json'), pull=H, osm='pull')
ctx = P.City('stlouis')
G = ctx.G
S = pd.read_csv(os.path.join(D, 'anchored.csv'), dtype={'pano_id': str})
S = S.drop(columns=[k for k in ('keep', 'sd') if k in S])   # the source detection's own gate columns, as paint_fallback.py drops
g = json.load(open(os.path.join(D, 'crosswalk_gate.json'), encoding='utf-8'))
assert g['rule'] == 'crosswalk_gate_v1' and not g['no_pixels'], (g['rule'], g['no_pixels'])
import hashlib
assert g['results_sha256'] == hashlib.sha256(open(os.path.join(D, 'results.jsonl'), 'rb').read()).hexdigest(), 'gate built on another file'
K = pd.DataFrame([(pid, d[0], d[4]) for pid, p in g['panos'].items() for d in p['dets']], columns=['pano_id', 'i', 'keep'])
S['i'] = S.groupby('pano_id').cumcount()
S = S.merge(K, on=['pano_id', 'i'], how='left', validate='one_to_one')
assert S.keep.notna().all(), 'a re-aimed label has no gate verdict'
S['keep'] = S.keep.astype(bool)

def measure(sent, U, m, tag):
    c.MATCH_M = m
    seen = set(x for x in c.match_labels(G[['ps_lat', 'ps_lng']].rename(columns={'ps_lat': 'lat', 'ps_lng': 'lng'}), U, ctx.fr) if x)
    r = R.evaluate(sent, U, ctx.fr, 'plat', 'plng', match_m=m)
    c.MATCH_M = m
    got = set(x for x in c.match_labels(sent[['plat', 'plng']].rename(columns={'plat': 'lat', 'plng': 'lng'}), U, ctx.fr) if x)
    # evaluate() gives split as 'k/n' (split crosswalks / crosswalks with >= 2 labels); the bar is on k
    return dict(labels=len(sent), split=r['split'], split_n=int(str(r['split']).split('/')[0]), split_rate=r['split_rate'],
                merge=r['merge'], lost=len(seen - got), seen=len(seen))

out = {'labels': len(S), 'kept': int(S.keep.sum()), 'keep_rate': round(float(S.keep.mean()), 4)}
for tag, U, m in (('6/4', ctx.U6, 4.0), ('10/8', ctx.U10, 8.0)):
    out[tag] = {'all': measure(S, U, m, tag), 'kept': measure(S[S.keep], U, m, tag)}
per = S.groupby('obj').agg(n=('keep', 'size'), kept=('keep', 'sum'), panos=('pano_id', 'nunique'))
gone = per[per.kept == 0]
out['objects'] = int(len(per)); out['objects_losing_all'] = int(len(gone))
out['objects_losing_all_share'] = round(len(gone) / len(per), 4)
out['objects_losing_all_by_sending_panos'] = {int(k): int(v) for k, v in gone.panos.value_counts().sort_index().items()}
a, k = out['6/4']['all'], out['6/4']['kept']
checks = {'keep_ge_0.90': out['keep_rate'] >= 0.90, 'lost_up_le_1': k['lost'] - a['lost'] <= 1,
          'split_up_le_2': k['split_n'] - a['split_n'] <= 2, 'objects_losing_all_le_3pct': out['objects_losing_all_share'] <= 0.03}
out['checks'] = checks; out['verdict'] = 'PASS' if all(checks.values()) else 'FAIL'
json.dump(out, open(os.path.join(D, 'paint_recheck.json'), 'w', encoding='utf-8'), indent=1, default=int)
print(json.dumps(out, indent=1, default=int))
