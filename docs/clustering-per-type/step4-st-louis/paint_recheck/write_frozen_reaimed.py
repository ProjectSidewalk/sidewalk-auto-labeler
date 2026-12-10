"""Write FROZEN's re-aimed St. Louis labels (one per (pano, object), heldout/FROZEN.md) as a gate-ready
results.jsonl, so the frozen paint gate (crosswalk_gate_v1) can check their exact pixels: the paint re-check
bar of PLAN_v3 section 4. Same object build as heldout.py frozen() and count_page/build_count_page.py.

    python write_frozen_reaimed.py      # -> ../heldout/st-louis-mo/frozen_reaimed/{results.jsonl, anchored.csv}
"""
import json, os
import pipe as P, objects as O
from exp_honest import absorb_fixed
H = os.path.abspath(os.path.join(P.HERE, '..', 'heldout', 'st-louis-mo'))
P.CITIES['stlouis'] = dict(results=os.path.join(H, 'results.jsonl'), gate=os.path.join(H, 'crosswalk_gate.json'), pull=H, osm='pull')
ctx = P.City('stlouis')
G = ctx.G.copy(); G['mx'], G['my'] = ctx.fr.xy(G.ps_lat.to_numpy(), G.ps_lng.to_numpy())
lab, edge, s, off = O.along_street(G, ctx.sidx, gap_m=2.0)
obj = O.cap_extent(G, absorb_fixed(G, lab, edge, s, off, 3.0), s, 10.0)
ctx.G = G
S, drop = P.send_anchored(ctx, obj)
conf = {(r.pano_id, round(r.x, 9), round(r.y, 9)): r.conf for r in G.itertuples(index=False)}
by = {pid: g for pid, g in S.groupby('pano_id')}
d = os.path.join(H, 'frozen_reaimed'); os.makedirs(d, exist_ok=True)
S.to_csv(os.path.join(d, 'anchored.csv'), index=False)
n = 0
with open(P.CITIES['stlouis']['results'], encoding='utf-8') as fh, open(os.path.join(d, 'results.jsonl'), 'w', encoding='utf-8', newline='\n') as out:
    for line in fh:
        r = json.loads(line); pid = r['pano']['panorama_id']
        if pid not in by: continue
        g = by[pid]
        r['detections'] = [{'x_normalized': float(a), 'y_normalized': float(b), 'confidence': float(conf[(pid, round(x, 9), round(y, 9))]),
                            'label_type': 'Crosswalk'} for a, b, x, y in zip(g.ax, g.ay, g.x, g.y)]
        out.write(json.dumps(r) + '\n'); n += 1
print('stlouis FROZEN re-aimed: lines', n, 'labels', len(S), 'objects', S.obj.nunique(), 'drop', drop)
