"""Dev-only check: do low-walkway views of PRESENT Laurens faces cluster by Mapillary sequence,
or depend on the view's heading offset from the street edge? (#220; idea from the crosswalk
session's "sequence physics".)

Reads only dev rows of docs/data/nosidewalk_profile/dev_views.csv (PR 216), the Laurens view
table and the run records for sequence ids. Never reads a test-split score.

Usage:
    python scripts/nosidewalk_rig_check.py <dev_views.csv> <views_mly.csv> <results.raw.jsonl> <out_dir>
"""
import csv, json, math, sys
from collections import defaultdict

SEATTLE_TAU = 0.030465444287729196   # #201 GSV tau, used for both sources in #208/#216


def main(dev_views, views_mly, raw_jsonl, out_dir):
    seq = {}
    with open(raw_jsonl, encoding='utf-8') as f:
        for line in f:
            p = json.loads(line).get('pano') or {}
            pid = str(p.get('panorama_id') or p.get('pano_id') or '')
            s = p.get('sequence_id') or (p.get('source_metadata') or {}).get('sequence')
            if pid and s:
                seq[pid] = s
    vm = {r['view_id']: r for r in csv.DictReader(open(views_mly, encoding='utf-8'))}
    rows = []
    for r in csv.DictReader(open(dev_views, encoding='utf-8')):
        assert r['split'] == 'dev', 'dev_views.csv must hold dev rows only'
        if r['source'] != 'mly' or r['observed'] != 'True' or r['face_truth'] != 'present':
            continue
        vid = r['stretch_uid'].split(':', 1)[1]
        v = vm[vid]
        off = (float(v['view_heading_deg']) - float(v['face_bearing_deg']) + 180) % 360 - 180
        rows.append(dict(view_id=vid, face_uid=r['face_uid'], pano_id=v['pano_id'],
                         sequence=seq.get(v['pano_id'], ''), share=float(r['share']),
                         low=float(r['share']) <= SEATTLE_TAU, heading_offset_deg=round(off, 1),
                         pano_heading_minus_street=round((float(v['pano_heading_deg']) - float(v['tangent_deg']) + 180) % 360 - 180, 1)))
    by_seq = defaultdict(lambda: [0, 0, set()])
    for r in rows:
        b = by_seq[r['sequence']]; b[0] += 1; b[1] += r['low']; b[2].add(r['face_uid'])
    # pano heading relative to the street: does driving direction (camera facing along vs against) matter?
    def bucket(o):
        a = abs(o)
        return 'along' if a < 45 else ('against' if a > 135 else 'across')
    by_dir = defaultdict(lambda: [0, 0])
    for r in rows:
        b = by_dir[bucket(r['pano_heading_minus_street'])]; b[0] += 1; b[1] += r['low']
    n, nl = len(rows), sum(r['low'] for r in rows)
    out = dict(n_views=n, n_low=nl, tau=SEATTLE_TAU, n_faces=len({r['face_uid'] for r in rows}),
               low_faces=len({r['face_uid'] for r in rows if r['low']}),
               by_sequence={k or '(none)': dict(views=v[0], low=v[1], faces=len(v[2])) for k, v in sorted(by_seq.items(), key=lambda kv: -kv[1][1])},
               by_driving_direction_vs_street_tangent={k: dict(views=v[0], low=v[1]) for k, v in by_dir.items()})
    with open(f'{out_dir}/rig_check.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, indent=1)
    with open(f'{out_dir}/rig_check_views.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:5])
