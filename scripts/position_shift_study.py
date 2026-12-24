"""Can pano positions be checked with no second position to compare to? A study; gates nothing.

position_check.py gates only Mapillary, and only where the other Mapillary field is on the street.
GSV and Panoramax serve one position, and a Mapillary sequence whose two fields are both off
("both_off") passes. This asks each group of panos a question that needs one position only:
**does one shift of the whole group put it on the streets?** A group that drifted answers yes. A
walk along a path is off the street too, but no single shift fixes it.

Groups: a sequence (Mapillary, Panoramax), or a capture month within a CELL_M square (GSV, which
names no sequence). Half the group's panos choose the shift, the other half judge it.

What it cannot see: a shift along the street in a group whose streets all run one way (`one_way`),
anything under MIN_SHIFT_M, and a shift by a whole block onto a parallel street.

    python scripts/position_shift_study.py runs/clovis --osm /path/osm_streets.json --out x.json
    python scripts/position_shift_study.py runs/clovis --osm ... --out x.json --plant 0,3,5,8,10

--plant moves every group by that many metres in a seeded random direction first, and reports how
many are found. The streets file is fetched once if missing (position_check.load_or_fetch_streets).
"""
import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import geo  # noqa: E402
import position_check as pc  # noqa: E402

CELL_M = 500.0
MIN_PANOS = 40
MAX_PANOS = 120        # per group, seeded sample
REACH_M = 12.0         # largest shift tried, per axis
# The proposed rule, `shift-fit-v1`, set on Bend, Gainesville (GSV) and Clovis (Mapillary). Only a
# group with streets in two directions is judged; SUSPECT when, on the half that did not choose
# the shift:
MIN_SHIFT_M = 5.0      # the shift is longer than a lane offset (up to 4.5 m on those runs)
MIN_GAIN_M = 2.0       # it brings the median that much closer (position_check's resolution floor)
ON_STREET_M = 3.0      # and leaves it on the street (GSV's own median is about 1.75 m)
ONE_WAY_SHARE = 0.1    # under this share of panos on the second street direction = one_way


def off(index, pts, dx=0.0, dy=0.0):
    """Median distance to the nearest street after a shift; a pano with none in reach counts as
    MAX_SNAP_M."""
    d = sorted((h[0] if (h := index.nearest(x + dx, y + dy)) else pc.MAX_SNAP_M) for x, y in pts)
    n = len(d)
    return (d[n // 2] + d[(n - 1) // 2]) / 2


def best_shift(index, pts):
    """The (dx, dy) that puts `pts` closest to the streets: a 2 m grid, then 0.5 m around it.
    Ties go to the shorter shift."""
    def pick(cands):
        return min(cands, key=lambda t: (round(off(index, pts, *t), 3), math.hypot(*t)))
    steps = [2.0 * i for i in range(-int(REACH_M // 2), int(REACH_M // 2) + 1)]
    cx, cy = pick([(x, y) for x in steps for y in steps])
    fine = [0.5 * i for i in range(-3, 4)]
    return pick([(cx + a, cy + b) for a in fine for b in fine] + [(0.0, 0.0)])


def judge(index, pts):
    """The verdict on one group (list of (x, y) in frame metres, already shuffled)."""
    fit, held = pts[::2], pts[1::2]
    dx, dy = best_shift(index, fit)
    before, after = off(index, held), off(index, held, dx, dy)
    axes = collections.Counter(index.axis_of(h[3]) for x, y in pts
                               if (h := index.nearest(x + dx, y + dy)))
    second = min(axes['a'], axes['b']) / max(1, sum(axes.values()))
    one_way = second < ONE_WAY_SHARE
    suspect = (not one_way and math.hypot(dx, dy) >= MIN_SHIFT_M and before - after >= MIN_GAIN_M
               and after <= ON_STREET_M)
    return {'n': len(pts), 'shift_m': [dx, dy], 'before_m': round(before, 2),
            'after_m': round(after, 2), 'one_way': one_way, 'suspect': suspect,
            'off_street': before > pc.GROSS_OFF_STREET_M}


def group_key(pano, x, y):
    if pano.get('sequence_id'):
        return pano['sequence_id']
    return f"{pano.get('capture_date')}@{int(x // CELL_M)},{int(y // CELL_M)}"


def groups_of(records, frame):
    out = collections.defaultdict(list)
    for r in records:
        p = r['pano']
        x, y = frame.to_enu(p['lat'], p['lng'])
        out[group_key(p, x, y)].append((x, y))
    keep = {}
    for k, pts in sorted(out.items()):
        if len(pts) >= MIN_PANOS:
            keep[k] = random.Random(k).sample(sorted(pts), min(len(pts), MAX_PANOS))
    return keep


def other_field_offsets(records, frame):
    """{sequence: median (dx, dy) from the submitted position to Mapillary's other one}. The two
    are different measurements, so this is the one outside opinion on a fitted shift."""
    d = collections.defaultdict(list)
    for r in records:
        pos = pc.pano_positions(r['pano'])
        x, y = frame.to_enu(*pos['submitted'])
        far = max((frame.to_enu(*pos[f]) for f in ('sfm', 'raw') if f in pos),
                  key=lambda q: math.hypot(q[0] - x, q[1] - y), default=None)
        if far and r['pano'].get('sequence_id'):
            d[r['pano']['sequence_id']].append((far[0] - x, far[1] - y))
    return {k: [round(sorted(v[i] for v in vs)[len(vs) // 2], 2) for i in (0, 1)]
            for k, vs in d.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run_dir')
    ap.add_argument('--osm', required=True, help='streets file; fetched there if missing')
    ap.add_argument('--out', required=True)
    ap.add_argument('--plant', default='0', help='comma list of planted shifts in metres')
    ap.add_argument('--max-groups', type=int, default=150, help='seeded sample of groups')
    a = ap.parse_args(argv)
    osm = Path(a.osm)
    manifest, area, records = pc.load_run(a.run_dir)
    if not osm.exists():
        payload = pc.fetch_osm_streets(pc.area_bbox(area))
        osm.write_text(json.dumps(payload), encoding='utf-8')
    payload = json.loads(osm.read_text(encoding='utf-8'))
    x0, y0, x1, y1 = pc.area_bbox(area)
    frame = geo.LocalFrame((y0 + y1) / 2, (x0 + x1) / 2)
    index = pc.StreetIndex(pc.street_segments(payload, frame))
    groups = groups_of(records, frame)
    other = other_field_offsets(records, frame)
    names = sorted(groups)
    if len(names) > a.max_groups:
        names = sorted(random.Random(0).sample(names, a.max_groups))
    doc = {'run': Path(a.run_dir).name, 'source': manifest.get('imagery_source', 'gsv'),
           'groups': len(groups), 'judged': len(names), 'plants': {}}
    for m in (float(v) for v in a.plant.split(',')):
        rows = []
        for k in names:
            t = random.Random(f'{k}|{m}').uniform(0, 2 * math.pi)
            px, py = m * math.cos(t), m * math.sin(t)
            r = judge(index, [(x + px, y + py) for x, y in groups[k]])
            r['group'] = k
            if not m and k in other:
                r['other_field_m'] = other[k]
            if m:   # the right answer is the plant, undone
                r['miss_m'] = round(math.hypot(r['shift_m'][0] + px, r['shift_m'][1] + py), 2)
            rows.append(r)
        doc['plants'][f'{m:g}'] = rows
        s = [r for r in rows if r['suspect']]
        two = [r for r in rows if not r['one_way']]
        miss = sorted(r['miss_m'] for r in s if 'miss_m' in r)
        print(f"{doc['run']} ({doc['source']}) planted {m:g} m: suspect {len(s)}/{len(rows)}; "
              f"two-way groups {sum(r['suspect'] for r in two)}/{len(two)}; off the street "
              f"{sum(r['off_street'] for r in rows)}"
              + (f'; shift recovered within {miss[len(miss) // 2]:.1f} m (median)' if miss else ''),
              flush=True)
    Path(a.out).write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
