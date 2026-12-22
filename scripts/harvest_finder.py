#!/usr/bin/env python3
"""L3 label sets for the Crosswalk harvest (issue 244): an L2 build plus the crossings a whole-pano teacher found.

The teacher (Opus 5.6, offline) saw eight perspective views of each pano and returned points with a
confidence. The L2 build is read, never changed. Rules, per point inside the send band:

  * `certain` (and `likely` with --likely positive; the default leaves it an ignore: on a 36-point look about
    half of the likely ones were hidden or too far to see), farther than R_OPUS from every L2 positive: a new positive.
  * the same within R_OPUS of a verified negative: a conflict. No positive, and the negative is dropped.
  * the same within R_OPUS of a card Opus 5.5 called unsure, lane marking or stop line: a conflict, stays ignore.
  * anything less confident: ignore.
  * two new points within R_OPUS of each other: the more confident one is kept.
  * the same crossing seen twice: a new point within SAME_CROSSING_M on flat ground of a positive is not added
    (a wide crossing next to the car spans far more than R_OPUS).

An L2 positive the teacher did not mark stays a positive. An empty pano is untouched unless it has an answer
with a point in the band: a positive makes it sparse, a lesser point alone withdraws it.

    python scripts/harvest_finder.py --builds build/*/L2 --answers find/answers/*.jsonl \\
        --records records.jsonl --sealed-ids sealed_ids.txt --out merged_L3
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import harvest_labels as hl  # noqa: E402

VIEW_PX, VIEW_FOV, VIEW_PITCH = 896, 60.0, -20.0
YAWS = tuple(45 * i for i in range(8))
SAME_CROSSING_M = 5.0
LEVELS = ('certain', 'likely', 'possible')
CONFLICT_WHYS = ('unsure', 'lane_or_stop', 'negative_near_unresolved')


def view_to_pano(x, y, yaw):
    """A pixel of a teacher view as normalized pano (x, y).

    >>> [round(v, 4) for v in view_to_pano(448, 448, 90)]
    [0.75, 0.6111]
    """
    f = VIEW_PX / 2 / math.tan(math.radians(VIEW_FOV / 2))
    p, u, v = math.radians(VIEW_PITCH), x - VIEW_PX / 2, VIEW_PX / 2 - y
    fwd, up = f * math.cos(p) - v * math.sin(p), f * math.sin(p) + v * math.cos(p)
    return (0.5 + (math.degrees(math.atan2(u, fwd)) + yaw) / 360) % 1, 0.5 - math.degrees(math.atan2(up, math.hypot(u, fwd))) / 180


def near(p, entries, r=hl.R_OPUS):
    return [e for e in entries if 'x' in e and hl.dist_w(p['x'], p['y'], e['x'], e['y']) <= r]


def same_crossing(p, entries):
    return any(hl.ground_distance_m(p['x'], p['y'], e['x'], e['y']) < SAME_CROSSING_M for e in entries)


def as_l2_export(rec):
    """L2 also keeps cards on a promoted crossing's paint out of ignore_points; rampnet_json knows only L1's flag."""
    return {**rec, 'ignores': [{**e, 'on_positive_component': True} if e.get('on_promoted_component') else e for e in rec['ignores']]}


def add_finder(rec, crosswalks, positive=('certain',)):
    """(new labels record, Counter of outcomes) for one L2 record and the teacher's `crosswalks` list."""
    pts = []
    for i, q in enumerate(crosswalks):
        x, y = view_to_pano(q['x'], q['y'], YAWS[q['view']])
        if hl.GATE <= y <= hl.RIG:
            pts.append({'x': x, 'y': y, 'conf': q['confidence'], 'card_id': f"find56:{rec['pano_id']}:{i}", 'kind': 'find'})
    pts.sort(key=lambda p: LEVELS.index(p['conf']))
    n, new, ign, dropped = Counter(), [], [], []
    for p in pts:
        e = {k: p[k] for k in ('x', 'y', 'card_id', 'kind')}
        if near(p, rec['positives']):
            n['on_l2_positive'] += 1
        elif near(p, new):
            n['duplicate'] += 1
        elif same_crossing(p, rec['positives'] + new):
            n['same_crossing_' + p['conf']] += 1
        elif p['conf'] not in positive:
            n[p['conf'] + '_ignored'] += 1
            ign.append({**e, 'why': 'finder_' + p['conf']})
        elif near(p, rec['negatives']):
            n['conflict_negative'] += 1
            dropped += near(p, rec['negatives'])
            ign.append({**e, 'why': 'finder_conflict'})
        elif near(p, [i for i in rec['ignores'] if i['why'] in CONFLICT_WHYS]):
            n['conflict_card'] += 1
            ign.append({**e, 'why': 'finder_conflict'})
        else:
            n['added_' + p['conf']] += 1
            new.append({**e, 'why': 'finder_' + p['conf']})
    if not (new or ign):
        return rec, n
    lost = {e['card_id'] for e in dropped}
    # a possible point, or a negative, must not sit in the trained disc of a point added after it
    neg = [e for e in rec['negatives'] if e['card_id'] not in lost and not near(e, new)]
    out = {**rec, 'positives': rec['positives'] + new, 'negatives': neg,
           'ignores': [e for e in rec['ignores'] if 'box' in e or not near(e, new)] + [e for e in ign if not near(e, new)]}
    if rec['supervision'] == 'empty':
        out['ignores'] = [e for e in out['ignores'] if 'box' not in e]
        n['empty_withdrawn' if not new else 'empty_to_sparse'] += 1
    out['supervision'] = 'sparse' if out['positives'] or neg else 'none'
    if out['supervision'] != rec['supervision']:
        n[f"pano_{rec['supervision']}_to_{out['supervision']}"] += 1
    return out, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for k in ('records', 'sealed-ids', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--builds', nargs='+', required=True)
    ap.add_argument('--answers', nargs='*', default=[])
    ap.add_argument('--likely', choices=('ignore', 'positive'), default='ignore')
    a = ap.parse_args(argv)
    positive = LEVELS[:1 + (a.likely == 'positive')]
    for p in (a.records, a.out, *a.builds, *a.answers):
        hl.check_not_sealed_path(Path(p))
    ans = {}
    for p in a.answers:
        for r in hl.read_jsonl(p):
            if r['pano_id'] in ans or 'crosswalks' not in r:
                raise SystemExit(f"{r['pano_id']}: a duplicate or unparsed answer")
            ans[r['pano_id']] = r['crosswalks']
    panos = {r['pano_id']: r for r in hl.read_jsonl(a.records)}
    if set(panos) & set(Path(a.sealed_ids).read_text().split()):
        raise SystemExit('a sealed pano in the records')
    out = Path(a.out)
    out.mkdir(parents=True)
    n, seen, same = Counter(), set(), 0
    with open(str(out) + '.labels.jsonl', 'w', encoding='utf-8') as lab:
        for b in map(Path, a.builds):
            for rec in hl.read_jsonl(b / 'labels.jsonl'):
                pid = rec['pano_id']
                if pid in seen:
                    raise SystemExit(f'{pid} is in two builds')
                seen.add(pid)
                new, c = add_finder(rec, ans[pid], positive) if pid in ans else (rec, Counter(not_shown_to_finder=1))
                n.update(c)
                old = b / 'rampnet' / f'{pid}.json'
                if new['supervision'] == 'none':
                    continue
                js = hl.rampnet_json(as_l2_export(new), {'lat': panos[pid]['pano']['lat'], 'lng': panos[pid]['pano']['lng'],
                                           'capture_date': panos[pid]['pano'].get('capture_date')}, rec['area'])
                if new is rec:                       # untouched panos must reproduce the L2 build exactly
                    if js != json.loads(old.read_text()):
                        raise SystemExit(f'{pid}: does not reproduce its L2 json')
                    same += 1
                (out / f'{pid}.json').write_text(json.dumps(js, sort_keys=True))
                lab.write(json.dumps(hl.rounded(new), sort_keys=True) + '\n')
                n['panos_' + new['supervision']] += 1
                n['positives'] += len(new['positives'])
                n['negatives'] += len(new['negatives'])
    unknown = set(ans) - seen
    print(json.dumps({'answers': len(ans), 'answers_without_labels': len(unknown), 'unchanged_and_identical_to_L2': same,
                      **dict(sorted(n.items()))}, indent=1))


if __name__ == '__main__':
    main()
