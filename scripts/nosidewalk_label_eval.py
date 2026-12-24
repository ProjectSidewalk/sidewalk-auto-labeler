"""Score emitted NoSidewalk label points against Laurens' expert labels, along the street (#220).

DEVELOPMENT DATA: these 110 streets have been scored many times, so no number here is a fresh test.
tau = 0.5 was fixed beforehand, not picked here; #209's 33 dev streets and the other 77 are also reported apart. CPU only.

    python scripts/nosidewalk_label_eval.py --scores stored_view_scores.csv --out DIR
"""
import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geo                                    # noqa: E402
import ground_grid as gg                      # noqa: E402
import nosidewalk_labels as nl                # noqa: E402

DATA = ROOT / 'docs/data/nosidewalk_laurens'
EXPERTS = {'549187e0-82c9-4014-a48d-31f18083d575', '18b26a38-24ab-402d-a64e-158fc0bb8a8a'}
MATCH_M = 12.0       # one expert label spacing
TAUS = [round(.1 * k, 1) for k in range(1, 10)] + [.95]


def read(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load():
    faces = {(f['street_edge_id'], 1 if f['street_side'] == 'left' else -1): f
             for f in read(DATA / 'faces.csv') if f['in_study'] == 'True'}
    gj = json.loads((DATA / 'snapshot_2026-12-09/streets.geojson').read_text())
    coords = {str(f['properties']['street_edge_id']): [(b, a) for a, b in f['geometry']['coordinates']]
              for f in gj['features']}
    tags = {str(f['properties']['street_edge_id']): {'highway': f['properties']['way_type']}
            for f in gj['features']}
    ref = gg.RefSegments(coords)
    # A label's place: its foot on the street PS filed it under. PS stores no side within 1 m of the
    # centreline; those labels take Jon's hand side (docs/nosidewalk-laurens-sides.md), else stay sideless.
    hand = json.loads((DATA / 'sides/side_verdicts.json').read_text())['verdicts']
    labels, sideless = defaultdict(list), defaultdict(list)
    for r in read(DATA / 'snapshot_2026-12-09/raw_labels.csv.gz'):
        k = r['street_edge_id']
        if r['label_type'] != 'NoSidewalk' or r['user_id'] not in EXPERTS or (k, 1) not in faces:
            continue
        one = gg.RefSegments({k: coords[k]})
        f = geo.LocalFrame(*coords[k][0])
        e, n = f.to_enu(float(r['latitude']), float(r['longitude']))
        s = float(one.lookup_enu(f, np.array([e]), np.array([n]))['s'][0])
        rec = {'s': s, 'tags': r['tags'], 'label_uid': 'laurens:' + r['label_id']}
        side = r['street_side'] or hand.get(rec['label_uid'])
        if side in ('left', 'right'):
            labels[(k, 1 if side == 'left' else -1)].append(rec)
        else:
            sideless[k].append(rec)
    return faces, ref, tags, labels, sideless


def load_views(source, scores, faces):
    out = []
    for v in read(DATA / f'views_{source}.csv'):
        k = (v['street_edge_id'], 1 if v['street_side'] == 'left' else -1)
        if k in faces and v['view_id'] in scores:
            out.append({'pano_id': v['pano_id'], 'seg': k[0], 'side': k[1], 's': float(v['s_m']),
                        'p': scores[v['view_id']], 'yaw': float(v['view_heading_deg'])})
    return out


def load_panos():
    """{pano_id: pose block} for every studied panorama, as assign_hosts needs it."""
    return {v['pano_id']: {'lat': float(v['pano_lat']), 'lng': float(v['pano_lng']),
                           'camera_heading': float(v['pano_heading_deg']), 'camera_pitch': None, 'camera_roll': None,
                           'source': 'mapillary' if s == 'mly' else 'gsv', 'capture_date': v['date']}
            for s in ('mly', 'gsv') for v in read(DATA / f'views_{s}.csv')}


def one_to_one(xs, ys):
    """Most pairs of two sorted lists of positions within MATCH_M, each used once (two pointers)."""
    xs, ys, i, j, n = sorted(xs), sorted(ys), 0, 0, 0
    while i < len(xs) and j < len(ys):
        if abs(xs[i] - ys[j]) <= MATCH_M:
            i, j, n = i + 1, j + 1, n + 1
        elif xs[i] < ys[j]:
            i += 1
        else:
            j += 1
    return n


def near(xs, s, r=None):
    return any(abs(x['s'] - s) <= (r or MATCH_M) for x in xs)


def pool_q75(profs, views):
    """The rejected rule, for comparison: one score per side, the 75th percentile over its views of
    P(sidewalk present), spread over every metre that side's views see."""
    g = defaultdict(list)
    for v in views:
        g[(v['seg'], v['side'])].append(1 - v['p'])
    return {k: {**pr, 'ratio': np.where(pr['observed'] > 0, np.quantile(g[k], .75), np.nan)}
            for k, pr in profs.items()}


def end_errors(profs, labels, params):
    """Metres from each expert "ends abruptly" label to the nearest end of an emitted stretch on its own
    side, for labels at a place some view saw. Only an end where the next metre was seen WITH a sidewalk
    counts: a stretch that stops because the views stop says nothing. inf: that side has no such end."""
    out = []
    for k, ls in list(labels.items()):
        if k not in profs:
            continue
        obs = profs[k]['observed']

        def seen(s):
            return 0 <= s < len(obs) and obs[int(s)] > 0
        ends = [iv[e] for iv in nl.stretches(profs[k], params)['intervals'] for e, d in (('s0', -.5), ('s1', .5))
                if seen(iv[e] + d)]
        out += [min((abs(x['s'] - e) for e in ends), default=float('inf')) for x in ls
                if 'ends abruptly' in x['tags'] and obs[min(len(obs) - 1, int(x['s']))] > 0]
    return out


def judge(points, profs, faces, labels, sideless):
    """Per street: counts that sum to the metrics, so a street bootstrap is a resample of rows."""
    rows = defaultdict(Counter)
    for p in points:
        k = (p['seg'], p['side'])
        c = rows[p['seg']]
        tier = (faces[k]['tier'] or 'none')
        if near(sideless[p['seg']], p['s']) and not near(labels[k], p['s']):
            c['emit_sideless_near'] += 1          # truth unknown here: left out of precision
            continue
        c['emit'] += 1
        c[tier + '_emit'] += 1
        c['emit_ok6'] += int(near(labels[k], p['s'], 6.0))
        if near(labels[k], p['s']):
            c['emit_ok'] += 1
            c[tier + '_emit_ok'] += 1
        elif near(labels[(p['seg'], -p['side'])], p['s']):
            c['emit_other_side_only'] += 1
        elif labels[k]:
            c['emit_same_side_far'] += 1
        else:
            c['emit_unlabelled_side'] += 1
    byk = defaultdict(list)
    for p in points:
        byk[(p['seg'], p['side'])].append(p)
    for k, ps in byk.items():
        rows[k[0]]['pairs'] += one_to_one([p['s'] for p in ps], [x['s'] for x in labels[k]])
    for k, ls in list(labels.items()):
        prof = profs.get(k)
        for x in ls:
            seen = prof is not None and prof['observed'][min(len(prof['s']) - 1, int(x['s']))] > 0
            hit = near(byk[k], x['s'])
            tier = faces[k]['tier'] or 'none'
            for pre in ('', tier + '_'):
                rows[k[0]][pre + 'expert'] += 1
                rows[k[0]][pre + 'expert_ok'] += int(hit)
                rows[k[0]][pre + 'expert_seen'] += int(seen)
                rows[k[0]][pre + 'expert_seen_ok'] += int(hit and seen)
    return rows


def ratio(c, a, b):
    return c[a] / c[b] if c[b] else float('nan')


METRICS = {'precision': ('emit_ok', 'emit'), 'precision_6m': ('emit_ok6', 'emit'),
           'precision_one_to_one': ('pairs', 'emit'),
           'precision_partial_sides': ('partial_emit_ok', 'partial_emit'), 'recall': ('expert_ok', 'expert'),
           'recall_where_seen': ('expert_seen_ok', 'expert_seen'),
           'recall_seen_full_sides': ('full_expert_seen_ok', 'full_expert_seen'),
           'recall_seen_partial_sides': ('partial_expert_seen_ok', 'partial_expert_seen')}


def summary(rows, streets, reps=2000):
    tot = sum((rows[s] for s in streets), Counter())
    rng = np.random.default_rng(20261223)
    keys = sorted({k for v in METRICS.values() for k in v})
    M = np.array([[rows[s][k] for k in keys] for s in streets], float)
    B = np.array([M[rng.integers(len(streets), size=len(streets))].sum(0) for _ in range(reps)])
    out = {'streets': len(streets), 'counts': dict(sorted(tot.items()))}
    for m, (a, b) in METRICS.items():
        with np.errstate(invalid='ignore', divide='ignore'):
            r = B[:, keys.index(a)] / B[:, keys.index(b)]
        out[m] = {'value': ratio(tot, a, b), 'n': tot[b],
                  'ci95': [float(q) for q in np.nanpercentile(r, [2.5, 97.5])]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scores', required=True, help='CSV view_id,p_missing')
    ap.add_argument('--results', help='the Laurens run records: drops Mapillary panoramas without a usable '
                                      'pose, as the emitter does')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    faces, ref, tags, labels, sideless = load()
    scores = {r['view_id']: float(r['p_missing']) for r in read(a.scores)}
    bad = set()
    if a.results:
        with open(a.results, encoding='utf-8') as f:
            bad = {p['panorama_id'] for p in (json.loads(x)['pano'] for x in f) if not nl.usable_pose(p)}
    split = {k[0]: f['split'] for k, f in faces.items()}
    groups = {'dev': sorted(s for s in split if split[s] == 'dev'),
              'rest': sorted(s for s in split if split[s] != 'dev'), 'all': sorted(split)}
    res, panos = {}, load_panos()
    for source in ('mly', 'gsv', 'both'):
        views = [v for s in (('mly', 'gsv') if source == 'both' else (source,))
                 for v in load_views(s, scores, faces) if v['pano_id'] not in bad]
        res[source] = {}
        # -1 calls every seen metre missing: the baseline to beat.
        for name, tau in [('all_missing', -1.0)] + [(str(t), t) for t in TAUS] + [('q75_pool', 0.5)]:
            par = nl.EmitParams(tau=tau)
            profs = nl.profiles(views, ref, par)
            if name == 'q75_pool':
                profs = pool_q75(profs, views)
            pts, lost = nl.assign_hosts(nl.label_points(ref, profs, par, tags), views, panos, par)
            rows = judge(pts, profs, faces, labels, sideless)
            r = res[source][name] = {g: summary(rows, st) for g, st in groups.items()}
            r['points_without_host'] = len(lost)
            ends = np.array(end_errors(profs, labels, par))
            if len(ends):
                r['ends_abruptly'] = {'n': len(ends), 'median_m': float(np.median(ends)),
                                      'within_6m': float((ends <= 6).mean()),
                                      'within_12m': float((ends <= 12).mean()),
                                      'no_seen_end_on_side': int(np.isinf(ends).sum())}
            show = ('precision', 'recall', 'recall_where_seen', 'recall_seen_partial_sides')
            print(f'{source:5s}{name:12s}', *(f"{g}: " + ' '.join(f"{r[g][m]['value']:.3f}" for m in show)
                                              for g in ('dev', 'rest', 'all')), r.get('ends_abruptly'), sep='  ')
            if source == 'mly' and name == '0.5':
                (out / 'labels_mly.json').write_text(json.dumps(pts, indent=0))
    (out / 'laurens_label_eval.json').write_text(json.dumps(res, indent=1))
    print('EVAL_OK')


if __name__ == '__main__':
    main()
