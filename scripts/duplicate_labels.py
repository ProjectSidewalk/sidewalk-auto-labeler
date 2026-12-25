"""Find AI labels a Project Sidewalk city holds twice, and re-score the clustering arms
without the extra copies (issue #255; the 2026-12-24 correction in docs/ps-clustering-eval.md).

Offline: it reads stored /v3/api/ pulls and writes local files. It never contacts a server
and removes nothing from one. Which copy is "extra" is a proposal.

A duplicate is two or more labels with the same city, user, pano, label type and pixel. Their
position and AI confidence must match too; if they do not, the labels are not copies of one
detection and the script stops. The copy to keep has the most Agree/Disagree votes, then the
most votes of any kind, then the lowest label id (the earlier one).

`pairs` needs only the standard library. `score` reuses inventory_clustering.server_arms and
score_server_arms, so the arms are the published ones, and needs their analysis-only
dependencies (pandas, scipy, haversine, shapely).

Usage:
    python scripts/duplicate_labels.py pairs vancouver-wa AI_LABELS.csv.gz --out pairs.csv
    python scripts/duplicate_labels.py score AI_LABELS.csv.gz --pairs pairs.csv \\
        --human-labels HUMAN.csv.gz --clusters CLUSTERS.geojson.gz \\
        --inventory INVENTORY.json.gz --run-dir runs/vancouver --out arms.csv
"""
import argparse
import csv
import gzip
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SPOT = ('city', 'user_id', 'pano_id', 'label_type', 'pano_x', 'pano_y')
COPY = ('latitude', 'longitude', 'ai_label.confidence')
PAIR_COLUMNS = ('city', 'keep_label_id', 'extra_label_id', 'reason', 'extra_votes')
ARM_COLUMNS = ('duplicates', 'label_set', 'arm', 'placement', 'frame', 'clusters', 'labels',
               'near5', 'near7_5', 'near12_5', 'pool', 'covered_r5', 'split_r5',
               'split_rate_r5', 'merge_rate_r5')
CITY = 'vancouver'               # the one city `score` knows (inventory_clustering.SERVER_LABELS)
SERVER_CITY = 'vancouver-wa'     # its Project Sidewalk city id
ANCHOR = (45.67124883429726, -122.6364492735735)   # frame origin of the near rates
# Fusion camera heights in metres. The published `auto` frame put every Vancouver pano at 2.5 m
# (the table in docs/ps-clustering-eval.md), so 2.5 stands for it here: `auto` and `per-pano`
# themselves need the run's depth index, and without one `auto` silently reads as 2.6 m.
FRAMES = (2.5, 2.6)


def _open(path):
    path = Path(path)
    return (gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz'
            else open(path, encoding='utf-8'))


def read_labels(path, city):
    """rawLabels CSV rows (optionally .gz), each stamped with its city."""
    with _open(path) as f:
        return [{**r, 'city': city} for r in csv.DictReader(f)]


def key(row):
    """(city, label_id): a label_id alone repeats across cities."""
    return row['city'], int(row['label_id'])


def vote_counts(row):
    """(Agree + Disagree votes, all votes) on a rawLabels row."""
    kinds = [v['validation'] for v in json.loads(row['validations'] or '[]')]
    return sum(k in ('Agree', 'Disagree') for k in kinds), len(kinds)


def find_duplicates(rows):
    """[{city, keep_label_id, extra_label_id, reason, extra_votes}], one per extra copy.

    Raises ValueError when a label is listed twice, or when labels at one spot differ in
    position or confidence.

    Example:
        Labels 5 and 9 at one pixel, only 9 voted on: keep 9, extra 5, 'decided votes'.
    """
    spots, seen = defaultdict(list), set()
    for r in rows:
        if key(r) in seen:
            raise ValueError(f'label {key(r)} is listed twice in the pull')
        seen.add(key(r))
        if r['pano_x'] and r['pano_y']:         # no pixel, no spot
            spots[tuple(r[c] for c in SPOT)].append(r)
    out = []
    for group in spots.values():
        if len({tuple(r[c] for c in COPY) for r in group}) > 1:
            raise ValueError('labels at one spot differ in position or confidence: '
                             f'{sorted(map(key, group))}')
        keep, *extras = sorted(group, key=lambda r: (*(-n for n in vote_counts(r)),
                                                     int(r['label_id'])))
        for x in extras:
            (kd, kn), (xd, xn) = vote_counts(keep), vote_counts(x)
            out.append({'city': x['city'], 'keep_label_id': int(keep['label_id']),
                        'extra_label_id': int(x['label_id']),
                        'reason': 'decided votes' if kd > xd else 'any vote' if kn > xn
                        else 'earlier copy', 'extra_votes': xn})
    return sorted(out, key=lambda p: (p['city'], p['keep_label_id'], p['extra_label_id']))


def extra_keys(pairs):
    return {(p['city'], int(p['extra_label_id'])) for p in pairs}


def without_extras(rows, pairs):
    """rows minus the extra copies. Raises if an extra or a kept copy is not in rows."""
    extras, have = extra_keys(pairs), {key(r) for r in rows}
    missing = (extras | {(p['city'], int(p['keep_label_id'])) for p in pairs}) - have
    if missing:
        raise ValueError(f'{len(missing)} paired labels are not in the pull, '
                         f'e.g. {sorted(missing)[:3]}')
    return [r for r in rows if key(r) not in extras]


def clusters_without(features, extra_ids):
    """The served clusters with the extra copies taken out and otherwise as they are; a
    cluster left empty goes. This is not what the server would hold after re-clustering."""
    out = []
    for f in features:
        ids = [i for i in f['properties']['label_ids'] if i not in extra_ids]
        if ids:
            out.append({**f, 'properties': {**f['properties'], 'label_ids': ids}})
    return out


def as_feature(row):
    """A rawLabels CSV row as the GeoJSON feature eval_ps_clustering.load_labels reads."""
    def num(name, kind=float):
        return kind(row[name]) if row[name] != '' else None
    props = {'label_id': int(row['label_id']), 'user_id': row['user_id'],
             'pano_id': row['pano_id'], 'region_id': num('region_id', int),
             'label_type': row['label_type'], 'severity': num('severity'),
             'pano_x': num('pano_x', int), 'pano_y': num('pano_y', int),
             'pano_width': num('pano_width', int), 'pano_height': num('pano_height', int),
             'camera_heading': num('camera_heading'), 'pano_source': row['pano_source'],
             'image_capture_date': row['image_capture_date'],
             'time_created': row['time_created'],
             'correct': {'true': True, 'false': False}.get(row['correct']),
             'validations': json.loads(row['validations'] or '[]')}
    return {'type': 'Feature', 'properties': props,
            'geometry': {'type': 'Point',
                         'coordinates': [num('longitude'), num('latitude')]}}


def score_arms(rows, clusters, inventory, run_dir, frames=FRAMES):
    """[row], one per arm x frame at server placement: cluster and label counts, the
    near-cluster proxy, and the inventory split at 5 m on the visible pool. Also the
    `mapped` label set in both placements (inventory columns only)."""
    import eval_ps_clustering as epc
    import geo
    import inventory_clustering as ic
    from clustering_metrics import Cluster, near_cluster_rate

    run_dir = Path(run_dir)
    # one city, so a bare label id is a safe key from here on
    pos = {int(r['label_id']): (float(r['latitude']), float(r['longitude'])) for r in rows}
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        cfg = dict(ic.SERVER_LABELS[CITY])
        for name, feats in (('labels', [as_feature(r) for r in rows]), ('clusters', clusters)):
            cfg[name] = str(Path(tmp) / f'{name}.geojson')
            Path(cfg[name]).write_text(json.dumps({'features': feats}), encoding='utf-8')
        inv_rows = []
        ic.score_server_arms(CITY, cfg, inventory, run_dir / 'results.jsonl', frames,
                             (ic.PRIMARY_RADIUS_M,), inv_rows, [])
        near = {}
        for frame in frames:
            _labels, arms, _stats = ic.server_arms(run_dir, cfg, frame=frame,
                                                   thresholds_m=(7.5,))
            for name, groups in arms.items():
                cl = [Cluster(i, [], len(g), label_ids=g) for i, g in enumerate(groups)]
                near[name, str(frame)] = near_cluster_rate(cl, pos, geo.LocalFrame(*ANCHOR))['near']
    for r in inv_rows:
        n = {} if r['label_set'] == 'mapped' or r['placement'] == 'raycast' else near.get(
            (r['arm'], str(frames[0]) if r['frame'] == '-' else r['frame']), {})
        out.append({'label_set': r['label_set'], 'arm': r['arm'], 'placement': r['placement'],
                    'frame': r['frame'], 'clusters': r['n_clusters'], 'labels': r['n_labels'],
                    **{f'near{k:g}'.replace('.', '_'): epc.fmt(v, 4) for k, v in n.items()},
                    'pool': r['pool'], 'covered_r5': r['covered'], 'split_r5': r['split'],
                    'split_rate_r5': epc.fmt(r['split_rate'], 4),
                    'merge_rate_r5': epc.fmt(r['merge_rate'], 4)})
    return out


def load_inventory(path, run_dir):
    """[(index, lat, lng, props)]: the in-place ramps inside the run's area, filtered as
    inventory_oracle does."""
    import inventory_oracle as io_
    with _open(path) as f:
        feats = json.load(f)
    feats = feats['features'] if isinstance(feats, dict) else feats
    feats = io_.kept(io_.in_area(feats, io_.load_area(run_dir)), io_.INVENTORIES[CITY])
    return [(i, f['geometry']['coordinates'][1], f['geometry']['coordinates'][0],
             f['properties']) for i, f in enumerate(feats)]


def write_csv(path, rows, columns):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, columns, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {path}: {len(rows)} rows')


def cmd_pairs(args):
    rows = read_labels(args.labels, args.city)
    pairs = find_duplicates(rows)
    extras = extra_keys(pairs)
    panos = {r['pano_id'] for r in rows if key(r) in extras}
    print(f'{args.city}: {len(rows)} labels, {len(pairs)} extra copies on {len(panos)} panos; '
          f'kept copy chosen by {dict(Counter(p['reason'] for p in pairs))}; '
          f"{sum(p['extra_votes'] > 0 for p in pairs)} extras carry a vote")
    if args.out:
        write_csv(args.out, pairs, PAIR_COLUMNS)


def cmd_score(args):
    rows = read_labels(args.labels, SERVER_CITY) + read_labels(args.human_labels, SERVER_CITY)
    with _open(args.pairs) as f:
        pairs = list(csv.DictReader(f))
    with _open(args.clusters) as f:
        clusters = json.load(f)['features']
    inventory = load_inventory(args.inventory, args.area_dir)
    print(f'{len(rows)} labels, {len(clusters)} served clusters, {len(inventory)} ramps')
    out = []
    for name, rs, cl in (
            ('with', rows, clusters),
            ('without', without_extras(rows, pairs),
             clusters_without(clusters, {i for _c, i in extra_keys(pairs)}))):
        out += [{'duplicates': name, **r}
                for r in score_arms(rs, cl, inventory, args.run_dir)]
    write_csv(args.out, out, ARM_COLUMNS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pairs', help='list the duplicate labels in one city\'s pull')
    p.add_argument('city', help='Project Sidewalk city id, e.g. vancouver-wa')
    p.add_argument('labels', help='rawLabels CSV pull (.gz allowed)')
    p.add_argument('--out', help='write the pairs here as CSV')
    p.set_defaults(func=cmd_pairs)
    s = sub.add_parser('score', help='score the Vancouver server-label arms with and without')
    s.add_argument('labels', help='AI rawLabels CSV pull (.gz allowed)')
    s.add_argument('--human-labels', required=True, help='human CurbRamp rawLabels CSV pull')
    s.add_argument('--pairs', required=True, help='CSV from `pairs`')
    s.add_argument('--clusters', required=True, help='labelClusters GeoJSON pull')
    s.add_argument('--inventory', required=True, help='curb-ramp inventory features (JSON)')
    s.add_argument('--run-dir', required=True, help='directory holding results.jsonl')
    s.add_argument('--area-dir', default=REPO_ROOT / 'runs' / CITY,
                   help='directory holding area.geojson')
    s.add_argument('--out', required=True)
    s.set_defaults(func=cmd_score)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
