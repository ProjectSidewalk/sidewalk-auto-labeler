"""Per-type clustering on Project Sidewalk: how today's server rule treats Crosswalk and NoSidewalk,
and what an AI Crosswalk run would do to it (SidewalkWebpage#6117, labeler#210).

Three measurements, each a subcommand, all offline on committed snapshots of the public /v3/api
pulls (docs/figures/clustering-per-type/data/pulls/<city>/, gzipped; fetched 2026-12-09T03:45Z):

  step1   today's damage, on human labels in 7 cities. The server's partition is rebuilt offline
          (per region, complete linkage at 10 m, same-(user, pano) cannot-link) and checked
          against the served clusters; then the same rule without the cannot-link; for Crosswalk,
          intersections with more clusters than legs, and clusters and same-(user, pano) pairs by
          leg; for NoSidewalk, how many labels sit in multi-label (user, pano) groups and how many
          streets are labeled on one side only.
  step2   Crosswalk clustering arms scored against an independent crosswalk inventory by
          membership (which labels share a cluster), not by where a cluster is placed: Seattle
          against SDOT's Marked Crosswalks layer, Teaneck against OSM crossings.
  ai      a labeler Crosswalk run (results.jsonl) put through the server's rule as one AI user:
          detections per pano, same-pano pair distances, seam pairs, and intersections with more
          Crosswalk clusters than legs, under the server's rule and after grouping each pano's
          detections (#210).
  all     every published number, from the committed data, into data/results/*.json.
  figures the two figures (PNG + SVG) and their CSVs, from data/results; byte-reproducible.

label_id is per city. Every subcommand reads one city's files at a time, so ids never meet across
cities; step1 still builds ``<city>:<label_id>`` and asserts it unique.

Usage:
    python scripts/clustering_per_type.py all
    python scripts/clustering_per_type.py figures
    python scripts/clustering_per_type.py step1 <pulls_dir> <out.json> [city ...]
    python scripts/clustering_per_type.py step2 <city_dir> {sdot,osm} <gt_file> <out.json>
    python scripts/clustering_per_type.py ai <results.jsonl[.gz]> <city_dir> <out.json> [--static-filter]
                                            [--placement {labeler,ps}]

Needs the analysis extras (pandas scipy haversine), like scripts/eval_ps_clustering.py, whose
tested per-region blocked linkage this reuses. Findings: docs/clustering-per-type.md.
"""
import argparse
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import eval_ps_clustering as epc  # noqa: E402  (per-region blocked complete linkage, tested)
import geo  # noqa: E402
from detectors import beyond_range_gate, on_camera_rig, ps_pixel  # noqa: E402
import ps_placement  # noqa: E402
from detectors import registry  # noqa: E402

DATA = os.path.join(ROOT, 'docs', 'figures', 'clustering-per-type', 'data')
STEP1_CITIES = ('burnaby', 'columbus-oh', 'laurens-ia', 'newberg-or', 'oradell-nj', 'seattle-wa',
                'teaneck-nj')


def data_path(d, name):
    """``d/name``, or its gzipped copy (the committed snapshot) when only that exists."""
    p = os.path.join(d, name)
    return p if os.path.exists(p) or not os.path.exists(p + '.gz') else p + '.gz'


def topen(path):
    """Open text, gzipped or not."""
    return gzip.open(path, 'rt', encoding='utf-8') if path.endswith('.gz') else open(path, encoding='utf-8')


def write_json(obj, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as fh:   # LF on every platform
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write('\n')
    print('wrote', out, flush=True)


# ---------------------------------------------------------------- step 1: today's damage


THRESHOLD_KM = 0.01            # server: Crosswalk and NoSidewalk
ATTRIBUTION_RADIUS_M = 25.0    # AccessScoreCalculator.attributionRadiusMeters
SIDE_FLOOR_M = 2.0             # SW#5192: side reliable at |offset| >= 2 m
LEG_MARGIN_DEG = 15.0          # a leg assignment counts as confident above this bearing margin
EDGE_PROBE_M = 12.0            # bearing of a leg = node -> the point this far along the edge
R = 6371008.8


def enu(lat0, lng0, lat, lng):
    """Local east/north metres about (lat0, lng0); fine at intersection scale."""
    x = np.radians(np.asarray(lng) - lng0) * math.cos(math.radians(lat0)) * R
    y = np.radians(np.asarray(lat) - lat0) * R
    return x, y


def load_raw(path, city):
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={'latitude': 'lat', 'longitude': 'lng'})
    df = df[df['lat'].notna() & df['lng'].notna() & (df['lng'].abs() <= 360)].copy()
    # The server never clusters a label validated as incorrect (Teaneck: all 275 such labels absent).
    df = df[df['correct'].astype(str).str.lower() != 'false'].copy()
    df['uid'] = city + ':' + df['label_id'].astype(str)
    assert df['uid'].is_unique
    df['user_id'] = df['user_id'].astype(str)
    df['pano_id'] = df['pano_id'].astype(str)
    return df.reset_index(drop=True)


def load_pair(d, label_type, city):
    """rawLabels restricted to exactly the labels the server clustered (the clusters API lists
    them), so the offline arms see the server's input. The server leaves out labels validated
    incorrect and those of some excluded accounts, which the API does not flag."""
    raw = load_raw(data_path(d, f'raw_{label_type}.csv'), city)
    clu = load_clusters(data_path(d, f'clu_{label_type}.csv'))
    members = {lid for ms in clu['members'] for lid in ms}
    missing = members - set(raw['label_id'])
    assert not missing, f'{city} {label_type}: {len(missing)} clustered labels absent from rawLabels'
    keep = raw['label_id'].isin(members)
    return raw[keep].reset_index(drop=True), clu, int((~keep).sum())


def load_clusters(path):
    c = pd.read_csv(path, low_memory=False)
    c['members'] = c['label_ids'].map(lambda s: [int(v) for v in json.loads(s)])
    return c


def partition_sets(labels, assign):
    groups = defaultdict(set)
    for lid, a in zip(labels['label_id'], assign):
        groups[a].add(int(lid))
    return {frozenset(g) for g in groups.values()}


def no_cannot_link_linkage(sub):
    """ps_linkage without the same-(user, pano) cannot-link."""
    from haversine import haversine_vector
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    pts = sub[['lat', 'lng']].to_numpy(dtype=float)
    dist = np.asarray(haversine_vector(pts, pts, comb=True), dtype=float)
    np.fill_diagonal(dist, 0.0)
    return linkage(squareform(dist, checks=False), method='complete')


def run_partition(labels, cannot_link=True):
    orig = epc.ps_linkage
    if not cannot_link:
        epc.ps_linkage = no_cannot_link_linkage
    try:
        return epc.ps_partition(labels, [THRESHOLD_KM])[THRESHOLD_KM]
    finally:
        epc.ps_linkage = orig


def centroids(labels, assign):
    g = pd.DataFrame({'a': assign, 'lat': labels['lat'], 'lng': labels['lng']}).groupby('a')
    return g.mean()


def load_streets(path):
    gj = json.load(topen(path))
    return {int(f['properties']['street_edge_id']): f['geometry']['coordinates'] for f in gj['features']
            if f['geometry'] and f['geometry']['type'] == 'LineString'}


def leg_bearings(node_lat, node_lng, edge_ids, streets):
    """{edge_id: bearing (rad, east=0, ccw)} of each leg leaving the node."""
    out = {}
    for e in edge_ids:
        coords = streets.get(e)
        if not coords:
            continue
        lng, lat = np.array(coords).T
        x, y = enu(node_lat, node_lng, lat, lng)
        if math.hypot(x[-1], y[-1]) < math.hypot(x[0], y[0]):
            x, y = x[::-1], y[::-1]                      # walk away from the node
        d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        if d[-1] < 1.0:
            continue
        k = min(EDGE_PROBE_M, d[-1])
        px, py = np.interp(k, d, x), np.interp(k, d, y)
        out[e] = math.atan2(py - y[0], px - x[0])
    return out


def angdiff(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def assign_leg(node, legs, lat, lng):
    """(edge, margin_deg, s, t): leg nearest in bearing, its margin over the runner-up, and the
    point's along-leg (s) and across-leg (t) coordinates in metres from the node."""
    x, y = enu(node['lat'], node['lng'], lat, lng)
    x, y = float(x), float(y)
    b = math.atan2(y, x)
    ranked = sorted(legs.items(), key=lambda kv: angdiff(b, kv[1]))
    if not ranked:
        return None
    e, be = ranked[0]
    margin = math.degrees(angdiff(b, ranked[1][1]) - angdiff(b, be)) if len(ranked) > 1 else 180.0
    s = x * math.cos(be) + y * math.sin(be)
    t = -x * math.sin(be) + y * math.cos(be)
    return e, margin, s, t


def pct(a, b):
    return round(a / b, 3) if b else None


def quantiles(v):
    if not len(v):
        return None
    v = np.asarray(v, dtype=float)
    return {q: round(float(np.quantile(v, q / 100)), 1) for q in (10, 25, 50, 75, 90)}


def crosswalk(city, d):
    raw, clu, dropped = load_pair(d, 'Crosswalk', city)
    ints = pd.read_csv(data_path(d, 'int.csv'))
    streets = load_streets(data_path(d, 'streets.geojson'))
    res = {'labels': len(raw), 'labels_not_clustered_by_server': dropped, 'served_clusters': len(clu)}

    # Reproduction and the no-cannot-link arm.
    served = {frozenset(m) for m in clu['members']}
    rep = run_partition(raw)
    res['reproduce_identical'] = len(served & partition_sets(raw, rep))
    res['reproduce_offline_clusters'] = len(set(rep))
    nocl = run_partition(raw, cannot_link=False)
    res['no_cannot_link_clusters'] = len(set(nocl))

    # (a) more Crosswalk clusters than legs, from the served intersection scores.
    ok = ints[(~ints['grade_separated'].astype(bool)) & (ints['cluster_counts.Crosswalk'] > 0)]
    res['intersections_with_crosswalk'] = len(ok)
    over = ok[ok['cluster_counts.Crosswalk'] > ok['degree']]
    res['intersections_more_crosswalks_than_legs'] = len(over)
    res['share_more_than_legs'] = pct(len(over), len(ok))
    res['crosswalk_clusters_per_leg_quantiles'] = quantiles(ok['cluster_counts.Crosswalk'] / ok['degree'])

    # Node table and legs.
    nodes = {}
    for r in ints.itertuples(index=False):
        if bool(getattr(r, 'grade_separated')):
            continue
        eids = [int(v) for v in json.loads(getattr(r, 'street_edge_ids'))] if isinstance(
            getattr(r, 'street_edge_ids'), str) and getattr(r, 'street_edge_ids').startswith('[') else [
            int(v) for v in str(getattr(r, 'street_edge_ids')).replace('{', '').replace('}', '').split(',') if v]
        node = {'lat': r.lat, 'lng': r.lng}
        nodes[int(r.intersection_id)] = (node, leg_bearings(r.lat, r.lng, eids, streets))

    # (b) served clusters by leg.
    byleg = defaultdict(list)
    n_attr = n_conf = 0
    for c in clu.itertuples(index=False):
        if pd.isna(c.intersection_id) or int(c.intersection_id) not in nodes:
            continue
        node, legs = nodes[int(c.intersection_id)]
        a = assign_leg(node, legs, c.avg_latitude, c.avg_longitude)
        if a is None:
            continue
        n_attr += 1
        if a[1] >= LEG_MARGIN_DEG:
            n_conf += 1
            byleg[(int(c.intersection_id), a[0])].append((a[2], a[3], c.cluster_size))
    res['clusters_at_intersections'] = n_attr
    res['clusters_leg_confident'] = n_conf
    counts = Counter(len(v) for v in byleg.values())
    res['legs_by_cluster_count'] = dict(sorted(counts.items()))
    res['share_legs_multi'] = pct(sum(v for k, v in counts.items() if k >= 2), sum(counts.values()))
    ds, dt = [], []
    for v in byleg.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                ds.append(abs(v[i][0] - v[j][0]))
                dt.append(abs(v[i][1] - v[j][1]))
    ds, dt = np.array(ds), np.array(dt)
    res['same_leg_cluster_pairs'] = len(ds)
    res['same_leg_pairs_ds_quantiles'] = quantiles(ds)
    res['same_leg_pairs_dt_quantiles'] = quantiles(dt)
    res['same_leg_pairs_split_like'] = int(((ds < 5) & (dt >= 5)).sum()) if len(ds) else 0  # one crossing, split across
    res['same_leg_pairs_setback_like'] = int((ds >= 5).sum()) if len(ds) else 0

    # Cross-leg merges: served clusters whose confidently assigned members sit on 2+ legs.
    lab_by_id = raw.set_index('label_id')
    merged = conf_clusters = 0
    for c in clu.itertuples(index=False):
        if pd.isna(c.intersection_id) or int(c.intersection_id) not in nodes or c.cluster_size < 2:
            continue
        node, legs = nodes[int(c.intersection_id)]
        legset = set()
        for lid in c.members:
            if lid not in lab_by_id.index:
                continue
            row = lab_by_id.loc[lid]
            a = assign_leg(node, legs, row['lat'], row['lng'])
            if a and a[1] >= LEG_MARGIN_DEG:
                legset.add(a[0])
        if legset:
            conf_clusters += 1
            merged += len(legset) >= 2
    res['multi_label_clusters_with_confident_members'] = conf_clusters
    res['clusters_spanning_two_plus_legs'] = merged

    # (c) same-(user, pano) label pairs.
    lab_int = {}
    for c in clu.itertuples(index=False):
        if not pd.isna(c.intersection_id):
            for lid in c.members:
                lab_int[lid] = int(c.intersection_id)
    same_leg, diff_leg, unk = 0, 0, 0
    sds, sdt = [], []
    for _key, g in raw.groupby(['user_id', 'pano_id']):
        if len(g) < 2:
            continue
        rows = g.to_dict('records')
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                ni, nj = lab_int.get(a['label_id']), lab_int.get(b['label_id'])
                if ni is None or ni != nj or ni not in nodes:
                    unk += 1
                    continue
                node, legs = nodes[ni]
                la = assign_leg(node, legs, a['lat'], a['lng'])
                lb = assign_leg(node, legs, b['lat'], b['lng'])
                if not la or not lb or la[1] < LEG_MARGIN_DEG or lb[1] < LEG_MARGIN_DEG:
                    unk += 1
                    continue
                if la[0] == lb[0]:
                    same_leg += 1
                    sds.append(abs(la[2] - lb[2]))
                    sdt.append(abs(la[3] - lb[3]))
                else:
                    diff_leg += 1
    res['same_user_pano_pairs'] = {'same_leg': same_leg, 'different_leg': diff_leg,
                                   'unassigned_or_ambiguous': unk,
                                   'same_leg_ds_quantiles': quantiles(sds),
                                   'same_leg_dt_quantiles': quantiles(sdt)}
    return res


def nosidewalk(city, d):
    raw, clu, dropped = load_pair(d, 'NoSidewalk', city)
    streets = load_streets(data_path(d, 'streets.geojson'))
    res = {'labels': len(raw), 'labels_not_clustered_by_server': dropped, 'served_clusters': len(clu)}
    served = {frozenset(m) for m in clu['members']}
    rep = run_partition(raw)
    res['reproduce_identical'] = len(served & partition_sets(raw, rep))
    res['reproduce_offline_clusters'] = len(set(rep))
    res['no_cannot_link_clusters'] = len(set(run_partition(raw, cannot_link=False)))
    multi = raw.groupby(['user_id', 'pano_id']).size()
    res['labels_in_user_pano_groups_ge2'] = int(multi[multi >= 2].sum())
    res['share_labels_in_user_pano_groups_ge2'] = pct(int(multi[multi >= 2].sum()), len(raw))

    # Sides per street, from confident offsets.
    raw['side'] = np.where(raw['centerline_offset_m'].abs() >= SIDE_FLOOR_M,
                           np.where(raw['centerline_offset_m'] > 0, 'L', 'R'), None)
    per_edge = raw.dropna(subset=['side']).groupby('street_edge_id')['side'].agg(lambda s: frozenset(s))
    res['streets_with_confident_side'] = len(per_edge)
    res['streets_one_side_only'] = int((per_edge.map(len) == 1).sum())
    res['share_streets_one_side_only'] = pct(res['streets_one_side_only'], len(per_edge))

    # Clusters per street per 100 m (served), for the AccessScore saturation note.
    length = {}
    for e, coords in streets.items():
        lng, lat = np.array(coords).T
        x, y = enu(lat.mean(), lng.mean(), lat, lng)
        length[e] = float(np.hypot(np.diff(x), np.diff(y)).sum())
    per = clu.groupby('street_edge_id').size()
    dens = [100 * n / length[e] for e, n in per.items() if e in length and length[e] >= 20]
    res['served_clusters_per_100m_quantiles'] = quantiles(dens)
    res['served_clusters_per_street_quantiles'] = quantiles(per.values)
    return res


def cmd_step1(data, out, cities=()):
    cities = list(cities) or sorted(n for n in os.listdir(data) if os.path.isdir(os.path.join(data, n)))
    report = {}
    for city in cities:
        d = os.path.join(data, city)
        report[city] = {}
        for name, fn in (('Crosswalk', crosswalk), ('NoSidewalk', nosidewalk)):
            try:
                report[city][name] = fn(city, d)
            except Exception as exc:  # report and keep going; a bad pull should not hide the rest
                report[city][name] = {'error': f'{type(exc).__name__}: {exc}'}
            print(city, name, json.dumps(report[city][name])[:400], flush=True)
    write_json(report, out)


# ---------------------------------------------------------------- step 2: Crosswalk arms vs an inventory


MATCH_M = 8.0
GT_HALF_LEN_M = 10.0
NODE_RADIUS_M = 25.0
SIMPLE_NODE_ISOLATION_M = 30.0   # a "simple" intersection has no other node this close
LEG_THRESHOLDS_M = (4.0, 6.0, 8.0, 10.0)
BIG = sys.float_info.max


class Frame:
    """City-local equirectangular metres (sub-percent error across one city)."""

    def __init__(self, lat0, lng0):
        self.lat0, self.lng0 = lat0, lng0
        self.kx = math.cos(math.radians(lat0)) * R * math.pi / 180
        self.ky = R * math.pi / 180

    def xy(self, lat, lng):
        return (np.asarray(lng, float) - self.lng0) * self.kx, (np.asarray(lat, float) - self.lat0) * self.ky


def segments_of(streets, fr):
    """Flat arrays of street segments: x0, y0, x1, y1, edge id, chainage at the segment start."""
    rows = []
    for e, coords in streets.items():
        lng, lat = np.array(coords, float).T
        x, y = fr.xy(lat, lng)
        ch = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        for i in range(len(x) - 1):
            rows.append((x[i], y[i], x[i + 1], y[i + 1], e, ch[i]))
    return np.array(rows, float)


def point_seg(px, py, seg):
    """Distance from (px, py) to each segment row, and the projection parameter u in [0, 1]."""
    x0, y0, x1, y1 = seg[:, 0], seg[:, 1], seg[:, 2], seg[:, 3]
    dx, dy = x1 - x0, y1 - y0
    L2 = np.maximum(dx * dx + dy * dy, 1e-9)
    u = np.clip(((px - x0) * dx + (py - y0) * dy) / L2, 0, 1)
    return np.hypot(px - (x0 + u * dx), py - (y0 + u * dy)), u


class SegIndex:
    def __init__(self, seg):
        self.seg = seg
        self.tree = cKDTree(np.column_stack([(seg[:, 0] + seg[:, 2]) / 2, (seg[:, 1] + seg[:, 3]) / 2]))

    def nearest(self, px, py, k=40):
        _d, idx = self.tree.query([px, py], k=min(k, len(self.seg)))
        idx = np.atleast_1d(idx)
        d, u = point_seg(px, py, self.seg[idx])
        j = int(np.argmin(d))
        return idx[j], float(d[j]), float(u[j])


def gt_units(kind, path, streets_idx, fr):
    """[(unit_id, segments array (n, 4))] in the frame."""
    units = []

    def perp_unit(uid, lat, lng):
        px, py = fr.xy(lat, lng)
        px, py = float(px), float(py)
        i, _d, _u = streets_idx.nearest(px, py)
        x0, y0, x1, y1 = streets_idx.seg[i, :4]
        ang = math.atan2(y1 - y0, x1 - x0) + math.pi / 2
        dx, dy = GT_HALF_LEN_M * math.cos(ang), GT_HALF_LEN_M * math.sin(ang)
        units.append((uid, np.array([[px - dx, py - dy, px + dx, py + dy]])))

    if kind == 'sdot':
        gj = json.load(topen(path))
        for f in gj['features']:
            p, g = f['properties'], f.get('geometry')
            if not g or not g.get('coordinates'):
                continue
            if (p.get('CURRENT_STATUS') or '').strip() not in ('INSVC', 'PLNRECON', ''):
                continue
            lng, lat = g['coordinates'][:2]
            perp_unit(f"sdot:{p['OBJECTID']}", lat, lng)
    else:
        els = json.load(topen(path))['elements']
        on_way = set()
        for e in els:
            if e['type'] != 'way':
                continue
            t = e.get('tags', {})
            on_way.update(e.get('nodes', []))
            if t.get('crossing') == 'unmarked' or t.get('crossing:markings') == 'no':
                continue
            lat = [p['lat'] for p in e['geometry']]
            lng = [p['lon'] for p in e['geometry']]
            x, y = fr.xy(lat, lng)
            units.append((f"osm:way/{e['id']}", np.column_stack([x[:-1], y[:-1], x[1:], y[1:]])))
        # `out geom` may omit a way's node ids, so a node also counts as on a way when it lies
        # within 3 m of any crossing way's geometry (marked or not).
        allway = np.vstack([np.column_stack([*fr.xy([p['lat'] for p in e['geometry']][:-1],
                                                     [p['lon'] for p in e['geometry']][:-1]),
                                             *fr.xy([p['lat'] for p in e['geometry']][1:],
                                                    [p['lon'] for p in e['geometry']][1:])])
                            for e in els if e['type'] == 'way'])
        for e in els:
            if e['type'] != 'node' or e['id'] in on_way:
                continue
            nx_, ny_ = fr.xy(e['lat'], e['lon'])
            if len(allway) and point_seg(float(nx_), float(ny_), allway)[0].min() <= 3.0:
                continue
            t = e.get('tags', {})
            if t.get('crossing') == 'unmarked' or t.get('crossing:markings') == 'no':
                continue
            perp_unit(f"osm:node/{e['id']}", e['lat'], e['lon'])
    return units


def match_labels(labels, units, fr):
    """Unit id (or None) for each label: nearest unit segment within MATCH_M."""
    segs, owner = [], []
    for uid, s in units:
        segs.append(s)
        owner += [uid] * len(s)
    seg = np.vstack(segs)
    owner = np.array(owner, dtype=object)
    tree = cKDTree(np.column_stack([(seg[:, 0] + seg[:, 2]) / 2, (seg[:, 1] + seg[:, 3]) / 2]))
    x, y = fr.xy(labels['lat'], labels['lng'])
    out = []
    for px, py in zip(x, y):
        idx = tree.query_ball_point([px, py], MATCH_M + GT_HALF_LEN_M + 15)
        if not idx:
            out.append(None)
            continue
        d, _u = point_seg(px, py, seg[idx])
        j = int(np.argmin(d))
        out.append(owner[idx[j]] if d[j] <= MATCH_M else None)
    return out


def leg_keys(labels, ints, streets, streets_idx, fr, attach_thresh=None):
    """(key, s) per label: key = ('node', id, edge) or ('mid', edge); s = metres along the leg."""
    nodes = {}
    for r in ints.itertuples(index=False):
        if bool(r.grade_separated):
            continue
        eids = [int(v) for v in json.loads(r.street_edge_ids)]
        nodes[int(r.intersection_id)] = ({'lat': r.lat, 'lng': r.lng},
                                         leg_bearings(r.lat, r.lng, eids, streets))
    nid = np.array(list(nodes))
    nx, ny = fr.xy([nodes[i][0]['lat'] for i in nid], [nodes[i][0]['lng'] for i in nid])
    ntree = cKDTree(np.column_stack([nx, ny]))
    x, y = fr.xy(labels['lat'], labels['lng'])
    rows = []
    for k, (px, py) in enumerate(zip(x, y)):
        d, j = ntree.query([px, py])
        if d <= NODE_RADIUS_M and nodes[int(nid[j])][1]:
            node, legs = nodes[int(nid[j])]
            lat, lng = labels['lat'].iat[k], labels['lng'].iat[k]
            b = math.atan2(*reversed([float(v) for v in enu(node['lat'], node['lng'], lat, lng)]))
            ranked = sorted(legs.items(), key=lambda kv: angdiff(b, kv[1]))
            cands = []
            for e, be in ranked[:2]:
                a = assign_leg(node, {e: be}, lat, lng)
                cands.append((('node', int(nid[j]), e), a[2]))
            margin = (math.degrees(angdiff(b, ranked[1][1]) - angdiff(b, ranked[0][1]))
                      if len(ranked) > 1 else 180.0)
            rows.append({'cands': cands, 'margin': margin})
        else:
            i, _d, u = streets_idx.nearest(px, py)
            sg = streets_idx.seg[i]
            s = sg[5] + u * math.hypot(sg[2] - sg[0], sg[3] - sg[1])
            rows.append({'cands': [(('mid', int(sg[4])), s)], 'margin': 180.0})
    keys = [r['cands'][0] for r in rows]
    if attach_thresh is not None:
        conf = defaultdict(list)
        for r in rows:
            if r['margin'] >= LEG_MARGIN_DEG:
                conf[r['cands'][0][0]].append(r['cands'][0][1])
        for k, r in enumerate(rows):
            if r['margin'] >= LEG_MARGIN_DEG or len(r['cands']) < 2:
                continue
            best = None
            for key, s in r['cands']:
                if conf.get(key):
                    gap = min(abs(s - v) for v in conf[key])
                    if gap <= attach_thresh and (best is None or gap < best[0]):
                        best = (gap, key, s)
            if best:
                keys[k] = (best[1], best[2])
    return keys


def leg_partition(labels, keys, thresh):
    """Complete linkage on |delta s| within each leg key, same-(user, pano) cannot-link."""
    out = np.zeros(len(labels), dtype=int)
    by = defaultdict(list)
    for i, (key, _s) in enumerate(keys):
        by[key].append(i)
    nxt = 1
    users, panos = labels['user_id'].to_numpy(), labels['pano_id'].to_numpy()
    for idx in by.values():
        idx = np.array(idx)
        if len(idx) == 1:
            out[idx] = nxt
            nxt += 1
            continue
        s = np.array([keys[i][1] for i in idx])
        d = np.abs(s[:, None] - s[None, :])
        same = (users[idx][:, None] == users[idx][None, :]) & (panos[idx][:, None] == panos[idx][None, :])
        d = np.where(same, BIG, d)
        np.fill_diagonal(d, 0)
        cl = fcluster(linkage(squareform(d, checks=False), 'complete'), t=thresh, criterion='distance')
        out[idx] = cl + nxt
        nxt += int(cl.max()) + 1
    return out


def ps_arm(labels, keys, thresh_km, exempt_ds=None, cannot_link=True):
    """The server's rule (per region, complete linkage over haversine) with a changed cannot-link:
    cannot_link=False drops it; exempt_ds lifts it for a same-(user, pano) pair whose two labels
    share a leg key and lie within exempt_ds metres along it (one crossing labelled twice)."""
    from haversine import haversine_vector
    lab = labels.copy()
    lab['_key'] = [repr(k[0]) for k in keys]
    lab['_s'] = [k[1] for k in keys]

    def lk(sub):
        pts = sub[['lat', 'lng']].to_numpy(dtype=float)
        dist = np.asarray(haversine_vector(pts, pts, comb=True), dtype=float)
        if cannot_link:
            u, p = sub['user_id'].to_numpy(), sub['pano_id'].to_numpy()
            same = (u[:, None] == u[None, :]) & (p[:, None] == p[None, :])
            if exempt_ds is not None:
                k, sv = sub['_key'].to_numpy(), sub['_s'].to_numpy(dtype=float)
                same &= ~((k[:, None] == k[None, :]) & (np.abs(sv[:, None] - sv[None, :]) <= exempt_ds))
            dist = np.where(same, BIG, dist)
        np.fill_diagonal(dist, 0.0)
        return linkage(squareform(dist, checks=False), method='complete')

    orig = epc.ps_linkage
    epc.ps_linkage = lk
    try:
        return epc.ps_partition(lab, [thresh_km])[thresh_km]
    finally:
        epc.ps_linkage = orig


def score(assign, unit):
    """Membership scores over labels with a unit."""
    a = np.asarray(assign)
    mask = np.array([u is not None for u in unit])
    a, u = a[mask], np.array([x for x in unit if x is not None], dtype=object)
    by_unit, by_clu = defaultdict(set), defaultdict(set)
    for ci, ui in zip(a, u):
        by_unit[ui].add(ci)
        by_clu[ci].add(ui)
    unit_n = pd.Series(u).value_counts()
    clu_n = pd.Series(a).value_counts()
    u_multi = [k for k, n in unit_n.items() if n >= 2]
    c_multi = [k for k, n in clu_n.items() if n >= 2]
    split = sum(len(by_unit[k]) >= 2 for k in u_multi)
    merge = sum(len(by_clu[k]) >= 2 for k in c_multi)
    # B-cubed
    pair = pd.DataFrame({'c': a, 'u': u})
    cu = pair.groupby(['c', 'u']).size()
    cn, un = pair.groupby('c').size(), pair.groupby('u').size()
    prec = float(np.mean([cu[(c, x)] / cn[c] for c, x in zip(a, u)]))
    rec = float(np.mean([cu[(c, x)] / un[x] for c, x in zip(a, u)]))
    return {'matched_labels': int(mask.sum()), 'units': len(by_unit), 'clusters_touching_units': len(by_clu),
            'split': f'{split}/{len(u_multi)}', 'split_rate': round(split / len(u_multi), 3),
            'merge': f'{merge}/{len(c_multi)}', 'merge_rate': round(merge / len(c_multi), 3),
            'clusters_per_unit': round(len(set(zip(a, u))) / len(by_unit), 3),
            'bcubed_p': round(prec, 3), 'bcubed_r': round(rec, 3),
            'bcubed_f1': round(2 * prec * rec / (prec + rec), 3)}


def cmd_step2(city_dir, kind, gt_path, out):
    city = os.path.basename(os.path.normpath(city_dir))
    labels, clu, _dropped = load_pair(city_dir, 'Crosswalk', city)
    ints = pd.read_csv(data_path(city_dir, 'int.csv'))
    streets = load_streets(data_path(city_dir, 'streets.geojson'))
    fr = Frame(float(labels['lat'].mean()), float(labels['lng'].mean()))
    sidx = SegIndex(segments_of(streets, fr))
    units = gt_units(kind, gt_path, sidx, fr)
    unit = match_labels(labels, units, fr)
    res = {'city': city, 'gt': kind, 'gt_units': len(units), 'labels': len(labels),
           'labels_matched': sum(u is not None for u in unit), 'match_m': MATCH_M, 'arms': {}}

    served = {lid: i for i, ms in enumerate(clu['members']) for lid in ms}
    arms = {'deployed': np.array([served[lid] for lid in labels['label_id']])}
    arms['ps_15m'] = epc.ps_partition(labels, [0.015])[0.015]
    keys = leg_keys(labels, ints, streets, sidx, fr)
    arms['ps_noCL'] = ps_arm(labels, keys, 0.01, cannot_link=False)
    for ds in (4.0, 6.0, 8.0):
        arms[f'ps_legCL_{ds:g}'] = ps_arm(labels, keys, 0.01, exempt_ds=ds)
    for t in LEG_THRESHOLDS_M:
        arms[f'leg_{t:g}'] = leg_partition(labels, keys, t)
        keysA = leg_keys(labels, ints, streets, sidx, fr, attach_thresh=t)
        arms[f'legA_{t:g}'] = leg_partition(labels, keysA, t)
    for name, a in arms.items():
        r = score(a, unit)
        r['clusters_total'] = int(len(set(a)))
        res['arms'][name] = r
        print(f"{city:12s} {name:10s} clusters {r['clusters_total']:5d}  split {r['split']:>9s} ({r['split_rate']:.3f})"
              f"  merge {r['merge']:>8s} ({r['merge_rate']:.3f})  B3 P/R/F1 {r['bcubed_p']}/{r['bcubed_r']}/{r['bcubed_f1']}",
              flush=True)
    res['labels_matched_share'] = round(res['labels_matched'] / len(labels), 3)

    # Why crosswalks split. Deployed: does the split unit hold two labels one person placed from
    # one pano (which the cannot-link forces apart)? Along the leg (8 m): were the unit's labels
    # given different leg keys (leg assignment), or one key (cannot-link or chaining)?
    by_unit = defaultdict(list)
    for i, u in enumerate(unit):
        if u is not None:
            by_unit[u].append(i)
    cause = Counter()
    for idx in by_unit.values():
        if len(idx) >= 2 and len({arms['deployed'][i] for i in idx}) >= 2:
            cause['deployed_split_units'] += 1
            cause['deployed_with_same_user_pano_pair'] += bool(
                labels.iloc[idx].duplicated(['user_id', 'pano_id']).any())
        if len(idx) >= 2 and len({arms['leg_8'][i] for i in idx}) >= 2:
            cause['leg_8_split_units'] += 1
            ks = {keys[i][0] for i in idx}
            if len(ks) == 1:
                cause['leg_8_one_leg_key'] += 1
            elif {k[0] for k in ks} != {'node'}:
                cause['leg_8_keys_node_and_mid_block'] += 1
            elif len({k[1] for k in ks}) == 1:
                cause['leg_8_keys_same_node_different_leg'] += 1
            else:
                cause['leg_8_keys_different_nodes'] += 1
    res['split_cause'] = dict(sorted(cause.items()))

    # The counterfactual that settles how much the cannot-link causes: split crosswalks under the
    # deployed clusters vs the same rule without the cannot-link, and how many of the latter
    # still have labels more than 10 m apart (which no 10 m complete-linkage rule can join).
    x, y = fr.xy(labels['lat'], labels['lng'])

    def split_units(a):
        return {u for u, idx in by_unit.items() if len(idx) >= 2 and len({a[i] for i in idx}) >= 2}

    def spread(idx):
        return max(math.hypot(x[i] - x[j], y[i] - y[j]) for k, i in enumerate(idx) for j in idx[k + 1:])

    dep, nocl = split_units(arms['deployed']), split_units(arms['ps_noCL'])
    res['no_cannot_link_counterfactual'] = {
        'deployed_split_units': len(dep), 'no_cannot_link_split_units': len(nocl),
        'fixed_by_dropping_cannot_link': len(dep - nocl), 'newly_split': len(nocl - dep),
        'still_split_with_labels_over_10m_apart': sum(spread(by_unit[u]) > 10.0 for u in nocl)}
    # Same-(user, pano) pairs of matched labels: one crosswalk, or two? (Inventory-based, so it
    # does not lean on leg assignment, unlike step1's same_user_pano_pairs.)
    same = diff = 0
    for _k, g in labels.assign(_u=unit).dropna(subset=['_u']).groupby(['user_id', 'pano_id']):
        us = g['_u'].tolist()
        for k, a in enumerate(us):
            for b in us[k + 1:]:
                same += a == b
                diff += a != b
    res['same_user_pano_pairs_by_unit'] = {'same_crosswalk': same, 'different_crosswalks': diff}

    if kind == 'sdot':
        # Robustness: match each label to the nearest SDOT point within 12 m instead of to the
        # perpendicular segment drawn through it (which can pick the wrong street at a corner).
        pts = np.array([seg[0] for _uid, seg in units])         # SDOT units are one segment each
        mids = np.column_stack([(pts[:, 0] + pts[:, 2]) / 2, (pts[:, 1] + pts[:, 3]) / 2])
        x, y = fr.xy(labels['lat'], labels['lng'])
        dd, j = cKDTree(mids).query(np.column_stack([x, y]))
        unit_pt = [units[k][0] if v <= 12.0 else None for v, k in zip(dd, j)]
        res['point_gt_12m'] = {n: {k: score(arms[n], unit_pt)[k] for k in
                                   ('split', 'split_rate', 'merge', 'merge_rate', 'bcubed_f1')}
                               for n in ('deployed', 'ps_legCL_6', 'ps_15m', 'leg_8')}
    write_json(res, out)
    print(json.dumps({k: v for k, v in res.items() if k != 'arms'}))


# ---------------------------------------------------------------- AI Crosswalk under the server's rule


STATIC_XY = 0.015
STATIC_MIN_OTHERS = 3
STATIC_MIN_DIST_M = 15.0


def load_ai(results):
    spec = registry.SPECS[registry.CROSSWALK]
    rows, panos = [], {}
    with topen(results) as fh:
        for line in fh:
            r = json.loads(line)
            p = r['pano']
            panos[p['panorama_id']] = p
            for d in registry.detections_of_type(r, registry.CROSSWALK):
                if d['confidence'] < spec.operational_confidence or on_camera_rig(d['y_normalized']):
                    continue
                if beyond_range_gate(d['y_normalized'], spec.min_depression_deg):
                    continue
                rows.append({'pano_id': p['panorama_id'], 'seq': p.get('sequence_id'),
                             'plat': p['lat'], 'plng': p['lng'],
                             'x': d['x_normalized'], 'y': d['y_normalized'], 'conf': d['confidence']})
    return pd.DataFrame(rows), panos


def static_mask(df):
    """True where a detection repeats in image position across >= 3 other panos of its sequence
    that are >= 15 m away."""
    out = np.zeros(len(df), bool)
    for _seq, g in df.groupby('seq'):
        if g['pano_id'].nunique() < STATIC_MIN_OTHERS + 1:
            continue
        idx = g.index.to_numpy()
        xy = g[['x', 'y']].to_numpy()
        tree = cKDTree(xy)
        lat, lng, pid = g['plat'].to_numpy(), g['plng'].to_numpy(), g['pano_id'].to_numpy()
        for k, nb in enumerate(tree.query_ball_point(xy, STATIC_XY, p=np.inf)):
            far = {pid[j] for j in nb if pid[j] != pid[k] and geo.haversine_m(lat[k], lng[k], lat[j], lng[j])
                   >= STATIC_MIN_DIST_M}
            out[idx[k]] = len(far) >= STATIC_MIN_OTHERS
    return out


def group_per_pano(df, max_m):
    """One row per group of a pano's detections: complete linkage on ground position cut at
    max_m (None = the whole pano is one group), placed at the group's centroid."""
    out = []
    for _pid, g in df.groupby('pano_id', sort=False):
        a = (np.ones(len(g), int) if max_m is None or len(g) == 1 else
             fcluster(linkage(g[['mx', 'my']].to_numpy(), 'complete'), max_m, 'distance'))
        for k in np.unique(a):
            m = g[a == k]
            out.append(m.iloc[0].to_dict() | {c: m[c].mean() for c in ('lat', 'lng', 'mx', 'my')})
    return pd.DataFrame(out).reset_index(drop=True)


def cmd_ai(results, city_dir, out, static_filter=False, placement='labeler'):
    """placement: 'labeler' = geo.detection_ground_point, flat at 2.6 m, rays beyond 25 m dropped;
    'ps' = ps_placement.label_latlng, the server's own toLatLng at its pixel (what PS would store)."""
    df, panos = load_ai(results)
    res = {'panos': len(panos), 'kept_detections': len(df), 'placement': placement}
    # Off by default: send_to_ps.py does not apply it, and in Richmond it is wrong (17 of 29 rated
    # static cards were crosswalks, scored 2026-12-08). The published numbers have it off.
    st = static_mask(df) if static_filter else np.zeros(len(df), bool)
    res['static_filter'] = bool(static_filter)
    res['static_dropped'] = int(st.sum())
    df = df[~st].reset_index(drop=True)

    pts = []
    for r in df.itertuples(index=False):
        p = panos[r.pano_id]
        if placement == 'ps':
            px, py = ps_pixel(r.x, r.y, p['width'], p['height'])
            pts.append(ps_placement.label_latlng(p['lat'], p['lng'], px, py, p['width'], p['height'],
                                                 p['camera_heading']))
            continue
        g = geo.detection_ground_point(geo.pano_pose(p), r.x, r.y, apply_pose=False)
        pts.append((g.lat, g.lng) if g else (np.nan, np.nan))
    df['lat'], df['lng'] = zip(*pts)
    df = df[df['lat'].notna()].reset_index(drop=True)
    res['placed'] = len(df)

    per = df.groupby('pano_id').size()
    res['panos_with_detection'] = int(len(per))
    res['detections_per_pano'] = {int(k): int(v) for k, v in sorted(Counter(np.minimum(per.values, 6)).items())}
    fr = Frame(float(df['lat'].mean()), float(df['lng'].mean()))
    x, y = fr.xy(df['lat'], df['lng'])
    df['mx'], df['my'] = x, y
    dists, seam = [], 0
    for _pid, g in df.groupby('pano_id'):
        if len(g) < 2:
            continue
        v = g[['mx', 'my', 'x']].to_numpy()
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                dists.append(math.hypot(v[i, 0] - v[j, 0], v[i, 1] - v[j, 1]))
                xa, xb = sorted((v[i, 2], v[j, 2]))
                seam += xa < 0.03 and xb > 0.97
    dists = np.array(dists)
    res['same_pano_pairs'] = len(dists)
    res['same_pano_pair_dist_quantiles'] = quantiles(dists)
    res['same_pano_pairs_within_5m'] = round(float((dists <= 5).mean()), 3)
    res['same_pano_pairs_within_10m'] = round(float((dists <= 10).mean()), 3)
    res['seam_pairs'] = int(seam)

    # How continuous is the field? For each detection, the number of OTHER panos with a detection
    # within 5 m. A near-continuous band (most detections supported by 2+ other panos) is cut into
    # pieces by any 10 m complete-linkage rule, whatever the points are.
    tree = cKDTree(df[['mx', 'my']].to_numpy())
    pid = df['pano_id'].to_numpy()
    supp = np.array([len({pid[k] for k in nb}) - 1 for nb in tree.query_ball_point(df[['mx', 'my']].to_numpy(), 5.0)])
    res['other_panos_within_5m'] = {'none': round(float((supp == 0).mean()), 3),
                                    'two_or_more': round(float((supp >= 2).mean()), 3)}

    # Server rule vs no cannot-link, the server rule after grouping each pano's detections (#210's
    # proposal), and two detector-free CONTROLS: one point at each camera position. The controls show
    # how much of "more clusters than legs" any dense set of points scores under this rule.
    # one_per_pano merges ALL of a pano's detections into one point: an extreme, not a usable rule
    # and not a floor (a pano at a 4-way intersection can see four crosswalks). One AI user.
    def as_labels(d):
        return pd.DataFrame({'label_id': np.arange(len(d)), 'user_id': 'AI', 'pano_id': d['pano_id'].values,
                             'lat': d['lat'].values, 'lng': d['lng'].values, 'region_id': 0})
    lab = as_labels(df)
    ints = pd.read_csv(data_path(city_dir, 'int.csv'))
    ints = ints[~ints['grade_separated'].astype(bool)].reset_index(drop=True)
    ix, iy = fr.xy(ints['lat'], ints['lng'])
    itree = cKDTree(np.column_stack([ix, iy]))
    deg = ints['degree'].to_numpy()
    # "Simple" node: degree 3-5 and no other node within 30 m (not a split junction or roundabout ring).
    nn = itree.query(np.column_stack([ix, iy]), k=2)[0][:, 1]
    simple = (nn > SIMPLE_NODE_ISOLATION_M) & (deg >= 3) & (deg <= 5)
    res['nodes'] = int(len(ints))
    res['simple_nodes'] = int(simple.sum())
    arms = {'server_rule': (df, run_partition(lab)), 'no_cannot_link': (df, run_partition(lab, cannot_link=False))}
    for name, m in (('per_pano_5m', 5.0), ('per_pano_10m', 10.0), ('one_per_pano', None)):
        g = group_per_pano(df, m)
        arms[name] = (g, run_partition(as_labels(g)))

    def camera_points(ids):
        cp = pd.DataFrame([(i, panos[i]['lat'], panos[i]['lng']) for i in ids], columns=['pano_id', 'lat', 'lng'])
        cp['mx'], cp['my'] = fr.xy(cp['lat'], cp['lng'])
        return cp
    for name, ids in (('control_camera_panos_with_detection', sorted(df['pano_id'].unique())),
                      ('control_camera_all_panos', sorted(panos))):
        cp = camera_points(ids)
        arms[name] = (cp, run_partition(as_labels(cp)))
    res['arms'] = {}
    for name, (d_, a) in arms.items():
        c = pd.DataFrame({'a': a, 'x': d_['mx'].values, 'y': d_['my'].values}).groupby('a').mean()
        d, j = itree.query(c[['x', 'y']].to_numpy())
        att = pd.Series(j[d <= NODE_RADIUS_M]).value_counts()
        over = int(sum(n > deg[k] for k, n in att.items()))
        att_s = att[simple[att.index]]
        over_s = int(sum(n > deg[k] for k, n in att_s.items()))
        res['arms'][name] = {'labels': int(len(d_)), 'clusters': int(len(c)), 'intersections_with_crosswalk': int(len(att)),
                             'more_clusters_than_legs': over,
                             'share': round(over / len(att), 3) if len(att) else None,
                             'clusters_per_leg_median': round(float(np.median(att.values / deg[att.index])), 2),
                             'simple_nodes_share': round(over_s / len(att_s), 3) if len(att_s) else None}
    write_json(res, out)




# ---------------------------------------------------------------- figures
FIG = os.path.dirname(DATA)
ARMS = (('deployed', 'deployed (10 m)'), ('ps_15m', 'same rule, 15 m'), ('ps_noCL', 'no cannot-link'),
        ('ps_legCL_6', 'cannot-link lifted\non one leg, 6 m'), ('leg_8', 'along the leg, 8 m'))
COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac')   # dataviz slots 1-5, validated
MARKERS = ('o', 's', '^', 'D', 'v')
INK, INK2, GRID = '#1a1a1a', '#5c5c5c', '#e3e3e3'
# Label offsets (points) per city and arm, set by eye so no two labels collide.
LABEL_AT = {'seattle': {'deployed': (2, -14, 'left'), 'ps_15m': (8, -4, 'left'), 'ps_noCL': (8, -4, 'left'),
                        'ps_legCL_6': (-9, 6, 'right'), 'leg_8': (6, 8, 'left')},
            'teaneck': {'deployed': (8, 0, 'left'), 'ps_15m': (0, 9, 'center'), 'ps_noCL': (-8, 6, 'right'),
                        'ps_legCL_6': (8, -12, 'left'), 'leg_8': (0, 9, 'center')}}
CITY_NAMES = {'columbus-oh': 'Columbus, OH', 'oradell-nj': 'Oradell, NJ', 'seattle-wa': 'Seattle, WA',
              'teaneck-nj': 'Teaneck, NJ', 'burnaby': 'Burnaby, BC'}


def _save(fig, stem):
    """PNG 200 dpi + SVG, with no timestamps, so a re-run is byte-identical."""
    import matplotlib
    matplotlib.rcParams['svg.hashsalt'] = 'clustering-per-type'
    fig.savefig(os.path.join(FIG, stem + '.png'), dpi=200, metadata={'Software': None})
    fig.savefig(os.path.join(FIG, stem + '.svg'), metadata={'Date': None, 'Creator': None})
    print('wrote', stem, flush=True)


def cmd_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res = os.path.join(DATA, 'results')
    load = lambda n: json.load(open(os.path.join(res, n), encoding='utf-8'))  # noqa: E731
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'font.family': 'DejaVu Sans'})

    # Figure 1: split vs merge per arm, against each city's inventory.
    rows = []
    for city, name in (('seattle', 'Seattle vs SDOT marked crosswalks'), ('teaneck', 'Teaneck vs OSM crossings')):
        r = load(f'step2_{city}.json')
        for key, label in ARMS:
            a = r['arms'][key]
            rows.append({'city': city, 'arm': key, 'split_rate': a['split_rate'], 'split': a['split'],
                         'merge_rate': a['merge_rate'], 'merge': a['merge'], 'bcubed_f1': a['bcubed_f1'],
                         'panel': name})
    df = pd.DataFrame(rows)
    df.drop(columns='panel').to_csv(os.path.join(DATA, 'fig_split_merge.csv'), index=False, lineterminator='\n')
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, (city, g) in zip(axes, df.groupby('city', sort=False)):
        base = g[g['arm'] == 'deployed'].iloc[0]
        ax.axvline(base['split_rate'] / 2, color=INK2, lw=1, ls='--')
        bar_y, bar_va = (0.004, 'bottom') if city == 'seattle' else (0.196, 'top')   # empty corners
        ax.text(base['split_rate'] / 2, bar_y, ' adoption bar:\n half the deployed split', color=INK2,
                fontsize=8, va=bar_va, ha='left')
        for (key, label), c, m in zip(ARMS, COLORS, MARKERS):
            a = g[g['arm'] == key].iloc[0]
            ax.scatter(a['split_rate'], a['merge_rate'], s=60, color=c, marker=m, edgecolor='white',
                       linewidth=1.5, zorder=3, label=label.replace('\n', ' '))
            dx, dy, ha = LABEL_AT[city][key]
            ax.annotate(label, (a['split_rate'], a['merge_rate']), xytext=(dx, dy), ha=ha, va='center',
                        textcoords='offset points', fontsize=7.5, color=INK, linespacing=1.0)
        ax.set_title(g['panel'].iloc[0], fontsize=9.5, color=INK, loc='left')
        ax.set_xlim(0, 0.40)
        ax.set_ylim(0, 0.20)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel('split: share of mapped crosswalks in 2+ clusters')
    axes[0].set_ylabel('merge: share of clusters spanning 2+ crosswalks')
    fig.suptitle('No arm halves the deployed split rate; clustering along the leg splits more '
                 '(lower-left is better)', x=0.01, ha='left', fontsize=10, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False,
               fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    _save(fig, 'split_merge')
    plt.close(fig)

    # Figure 2: intersections with more Crosswalk clusters than legs: human cities, the AI run, and
    # detector-free controls (one point per camera position) that show the measure saturating.
    s1, ai = load('step1.json'), load('ai_richmond.json')
    rows = []
    for city in ('columbus-oh', 'oradell-nj', 'seattle-wa', 'teaneck-nj', 'burnaby'):
        c = s1[city]['Crosswalk']
        rows.append({'who': f'{CITY_NAMES[city]}, human labels', 'kind': 'human', 'share': c['share_more_than_legs'],
                     'over': c['intersections_more_crosswalks_than_legs'], 'of': c['intersections_with_crosswalk'],
                     'per_leg_median': c['crosswalk_clusters_per_leg_quantiles']['50']})
    for arm, label, kind in (
            ('control_camera_panos_with_detection', 'control: a point at each camera with a detection', 'control'),
            ('control_camera_all_panos', 'control: a point at every camera position', 'control'),
            ('one_per_pano', "AI, all of a pano's detections merged to one point", 'AI'),
            ('per_pano_10m', "AI, each pano's detections grouped at 10 m", 'AI'),
            ('no_cannot_link', 'AI, server rule without cannot-link', 'AI'),
            ('server_rule', 'AI, server rule as deployed', 'AI')):
        a = ai['arms'][arm]
        rows.append({'who': label, 'kind': kind, 'share': a['share'], 'over': a['more_clusters_than_legs'],
                     'of': a['intersections_with_crosswalk'], 'per_leg_median': a['clusters_per_leg_median']})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, 'fig_over_legs.csv'), index=False, lineterminator='\n')
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ypos = np.arange(len(df))[::-1]
    color = {'human': COLORS[0], 'AI': COLORS[1], 'control': COLORS[2]}
    legend = {'human': 'human labels (live)', 'AI': 'AI Crosswalk run, Richmond (unsent)',
              'control': 'control: no detector, Richmond cameras'}
    for y, r in zip(ypos, df.itertuples(index=False)):
        ax.barh(y, r.share, height=0.62, color=color[r.kind], edgecolor='white', linewidth=2, label=legend[r.kind])
        ax.text(r.share + 0.01, y, f'{r.share:.0%}  ({r.over} of {r.of}; median {r.per_leg_median:g} per leg)',
                va='center', fontsize=7.5, color=INK)
    ax.set_yticks(ypos, df['who'])
    ax.set_xlim(0, 1.45)
    ax.set_xticks(np.linspace(0, 1, 6))   # room for the value labels, no tick past 100%
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel('intersections with a Crosswalk cluster that have more Crosswalk clusters than legs')
    h, lab = ax.get_legend_handles_labels()
    keep = {lab_: h_ for h_, lab_ in zip(h, lab)}
    ax.legend(keep.values(), keep.keys(), loc='upper right', frameon=False, fontsize=8)
    ctrl = df[df['kind'] == 'control']['share']
    fig.suptitle(f"Points at camera positions alone score {ctrl.min():.0%}–{ctrl.max():.0%}: the share "
                 "saturates with label density; clusters per leg still separate the AI run",
                 x=0.01, ha='left', fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, 'over_legs')
    plt.close(fig)


# ---------------------------------------------------------------- CLI
def cmd_all():
    pulls, res = os.path.join(DATA, 'pulls'), os.path.join(DATA, 'results')
    cmd_step1(pulls, os.path.join(res, 'step1.json'), STEP1_CITIES)
    cmd_step2(os.path.join(pulls, 'seattle-wa'), 'sdot',
              data_path(os.path.join(pulls, 'seattle-wa'), 'gt_sdot.geojson'),
              os.path.join(res, 'step2_seattle.json'))
    cmd_step2(os.path.join(pulls, 'teaneck-nj'), 'osm',
              data_path(os.path.join(pulls, 'teaneck-nj'), 'gt_osm.json'),
              os.path.join(res, 'step2_teaneck.json'))
    ai, rva = os.path.join(DATA, 'ai', 'richmond_crosswalk_results.jsonl.gz'), os.path.join(pulls, 'richmond-va')
    cmd_ai(ai, rva, os.path.join(res, 'ai_richmond.json'))
    cmd_ai(ai, rva, os.path.join(res, 'ai_richmond_ps_placement.json'), placement='ps')
    cmd_ai(ai, rva, os.path.join(res, 'ai_richmond_static_filter.json'), static_filter=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('all', help='every published number, from the committed data')
    sub.add_parser('figures', help='the figures, from data/results (no network, seconds)')
    p = sub.add_parser('step1', help="today's damage on human labels")
    p.add_argument('pulls_dir')
    p.add_argument('out')
    p.add_argument('cities', nargs='*')
    p = sub.add_parser('step2', help='Crosswalk arms vs an inventory')
    p.add_argument('city_dir')
    p.add_argument('kind', choices=('sdot', 'osm'))
    p.add_argument('gt_file')
    p.add_argument('out')
    p = sub.add_parser('ai', help="an AI Crosswalk run under the server's rule")
    p.add_argument('results')
    p.add_argument('city_dir')
    p.add_argument('out')
    p.add_argument('--static-filter', action='store_true',
                   help='drop detections at the same x, y in >= 3 other panos of the sequence')
    p.add_argument('--placement', choices=('labeler', 'ps'), default='labeler',
                   help="labeler: flat raycast at 2.6 m (default); ps: the server's own toLatLng")
    a = ap.parse_args(argv)
    if a.cmd == 'all':
        cmd_all()
    elif a.cmd == 'figures':
        cmd_figures()
    elif a.cmd == 'step1':
        cmd_step1(a.pulls_dir, a.out, a.cities)
    elif a.cmd == 'step2':
        cmd_step2(a.city_dir, a.kind, a.gt_file, a.out)
    else:
        cmd_ai(a.results, a.city_dir, a.out, a.static_filter, a.placement)


if __name__ == '__main__':
    main()
