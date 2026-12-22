"""One label per crosswalk, with an intersection's labels on ONE shared pano: does it recover the
crosswalks Project Sidewalk's 10 m clustering merges today? (issues #210, #228)

The server never merges two labels of the same (user, pano), but it does merge labels of
neighbouring crosswalks seen from different panos. Arms, all put through the server's own rule
(eval_ps_clustering.ps_partition, Crosswalk 10 m) as one AI user:

  A  today: every sendable detection (conf >= 0.23, rig mask, 5.625 deg gate) is a label
  B  each pano's detections grouped first, one label per group
  C  detections grouped ACROSS panos into crossings; each intersection's crossings are emitted
     from one shared pano (more only when no single pano can hold them all)
  D  C's crossings, each emitted from its own best pano (isolates the shared-pano effect)
  O  oracle ceiling: crossings with any sendable detection placed within the match radius

Truth is each city's official crosswalk inventory (centroids). Scored crossings have at least 3
panos within 15 m. A hit is a cluster centre within 5 m, matched one to one against the WHOLE
inventory (so a cluster on an unscored crossing is neither a hit nor an error). Inventories have
gaps, so unmatched clusters compare arms and are not false positives.

Usage (paths under --root: data/ as copied from klone, outputs beside it):
    python scripts/crosswalk_shared_pano.py check --root DIR [--ps-script label_clustering.py]
    python scripts/crosswalk_shared_pano.py tune  --root DIR     # dev; writes settings_frozen.json
    python scripts/crosswalk_shared_pano.py dev   --root DIR     # arms + arm-A loss breakdown
    python scripts/crosswalk_shared_pano.py test  --root DIR     # once; refuses a second run

Needs pandas, scipy, haversine and shapely (analysis extras, not in requirements.txt).
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, squareform

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import eval_ps_clustering as epc  # noqa: E402
import geo  # noqa: E402
import ps_placement  # noqa: E402
from detectors import beyond_range_gate, on_camera_rig, ps_pixel, registry  # noqa: E402

SPEC = registry.spec_for(registry.CROSSWALK)
DEV = ('dc', 'arlington_va')
TEST = ('boston_ma', 'fairfax_tysons_va', 'philadelphia_pa')
PS_KM = 0.010                  # label_clustering.py THRESHOLDS['Crosswalk']
SCORE_PANOS, SCORE_PANO_M = 3, 15.0
RADII_M = (4.0, 5.0, 8.0)
PRIMARY_M = 5.0
INTERSECTION_M = 25.0          # bootstrap unit: single linkage of inventory crossings
VIEW_M = (6.0, 15.0)           # the plan's best-view window
VIEW_IDEAL_M = 10.0
# The ranges at which the server can place a sendable label: rig mask to range gate.
EMIT_M = (ps_placement.estimate_distance_m(49.0), ps_placement.estimate_distance_m(5.625))
FAR = 1e6                      # cannot-link distance: finite, so average linkage stays defined
DISPLACE_M = 20.0              # the chance control's offset
N_BOOT, SEED = 10000, 228


# ---------------------------------------------------------------- data

def sendable(det):
    """Whether production would send this [x, y, conf] detection (send_to_ps.transform_record,
    without the later Vistas send gate, which the plan leaves out)."""
    _x, y, conf = det
    return (conf >= SPEC.operational_confidence and not on_camera_rig(y)
            and not beyond_range_gate(y, SPEC.min_depression_deg))


def ps_place(pano, px, py):
    return ps_placement.label_latlng(pano['lat'], pano['lng'], px, py, pano['width'],
                                     pano['height'], pano['camera_heading'])


class Area:
    """One city: panos, sendable detections (server-placed and flat-2.6 m), inventory, scored set."""

    def __init__(self, name, panos, dets, inventory):
        self.name, self.panos = name, panos
        self.frame = geo.LocalFrame(float(np.mean([p['lat'] for p in panos])),
                                    float(np.mean([p['lng'] for p in panos])))
        self.pano_xy = self.xy([p['lat'] for p in panos], [p['lng'] for p in panos])
        self.pano_tree = cKDTree(self.pano_xy)
        rows = []
        self.unsent = []        # (pano row, x, y, conf) of detections a filter held back
        for i, p in enumerate(panos):
            for x, y, conf in dets.get(p['panorama_id'], []):
                if not sendable((x, y, conf)):
                    self.unsent.append((i, x, y, conf))
                    continue
                px, py = ps_pixel(x, y, p['width'], p['height'])
                lat, lng = ps_place(p, px, py)
                rows.append((i, p['panorama_id'], x, y, conf, px, py, lat, lng))
        self.sent = pd.DataFrame(rows, columns=['pano', 'pano_id', 'x', 'y', 'conf', 'pano_x',
                                                'pano_y', 'lat', 'lng'])
        self.sent_xy = self.xy(self.sent['lat'], self.sent['lng'])
        self.flat_xy = self._flat_xy()
        self.inv_xy = self.xy([a for a, _b in inventory], [b for _a, b in inventory])
        near = self.pano_tree.query_ball_point(self.inv_xy, SCORE_PANO_M)
        self.scored = np.array([len(v) >= SCORE_PANOS for v in near], dtype=bool)
        self.intersection = single_linkage(self.inv_xy, INTERSECTION_M)

    def xy(self, lat, lng):
        e, n = self.frame.to_enu(np.asarray(lat, float), np.asarray(lng, float))
        return np.column_stack([e, n])

    def _flat_xy(self):
        """Positions by a flat raycast at geo's 2.6 m (30 m cap: the gate row reaches 26.4 m)."""
        out = []
        for r in self.sent.itertuples(index=False):
            g = geo.detection_ground_point(geo.pano_pose(self.panos[r.pano]), r.x, r.y,
                                           max_range_m=30.0, apply_pose=False)
            out.append((g.lat, g.lng))
        a = np.array(out, float).reshape(-1, 2)
        return self.xy(a[:, 0], a[:, 1])


def single_linkage(xy, radius_m):
    """Component id per point, joining every pair within radius_m."""
    n = len(xy)
    if n == 0:
        return np.zeros(0, int)
    pairs = cKDTree(xy).query_pairs(radius_m, output_type='ndarray')
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def load_inventory(path):
    """[(lat, lng)] of every feature's centroid, as harvest_labels.load_inventory (#244)."""
    from shapely.geometry import shape
    feats = json.loads(Path(path).read_text(encoding='utf-8'))['features']
    cs = [shape(f['geometry']).centroid for f in feats if f.get('geometry')]
    return [(c.y, c.x) for c in cs]


def load_areas(root, names):
    data = Path(root) / 'data'
    sealed = set((data / 'scaled_deps/selection/sealed_ids.txt').read_text().split())
    panos = defaultdict(list)
    with open(data / 'store_scaled/train/records.jsonl', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['area'] in names and r['pano_id'] not in sealed:
                panos[r['area']].append(r['pano'])
    want = {p['panorama_id'] for ps in panos.values() for p in ps}
    dets = {}
    for path in sorted((data / 'scaled_gpu').glob('dets_s4_shard*.jsonl')):
        with open(path, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                if d['pano_id'] in want:
                    assert d['pano_id'] not in dets
                    dets[d['pano_id']] = d['detections']
    assert want == set(dets), 'panos without a detector record'
    return [Area(n, panos[n], dets,
                 load_inventory(data / f'scaled_deps/vectors/{n}/inventory.geojson')) for n in names]


# ---------------------------------------------------------------- the server

def server_clusters(area, labels):
    """(cluster centres in metres, cluster id per label) for labels [(pano row, lat, lng)] under
    the server's rule: one AI user, one region, centre = mean member lat/lng."""
    df = pd.DataFrame(labels, columns=['pano', 'lat', 'lng'])
    df['pano_id'] = [area.panos[i]['panorama_id'] for i in df['pano']]
    df['user_id'], df['region_id'] = epc.OFFLINE_USER, epc.CITY_REGION
    cid = epc.ps_partition(df, [PS_KM])[PS_KM]
    c = df.groupby(cid)[['lat', 'lng']].mean()
    pos = {k: i for i, k in enumerate(c.index)}
    return area.xy(c['lat'], c['lng']), np.array([pos[k] for k in cid], int)


# ---------------------------------------------------------------- grouping and emission

def linked_groups(xy, owner, cut_m, method):
    """Hierarchical groups of points cut at cut_m, never two of one owner (pano) in a group.
    Runs per single-linkage component at cut_m, which is exact for complete linkage; for average
    linkage it also stops a chain from reaching across a gap wider than the cut."""
    out = np.full(len(xy), -1, int)
    comp = single_linkage(xy, cut_m)
    nxt = 0
    for idx in pd.Series(np.arange(len(xy))).groupby(comp).indices.values():
        if len(idx) == 1:
            out[idx] = nxt
            nxt += 1
            continue
        d = cdist(xy[idx], xy[idx])
        d[owner[idx][:, None] == owner[idx][None, :]] = FAR
        np.fill_diagonal(d, 0.0)
        cl = fcluster(linkage(squareform(d, checks=False), method), cut_m, 'distance') - 1
        out[idx] = cl + nxt
        nxt += int(cl.max()) + 1
    return out


def pano_groups(area, xy, cut_m):
    """One (pano row, position, member rows) per group of a pano's own detections: complete
    linkage on the ground at cut_m (0 = every detection alone)."""
    out = []
    for pano, idx in area.sent.groupby('pano').indices.items():
        if cut_m <= 0 or len(idx) == 1:
            parts = [[i] for i in idx]
        else:
            cl = fcluster(linkage(xy[idx], 'complete'), cut_m, 'distance')
            parts = [idx[cl == k] for k in np.unique(cl)]
        out += [(pano, xy[p].mean(axis=0), list(p)) for p in parts]
    return out


def crossings(area, s):
    """Fused crossings: [{'xy', 'panos'}] under settings s (group_m, link_m, method, weight,
    support, frame). weight 'range' weights each view by 1/range^2 (near views place better)."""
    xy = area.sent_xy if s['frame'] == 'ps' else area.flat_xy
    groups = pano_groups(area, xy, s['group_m'])
    if not groups:
        return []
    owner = np.array([g[0] for g in groups])
    pts = np.array([g[1] for g in groups])
    rng = np.hypot(*(pts - area.pano_xy[owner]).T)
    w = 1.0 / np.maximum(rng, 3.0) ** 2 if s['weight'] == 'range' else np.ones(len(pts))
    out = []
    for idx in pd.Series(owner).groupby(linked_groups(pts, owner, s['link_m'], s['method'])).indices.values():
        if len(idx) >= s['support']:
            out.append({'xy': np.average(pts[idx], axis=0, weights=w[idx]),
                        'panos': set(owner[idx].tolist())})
    return out


def choose_panos(xs, pano_xy, cand):
    """{crossing index: pano row}: greedily the pano that holds the most still-unassigned
    crossings in the 6-15 m window, then the one that detected most of them, then the ranges
    closest to 10 m; the server's full placeable range only when nothing is in the window."""
    left, out = set(range(len(xs))), {}
    if not len(cand):
        return out
    d = cdist([x['xy'] for x in xs], pano_xy[cand])
    for lo, hi in (VIEW_M, EMIT_M):
        while left:
            best = None
            for j, p in enumerate(cand):
                held = [i for i in left if lo <= d[i, j] <= hi]
                if held:
                    key = (len(held), sum(p in xs[i]['panos'] for i in held),
                           -sum(abs(d[i, j] - VIEW_IDEAL_M) for i in held) / len(held), -p)
                    if best is None or key > best[0]:
                        best = (key, p, held)
            if best is None:
                break
            out.update({i: int(best[1]) for i in best[2]})
            left -= set(best[2])
    return out


def emit(area, pano, xy):
    """(pano row, lat, lng) where the server puts a label sent at the integer pixel that aims at
    ground position xy: the inverse of ps_placement by bisection on the row, then its forward."""
    p = area.panos[pano]
    e, n = xy - area.pano_xy[pano]
    dist = float(np.clip(math.hypot(e, n), *EMIT_M))
    lo, hi = SPEC.min_depression_deg, 49.0        # distance falls as the dip grows
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ps_placement.estimate_distance_m(mid) > dist else (lo, mid)
    x = ((math.degrees(math.atan2(e, n)) - p['camera_heading'] + 180.0) / 360.0) % 1.0
    px, py = ps_pixel(x, 0.5 + lo / 180.0, p['width'], p['height'])
    return (pano, *ps_place(p, px, py))


def emit_crossings(area, xs, shared, intersection_m):
    """Labels for crossings xs. shared: one pano per intersection (single linkage of the fused
    crossings at intersection_m); otherwise each crossing picks its own best pano."""
    if not xs:
        return []
    comp = (single_linkage(np.array([x['xy'] for x in xs]), intersection_m) if shared
            else np.arange(len(xs)))
    labels = []
    for idx in pd.Series(np.arange(len(xs))).groupby(comp).indices.values():
        sub = [xs[i] for i in idx]
        cand = sorted({j for x in sub for j in area.pano_tree.query_ball_point(x['xy'], EMIT_M[1])})
        labels += [emit(area, p, sub[i]['xy'])
                   for i, p in sorted(choose_panos(sub, area.pano_xy, cand).items())]
    return labels


def arm_labels(area, arm, settings):
    if arm == 'A':
        return list(area.sent[['pano', 'lat', 'lng']].itertuples(index=False, name=None))
    if arm == 'B':
        return [(p, *area.frame.to_latlng(*xy))
                for p, xy, _m in pano_groups(area, area.sent_xy, settings['B']['group_m'])]
    s = settings['C']
    return emit_crossings(area, crossings(area, s), arm == 'C', s['intersection_m'])


# ---------------------------------------------------------------- scoring

def match(centres, inv_xy, radius_m):
    """Cluster index per crossing (-1 = none): one to one, most pairs first, then least total
    distance, solved exactly per connected component."""
    out = np.full(len(inv_xy), -1, int)
    if not len(centres):
        return out
    pairs = cKDTree(inv_xy).sparse_distance_matrix(cKDTree(centres), radius_m, output_type='coo_matrix')
    ni = len(inv_xy)
    n = ni + len(centres)
    comp = connected_components(coo_matrix((np.ones(pairs.nnz), (pairs.row, pairs.col + ni)),
                                           shape=(n, n)), directed=False)[1]
    for e in pd.Series(np.arange(pairs.nnz)).groupby(comp[pairs.row]).indices.values():
        r, rk = np.unique(pairs.row[e], return_inverse=True)
        c, ck = np.unique(pairs.col[e], return_inverse=True)
        big = radius_m * (min(len(r), len(c)) + 1)       # an extra pair always beats distance
        cost = np.full((len(r), len(c)), big)
        cost[rk, ck] = pairs.data[e]
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < big:
                out[r[i]] = c[j]
    return out


def score_arm(area, labels, radius_m):
    """Per-intersection-unit counts for one arm in one city: rows of
    (unit, scored crossings, scored hits, all hits, unmatched clusters)."""
    centres, _cid = (server_clusters(area, labels) if labels else (np.zeros((0, 2)), None))
    m = match(centres, area.inv_xy, radius_m)
    hit = m >= 0
    free = np.setdiff1d(np.arange(len(centres)), m[hit])
    unit = defaultdict(lambda: np.zeros(4))
    for i in np.flatnonzero(area.scored | hit):
        unit[f'{area.name}:{area.intersection[i]}'] += (area.scored[i], area.scored[i] and hit[i], hit[i], 0)
    if len(free):
        d, j = cKDTree(area.inv_xy).query(centres[free])
        for k, (dd, jj) in enumerate(zip(d, j)):
            u = f'{area.name}:{area.intersection[jj]}' if dd <= INTERSECTION_M else f'{area.name}:free{k}'
            unit[u] += (0, 0, 0, 1)
    return dict(unit), {'labels': len(labels), 'clusters': len(centres),
                        'displaced': displaced_rate(area, centres, radius_m)}, hit


def displaced_rate(area, centres, radius_m):
    """Chance control: the summed share (over scored crossings) of points moved DISPLACE_M off
    each scored crossing, in 8 directions, that still have a cluster centre within radius_m."""
    if not len(centres) or not area.scored.any():
        return 0.0
    ang = np.arange(8) * math.pi / 4
    moved = area.inv_xy[area.scored][:, None] + DISPLACE_M * np.column_stack([np.cos(ang), np.sin(ang)])
    d, _ = cKDTree(centres).query(moved.reshape(-1, 2))
    return float((d <= radius_m).reshape(-1, 8).mean(axis=1).sum())


def oracle_hits(area, radius_m):
    d, _ = cKDTree(area.sent_xy).query(area.inv_xy)
    return d <= radius_m


def ci(v):
    return [round(float(q), 4) for q in np.nanpercentile(v, [2.5, 97.5])]


def evaluate(areas, settings, radius_m, arms='ABCD', boot=True):
    """Pooled counts per arm with percentile CIs and paired differences from A, resampling
    intersections. Units with no scored crossing enter the unmatched ratio only."""
    per, res = {}, {}
    for arm in arms:
        units, info, by_area = {}, Counter(), {}
        for a in areas:
            u, inf, hit = score_arm(a, arm_labels(a, arm, settings), radius_m)
            units.update(u)
            info.update(inf)
            by_area[a.name] = f'{int((hit & a.scored).sum())}/{int(a.scored.sum())}'
        per[arm] = units
        t = sum(units.values())
        res[arm] = {'labels': info['labels'], 'clusters': info['clusters'],
                    'displaced_hit_rate': info['displaced'] / t[0], 'scored': int(t[0]), 'hits': int(t[1]), 'recall': t[1] / t[0],
                    'matched_all': int(t[2]), 'unmatched': int(t[3]),
                    'unmatched_per_matched': t[3] / t[2], 'by_area': by_area}
    o = sum(int((oracle_hits(a, radius_m) & a.scored).sum()) for a in areas)
    res['O'] = {'scored': res[arms[0]]['scored'], 'hits': o, 'recall': o / res[arms[0]]['scored']}
    if boot:
        keys = sorted(set().union(*per.values()))
        zero = np.zeros(4)
        M = np.array([[per[a].get(k, zero) for k in keys] for a in arms])      # arm, unit, count
        rng = np.random.default_rng(SEED)
        draws = np.array([np.einsum('auc,u->ac', M, np.bincount(rng.integers(0, len(keys), len(keys)),
                                                                minlength=len(keys)))
                          for _ in range(N_BOOT)])                               # draw, arm, count
        rec, rat = draws[..., 1] / draws[..., 0], draws[..., 3] / draws[..., 2]
        for i, a in enumerate(arms):
            res[a]['recall_ci'], res[a]['unmatched_per_matched_ci'] = ci(rec[:, i]), ci(rat[:, i])
        for x, y in (('C', 'A'), ('C', 'D'), ('D', 'A'), ('B', 'A')):
            if x in arms and y in arms:
                i, j = arms.index(x), arms.index(y)
                res[f'{x}-{y}'] = {
                    'recall_diff': res[x]['recall'] - res[y]['recall'],
                    'recall_diff_ci': ci(rec[:, i] - rec[:, j]),
                    'ratio_diff': res[x]['unmatched_per_matched'] - res[y]['unmatched_per_matched'],
                    'ratio_diff_ci': ci(rat[:, i] - rat[:, j])}
        res['intersections_scored'] = int(sum(1 for k in range(len(keys)) if M[0, k, 0] > 0))
    return res


def verdict(r):
    """The plan's rule for adopting C."""
    d = r['C-A']
    ok = {'recall_at_least_3_points': d['recall_diff'] >= 0.03, 'ci_above_0': d['recall_diff_ci'][0] > 0,
          'unmatched_ratio_does_not_rise': d['ratio_diff'] <= 0}
    ok = {k: bool(v) for k, v in ok.items()}       # numpy bools do not serialise
    return {'verdict': 'ADOPT C' if all(ok.values()) else 'REJECT C', **ok}


# ---------------------------------------------------------------- arm A's losses

LOSS_NEAR_M = 10.0
LOSS_BEARING_DEG = 15.0


def loss_breakdown(area, radius_m=PRIMARY_M):
    """Counter over arm A's missed scored crossings.

    merged by the server: a sendable label sits within radius_m, and its cluster also holds a
      label that sits within radius_m of ANOTHER inventory crossing and is nearer to that one
    other: a label sits within radius_m but its cluster centre does not reach the crossing (or
      went one-to-one to a neighbour) without holding a neighbour's label
    misplaced: none within radius_m, but one within 10 m, or one from a pano within 15 m whose
      bearing is within 15 degrees of the crossing's
    no detection nearby: neither; split by whether a filter held one back at that bearing
    """
    centres, cid = server_clusters(area, arm_labels(area, 'A', None))
    m = match(centres, area.inv_xy, radius_m)
    ltree, itree = cKDTree(area.sent_xy), cKDTree(area.inv_xy)
    own = itree.query(area.sent_xy, distance_upper_bound=radius_m)[1]     # len(inv) = none
    members = pd.Series(np.arange(len(cid))).groupby(cid).indices
    sent_by, held_by = area.sent.groupby('pano').indices, defaultdict(list)
    for i, x, _y, conf in area.unsent:
        if conf >= SPEC.operational_confidence:
            held_by[i].append(x)
    out = Counter()

    def aimed(i, xs, p):
        e, n = area.inv_xy[i] - area.pano_xy[p]
        want = ((math.degrees(math.atan2(e, n)) - area.panos[p]['camera_heading'] + 180) / 360) % 1
        return any(abs((x - want + 0.5) % 1 - 0.5) * 360 <= LOSS_BEARING_DEG for x in xs)

    for i in np.flatnonzero(area.scored & (m < 0)):
        near = ltree.query_ball_point(area.inv_xy[i], radius_m)
        if near:
            foreign = any(own[k] not in (i, len(area.inv_xy)) for c in {cid[k] for k in near}
                          for k in members[c])
            out['merged by the server' if foreign else 'other'] += 1
            continue
        panos = area.pano_tree.query_ball_point(area.inv_xy[i], SCORE_PANO_M)
        if (ltree.query_ball_point(area.inv_xy[i], LOSS_NEAR_M)
                or any(aimed(i, area.sent['x'].to_numpy()[sent_by.get(p, [])], p) for p in panos)):
            out['misplaced'] += 1
        elif any(aimed(i, held_by[p], p) for p in panos):
            out['no detection nearby: held back by rig mask or range gate'] += 1
        else:
            out['no detection nearby'] += 1
    out['missed'] = int((area.scored & (m < 0)).sum())
    return out


# ---------------------------------------------------------------- commands

GRID_C = {'group_m': (0.0, 4.0, 6.0, 8.0), 'link_m': (5.0, 7.0, 9.0, 11.0),
          'method': ('complete', 'average'), 'weight': ('mean', 'range'), 'support': (1, 2),
          'frame': ('ps', 'flat'), 'intersection_m': (20.0,)}
GRID_B = (2.0, 4.0, 6.0, 8.0, 10.0)
RULE = ('highest pooled dev recall at 5 m among settings whose unmatched/matched ratio is not above '
        "arm A's; ties go to the lower ratio, then to grid order; if none qualifies, the highest recall")


def pick(rows, base):
    ok = [r for r in rows if r['unmatched_per_matched'] <= base] or rows
    return max(ok, key=lambda r: (r['hits'], -r['unmatched_per_matched']))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float) + '\n', encoding='utf-8')
    print('wrote', path)


def code_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def cmd_tune(root):
    areas = load_areas(root, DEV)
    base = evaluate(areas, {}, PRIMARY_M, 'A', boot=False)['A']
    keep = ('hits', 'scored', 'recall', 'matched_all', 'unmatched', 'unmatched_per_matched', 'labels', 'clusters')
    rows_b = [{'group_m': g, **{k: v for k, v in evaluate(areas, {'B': {'group_m': g}}, PRIMARY_M, 'B', False)['B'].items()
                                if k in keep}} for g in GRID_B]
    rows_c = []
    for vals in itertools.product(*GRID_C.values()):
        s = dict(zip(GRID_C, vals))
        r = evaluate(areas, {'C': s}, PRIMARY_M, 'C', False)['C']
        rows_c.append({**s, **{k: r[k] for k in keep}})
    b, c = pick(rows_b, base['unmatched_per_matched']), pick(rows_c, base['unmatched_per_matched'])
    write(root / 'tune_dev.json', {'A': base, 'B': rows_b, 'C': rows_c})
    write(root / 'settings_frozen.json', {
        'B': {'group_m': b['group_m']}, 'C': {k: c[k] for k in GRID_C}, 'rule': RULE,
        'dev': {'A': base, 'B': b, 'C': c}, 'code_sha256': code_sha()})
    print('A', base, '\nB', b, '\nC', c)


def cmd_score(root, split):
    out = root / f'results_{split}.json'
    settings = json.loads((root / 'settings_frozen.json').read_text())
    if split == 'test':
        if out.exists():
            raise SystemExit(f'{out} exists: the test cities are opened once')
        if settings['code_sha256'] != code_sha():
            raise SystemExit('the script changed after settings were frozen; re-freeze on dev first')
    areas = load_areas(root, DEV if split == 'dev' else TEST)
    res = {'split': split, 'settings': {k: settings[k] for k in 'BC'}, 'code_sha256': code_sha(),
           'scored_crossings': {a.name: int(a.scored.sum()) for a in areas},
           'scored_intersections': {a.name: len(set(a.intersection[a.scored])) for a in areas},
           'scored_with_neighbour_within_m': {
               d: {a.name: int((cKDTree(a.inv_xy).query(a.inv_xy[a.scored], k=2)[0][:, 1] <= d).sum())
                   for a in areas} for d in (10, 20)},
           'radii': {f'{r:g}': evaluate(areas, settings, r) for r in RADII_M}}
    if split == 'dev':
        res['arm_A_losses'] = {a.name: dict(loss_breakdown(a)) for a in areas}
    else:
        res['verdict'] = verdict(res['radii'][f'{PRIMARY_M:g}'])
    write(out, res)
    for r, v in res['radii'].items():
        for k, x in v.items():
            print(r, k, x)
    print(json.dumps({k: v for k, v in res.items() if k != 'radii'}, indent=1))


def cmd_check(root, ps_script):
    """Arm A against the existing tested code, on dev: send_to_ps's own filter and pixels, the
    dense (unblocked) linkage, and SidewalkWebpage's label_clustering.py run verbatim."""
    import send_to_ps
    for a in load_areas(root, DEV):
        dets = defaultdict(list)
        for r in a.sent.itertuples(index=False):
            dets[r.pano].append((r.x, r.y, r.conf))
        for i, x, y, conf in a.unsent:
            dets[i].append((x, y, conf))
        shipped = set()
        for i, p in enumerate(a.panos):
            rec = {'pano': p, 'label_types': [registry.CROSSWALK], 'models': {registry.CROSSWALK: {}},
                   'detections': [{'x_normalized': x, 'y_normalized': y, 'confidence': c,
                                   'label_type': registry.CROSSWALK} for x, y, c in dets[i]]}
            out = send_to_ps.transform_record(rec, label_type=registry.CROSSWALK)
            shipped |= {(p['panorama_id'], q['pano_x'], q['pano_y'], q['confidence']) for q in out['labels']}
        mine = set(a.sent[['pano_id', 'pano_x', 'pano_y', 'conf']].itertuples(index=False, name=None))
        assert shipped == mine and len(mine) == len(a.sent), a.name
        df = a.sent.assign(user_id=epc.OFFLINE_USER, region_id=epc.CITY_REGION, severity=float('nan'),
                           label_type=registry.CROSSWALK)
        _c, cid = server_clusters(a, arm_labels(a, 'A', None))

        def parts(ids):
            return {frozenset(v) for v in pd.Series(np.arange(len(ids))).groupby(ids).indices.values()}
        line = f'{a.name}: {len(mine)} labels as send_to_ps sends them; {len(parts(cid))} clusters'
        if ps_script:
            ver, km = epc.ps_verbatim(df, ps_script, registry.CROSSWALK)
            assert km == PS_KM
            line += f'; label_clustering.py verbatim: {len(parts(ver) ^ parts(cid))} clusters differ'
        print(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('check', 'tune', 'dev', 'test'))
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--ps-script', help='SidewalkWebpage scripts/label_clustering.py, for check')
    a = ap.parse_args(argv)
    if a.command == 'check':
        cmd_check(a.root, a.ps_script)
    elif a.command == 'tune':
        cmd_tune(a.root)
    else:
        cmd_score(a.root, a.command)


if __name__ == '__main__':
    main()
