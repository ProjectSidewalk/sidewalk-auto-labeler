"""NoSidewalk side-interval readout (PR 233) on PR 231's real Sonnet 5.5 per-view answers (#220).

A STUDY, zero spend: no API call, no remote host, no download. The pre-registration, results and
verdict are in ``docs/nosidewalk-side-intervals-eval.md``; read it before changing anything here.

For each street with a scored face, every view of that street becomes a ground footprint
(``ground_grid.footprint_from_view`` with the view's world heading, 90 deg FOV, pitch -30 deg, value =
Sonnet's ``p_present``) on one ``GroundGrid``; ``side_intervals.readout_side_intervals`` with default
params then reads out absent intervals and a verdict per side. Arms compared on PR 231's faces:

- Q: PR 231's q75 face score, absent at <= 0.28 (the baseline);
- R: the readout, absent when it reports >= 1 interval or verdict ``absent`` (primary);
- M: min view score, absent at <= 0.28 (secondary).
- R' (amendment B2, ``--clip-side``): R with each view's footprint clipped to the side of its own
  street's centreline it was asked about; writes ``metrics_clip.json`` / ``face_readout_clip.csv``.

Columbus also gets a per-bin interval check against the Central Ohio inventory, via a vendored copy
of #221's join rule (checked against PR 231's ``local_hits``).

Usage (paths are PR 231's data dir and #221's worktree, both read-only)::

    python scripts/nosidewalk_side_intervals_eval.py \\
        --rural-data <wt-rural>/docs/overnight/data/nosidewalk_claude_rural \\
        --ns220 D:/Git/labeler-wt/ns220 \\
        --out docs/overnight/data/nosidewalk_side_intervals_eval

Score direction: ``p_present`` is P(sidewalk present); absent is the positive class. AUCs here are
computed on an "absentness" score: -q75, -min, and the readout's absent_fraction.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import geo  # noqa: E402
import ground_grid as gg  # noqa: E402
import side_intervals as si  # noqa: E402
from nosidewalk_zeroshot import EdgeGeom  # noqa: E402

# --- pre-registered constants ---------------------------------------------------------------
TAU = 0.28                 # Seattle's dev tau (PR 230); q75 and min-view arms
FOV_DEG, PITCH_DEG = 90.0, -30.0
MARGIN_M = 30.0            # grid margin around a street's bbox; ref streets within this of the grid
N_BOOT, BOOT_SEED = 2000, 20261127
PARAMS = si.SideIntervalParams()   # defaults, unchanged
SIDES = {'left': 1, 'right': -1}
# #221's join, vendored from PR 231's nosidewalk_claude_columbus.py
RADIUS_M, MAX_ANGLE_DEG, MIN_OFFSET_M = 25.0, 30.0, 2.0
LOCAL_OFFSETS_M = (-5.0, 0.0, 5.0)
PRESENT, ABSENT = {'S', 'MUP'}, {'X', 'WP'}


def read_csv(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- inputs -----------------------------------------------------------------------------------

def load_streets_geojson(obj):
    out = {}
    for ft in obj['features']:
        p = ft['properties']
        if not ft.get('geometry') or ft['geometry']['type'] != 'LineString':
            continue
        out[int(p['street_edge_id'])] = {'coords': [tuple(c) for c in ft['geometry']['coordinates']],
                                         'status': p.get('status')}
    return out


def load_city(city, rural, laurens_dir, ns220):
    """(views, faces, streets) for one city. views: list of dicts with geometry + p_present."""
    if city == 'laurens':
        ans = {r['view_id']: r for r in read_csv(rural / 'answers_sonnet_p1_laurens_full.csv')}
        geom = read_csv(laurens_dir / 'views_mly.csv') + read_csv(laurens_dir / 'views_gsv.csv')
        fs = read_csv(rural / 'face_scores_full.csv')
        faces = {r['face_uid']: {'face_uid': r['face_uid'], 'split': r['split'], 'stratum': r['stratum'],
                                 'truth': 'absent' if r['truth2'] == 'none' else r['truth2'],
                                 'tier': r['tier'] or ('present' if r['truth2'] == 'present' else ''),
                                 'q75': float(r['score'])} for r in fs}
        streets_path = laurens_dir / 'snapshot_2026-12-09' / 'streets.geojson'
        streets = load_streets_geojson(json.loads(streets_path.read_text(encoding='utf-8')))
        src_map = {'mly': 'mapillary', 'gsv': 'gsv'}
    else:
        cdir = rural / 'columbus'
        ans = {r['view_id']: r for r in read_csv(cdir / 'answers_sonnet_p1_columbus.csv')}
        geom = read_csv(cdir / 'views_spec_columbus.csv')
        fs = read_csv(cdir / 'face_scores_columbus.csv')
        faces = {r['face_uid']: {'face_uid': r['face_uid'], 'split': r['split'], 'stratum': r['stratum'],
                                 'truth': r['truth'], 'tier': r['tier'], 'q75': float(r['score'])}
                 for r in fs}
        streets_path = ns220 / 'docs/nosidewalk-phase0/census_cache/ps/columbus-oh/streets.geojson.gz'
        streets = load_streets_geojson(json.load(gzip.open(streets_path)))
        src_map = {'gsv': 'gsv'}
    views = []
    for g in geom:
        a = ans.get(g['view_id'])
        if a is None:
            continue
        views.append({**g, 'edge': int(g['street_edge_id']), 'src': src_map[g['source']],
                      'p_present': float(a['p_present']) if a['p_present'] != '' else None})
    for f in faces.values():
        f['edge'] = int(f['face_uid'].split(':')[1])
        f['side'] = f['face_uid'].split(':')[2]
    return views, faces, streets, {'streets_file': str(streets_path), 'streets_sha256': sha256_file(streets_path)}


# --- vendored #221 inventory join (PR 231, nosidewalk_claude_columbus.py) -----------------------

def load_inventory(inv_dir):
    meta = json.loads((inv_dir / 'fetch_meta.json').read_text(encoding='utf-8'))
    rows, st = [], []
    for pg in meta['pages']:
        p = inv_dir / pg['file']
        if sha256_file(p) != pg['sha256']:
            sys.exit(f'{p}: sha256 differs from fetch_meta.json')
        for f in json.loads(p.read_text(encoding='utf-8'))['features']:
            a = f['attributes']
            if a.get('STATUS') not in PRESENT | ABSENT:
                continue
            for path in (f.get('geometry') or {}).get('paths') or []:
                for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
                    rows.append((y0, x0, y1, x1))
                    st.append(a['STATUS'])
    return np.array(rows, dtype=float), np.array(st)


class LocalInventory:
    """Inventory lines near one street, in that street's EdgeGeom frame (#221's join rule)."""

    def __init__(self, ll, status, geom, coords, pad_m=60.0):
        lats = [c[1] for c in coords]
        lngs = [c[0] for c in coords]
        dlat = pad_m / geo.METERS_PER_DEG_LAT
        dlng = pad_m / geom.frame._m_per_deg_lng
        lat_lo, lat_hi = np.minimum(ll[:, 0], ll[:, 2]), np.maximum(ll[:, 0], ll[:, 2])
        lng_lo, lng_hi = np.minimum(ll[:, 1], ll[:, 3]), np.maximum(ll[:, 1], ll[:, 3])
        m = (lat_hi >= min(lats) - dlat) & (lat_lo <= max(lats) + dlat) \
            & (lng_hi >= min(lngs) - dlng) & (lng_lo <= max(lngs) + dlng)
        f = geom.frame

        def enu(lat, lng):
            return np.stack([(lng - f.lng0) * f._m_per_deg_lng,
                             (lat - f.lat0) * geo.METERS_PER_DEG_LAT], axis=-1)
        self.a = enu(ll[m, 0], ll[m, 1]).reshape(-1, 2)
        self.b = enu(ll[m, 2], ll[m, 3]).reshape(-1, 2)
        self.status = status[m]
        self.geom = geom

    def hit(self, s, side):
        g = self.geom
        if not len(self.a):
            return None
        s = min(max(s, 0.0), g.length)
        k = min(max(int(np.searchsorted(g.cum, s, side='right') - 1), 0), len(g.seg_len) - 1)
        while g.seg_len[k] == 0 and k > 0:
            k -= 1
        t = (g.xy[k + 1] - g.xy[k]) / max(g.seg_len[k], 1e-9)
        q0 = g.point_at(s)
        AB = self.b - self.a
        L2 = (AB ** 2).sum(1)
        u = np.clip(((q0 - self.a) * AB).sum(1) / np.where(L2 > 0, L2, 1), 0, 1)
        Q = self.a + AB * u[:, None]
        dist = np.hypot(*(Q - q0).T)
        cosang = np.abs((AB * t).sum(1)) / np.sqrt(np.where(L2 > 0, L2, 1))
        lat = (Q - q0) @ np.array([-t[1], t[0]])
        ok = (dist <= RADIUS_M) & (cosang >= math.cos(math.radians(MAX_ANGLE_DEG))) \
            & (np.abs(lat) >= MIN_OFFSET_M) & ((lat > 0) if side == 'left' else (lat < 0))
        if not ok.any():
            return None
        return str(self.status[np.flatnonzero(ok)[np.argmin(dist[ok])]])


# --- readout per street -------------------------------------------------------------------------

def bbox(coords):
    lngs = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return min(lats), max(lats), min(lngs), max(lngs)


def clip_to_side(fp, grid, own, side):
    """Amendment B2: keep only the footprint samples on the view's asked side of its own street's
    centreline (sign of d from ``own``, a RefSegments holding only that street; no minimum |d|)."""
    if not len(fp):
        return fp
    e, n = grid._enu(fp.lat, fp.lng)
    keep = own.lookup_enu(grid.frame, e, n)['side'] == SIDES[side]
    return gg.ViewFootprint(fp.lat[keep], fp.lng[keep], fp.sigma_along[keep], fp.sigma_cross[keep],
                            fp.bearing_deg[keep], fp.observed[keep], {c: v[keep] for c, v in fp.values.items()})


def street_grid(edge, streets, views, clip=False):
    """(grid, ref, footprints per view_id) for one street. ``clip`` applies amendment B2's side clip."""
    lat_lo, lat_hi, lng_lo, lng_hi = bbox(streets[edge]['coords'])
    for v in views:
        lat_lo, lat_hi = min(lat_lo, float(v['pano_lat'])), max(lat_hi, float(v['pano_lat']))
        lng_lo, lng_hi = min(lng_lo, float(v['pano_lng'])), max(lng_hi, float(v['pano_lng']))
    lat0, lng0 = (lat_lo + lat_hi) / 2, (lng_lo + lng_hi) / 2
    frame = geo.LocalFrame(lat0, lng0)
    e0, n0 = frame.to_enu(lat_lo, lng_lo)
    e1, n1 = frame.to_enu(lat_hi, lng_hi)
    extent = max(e1 - e0, n1 - n0) + 2 * MARGIN_M
    grid = gg.GroundGrid(lat0, lng0, extent_m=extent)
    # reference streets: open ones whose bbox is within MARGIN_M of the grid (target always in)
    half = grid.half + MARGIN_M
    dlat = half / geo.METERS_PER_DEG_LAT
    dlng = half / frame._m_per_deg_lng
    segs = {}
    for e, s in streets.items():
        if e != edge and s['status'] != 'open':
            continue
        a, b, c, d = bbox(s['coords'])
        if b < lat0 - dlat or a > lat0 + dlat or d < lng0 - dlng or c > lng0 + dlng:
            continue
        segs[e] = [(lat, lng) for lng, lat in s['coords']]
    ref = gg.RefSegments(segs)
    own = gg.RefSegments({edge: segs[edge]}) if clip else None
    by_pano = defaultdict(list)
    for v in views:
        by_pano[v['pano_id']].append(v)
    fps = {}
    for pid, vs in sorted(by_pano.items()):
        v0 = vs[0]
        pose = geo.pano_pose({'lat': float(v0['pano_lat']), 'lng': float(v0['pano_lng']),
                              'camera_heading': float(v0['pano_heading_deg']), 'camera_pitch': None,
                              'camera_roll': None, 'source': v0['src']})
        errors = geo.error_model_for(v0['src'])
        fl = []
        for v in vs:
            if v['p_present'] is None:
                continue
            fp = gg.footprint_from_view(pose, float(v['face_bearing_deg']), FOV_DEG, PITCH_DEG,
                                        v['p_present'], si.CHANNEL, errors=errors)
            if clip:
                fp = clip_to_side(fp, grid, own, v['street_side'])
            fps[v['view_id']] = fp
            fl.append(fp)
        grid.add_pano(pid, fl, pose, capture_date=v0.get('date') or None)
    return grid, ref, fps


def geometry_checks(edge, grid, ref, fps, views, streets):
    """Gate 2 (side share per view) and gate 3 (|s - s_m| per view)."""
    ids = ref.ids
    tgt = ids.index(edge)
    side_share, s_err = [], []
    only = gg.RefSegments({edge: ref.coords[edge]})
    for v in views:
        fp = fps.get(v['view_id'])
        if fp is not None and len(fp):
            e, n = grid._enu(fp.lat, fp.lng)
            lk = ref.lookup_enu(grid.frame, e, n)
            ad = np.abs(lk['d'])
            m = (lk['seg'] == tgt) & (ad >= PARAMS.d_range[0]) & (ad <= PARAMS.d_range[1])
            if m.any():
                side_share.append(float(np.mean(lk['side'][m] == SIDES[v['street_side']])))
        pe, pn = grid._enu(np.array([float(v['pano_lat'])]), np.array([float(v['pano_lng'])]))
        lk = only.lookup_enu(grid.frame, pe, pn)
        s_err.append(abs(float(lk['s'][0]) - float(v['s_m'])))
    return side_share, s_err


def run_city(city, views, faces, streets, inv=None, clip=False):
    by_edge = defaultdict(list)
    for v in views:
        by_edge[v['edge']].append(v)
    edges = sorted({f['edge'] for f in faces.values()})
    side_share, s_err, res, bins = [], [], {}, {}
    join_ok = join_n = 0
    t0 = time.time()
    for i, edge in enumerate(edges):
        vs = by_edge[edge]
        grid, ref, fps = street_grid(edge, streets, vs, clip=clip)
        a, b = geometry_checks(edge, grid, ref, fps, vs, streets)
        side_share += a
        s_err += b
        out = si.readout_side_intervals([grid], ref, PARAMS)
        prof = gg.side_profiles([grid], ref, PARAMS.channel, d_range=PARAMS.d_range, ds=PARAMS.ds,
                                max_dist_m=PARAMS.max_dist_m)
        li = None
        if inv is not None:
            g = EdgeGeom(streets[edge]['coords'])
            li = LocalInventory(inv[0], inv[1], g, streets[edge]['coords'])
            for v in vs:
                st = [li.hit(float(v['s_m']) + o, v['street_side']) for o in LOCAL_OFFSETS_M]
                join_n += 1
                join_ok += ';'.join(x or '-' for x in st) == v['local_hits']
        for side, sg in SIDES.items():
            uid = f"{'laurens' if city == 'laurens' else 'columbus-oh'}:{edge}:{side}"
            if uid not in faces:
                continue
            r = out.get((edge, sg))
            if r is None:
                r = {'intervals': [], 'verdict': 'unobserved', 'observed_m': 0.0, 'absent_m': 0.0,
                     'span_m': 0.0, 'absent_fraction': float('nan')}
            res[uid] = r
            p = prof.get((edge, sg))
            if p is not None:
                # the readout's own definition of an observed / absent bin (side_intervals)
                ratio = np.asarray(p['ratio'], dtype=float)
                obs = (p['observed'] >= gg.OBSERVED_EPS) & ~np.isnan(ratio) & (p['n_panos'] >= PARAMS.min_n_panos)
                ivb = np.zeros(len(p['s']), dtype=bool)
                for iv in r['intervals']:
                    ivb |= (p['s'] > iv['s0']) & (p['s'] < iv['s1'])
                # sanity: re-running side_intervals on this profile gives the readout's answer
                chk = si.side_intervals(p, PARAMS)
                assert chk['verdict'] == r['verdict'] and len(chk['intervals']) == len(r['intervals'])
                rec = {'s': p['s'], 'observed': obs, 'in_interval': ivb}
                if li is not None:
                    rec['inv'] = np.array([li.hit(float(s), side) or '' for s in p['s']])
                bins[uid] = rec
        if (i + 1) % 50 == 0:
            print(f'{city}: {i + 1}/{len(edges)} streets, {time.time() - t0:.0f}s', flush=True)
    return res, bins, {'side_share': side_share, 's_err': s_err, 'join_ok': join_ok, 'join_n': join_n}


# --- metrics ------------------------------------------------------------------------------------

def auc(score, pos):
    """P(absentness of a positive > a negative), ties one half. NaN if a class is empty."""
    n1 = int(pos.sum())
    n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rates(call, pos):
    tp = int((call & pos).sum())
    fp = int((call & ~pos).sum())
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return {'recall': tp / n1 if n1 else float('nan'), 'far': fp / n0 if n0 else float('nan'),
            'precision': tp / (tp + fp) if tp + fp else float('nan'), 'tp': tp, 'fp': fp, 'n_pos': n1, 'n_neg': n0}


def set_mask(rows, name):
    """Faces in a face set and their positive labels."""
    keep, pos = [], []
    for r in rows:
        if r['truth'] == 'present':
            keep.append(True); pos.append(False)
        elif r['truth'] == 'absent' and (name == 'all' or r['tier'] == name):
            keep.append(True); pos.append(True)
        else:
            keep.append(False); pos.append(False)
    return np.array(keep), np.array(pos)


def block(rows):
    """Point metrics for one set of faces (rows already restricted)."""
    pos = np.array([r['truth'] == 'absent' for r in rows])
    sc = {'Q': -np.array([r['q75'] for r in rows]), 'R': np.array([r['absent_fraction0'] for r in rows]),
          'M': -np.array([r['min_view'] for r in rows])}
    call = {'Q': np.array([r['q75'] <= TAU for r in rows]), 'R': np.array([r['R_call'] for r in rows]),
            'M': np.array([r['min_view'] <= TAU for r in rows])}
    out = {}
    for k in ('Q', 'R', 'M'):
        out[f'auc_{k}'] = auc(sc[k], pos)
        for m, v in rates(call[k], pos).items():
            out[f'{m}_{k}'] = v
    for a, b in (('R', 'Q'), ('M', 'Q'), ('R', 'M')):
        out[f'd_auc_{a}{b}'] = out[f'auc_{a}'] - out[f'auc_{b}']
        out[f'd_recall_{a}{b}'] = out[f'recall_{a}'] - out[f'recall_{b}']
        out[f'd_far_{a}{b}'] = out[f'far_{a}'] - out[f'far_{b}']
    return out


def bootstrap(rows, n_boot=N_BOOT, seed=BOOT_SEED):
    """Street-cluster bootstrap within strata: CI95 for every key of block()."""
    by_street = defaultdict(list)
    strat = {}
    for i, r in enumerate(rows):
        by_street[r['edge']].append(i)
        strat[r['edge']] = r['stratum']
    by_stratum = defaultdict(list)
    for e in sorted(by_street):
        by_stratum[strat[e]].append(e)
    rng = np.random.default_rng(seed)
    reps = defaultdict(list)
    for _ in range(n_boot):
        idx = []
        for h in sorted(by_stratum):
            es = by_stratum[h]
            for j in rng.integers(0, len(es), len(es)):
                idx += by_street[es[j]]
        b = block([rows[i] for i in idx])
        for k, v in b.items():
            if not isinstance(v, int):
                reps[k].append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in reps.items()}


def matched_precision_q(rows):
    """Test-tuned, descriptive: Q's recall at the largest q75 threshold whose precision >= R's."""
    b = block(rows)
    target = b['precision_R']
    pos = np.array([r['truth'] == 'absent' for r in rows])
    q = np.array([r['q75'] for r in rows])
    best = None
    for t in sorted(set(q)):
        rr = rates(q <= t, pos)
        if rr['precision'] == rr['precision'] and rr['precision'] >= target:
            best = (t, rr)
    return {'r_precision': target, 'q_tau': None if best is None else float(best[0]),
            'q_recall': None if best is None else best[1]['recall'],
            'q_precision': None if best is None else best[1]['precision']}


def coverage(rows):
    out = {}
    for tier in sorted({r['tier'] for r in rows}):
        rs = [r for r in rows if r['tier'] == tier]
        fr = np.array([r['observed_m'] / r['span_m'] if r['span_m'] else 0.0 for r in rs])
        out[tier] = {'n': len(rs), 'observed_share_median': float(np.median(fr)),
                     'observed_share_q25_q75': [float(np.percentile(fr, 25)), float(np.percentile(fr, 75))],
                     'verdicts': dict(Counter(r['verdict'] for r in rs))}
    return out


def interval_agreement(rows, bins):
    out = {}
    for name, sel in (('all', lambda r: True), ('partial', lambda r: r['tier'] == 'partial'),
                      ('present_mixed', lambda r: r['tier'] == 'present_mixed'),
                      ('full', lambda r: r['tier'] == 'full'),
                      ('present_clean', lambda r: r['tier'] == 'present_clean')):
        inter = union = tp = fn = tn = fp = n_bins_obs = n_bins = n_hit = 0
        for r in rows:
            if not sel(r) or r['face_uid'] not in bins:
                continue
            b = bins[r['face_uid']]
            hit = b['inv'] != ''
            inv_abs = np.isin(b['inv'], list(ABSENT))
            m = b['observed'] & hit
            n_bins += len(b['s']); n_bins_obs += int(b['observed'].sum()); n_hit += int(m.sum())
            iv = b['in_interval'][m]
            ia = inv_abs[m]
            inter += int((iv & ia).sum()); union += int((iv | ia).sum())
            tp += int((iv & ia).sum()); fn += int((~iv & ia).sum())
            tn += int((~iv & ~ia).sum()); fp += int((iv & ~ia).sum())
        out[name] = {'bins': n_bins, 'bins_observed': n_bins_obs, 'bins_observed_and_hit': n_hit,
                     'iou': inter / union if union else None,
                     'sensitivity': tp / (tp + fn) if tp + fn else None,
                     'specificity': tn / (tn + fp) if tn + fp else None,
                     'tp': tp, 'fn': fn, 'tn': tn, 'fp': fp}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rural-data', required=True, type=Path)
    ap.add_argument('--laurens-dir', type=Path, default=REPO_ROOT / 'docs/data/nosidewalk_laurens')
    ap.add_argument('--ns220', required=True, type=Path)
    ap.add_argument('--out', type=Path, default=REPO_ROOT / 'docs/overnight/data/nosidewalk_side_intervals_eval')
    ap.add_argument('--cities', default='laurens,columbus')
    ap.add_argument('--gates-only', action='store_true', help='run geometry gates, read no score')
    ap.add_argument('--clip-side', action='store_true',
                    help="amendment B2: clip each view's footprint to its asked side (writes *_clip files)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {'params': PARAMS.__dict__ | {'d_range': list(PARAMS.d_range)}, 'tau': TAU,
               'n_boot': N_BOOT, 'seed': BOOT_SEED, 'cities': {}}
    face_out = []
    for city in args.cities.split(','):
        views, faces, streets, meta = load_city(city, args.rural_data, args.laurens_dir, args.ns220)
        # gate 1: heading
        bad = [v['view_id'] for v in views
               if abs(((float(v['pano_heading_deg']) + float(v['view_heading_deg']) - float(v['face_bearing_deg'])
                       + 180) % 360) - 180) > 0.01]
        inv = None
        if city == 'columbus':
            inv = load_inventory(args.ns220 / 'docs/nosidewalk-phase0/columbus/cache/inventory')
        res, bins, chk = run_city(city, views, faces, streets, inv, clip=args.clip_side)
        ss, se = np.array(chk['side_share']), np.array(chk['s_err'])
        gates = {'heading_bad': len(bad), 'side_share_median': float(np.median(ss)),
                 'side_share_q10': float(np.percentile(ss, 10)), 'side_share_n': len(ss),
                 's_within_1m': float(np.mean(se <= 1.0)), 's_err_median': float(np.median(se)),
                 'join_match': chk['join_ok'] / chk['join_n'] if chk['join_n'] else None}
        gates['pass'] = (gates['heading_bad'] == 0 and gates['side_share_median'] >= 0.95
                         and gates['s_within_1m'] >= 0.95
                         and (gates['join_match'] is None or gates['join_match'] >= 0.99))
        print(city, json.dumps(gates), flush=True)
        cm = {'inputs': meta, 'gates': gates, 'n_views': len(views),
              'n_views_no_p': sum(v['p_present'] is None for v in views)}
        metrics['cities'][city] = cm
        if args.gates_only or not gates['pass']:
            if not gates['pass']:
                print(f'{city}: GEOMETRY GATE FAILED; no score read', flush=True)
            continue
        # face rows (scores read only from here on)
        minv = defaultdict(list)
        for v in views:
            if v['p_present'] is not None:
                minv[v['face_uid']].append(v['p_present'])
        rows = []
        for uid, f in sorted(faces.items()):
            r = res[uid]
            af = r['absent_fraction']
            rows.append({**f, 'min_view': min(minv[uid]), 'n_views': len(minv[uid]),
                         'verdict': r['verdict'], 'n_intervals': len(r['intervals']),
                         'observed_m': r['observed_m'], 'absent_m': r['absent_m'], 'span_m': r['span_m'],
                         'absent_fraction0': 0.0 if af != af else af,
                         'R_call': bool(r['intervals']) or r['verdict'] == 'absent'})
        for split in ('test', 'dev'):
            srows = [r for r in rows if r['split'] == split]
            sm = {}
            for name in ('partial', 'full', 'all'):
                keep, _ = set_mask(srows, name)
                sub = [r for r, k in zip(srows, keep) if k]
                b = block(sub)
                sm[name] = {'n_faces': len(sub), 'point': b,
                            'ci95': bootstrap(sub) if split == 'test' else None}
                if name == 'partial':
                    sm[name]['matched_precision_q_test_tuned'] = matched_precision_q(sub)
            sm['coverage'] = coverage(srows)
            if city == 'columbus':
                sm['interval_agreement'] = interval_agreement(srows, bins)
            cm[split] = sm
        t = cm['test']
        p, f = t['partial'], t['full']
        better = (p['ci95']['d_auc_RQ'][0] > 0 and p['ci95']['d_recall_RQ'][0] > 0
                  and p['point']['precision_R'] >= 0.90)
        worse = p['ci95']['d_auc_RQ'][1] < 0
        guard = f['ci95']['d_auc_RQ'][0] > -0.03
        verdict = 'BETTER' if better else ('WORSE' if worse else 'INCONCLUSIVE')
        if better and not guard:
            verdict = 'BETTER ON PARTIAL, REGRESSES ON FULL'
        cm['verdict'] = {'city': verdict, 'better': better, 'worse': worse, 'full_guard': guard}
        for r in rows:
            face_out.append({'city': city, 'face_uid': r['face_uid'], 'split': r['split'], 'stratum': r['stratum'],
                             'truth': r['truth'], 'tier': r['tier'], 'n_views': r['n_views'],
                             'q75': r['q75'], 'min_view': r['min_view'], 'verdict': r['verdict'],
                             'n_intervals': r['n_intervals'], 'span_m': round(r['span_m'], 1),
                             'observed_m': round(r['observed_m'], 1), 'absent_m': round(r['absent_m'], 1),
                             'absent_fraction': round(r['absent_fraction0'], 4), 'R_call': int(r['R_call'])})
    cv = {c: m.get('verdict', {}).get('city') for c, m in metrics['cities'].items()}
    if not args.gates_only and None not in cv.values():
        col_ok = cv.get('columbus') == 'BETTER'
        overall = ('ADOPT' if col_ok and cv.get('laurens') != 'WORSE'
                   else 'MIXED' if col_ok else 'NOT SHOWN')
        metrics['overall'] = overall
        print('verdicts', cv, 'overall', overall)
    sfx = '_clip' if args.clip_side else ''
    metrics['clip_side'] = args.clip_side
    (args.out / ('gates.json' if args.gates_only else f'metrics{sfx}.json')).write_text(
        json.dumps(metrics, indent=1, default=float), encoding='utf-8')
    if face_out:
        with open(args.out / f'face_readout{sfx}.csv', 'w', encoding='utf-8', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(face_out[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(face_out)


if __name__ == '__main__':
    main()
