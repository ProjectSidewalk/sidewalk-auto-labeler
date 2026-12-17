#!/usr/bin/env python3
"""Whole-face NoSidewalk: band-geometry, view-feature and pooling ablations (issue 246).

Jon picked target (a) on 2026-12-17: flag a face only when it lacks sidewalk along its whole
length. #201's zero-shot arm still misses about 37% of Laurens' full-absent faces at Seattle's
threshold. This script re-derives every per-view score from the archived Mask2Former-Vistas label
maps, so band geometry, the view feature and pooling can change without a new segmentation.
Design and results: docs/whole-face.md.

Step 1, `grid` (klone, CPU): for each label map, read the class id at every ground sample of a
wide grid around the view (lateral d 1-20 m, along-street a +-20 m, step 0.25 m, the same flat-
ground projection and constants as #201). Samples outside the frame hold 255. One compressed npz
per city: `grid_<city>.npz` with `view_id`, `source`, `labels` (uint8 [n, n_d, n_a]), `d`, `a`.

Step 2, `check` (Mac): the baseline band (d 3-15, |a| <= 15) rebuilt from the grid must match the
committed view_bands.jsonl.gz histograms ('all', 'near', 'far') exactly, for every view.

    python scripts/whole_face.py grid --labels <work>/labels --out grid_laurens.npz
    python scripts/whole_face.py check --grid grid_laurens.npz \
        --bands docs/data/nosidewalk_laurens/view_bands.jsonl.gz
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nosidewalk_zeroshot as nz  # noqa: E402

GRID_LATERAL_M = (1.0, 20.0)
GRID_ALONG_M = 20.0
OUTSIDE = 255


def grid_axes(lateral=GRID_LATERAL_M, along=GRID_ALONG_M, step=nz.BAND_STEP_M):
    """The 1-D d and a axes of the grid; nz.band_ground_points builds the same meshgrid.

    >>> d, a = grid_axes()
    >>> len(d), len(a), float(d[0]), float(d[-1]), float(a[0]), float(a[-1])
    (77, 161, 1.0, 20.0, -20.0, 20.0)
    """
    d = np.arange(lateral[0], lateral[1] + 1e-9, step)
    a = np.arange(-along, along + 1e-9, step)
    return d, a


def grid_pixels(lateral=GRID_LATERAL_M, along=GRID_ALONG_M):
    """(row, col) per grid sample, shaped [n_d, n_a]; -1 where the sample is outside the view.

    Uses nz.band_pixels with the grid's extent, so the projection is #201's own code."""
    d, a = grid_axes(lateral, along)
    bp = nz.band_pixels(lateral=lateral, along=along)
    di = np.rint((bp['d'] - d[0]) / nz.BAND_STEP_M).astype(int)
    ai = np.rint((bp['a'] - a[0]) / nz.BAND_STEP_M).astype(int)
    assert np.allclose(d[di], bp['d']) and np.allclose(a[ai], bp['a'])
    row = np.full((len(d), len(a)), -1, dtype=np.int64)
    col = np.full((len(d), len(a)), -1, dtype=np.int64)
    row[di, ai] = bp['row']
    col[di, ai] = bp['col']
    return row, col


def band_mask(d, a, lateral=nz.BAND_LATERAL_M, along=nz.BAND_ALONG_M):
    """Boolean [n_d, n_a] of grid samples inside a band (inclusive edges, as band_ground_points)."""
    eps = 1e-9
    D, A = np.meshgrid(d, a, indexing='ij')
    return (D >= lateral[0] - eps) & (D <= lateral[1] + eps) & (np.abs(A) <= along + eps)


def cmd_grid(args):
    from PIL import Image
    labels = Path(args.labels)
    pngs = sorted(labels.rglob('*.png'))
    if args.limit:
        pngs = pngs[:args.limit]
    d, a = grid_axes()
    row, col = grid_pixels()
    inside = row >= 0
    out = np.full((len(pngs), len(d), len(a)), OUTSIDE, dtype=np.uint8)
    for i, png in enumerate(pngs):
        lab = np.asarray(Image.open(png))
        if lab.shape != (nz.VIEW_SIZE, nz.VIEW_SIZE):
            raise ValueError(f'{png}: shape {lab.shape}')
        if lab.max() >= OUTSIDE:
            raise ValueError(f'{png}: class id {lab.max()} collides with OUTSIDE')
        out[i][inside] = lab[row[inside], col[inside]]
        if (i + 1) % 1000 == 0:
            print(f'grid: {i + 1}/{len(pngs)}', flush=True)
    manifest = json.loads((labels / 'segment_manifest.json').read_text())
    np.savez_compressed(
        args.out, labels=out, d=d, a=a,
        view_id=np.array([p.stem for p in pngs]), source=np.array([p.parent.name for p in pngs]),
        id2label=json.dumps(manifest['id2label']), model_revision=str(manifest.get('model_revision')))
    print(f'grid: {len(pngs)} views, grid {len(d)}x{len(a)} -> {args.out}')


def load_grid(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def histograms(labels, mask, n_cls):
    """Per-view class histogram over a band mask; labels [n, n_d, n_a] -> [n, n_cls].

    The 90-degree view clips the nominal band (the baseline's d 3-15, |a| <= 15 holds 5,929
    ground samples, 3,545 in frame), so out-of-frame samples are skipped, as #201's
    band_pixels does.

    >>> lab = np.zeros((1, 2, 2), dtype=np.uint8); lab[0, 0, 0] = 3
    >>> histograms(lab, np.ones((2, 2), bool), 4).tolist()
    [[3, 0, 0, 1]]
    """
    v = labels[:, mask].astype(np.int64)            # [n, k]
    v = np.where(v == OUTSIDE, n_cls, v)             # out-of-frame samples: an extra, dropped bin
    n, w = v.shape[0], n_cls + 1
    off = (np.arange(n)[:, None] * w + v).ravel()
    return np.bincount(off, minlength=n * w).reshape(n, w)[:, :n_cls]


def cmd_check(args):
    g = load_grid(args.grid)
    n_cls = max(int(k) for k in json.loads(str(g['id2label']))) + 1
    base = band_mask(g['d'], g['a'])
    D = np.meshgrid(g['d'], g['a'], indexing='ij')[0]
    near = base & (D < nz.BAND_NEAR_FAR_SPLIT_M)
    far = base & ~(D < nz.BAND_NEAR_FAR_SPLIT_M)
    got = {k: histograms(g['labels'], m, n_cls) for k, m in
           (('all', base), ('near', near), ('far', far))}
    idx = {v: i for i, v in enumerate(g['view_id'].tolist())}
    n_ok = n_bad = 0
    seen = set()
    with gzip.open(args.bands, 'rt') as f:
        for line in f:
            r = json.loads(line)
            i = idx.get(r['view_id'])
            if i is None:
                raise SystemExit(f'check: {r["view_id"]} has a bands row but no grid row')
            seen.add(r['view_id'])
            ok = all(got[k][i].tolist() == r[k] for k in ('all', 'near', 'far'))
            n_ok += ok
            n_bad += not ok
            if not ok and n_bad <= 3:
                print('MISMATCH', r['view_id'])
    missing = set(idx) - seen
    print(f'check: {n_ok} views match, {n_bad} differ, {len(missing)} grid views without a bands row')
    if n_bad or missing:
        raise SystemExit(1)


# --- per-view features --------------------------------------------------------------------------

STRIP_WIDTH_M = (0.75, 4.0)    # a walkway run across d this wide is sidewalk-like
STRIP_WINDOW_M = 1.5           # lateral window the strip must stay inside
STRIP_MIN_ALONG_M = 4.0        # observed along-street extent a window needs to count


def run_lengths(x):
    """Length (in samples) of the run of True that each True element belongs to, along axis 1.

    >>> run_lengths(np.array([[[1], [1], [0], [1]]], bool))[0, :, 0].tolist()
    [2, 2, 0, 1]
    """
    n = x.shape[1]
    fwd = np.zeros(x.shape, np.int32)
    bwd = np.zeros(x.shape, np.int32)
    for i in range(n):
        fwd[:, i] = np.where(x[:, i], (fwd[:, i - 1] if i else 0) + 1, 0)
    for i in range(n - 1, -1, -1):
        bwd[:, i] = np.where(x[:, i], (bwd[:, i + 1] if i < n - 1 else 0) + 1, 0)
    return np.where(x, fwd + bwd - 1, 0)


def strip_scores(labels, d, a, walk_ids, occ_ids, lateral, along, step=nz.BAND_STEP_M):
    """Parallel-strip score per view: the largest fraction of observed along-street columns
    whose walkway, inside one STRIP_WINDOW_M lateral window of the band, belongs to a run
    across d of sidewalk width (STRIP_WIDTH_M). Sidewalks run along the street in a narrow
    band; driveway aprons, cross-street sidewalks, roads and pads labeled walkway do not.
    Returns (score [n] float with nan = unobserved, observed [n] bool).

    >>> d, a = np.arange(1, 5.01, .25), np.arange(-2, 2.01, .25)
    >>> lab = np.zeros((2, len(d), len(a)), np.uint8)
    >>> lab[0, 8:13, :] = 1                      # a 1.25 m strip along the whole street
    >>> lab[1, :, 6:10] = 1                      # a 1 m apron across all of d
    >>> s, ok = strip_scores(lab, d, a, [1], [], (1, 5), 2, .25)
    >>> [round(float(v), 2) for v in s]
    [1.0, 0.0]
    """
    walk = np.isin(labels, walk_ids)
    inframe = labels != OUTSIDE
    obs = inframe & ~np.isin(labels, occ_ids)
    w = run_lengths(walk) * step
    narrow = walk & (w >= STRIP_WIDTH_M[0] - 1e-9) & (w <= STRIP_WIDTH_M[1] + 1e-9)
    cols = np.abs(a) <= along + 1e-9
    k = int(round(STRIP_WINDOW_M / step))
    rows = np.where((d >= lateral[0] - 1e-9) & (d <= lateral[1] + 1e-9))[0]
    best = np.full(labels.shape[0], np.nan)
    min_cols = STRIP_MIN_ALONG_M / step
    for r0 in range(rows[0], rows[-1] - k + 2):
        sl = slice(r0, r0 + k)
        col_obs = obs[:, sl][:, :, cols].sum(1) * 2 >= k        # [n, n_cols]
        hit = narrow[:, sl][:, :, cols].any(1) & col_obs
        n_obs = col_obs.sum(1)
        frac = np.where(n_obs >= min_cols, hit.sum(1) / np.maximum(n_obs, 1), np.nan)
        best = np.fmax(best, frac)
    return best, ~np.isnan(best)


def view_values(g, cfg):
    """{view_id: value or None (unobserved)} for one config over one city's grid."""
    id2label = {int(k): v for k, v in json.loads(str(g['id2label'])).items()}
    n_cls = max(id2label) + 1
    ids = g['view_id'].tolist()
    if cfg['feature'] == 'share':
        h = histograms(g['labels'], band_mask(g['d'], g['a'], cfg['lateral'], cfg['along']), n_cls)
        out = {}
        for vid, row in zip(ids, h):
            s = nz.view_score(row, id2label)
            out[vid] = s['walk_share'] if s['observed'] else None
        return out
    if cfg['feature'] == 'strip':
        s, ok = strip_scores(g['labels'], g['d'], g['a'],
                             nz.class_ids(id2label, nz.WALKWAY_CLASSES),
                             nz.class_ids(id2label, nz.OCCLUDER_CLASSES),
                             cfg['lateral'], cfg['along'])
        return {vid: (float(v) if o else None) for vid, v, o in zip(ids, s, ok)}
    raise ValueError(cfg['feature'])


def pool_face(vals, how, cap=None):
    """nz.pool, plus 'capmean': the mean of min(value, cap)."""
    if how == 'capmean':
        v = [min(x, cap) for x in vals if x is not None]
        return nz.pool(v, 'mean')
    return nz.pool(vals, how)


def face_scores(views, vals, how, cap=None):
    """{face_uid: pooled score} from view rows (face_uid, view_id) and per-view values."""
    per = {}
    for v in views:
        if v['view_id'] not in vals:
            raise ValueError(f"{v['view_id']} has no grid row")
        per.setdefault(v['face_uid'], []).append(vals[v['view_id']])
    return {fu: pool_face(x, how, cap) for fu, x in per.items()}


# --- cities, configs, metrics -------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
LAU_DATA = REPO / 'docs' / 'data' / 'nosidewalk_laurens'
OUT_DIR = REPO / 'docs' / 'data' / 'whole_face'
SEATTLE_FULL_PRESENT_BUILT = 0.9   # SDOT built_frac at or above this = full present
TARGET_RECALL = nz.TARGET_RECALL
SWAP_MAX = nz.SWAP_COLLAPSED_MAX
DEV_AUC_GUARD = 0.02
SELECT_TIE = 0.01
SEED = 20261217
N_BOOT = nz.N_BOOT

BASELINE = {'lateral': (3.0, 15.0), 'along': 15.0, 'feature': 'share', 'pool': 'q75'}
GEOMETRIES = [((3.0, 15.0), 15.0), ((3.0, 15.0), 10.0), ((3.0, 15.0), 8.0),
              ((2.0, 15.0), 15.0), ((2.0, 15.0), 10.0), ((2.0, 15.0), 8.0)]
FEATURES = ('share', 'strip')
POOLS = ('q75', 'median', 'capmean')


def cfg_name(c):
    return f"lat{c['lateral'][0]:g}-{c['lateral'][1]:g}_al{c['along']:g}_{c['feature']}_{c['pool']}"


def stage_configs(stage, best=None):
    """Stage 1: geometry x feature at q75 (12 configs). Stage 2: pools on stage 1's winner."""
    if stage == 1:
        return [{'lateral': lat, 'along': al, 'feature': f, 'pool': 'q75'}
                for f in FEATURES for lat, al in GEOMETRIES]
    return [dict(best, pool=p) for p in POOLS]


def _f(v):
    return None if v in (None, '') else float(v)


def load_laurens():
    import nosidewalk_laurens as nl
    faces = []
    for r in nz.read_csv(LAU_DATA / 'face_scores.csv'):
        faces.append({'face_uid': r['face_uid'], 'street_edge_id': int(r['street_edge_id']),
                      'split': r['split'], 'stratum': 'D' if r['pattern'] == 'AP' else 'O',
                      'weight': 1.0, 'pattern': r['pattern'],
                      'tfull': r['truth_full'] if r['truth_full'] in ('absent', 'present') else None,
                      'truth': r['truth'],
                      'ref': {'gsv': _f(r['score_gsv']), 'mly': _f(r['score_mly'])}})
    views = {src: nl.rendered_views(LAU_DATA, src) for src in ('gsv', 'mly')}
    return faces, views


def load_seattle(sp_face, data=nz.DATA_DIR, work=None, sources=('gsv', 'mly')):
    work = Path(work or data)
    sp = {nz.face_uid(r['street_edge_id'], r['ps_side']): r for r in nz.read_csv(sp_face)}
    ref = {r['face_uid']: r for r in nz.read_csv(Path(data) / 'face_scores.csv')} \
        if (Path(data) / 'face_scores.csv').exists() else {}
    faces = []
    for r in nz.read_csv(Path(data) / 'face_sample.csv'):
        built = float(sp[r['face_uid']]['built_frac'])
        t = ('absent' if r['truth2'] == 'none' else
             'present' if built >= SEATTLE_FULL_PRESENT_BUILT else None)
        rr = ref.get(r['face_uid'], {})
        faces.append({'face_uid': r['face_uid'], 'street_edge_id': int(r['street_edge_id']),
                      'split': r['split'], 'stratum': r['stratum'], 'weight': float(r['weight']),
                      'tfull': t, 'truth': 'absent' if r['truth2'] == 'none' else 'present',
                      'built_frac': built,
                      'ref': {'gsv': _f(rr.get('score')), 'mly': _f(rr.get('mly_score'))}})
    views = {src: nz.read_csv(work / f'views_{src}.csv') for src in sources
             if (work / f'views_{src}.csv').exists()}
    return faces, views


def scores_for(cfg, grid, views, cap=None):
    vals = view_values(grid, cfg)
    return {src: face_scores(vv, vals, cfg['pool'], cap) for src, vv in views.items()}, vals


def capmean_cap(seattle_dev_present_vals):
    """capmean's cap: the median view value over Seattle-dev full-present faces' views."""
    v = [x for x in seattle_dev_present_vals if x is not None]
    return float(np.median(v)) if v else None


def fit_tau(faces, sc):
    """Seattle-dev tau for one source's scores: weighted, full-face truth, recall target 0.67."""
    rr = [f for f in faces if f['split'] == 'dev' and f['tfull'] and sc.get(f['face_uid']) is not None]
    return nz.threshold_for_recall([sc[f['face_uid']] for f in rr],
                                   [f['tfull'] == 'absent' for f in rr],
                                   [f['weight'] for f in rr])


def block(faces, sc, tau=None, truth='tfull', weighted=False):
    """AUC (lower score = absent) and, at tau, recall, specificity, precision."""
    rr = [f for f in faces if f[truth] in ('absent', 'present') and sc.get(f['face_uid']) is not None]
    out = {'n': len(rr)}
    if not rr:
        return out
    s = [sc[f['face_uid']] for f in rr]
    y = [f[truth] == 'absent' for f in rr]
    w = [f['weight'] for f in rr] if weighted else None
    out['n_absent'] = sum(y)
    out['auc'] = nz.weighted_auc(s, y, w)
    if tau is not None:
        pred = [x <= tau for x in s]
        prec, rec = nz.precision_recall(pred, y, w)
        ww = w or [1.0] * len(y)
        neg = sum(wi for wi, yy in zip(ww, y) if not yy)
        spec = sum(wi for wi, p, yy in zip(ww, pred, y) if not yy and not p) / neg if neg else None
        out.update(recall=rec, specificity=spec, precision=prec)
    return out


def swap_auc(faces, sc, weighted=True):
    """Side-swap null on discordant streets: score each D face with its OTHER face's score."""
    d = [f for f in faces if f['stratum'] == 'D']
    sw = {f['face_uid']: sc.get(nz.other_face(f['face_uid'])) for f in d}
    return block(d, sw, truth='truth', weighted=weighted).get('auc')


def evaluate(cfg, sea, lau, grids, split, cap=None, sea_split=None):
    """Metrics of one config: Seattle (weighted) and Laurens (unweighted), per source."""
    sea_faces, sea_views = sea
    lau_faces, lau_views = lau
    s_sc, s_vals = scores_for(cfg, grids['seattle'], sea_views, cap)
    l_sc, _ = scores_for(cfg, grids['laurens'], lau_views, cap)
    taus = {src: fit_tau(sea_faces, s_sc[src]) for src in s_sc}
    ss = sea_split or split
    sf = [f for f in sea_faces if f['split'] == ss]
    lf = [f for f in lau_faces if f['split'] == split]
    out = {'config': cfg_name(cfg), 'cfg': {**cfg, 'lateral': list(cfg['lateral'])},
           'cap': cap, 'taus': taus}
    for src in s_sc:
        out[f'seattle|{src}'] = block(sf, s_sc[src], taus[src], weighted=True)
        out[f'seattle|{src}|swap_auc'] = swap_auc(sf, s_sc[src])
        out[f'laurens|{src}'] = block(lf, l_sc[src], taus[src])
    return out, s_sc, l_sc


def load_all(args):
    grids = {'seattle': load_grid(args.grid_seattle), 'laurens': load_grid(args.grid_laurens)}
    return load_seattle(args.sp_face), load_laurens(), grids


def cmd_reproduce(args):
    """Gate: the baseline config through this code reproduces #201's and #208's committed
    face scores (q75 walk_share, GSV and Mapillary) on every face."""
    sea, lau, grids = load_all(args)
    bad = 0
    for city, (faces, views) in (('seattle', sea), ('laurens', lau)):
        sc, _ = scores_for(BASELINE, grids[city], views)
        for src in sc:
            n = 0
            for f in faces:
                a, b = sc[src].get(f['face_uid']), f['ref'][src]
                if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-5 * 1.0001):
                    bad += 1
                    if bad <= 5:
                        print('MISMATCH', city, src, f['face_uid'], a, b)
                n += a is not None
            print(f'reproduce: {city} {src}: {n} scored faces checked')
    if bad:
        raise SystemExit(f'reproduce: {bad} faces differ')
    print('reproduce: OK, baseline matches the committed face scores')


def cap_for(cfg, sea, grids):
    """capmean's cap for cfg's geometry and feature, from Seattle-dev full-present GSV views."""
    faces, views = sea
    vals = view_values(grids['seattle'], cfg)
    present = {f['face_uid'] for f in faces if f['split'] == 'dev' and f['tfull'] == 'present'}
    return capmean_cap([vals[v['view_id']] for v in views['gsv'] if v['face_uid'] in present])


def objective(m):
    v = [m[f'laurens|{s}'].get('auc') for s in ('gsv', 'mly')]
    return None if None in v else sum(v) / 2


def n_changes(cfg):
    return sum(cfg[k] != BASELINE[k] for k in BASELINE)


def select(results, base):
    """The pre-registered rule (docs/whole-face.md section 3): highest Laurens-dev full-face AUC
    (mean of GSV and Mapillary) among configs that keep Seattle-dev GSV full-face AUC within
    DEV_AUC_GUARD of the baseline and keep the side-swap null collapsed; a config within
    SELECT_TIE of the best goes to the one with fewer changes from the baseline."""
    floor = base['seattle|gsv']['auc'] - DEV_AUC_GUARD
    ok = [m for m in results if m['seattle|gsv']['auc'] >= floor - 1e-12
          and (m['seattle|gsv|swap_auc'] is None or m['seattle|gsv|swap_auc'] <= SWAP_MAX)
          and objective(m) is not None]
    top = max(objective(m) for m in ok)
    near = [m for m in ok if objective(m) >= top - SELECT_TIE - 1e-12]
    return min(near, key=lambda m: (n_changes(m['cfg']), -objective(m)))


def cmd_dev(args):
    sea, lau, grids = load_all(args)
    stage1 = []
    for cfg in stage_configs(1):
        m, _, _ = evaluate(cfg, sea, lau, grids, 'dev')
        stage1.append(m)
        print(f"{m['config']:40s} obj {objective(m):.3f}  sea-gsv {m['seattle|gsv']['auc']:.3f}  "
              f"swap {m['seattle|gsv|swap_auc']}")
    base = next(m for m in stage1 if m['config'] == cfg_name(BASELINE))
    best1 = select(stage1, base)
    b = {k: best1['cfg'][k] for k in BASELINE}
    b['lateral'] = tuple(b['lateral'])
    stage2 = []
    for cfg in stage_configs(2, b):
        cap = cap_for(cfg, sea, grids) if cfg['pool'] == 'capmean' else None
        m, _, _ = evaluate(cfg, sea, lau, grids, 'dev', cap)
        stage2.append(m)
        print(f"{m['config']:40s} obj {objective(m):.3f}  sea-gsv {m['seattle|gsv']['auc']:.3f}  cap {cap}")
    final = select(stage2 + [base], base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nz.write_json(out / 'dev_grid.json', {'stage1': stage1, 'stage2': stage2,
                                          'baseline': base['config'], 'stage1_winner': best1['config']})
    nz.write_json(out / 'selection.json', {'selected': final['config'], 'cfg': final['cfg'],
                                           'cap': final['cap'], 'baseline': base['config'],
                                           'objective': objective(final),
                                           'baseline_objective': objective(base)})
    print(f"selected {final['config']} (objective {objective(final):.3f} vs baseline {objective(base):.3f})")


BAND_ORACLE_CARDS = REPO / 'docs' / 'data' / 'band_oracle' / 'cards.csv'


def committed_sha(path):
    """sha256 of a file that must be committed and unmodified (refuses otherwise)."""
    import subprocess
    rel = str(Path(path).resolve().relative_to(REPO))
    st = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', rel],
                        capture_output=True, text=True, check=True).stdout.strip()
    tracked = subprocess.run(['git', '-C', str(REPO), 'ls-files', '--error-unmatch', rel],
                             capture_output=True, text=True).returncode == 0
    if st or not tracked:
        raise SystemExit(f'{rel} must be committed and unmodified before held-out scoring')
    return nz.sha256_file(path)


def paired(faces, base_sc, arm_sc, tau_b, tau_a, weighted, n_boot):
    """Point and street-cluster bootstrap CI of arm minus baseline: AUC, recall, specificity,
    precision (full-face truth). One street resample feeds both arms."""
    def fn(rows):
        b = block(rows, base_sc, tau_b, weighted=weighted)
        a = block(rows, arm_sc, tau_a, weighted=weighted)
        return {k: (a[k] - b[k]) if a.get(k) is not None and b.get(k) is not None else None
                for k in ('auc', 'recall', 'specificity', 'precision')}
    rr = [f for f in faces if f['tfull']]
    point = fn(rr)
    reps = nz.bootstrap(rr, fn, n_boot, SEED)
    return {'diff': point, 'ci95': {k: nz.ci(reps, k) for k in point},
            'baseline': block(rr, base_sc, tau_b, weighted=weighted),
            'arm': block(rr, arm_sc, tau_a, weighted=weighted)}


def cmd_heldout(args):
    sel_path = Path(args.out) / 'selection.json'
    sel_sha = committed_sha(sel_path)
    prereg_sha = committed_sha(REPO / 'docs' / 'whole-face.md')
    sel = json.loads(sel_path.read_text())
    arm = {**sel['cfg'], 'lateral': tuple(sel['cfg']['lateral'])}
    sea, lau, grids = load_all(args)
    grids['holdout'] = load_grid(args.grid_holdout)
    hold = load_seattle(args.sp_face, data=OUT_DIR / 'seattle_holdout', work=args.holdout_work,
                        sources=('gsv',))
    oracle_streets = {int(r['face_uid'].split(':')[1]) for r in nz.read_csv(BAND_ORACLE_CARDS)
                      if r.get('face_uid')}
    res = {'selection_sha256': sel_sha, 'prereg_sha256': prereg_sha, 'selected': sel['selected'],
           'baseline': cfg_name(BASELINE)}
    sc = {}
    for name, cfg, cap in (('baseline', BASELINE, None), ('arm', arm, sel.get('cap'))):
        s_sc, _ = scores_for(cfg, grids['seattle'], sea[1], cap)
        l_sc, _ = scores_for(cfg, grids['laurens'], lau[1], cap)
        h_sc, _ = scores_for(cfg, grids['holdout'], hold[1], cap)
        taus = {src: fit_tau(sea[0], s_sc[src]) for src in s_sc}
        sc[name] = (s_sc, l_sc, h_sc, taus)
    (sb, lb, hb, tb), (sa, la, ha, ta) = sc['baseline'], sc['arm']
    res['taus'] = {'baseline': tb, 'arm': ta}
    lt = [f for f in lau[0] if f['split'] == 'test']
    lt_no = [f for f in lt if f['street_edge_id'] not in oracle_streets]
    for src in ('gsv', 'mly'):
        res[f'laurens_test|{src}'] = paired(lt, lb[src], la[src], tb[src], ta[src], False, args.n_boot)
        res[f'laurens_test_no_oracle|{src}'] = paired(lt_no, lb[src], la[src], tb[src], ta[src],
                                                      False, args.n_boot)
        res[f'seattle_test|{src}'] = paired([f for f in sea[0] if f['split'] == 'test'],
                                            sb[src], sa[src], tb[src], ta[src], True, args.n_boot)
    res['seattle_holdout|gsv'] = paired(hold[0], hb['gsv'], ha['gsv'], tb['gsv'], ta['gsv'],
                                        True, args.n_boot)
    res['seattle_holdout|gsv|swap_auc'] = {'baseline': swap_auc(hold[0], hb['gsv']),
                                           'arm': swap_auc(hold[0], ha['gsv'])}
    res['passes'] = passes(res)
    nz.write_json(Path(args.out) / 'heldout_metrics.json', res)
    print(json.dumps(res['passes'], indent=1))


def passes(res):
    """The pre-registered held-out bars (docs/whole-face.md section 4), per source."""
    out = {}
    for src in ('gsv', 'mly'):
        m = res[f'laurens_test|{src}']
        c = m['ci95']
        out[f'laurens|{src}|auc_gain'] = c['auc'] is not None and c['auc'][0] > 0
        out[f'laurens|{src}|recall'] = (m['diff']['recall'] is not None and m['diff']['recall'] >= 0.10
                                        and m['diff']['specificity'] is not None
                                        and m['diff']['specificity'] >= -0.05)
    h = res['seattle_holdout|gsv']['diff']
    out['seattle_holdout|gsv|auc_noninferior'] = h['auc'] is not None and h['auc'] >= -0.02
    out['seattle_holdout|gsv|precision_noninferior'] = (h['precision'] is not None
                                                        and h['precision'] >= -0.05)
    sw = res['seattle_holdout|gsv|swap_auc']['arm']
    out['seattle_holdout|gsv|swap_collapsed'] = sw is not None and sw <= SWAP_MAX
    return out


PANEL_PX = 400
WALK_RGB = (40, 220, 60)
CURB_RGB = (250, 210, 30)
OCC_RGB = (200, 60, 200)


def cmd_diagnose(args):
    """Contact sheet per face (klone: needs views and label maps). One row per view: the photo
    with the scored band undimmed and walkway pixels tinted, then the whole label map coded
    walkway / curb / occluder / other, so walkway found outside the band shows too."""
    from PIL import Image, ImageDraw
    import band_oracle as bo
    mask, nf_row = bo.band_mask()
    seg = json.loads((Path(args.labels) / 'segment_manifest.json').read_text())
    id2label = {int(k): v for k, v in seg['id2label'].items()}
    lut = np.zeros((256, 3), np.uint8) + 90
    for ids, rgb in ((nz.class_ids(id2label, nz.WALKWAY_CLASSES), WALK_RGB),
                     (nz.class_ids(id2label, nz.CURB_CLASSES), CURB_RGB),
                     (nz.class_ids(id2label, nz.OCCLUDER_CLASSES), OCC_RGB)):
        lut[ids] = rgb
    walk_ids = nz.class_ids(id2label, nz.WALKWAY_CLASSES)
    want = set(Path(args.faces).read_text().split())
    views = [r for f in args.views_csv for r in nz.read_csv(f) if r['face_uid'] in want]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_face = {}
    for v in views:
        by_face.setdefault((v['face_uid'], v['source']), []).append(v)
    bp = nz.band_pixels()
    for (fu, src), vs in sorted(by_face.items()):
        vs.sort(key=lambda v: float(v['s_m']))
        sheet = Image.new('RGB', (2 * PANEL_PX, len(vs) * (PANEL_PX + 18)), 'white')
        dr = ImageDraw.Draw(sheet)
        for i, v in enumerate(vs):
            img = next(iter(Path(args.views).rglob(v['view_id'] + '.jpg')), None)
            lab = Path(args.labels) / v['source'] / (v['view_id'] + '.png')
            y = i * (PANEL_PX + 18)
            if img is None or not lab.exists():
                dr.text((4, y + 4), f"{v['view_id']}: missing", fill='red')
                continue
            a = np.asarray(Image.open(img).convert('RGB')).astype(np.float32)
            L = np.asarray(Image.open(lab))
            walk = np.isin(L, walk_ids)
            a[~mask] *= 0.45
            a[mask & walk] = 0.4 * a[mask & walk] + 0.6 * np.array(WALK_RGB)
            a[nf_row - 1:nf_row + 1, :40] = a[nf_row - 1:nf_row + 1, -40:] = 255
            share = nz.view_score(np.bincount(L[bp['row'], bp['col']], minlength=max(id2label) + 1),
                                  id2label)['walk_share']
            p1 = Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize((PANEL_PX, PANEL_PX))
            p2 = Image.fromarray(lut[L]).resize((PANEL_PX, PANEL_PX), Image.NEAREST)
            sheet.paste(p1, (0, y + 18))
            sheet.paste(p2, (PANEL_PX, y + 18))
            dr.text((4, y + 3), f"{v['view_id']}  s={float(v['s_m']):.0f} m  date={v['date']}  "
                    f"walk_share={share if share is None else round(share, 3)}", fill='black')
        sheet.save(out / f"{fu.replace(':', '_')}_{src}.jpg", quality=80)
    print(f'diagnose: {len(by_face)} face sheets -> {out}')


HOLDOUT_SEED = 20261217
HOLDOUT_DIR = Path(__file__).resolve().parents[1] / 'docs' / 'data' / 'whole_face' / 'seattle_holdout'


def cmd_holdout(args):
    """A fresh Seattle sample for held-out scoring: #201's sampler and strata, a new seed, and
    every street #201 sampled (either face, dev or test) removed from the population first."""
    used = {int(r['street_edge_id']) for r in nz.read_csv(args.exclude)}
    sp = nz.read_csv(args.sp_face)
    streets = nz.load_streets(args.streets)
    faces = [r for r in nz.eligible_faces(sp, streets) if int(r['street_edge_id']) not in used]
    sample, pop, smp = nz.draw_sample(faces, seed=HOLDOUT_SEED)
    for r in sample:                       # built_frac decides the full-face tier later
        src = next(f for f in faces if int(f['street_edge_id']) == r['street_edge_id']
                   and f['ps_side'] == r['street_side'])
        r['built_frac'] = round(float(src['built_frac']), 4)
        r['split'] = 'holdout'        # draw_sample's dev/test split does not apply here
    hit = {r['street_edge_id'] for r in sample} & used
    assert not hit, f'held-out sample reuses #201 streets: {sorted(hit)[:5]}'
    out = Path(args.out)
    nz.write_csv(out / 'face_sample.csv', sample)
    edges = sorted({r['street_edge_id'] for r in sample})
    nz.write_json(out / 'edges.geojson', {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': streets[e]['coords']},
         'properties': {'street_edge_id': e, 'way_type': streets[e]['way_type'],
                        'osm_way_id': streets[e]['osm_way_id'], 'osm_ways': streets[e]['osm_ways'],
                        'region_name': streets[e]['region_name']}} for e in edges]})
    nz.write_json(out / 'population.json', {
        'seed': HOLDOUT_SEED, 'n_excluded_streets': len(used),
        'n_eligible_faces_after_exclusion': len(faces), 'population_by_stratum': pop,
        'sample_by_stratum': smp, 'n_sampled_streets': len(edges),
        'inputs': {'sp_face_sha256': nz.sha256_file(args.sp_face),
                   'streets_sha256': nz.sha256_file(args.streets),
                   'exclude_sha256': nz.sha256_file(args.exclude)}})
    print(f'holdout: excluded {len(used)} streets; eligible faces {len(faces)}; '
          f'population {pop}; sample {smp}; streets {len(edges)}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('grid')
    s.add_argument('--labels', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--limit', type=int, default=0)
    s = sub.add_parser('check')
    s.add_argument('--grid', required=True)
    s.add_argument('--bands', required=True)
    for name in ('reproduce', 'dev'):
        s = sub.add_parser(name)
        s.add_argument('--grid-seattle', required=True)
        s.add_argument('--grid-laurens', required=True)
        s.add_argument('--sp-face', required=True)
        s.add_argument('--out', default=str(OUT_DIR))
    s = sub.add_parser('heldout')
    s.add_argument('--grid-seattle', required=True)
    s.add_argument('--grid-laurens', required=True)
    s.add_argument('--grid-holdout', required=True)
    s.add_argument('--holdout-work', required=True, help='dir with the hold-out views_gsv.csv')
    s.add_argument('--sp-face', required=True)
    s.add_argument('--out', default=str(OUT_DIR))
    s.add_argument('--n-boot', type=int, default=N_BOOT)
    s = sub.add_parser('diagnose')
    s.add_argument('--faces', required=True, help='file of face_uids, whitespace-separated')
    s.add_argument('--views-csv', nargs='+', required=True)
    s.add_argument('--views', required=True)
    s.add_argument('--labels', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('holdout')
    s.add_argument('--sp-face', required=True)
    s.add_argument('--streets', required=True)
    s.add_argument('--exclude', default=str(nz.DATA_DIR / 'face_sample.csv'))
    s.add_argument('--out', default=str(HOLDOUT_DIR))
    args = p.parse_args(argv)
    {'grid': cmd_grid, 'check': cmd_check, 'reproduce': cmd_reproduce, 'dev': cmd_dev, 'heldout': cmd_heldout, 'diagnose': cmd_diagnose, 'holdout': cmd_holdout}[args.cmd](args)


if __name__ == '__main__':
    main()
