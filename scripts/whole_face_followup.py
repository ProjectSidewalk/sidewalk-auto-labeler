#!/usr/bin/env python3
"""Whole-face follow-up diagnostics on existing data (issue 246). EXPLORATORY, not pre-registered.

After the held-out run (docs/whole-face.md section 7: not adopted; ranking up, operating point
down) and Neon's review of a multi-city plan (docs/data/whole_face/neon_review_2026-12-18_*),
these four checks use only data already spent or unsealed. The sealed Laurens confirmation set
is not read.

  a  high-specificity tail: partial AUC (FPR <= 0.05, 0.02) and recall at specificity 0.98 and
     0.99, for the four lateral 3-15 m, +-15 m configs, paired street-cluster bootstrap vs baseline
  b  threshold instability: bootstrap Seattle dev, refit tau (tau_at_spec) at several targets,
     and read specificity and recall out of sample on Seattle test and the Seattle hold-out
  c  urban form: Seattle faces by street-network density (km of PS street per km^2 within
     400 m), population vs sample, and per-tercile operating points at the frozen taus
  d  Mapillary scale: Seattle vs Laurens Mapillary capture geometry (pano offset from the
     centerline toward the face) and what it does to view values, face scores and tau

Truth: Jon's corrected dev truth (truth_overrides.json), as in dev selection.

    SP=../Planning/reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz
    W=~/Git/labeler-wt/whole-face-246
    python scripts/whole_face_followup.py --grid-seattle $W/grid_seattle.npz \
        --grid-laurens $W/grid_laurens.npz --grid-holdout $W/grid_holdout.npz \
        --holdout-work $W/holdout_work --streets $W/streets_seattle.geojson --sp-face $SP

The blind sheet of the hold-out's exact-zero present faces (plus decoys), one card per face:

    python scripts/whole_face_followup.py zero-sheet --grid-holdout $W/grid_holdout.npz \
        --holdout-work $W/holdout_work --sp-face $SP --raw $W/zero_sheet_raw --out $W/zero_sheet
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nosidewalk_zeroshot as nz  # noqa: E402
import whole_face as wf  # noqa: E402

OUT = wf.OUT_DIR / 'followup'
OVERRIDES = wf.OUT_DIR / 'diagnosis' / 'truth_overrides.json'
N_BOOT = 1000
SEED = 20261218
FPR_MAX = (0.05, 0.02)
SPEC_AT = (0.98, 0.99)
DENSITY_RADIUS_M = 400.0
DENSITY_STEP_M = 20.0
TARGETS = (None, 0.99, 0.98)      # None = the frozen target from selection.json

CONFIGS = {wf.cfg_name(c): c for c in (
    wf.BASELINE,
    {**wf.BASELINE, 'pool': 'median'},
    {**wf.BASELINE, 'feature': 'strip'},
    {**wf.BASELINE, 'feature': 'strip', 'pool': 'median'})}
BASE = wf.cfg_name(wf.BASELINE)


# --- weighted ROC tail ----------------------------------------------------------------------------

def roc(s, y, w):
    """ROC points (fpr, tpr) for 'absent' (y True) predicted when score <= t, weighted.

    >>> roc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0], [1, 1, 1, 1])[1].tolist()
    [0.0, 0.5, 1.0, 1.0, 1.0]
    """
    s, y, w = np.asarray(s, float), np.asarray(y, bool), np.asarray(w, float)
    order = np.argsort(s, kind='mergesort')
    s, y, w = s[order], y[order], w[order]
    tp, fp = np.cumsum(w * y), np.cumsum(w * ~y)
    last = np.r_[s[1:] != s[:-1], True]          # one point per distinct threshold
    P, N = tp[-1], fp[-1]
    return np.r_[0.0, fp[last] / N], np.r_[0.0, tp[last] / P]


def pauc(fpr, tpr, fmax):
    """Area under ROC for FPR in [0, fmax], divided by fmax (1.0 = perfect).

    >>> f, t = roc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0], [1, 1, 1, 1])
    >>> pauc(f, t, 0.05)
    1.0
    """
    x = np.r_[fpr[fpr < fmax], fmax]
    yv = np.interp(x, fpr, tpr)
    # where fpr has a vertical step at x, interp takes the first; take the upper value
    for i, xi in enumerate(x):
        yv[i] = tpr[fpr <= xi].max()
    return float(np.sum(np.diff(x) * yv[:-1]) / fmax)


def recall_at_spec(fpr, tpr, spec):
    ok = fpr <= 1 - spec + 1e-12
    return float(tpr[ok].max())


def tail(rows, sc, weighted):
    rr = [f for f in rows if f['tfull'] and sc.get(f['face_uid']) is not None]
    y = [f['tfull'] == 'absent' for f in rr]
    if not any(y) or all(y):
        return {}
    s = [sc[f['face_uid']] for f in rr]
    w = [f['weight'] if weighted else 1.0 for f in rr]
    fpr, tpr = roc(s, y, w)
    out = {'n': len(rr), 'n_absent': sum(y), 'auc': nz.weighted_auc(s, y, w if weighted else None)}
    for m in FPR_MAX:
        out[f'pauc_{m}'] = pauc(fpr, tpr, m)
    for t in SPEC_AT:
        out[f'recall_at_spec_{t}'] = recall_at_spec(fpr, tpr, t)
    return out


def check_a(sets):
    keys = ['auc'] + [f'pauc_{m}' for m in FPR_MAX] + [f'recall_at_spec_{t}' for t in SPEC_AT]
    res = {}
    for name, (rows, scs, weighted) in sets.items():
        common = [f for f in rows if f['tfull'] and all(sc.get(f['face_uid']) is not None
                                                         for sc in scs.values())]
        point = {c: tail(common, scs[c], weighted) for c in scs}

        def fn(rr):
            b = tail(rr, scs[BASE], weighted)
            out = {}
            for c in scs:
                if c == BASE:
                    continue
                a = tail(rr, scs[c], weighted)
                for k in keys:
                    out[f'{c}|{k}'] = (a[k] - b[k]) if k in a and k in b else None
            return out
        reps = nz.bootstrap(common, fn, N_BOOT, SEED)
        diffs = {c: {k: {'diff': point[c][k] - point[BASE][k],
                         'ci95': nz.ci(reps, f'{c}|{k}')} for k in keys}
                 for c in scs if c != BASE}
        res[name] = {'n_common': len(common), 'weighted': weighted, 'point': point,
                     'vs_baseline': diffs}
        print(f'[a] {name}: n {len(common)}, absent {point[BASE]["n_absent"]}')
        for c in scs:
            p = point[c]
            print(f'    {c:30s} auc {p["auc"]:.3f} pauc.05 {p["pauc_0.05"]:.3f} '
                  f'pauc.02 {p["pauc_0.02"]:.3f} rec@.98 {p["recall_at_spec_0.98"]:.3f} '
                  f'rec@.99 {p["recall_at_spec_0.99"]:.3f}')
    return res


# --- b: threshold instability --------------------------------------------------------------------

def op(rows, sc, tau):
    return wf.block(rows, sc, tau, weighted=True)


def check_b(sea, hold, scores, target0):
    dev = [f for f in sea if f['split'] == 'dev']
    test = [f for f in sea if f['split'] == 'test']
    res = {}
    for c, (s_sea, s_hold) in scores.items():
        r = {'dev_lowest_present': sorted(
            ({'face_uid': f['face_uid'], 'score': s_sea[f['face_uid']], 'weight': f['weight']}
             for f in wf._full(dev, s_sea) if f['tfull'] == 'present'),
            key=lambda d: d['score'])[:5]}
        for tg in TARGETS:
            t = target0 if tg is None else tg
            tau0 = wf.tau_at_spec(dev, s_sea, t)

            def fn(rr):
                tau = wf.tau_at_spec(rr, s_sea, t)
                a, b = op(test, s_sea, tau), op(hold, s_hold, tau)
                return {'tau': tau, 'test_spec': a.get('specificity'), 'test_recall': a.get('recall'),
                        'hold_spec': b.get('specificity'), 'hold_recall': b.get('recall')}
            reps = nz.bootstrap([f for f in dev if f['tfull']], fn, N_BOOT, SEED)
            q = {k: [float(np.nanpercentile([x[k] for x in reps if x[k] is not None], p))
                     for p in (5, 50, 95)] for k in reps[0]}
            a, b = op(test, s_sea, tau0), op(hold, s_hold, tau0)
            r[f'target_{t:.4f}'] = {
                'tau_dev': tau0, 'test_at_tau_dev': {k: a.get(k) for k in ('specificity', 'recall')},
                'hold_at_tau_dev': {k: b.get(k) for k in ('specificity', 'recall')},
                'bootstrap_q05_q50_q95': q}
            print(f'[b] {c:30s} target {t:.4f} tau {tau0:.4f} (q05-q95 {q["tau"][0]:.4f}-{q["tau"][2]:.4f}) '
                  f'hold spec {b["specificity"]:.3f} [{q["hold_spec"][0]:.3f},{q["hold_spec"][2]:.3f}] '
                  f'recall {b["recall"]:.3f} [{q["hold_recall"][0]:.3f},{q["hold_recall"][2]:.3f}]')
        # a bigger fit set: Seattle dev + test, read on the hold-out only
        dt = [f for f in sea if f['tfull']]
        tau_dt = wf.tau_at_spec(dt, s_sea, target0)
        b = op(hold, s_hold, tau_dt)
        r['fit_dev_plus_test'] = {'tau': tau_dt, 'n_present': sum(f['tfull'] == 'present' for f in wf._full(dt, s_sea)),
                                  'hold': {k: b.get(k) for k in ('specificity', 'recall')}}
        res[c] = r
    return res


# --- c: urban form -------------------------------------------------------------------------------

def density_index(streets, lat0=47.6):
    """Sample every street every DENSITY_STEP_M in a local metre grid; returns a lookup.

    lat0 sets the local equirectangular scale; it defaults to Seattle's 47.6 so the published
    cuts (13.7 / 16.4 km/km^2) reproduce. Other cities pass their own latitude (city-qc does).
    """
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110540
    pts = []
    for st in streets.values():
        c = st['coords']
        for (x1, y1), (x2, y2) in zip(c[:-1], c[1:]):
            ax, ay, bx, by = x1 * kx, y1 * ky, x2 * kx, y2 * ky
            n = max(1, int(math.hypot(bx - ax, by - ay) // DENSITY_STEP_M))
            for i in range(n):
                pts.append((ax + (bx - ax) * i / n, ay + (by - ay) * i / n, math.hypot(bx - ax, by - ay) / n))
    cell = DENSITY_RADIUS_M
    grid = defaultdict(list)
    for x, y, l in pts:
        grid[(int(x // cell), int(y // cell))].append((x, y, l))

    def at(lng, lat):
        x, y = lng * kx, lat * ky
        cx, cy = int(x // cell), int(y // cell)
        tot = 0.0
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for px, py, l in grid.get((cx + i, cy + j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 <= DENSITY_RADIUS_M ** 2:
                        tot += l
        return tot / 1000 / (math.pi * (DENSITY_RADIUS_M / 1000) ** 2)   # km per km^2
    return at


def midpoint(coords):
    """Mean vertex (lng, lat): close enough to the middle for a 400 m density radius."""
    return sum(c[0] for c in coords) / len(coords), sum(c[1] for c in coords) / len(coords)


def check_c(args, sea, hold, scores, taus):
    streets = nz.load_streets(args.streets)
    at = density_index(streets)
    sp = nz.read_csv(args.sp_face)
    pop = nz.eligible_faces(sp, streets)
    dens = {}
    for e in {int(r['street_edge_id']) for r in pop} | {f['street_edge_id'] for f in sea + hold}:
        if e in streets:
            dens[e] = at(*midpoint(streets[e]['coords']))
    pd = np.array([dens[int(r['street_edge_id'])] for r in pop])
    cuts = np.percentile(pd, [100 / 3, 200 / 3]).tolist()

    def terc(e):
        d = dens[e]
        return 'low' if d < cuts[0] else 'mid' if d < cuts[1] else 'high'
    res = {'cuts_km_per_km2': cuts, 'radius_m': DENSITY_RADIUS_M,
           'population': {}, 'sample_unweighted': {}, 'sample_weighted': {}}
    for t in ('low', 'mid', 'high'):
        sel = [r for r in pop if terc(int(r['street_edge_id'])) == t]
        res['population'][t] = {'faces': len(sel), 'share': len(sel) / len(pop),
                                'absent_share': sum(r['truth2'] == 'none' for r in sel) / len(sel)}
    for name, rows in (('seattle_201', sea), ('seattle_holdout', hold)):
        full = [f for f in rows if f['tfull']]
        tot_w = sum(f['weight'] for f in full)
        res['sample_unweighted'][name] = {t: sum(terc(f['street_edge_id']) == t for f in full) / len(full)
                                          for t in ('low', 'mid', 'high')}
        res['sample_weighted'][name] = {t: sum(f['weight'] for f in full if terc(f['street_edge_id']) == t) / tot_w
                                        for t in ('low', 'mid', 'high')}
    # how Jon's rated faces sit (the 16 checked dev faces, Seattle ones)
    ov = json.loads(OVERRIDES.read_text())['faces']
    res['jon_checked_seattle_faces'] = {fu: terc(int(fu.split(':')[1])) for fu in ov if fu.startswith('seattle:')
                                        and int(fu.split(':')[1]) in dens}
    per = {}
    for c, (s_sea, s_hold) in scores.items():
        per[c] = {}
        for name, rows, sc in (('seattle_201', sea, s_sea), ('seattle_holdout', hold, s_hold)):
            for t in ('low', 'mid', 'high'):
                rr = [f for f in rows if terc(f['street_edge_id']) == t]
                b = wf.block(rr, sc, taus[c], weighted=True)
                per[c][f'{name}|{t}'] = {k: b.get(k) for k in ('n', 'n_absent', 'auc', 'specificity', 'recall', 'precision')}
                fa = [f for f in rr if f['tfull'] == 'present' and sc.get(f['face_uid']) is not None]
                per[c][f'{name}|{t}']['n_present'] = len(fa)
                per[c][f'{name}|{t}']['false_alarms'] = sum(sc[f['face_uid']] <= taus[c] for f in fa)
    res['by_tercile'] = per
    print(f'[c] density cuts {cuts[0]:.1f} / {cuts[1]:.1f} km/km2; population absent share '
          + ', '.join(f"{t} {res['population'][t]['absent_share']:.2f}" for t in ('low', 'mid', 'high')))
    for name in ('seattle_201', 'seattle_holdout'):
        print(f'    {name} unweighted sample: ' + ', '.join(f'{t} {v:.2f}' for t, v in res['sample_unweighted'][name].items())
              + ' | weighted: ' + ', '.join(f'{t} {v:.2f}' for t, v in res['sample_weighted'][name].items()))
    for c in per:
        print(f'    {c}: ' + '; '.join(
            f"{k.split('|')[1]} spec {v['specificity']:.3f} FA {v['false_alarms']}/{v['n_present']} rec "
            + (f"{v['recall']:.2f}" if v.get('recall') is not None else '-') + f" (abs {v['n_absent']})"
            for k, v in per[c].items() if k.startswith('seattle_holdout')))
    return res


# --- d: Mapillary scale --------------------------------------------------------------------------

def check_d(sea_views, lau_views, grids, sea, lau, target):
    """Pano offset toward the scored face (m; + = the pano stands on that face's side of the
    centerline), view values by offset bin, and Seattle's Mapillary tau with and without
    off-centre panos."""
    res = {}
    faces = {f['face_uid']: f for f in sea + lau}
    for c in (wf.BASELINE, {**wf.BASELINE, 'feature': 'strip'}):
        name = wf.cfg_name(c)
        out = {}
        for city, views, grid in (('seattle', sea_views['mly'], grids['seattle']),
                                  ('laurens', lau_views['mly'], grids['laurens'])):
            vals = wf.view_values(grid, c)
            bins = defaultdict(list)
            for v in views:
                off = float(v['cross_m']) * (1 if v['street_side'] == 'left' else -1)
                f = faces.get(v['face_uid'])
                if f is None or f['tfull'] != 'present':
                    continue
                b = 'toward>4' if off > 4 else 'away>4' if off < -4 else 'centre<=4'
                bins[b].append(vals[v['view_id']])
            out[city] = {b: {'n_views': len(x), 'observed': sum(v is not None for v in x) / len(x),
                             'median_value': float(np.median([v for v in x if v is not None]))
                             if any(v is not None for v in x) else None}
                         for b, x in sorted(bins.items())}
            for split_views, tag in ((views, 'all'),
                                     ([v for v in views if abs(float(v['cross_m'])) <= 4], 'centre_only')):
                sc = wf.face_scores(split_views, vals, c['pool'])
                fl = [faces[fu] for fu in sc if fu in faces]
                tau = wf.tau_at_spec(fl, sc, target, weighted=city == 'seattle')
                b = wf.block(fl, sc, tau, weighted=city == 'seattle')
                out[city][f'tau_{tag}'] = tau
                out[city][f'block_{tag}'] = {k: b.get(k) for k in ('n', 'n_absent', 'auc', 'coverage')}
        res[name] = out
        for city in ('seattle', 'laurens'):
            o = out[city]
            print(f'[d] {name} {city}: ' + '; '.join(
                f"{b} n {o[b]['n_views']} obs {o[b]['observed']:.2f} med {o[b]['median_value']}"
                for b in ('toward>4', 'centre<=4', 'away>4') if b in o)
                  + f" | tau all {o['tau_all']:.4f} centre {o['tau_centre_only']:.4f}")
    # capture geometry
    geo = {}
    for city, views in (('seattle', sea_views['mly']), ('laurens', lau_views['mly'])):
        panos = {v['pano_id']: abs(float(v['cross_m'])) for v in views}
        x = np.array(list(panos.values()))
        geo[city] = {'n_panos': len(x), 'abs_cross_q25_q50_q75': np.percentile(x, [25, 50, 75]).tolist(),
                     'share_over_4m': float((x > 4).mean()), 'share_over_5m': float((x > 5).mean())}
    mp = nz.read_csv(nz.DATA_DIR / 'mly_panos.csv')
    geo['seattle']['make_model'] = Counter(f"{r['make']} {r['model']}" for r in mp).most_common(6)
    by = defaultdict(list)
    for r in mp:
        by[f"{r['make']} {r['model']}"].append(abs(float(r['cross_m'])))
    geo['seattle']['median_abs_cross_by_model'] = {k: float(np.median(v)) for k, v in by.items() if len(v) >= 10}
    res['capture'] = geo
    print(f"[d] capture: {json.dumps(geo)}")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for a in ('--grid-seattle', '--grid-laurens', '--grid-holdout', '--holdout-work', '--streets', '--sp-face'):
        p.add_argument(a, required=True)
    p.add_argument('--only', default='abcd')
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    sel = json.loads((wf.OUT_DIR / 'selection.json').read_text())
    target = sel['spec_target']
    sea, lau, grids = wf.load_all(args, OVERRIDES)
    grids['holdout'] = wf.load_grid(args.grid_holdout)
    hold = wf.load_seattle(args.sp_face, data=wf.OUT_DIR / 'seattle_holdout', work=args.holdout_work,
                           sources=('gsv',))
    sc = {c: {'sea': wf.scores_for(cfg, grids['seattle'], sea[1]),
              'lau': wf.scores_for(cfg, grids['laurens'], lau[1]),
              'hold': wf.scores_for(cfg, grids['holdout'], hold[1])} for c, cfg in CONFIGS.items()}
    sea_dev = [f for f in sea[0] if f['split'] == 'dev']
    taus = {c: wf.tau_at_spec(sea_dev, sc[c]['sea']['gsv'], target) for c in CONFIGS}
    inputs = {k: nz.sha256_file(getattr(args, k)) for k in ('grid_seattle', 'grid_laurens', 'grid_holdout',
                                                              'streets', 'sp_face')}
    meta = {'exploratory': True, 'seed': SEED, 'n_boot': N_BOOT, 'spec_target': target, 'taus': taus,
            'truth_overrides_sha256': nz.sha256_file(OVERRIDES), 'inputs_sha256': inputs}
    if 'a' in args.only:
        sets = {'seattle_201|gsv': (sea[0], {c: sc[c]['sea']['gsv'] for c in CONFIGS}, True),
                'seattle_holdout|gsv': (hold[0], {c: sc[c]['hold']['gsv'] for c in CONFIGS}, True),
                'laurens|gsv': (lau[0], {c: sc[c]['lau']['gsv'] for c in CONFIGS}, False),
                'laurens|mly': (lau[0], {c: sc[c]['lau']['mly'] for c in CONFIGS}, False)}
        nz.write_json(OUT / 'a_high_spec_tail.json', {**meta, 'sets': check_a(sets)})
    if 'b' in args.only:
        nz.write_json(OUT / 'b_threshold_instability.json', {**meta, 'configs': check_b(
            sea[0], hold[0], {c: (sc[c]['sea']['gsv'], sc[c]['hold']['gsv']) for c in CONFIGS}, target)})
    if 'c' in args.only:
        nz.write_json(OUT / 'c_urban_form.json', {**meta, **check_c(
            args, sea[0], hold[0], {c: (sc[c]['sea']['gsv'], sc[c]['hold']['gsv']) for c in CONFIGS}, taus)})
    if 'd' in args.only:
        nz.write_json(OUT / 'd_mapillary_scale.json', {**meta, **check_d(sea[1], lau[1], grids, sea[0], lau[0], target)})


# --- the zero-score sheet (blind) ----------------------------------------------------------------

ZERO_SEED = 20261218
ZERO_DECOYS = 4               # per decoy kind
ZERO_VERDICTS = [
    ('yes', 'yes', 'sidewalk runs along this side at this spot'),
    ('some', 'some', 'a piece: it starts, ends, or is a short stretch'),
    ('no', 'no', 'no sidewalk along this side at this spot'),
    ('cant_tell', "can't tell", 'blocked, blurry, or not enough to judge'),
]
ZERO_INTRO = """<p>Sides of Seattle blocks, in random order: some have a sidewalk, some do not. Each card is
<strong>one photo</strong>: the camera stands in the street and looks sideways and down at
<em>one</em> side of the block. Cards are grouped by side ("Side 07, photo 2 of 5") and run along the
block in order (<code>s</code> = metres from the block's start). The first and last 12 m of a block are
never shown.</p>
<p><strong>Click a photo</strong> to open its full 360&deg; panorama and drag to look up and down the
block from that spot. Use it whenever the photo alone is not enough.</p>
<p>For each photo: at this spot, is there a sidewalk (a paved walkway) along <em>this</em> side? A cross
street's sidewalk, a walk to a door, a driveway, a building-front walk behind a parking lot and a paved
road shoulder do not count. If cars, trees or bins hide part of a sidewalk that clearly runs on behind
them, answer <strong>yes</strong>.</p>
<p><strong>Please add a note</strong> whenever the answer is not obvious: the sidewalk is far back from the
road, on a different level, under construction, or the photo points the wrong way. A note about the
whole side (from looking around) is welcome on any of its photos.</p>"""


def zero_faces(hold, grid):
    """Present hold-out faces scoring exactly 0 under any of the four configs (targets), plus
    seeded decoys: absent faces at 0 under all four, present faces above 0 under all four."""
    import random
    sc = {n: wf.scores_for(c, grid, hold[1])['gsv'] for n, c in CONFIGS.items()}
    full = [f for f in hold[0] if f['tfull'] and all(sc[n].get(f['face_uid']) is not None for n in sc)]
    target = sorted({f['face_uid'] for f in full if f['tfull'] == 'present'
                     and any(sc[n][f['face_uid']] == 0 for n in sc)})
    abs0 = sorted(f['face_uid'] for f in full if f['tfull'] == 'absent'
                  and all(sc[n][f['face_uid']] == 0 for n in sc))
    pres = sorted(f['face_uid'] for f in full if f['tfull'] == 'present'
                  and all(sc[n][f['face_uid']] > 0 for n in sc))
    rng = random.Random(ZERO_SEED)
    sel = {'targets': target, 'decoys_absent_zero': rng.sample(abs0, ZERO_DECOYS),
           'decoys_present_positive': rng.sample(pres, ZERO_DECOYS), 'seed': ZERO_SEED,
           'scores': {fu: {n: sc[n][fu] for n in sc} for fu in target}}
    order = sel['targets'] + sel['decoys_absent_zero'] + sel['decoys_present_positive']
    rng.shuffle(order)
    sel['key'] = {f'side{i:02d}': fu for i, fu in enumerate(order, 1)}   # opaque card ids
    return sel


def fetch_panos(pano_ids, pano_dir):
    """Full GSV equirects (4096 x 2048, as the views were cut from) as review_sheet pano scripts."""
    import io
    import sources.gsv as gsv
    from panorama import fetch_panorama
    from review_sheet import pano_script
    pano_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, pid in enumerate(sorted(pano_ids), 1):
        dst = pano_dir / f'{pid}.js'
        if dst.exists():
            continue
        m, _ = gsv.fetch_metadata_with_retry(pid)
        img = fetch_panorama(m) if m is not None else None
        if img is None:
            failed.append(pid)
            continue
        buf = io.BytesIO()
        img.convert('RGB').save(buf, 'JPEG', quality=82)
        dst.write_text(pano_script(pid, buf.getvalue()), encoding='ascii')
        print(f'  pano {i}/{len(pano_ids)}', flush=True)
    return failed


def zero_sheet(argv):
    """Blind sheet of the hold-out's exact-zero present faces plus decoys: one card per view
    (grouped by face, in order along the block), each opening its full panorama. Writes
    <out>/faces.json (the key: keep it out of Jon's sight until he has rated) and, once every view
    is in --raw, <out>/sheet/index.html; otherwise <out>/views_to_fetch.txt."""
    from review_sheet import build_card_sheet
    import shutil
    p = argparse.ArgumentParser(prog='whole_face_followup.py zero-sheet')
    for a in ('--grid-holdout', '--holdout-work', '--sp-face', '--raw', '--out'):
        p.add_argument(a, required=True)
    args = p.parse_args(argv)
    hold = wf.load_seattle(args.sp_face, data=wf.OUT_DIR / 'seattle_holdout', work=args.holdout_work,
                           sources=('gsv',))
    sel = zero_faces(hold, wf.load_grid(args.grid_holdout))
    out, raw = Path(args.out), Path(args.raw)
    out.mkdir(parents=True, exist_ok=True)
    nz.write_json(out / 'faces.json', sel)
    views = defaultdict(list)
    for v in hold[1]['gsv']:
        if v['face_uid'] in sel['key'].values():
            views[v['face_uid']].append(v)
    missing = [v['view_id'] for vv in views.values() for v in vv if not (raw / f"{v['view_id']}.jpg").exists()]
    if missing:
        (out / 'views_to_fetch.txt').write_text('\n'.join(missing) + '\n')
        print(f'{len(missing)} views missing from {raw}: listed in {out / "views_to_fetch.txt"}')
        return
    sheet = out / 'sheet'
    failed = fetch_panos({v['pano_id'] for vv in views.values() for v in vv}, sheet / 'pano')
    (sheet / 'img').mkdir(parents=True, exist_ok=True)
    cards = []
    for cid, fu in sel['key'].items():
        vv = sorted(views[fu], key=lambda v: float(v['s_m']))
        for k, v in enumerate(vv, 1):
            vid = f'{cid}_{k}'
            shutil.copyfile(raw / f"{v['view_id']}.jpg", sheet / 'img' / f'{vid}.jpg')
            lab = f"Side {cid[4:]}, photo {k} of {len(vv)} (s = {float(v['s_m']):.0f} m, {v['date']})"
            card = {'id': vid, 'label': lab, 'img': f'img/{vid}.jpg',
                    'alt': f'{lab}: looking sideways and down at this side of the block'}
            if v['pano_id'] not in failed:
                yaw = (float(v['view_heading_deg']) + 180) % 360 - 180   # equirect centre = 0
                card.update(pano_id=v['pano_id'], yaw=round(yaw, 1), pitch=nz.VIEW_PITCH_DEG / 2)
            cards.append(card)
    html = build_card_sheet(sheet='whole_face_zero_views_246', title='Sidewalk along this side? (issue 246)',
                            intro_html=ZERO_INTRO, question='is there sidewalk along this side here?',
                            verdicts=ZERO_VERDICTS, cards=cards,
                            export_name='whole_face_zero_246_verdicts.json', card_min_px=520)
    (sheet / 'index.html').write_text(html, encoding='utf-8', newline='\n')
    print(f'{sheet / "index.html"}: {len(cards)} cards, {len(sel["key"])} sides '
          f'({len(sel["targets"])} targets); panos failed: {failed}')


# --- segmenters on the zero sheet's photos -------------------------------------------------------

FOLLOW = wf.OUT_DIR / 'followup'


def zero_photo_truth():
    """{view_id: 'yes'|'no'} from Jon's export plus zero_check_corrections.json. The narrow-walkway
    definition turns a side's 'no' photos into 'yes' where that side's override cites it; can't
    tell is left out."""
    raw = json.loads((FOLLOW / 'zero_check_jonf_2026-12-18.json').read_text())['cards']
    corr = json.loads((FOLLOW / 'zero_check_corrections.json').read_text())
    key = json.loads((FOLLOW / 'zero_sheet_key.json').read_text())['key']
    narrow = {s for s, o in corr['side'].items() if 'narrow_walkway' in o['why']}
    out = {}
    for cid, c in raw.items():
        v = corr['photo'].get(cid, {}).get('to', c['verdict'])
        if cid.rsplit('_', 1)[0] in narrow and v == 'no':
            v = 'yes'
        if v in ('yes', 'no'):
            out[cid] = v
    return out, key


def zero_seg(argv):
    """Each segmenter's walkway share (baseline band, #201's view_score) on the zero sheet's photos,
    against Jon's per-photo verdicts: AUC (yes vs no), and how many 'yes' photos it sees as empty."""
    p = argparse.ArgumentParser(prog='whole_face_followup.py zero-seg')
    p.add_argument('--holdout-work', required=True, help='Mask2Former-Vistas bands (the baseline)')
    p.add_argument('--arms', required=True, help='dir of <map>/work/{view_bands.jsonl,bands_meta.json}')
    args = p.parse_args(argv)
    truth, key = zero_photo_truth()
    views = defaultdict(list)
    for v in nz.read_csv(Path(args.holdout_work) / 'views_gsv.csv'):
        views[v['face_uid']].append(v)
    cid_of = {}
    for cid, fu in key.items():
        for k, v in enumerate(sorted(views[fu], key=lambda v: float(v['s_m'])), 1):
            cid_of[v['view_id']] = f'{cid}_{k}'
    arms = {'mask2former-vistas (baseline)': Path(args.holdout_work)}
    for d in sorted(Path(args.arms).glob('*/work')):
        arms[d.parent.name] = d
    res = {}
    for name, d in arms.items():
        id2 = {int(k): v for k, v in json.loads((d / 'bands_meta.json').read_text())['id2label'].items()}
        share = {}
        with open(d / 'view_bands.jsonl', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                if r['view_id'] in cid_of:
                    sc = nz.view_score(r['all'], id2)
                    share[cid_of[r['view_id']]] = sc['walk_share'] if sc['observed'] else None
        rows = [(cid, truth[cid], share.get(cid)) for cid in truth]
        obs = [(t, s) for _, t, s in rows if s is not None]
        y = [t == 'no' for t, _ in obs]
        res[name] = {'n_photos': len(rows), 'n_observed': len(obs),
                     'auc_yes_vs_no': nz.weighted_auc([s for _, s in obs], y),
                     'yes_photos_empty': sum(t == 'yes' and s is not None and s < 0.02 for _, t, s in rows),
                     'no_photos_walkway': sum(t == 'no' and s is not None and s >= 0.02 for _, t, s in rows),
                     'n_yes_observed': sum(t == 'yes' for t, _ in obs), 'n_no_observed': sum(y),
                     'share': share}
        print(f"{name:32s} AUC {res[name]['auc_yes_vs_no']:.3f}  yes photos read empty "
              f"{res[name]['yes_photos_empty']}/{res[name]['n_yes_observed']}  no photos with walkway "
              f"{res[name]['no_photos_walkway']}/{res[name]['n_no_observed']}  observed {len(obs)}/{len(rows)}")
    nz.write_json(FOLLOW / 'zero_segmenters.json', {'exploratory': True, 'empty_below': 0.02,
                                                    'truth': truth, 'arms': res})

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'zero-sheet':
        zero_sheet(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == 'zero-seg':
        zero_seg(sys.argv[2:])
    else:
        main()
