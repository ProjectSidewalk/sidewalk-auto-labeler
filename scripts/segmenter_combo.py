#!/usr/bin/env python3
"""Segmenter combinations, Stage 1 screen (issue 246; docs/segmenter-bench.md section 4).

Combines the baseline (Mask2Former-Vistas) per-view walkway share with one or two bench arms'
shares, from the committed band histograms only (no klone), and scores each candidate against the
baseline on whole-face truth with threshold-free readings: Seattle #201 sample (GSV, HT-weighted)
and Laurens (GSV and Mapillary, unweighted), paired street-clustered bootstrap.

    SP=../Planning/reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz
    W=~/Git/labeler-wt/whole-face-246
    python scripts/segmenter_combo.py --grid-seattle $W/grid_seattle.npz \\
        --grid-laurens $W/grid_laurens.npz --sp-face $SP

The grids are read only for the sanity check (the baseline's histogram path must equal
`whole_face.view_values` on every view). Output: docs/data/segmenter_bench/combo/screen.json.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nosidewalk_zeroshot as nz  # noqa: E402
import whole_face as wf  # noqa: E402
import whole_face_followup as wff  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / 'docs' / 'data' / 'segmenter_bench'
OUT = BENCH / 'combo'
BASE_BANDS = {'seattle': REPO / 'docs' / 'overnight' / 'data' / 'nosidewalk_zeroshot',
              'laurens': REPO / 'docs' / 'data' / 'nosidewalk_laurens'}
DONORS = {'e': 'eomt-dinov3-ade', 'c': 'eomt-cityscapes'}
EMPTY = 0.02             # 9(f)'s "empty" line: the cascade's trigger
N_BOOT = 2000
SEED = 20261217
FPR = 0.05
# guards (point estimates, candidate minus baseline)
G_SEA_AUC, G_SEA_PAUC, G_SEA_DISC, G_LAU_AUC, G_LAU_PAUC, G_COV = -0.01, -0.02, -0.03, -0.02, -0.02, -0.02
PARSIMONY = 0.02
POOLS = ('q75', 'median')   # q75 decides; median is reported only


def read_shares(d):
    """{view_id: walk_share or None (unobserved)} from a dir's view_bands.jsonl.gz + bands_meta.json."""
    meta = json.loads((Path(d) / 'bands_meta.json').read_text())
    id2label = {int(k): v for k, v in meta['id2label'].items()}
    out = {}
    with gzip.open(Path(d) / 'view_bands.jsonl.gz', 'rt') as f:
        for line in f:
            r = json.loads(line)
            s = nz.view_score(r['all'], id2label)
            out[r['view_id']] = s['walk_share'] if s['observed'] else None
    return out


def calibration(base, arm):
    """Truth-free scale: mean(baseline share) / mean(arm share) over views both observe.

    >>> calibration({'a': 0.1, 'b': 0.3, 'c': None}, {'a': 0.2, 'b': 0.6, 'c': 0.5})
    0.5
    """
    both = [v for v in base if base[v] is not None and arm.get(v) is not None]
    return float(np.mean([base[v] for v in both]) / np.mean([arm[v] for v in both]))


def combine(rule, b, donors):
    """One view's candidate value. `b` is the baseline share (None = unobserved, which stays None);
    `donors` maps 'e'/'c' to calibrated shares, None where that arm did not observe the view.

    >>> combine('mean2', 0.0, {'e': 0.2, 'c': None})
    0.1
    >>> combine('mean2', 0.1, {'e': None, 'c': 0.4})     # no ADE view: the baseline
    0.1
    >>> combine('max2', 0.1, {'e': 0.05, 'c': 0.9})
    0.1
    >>> combine('cascade3', 0.03, {'e': 0.5, 'c': 0.5})  # baseline not empty: untouched
    0.03
    >>> combine('cascade3', 0.0, {'e': 0.2, 'c': None})  # only observed donors average
    0.2
    >>> combine('cascade3', 0.01, {'e': 0.0, 'c': 0.0})  # never below the baseline
    0.01
    >>> combine('mean2', None, {'e': 0.3, 'c': 0.3}) is None
    True
    """
    if b is None:
        return None
    e = donors.get('e')
    if rule == 'baseline':
        return b
    if rule == 'mean2':
        return b if e is None else (b + e) / 2
    if rule == 'max2':
        return b if e is None else max(b, e)
    if rule == 'cascade3':
        if b >= EMPTY:
            return b
        obs = [x for x in (donors.get('e'), donors.get('c')) if x is not None]
        return max(b, float(np.mean(obs))) if obs else b
    raise ValueError(rule)


RULES = ('baseline', 'mean2', 'max2', 'cascade3')


def candidate_values(base, arms, k):
    """{rule: {view_id: value}} for every rule over one city's views."""
    out = {r: {} for r in RULES}
    for v, b in base.items():
        dn = {}
        for key, arm in DONORS.items():
            x = arms[arm].get(v)
            dn[key] = None if x is None else min(1.0, k[arm] * x)
        for r in RULES:
            out[r][v] = combine(r, b, dn)
    return out


def zero_mass(rows, sc, weighted, below=None):
    """Weighted share of full-present faces scoring exactly 0 (or < `below`)."""
    rr = [f for f in rows if f['tfull'] == 'present' and sc.get(f['face_uid']) is not None]
    if not rr:
        return None
    w = [f['weight'] if weighted else 1.0 for f in rr]
    hit = [(sc[f['face_uid']] == 0) if below is None else (sc[f['face_uid']] < below) for f in rr]
    return float(sum(wi for wi, h in zip(w, hit) if h) / sum(w))


def readings(rows, sc, weighted, disc=True):
    t = wff.tail(rows, sc, weighted)
    out = {'auc': t.get('auc'), 'pauc': wff.pauc(*wff.roc(
        [sc[f['face_uid']] for f in rows if f['tfull'] and sc.get(f['face_uid']) is not None],
        [f['tfull'] == 'absent' for f in rows if f['tfull'] and sc.get(f['face_uid']) is not None],
        [f['weight'] if weighted else 1.0 for f in rows if f['tfull'] and sc.get(f['face_uid']) is not None]),
        FPR) if t else None,
           'zero': zero_mass(rows, sc, weighted), 'zero_lt01': zero_mass(rows, sc, weighted, 0.01)}
    if disc:
        out['disc_auc'] = wf.disc_auc(rows, sc, weighted)
        out['swap_disc_auc'] = wf.disc_auc(rows, sc, weighted, swap=True)
    known = [f for f in rows if f['tfull'] in ('absent', 'present')]
    out['coverage'] = (sum(sc.get(f['face_uid']) is not None for f in known) / len(known)) if known else None
    return out


KEYS = ('auc', 'pauc', 'zero', 'zero_lt01', 'disc_auc', 'coverage')


def score_set(rows, scs, weighted):
    """Point readings per rule, and paired bootstrap CIs of rule minus baseline."""
    rows = [f for f in rows if f['tfull']]
    point = {r: readings(rows, scs[r], weighted) for r in scs}

    def fn(rr):
        b = readings(rr, scs['baseline'], weighted)
        out = {}
        for r in scs:
            if r == 'baseline':
                continue
            a = readings(rr, scs[r], weighted)
            for k in KEYS:
                out[f'{r}|{k}'] = (a[k] - b[k]) if a.get(k) is not None and b.get(k) is not None else None
        return out
    reps = nz.bootstrap(rows, fn, N_BOOT, SEED)
    diff = {r: {k: {'diff': (point[r][k] - point['baseline'][k])
                    if point[r].get(k) is not None and point['baseline'].get(k) is not None else None,
                    'ci95': nz.ci(reps, f'{r}|{k}')} for k in KEYS}
            for r in scs if r != 'baseline'}
    return {'n_faces': len(rows), 'point': point, 'vs_baseline': diff}


def decide(res):
    """Section 4's Stage 1 rule over the q75 results: ({rule: {...}}, winner or None)."""
    S, LG, LM = res['seattle|gsv'], res['laurens|gsv'], res['laurens|mly']
    out = {}
    for r in RULES[1:]:
        d = {k: s['vs_baseline'][r] for k, s in (('S', S), ('LG', LG), ('LM', LM))}
        for x in d:   # invariant, not a bar: no candidate can raise the exact-0 present share
            if d[x]['zero']['diff'] > 1e-12:
                raise SystemExit(f'invariant broken: {r} raised exact-0 present mass on {x}')
        prim = {'seattle_pauc': nz.ci_above_zero(d['S']['pauc']['ci95']),
                'laurens_gsv_auc': nz.ci_above_zero(d['LG']['auc']['ci95']),
                'laurens_mly_auc': nz.ci_above_zero(d['LM']['auc']['ci95'])}
        guards = {'seattle_auc': d['S']['auc']['diff'] >= G_SEA_AUC,
                  'seattle_pauc': d['S']['pauc']['diff'] >= G_SEA_PAUC,
                  'seattle_disc_auc': d['S']['disc_auc']['diff'] >= G_SEA_DISC,
                  'laurens_gsv_auc': d['LG']['auc']['diff'] >= G_LAU_AUC,
                  'laurens_mly_auc': d['LM']['auc']['diff'] >= G_LAU_AUC,
                  'laurens_gsv_pauc': d['LG']['pauc']['diff'] >= G_LAU_PAUC,
                  'laurens_mly_pauc': d['LM']['pauc']['diff'] >= G_LAU_PAUC,
                  'coverage': all(d[x]['coverage']['diff'] >= G_COV for x in d)}
        out[r] = {'primary': prim, 'guards': guards,
                  'passes': any(prim.values()) and all(guards.values())}
    return out, winner_of(out, S, LG, LM)


def winner_of(out, S, LG, LM):
    """Only passing candidates win. Ranking scalar: the Seattle pAUC gain if any passing candidate's
    Seattle pAUC CI is above 0, else the mean of its Laurens GSV and Mapillary AUC gains. A sole
    passing cascade3 wins; beside a passing two-segmenter candidate it must beat the best one by
    PARSIMONY on that scalar."""
    passing = [r for r in out if out[r]['passes']]
    if not passing:
        return None
    if any(out[r]['primary']['seattle_pauc'] for r in passing):
        rank = lambda r: S['vs_baseline'][r]['pauc']['diff']  # noqa: E731
    else:
        rank = lambda r: (LG['vs_baseline'][r]['auc']['diff'] + LM['vs_baseline'][r]['auc']['diff']) / 2  # noqa: E731
    two = [r for r in passing if r != 'cascade3']
    if not two:
        return 'cascade3'
    best = max(two, key=rank)
    if 'cascade3' in passing and rank('cascade3') - rank(best) >= PARSIMONY:
        return 'cascade3'
    return best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for a in ('--grid-seattle', '--grid-laurens', '--sp-face'):
        p.add_argument(a, required=True)
    args = p.parse_args(argv)
    sea, lau, grids = wf.load_all(args, wff.OVERRIDES)

    base = {c: read_shares(BASE_BANDS[c]) for c in BASE_BANDS}
    arms = {c: {a: read_shares(BENCH / a / c) for a in DONORS.values()} for c in BASE_BANDS}
    # sanity 1: the histogram path equals the grid path for the baseline, every view
    for c in BASE_BANDS:
        g = wf.view_values(grids[c], wf.BASELINE)
        bad = [v for v in g if (g[v] is None) != (base[c].get(v) is None)
               or (g[v] is not None and abs(g[v] - base[c][v]) > 1e-12)]
        if bad or set(g) - set(base[c]):
            raise SystemExit(f'sanity: {c} baseline histogram path differs on {len(bad)} views, e.g. {bad[:3]}')
    for c, (faces_views, srcs) in {'seattle': (sea[1], ('gsv',)), 'laurens': (lau[1], ('gsv', 'mly'))}.items():
        for pool in POOLS:
            ref = wf.scores_for({**wf.BASELINE, 'pool': pool}, grids[c], {s: faces_views[s] for s in srcs})
            for s in srcs:
                mine = wf.face_scores(faces_views[s], base[c], pool)
                if mine != ref[s]:
                    raise SystemExit(f'sanity: identity face scores differ from whole_face on {c}|{s}|{pool}')
    print('sanity: histogram path == grid path on every view and every identity face score')
    sea_gsv_views = {v['view_id'] for v in sea[1]['gsv']}
    k = {a: calibration({v: base['seattle'][v] for v in sea_gsv_views},
                        {v: arms['seattle'][a].get(v) for v in sea_gsv_views}) for a in DONORS.values()}
    vals = {c: candidate_values(base[c], arms[c], k) for c in BASE_BANDS}
    switched = {c: {r: float(np.mean([vals[c][r][v] != vals[c]['baseline'][v]
                                      for v in base[c] if base[c][v] is not None]))
                    for r in RULES[1:]} for c in BASE_BANDS}

    res = {}
    for pool in POOLS:
        sc = {r: {'sea': wf.face_scores(sea[1]['gsv'], vals['seattle'][r], pool),
                  'lau': {s: wf.face_scores(lau[1][s], vals['laurens'][r], pool) for s in ('gsv', 'mly')}}
              for r in RULES}
        res[pool] = {'seattle|gsv': score_set(sea[0], {r: sc[r]['sea'] for r in RULES}, True),
                     'laurens|gsv': score_set(lau[0], {r: sc[r]['lau']['gsv'] for r in RULES}, False),
                     'laurens|mly': score_set(lau[0], {r: sc[r]['lau']['mly'] for r in RULES}, False)}
    verdict, winner = decide(res['q75'])
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {'grid_seattle': nz.sha256_file(args.grid_seattle), 'grid_laurens': nz.sha256_file(args.grid_laurens),
              'sp_face': nz.sha256_file(args.sp_face), 'truth_overrides': nz.sha256_file(wff.OVERRIDES),
              'prereg': nz.sha256_file(REPO / 'docs' / 'segmenter-bench.md')}
    nz.write_json(OUT / 'screen.json', {'stage': 1, 'exploratory': True, 'seed': SEED, 'n_boot': N_BOOT,
                                        'calibration': k, 'switched_view_frac': switched,
                                        'results': res, 'decision': verdict, 'winner': winner,
                                        'inputs_sha256': inputs})
    for pool in POOLS:
        print(f'== pool {pool}' + (' (decides)' if pool == 'q75' else ' (reported)'))
        for s, rr in res[pool].items():
            print(f'  {s}  n={rr["n_faces"]}')
            for r in RULES:
                pt = rr['point'][r]
                line = f'    {r:9s} auc {pt["auc"]:.3f} pauc {pt["pauc"]:.3f} zero {pt["zero"]:.4f}'
                if r != 'baseline':
                    d = rr['vs_baseline'][r]
                    line += ''.join(f'  d{k} {d[k]["diff"]:+.3f} {d[k]["ci95"] and [round(x, 3) for x in d[k]["ci95"]]}'
                                    for k in ('auc', 'pauc', 'disc_auc') if d[k]['diff'] is not None)
                print(line)
    ref9a = json.loads((wff.OUT / 'a_high_spec_tail.json').read_text())['sets']
    for s9, rs in (('seattle_201|gsv', 'seattle|gsv'), ('laurens|gsv', 'laurens|gsv'), ('laurens|mly', 'laurens|mly')):
        p9, pm = ref9a[s9]['point'][wff.BASE], res['q75'][rs]['point']['baseline']
        print(f'9(a) ref {s9}: n {p9["n"]} auc {p9["auc"]:.4f} pauc {p9["pauc_0.05"]:.4f} | here auc {pm["auc"]:.4f} pauc {pm["pauc"]:.4f}')
    print('calibration', k, '\nswitched', switched)
    print('decision', json.dumps(verdict, indent=1), '\nwinner', winner)


if __name__ == '__main__':
    main()
