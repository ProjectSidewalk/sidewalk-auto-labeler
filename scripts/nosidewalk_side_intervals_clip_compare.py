"""Amendment B2 of docs/nosidewalk-side-intervals-eval.md (#220): R' (side-clipped footprints) vs R, M and Q.

Reads the per-face readouts of section 2 (``face_readout.csv``, arm R) and of the clipped run
(``face_readout_clip.csv``, arm R'), pairs them by face, and computes AUC, recall, false-alarm rate and
precision for Q (q75 <= 0.28), R, R' and M (min view <= 0.28), with paired differences and the
street-cluster bootstrap of section 2 (strata, 2,000 reps, seed 20261127). Writes ``clip_compare.json``.

Usage::

    python scripts/nosidewalk_side_intervals_eval.py ... --clip-side      # writes face_readout_clip.csv
    python scripts/nosidewalk_side_intervals_clip_compare.py
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np  # noqa: E402

import nosidewalk_side_intervals_eval as ev  # noqa: E402

DATA = REPO_ROOT / 'docs/overnight/data/nosidewalk_side_intervals_eval'
ARMS = ('Q', 'R', 'Rc', 'M')          # Rc = R' (clipped)
PAIRS = (('Rc', 'R'), ('Rc', 'M'), ('Rc', 'Q'), ('R', 'Q'), ('M', 'Q'))
C035_FACE = 'columbus-oh:26850:left'  # card c035's side (B1 build notes)


def load(data):
    base = {(r['city'], r['face_uid']): r for r in ev.read_csv(data / 'face_readout.csv')}
    clip = {(r['city'], r['face_uid']): r for r in ev.read_csv(data / 'face_readout_clip.csv')}
    assert set(base) == set(clip)
    rows = []
    for k, b in base.items():
        c = clip[k]
        assert (b['q75'], b['min_view'], b['tier'], b['split']) == (c['q75'], c['min_view'], c['tier'], c['split'])
        q, m = float(b['q75']), float(b['min_view'])
        rows.append({'city': b['city'], 'face_uid': b['face_uid'], 'edge': int(b['face_uid'].split(':')[1]),
                     'stratum': b['stratum'], 'split': b['split'], 'truth': b['truth'], 'tier': b['tier'],
                     'score': {'Q': -q, 'R': float(b['absent_fraction']), 'Rc': float(c['absent_fraction']),
                               'M': -m},
                     'call': {'Q': q <= ev.TAU, 'R': b['R_call'] == '1', 'Rc': c['R_call'] == '1',
                              'M': m <= ev.TAU},
                     'verdict': {'R': b['verdict'], 'Rc': c['verdict']},
                     'n_intervals': {'R': int(b['n_intervals']), 'Rc': int(c['n_intervals'])},
                     'observed_m': {'R': float(b['observed_m']), 'Rc': float(c['observed_m'])},
                     'span_m': float(c['span_m'])})
    return rows


def block(rows):
    pos = np.array([r['truth'] == 'absent' for r in rows])
    out = {}
    for a in ARMS:
        out[f'auc_{a}'] = ev.auc(np.array([r['score'][a] for r in rows]), pos)
        for k, v in ev.rates(np.array([r['call'][a] for r in rows]), pos).items():
            out[f'{k}_{a}'] = v
    for a, b in PAIRS:
        for k in ('auc', 'recall', 'far', 'precision'):
            out[f'd_{k}_{a}{b}'] = out[f'{k}_{a}'] - out[f'{k}_{b}']
    return out


def bootstrap(rows, n_boot=ev.N_BOOT, seed=ev.BOOT_SEED):
    """Section 2's street-cluster bootstrap within strata, for this module's block()."""
    by_street, strat = defaultdict(list), {}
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
        for k, v in block([rows[i] for i in idx]).items():
            if not isinstance(v, int):
                reps[k].append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in reps.items()}


def select(rows, absent_tier, negatives):
    """Faces of one set: absent faces of ``absent_tier`` ('all' = any) vs present faces of ``negatives``
    ('present' = every present face, else that tier)."""
    out = []
    for r in rows:
        if r['truth'] == 'absent' and absent_tier in ('all', r['tier']):
            out.append(r)
        elif r['truth'] == 'present' and negatives in ('present', r['tier']):
            out.append(r)
    return out


def rule(point, ci, a, b):
    better = (ci[f'd_auc_{a}{b}'][0] > 0 and ci[f'd_recall_{a}{b}'][0] > 0 and point[f'precision_{a}'] >= 0.90)
    worse = ci[f'd_auc_{a}{b}'][1] < 0
    return 'BETTER' if better else ('WORSE' if worse else 'INCONCLUSIVE')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, default=DATA)
    args = ap.parse_args(argv)
    rows = load(args.data)
    res = {'arms': {'Q': 'q75 <= 0.28', 'R': 'readout (section 2)', 'Rc': "readout, side-clipped (R', B2)",
                    'M': 'min view <= 0.28'}, 'cities': {}}
    for city in ('columbus', 'laurens'):
        test = [r for r in rows if r['city'] == city and r['split'] == 'test']
        sets = [('partial', 'present'), ('full', 'present'), ('all', 'present')]
        if city == 'columbus':
            sets += [('partial', 'present_clean'), ('full', 'present_clean')]
        cm = {}
        for at, neg in sets:
            sub = select(test, at, neg)
            pt = block(sub)
            ci = bootstrap(sub)
            cm[f'{at}_vs_{neg}'] = {'n_faces': len(sub), 'point': pt, 'ci95': ci}
            print(city, at, neg, len(sub), flush=True)
        p = cm['partial_vs_present']
        f = cm['full_vs_present']
        cm['rule'] = {'Rc_vs_R': rule(p['point'], p['ci95'], 'Rc', 'R'),
                      'Rc_vs_M': rule(p['point'], p['ci95'], 'Rc', 'M'),
                      'full_guard_Rc_vs_Q': f['ci95']['d_auc_RcQ'][0] > -0.03}
        tiers = sorted({r['tier'] for r in test})
        cm['flag_rate_by_tier'] = {t: {a: sum(r['call'][a] for r in test if r['tier'] == t) for a in ARMS}
                                   | {'n': sum(r['tier'] == t for r in test)} for t in tiers}
        cm['unobserved_sides'] = {a: sum(r['verdict'][a] == 'unobserved' for r in test) for a in ('R', 'Rc')}
        cm['observed_share_median'] = {a: float(np.median([r['observed_m'][a] / r['span_m'] if r['span_m'] else 0
                                                           for r in test])) for a in ('R', 'Rc')}
        res['cities'][city] = cm
    c = next(r for r in rows if r['city'] == 'columbus' and r['face_uid'] == C035_FACE)
    res['card_c035'] = {'face_uid': C035_FACE, 'verdict': c['verdict'], 'n_intervals': c['n_intervals'],
                        'call': {a: c['call'][a] for a in ('R', 'Rc')}}
    rc, rl = res['cities']['columbus']['rule']['Rc_vs_R'], res['cities']['laurens']['rule']['Rc_vs_R']
    res['decision'] = ('RECOMMEND side clip' if rc == 'BETTER' and rl != 'WORSE' else 'NO RECOMMENDATION')
    (args.data / 'clip_compare.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(json.dumps(res['cities']['columbus']['rule']), json.dumps(res['cities']['laurens']['rule']),
          res['decision'], res['card_c035'])


if __name__ == '__main__':
    main()
