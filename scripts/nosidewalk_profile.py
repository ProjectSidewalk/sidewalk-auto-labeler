"""NoSidewalk along the street on Laurens, IA (issue #212): does a face's lowest views rank
faces better than q75, and do views beside expert labels show less walkway than other views
of the same side?

A STUDY, not production: nothing here is wired into main.py or send_to_ps.py. The
pre-registration, results, caveats and replication recipe are in docs/nosidewalk-profile.md.

What this adds to scripts/nosidewalk_laurens.py (imported as `nl`, and #201's module through
it as `nz`; neither file nor their committed data is edited):

- A stretch is one observed view (pano x side) at its pano's station along the street. The
  committed bands hold one histogram per view, so a side has about five samples, not one
  per metre (the doc's "What the committed data allows").
- Stretch truth from the expert label feet (the rule table in STRETCH RULES below, the
  doc's Pre-registration). Ids are city-scoped: laurens:<view_id>, laurens:<label_id>.
- Face statistics over a face's observed views: q75 (#201's pool), min, min2 (second
  lowest), run2 (minimum over station-adjacent pairs of the pair's maximum).

Subcommands, in order (all local, from committed files; no network):

    # truth and geometry only, no band score: one row per rendered study view
    python scripts/nosidewalk_profile.py stretches
    # dev only (33 Laurens streets, Seattle's dev split): selection, dev.json, prereg.json
    python scripts/nosidewalk_profile.py dev
    # stage 2, Jon's decision A: reads the test split once (written and unit-tested, not run)
    python scripts/nosidewalk_profile.py score --read-test face
    # every figure from committed files only
    python scripts/nosidewalk_profile.py figures

`score` refuses without --read-test, without a prereg.json whose input hashes and script
hash match, with uncommitted changes to this script, prereg.json or stretches.csv, and on a
second read of the same kind. Stdlib + numpy; matplotlib for figures.
"""
import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import nosidewalk_laurens as nl  # noqa: E402

nz = nl.nz

DATA_DIR = REPO_ROOT / 'docs' / 'data' / 'nosidewalk_profile'
FIG_DIR = REPO_ROOT / 'docs' / 'figures' / 'nosidewalk-profile'
LAURENS_DATA = nl.DATA_DIR
SEATTLE_DATA = nl.NZ_DATA
SCRIPT_PATH = Path(__file__).resolve()

# --- pre-registered constants (docs/nosidewalk-profile.md, "Pre-registration") ---------------
CITY = nl.CITY
SEED = nl.SEED                       # 20261208, #209's seed
N_BOOT = 2000
N_PERM = 2000
N_SHUFFLE = 200                      # run2 with station order shuffled (attribution)
SOURCES = nl.SOURCES
NEAR_M = 10.0                        # provisional (decision C)
FAR_M = 20.0                         # provisional (decision C)
SENS_RADII = {'truth_r7_15': (7.5, 15.0), 'truth_r15_30': (15.0, 30.0)}
SENSITIVITY_TRUTHS = ('truth_dist', 'truth_r7_15', 'truth_r15_30', 'truth_tag_absent',
                      'truth_edge_anchor_present')
TAG_NS = 'street has no sidewalks'
CANDIDATES = ('q75', 'min', 'min2', 'run2')          # also the tie-break order
TIERS = {'all': ('anchor', 'bounded', 'loose'), 'strict': ('anchor', 'bounded')}
MIN_FACE_VIEWS = nz.MIN_OBSERVED_PANOS               # 2
REACH_LATERAL_M = (3.0, 8.0)                         # sidewalk distance from the camera
SEATTLE_TAU = nl.SEATTLE_TAU_GSV                     # used for both sources, as in #209
READS = ('face', 'all')


# --- STRETCH RULES: label feet and stretch truth ------------------------------------------------

def label_foot(geom, label):
    """A label's foot on its street: station along the (possibly bent) centerline, clamped to
    [0, length], and signed cross-track (+ = left of the digitized direction). The label's
    stored side is kept, never recomputed from geometry.

        >>> g = nz.EdgeGeom([(-94.85, 42.84), (-94.85, 42.841)])
        >>> f = label_foot(g, {'label_id': 1, 'side': 'left', 'tags': (),
        ...                    'lat': 42.8405, 'lng': -94.85})
        >>> round(f['s_m']), f['side']
        (56, 'left')
    """
    if label.get('lat') is None or label.get('lng') is None:
        raise ValueError(f"label {CITY}:{label['label_id']} has no position")
    s, cross, _ = geom.project(label['lat'], label['lng'])
    return {'label_id': label['label_id'], 'side': label['side'], 's_m': float(s),
            'cross_m': float(cross), 'tags': frozenset(label.get('tags') or ())}


def index_labels(labels, geoms, study_edges):
    """Label feet of the study streets: own[(edge, side)] (sorted by station), anchors[(edge,
    side)] (stations of opposite-side labels tagged 'other side has a sidewalk', i.e. evidence
    that THIS face has a sidewalk there) and sideless[edge] (stations of sideless labels)."""
    study = set(study_edges)
    own, anchors, sideless = defaultdict(list), defaultdict(list), defaultdict(list)
    for lab in labels:
        e = lab['street_edge_id']
        if e not in study:
            continue
        f = label_foot(geoms[e], lab)
        if lab['side']:
            own[(e, lab['side'])].append(f)
            if nl.TAG_OTHER_SIDE in f['tags']:
                anchors[(e, nl.other_side(lab['side']))].append(f['s_m'])
        else:
            sideless[e].append(f['s_m'])
    return {'own': {k: sorted(v, key=lambda f: (f['s_m'], f['label_id'])) for k, v in own.items()},
            'anchors': {k: sorted(v) for k, v in anchors.items()},
            'sideless': {k: sorted(v) for k, v in sideless.items()}}


def _nearest(own, s):
    return min(own, key=lambda f: (abs(s - f['s_m']), f['s_m'], f['label_id']))


def stretch_truth(face_truth, s, own, anchors, sideless, near=NEAR_M, far=FAR_M):
    """(truth, class) of a stretch at station `s`; the rule table, applied in order.

    truth is absent | present | excluded. d is the distance along the street to the nearest
    own-side label foot; an anchor counts within `near`. Classes: face (a present face),
    absent, anchor / bounded / loose (present reaches of an absent face), and the exclusions
    unknown_face, label_conflict, edge, edge_anchor, sideless, tag, tag_conflict.

        >>> stretch_truth('absent', 75.0, [{'s_m': 50.0, 'label_id': 1, 'tags': ()}], [], [])
        ('present', 'loose')
    """
    if face_truth == 'unknown':
        return 'excluded', 'unknown_face'
    if face_truth == 'present':
        return 'present', 'face'
    if face_truth != 'absent' or not own:
        raise ValueError(f'stretch truth: face truth {face_truth!r} with {len(own)} own labels')
    d = min(abs(s - f['s_m']) for f in own)
    anchored = any(abs(s - a) <= near for a in anchors)
    if d <= near:
        return ('excluded', 'label_conflict') if anchored else ('absent', 'absent')
    if d <= far:
        return ('excluded', 'edge_anchor') if anchored else ('excluded', 'edge')
    if any(abs(s - x) <= far for x in sideless):
        return 'excluded', 'sideless'
    if any(TAG_NS in f['tags'] for f in own):
        return ('excluded', 'tag_conflict') if anchored else ('excluded', 'tag')
    if anchored:
        return 'present', 'anchor'
    return 'present', ('bounded' if nl.TAG_ENDS in _nearest(own, s)['tags'] else 'loose')


def truth_columns(face_truth, s, own, anchors, sideless):
    """The primary truth and class plus the pre-registered sensitivity truths."""
    truth, klass = stretch_truth(face_truth, s, own, anchors, sideless)
    out = {'truth': truth, 'klass': klass}
    if face_truth == 'absent':
        d = min(abs(s - f['s_m']) for f in own)
        out['truth_dist'] = 'absent' if d <= NEAR_M else ('excluded' if d <= FAR_M else 'present')
    else:
        out['truth_dist'] = truth
    for col, (near, far) in SENS_RADII.items():
        out[col] = stretch_truth(face_truth, s, own, anchors, sideless, near, far)[0]
    out['truth_tag_absent'] = 'absent' if klass == 'tag' else truth
    out['truth_edge_anchor_present'] = 'present' if klass == 'edge_anchor' else truth
    return out


STRETCH_FIELDS = ['stretch_uid', 'city', 'source', 'view_id', 'pano_id', 'face_uid',
                  'street_edge_id', 'street_side', 'split', 'pattern', 'face_truth',
                  'face_truth_full', 'face_tier', 's_m', 'station_rank', 'n_face_views',
                  'd_own_m', 'nearest_label_uid', 'nearest_label_ends_abruptly', 'd_anchor_m',
                  'd_sideless_m', 'truth', 'klass'] + list(SENSITIVITY_TRUTHS)


def build_stretches(views, faces, index):
    """One stretch row per rendered view of a study face; ids laurens:<view_id>, unique."""
    rows = []
    for v in views:
        f = faces.get(v['face_uid'])
        if f is None:
            continue
        e, side, s = int(v['street_edge_id']), v['street_side'], float(v['s_m'])
        own = index['own'].get((e, side), [])
        anchors = index['anchors'].get((e, side), [])
        sideless = index['sideless'].get(e, [])
        near = _nearest(own, s) if own else None
        rows.append({
            'stretch_uid': f"{CITY}:{v['view_id']}", 'city': CITY, 'source': v['source'],
            'view_id': v['view_id'], 'pano_id': v['pano_id'], 'face_uid': v['face_uid'],
            'street_edge_id': e, 'street_side': side, 'split': f['split'],
            'pattern': f['pattern'], 'face_truth': f['truth'],
            'face_truth_full': f['truth_full'], 'face_tier': f['tier'], 's_m': round(s, 2),
            'd_own_m': round(abs(s - near['s_m']), 2) if near else '',
            'nearest_label_uid': f"{CITY}:{near['label_id']}" if near else '',
            'nearest_label_ends_abruptly': (nl.TAG_ENDS in near['tags']) if near else '',
            'd_anchor_m': round(min(abs(s - a) for a in anchors), 2) if anchors else '',
            'd_sideless_m': round(min(abs(s - x) for x in sideless), 2) if sideless else '',
            **truth_columns(f['truth'], s, own, anchors, sideless)})
    uids = Counter(r['stretch_uid'] for r in rows)
    dup = [u for u, n in uids.items() if n > 1]
    if dup:
        raise ValueError(f'{len(dup)} duplicate stretch ids, e.g. {dup[0]}')
    if any(not r['stretch_uid'].startswith(f'{CITY}:') for r in rows):
        raise ValueError('a stretch id is not city-scoped')
    rows.sort(key=lambda r: (r['source'], r['street_edge_id'], r['street_side'], r['s_m'],
                             r['view_id']))
    per_face = defaultdict(list)
    for r in rows:
        per_face[(r['source'], r['face_uid'])].append(r)
    for rr in per_face.values():
        for i, r in enumerate(rr):
            r['station_rank'] = i + 1
            r['n_face_views'] = len(rr)
    return rows


# --- scoring views --------------------------------------------------------------------------

def require_split(rows, split):
    """Refuse (ValueError) if any row is not on `split`: the dev guard."""
    bad = [r for r in rows if r.get('split') != split]
    if bad:
        uid = bad[0].get('stretch_uid') or bad[0].get('face_uid')
        raise ValueError(f'{len(bad)} rows are not on the {split} split, e.g. {uid}')
    return rows


def seattle_rows(rows, split):
    """Seattle face rows of one split, typed; any other split refuses."""
    require_split(rows, split)
    return [dict(r, weight=float(r['weight']), street_edge_id=int(r['street_edge_id']))
            for r in rows]


_VIEW_ID = re.compile(r'^\{"view_id": "([^"]+)"')


def load_band_subset(path, want):
    """{view_id: band record} for the view ids in `want` only. Every other line is skipped
    without being parsed, so a test-split histogram never enters memory in `dev`."""
    want = set(want)
    out = {}
    with nz.open_text(path) as f:
        for line in f:
            m = _VIEW_ID.match(line)
            if m is None:
                raise ValueError(f'{path}: unexpected band line {line[:60]!r}')
            if m.group(1) in want:
                out[m.group(1)] = json.loads(line)
    return out


def score_views(rows, bands, id2label, band='all'):
    """Copies of stretch rows with observed and share (walkway share of the observed band, or
    None when the view is unobserved). A view with no band record refuses."""
    missing = [r['view_id'] for r in rows if r['view_id'] not in bands]
    if missing:
        raise ValueError(f'{len(missing)} views have no band record, e.g. {missing[0]}')
    out = []
    for r in rows:
        sc = nz.view_score(bands[r['view_id']][band], id2label)
        out.append(dict(r, observed=sc['observed'],
                        share=sc['walk_share'] if sc['observed'] else None,
                        occluded_frac=sc['occluded_frac']))
    return out


# --- face statistics --------------------------------------------------------------------------

def run2_of(seq):
    """Minimum over adjacent pairs of the pair's maximum: low only where two neighbouring
    views are both low.

        >>> run2_of([0.0, 0.8, 0.9, 0.05])
        0.8
    """
    return min(max(a, b) for a, b in zip(seq, seq[1:]))


def face_stats(points):
    """q75, min, min2, run2 over a face's observed (station, share) points, or None below
    MIN_FACE_VIEWS. run2 follows station order; the others ignore position."""
    if len(points) < MIN_FACE_VIEWS:
        return None
    shares = [sh for _, sh in points]
    low = sorted(shares)
    seq = [sh for _, sh in sorted(points, key=lambda p: p[0])]
    return {'q75': nz.pool(shares), 'min': low[0], 'min2': low[1], 'run2': run2_of(seq)}


def face_table(scored):
    """{face_uid: stats + n_observed + points} for faces with at least MIN_FACE_VIEWS observed
    views: one shared face set for every statistic."""
    pts = defaultdict(list)
    for r in scored:
        if r['observed'] and r['share'] is not None:
            pts[r['face_uid']].append((float(r['s_m']), r['share']))
    out = {}
    for uid, p in pts.items():
        st = face_stats(p)
        if st is not None:
            out[uid] = dict(st, n_observed=len(p), points=sorted(p))
    return out


def face_rows(scored, table):
    """One metric row per face in `table` with known truth (absent or present)."""
    info = {}
    for r in scored:
        info.setdefault(r['face_uid'], r)
    rows = []
    for uid in sorted(table):
        f = info[uid]
        if f['face_truth'] not in ('absent', 'present'):
            continue
        rows.append({'face_uid': uid, 'street_edge_id': int(f['street_edge_id']),
                     'stratum': 'D' if f['pattern'] == 'AP' else 'O', 'pattern': f['pattern'],
                     'truth': f['face_truth'], 'truth_full': f['face_truth_full'],
                     'tier': f['face_tier'], 'n_observed': table[uid]['n_observed'],
                     'points': table[uid]['points'],
                     **{c: table[uid][c] for c in CANDIDATES}})
    return rows


def select_candidate(laurens_auc, seattle_auc, candidates=CANDIDATES):
    """(selected, eligible): the highest Laurens dev AUC among candidates not below q75 on
    Seattle's dev split; q75 is always eligible; ties go to the earlier candidate."""
    base = seattle_auc.get('q75')
    elig = [c for c in candidates if c == 'q75' or (
        seattle_auc.get(c) is not None and base is not None and seattle_auc[c] >= base)]
    best = None
    for c in elig:
        if laurens_auc.get(c) is not None and (best is None or laurens_auc[c] > laurens_auc[best]):
            best = c
    return best, elig


def refit_taus(rows):
    """Per statistic: nz.threshold_for_recall on these face rows (unweighted, as #209)."""
    out = {}
    for c in CANDIDATES:
        rr = [r for r in rows if r[c] is not None]
        out[c] = nz.threshold_for_recall([r[c] for r in rr],
                                         [r['truth'] == 'absent' for r in rr]) if rr else None
    return out


def face_point(rows, refit):
    """Every face-level number one bootstrap rep needs (one source, one face set)."""
    disc = [r for r in rows if r['pattern'] == 'AP']
    part = [r for r in rows if r['tier'] == 'partial' or r['truth'] == 'present']
    out = {'n_faces': len(rows), 'n_disc_faces': len(disc)}
    for c in CANDIDATES:
        out[f'auc|{c}'] = nl.metric_block(rows, 'truth', c).get('auc')
        out[f'disc_auc|{c}'] = nl.metric_block(disc, 'truth', c).get('auc')
        out[f'partial_auc|{c}'] = nl.metric_block(part, 'truth', c).get('auc')
        out[f'full_auc|{c}'] = nl.metric_block(rows, 'truth_full', c).get('auc')
        for name, tau in (('seattle', SEATTLE_TAU), ('refit', refit.get(c))):
            if tau is None:
                continue
            m = nl.metric_block(rows, 'truth', c, tau)
            out[f'recall@{name}|{c}'] = m.get('recall')
            out[f'specificity@{name}|{c}'] = m.get('specificity')
    for c in CANDIDATES[1:]:
        for k in ('auc', 'disc_auc'):
            a, b = out[f'{k}|{c}'], out[f'{k}|q75']
            out[f'{k}_minus_q75|{c}'] = None if a is None or b is None else a - b
    return out


def reading(ci, n_streets):
    if ci is None:
        return f'undetermined at {n_streets} streets'
    if ci[0] > 0:
        return 'beats the baseline'
    if ci[1] < 0:
        return 'below the baseline'
    return f'undetermined at {n_streets} streets'


def shuffled_run2_auc(rows, n_shuffle=N_SHUFFLE, seed=SEED):
    """AUC of run2 with each face's station order shuffled: separates position from pooling."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_shuffle):
        rr = []
        for r in rows:
            seq = [sh for _, sh in r['points']]
            seq = [seq[i] for i in rng.permutation(len(seq))]
            rr.append(dict(r, run2_shuffled=run2_of(seq)))
        a = nl.metric_block(rr, 'truth', 'run2_shuffled').get('auc')
        if a is not None:
            aucs.append(a)
    if not aucs:
        return {'n_shuffle': n_shuffle, 'mean_auc': None}
    return {'n_shuffle': n_shuffle, 'mean_auc': float(np.mean(aucs)),
            'q025': float(np.percentile(aucs, 2.5)), 'q975': float(np.percentile(aucs, 97.5))}


def face_block(scored, selected, refit, n_boot=N_BOOT):
    """Face-level numbers for one source: the registered comparison (selected minus q75 on the
    discordant streets, a street bootstrap over those streets alone, as #209's discordant CI)
    and everything reported beside it on the same faces."""
    table = face_table(scored)
    rows = face_rows(scored, table)
    disc = [r for r in rows if r['pattern'] == 'AP']
    n_disc = len({r['street_edge_id'] for r in disc})
    point = face_point(rows, refit)
    reps = nl.paired_bootstrap(rows, lambda smp: face_point(smp, refit), n_boot)
    cis = {k: nz.ci(reps, k) for k in point if not k.startswith('n_')}

    def disc_fn(smp):
        out = {c: nl.metric_block(smp, 'truth', c).get('auc') for c in CANDIDATES}
        for c in CANDIDATES[1:]:
            out[f'{c}-q75'] = None if out[c] is None or out['q75'] is None else out[c] - out['q75']
        return out
    dreps = nl.paired_bootstrap(disc, disc_fn, n_boot) if disc else []
    dpoint = disc_fn(disc)
    reg = {'selected': selected, 'n_streets': n_disc, 'n_faces': len(disc),
           'q75_disc_auc': dpoint['q75'], 'q75_disc_auc_ci95': nz.ci(dreps, 'q75'),
           'disc_auc': {c: dpoint[c] for c in CANDIDATES},
           'disc_auc_ci95': {c: nz.ci(dreps, c) for c in CANDIDATES},
           'disc_minus_q75': {c: dpoint[f'{c}-q75'] for c in CANDIDATES[1:]},
           'disc_minus_q75_ci95': {c: nz.ci(dreps, f'{c}-q75') for c in CANDIDATES[1:]}}
    if selected == 'q75':
        reg['reading'] = 'no change selected'
    else:
        reg['reading'] = reading(reg['disc_minus_q75_ci95'][selected], n_disc)
    return {'n_faces': len(rows), 'n_streets': len({r['street_edge_id'] for r in rows}),
            'faces_by_truth': dict(sorted(Counter(r['truth'] + ('/' + r['tier'] if r['tier']
                                                               else '') for r in rows).items())),
            'refit_tau': refit, 'point': point, 'ci95': cis, 'registered': reg,
            'run2_shuffled': {'all': shuffled_run2_auc(rows), 'discordant': shuffled_run2_auc(disc)}}


# --- within-face (stretch level) ---------------------------------------------------------------

def groups_from_rows(rows, classes, truth_col=None):
    """{face_uid: ([absent shares], [present shares])} on absent faces with both classes, from
    observed stretches. With truth_col, that column decides; else klass (present = `classes`)."""
    g = {}
    for r in rows:
        if r['face_truth'] != 'absent' or not r.get('observed') or r.get('share') is None:
            continue
        if truth_col:
            is_a, is_p = r[truth_col] == 'absent', r[truth_col] == 'present'
        else:
            is_a, is_p = r['klass'] == 'absent', r['klass'] in classes
        if is_a or is_p:
            a, p = g.setdefault(r['face_uid'], ([], []))
            (a if is_a else p).append(r['share'])
    return {k: v for k, v in g.items() if v[0] and v[1]}


def within_face_rate(groups):
    """Pooled within-face rate at which an absent stretch scores below a present one (ties
    1/2), over every within-face pair; also the mean of the per-face rates."""
    num, n, per = 0.0, 0, []
    for k in sorted(groups, key=str):
        a = np.asarray(groups[k][0], dtype=float)
        p = np.asarray(groups[k][1], dtype=float)
        m = (a[:, None] < p[None, :]) + 0.5 * (a[:, None] == p[None, :])
        num += float(m.sum())
        n += m.size
        per.append(float(m.mean()))
    return {'n_faces': len(per), 'n_pairs': n, 'pooled': num / n if n else None,
            'mean_face': float(np.mean(per)) if per else None}


def permute_groups(groups, rng):
    """Scores shuffled within each face (class sizes kept): the stratified null."""
    out = {}
    for k in sorted(groups, key=str):
        a, p = groups[k]
        vals = list(a) + list(p)
        perm = [vals[i] for i in rng.permutation(len(vals))]
        out[k] = (perm[:len(a)], perm[len(a):])
    return out


def within_face_null(groups, n_perm=N_PERM, seed=SEED):
    """Observed pooled rate, its seeded within-face permutation null and a one-sided p
    (P(null >= observed), add-one)."""
    obs = within_face_rate(groups)['pooled']
    rng = np.random.default_rng(seed)
    null = [within_face_rate(permute_groups(groups, rng))['pooled'] for _ in range(n_perm)]
    if obs is None:
        return {'observed': None, 'null': [], 'p_one_sided': None}
    p = (1 + sum(x >= obs - 1e-12 for x in null)) / (n_perm + 1)
    return {'observed': obs, 'null': null, 'p_one_sided': p,
            'null_q025': float(np.percentile(null, 2.5)),
            'null_q975': float(np.percentile(null, 97.5))}


def within_face_ci(groups, face_street, n_boot=N_BOOT, seed=SEED):
    """Street-bootstrap 95% CI of the pooled rate (streets resampled with replacement)."""
    by = defaultdict(list)
    for k in groups:
        by[face_street[k]].append(k)
    keys = sorted(by)
    if not keys:
        return None
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        smp = {}
        for i, j in enumerate(rng.integers(0, len(keys), len(keys))):
            for k in by[keys[j]]:
                smp[(i, k)] = groups[k]
        reps.append({'r': within_face_rate(smp)['pooled']})
    return nz.ci(reps, 'r')


def t1(groups, face_street, n_perm=N_PERM, n_boot=N_BOOT, seed=SEED):
    rate = within_face_rate(groups)
    null = within_face_null(groups, n_perm, seed)
    null.pop('null')
    return dict(rate, ci95=within_face_ci(groups, face_street, n_boot, seed),
                p_one_sided=null['p_one_sided'], null_q025=null.get('null_q025'),
                null_q975=null.get('null_q975'),
                n_streets=len({face_street[k] for k in groups}))


def stretch_auc(scored):
    """Descriptive stretch-level AUC: the view's own share beside its face's q75 and its
    street mean, on the same stretches (truth absent or present, observed)."""
    table = face_table(scored)
    by_street = defaultdict(list)
    for r in scored:
        if r['observed'] and r['share'] is not None:
            by_street[r['street_edge_id']].append(r['share'])
    rr = [r for r in scored if r['observed'] and r['share'] is not None
          and r['truth'] in ('absent', 'present') and r['face_uid'] in table]
    y = [r['truth'] == 'absent' for r in rr]
    return {'n': len(rr), 'n_absent': sum(y),
            'own_share': nz.weighted_auc([r['share'] for r in rr], y),
            'face_q75': nz.weighted_auc([table[r['face_uid']]['q75'] for r in rr], y),
            'street_mean': nz.weighted_auc([float(np.mean(by_street[r['street_edge_id']]))
                                            for r in rr], y)}


def stretch_block(scored, scored_near, n_perm=N_PERM, n_boot=N_BOOT):
    """Stretch-level numbers for one source: T1 on both tiers, the descriptive stretch AUC and
    the sensitivities (truth columns; the near half-band as the score)."""
    face_street = {r['face_uid']: r['street_edge_id'] for r in scored}
    out = {'within_face': {tier: t1(groups_from_rows(scored, cls), face_street, n_perm, n_boot)
                           for tier, cls in TIERS.items()},
           'stretch_auc': stretch_auc(scored), 'sensitivity': {}}
    for col in SENSITIVITY_TRUTHS:
        out['sensitivity'][col] = t1(groups_from_rows(scored, None, truth_col=col), face_street,
                                     n_perm, n_boot)
    out['sensitivity']['near_band'] = t1(groups_from_rows(scored_near, TIERS['all']),
                                         face_street, n_perm, n_boot)
    out['class_counts'] = dict(sorted(Counter(
        r['klass'] + ('' if r['observed'] else ' (unobserved)') for r in scored).items()))
    return out


# --- io ----------------------------------------------------------------------------------------

def _bool(v):
    return nl._bool(v)


def read_stretches(path):
    rows = nz.read_csv(path)
    for r in rows:
        r['street_edge_id'] = int(r['street_edge_id'])
    return rows


def study_faces(laurens_data):
    return {r['face_uid']: r for r in nz.read_csv(Path(laurens_data) / 'faces.csv')
            if _bool(r['in_study'])}


def id2label_of(data):
    meta = json.loads((Path(data) / 'bands_meta.json').read_text(encoding='utf-8'))
    return {int(k): v for k, v in meta['id2label'].items()}


def _rel(p):
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def sha256_input(path):
    """LF-normalised sha256 for text (checkout-independent), raw bytes for .gz."""
    path = Path(path)
    return nz.sha256_file(path) if path.suffix == '.gz' else nl.lf_sha256(path)


def input_paths(args):
    """Every input the registered analysis depends on (prereg.json holds their sha256)."""
    L, S, P = Path(args.laurens_data), Path(args.seattle_data), Path(args.data)
    snap = nl.study_snapshot(L)
    paths = [snap / 'raw_labels.csv.gz', snap / 'streets.geojson', snap / 'audit_tasks.csv',
             snap / 'snapshot.json']
    paths += [L / n for n in ('faces.csv', 'views_mly.csv', 'views_gsv.csv', 'fetched_mly.csv',
                              'fetched_gsv.csv', 'view_bands.jsonl.gz', 'bands_meta.json',
                              'face_scores.csv', 'metrics.json')]
    paths += [S / n for n in ('face_scores.csv', 'views_gsv.csv', 'views_mly.csv',
                              'view_bands.jsonl.gz', 'bands_meta.json', 'metrics.json')]
    paths += [nl.NZ_PATH, REPO_ROOT / 'scripts' / 'nosidewalk_laurens.py']
    paths += [P / 'stretches.csv', P / 'dev.json']
    return paths


def input_hashes(args):
    return {_rel(p): sha256_input(p) for p in input_paths(args)}


def script_sha256():
    return nl.lf_sha256(SCRIPT_PATH)


def git_dirty(paths):
    """Paths among `paths` with uncommitted changes (or untracked), per `git status`."""
    r = subprocess.run(['git', 'status', '--porcelain', '--', *[str(p) for p in paths]],
                       cwd=REPO_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return [f'(git status failed: {r.stderr.strip()})']
    return [ln[3:] for ln in r.stdout.splitlines() if ln.strip()]


# --- stretches ---------------------------------------------------------------------------------

def label_spacing(index, faces):
    """Gaps between consecutive own label feet on full absent faces (why 10 and 20 m), and
    the within-face lateral scatter of the feet (the random part of foot error)."""
    gaps, sds = [], []
    for (e, side), feet in index['own'].items():
        f = faces.get(nl.face_uid(e, side))
        if f is None:
            continue
        if f['truth'] == 'absent' and f['tier'] == 'full':
            gaps += list(np.diff([x['s_m'] for x in feet]))
        if len(feet) >= 2:
            sds.append(float(np.std([x['cross_m'] for x in feet], ddof=1)))
    g = np.array(gaps)
    return {'full_faces': sum(1 for f in faces.values()
                              if f['truth'] == 'absent' and f['tier'] == 'full'),
            'consecutive_gap_m': {'n': len(g), 'median': float(np.median(g)),
                                  'q90': float(np.percentile(g, 90)),
                                  'q95': float(np.percentile(g, 95))},
            'lateral_sd_m': {'n_faces': len(sds), 'median': float(np.median(sds)),
                             'note': 'SD (ddof=1) of signed cross-track of own label feet, '
                                     'faces with >= 2 sided labels'}}


def reach_footprint():
    """Along-street offsets of the band's ground samples at sidewalk distance (3-8 m)."""
    bp = nz.band_pixels()
    m = (bp['d'] >= REACH_LATERAL_M[0]) & (bp['d'] < REACH_LATERAL_M[1])
    return bp['a'][m]


def view_reach_rows(stretches, faces, reach_m, step=0.25):
    """Per source and face: views, consecutive station gaps, and the share of the face's length
    within `reach_m` of a view station (a 0.25 m grid)."""
    by = defaultdict(list)
    for r in stretches:
        by[(r['source'], r['face_uid'])].append(float(r['s_m']))
    out = []
    for (src, uid), ss in sorted(by.items()):
        ss = sorted(ss)
        L = float(faces[uid]['len_m'])
        grid = np.arange(0.0, L, step)
        st = np.array(ss)
        cov = float(np.mean(np.min(np.abs(grid[:, None] - st[None, :]), axis=1) <= reach_m))
        out.append({'source': src, 'face_uid': uid, 'split': faces[uid]['split'],
                    'face_truth': faces[uid]['truth'], 'len_m': L, 'n_views': len(ss),
                    'median_gap_m': round(float(np.median(np.diff(ss))), 2) if len(ss) > 1 else '',
                    'share_within_reach': round(cov, 4)})
    return out


def both_class_faces(stretches, split, classes):
    per = defaultdict(Counter)
    for r in stretches:
        if r['split'] == split:
            per[r['face_uid']][r['klass']] += 1
    mixed = [u for u, c in per.items() if c['absent'] and sum(c[k] for k in classes)]
    return {'faces': len(mixed), 'streets': len({u.split(':')[1] for u in mixed}),
            'pairs': sum(per[u]['absent'] * sum(per[u][k] for k in classes) for u in mixed)}


def cmd_stretches(args):
    L = Path(args.laurens_data)
    snap = Path(args.snapshot) if args.snapshot else nl.study_snapshot(L)
    meta, cutoff, raw, streets, tasks = nl.load_snapshot(snap)
    geoms = {e: nz.EdgeGeom(s['coords']) for e, s in streets.items()}
    labels = nl.expert_ns_labels(raw, cutoff)
    faces_path = Path(args.faces) if args.faces else L / 'faces.csv'
    faces = {r['face_uid']: r for r in nz.read_csv(faces_path) if _bool(r['in_study'])}
    study = {int(f['street_edge_id']) for f in faces.values()}
    index = index_labels(labels, geoms, study)
    rows = []
    for src in SOURCES:
        rows += build_stretches(nl.rendered_views(L, src), faces, index)
    out = Path(args.out)
    nz.write_csv(out / 'stretches.csv', rows, STRETCH_FIELDS)
    feet = []
    for (e, side), ff in sorted(index['own'].items()):
        for f in ff:
            feet.append({'face_uid': nl.face_uid(e, side), 'kind': 'own',
                         'label_uid': f"{CITY}:{f['label_id']}", 's_m': round(f['s_m'], 2),
                         'cross_m': round(f['cross_m'], 2),
                         'ends_abruptly': nl.TAG_ENDS in f['tags'],
                         'street_has_no_sidewalks': TAG_NS in f['tags']})
    for (e, side), ss in sorted(index['anchors'].items()):
        for s in ss:
            feet.append({'face_uid': nl.face_uid(e, side), 'kind': 'anchor', 'label_uid': '',
                         's_m': round(s, 2), 'cross_m': '', 'ends_abruptly': '',
                         'street_has_no_sidewalks': ''})
    nz.write_csv(out / 'label_feet.csv', feet)
    a = reach_footprint()
    reach_m = float(np.abs(a).max())
    reach = view_reach_rows(rows, faces, reach_m)
    nz.write_csv(out / 'view_reach.csv', reach)
    edges = np.arange(-8.0, 8.0 + 1e-9, 0.25)
    hist, _ = np.histogram(a, bins=edges)
    nz.write_csv(out / 'reach_footprint.csv',
                 [{'along_lo_m': float(lo), 'along_hi_m': float(hi), 'n_samples': int(n)}
                  for lo, hi, n in zip(edges[:-1], edges[1:], hist)])
    counts = {src: {sp: dict(sorted(Counter(r['klass'] for r in rows if r['source'] == src
                                            and r['split'] == sp).items()))
                    for sp in ('dev', 'test')} for src in SOURCES}
    both = {src: {sp: {tier: both_class_faces([r for r in rows if r['source'] == src], sp, cls)
                       for tier, cls in TIERS.items()} for sp in ('dev', 'test')}
            for src in SOURCES}
    summary = {
        'snapshot': snap.name, 'faces_csv': _rel(faces_path), 'n_stretches': len(rows),
        'by_source': dict(Counter(r['source'] for r in rows)),
        'class_counts': counts, 'faces_with_both_classes': both,
        'radii_m': {'near': NEAR_M, 'far': FAR_M, 'sensitivity': SENS_RADII},
        'labels': label_spacing(index, faces),
        'reach': {'lateral_m': list(REACH_LATERAL_M), 'max_along_m': reach_m,
                  'median_along_m': float(np.median(np.abs(a))),
                  'by_source': {src: {
                      'faces': sum(r['source'] == src for r in reach),
                      'median_gap_m': float(np.median(_gaps(rows, src))),
                      'median_share_within_reach': float(np.median(
                          [r['share_within_reach'] for r in reach if r['source'] == src]))}
                      for src in SOURCES}},
        'inputs_sha256': {_rel(p): sha256_input(p) for p in (
            snap / 'raw_labels.csv.gz', snap / 'streets.geojson', faces_path,
            L / 'views_mly.csv', L / 'views_gsv.csv', L / 'fetched_mly.csv',
            L / 'fetched_gsv.csv')},
        'band_scores_read': False}
    nz.write_json(out / 'stretches_summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('n_stretches', 'class_counts', 'reach')}, indent=1))


def _gaps(rows, src):
    by = defaultdict(list)
    for r in rows:
        if r['source'] == src:
            by[r['face_uid']].append(float(r['s_m']))
    return [g for ss in by.values() for g in np.diff(sorted(ss))]


# --- dev ---------------------------------------------------------------------------------------

def seattle_block(faces, views_by_src, bands, id2label, n_boot=N_BOOT):
    """Seattle weighted face AUC per candidate (#201's weights), on one face set per source.
    Views without a band record (#201's unrendered panos) are skipped and counted."""
    out = {}
    fmap = {r['face_uid']: r for r in faces}
    for src in SOURCES:
        vv = [v for v in views_by_src.get(src, []) if v['face_uid'] in fmap]
        have = [v for v in vv if v['view_id'] in bands]
        scored = score_views([dict(v, split='x') for v in have], bands, id2label)
        table = face_table(scored)
        rows = [dict(fmap[u], **{c: table[u][c] for c in CANDIDATES})
                for u in sorted(table)]
        y = [r['truth2'] == 'none' for r in rows]
        w = [r['weight'] for r in rows]

        def fn(smp):
            return {c: nz.weighted_auc([r[c] for r in smp], [r['truth2'] == 'none' for r in smp],
                                       [r['weight'] for r in smp]) for c in CANDIDATES}
        point = {c: nz.weighted_auc([r[c] for r in rows], y, w) for c in CANDIDATES} \
            if rows else {c: None for c in CANDIDATES}
        reps = nz.bootstrap(rows, fn, n_boot, SEED) if rows else []
        col = 'score' if src == 'gsv' else 'mly_score'
        chk = [abs(r['q75'] - float(r[col])) for r in rows if r.get(col) not in ('', None)]
        out[src] = {'n_faces': len(rows), 'n_views': len(vv), 'n_views_without_band':
                    len(vv) - len(have), 'weighted_auc': point,
                    'weighted_auc_ci95': {c: nz.ci(reps, c) for c in CANDIDATES},
                    'max_abs_q75_minus_committed_score': max(chk) if chk else None}
    return out


def laurens_dev(stretches, bands, id2label, n_boot=N_BOOT, n_perm=N_PERM):
    """Every Laurens dev number for both sources. Refuses a test-split row."""
    require_split(stretches, 'dev')
    out, views_out, faces_out = {}, [], []
    for src in SOURCES:
        rr = [r for r in stretches if r['source'] == src]
        scored = score_views(rr, bands, id2label)
        near = score_views(rr, bands, id2label, band='near')
        rows = face_rows(scored, face_table(scored))
        refit = refit_taus(rows)
        point = face_point(rows, refit)
        reps = nl.paired_bootstrap(rows, lambda smp: face_point(smp, refit), n_boot)
        pres = [r['share'] for r in scored if r['face_truth'] == 'present' and r['observed']]
        out[src] = {
            'n_faces': len(rows), 'n_streets': len({r['street_edge_id'] for r in rows}),
            'n_disc_streets': len({r['street_edge_id'] for r in rows if r['pattern'] == 'AP'}),
            'refit_tau': refit, 'point': point,
            'ci95': {k: nz.ci(reps, k) for k in point if not k.startswith('n_')},
            'present_face_views_at_or_below_seattle_tau': {
                'n': sum(x <= SEATTLE_TAU for x in pres), 'of': len(pres)},
            'stretch': stretch_block(scored, near, n_perm, n_boot)}
        nshare = {r['stretch_uid']: r['share'] for r in near}
        for r in scored:
            views_out.append({**{k: r[k] for k in ('stretch_uid', 'source', 'face_uid',
                                                'street_edge_id', 'split', 'face_truth',
                                                'face_tier', 's_m', 'truth', 'klass',
                                                'observed')},
                              'share': _r6(r['share']),
                              'share_near': _r6(nshare[r['stretch_uid']])})
        for r in rows:
            faces_out.append({'source': src, 'face_uid': r['face_uid'], 'pattern': r['pattern'],
                              'truth': r['truth'], 'tier': r['tier'],
                              'n_observed': r['n_observed'],
                              **{c: _r6(r[c]) for c in CANDIDATES}})
    return out, views_out, faces_out


def _r6(v):
    return '' if v is None else round(float(v), 6)


def check_209_q75(faces_out, laurens_data):
    """q75 recomputed here must equal #209's committed face score (the arm is unchanged)."""
    fs = {r['face_uid']: r for r in nz.read_csv(Path(laurens_data) / 'face_scores.csv')}
    diffs = []
    for r in faces_out:
        c = fs.get(r['face_uid'], {}).get(f"score_{r['source']}")
        if c not in (None, ''):
            diffs.append(abs(float(r['q75']) - float(c)))
    return {'n': len(diffs), 'max_abs_diff': max(diffs) if diffs else None}


def cmd_dev(args):
    nl.check_pin()
    L, S, P = Path(args.laurens_data), Path(args.seattle_data), Path(args.data)
    stretches = [r for r in read_stretches(P / 'stretches.csv') if r['split'] == 'dev']
    require_split(stretches, 'dev')
    bands = load_band_subset(L / 'view_bands.jsonl.gz', {r['view_id'] for r in stretches})
    lau, views_out, faces_out = laurens_dev(stretches, bands, id2label_of(L),
                                            args.n_boot, args.n_perm)
    sea_faces = seattle_rows([r for r in nz.read_csv(S / 'face_scores.csv')
                              if r['split'] == 'dev'], 'dev')
    fu = {r['face_uid'] for r in sea_faces}
    sea_views = {src: [v for v in nz.read_csv(S / f'views_{src}.csv') if v['face_uid'] in fu]
                 for src in SOURCES}
    sea_bands = load_band_subset(S / 'view_bands.jsonl.gz',
                                 {v['view_id'] for vv in sea_views.values() for v in vv})
    sea = seattle_block(sea_faces, sea_views, sea_bands, id2label_of(S), args.n_boot)
    selection = {}
    for src in SOURCES:
        la = {c: lau[src]['point'][f'auc|{c}'] for c in CANDIDATES}
        sel, elig = select_candidate(la, sea[src]['weighted_auc'])
        d = lau[src]['point'].get(f'auc_minus_q75|{sel}') if sel != 'q75' else None
        selection[src] = {'selected': sel, 'eligible': elig, 'laurens_dev_auc': la,
                          'seattle_dev_weighted_auc': sea[src]['weighted_auc'],
                          'selected_minus_q75_laurens_dev': d,
                          'selected_minus_q75_laurens_dev_ci95':
                              lau[src]['ci95'].get(f'auc_minus_q75|{sel}') if d is not None else None}
    dev = {'laurens_dev': lau, 'seattle_dev': sea, 'selection': selection,
           'check_q75_equals_209_face_score': check_209_q75(faces_out, L),
           'n_boot': args.n_boot, 'n_perm': args.n_perm, 'seed': SEED,
           'test_split_band_scores_read': False}
    nz.write_json(P / 'dev.json', dev)
    nz.write_csv(P / 'dev_views.csv', views_out)
    nz.write_csv(P / 'dev_faces.csv', faces_out)
    prereg = {
        'issue': 212, 'city': CITY,
        'selected': {src: selection[src]['selected'] for src in SOURCES},
        'registered_comparison': {
            'source': 'gsv', 'statistic': f"discordant-street AUC of {selection['gsv']['selected']}"
                                          ' minus q75, test discordant streets',
            'ci': 'paired street bootstrap over the discordant streets, n_boot and seed below',
            'reading': 'beats the baseline if the CI is above 0, below the baseline if under 0, '
                       'else undetermined at <n> streets'},
        'refit_tau': {src: lau[src]['refit_tau'] for src in SOURCES},
        'seattle_tau': SEATTLE_TAU, 'radii_m': {'near': NEAR_M, 'far': FAR_M,
                                                'sensitivity': SENS_RADII},
        'candidates': list(CANDIDATES), 'tiers': {k: list(v) for k, v in TIERS.items()},
        'sensitivity_truths': list(SENSITIVITY_TRUTHS),
        'seed': SEED, 'n_boot': N_BOOT, 'n_perm': N_PERM, 'n_shuffle': N_SHUFFLE,
        'min_face_views': MIN_FACE_VIEWS, 'pin': {'commit': nl.PIN_COMMIT,
                                                  'nz_sha256_lf': nl.PIN_NZ_SHA256},
        'script': _rel(SCRIPT_PATH), 'script_sha256': script_sha256(),
        'inputs_sha256': input_hashes(args)}
    nz.write_json(P / 'prereg.json', prereg)
    print(json.dumps({'selection': selection,
                      'q75_check': dev['check_q75_equals_209_face_score']}, indent=1))


# --- score (stage 2: NOT run in stage 1) ---------------------------------------------------------

def load_inputs(args, prereg):
    """The study's inputs for the test read: every stretch, every band, Seattle's files."""
    L, S, P = Path(args.laurens_data), Path(args.seattle_data), Path(args.data)
    return {'stretches': read_stretches(P / 'stretches.csv'),
            'bands': nl.load_bands(L / 'view_bands.jsonl.gz'), 'id2label': id2label_of(L),
            'seattle': {'faces': nz.read_csv(S / 'face_scores.csv'),
                        'views': {src: nz.read_csv(S / f'views_{src}.csv') for src in SOURCES},
                        'bands': nl.load_bands(S / 'view_bands.jsonl.gz'),
                        'id2label': id2label_of(S)}}


def load_confirm_inputs(args, prereg):
    """The confirmation set: stretches of streets in the later snapshot's study and not in this
    one. The confirm dir holds that snapshot's faces.csv and its stretches.csv (built with
    `stretches --snapshot <later> --faces <dir>/faces.csv --out <dir>`)."""
    L, C = Path(args.laurens_data), Path(args.confirm)
    new = nl.confirmation_rows(nz.read_csv(L / 'faces.csv'), nz.read_csv(C / 'faces.csv'))
    keep = {r['face_uid'] for r in new}
    rows = [r for r in read_stretches(C / 'stretches.csv') if r['face_uid'] in keep]
    return {'stretches': rows, 'bands': nl.load_bands(L / 'view_bands.jsonl.gz'),
            'id2label': id2label_of(L), 'seattle': None}


def run_read(bundle, prereg, parts, confirm=False):
    """The registered computations on the test split (or the confirmation set)."""
    rows = bundle['stretches'] if confirm else [r for r in bundle['stretches']
                                                if r['split'] == 'test']
    out = {}
    for src in SOURCES:
        rr = [r for r in rows if r['source'] == src]
        scored = score_views(rr, bundle['bands'], bundle['id2label'])
        if 'face' in parts:
            out.setdefault('face', {})[src] = face_block(
                scored, prereg['selected'][src], prereg['refit_tau'][src], prereg['n_boot'])
        if 'stretch' in parts:
            near = score_views(rr, bundle['bands'], bundle['id2label'], band='near')
            out.setdefault('stretch', {})[src] = stretch_block(scored, near, prereg['n_perm'],
                                                               prereg['n_boot'])
    sea = bundle.get('seattle')
    if 'face' in parts and sea is not None:
        test = seattle_rows([r for r in sea['faces'] if r['split'] == 'test'], 'test')
        out['seattle_test_descriptive'] = seattle_block(test, sea['views'], sea['bands'],
                                                        sea['id2label'], prereg['n_boot'])
    return out


def check_prereg(path, args):
    if not Path(path).exists():
        raise SystemExit(f'score: no prereg.json at {path}; run `dev` and commit it first')
    prereg = json.loads(Path(path).read_text(encoding='utf-8'))
    if prereg.get('script_sha256') != script_sha256():
        raise SystemExit('score: this script differs from the one in prereg.json; a changed '
                         'analysis is a dated amendment (re-run `dev`, commit, then read)')
    got = input_hashes(args)
    want = prereg.get('inputs_sha256') or {}
    diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
    if diff:
        raise SystemExit(f'score: inputs differ from prereg.json: {diff[:5]}')
    return prereg


def cmd_score(args):
    if args.read_test not in READS:
        raise SystemExit('score: pass --read-test face|all; reading the test split is a '
                         'decision (docs/nosidewalk-profile.md, decision A), not a default')
    P = Path(args.data)
    dirty = git_dirty([SCRIPT_PATH, P / 'prereg.json', P / 'stretches.csv'])
    if dirty:
        raise SystemExit(f'score: uncommitted changes to {dirty}; commit before a test read')
    prereg = check_prereg(P / 'prereg.json', args)
    out_dir = Path(args.confirm) if args.confirm else P
    name = (lambda k: f'score_confirm_{k}.json') if args.confirm else (lambda k: f'score_{k}.json')
    if (out_dir / name(args.read_test)).exists():
        raise SystemExit(f'score: {out_dir / name(args.read_test)} exists; each read is made once')
    parts = ['face'] if args.read_test == 'face' else (
        ['stretch'] + ([] if (out_dir / name('face')).exists() else ['face']))
    bundle = (load_confirm_inputs if args.confirm else load_inputs)(args, prereg)
    res = run_read(bundle, prereg, parts, confirm=bool(args.confirm))
    stamp = {'read_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
             'prereg_sha256': nl.lf_sha256(P / 'prereg.json'),
             'script_sha256': script_sha256(), 'confirm': bool(args.confirm)}
    if 'face' in parts:
        face = {'read': 'face', **stamp, 'face': res['face']}
        if 'seattle_test_descriptive' in res:
            face['seattle_test_descriptive'] = res['seattle_test_descriptive']
        nz.write_json(out_dir / name('face'), face)
    if 'stretch' in parts:
        nz.write_json(out_dir / name('all'), {'read': 'all', **stamp, 'stretch': res['stretch']})
    print(f"score: {args.read_test} read written to {out_dir}")


# --- figures --------------------------------------------------------------------------------------

C_ABSENT, C_PRESENT, C_EXCL = nl.FIG_ABSENT, nl.FIG_PRESENT, '#9c9c9c'
INK, INK2, GRID = nl.FIG_INK, nl.FIG_INK2, nl.FIG_GRID
SRC_LABEL = {'mly': 'Mapillary', 'gsv': 'GSV'}
SRC_MARK = {'mly': 'o', 'gsv': 's'}
N_EXAMPLES = 6

ALT = {
    'view_reach': 'Two panels. Left: bar histogram of where the band samples fall along the '
                  'street at 3 to 8 m from the camera; they span about plus or minus 7.75 m, '
                  'most within 3 m. Right: cumulative share of study faces against the share '
                  'of a face within that reach of one of its views; the median is about 0.6 for '
                  'Mapillary and 0.57 for GSV.',
    'dev_face_pooling': 'Dot-and-interval chart, two panels: Laurens dev streets and Seattle '
                        'dev split. For each face statistic (q75, min, min2, run2) and source, '
                        'the face AUC with its 95% street-bootstrap interval. On Laurens dev, '
                        'GSV min and min2 sit above q75 and Mapillary q75 is highest; on '
                        'Seattle dev, GSV min falls below q75.',
    'dev_within_face': 'Per-face dots and pooled estimate, one panel per source and two tiers '
                       'of present stretches. Each dot is a dev face; the pooled within-face '
                       'rate with its street-bootstrap interval sits over a gray band showing '
                       'the 95% range of the within-face permutation null; 0.5 is marked. '
                       'Both sources overlap the null.',
    'profile_examples': 'Six small panels, one per seeded dev partial face that has both an '
                        'absent and a present stretch on at least one source. Each plots the '
                        'walkway share of every view against its station along the street, '
                        'coloured by stretch truth (absent, present, excluded) with circles for '
                        'Mapillary and squares for GSV; triangles along the bottom mark own '
                        'expert label feet and opposite-side anchors.'}


def _fig_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    nl._fig_style(plt)
    plt.rcParams['svg.hashsalt'] = 'nosidewalk-profile'
    return matplotlib, plt


def _fig_save(fig, out, stem, data_rows):
    paths = nl._save(fig, out, stem)
    nz.write_csv(out / f'{stem}.csv', data_rows)
    return paths + [out / f'{stem}.csv']


def _fig_view_reach(plt, data, out):
    foot = nz.read_csv(data / 'reach_footprint.csv')
    reach = nz.read_csv(data / 'view_reach.csv')
    summ = json.loads((data / 'stretches_summary.json').read_text(encoding='utf-8'))['reach']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    lo = np.array([float(r['along_lo_m']) for r in foot])
    n = np.array([int(r['n_samples']) for r in foot])
    a1.bar(lo + 0.125, n / n.sum(), width=0.21, color=INK2)
    a1.axvline(-summ['max_along_m'], color=INK, lw=1, ls='--')
    a1.axvline(summ['max_along_m'], color=INK, lw=1, ls='--')
    a1.text(summ['max_along_m'] + 0.2, (n / n.sum()).max() * 0.95,
            f"±{summ['max_along_m']:.2f} m", fontsize=8, color=INK)
    a1.set_xlabel('along-street offset from the view station (m)')
    a1.set_ylabel('share of band samples')
    a1.set_title('Where one view sees, 3–8 m from the camera', loc='left', fontsize=9.5)
    a1.set_xlim(-9.5, 9.5)
    rows = []
    for src, ls in (('mly', '-'), ('gsv', '--')):
        v = np.sort([float(r['share_within_reach']) for r in reach if r['source'] == src])
        a2.step(np.concatenate([[0], v]), np.concatenate([[0], np.arange(1, len(v) + 1) / len(v)]),
                where='post', color=INK, lw=2, ls=ls,
                label=f"{SRC_LABEL[src]} (n={len(v)} faces, median {np.median(v):.2f})")
    for r in reach:
        rows.append({'panel': 'per_face', **r})
    for r in foot:
        rows.append({'panel': 'footprint', **r})
    a2.set_xlabel(f"share of the face within ±{summ['max_along_m']:.2f} m of one of its views")
    a2.set_ylabel('share of study faces at or below')
    a2.set_title('How much of a side the views reach', loc='left', fontsize=9.5)
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1.02)
    a2.legend(frameon=False, fontsize=7.5, loc='upper left')
    for ax in (a1, a2):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle('Reach of one view along the street, and of all views of a side (study faces)',
                 x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    paths = _fig_save(fig, out, 'view_reach', rows)
    plt.close(fig)
    return paths


def _fig_dev_face_pooling(plt, data, out):
    dev = json.loads((data / 'dev.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    rows = []
    for ax, (pop, title) in zip(axes, (('laurens', 'Laurens dev streets (unweighted AUC)'),
                                        ('seattle', "Seattle dev split (#201's weights)"))):
        for j, c in enumerate(CANDIDATES):
            for src, dy in (('mly', -0.15), ('gsv', 0.15)):
                if pop == 'laurens':
                    L = dev['laurens_dev'][src]
                    v, ci = L['point'][f'auc|{c}'], L['ci95'].get(f'auc|{c}')
                    n = L['n_faces']
                else:
                    S = dev['seattle_dev'][src]
                    v, ci = S['weighted_auc'][c], S['weighted_auc_ci95'][c]
                    n = S['n_faces']
                sel = dev['selection'][src]['selected'] == c
                rows.append({'population': pop, 'source': src, 'statistic': c, 'auc': v,
                             'ci_lo': ci[0] if ci else '', 'ci_hi': ci[1] if ci else '',
                             'n_faces': n, 'selected': sel})
                if ci:
                    ax.plot(ci, [j + dy] * 2, color=INK, lw=2, solid_capstyle='round')
                ax.plot([v], [j + dy], marker=SRC_MARK[src], ms=7, color=INK,
                        mfc=INK if src == 'mly' else 'white', mew=1.5, ls='none',
                        label=(f"{SRC_LABEL[src]}" if j == 0 else None))
                if sel and pop == 'laurens':
                    ax.text(v, j + dy - 0.12, ' selected', fontsize=7.5, color=INK,
                            va='bottom')
        ax.set_yticks(range(len(CANDIDATES)), CANDIDATES)
        ax.set_ylim(len(CANDIDATES) - 0.5, -0.6)
        ax.set_xlim(0.45, 1.02)
        ax.axvline(0.5, color=INK2, lw=1, ls=':')
        ax.set_xlabel('face AUC, absent vs present (95% street-bootstrap CI)')
        ax.set_title(title, loc='left', fontsize=9.5)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7.5, loc='lower left')
    fig.suptitle('Dev only: does an any-stretch-absent face statistic rank faces better than q75?',
                 x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    paths = _fig_save(fig, out, 'dev_face_pooling', rows)
    plt.close(fig)
    return paths


def _dev_groups(views, src, tier):
    rows = [dict(r, observed=_bool(r['observed']), share=nl._f(r['share']))
            for r in views if r['source'] == src]
    return groups_from_rows(rows, TIERS[tier])


def _fig_dev_within_face(plt, data, out):
    dev = json.loads((data / 'dev.json').read_text(encoding='utf-8'))
    views = nz.read_csv(data / 'dev_views.csv')
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    rows = []
    for ax, src in zip(axes, SOURCES):
        for j, tier in enumerate(TIERS):
            g = _dev_groups(views, src, tier)
            per = {k: within_face_rate({k: v})['pooled'] for k, v in g.items()}
            t = dev['laurens_dev'][src]['stretch']['within_face'][tier]
            if t['null_q025'] is not None:
                ax.fill_betweenx([j - 0.3, j + 0.3], t['null_q025'], t['null_q975'],
                                 color=GRID, lw=0)
            xs = [per[k] for k in sorted(per)]
            ax.scatter(xs, j + 0.18 + rng.uniform(-0.08, 0.08, len(xs)), s=16, color=C_ABSENT,
                       edgecolors='white', linewidths=0.5, zorder=3,
                       label='one dev face' if j == 0 else None)
            if t['ci95']:
                ax.plot(t['ci95'], [j - 0.12] * 2, color=INK, lw=2)
            if t['pooled'] is not None:
                ax.plot([t['pooled']], [j - 0.12], marker='D', ms=7, color=INK, ls='none',
                        label='pooled rate, 95% CI' if j == 0 else None)
                ax.text(0.02, j - 0.38, f"pooled {t['pooled']:.2f}, {t['n_faces']} faces, "
                        f"one-sided p = {t['p_one_sided']:.2f}", fontsize=7.5, va='center',
                        color=INK, bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
            for k in sorted(per):
                rows.append({'source': src, 'tier': tier, 'face_uid': k, 'face_rate': per[k],
                             'n_absent': len(g[k][0]), 'n_present': len(g[k][1])})
            rows.append({'source': src, 'tier': tier, 'face_uid': 'POOLED',
                         'face_rate': t['pooled'], 'ci_lo': (t['ci95'] or ['', ''])[0],
                         'ci_hi': (t['ci95'] or ['', ''])[1], 'null_q025': t['null_q025'],
                         'null_q975': t['null_q975'], 'p_one_sided': t['p_one_sided']})
        ax.axvline(0.5, color=INK, lw=1, ls='--')
        ax.set_yticks(range(len(TIERS)), ['anchor + bounded + loose', 'anchor + bounded'])
        ax.set_ylim(len(TIERS) - 0.5, -0.55)
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(f'{SRC_LABEL[src]} (gray: 95% of the permutation null)', loc='left',
                     fontsize=9.5)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.supxlabel('within-face rate: an absent stretch scores below a present one on the same '
                  'face (ties count ½)', fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc='lower right')
    fig.suptitle('Dev only: do views beside labels show less walkway than other views of the '
                 'same side?', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    paths = _fig_save(fig, out, 'dev_within_face', rows)
    plt.close(fig)
    return paths


def _fig_profile_examples(plt, data, out):
    import random as _random
    views = nz.read_csv(data / 'dev_views.csv')
    feet = nz.read_csv(data / 'label_feet.csv')
    lens = {r['face_uid']: float(r['len_m']) for r in nz.read_csv(data / 'view_reach.csv')}
    both = set()
    for src in SOURCES:
        both |= set(_dev_groups(views, src, 'all'))
    partial = sorted({r['face_uid'] for r in views if r['face_tier'] == 'partial'} & both)
    pick = sorted(_random.Random(SEED).sample(partial, min(N_EXAMPLES, len(partial))),
                  key=lambda u: (int(u.split(':')[1]), u))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharey=True)
    color = {'absent': C_ABSENT, 'present': C_PRESENT, 'excluded': C_EXCL}
    rows = []
    for ax, uid in zip(axes.ravel(), pick):
        for r in views:
            if r['face_uid'] != uid:
                continue
            obs = _bool(r['observed'])
            y = nl._f(r['share']) if obs else -0.06
            c = color[r['truth']]
            ax.plot([float(r['s_m'])], [y], marker=SRC_MARK[r['source']], ms=7, ls='none',
                    color=c if obs else 'white', mec=c if obs else INK2, mew=1.2)
            rows.append({'face_uid': uid, 'kind': 'view', 'source': r['source'],
                         's_m': r['s_m'], 'share': r['share'], 'observed': obs,
                         'truth': r['truth'], 'klass': r['klass']})
        for f in feet:
            if f['face_uid'] != uid:
                continue
            own = f['kind'] == 'own'
            ax.plot([float(f['s_m'])], [-0.13], marker='v' if own else '^', ms=6, ls='none',
                    color=C_ABSENT if own else C_PRESENT)
            rows.append({'face_uid': uid, 'kind': f['kind'], 's_m': f['s_m'],
                         'label_uid': f['label_uid'], 'ends_abruptly': f['ends_abruptly']})
        ax.axhline(0, color=GRID, lw=0.8)
        ax.set_xlim(0, lens.get(uid, ax.get_xlim()[1]))
        ax.set_ylim(-0.18, 1.0)
        ax.set_title(uid, loc='left', fontsize=9)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel('station along the street (m)')
    for ax in axes[:, 0]:
        ax.set_ylabel('walkway share of the view')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='none', color=C_ABSENT, label='absent stretch'),
               Line2D([], [], marker='o', ls='none', color=C_PRESENT, label='present stretch'),
               Line2D([], [], marker='o', ls='none', color=C_EXCL, label='excluded stretch'),
               Line2D([], [], marker='o', ls='none', color=INK, mfc='white',
                      label='Mapillary (circle)'),
               Line2D([], [], marker='s', ls='none', color=INK, mfc='white', label='GSV (square)'),
               Line2D([], [], marker='o', ls='none', mfc='white', mec=INK2,
                      label='unobserved view (below 0)'),
               Line2D([], [], marker='v', ls='none', color=C_ABSENT, label='own expert label'),
               Line2D([], [], marker='^', ls='none', color=C_PRESENT,
                      label='anchor (opposite label: this side has one)')]
    fig.legend(handles=handles, frameon=False, fontsize=7.5, loc='lower left', ncol=4,
               bbox_to_anchor=(0.01, 0.0))
    fig.suptitle(f'Dev partial faces with both stretch classes ({len(pick)} of {len(partial)}, '
                 f'seed {SEED}): walkway share by station', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    paths = _fig_save(fig, out, 'profile_examples', rows)
    plt.close(fig)
    return paths


def cmd_figures(args):
    """Stage-1 figures, one question each, from committed files in --data only (no bands)."""
    matplotlib, plt = _fig_setup()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for fn in (_fig_view_reach, _fig_dev_face_pooling, _fig_dev_within_face,
               _fig_profile_examples):
        written += fn(plt, data, out)
    nz.write_json(out / 'figures_manifest.json', {
        'files_sha256': {p.name: nz.sha256_file(p) for p in written},
        'alt_text': ALT, 'matplotlib': matplotlib.__version__, 'numpy': np.__version__})
    print(f'figures: {len(written)} files -> {out}')


# --- main -----------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(s):
        s.add_argument('--data', default=str(DATA_DIR))
        s.add_argument('--laurens-data', default=str(LAURENS_DATA))
        s.add_argument('--seattle-data', default=str(SEATTLE_DATA))
    s = sub.add_parser('stretches')
    s.add_argument('--laurens-data', default=str(LAURENS_DATA))
    s.add_argument('--snapshot', default=None, help='default: the study snapshot')
    s.add_argument('--faces', default=None, help='default: <laurens-data>/faces.csv')
    s.add_argument('--out', default=str(DATA_DIR))
    s = sub.add_parser('dev')
    common(s)
    s.add_argument('--n-boot', type=int, default=N_BOOT)
    s.add_argument('--n-perm', type=int, default=N_PERM)
    s = sub.add_parser('score')
    common(s)
    s.add_argument('--read-test', choices=READS, default=None)
    s.add_argument('--confirm', default=None, help='a later faces/stretches dir, scored once')
    s = sub.add_parser('figures')
    s.add_argument('--data', default=str(DATA_DIR))
    s.add_argument('--out', default=str(FIG_DIR))
    args = ap.parse_args(argv)
    {'stretches': cmd_stretches, 'dev': cmd_dev, 'score': cmd_score,
     'figures': cmd_figures}[args.cmd](args)


if __name__ == '__main__':
    main()
