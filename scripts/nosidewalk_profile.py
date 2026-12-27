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
    # dev split only (33 Laurens streets, Seattle's dev split): selection, dev.json, prereg.json;
    # a re-stamp that changes prereg.json needs --amend "<reason>" (dated, kept in prereg.json)
    python scripts/nosidewalk_profile.py dev
    # provenance of the pre-registration's q75 baselines: #208's PUBLISHED test-split face
    # scores (face_scores.csv; no band read) -> baseline_208.json. Not an input of any read.
    python scripts/nosidewalk_profile.py baseline
    # stage 2, Jon's decision A: reads the test split once (written and unit-tested, not run)
    python scripts/nosidewalk_profile.py score --read-test face
    # every figure from committed files only (code: nosidewalk_profile_figures.py, not pinned)
    python scripts/nosidewalk_profile.py figures

`score` refuses without --read-test, without a prereg.json whose input hashes and script
hash match, if this script, prereg.json or stretches.csv (and a --confirm dir's inputs) is
modified, untracked, git-ignored or differs from HEAD's blob, and on a second read of the
same kind. Stdlib + numpy; matplotlib for figures.
"""
import argparse
import hashlib
import json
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
SEED = nl.SEED                       # 20261208, #208's seed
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
SEATTLE_TAU = nl.SEATTLE_TAU_GSV                     # used for both sources, as in #208
READS = ('face', 'all')
DISC_CI_MIN_STREETS = nl.DISC_CI_MIN_STREETS     # 10: no discordant CI below this (#208)
READ_MARKERS = ('score_face.json', 'score_all.json')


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
    """Per statistic: nz.threshold_for_recall on these face rows (unweighted, as #208)."""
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
    discordant streets, a street bootstrap over those streets alone, as #208's discordant CI;
    null below DISC_CI_MIN_STREETS streets, as #208)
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
    dreps = nl.paired_bootstrap(disc, disc_fn, n_boot) if n_disc >= DISC_CI_MIN_STREETS else []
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


def input_hashes(args, skip=None):
    skip = Path(skip).resolve() if skip else None
    return {_rel(p): sha256_input(p) for p in input_paths(args)
            if skip is None or Path(p).resolve() != skip}


def script_sha256():
    return nl.lf_sha256(SCRIPT_PATH)


def git_dirty(paths, cwd=REPO_ROOT):
    """Paths among `paths` that are not committed as they stand: untracked or ignored (a file
    under a .gitignore'd directory such as runs/ is neither tracked nor listed by a plain
    `git status`: review 1, S1), modified, or whose bytes differ from HEAD's blob (which also
    catches `update-index --assume-unchanged` / `--skip-worktree`). Paths are resolved against
    the process cwd first, as the loaders resolve them (review 2, F1). A git failure counts as
    dirty."""
    paths = [Path(p).resolve() for p in paths]
    out = []
    for p in paths:
        r = subprocess.run(['git', 'ls-files', '--error-unmatch', '--', str(p)], cwd=cwd,
                           capture_output=True, text=True)
        if r.returncode != 0:
            out.append(f'{p} (not tracked)')
            continue
        try:
            rel = p.relative_to(Path(cwd).resolve()).as_posix()
        except ValueError:
            out.append(f'{p} (outside the repo)')
            continue
        head = subprocess.run(['git', 'rev-parse', f'HEAD:{rel}'], cwd=cwd,
                              capture_output=True, text=True)
        work = subprocess.run(['git', 'hash-object', '--', str(p)], cwd=cwd,
                              capture_output=True, text=True)
        if head.returncode != 0 or work.returncode != 0 or head.stdout.strip() != work.stdout.strip():
            out.append(f'{p} (differs from HEAD)')
    r = subprocess.run(['git', 'status', '--porcelain', '--ignored', '--',
                        *[str(p) for p in paths]], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        return out + [f'(git status failed: {r.stderr.strip()})']
    return out + [ln[3:] for ln in r.stdout.splitlines() if ln.strip()]


def git_head(cwd=REPO_ROOT):
    r = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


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
    out, views_out, faces_out, q75_raw = {}, [], [], {}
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
            q75_raw[(src, r['face_uid'])] = r['q75']
            faces_out.append({'source': src, 'face_uid': r['face_uid'], 'pattern': r['pattern'],
                              'truth': r['truth'], 'tier': r['tier'],
                              'n_observed': r['n_observed'],
                              **{c: _r6(r[c]) for c in CANDIDATES}})
    return out, views_out, faces_out, q75_raw


def _r6(v):
    return '' if v is None else round(float(v), 6)


def check_208_q75(q75_raw, laurens_data):
    """Unrounded q75 recomputed here against #208's committed face score (6 decimals): the arm is
    unchanged when every difference is within that rounding."""
    fs = {r['face_uid']: r for r in nz.read_csv(Path(laurens_data) / 'face_scores.csv')}
    diffs = []
    for (src, uid), q in sorted(q75_raw.items()):
        c = fs.get(uid, {}).get(f'score_{src}')
        if c not in (None, ''):
            diffs.append(abs(q - float(c)))
    return {'n': len(diffs), 'max_abs_diff': max(diffs) if diffs else None,
            'committed_decimals': 6}


def baseline_208(laurens_data, n_boot=N_BOOT):
    """The registered comparison's baselines from #208's committed, already published face
    scores (face_scores.csv, q75 per source): no band is read. On the test split: discordant AUC
    with a street bootstrap over those streets, the streets where the absent side scores lower
    (ties 1/2), overall, partial-vs-present and full-tier AUC (review 1, S5)."""
    rows = []
    for r in nz.read_csv(Path(laurens_data) / 'face_scores.csv'):
        if r['split'] != 'test':
            continue
        rows.append(dict(r, street_edge_id=int(r['street_edge_id']),
                         stratum='D' if r['pattern'] == 'AP' else 'O',
                         **{f'score_{s}': nl._f(r[f'score_{s}']) for s in SOURCES}))
    out = {}
    for src in SOURCES:
        k = f'score_{src}'
        disc = [r for r in rows if r['pattern'] == 'AP']
        streets = sorted({r['street_edge_id'] for r in disc})
        lower, both = 0.0, 0
        for e in streets:
            a = [r[k] for r in disc if r['street_edge_id'] == e and r['truth'] == 'absent']
            p = [r[k] for r in disc if r['street_edge_id'] == e and r['truth'] == 'present']
            if a and p and a[0] is not None and p[0] is not None:
                both += 1
                lower += (a[0] < p[0]) + 0.5 * (a[0] == p[0])
        reps = nl.paired_bootstrap(disc, lambda smp: {'auc': nl.metric_block(smp, 'truth', k)
                                                      .get('auc')}, n_boot) \
            if len(streets) >= DISC_CI_MIN_STREETS else []
        part = [r for r in rows if r['tier'] == 'partial' or r['truth'] == 'present']
        out[src] = {'test_disc_streets': len(streets),
                    'test_disc_q75_auc': nl.metric_block(disc, 'truth', k).get('auc'),
                    'test_disc_q75_auc_ci95': nz.ci(reps, 'auc') if reps else None,
                    'test_disc_streets_both_scored': both,
                    'test_disc_streets_absent_side_lower': lower,
                    'test_q75_auc': nl.metric_block(rows, 'truth', k).get('auc'),
                    'test_q75_partial_vs_present_auc': nl.metric_block(part, 'truth', k).get('auc'),
                    'test_q75_full_tier_auc': nl.metric_block(rows, 'truth_full', k).get('auc')}
    return {'source': _rel(Path(laurens_data) / 'face_scores.csv'),
            'note': "#208's published q75 face scores, test split; no band is read. score "
                    're-derives the discordant AUC and CI as face.<src>.registered.q75_disc_auc / '
                    'q75_disc_auc_ci95 when every discordant test face is scored in that source',
            **out}


def cmd_baseline(args):
    """Writes baseline_208.json: the pre-registration's q75 baselines (section 1.5) from #208's
    published face scores. Kept out of `dev`, which reads the dev split only (review 2, F3)."""
    P = Path(args.data)
    nz.write_json(P / 'baseline_208.json', baseline_208(args.laurens_data, args.n_boot))
    print(f"baseline: {P / 'baseline_208.json'}")


def dev_rows(rows):
    """The dev-split stretches; `laurens_dev` refuses anything else."""
    return [r for r in rows if r['split'] == 'dev']


def amendments_for(P, new, amend, today):
    """The amendment list to write with `new` (a prereg dict without `amendments`). An
    unchanged re-stamp keeps the old list and needs nothing; a change to an existing
    prereg.json needs --amend "<reason>", before or after a read, and appends a dated entry
    naming any read markers present (review 1 S3, review 2 F2)."""
    old = P / 'prereg.json'
    if not old.exists():
        return [{'n': 1, 'date_utc': today, 'reason': amend, 'after_reads': []}] if amend else []
    prev = json.loads(old.read_text(encoding='utf-8'))
    amendments = prev.pop('amendments', [])
    new = json.loads(json.dumps(new))                 # tuples -> lists, as written
    if prev == new:
        if amend:
            print('dev: prereg.json unchanged; --amend not recorded')
        return amendments
    reads = [m for m in READ_MARKERS if (P / m).exists()]
    if not amend:
        changed = sorted(k for k in set(prev) | set(new) if prev.get(k) != new.get(k))
        raise SystemExit(f'dev: this re-stamp changes prereg.json ({changed}'
                         + (f'; after the reads {reads}' if reads else '')
                         + '); that is an amendment: pass --amend "<reason>"')
    return amendments + [{'n': len(amendments) + 1, 'date_utc': today, 'reason': amend,
                          'after_reads': reads}]


def json_sha256(obj):
    """sha256 of obj as nz.write_json writes it (LF), so a file can be hashed before writing."""
    return hashlib.sha256((json.dumps(obj, indent=1, sort_keys=True) + '\n')
                          .encode('utf-8')).hexdigest()


def cmd_dev(args):
    nl.check_pin()
    dev, views_out, faces_out, prereg = compute_dev(args)
    P = Path(args.data)
    prereg['amendments'] = amendments_for(P, prereg, args.amend,
                                          datetime.now(timezone.utc).date().isoformat())
    nz.write_json(P / 'dev.json', dev)
    nz.write_csv(P / 'dev_views.csv', views_out)
    nz.write_csv(P / 'dev_faces.csv', faces_out)
    nz.write_json(P / 'prereg.json', prereg)
    print(json.dumps({'selection': dev['selection'],
                      'q75_check': dev['check_q75_equals_208_face_score']}, indent=1))


def compute_dev(args):
    """dev.json, the dev view and face rows, and prereg.json (without `amendments`), in memory.
    Reads the dev split only."""
    L, S, P = Path(args.laurens_data), Path(args.seattle_data), Path(args.data)
    stretches = dev_rows(read_stretches(P / 'stretches.csv'))
    bands = load_band_subset(L / 'view_bands.jsonl.gz', {r['view_id'] for r in stretches})
    lau, views_out, faces_out, q75_raw = laurens_dev(stretches, bands, id2label_of(L),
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
           'check_q75_equals_208_face_score': check_208_q75(q75_raw, L),
           'n_boot': args.n_boot, 'n_perm': args.n_perm, 'seed': SEED,
           'test_split_band_scores_read': False}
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
        'inputs_sha256': {**input_hashes(args, skip=P / 'dev.json'),
                          _rel(P / 'dev.json'): json_sha256(dev)}}
    return dev, views_out, faces_out, prereg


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
    P = Path(args.data).resolve()               # one resolution for the guard and the read (F1)
    if args.confirm:
        args.confirm = str(Path(args.confirm).resolve())
    args.data = str(P)
    guarded = [SCRIPT_PATH, P / 'prereg.json', P / 'stretches.csv']
    if args.confirm:
        guarded += [Path(args.confirm) / 'faces.csv', Path(args.confirm) / 'stretches.csv']
    dirty = git_dirty(guarded)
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
             'script_sha256': script_sha256(), 'git_head': git_head(),
             'confirm': bool(args.confirm)}
    if args.confirm:
        stamp['confirm_inputs_sha256'] = {
            _rel(Path(args.confirm) / n): sha256_input(Path(args.confirm) / n)
            for n in ('faces.csv', 'stretches.csv')}
    if 'face' in parts:
        face = {'read': 'face', **stamp, 'face': res['face']}
        if 'seattle_test_descriptive' in res:
            face['seattle_test_descriptive'] = res['seattle_test_descriptive']
        nz.write_json(out_dir / name('face'), face)
    if 'stretch' in parts:
        nz.write_json(out_dir / name('all'), {'read': 'all', **stamp, 'stretch': res['stretch']})
    print(f"score: {args.read_test} read written to {out_dir}")


# --- figures --------------------------------------------------------------------------------------

def cmd_figures(args):
    """Figures live in scripts/nosidewalk_profile_figures.py, outside the hash-pinned analysis,
    so a stage-2 figure never changes this file (review 1, S3)."""
    import nosidewalk_profile_figures as figs
    figs.cmd_figures(args)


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
    s.add_argument('--amend', default=None,
                   help='reason, required when the re-stamp changes prereg.json; appended, '
                        'dated, to prereg.json amendments')
    s = sub.add_parser('baseline')
    s.add_argument('--data', default=str(DATA_DIR))
    s.add_argument('--laurens-data', default=str(LAURENS_DATA))
    s.add_argument('--n-boot', type=int, default=N_BOOT)
    s = sub.add_parser('score')
    common(s)
    s.add_argument('--read-test', choices=READS, default=None)
    s.add_argument('--confirm', default=None, help='a later faces/stretches dir, scored once')
    s = sub.add_parser('figures')
    s.add_argument('--data', default=str(DATA_DIR))
    s.add_argument('--out', default=str(FIG_DIR))
    args = ap.parse_args(argv)
    {'stretches': cmd_stretches, 'dev': cmd_dev, 'baseline': cmd_baseline, 'score': cmd_score,
     'figures': cmd_figures}[args.cmd](args)


if __name__ == '__main__':
    main()
