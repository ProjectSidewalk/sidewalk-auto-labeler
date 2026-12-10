"""Stretch truth, pooling and read guards of scripts/nosidewalk_profile.py (issue #212).

Only what the profile study adds on top of scripts/nosidewalk_laurens.py: label feet on the
street, the stretch truth rules, one stretch per rendered view, per-view scoring, the
low-tail face statistics, the within-face rate and its permutation null, the candidate
selection rule and the guards on the test read. Everything runs on synthetic rows: no
committed band score is read here.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import nosidewalk_profile as npf
import nosidewalk_zeroshot as nz

# A street digitized due east for ~100 m, then due north for ~100 m (a bent centerline).
LAT0, LNG0 = 42.84, -94.85
DLAT = 1 / 111_195.0                       # degrees of latitude per metre (approx.)
DLNG = DLAT / np.cos(np.radians(LAT0))
BENT = [(LNG0, LAT0), (LNG0 + 100 * DLNG, LAT0), (LNG0 + 100 * DLNG, LAT0 + 100 * DLAT)]


def _lab(label_id, side, east, north, tags=()):
    return {'label_id': label_id, 'street_edge_id': 7, 'side': side, 'tags': frozenset(tags),
            'lat': LAT0 + north * DLAT, 'lng': LNG0 + east * DLNG}


def _foot(s, label_id=1, tags=()):
    return {'s_m': float(s), 'label_id': label_id, 'tags': frozenset(tags)}


# --- 1. label feet ---------------------------------------------------------------------------

def test_label_foot_on_bent_centerline_keeps_side_and_clamps():
    g = nz.EdgeGeom(BENT)
    assert g.length == pytest.approx(200, abs=0.5)
    # 30 m up the second leg, 4 m east of it: station ~130 m; east of a northbound leg is right
    f = npf.label_foot(g, _lab(1, 'left', 104, 30))
    assert f['s_m'] == pytest.approx(130, abs=0.5)
    assert f['side'] == 'left'                           # the stored side is kept, not recomputed
    assert f['cross_m'] == pytest.approx(-4, abs=0.2)    # geometrically right of the direction
    # past the far end and before the start: clamped to the ends of the path
    assert npf.label_foot(g, _lab(2, 'right', 100, 140))['s_m'] == pytest.approx(g.length)
    assert npf.label_foot(g, _lab(3, 'right', -25, 0))['s_m'] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        npf.label_foot(g, dict(_lab(4, 'left', 10, 0), lat=None))


def test_index_labels_sorts_feet_and_routes_anchors_and_sideless():
    g = nz.EdgeGeom(BENT)
    labs = [_lab(10, 'left', 50, 0), _lab(11, 'left', 20, 0),
            _lab(12, 'right', 60, 0, tags=[npf.nl.TAG_OTHER_SIDE]),
            _lab(13, None, 80, 0),
            dict(_lab(14, 'left', 10, 0), street_edge_id=99)]      # another street: ignored
    idx = npf.index_labels(labs, {7: g, 99: g}, study_edges={7})
    assert [f['label_id'] for f in idx['own'][(7, 'left')]] == [11, 10]
    assert [round(s) for s in idx['anchors'][(7, 'left')]] == [60]   # anchors the opposite face
    assert idx['anchors'].get((7, 'right'), []) == []
    assert [round(s) for s in idx['sideless'][7]] == [80]
    assert all(f['label_id'] != 14 for v in idx['own'].values() for f in v)


# --- 2. radii --------------------------------------------------------------------------------

def test_radii_inclusive_and_other_labels_change_nothing():
    own = [_foot(50)]
    assert npf.stretch_truth('absent', 60.0, own, [], []) == ('absent', 'absent')
    assert npf.stretch_truth('absent', 60.01, own, [], []) == ('excluded', 'edge')
    assert npf.stretch_truth('absent', 70.0, own, [], []) == ('excluded', 'edge')
    assert npf.stretch_truth('absent', 70.01, own, [], []) == ('present', 'loose')
    assert npf.stretch_truth('absent', 30.0, own, [], []) == ('excluded', 'edge')
    # an opposite-side or other-street label never enters `own`, so the index decides; a
    # label at 75 m on the other face (not tagged) is not an anchor and changes nothing
    g = nz.EdgeGeom(BENT)
    idx = npf.index_labels([_lab(1, 'left', 50, 0), _lab(2, 'right', 75, 0),
                            dict(_lab(3, 'left', 80, 0), street_edge_id=8)],
                           {7: g, 8: g}, study_edges={7, 8})
    t = npf.stretch_truth('absent', 80.0, idx['own'][(7, 'left')],
                          idx['anchors'].get((7, 'left'), []), idx['sideless'].get(7, []))
    assert t == ('present', 'loose')


# --- 3. anchors, conflicts, exclusions, bounded vs loose ----------------------------------------

def test_rule_table_in_order():
    st = npf.stretch_truth
    assert st('unknown', 5.0, [], [], []) == ('excluded', 'unknown_face')
    assert st('present', 5.0, [], [5.0], []) == ('present', 'face')
    own = [_foot(50, 1)]
    assert st('absent', 52.0, own, [58.0], []) == ('excluded', 'label_conflict')
    assert st('absent', 52.0, own, [62.5], []) == ('absent', 'absent')        # anchor 10.5 m away
    assert st('absent', 65.0, own, [60.0], []) == ('excluded', 'edge_anchor')
    assert st('absent', 75.0, own, [], [90.0]) == ('excluded', 'sideless')
    assert st('absent', 75.0, own, [80.0], [90.0]) == ('excluded', 'sideless')  # before anchor
    tagged = [_foot(50, 1, [npf.TAG_NS])]
    assert st('absent', 75.0, tagged, [], []) == ('excluded', 'tag')
    assert st('absent', 75.0, tagged, [80.0], []) == ('excluded', 'tag_conflict')
    assert st('absent', 75.0, own, [80.0], []) == ('present', 'anchor')
    ends = [_foot(50, 1, [npf.nl.TAG_ENDS]), _foot(10, 2)]
    assert st('absent', 75.0, ends, [], []) == ('present', 'bounded')         # nearest is tagged
    assert st('absent', 75.0, [_foot(50, 1), _foot(10, 2, [npf.nl.TAG_ENDS])], [], []) == \
        ('present', 'loose')                                                   # nearest is not


def test_sensitivity_columns():
    own = [_foot(50, 1)]
    c = npf.truth_columns('absent', 65.0, own, [60.0], [])
    assert (c['truth'], c['klass']) == ('excluded', 'edge_anchor')
    assert c['truth_edge_anchor_present'] == 'present'
    assert c['truth_dist'] == 'excluded'
    assert c['truth_r15_30'] == 'excluded'            # the label conflict at 15 m
    tag = npf.truth_columns('absent', 75.0, [_foot(50, 1, [npf.TAG_NS])], [], [])
    assert tag['truth'] == 'excluded' and tag['truth_tag_absent'] == 'absent'
    assert tag['truth_dist'] == 'present'             # distance only ignores the tag
    r = npf.truth_columns('absent', 58.0, own, [], [])
    assert (r['truth'], r['truth_r7_15']) == ('absent', 'excluded')


# --- 4. one stretch per rendered study view ------------------------------------------------------

def _faces():
    return {'laurens:7:left': {'face_uid': 'laurens:7:left', 'street_edge_id': '7',
                               'street_side': 'left', 'truth': 'absent', 'truth_full': 'absent',
                               'tier': 'partial', 'split': 'dev', 'pattern': 'AP'},
            'laurens:7:right': {'face_uid': 'laurens:7:right', 'street_edge_id': '7',
                                'street_side': 'right', 'truth': 'present',
                                'truth_full': 'present', 'tier': '', 'split': 'dev',
                                'pattern': 'AP'}}


def _view(src, pano, side, s):
    return {'view_id': f'{src}_{pano}_7_{side}', 'source': src, 'pano_id': pano,
            'street_edge_id': '7', 'street_side': side, 'face_uid': f'laurens:7:{side}',
            's_m': str(s)}


def test_one_stretch_per_rendered_study_view_with_unique_city_ids():
    idx = {'own': {(7, 'left'): [_foot(20)]}, 'anchors': {}, 'sideless': {}}
    views = [_view('mly', 'a', 'left', 20), _view('mly', 'a', 'right', 20),
             _view('mly', 'b', 'left', 60), _view('gsv', 'a', 'left', 20),
             dict(_view('mly', 'c', 'left', 30), face_uid='laurens:8:left')]   # not a study face
    rows = npf.build_stretches(views, _faces(), idx)
    assert len(rows) == 4
    assert {r['stretch_uid'] for r in rows} == {f"laurens:{v['view_id']}" for v in views[:4]}
    assert all(r['stretch_uid'].startswith('laurens:') for r in rows)
    by = {r['view_id']: r for r in rows}
    assert by['mly_a_7_left']['klass'] == 'absent' and by['mly_b_7_left']['klass'] == 'loose'
    assert by['mly_a_7_right']['klass'] == 'face'
    assert by['mly_b_7_left']['nearest_label_uid'] == 'laurens:1'
    with pytest.raises(ValueError):
        npf.build_stretches(views[:2] + views[:1], _faces(), idx)


# --- 5. scoring ----------------------------------------------------------------------------

LABELS = list(nz.WALKWAY_CLASSES) + list(nz.CURB_CLASSES) + list(nz.OCCLUDER_CLASSES) + ['Road']
ID2LABEL = dict(enumerate(LABELS))


def _hist(share, occluded=0):
    h = [0] * len(LABELS)
    walk = int(round(share * 100))
    h[LABELS.index('Sidewalk')] = walk
    h[LABELS.index('Road')] = 100 - walk
    h[LABELS.index('Car')] = occluded
    return h


def _band(vid, share, occluded=0, near=None):
    return {'view_id': vid, 'all': _hist(share, occluded),
            'near': _hist(share if near is None else near, occluded),
            'far': _hist(share, occluded)}


def test_scoring_drops_unobserved_and_refuses_missing_band():
    rows = [{'view_id': 'v1', 'split': 'dev'}, {'view_id': 'v2', 'split': 'dev'}]
    bands = {'v1': _band('v1', 0.3), 'v2': _band('v2', 0.3, occluded=150)}   # 60% occluded
    out = npf.score_views(rows, bands, ID2LABEL)
    assert out[0]['observed'] and out[0]['share'] == pytest.approx(0.3)
    assert not out[1]['observed'] and out[1]['share'] is None
    near = npf.score_views(rows[:1], {'v1': _band('v1', 0.3, near=0.8)}, ID2LABEL, band='near')
    assert near[0]['share'] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        npf.score_views(rows, {'v1': bands['v1']}, ID2LABEL)


def test_dev_refuses_a_test_split_row():
    npf.require_split([{'split': 'dev', 'stretch_uid': 'laurens:x'}], 'dev')
    with pytest.raises(ValueError):
        npf.require_split([{'split': 'dev'}, {'split': 'test', 'stretch_uid': 'laurens:y'}], 'dev')
    with pytest.raises(ValueError):          # Seattle rows are guarded the same way
        npf.seattle_rows([{'face_uid': 'seattle:1:left', 'split': 'test'}], 'dev')


# --- 6. within-face rate and its null ------------------------------------------------------

def test_within_face_rate_pooled_and_per_face():
    groups = {'f1': ([0.0, 0.1], [0.5]),          # 2 wins of 2
              'f2': ([0.4], [0.4, 0.2])}          # 1 tie, 1 loss -> 0.25
    r = npf.within_face_rate(groups)
    assert r['n_faces'] == 2 and r['n_pairs'] == 4
    assert r['pooled'] == pytest.approx((2 + 0.5) / 4)
    assert r['mean_face'] == pytest.approx((1.0 + 0.25) / 2)
    const = {'a': ([0.3, 0.3], [0.3]), 'b': ([0.0], [0.0, 0.0])}
    assert npf.within_face_rate(const)['pooled'] == 0.5


def test_permutation_is_seeded_and_stratified_by_face():
    groups = {'f1': ([0.0, 0.1], [0.5, 0.7]), 'f2': ([0.2], [0.9, 0.95])}
    a = npf.permute_groups(groups, np.random.default_rng(5))
    b = npf.permute_groups(groups, np.random.default_rng(5))
    assert a == b
    for k in groups:                                  # a face keeps its own scores
        assert sorted(a[k][0] + a[k][1]) == sorted(groups[k][0] + groups[k][1])
        assert (len(a[k][0]), len(a[k][1])) == (len(groups[k][0]), len(groups[k][1]))
    n1 = npf.within_face_null(groups, n_perm=200, seed=3)
    assert n1 == npf.within_face_null(groups, n_perm=200, seed=3)
    assert len(n1['null']) == 200 and 0 < n1['p_one_sided'] <= 1
    const = {'a': ([0.3, 0.3], [0.3])}
    assert set(npf.within_face_null(const, n_perm=20, seed=1)['null']) == {0.5}


def test_groups_from_rows_uses_absent_faces_and_tier_classes():
    rows = [dict(face_uid='f', face_truth='absent', klass='absent', truth='absent', share=0.1,
                 observed=True),
            dict(face_uid='f', face_truth='absent', klass='loose', truth='present', share=0.4,
                 observed=True),
            dict(face_uid='f', face_truth='absent', klass='bounded', truth='present', share=0.5,
                 observed=True),
            dict(face_uid='f', face_truth='absent', klass='anchor', truth='present', share=None,
                 observed=False),
            dict(face_uid='g', face_truth='present', klass='face', truth='present', share=0.5,
                 observed=True)]
    assert npf.groups_from_rows(rows, npf.TIERS['all']) == {'f': ([0.1], [0.4, 0.5])}
    assert npf.groups_from_rows(rows, npf.TIERS['strict']) == {'f': ([0.1], [0.5])}


# --- 7. face statistics ------------------------------------------------------------------------

def test_low_tail_statistics_in_station_order():
    pts = [(40.0, 0.9), (10.0, 0.0), (25.0, 0.8), (55.0, 0.05)]
    st = npf.face_stats(pts)
    assert st['min'] == 0.0 and st['min2'] == 0.05
    assert st['q75'] == pytest.approx(float(np.percentile([0.9, 0.0, 0.8, 0.05], 75)))
    # station order 0.0, 0.8, 0.9, 0.05: adjacent maxima 0.8, 0.9, 0.9 -> 0.8
    assert st['run2'] == pytest.approx(0.8)
    assert npf.face_stats([(1.0, 0.2)]) is None
    flat = npf.face_stats([(s, 0.25) for s in (5.0, 15.0, 30.0)])
    assert flat['min'] == flat['min2'] == flat['run2'] == flat['q75'] == 0.25


def test_face_table_one_shared_face_set():
    rows = [dict(face_uid='f', s_m=10.0, share=0.1, observed=True),
            dict(face_uid='f', s_m=30.0, share=None, observed=False),
            dict(face_uid='f', s_m=20.0, share=0.6, observed=True),
            dict(face_uid='g', s_m=10.0, share=0.4, observed=True)]   # one observed view
    t = npf.face_table(rows)
    assert set(t) == {'f'}
    assert t['f']['n_observed'] == 2
    assert all(t['f'][k] is not None for k in npf.CANDIDATES)


# --- 8. selection ------------------------------------------------------------------------------

def test_selection_rule():
    lau = {'q75': 0.80, 'min': 0.93, 'min2': 0.89, 'run2': 0.87}
    sea = {'q75': 0.95, 'min': 0.91, 'min2': 0.98, 'run2': 0.96}
    sel, elig = npf.select_candidate(lau, sea)
    assert sel == 'min2' and elig == ['q75', 'min2', 'run2']        # min is below q75 on Seattle
    sel, _ = npf.select_candidate({'q75': 0.87, 'min': 0.72, 'min2': 0.77, 'run2': 0.77},
                                  {'q75': 0.81, 'min': 0.68, 'min2': 0.78, 'run2': 0.84})
    assert sel == 'q75'                                               # q75 is a candidate
    sel, _ = npf.select_candidate({'q75': 0.8, 'min': 0.9, 'min2': 0.9, 'run2': 0.9},
                                  {'q75': 0.8, 'min': 0.8, 'min2': 0.85, 'run2': 0.9})
    assert sel == 'min'                                               # ties: earlier candidate
    sel, elig = npf.select_candidate({'q75': 0.8, 'min': 0.9, 'min2': 0.7, 'run2': 0.7},
                                     {'q75': 0.8, 'min': None, 'min2': 0.9, 'run2': 0.9})
    assert sel == 'q75' and 'min' not in elig                         # no Seattle AUC: ineligible


# --- 9. the test read's guards -------------------------------------------------------------

def _synthetic_bundle():
    """Two test streets per pattern, both sources, every stretch class; shares made up."""
    stretches, bands = [], {}
    specs = [  # (edge, pattern, side, face truth, tier, [(s, klass, truth, share)])
        (1, 'AP', 'left', 'absent', 'partial',
         [(15, 'absent', 'absent', 0.0), (30, 'absent', 'absent', 0.01),
          (70, 'bounded', 'present', 0.3), (90, 'loose', 'present', 0.2)]),
        (1, 'AP', 'right', 'present', '', [(15, 'face', 'present', 0.4),
                                            (40, 'face', 'present', 0.5)]),
        (2, 'AP', 'left', 'present', '', [(15, 'face', 'present', 0.02),
                                           (40, 'face', 'present', 0.6)]),
        (2, 'AP', 'right', 'absent', 'full', [(15, 'absent', 'absent', 0.0),
                                               (40, 'absent', 'absent', 0.05)]),
        (3, 'AA', 'left', 'absent', 'full', [(15, 'absent', 'absent', 0.0),
                                              (40, 'absent', 'absent', 0.0)]),
        (3, 'AA', 'right', 'absent', 'partial',
         [(15, 'absent', 'absent', 0.1), (60, 'anchor', 'present', 0.0),
          (80, 'edge', 'excluded', 0.3)]),
        (4, 'PP', 'left', 'present', '', [(15, 'face', 'present', 0.7),
                                           (40, 'face', 'present', 0.0)]),
        (4, 'PP', 'right', 'present', '', [(15, 'face', 'present', 0.3),
                                            (40, 'face', 'present', 0.4)]),
    ]
    for src in ('mly', 'gsv'):
        for e, pat, side, ft, tier, pts in specs:
            for i, (s, klass, truth, share) in enumerate(pts):
                vid = f'{src}_p{e}{i}_{e}_{side}'
                row = {'stretch_uid': f'laurens:{vid}', 'view_id': vid, 'source': src,
                       'face_uid': f'laurens:{e}:{side}', 'street_edge_id': str(e),
                       'street_side': side, 'split': 'test', 'pattern': pat,
                       'face_truth': ft, 'face_truth_full': ('absent' if tier == 'full' else
                                                             'excluded' if ft == 'absent'
                                                             else ft),
                       'face_tier': tier, 's_m': str(s), 'klass': klass, 'truth': truth}
                for col in npf.SENSITIVITY_TRUTHS:
                    row[col] = truth
                stretches.append(row)
                bands[vid] = _band(vid, share)
    seattle = {'faces': [], 'views': {'gsv': [], 'mly': []}, 'bands': {}, 'id2label': ID2LABEL}
    return {'stretches': stretches, 'bands': bands, 'id2label': ID2LABEL, 'seattle': seattle}


@pytest.fixture
def score_env(tmp_path, monkeypatch):
    data = tmp_path / 'profile'
    data.mkdir()
    hashes = {'stretches.csv': 'a' * 64, 'faces.csv': 'b' * 64}
    prereg = {'inputs_sha256': hashes, 'script_sha256': 'c' * 64,
              'selected': {'gsv': 'min2', 'mly': 'q75'},
              'refit_tau': {src: {k: 0.05 for k in npf.CANDIDATES} for src in ('gsv', 'mly')},
              'seed': npf.SEED, 'n_boot': 50, 'n_perm': 50}
    (data / 'prereg.json').write_text(json.dumps(prereg), encoding='utf-8')
    monkeypatch.setattr(npf, 'input_hashes', lambda args: dict(hashes))
    monkeypatch.setattr(npf, 'script_sha256', lambda: 'c' * 64)
    monkeypatch.setattr(npf, 'git_dirty', lambda paths: [])
    monkeypatch.setattr(npf, 'load_inputs', lambda args, prereg: _synthetic_bundle())
    monkeypatch.setattr(npf, 'load_confirm_inputs',
                        lambda args, prereg: _synthetic_bundle())
    return data


def _score(data, *extra):
    npf.main(['score', '--data', str(data), *extra])      # reps come from prereg.json


def test_score_refuses_without_read_test_or_matching_prereg(score_env, monkeypatch):
    with pytest.raises(SystemExit, match='read-test'):
        _score(score_env)
    assert not list(score_env.glob('score_*'))
    monkeypatch.setattr(npf, 'git_dirty', lambda paths: ['scripts/nosidewalk_profile.py'])
    with pytest.raises(SystemExit, match='uncommitted'):
        _score(score_env, '--read-test', 'face')
    monkeypatch.setattr(npf, 'git_dirty', lambda paths: [])
    monkeypatch.setattr(npf, 'script_sha256', lambda: 'd' * 64)
    with pytest.raises(SystemExit, match='prereg'):
        _score(score_env, '--read-test', 'face')
    monkeypatch.setattr(npf, 'script_sha256', lambda: 'c' * 64)
    monkeypatch.setattr(npf, 'input_hashes', lambda args: {'stretches.csv': 'e' * 64,
                                                           'faces.csv': 'b' * 64})
    with pytest.raises(SystemExit, match='prereg'):
        _score(score_env, '--read-test', 'face')
    (score_env / 'prereg.json').unlink()
    with pytest.raises(SystemExit, match='prereg'):
        _score(score_env, '--read-test', 'face')
    assert not list(score_env.glob('score_*'))


def test_face_read_writes_no_stretch_output_and_reads_once(score_env):
    _score(score_env, '--read-test', 'face')
    out = sorted(p.name for p in score_env.iterdir() if p.name != 'prereg.json')
    assert out == ['score_face.json']
    res = json.loads((score_env / 'score_face.json').read_text(encoding='utf-8'))
    assert res['read'] == 'face'
    assert 'within_face' not in json.dumps(res) and 'stretch_auc' not in json.dumps(res)
    reg = res['face']['gsv']['registered']
    assert reg['selected'] == 'min2' and reg['n_streets'] == 2
    assert res['face']['mly']['registered']['selected'] == 'q75'
    with pytest.raises(SystemExit, match='once'):
        _score(score_env, '--read-test', 'face')
    _score(score_env, '--read-test', 'all')                 # the stretch-level read is separate
    assert (score_env / 'score_all.json').exists()
    with pytest.raises(SystemExit, match='once'):
        _score(score_env, '--read-test', 'all')


def test_confirm_runs_once(score_env, tmp_path):
    cdir = tmp_path / 'confirm'
    cdir.mkdir()
    _score(score_env, '--read-test', 'face', '--confirm', str(cdir))
    assert (cdir / 'score_confirm_face.json').exists()
    assert not (score_env / 'score_face.json').exists()     # the study's own read is untouched
    with pytest.raises(SystemExit, match='once'):
        _score(score_env, '--read-test', 'face', '--confirm', str(cdir))
