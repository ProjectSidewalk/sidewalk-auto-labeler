"""Stretch truth, pooling and read guards of scripts/nosidewalk_profile.py (issue #212).

Only what the profile study adds on top of scripts/nosidewalk_laurens.py: label feet on the
street, the stretch truth rules, one stretch per rendered view, per-view scoring, the
low-tail face statistics, the within-face rate and its permutation null, the candidate
selection rule and the guards on the test read. Everything runs on synthetic rows: no
committed band score is read here.
"""
import json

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
    assert by['mly_a_7_left']['station_rank'] == 1 and by['mly_b_7_left']['station_rank'] == 2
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
    for n in ('faces.csv', 'stretches.csv'):          # load_confirm_inputs is mocked; hashed only
        (cdir / n).write_text('x\n', encoding='utf-8')
    _score(score_env, '--read-test', 'face', '--confirm', str(cdir))
    assert (cdir / 'score_confirm_face.json').exists()
    assert not (score_env / 'score_face.json').exists()     # the study's own read is untouched
    with pytest.raises(SystemExit, match='once'):
        _score(score_env, '--read-test', 'face', '--confirm', str(cdir))


# --- added after review 1 of PR 216 (S1, S3, S4): pin the registered quantities -------------------

import gzip  # noqa: E402
import subprocess  # noqa: E402

import nosidewalk_laurens as nl  # noqa: E402


def test_reading():
    assert npf.reading([0.01, 0.3], 13) == 'beats the baseline'
    assert npf.reading([0.0, 0.3], 13) == 'undetermined at 13 streets'      # 0 is not above 0
    assert npf.reading([-0.3, -0.01], 13) == 'below the baseline'
    assert npf.reading([-0.1, 0.2], 13) == 'undetermined at 13 streets'
    assert npf.reading(None, 4) == 'undetermined at 4 streets'


def _scored_face(e, side, pattern, truth, tier, shares, split='test'):
    full = 'absent' if (truth == 'absent' and tier == 'full') else (
        'excluded' if truth == 'absent' else truth)
    return [{'stretch_uid': f'laurens:v{e}{side}{i}', 'view_id': f'v{e}{side}{i}',
             'face_uid': f'laurens:{e}:{side}', 'street_edge_id': e, 'pattern': pattern,
             'face_truth': truth, 'face_truth_full': full, 'face_tier': tier, 'split': split,
             's_m': 10.0 * (i + 1), 'observed': True, 'share': sh}
            for i, sh in enumerate(shares)]


def _registered_rows():
    """12 discordant streets: q75 right on half, min tied everywhere (all zeros), min2 right on
    all; plus 8 non-discordant streets so an all-streets bootstrap would differ."""
    rows = []
    for e in range(1, 13):
        hi = 0.9 if e <= 6 else 0.1
        rows += _scored_face(e, 'left', 'AP', 'absent', 'partial', [0.0, 0.05, hi, hi])
        rows += _scored_face(e, 'right', 'AP', 'present', '',
                             [0.0, 0.4 + e / 1000, 0.5 + e / 1000, 0.6 + e / 1000])
    rng = np.random.default_rng(1)
    for e in range(13, 21):
        t = 'absent' if e < 17 else 'present'
        for side in ('left', 'right'):
            rows += _scored_face(e, side, 'AA' if t == 'absent' else 'PP', t,
                                 'full' if t == 'absent' else '',
                                 list(np.round(rng.uniform(0, 0.6, 4), 3)))
    return rows


def test_registered_comparison_sign_statistic_and_ci_source():
    scored = _registered_rows()
    refit = {c: 0.05 for c in npf.CANDIDATES}
    blk = npf.face_block(scored, 'min2', refit, n_boot=200)
    reg = blk['registered']
    assert reg['n_streets'] == 12
    assert reg['q75_disc_auc'] == pytest.approx(0.5)
    assert reg['disc_auc']['min'] == pytest.approx(0.5)
    assert reg['disc_minus_q75']['min2'] == pytest.approx(0.5)        # selected minus q75, not q75 minus
    assert reg['reading'] == 'beats the baseline'                     # from min2's CI, not min's
    assert npf.reading(reg['disc_minus_q75_ci95']['min'], 12) != 'beats the baseline'
    # the CI is a street bootstrap over the discordant streets alone
    rows = [r for r in npf.face_rows(scored, npf.face_table(scored)) if r['pattern'] == 'AP']
    reps = nl.paired_bootstrap(rows, lambda smp: {'d': nl.metric_block(smp, 'truth', 'min2')['auc']
                                                  - nl.metric_block(smp, 'truth', 'q75')['auc']},
                               200)
    assert reg['disc_minus_q75_ci95']['min2'] == nz.ci(reps, 'd')
    assert npf.face_block(scored, 'q75', refit, n_boot=50)['registered']['reading'] == \
        'no change selected'
    few = [r for r in scored if r['street_edge_id'] in (1, 2, 7, 8)]
    reg4 = npf.face_block(few, 'min2', refit, n_boot=50)['registered']
    assert reg4['disc_minus_q75_ci95']['min2'] is None                # below 10 streets: no CI
    assert reg4['reading'] == 'undetermined at 4 streets'


def test_pooled_rate_weights_pairs_not_faces():
    g = {'f1': ([0.0, 0.1], [0.5]),                 # 2 pairs, rate 1
         'f2': ([0.4], [0.4, 0.2, 0.3])}            # 3 pairs: tie, loss, loss -> 1/6
    r = npf.within_face_rate(g)
    assert r['pooled'] == pytest.approx(2.5 / 5)
    assert r['mean_face'] == pytest.approx((1 + 0.5 / 3) / 2)


def test_p_value_is_upper_tail_with_add_one():
    g = {k: ([0.0], [1.0]) for k in 'abc'}           # observed 1.0; null hits 1.0 w.p. 1/8
    res = npf.within_face_null(g, n_perm=400, seed=7)
    null = res['null']
    assert res['observed'] == 1.0
    assert 0 < sum(x == 1.0 for x in null) < len(null)
    assert res['p_one_sided'] == pytest.approx((1 + sum(x >= 1.0 for x in null)) / 401)
    assert res['p_one_sided'] < 0.5


def test_within_face_ci_resamples_streets():
    g = {'a1': ([0.0], [1.0]), 'a2': ([0.0], [1.0]), 'a3': ([0.0], [1.0]), 'b1': ([1.0], [0.0])}
    street = {'a1': 'A', 'a2': 'A', 'a3': 'A', 'b1': 'B'}
    ci = npf.within_face_ci(g, street, n_boot=400, seed=3)
    assert ci[0] == 0.0 and ci[1] == 1.0          # both-B reps (p = 1/4) give 0; faces would not


def test_one_class_faces_are_dropped():
    rows = [dict(face_uid='h', face_truth='absent', klass='absent', truth='absent', share=0.1,
                 observed=True)]
    assert npf.groups_from_rows(rows, npf.TIERS['all']) == {}


def test_run2_follows_station_order():
    pts = [(10.0, 0.0), (30.0, 0.0), (20.0, 0.9), (40.0, 0.9)]   # stations 10, 20, 30, 40
    assert npf.face_stats(pts)['run2'] == pytest.approx(0.9)     # 0, .9, 0, .9 -> no low pair


def test_rule_order_and_radii_edges():
    st = npf.stretch_truth
    own = [_foot(50, 1)]
    assert st('absent', 75.0, [_foot(50, 1, [npf.TAG_NS])], [], [90.0]) == ('excluded', 'sideless')
    assert st('absent', 65.0, own, [], [65.0]) == ('excluded', 'edge')     # edge before sideless
    assert st('absent', 52.0, own, [62.0], []) == ('excluded', 'label_conflict')  # anchor at 10 m
    assert st('absent', 75.0, own, [], [95.0]) == ('excluded', 'sideless')        # sideless at 20 m
    assert st('absent', 75.0, own, [], [95.01]) == ('present', 'loose')
    assert st('absent', 75.0, own, [], [115.0]) == ('present', 'loose')
    assert st('absent', 75.0, [_foot(50, 1), _foot(10, 2, [npf.TAG_NS])], [], []) == \
        ('excluded', 'tag')                                                       # any own label
    tc = npf.truth_columns
    assert tc('absent', 60.0, own, [], [])['truth_dist'] == 'absent'
    assert tc('absent', 70.0, own, [], [])['truth_dist'] == 'excluded'
    assert tc('absent', 70.01, own, [], [])['truth_dist'] == 'present'
    assert tc('absent', 75.0, [_foot(50, 1, [npf.TAG_NS])], [80.0], [])['truth_tag_absent'] == \
        'excluded'                                                                # tag_conflict stays
    assert tc('absent', 65.0, own, [], [])['truth_edge_anchor_present'] == 'excluded'
    assert tc('absent', 57.5, own, [], [])['truth_r7_15'] == 'absent'
    assert tc('absent', 57.6, own, [], [])['truth_r7_15'] == 'excluded'
    assert tc('absent', 80.0, own, [], [])['truth_r15_30'] == 'excluded'
    assert tc('absent', 80.01, own, [], [])['truth_r15_30'] == 'present'


def test_split_filters(score_env):
    rows = [{'split': 'dev', 'v': 1}, {'split': 'test', 'v': 2}]
    assert npf.dev_rows(rows) == [rows[0]]
    with pytest.raises(ValueError):
        npf.laurens_dev([{'split': 'test', 'stretch_uid': 'laurens:x', 'source': 'mly'}], {},
                        ID2LABEL)
    prereg = json.loads((score_env / 'prereg.json').read_text(encoding='utf-8'))
    b = _synthetic_bundle()
    base = npf.run_read(b, prereg, ['face'])
    extra = [dict(r, split='dev', stretch_uid=r['stretch_uid'] + 'd', view_id=r['view_id'] + 'd',
                  face_uid=r['face_uid'].replace('laurens:', 'laurens:9'),
                  street_edge_id='9' + str(r['street_edge_id'])) for r in b['stretches']]
    for r in extra:
        b['bands'][r['view_id']] = _band(r['view_id'], 0.99)
    b['stretches'] = b['stretches'] + extra
    assert npf.run_read(b, prereg, ['face']) == base               # dev rows never enter a read


def test_load_band_subset_parses_only_wanted(tmp_path):
    p = tmp_path / 'b.jsonl.gz'
    with gzip.open(p, 'wt', encoding='utf-8') as f:
        f.write(json.dumps({'view_id': 'keep', 'all': [1]}) + '\n')
        f.write('{"view_id": "test_view", "all": [NOT JSON\n')
    assert npf.load_band_subset(p, {'keep'}) == {'keep': {'view_id': 'keep', 'all': [1]}}
    with gzip.open(p, 'wt', encoding='utf-8') as f:
        f.write('{"other": 1}\n')
    with pytest.raises(ValueError):
        npf.load_band_subset(p, {'keep'})


def test_score_guards_every_pinned_path(score_env, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(npf, 'git_dirty', lambda paths: seen.extend(paths) or [])
    _score(score_env, '--read-test', 'face')
    assert {npf.SCRIPT_PATH, score_env / 'prereg.json', score_env / 'stretches.csv'} <= set(seen)
    cdir = tmp_path / 'c'
    cdir.mkdir()
    for n in ('faces.csv', 'stretches.csv'):
        (cdir / n).write_text('x\n', encoding='utf-8')
    seen.clear()
    _score(score_env, '--read-test', 'face', '--confirm', str(cdir))
    assert {cdir / 'faces.csv', cdir / 'stretches.csv'} <= set(seen)


def test_check_prereg_compares_both_ways(score_env, monkeypatch):
    p = score_env / 'prereg.json'
    base = {'stretches.csv': 'a' * 64, 'faces.csv': 'b' * 64}
    monkeypatch.setattr(npf, 'input_hashes', lambda args: dict(base, extra='f' * 64))
    with pytest.raises(SystemExit, match='inputs differ'):
        npf.check_prereg(p, None)
    monkeypatch.setattr(npf, 'input_hashes', lambda args: {'faces.csv': 'b' * 64})
    with pytest.raises(SystemExit, match='inputs differ'):
        npf.check_prereg(p, None)


def test_all_after_face_leaves_the_face_read_untouched(score_env, monkeypatch):
    seen, real = [], npf.run_read
    monkeypatch.setattr(npf, 'run_read', lambda b, pr, parts, confirm=False:
                        seen.append(list(parts)) or real(b, pr, parts, confirm))
    _score(score_env, '--read-test', 'face')
    before = (score_env / 'score_face.json').read_bytes()
    _score(score_env, '--read-test', 'all')
    assert seen == [['face'], ['stretch']]              # face is not re-read (review 2, F4)
    assert (score_env / 'score_face.json').read_bytes() == before


def test_restamp_needs_an_amendment_only_when_prereg_changes(tmp_path, capsys):
    day = '2026-12-10'
    assert npf.amendments_for(tmp_path, {'a': 1}, None, day) == []       # first stamp
    (tmp_path / 'prereg.json').write_text(json.dumps({'a': 1, 'amendments': [{'n': 1}]}),
                                          encoding='utf-8')
    (tmp_path / 'score_face.json').write_text('{}', encoding='utf-8')
    assert npf.amendments_for(tmp_path, {'a': 1}, None, day) == [{'n': 1}]   # unchanged: fine
    assert npf.amendments_for(tmp_path, {'a': 1}, 'x', day) == [{'n': 1}]    # nothing to record
    assert 'not recorded' in capsys.readouterr().out
    (tmp_path / 'score_face.json').unlink()
    with pytest.raises(SystemExit, match='--amend'):                     # a change, before a read
        npf.amendments_for(tmp_path, {'a': 2}, None, day)
    (tmp_path / 'score_all.json').write_text('{}', encoding='utf-8')
    with pytest.raises(SystemExit, match='score_all.json'):
        npf.amendments_for(tmp_path, {'a': 2}, None, day)
    out = npf.amendments_for(tmp_path, {'a': 2}, 'add face_reread', day)
    assert out == [{'n': 1}, {'n': 2, 'date_utc': day, 'reason': 'add face_reread',
                              'after_reads': ['score_all.json']}]


def test_dev_command_wires_the_amendment_guard(tmp_path, monkeypatch):
    dev = {'selection': {}, 'check_q75_equals_208_face_score': {}}
    monkeypatch.setattr(npf, 'compute_dev', lambda args: (dict(dev), [{'a': 1}], [{'b': 2}],
                                                         {'x': 2}))
    monkeypatch.setattr(npf.nl, 'check_pin', lambda: None)
    (tmp_path / 'prereg.json').write_text(json.dumps({'x': 1, 'amendments': []}),
                                          encoding='utf-8')
    with pytest.raises(SystemExit, match='--amend'):
        npf.main(['dev', '--data', str(tmp_path)])
    assert json.loads((tmp_path / 'prereg.json').read_text(encoding='utf-8'))['x'] == 1
    assert not (tmp_path / 'dev.json').exists()                          # nothing written
    npf.main(['dev', '--data', str(tmp_path), '--amend', 'why'])
    pr = json.loads((tmp_path / 'prereg.json').read_text(encoding='utf-8'))
    assert pr['x'] == 2 and pr['amendments'][0]['reason'] == 'why'
    npf.main(['dev', '--data', str(tmp_path)])                           # unchanged now
    assert len(json.loads((tmp_path / 'prereg.json').read_text(encoding='utf-8'))
               ['amendments']) == 1


def test_json_sha256_matches_the_written_file(tmp_path):
    obj = {'b': [1, 2.5], 'a': 'x'}
    nz.write_json(tmp_path / 'o.json', obj)
    assert npf.json_sha256(obj) == npf.sha256_input(tmp_path / 'o.json')


def _git(repo, *a):
    subprocess.run(['git', '-c', 'user.email=t@example.invalid', '-c', 'user.name=t', *a],
                   cwd=repo, check=True, capture_output=True)


def test_git_dirty_real_repo_flags_ignored_untracked_and_modified(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git(repo, 'init', '-q')
    (repo / '.gitignore').write_text('runs/\n', encoding='utf-8')
    (repo / 'clean.csv').write_text('a\n', encoding='utf-8')
    (repo / 'mod.csv').write_text('a\n', encoding='utf-8')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-q', '-m', 'x')
    (repo / 'mod.csv').write_text('b\n', encoding='utf-8')
    (repo / 'new.csv').write_text('a\n', encoding='utf-8')
    (repo / 'runs').mkdir()
    (repo / 'runs' / 'prereg.json').write_text('{}', encoding='utf-8')
    assert npf.git_dirty([repo / 'clean.csv'], cwd=repo) == []
    for name in ('mod.csv', 'new.csv', 'runs/prereg.json'):
        assert npf.git_dirty([repo / name], cwd=repo), name
    assert npf.git_dirty([repo / 'clean.csv'], cwd=tmp_path)       # not a repo: dirty
    two = npf.git_dirty([repo / 'clean.csv', repo / 'mod.csv', repo / 'new.csv'], cwd=repo)
    assert any('mod.csv' in d for d in two) and any('new.csv' in d for d in two)
    assert not any('clean.csv' in d for d in two)
    # hidden modifications: assume-unchanged and skip-worktree read clean to `git status`
    _git(repo, 'update-index', '--assume-unchanged', 'mod.csv')
    assert npf.git_dirty([repo / 'mod.csv'], cwd=repo)
    # a relative path is resolved against the process cwd, not the repo (review 2, F1)
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'clean.csv').write_text('changed\n', encoding='utf-8')
    import os
    old = os.getcwd()
    try:
        os.chdir(other)
        found = npf.git_dirty(['clean.csv'], cwd=repo)
        assert found and str(other) in found[0]                     # the file the loaders read
    finally:
        os.chdir(old)


def test_face_rows_drop_unknown_faces():
    scored = (_scored_face(1, 'left', 'AP', 'absent', 'partial', [0.0, 0.1])
              + _scored_face(1, 'right', 'AP', 'unknown', '', [0.5, 0.6]))
    rows = npf.face_rows(scored, npf.face_table(scored))
    assert [r['face_uid'] for r in rows] == ['laurens:1:left']


def test_q75_is_eligible_without_a_seattle_number():
    sel, elig = npf.select_candidate({'q75': 0.8, 'min': 0.7}, {})
    assert sel == 'q75' and elig == ['q75']


def test_face_point_full_tier_and_both_taus():
    scored = []
    for e, (truth, tier, sh) in enumerate([('absent', 'partial', [0.04, 0.04]),
                                           ('absent', 'full', [0.2, 0.2]),
                                           ('present', '', [0.1, 0.1]),
                                           ('present', '', [0.5, 0.5])], 1):
        scored += _scored_face(e, 'left', 'AP', truth, tier, sh)
    rows = npf.face_rows(scored, npf.face_table(scored))
    pt = npf.face_point(rows, {c: 0.3 for c in npf.CANDIDATES})
    assert pt['auc|q75'] == pytest.approx(0.75)
    assert pt['full_auc|q75'] == pytest.approx(0.5)        # partial face excluded from full tier
    assert pt['recall@refit|q75'] == pytest.approx(1.0)    # both absent faces under 0.3
    assert pt['recall@seattle|q75'] != pt['recall@refit|q75']   # SEATTLE_TAU, not the refit


def test_run_read_takes_selection_tau_and_reps_per_source(monkeypatch):
    seen = {}
    monkeypatch.setattr(npf, 'face_block', lambda scored, sel, tau, n_boot:
                        seen.setdefault(scored[0]['source'], (sel, tau, n_boot)) and {})
    prereg = {'selected': {'gsv': 'min2', 'mly': 'q75'},
              'refit_tau': {'gsv': {'q75': 0.1}, 'mly': {'q75': 0.2}}, 'n_boot': 37, 'n_perm': 5}
    npf.run_read(_synthetic_bundle(), prereg, ['face'])
    assert seen == {'gsv': ('min2', {'q75': 0.1}, 37), 'mly': ('q75', {'q75': 0.2}, 37)}


def test_score_passes_confirm_and_keeps_the_seattle_block(score_env, monkeypatch, tmp_path):
    calls = []

    def fake(bundle, prereg, parts, confirm=False):
        calls.append(confirm)
        return {'face': {}, 'seattle_test_descriptive': {'x': 1}}
    monkeypatch.setattr(npf, 'run_read', fake)
    _score(score_env, '--read-test', 'face')
    face = json.loads((score_env / 'score_face.json').read_text(encoding='utf-8'))
    assert face['seattle_test_descriptive'] == {'x': 1} and 'git_head' in face
    cdir = tmp_path / 'c2'
    cdir.mkdir()
    for n in ('faces.csv', 'stretches.csv'):
        (cdir / n).write_text('x\n', encoding='utf-8')
    _score(score_env, '--read-test', 'face', '--confirm', str(cdir))
    assert calls == [False, True]
    stamp = json.loads((cdir / 'score_confirm_face.json').read_text(encoding='utf-8'))
    assert len(stamp['confirm_inputs_sha256']) == 2


def test_git_dirty_reports_a_git_status_failure(monkeypatch, tmp_path):
    real = subprocess.run

    def fake(cmd, **kw):
        if cmd[:2] == ['git', 'status']:
            return subprocess.CompletedProcess(cmd, 128, '', 'boom')
        return real(cmd, **kw)
    monkeypatch.setattr(npf.subprocess, 'run', fake)
    out = npf.git_dirty([npf.SCRIPT_PATH, tmp_path / 'untracked.csv'])
    assert any('git status failed' in d for d in out)
    assert any('untracked.csv' in d for d in out)                   # earlier findings kept


# --- added after review 2 of PR 216 -------------------------------------------------------------

def test_discordant_ci_from_ten_streets():
    scored = [r for r in _registered_rows() if r['street_edge_id'] <= 10]
    reg = npf.face_block(scored, 'min2', {c: 0.05 for c in npf.CANDIDATES}, n_boot=50)['registered']
    assert reg['n_streets'] == 10 and reg['disc_minus_q75_ci95']['min2'] is not None


def test_score_resolves_a_relative_data_dir_once(score_env, monkeypatch):
    seen = []
    monkeypatch.setattr(npf, 'git_dirty', lambda paths: seen.extend(paths) or [])
    monkeypatch.chdir(score_env.parent)
    _score(npf.Path(score_env.name), '--read-test', 'face')
    assert score_env / 'prereg.json' in seen and all(p.is_absolute() for p in seen)


def _face_scores(tmp_path):
    rows = []
    for e, (a, p, split) in enumerate([(0.1, 0.5, 'test'), (0.6, 0.2, 'test'), (0.3, 0.3, 'test'),
                                       ('', 0.4, 'test'), (0.0, 0.9, 'dev'), (0.1, 0.8, 'test')], 1):
        for side, truth, s, tier in (('left', 'absent', a, 'partial'), ('right', 'present', p, '')):
            rows.append({'face_uid': f'laurens:{e}:{side}', 'street_edge_id': e, 'pattern': 'AP',
                         'split': split, 'tier': tier, 'truth': truth,
                         'truth_full': 'excluded' if truth == 'absent' else truth,
                         'score_mly': s, 'score_gsv': s})
    rows.append({'face_uid': 'laurens:9:left', 'street_edge_id': 9, 'pattern': 'AA', 'split': 'test',
                 'tier': 'full', 'truth': 'absent', 'truth_full': 'absent', 'score_mly': 0.05,
                 'score_gsv': 0.05})
    nz.write_csv(tmp_path / 'face_scores.csv', rows)
    return tmp_path


def test_baseline_208_reads_published_test_scores(tmp_path):
    b = npf.baseline_208(_face_scores(tmp_path), n_boot=20)['gsv']
    assert b['test_disc_streets'] == 5 and b['test_disc_streets_both_scored'] == 4
    assert b['test_disc_streets_absent_side_lower'] == 2.5          # win, loss, tie, win; dev ignored
    assert b['test_disc_q75_auc'] == pytest.approx(14.5 / 20)        # every scored disc face
    assert b['test_q75_full_tier_auc'] == pytest.approx(1.0)
    assert b['test_disc_q75_auc_ci95'] is None                     # under 10 streets, as #208
    assert npf.baseline_208(_face_scores(tmp_path), n_boot=20)['mly'] == b


def test_check_208_q75_compares_unrounded(tmp_path):
    d = _face_scores(tmp_path)
    out = npf.check_208_q75({('gsv', 'laurens:1:left'): 0.1000004,
                             ('mly', 'laurens:2:right'): 0.2}, d)
    assert out['n'] == 2 and out['max_abs_diff'] == pytest.approx(4e-7)


def test_figure_csv_keeps_every_column():
    import nosidewalk_profile_figures as figs
    assert figs.csv_fields([{'a': 1}, {'a': 2, 'b': 3}, {'c': 4, 'a': 5}]) == ['a', 'b', 'c']


def test_git_head_in_a_repo_and_outside(tmp_path):
    repo = tmp_path / 'r'
    repo.mkdir()
    _git(repo, 'init', '-q')
    (repo / 'a').write_text('a\n', encoding='utf-8')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-q', '-m', 'x')
    head = npf.git_head(repo)
    assert head and len(head) == 40
    assert npf.git_head(tmp_path) is None


def test_each_read_marker_is_named_in_an_amendment(tmp_path):
    (tmp_path / 'prereg.json').write_text(json.dumps({'a': 1}), encoding='utf-8')
    for m in npf.READ_MARKERS:
        (tmp_path / m).write_text('{}', encoding='utf-8')
    out = npf.amendments_for(tmp_path, {'a': 2}, 'why', '2026-12-10')
    assert out[-1]['after_reads'] == ['score_face.json', 'score_all.json']


def test_baseline_ci_resamples_discordant_streets_only(tmp_path):
    rows = []
    for e in range(1, 13):
        a, p = (0.1, 0.5) if e % 3 else (0.6, 0.2)
        for side, truth, s, tier in (('left', 'absent', a, 'partial'), ('right', 'present', p, '')):
            rows.append({'face_uid': f'laurens:{e}:{side}', 'street_edge_id': e, 'pattern': 'AP',
                         'split': 'test', 'tier': tier, 'truth': truth, 'truth_full': 'excluded'
                         if truth == 'absent' else truth, 'score_mly': s, 'score_gsv': s})
    for e in range(20, 26):
        for side in ('left', 'right'):
            rows.append({'face_uid': f'laurens:{e}:{side}', 'street_edge_id': e, 'pattern': 'AA',
                         'split': 'test', 'tier': 'full', 'truth': 'absent',
                         'truth_full': 'absent', 'score_mly': 0.0, 'score_gsv': 0.0})
    nz.write_csv(tmp_path / 'face_scores.csv', rows)
    b = npf.baseline_208(tmp_path, n_boot=100)['gsv']
    disc = [dict(r, street_edge_id=r['street_edge_id'], stratum='D') for r in rows if r['pattern'] == 'AP']
    reps = nl.paired_bootstrap(disc, lambda smp: {'auc': nl.metric_block(smp, 'truth', 'score_gsv')
                                                  .get('auc')}, 100)
    assert b['test_disc_q75_auc_ci95'] == nz.ci(reps, 'auc')


def test_check_208_q75_reads_each_source_column(tmp_path):
    nz.write_csv(tmp_path / 'face_scores.csv',
                 [{'face_uid': 'laurens:1:left', 'score_mly': 0.9, 'score_gsv': 0.1}])
    out = npf.check_208_q75({('gsv', 'laurens:1:left'): 0.1}, tmp_path)
    assert out['max_abs_diff'] == pytest.approx(0.0)
