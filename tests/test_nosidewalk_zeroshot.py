"""Pure logic of scripts/nosidewalk_zeroshot.py: view geometry and side assignment, pano
selection, band geometry, per-view scoring, pooling, metrics and the decision rule."""
import math
from collections import Counter

import numpy as np
import pytest

import nosidewalk_zeroshot as nz

NORTH = [(-122.30, 47.60), (-122.30, 47.601)]      # digitized due north, ~111 m


def test_project_side_sign_and_tangent():
    g = nz.EdgeGeom(NORTH)
    s, cross, tangent = g.project(47.6005, -122.30005)     # west of a northbound edge
    assert cross > 0                                        # left = positive (#5222 convention)
    assert tangent == pytest.approx(0.0, abs=0.01)
    assert s == pytest.approx(g.length / 2, abs=1.0)
    _, cross_e, _ = g.project(47.6005, -122.29995)
    assert cross_e < 0


def test_project_reversed_edge_flips_side():
    g = nz.EdgeGeom(list(reversed(NORTH)))
    _, cross, tangent = g.project(47.6005, -122.30005)     # same point, edge now southbound
    assert cross < 0 and tangent == pytest.approx(180.0, abs=0.01)


def test_face_bearing_and_view_heading():
    assert nz.face_bearing(0.0, 'left') == pytest.approx(270.0)
    assert nz.face_bearing(0.0, 'right') == pytest.approx(90.0)
    assert nz.face_bearing(350.0, 'right') == pytest.approx(80.0)
    # pano facing east: the left face of a northbound edge (west) is behind-left = 180
    assert nz.view_heading(270.0, 90.0) == pytest.approx(180.0)
    assert nz.view_heading(90.0, 90.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        nz.face_bearing(0.0, 'middle')


def test_tangent_follows_a_bend():
    # east for ~78 m, then north
    g = nz.EdgeGeom([(-122.300, 47.600), (-122.299, 47.600), (-122.299, 47.601)])
    assert g.tangent_at(10) == pytest.approx(90.0, abs=0.5)
    assert g.tangent_at(g.length - 10) == pytest.approx(0.0, abs=0.5)


def test_select_panos_rules():
    c = [dict(pano_id='old', s_m=30, cross_m=2, date='2018-06'),
         dict(pano_id='new', s_m=33, cross_m=2, date='2025-06'),     # too close to 'old'? newer wins
         dict(pano_id='end', s_m=8, cross_m=1, date='2026-01'),      # inside the end buffer
         dict(pano_id='far', s_m=50, cross_m=14, date='2026-01'),    # too far off the centerline
         dict(pano_id='mid', s_m=45, cross_m=-3, date='2020-01'),
         dict(pano_id='mid2', s_m=60, cross_m=0, date='2019-01')]
    got = [x['pano_id'] for x in nz.select_panos(c, 100)]
    assert got == ['new', 'mid', 'mid2', 'old'][:len(got)]
    assert 'end' not in got and 'far' not in got
    assert all(abs(a['s_m'] - b['s_m']) >= nz.MIN_PANO_SPACING_M
               for i, a in enumerate(nz.select_panos(c, 100))
               for b in nz.select_panos(c, 100)[i + 1:])
    many = [dict(pano_id=f'p{i}', s_m=15 + 9 * i, cross_m=0, date='2024-01') for i in range(9)]
    assert len(nz.select_panos(many, 200)) == nz.MAX_PANOS_PER_STREET


def test_band_pixels_geometry():
    bp = nz.band_pixels()
    assert len(bp['row']) > 1000
    assert bp['row'].min() >= 0 and bp['row'].max() < nz.VIEW_SIZE
    assert bp['col'].min() >= 0 and bp['col'].max() < nz.VIEW_SIZE
    # nearer ground is lower in the image
    near = bp['d'] < 5
    far = bp['d'] > 12
    assert bp['row'][near].mean() > bp['row'][far].mean()
    # straight ahead projects to the centre column, symmetric left/right
    ahead = np.abs(bp['a']) < 1e-9
    assert np.all(np.abs(bp['col'][ahead] - nz.VIEW_SIZE / 2) <= 1)
    assert np.isclose(bp['a'].mean(), 0.0, atol=1e-6)
    # a ground point straight ahead at d metres sits at depression atan(h/d)
    f = (nz.VIEW_SIZE / 2) / math.tan(math.radians(nz.VIEW_FOV_DEG / 2))
    d = 6.0
    dep = math.degrees(math.atan(nz.CAMERA_HEIGHT_M / d))
    want_row = nz.VIEW_SIZE / 2 + f * math.tan(math.radians(dep + nz.VIEW_PITCH_DEG))
    i = np.where(ahead & np.isclose(bp['d'], d))[0][0]
    assert abs(bp['row'][i] - want_row) <= 1


ID2LABEL = {0: 'Road', 1: 'Sidewalk', 2: 'Curb', 3: 'Car', 4: 'Pedestrian Area',
            5: 'Curb Cut', 6: 'Terrain', 7: 'Person'}
for _i, _n in enumerate(nz.OCCLUDER_CLASSES):
    if _n not in ID2LABEL.values():
        ID2LABEL[100 + _i] = _n


def hist(**counts):
    inv = {v: k for k, v in ID2LABEL.items()}
    h = np.zeros(max(ID2LABEL) + 1, dtype=int)
    for name, n in counts.items():
        h[inv[name.replace('_', ' ')]] = n
    return h.tolist()


def test_view_score_occluders_are_unobserved():
    s = nz.view_score(hist(Road=20, Sidewalk=20, Car=60), ID2LABEL)
    assert not s['observed']                       # only 40% unoccluded
    assert s['walk_share'] == pytest.approx(0.5)   # share of the observed part
    s = nz.view_score(hist(Road=40, Sidewalk=10, Curb_Cut=5, Pedestrian_Area=5, Curb=10,
                           Person=30), ID2LABEL)
    assert s['observed'] and s['occluded_frac'] == pytest.approx(0.3)
    assert s['walk_share'] == pytest.approx(20 / 70)
    assert s['sidewalk_share'] == pytest.approx(10 / 70)
    assert s['curb_share'] == pytest.approx(10 / 70)
    empty = nz.view_score(hist(), ID2LABEL)
    assert not empty['observed'] and empty['walk_share'] is None


def test_view_score_refuses_unknown_vocabulary():
    with pytest.raises(ValueError):
        nz.view_score([1, 2], {0: 'Road', 1: 'Sidewalk'})


def test_pool():
    assert nz.pool([0.0, 0.0, 0.6, 0.1]) == pytest.approx(0.225)
    assert nz.pool([0.2, 0.4], 'max') == 0.4
    assert nz.pool([0.2, 0.4, 0.9], 'median') == 0.4
    assert nz.pool([0.5]) is None                  # < 2 observed -> unobserved
    assert nz.pool([None, 0.3]) is None
    with pytest.raises(ValueError):
        nz.pool([0.1, 0.2], 'mode')


def test_weighted_auc():
    assert nz.weighted_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 1.0
    assert nz.weighted_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 0.0
    assert nz.weighted_auc([0.5, 0.5], [1, 0]) == 0.5
    # weights: the misordered absent face dominates
    a = nz.weighted_auc([0.1, 0.95, 0.9], [1, 1, 0], [1, 9, 1])
    assert a == pytest.approx(0.1)
    assert nz.weighted_auc([0.1], [1]) is None


def test_threshold_and_precision_recall():
    s = [0.0, 0.1, 0.2, 0.3, 0.5, 0.6]
    y = [1, 1, 1, 0, 1, 0]
    tau = nz.threshold_for_recall(s, y, target=0.67)
    assert tau == 0.2                               # 3 of 4 absent at <= 0.2
    p, r = nz.precision_recall([x <= tau for x in s], y)
    assert (p, r) == (1.0, 0.75)
    # weights change precision: a heavy present face under tau
    p, r = nz.precision_recall([True, True, False], [1, 0, 1], [1, 3, 1])
    assert p == pytest.approx(0.25) and r == pytest.approx(0.5)


def test_decide_clauses():
    v, c = nz.decide(0.85, 0.85, 0.20, True, 0.9)
    assert v == 'CONTINUE' and all(val for k, val in c.items() if k.startswith('continue'))
    assert nz.decide(0.85, 0.85, 0.60, True, 0.9)[0] == 'INCONCLUSIVE'   # swap didn't collapse
    assert nz.decide(0.85, 0.85, 0.20, False, 0.9)[0] == 'INCONCLUSIVE'  # prior not beaten
    assert nz.decide(0.85, 0.69, 0.31, True, 0.9)[0] == 'STOP'           # disc AUC < 0.70
    assert nz.decide(0.69, 0.85, 0.20, True, 0.9)[0] == 'STOP'           # precision < 0.70
    assert nz.decide(0.85, 0.85, 0.20, True, 0.49)[0] == 'STOP'          # coverage < 50%
    v, c = nz.decide(0.85, 0.74, 0.71, True, 0.9)
    assert v == 'STOP' and c['stop:disc_auc_within_0.05_of_swap_null']


def _face(e, side, truth, way='residential', length=100):
    return {'street_edge_id': str(e), 'ps_side': side, 'truth2': truth, 'truth3': truth,
            'way_type': way, 'len_m': str(length), 'in_scope': 't'}


def test_draw_sample_strata_weights_and_split():
    faces = []
    for e in range(1, 41):          # discordant streets
        faces += [_face(e, 'left', 'none'), _face(e, 'right', 'present')]
    for e in range(100, 160):       # concordant absent
        faces += [_face(e, 'left', 'none'), _face(e, 'right', 'none')]
    for e in range(200, 400):       # concordant present
        faces += [_face(e, 'left', 'present'), _face(e, 'right', 'present')]
    faces.append(_face(500, 'left', 'none'))     # other face ineligible: not discordant
    smp, pop, n = nz.draw_sample(faces, seed=1, n_d=10, n_a=20, n_p=30, dev_fraction=0.2)
    assert pop == {'D': 80, 'A': 121, 'P': 400} and n == {'D': 20, 'A': 20, 'P': 30}
    d = [r for r in smp if r['stratum'] == 'D']
    assert len({r['street_edge_id'] for r in d}) == 10                   # both faces per street
    assert all(r['weight'] == pytest.approx(pop[r['stratum']] / n[r['stratum']]) for r in smp)
    split = {}
    for r in smp:                                                        # split is per street
        assert split.setdefault(r['street_edge_id'], r['split']) == r['split']
    assert smp == nz.draw_sample(faces, seed=1, n_d=10, n_a=20, n_p=30, dev_fraction=0.2)[0]
    assert all(r['face_uid'].startswith('seattle:') for r in smp)
    assert len({r['face_uid'] for r in smp}) == len(smp)


def test_eligibility_filters():
    streets = {1: {'status': 'open'}, 2: {'status': 'closed'}, 3: {'status': 'open'},
               4: {'status': 'open'}}
    rows = [_face(1, 'left', 'none'), _face(2, 'left', 'none'),
            _face(3, 'left', 'none', way='trunk'), _face(4, 'left', 'none', length=30),
            dict(_face(1, 'right', 'none'), in_scope='f')]
    got = nz.eligible_faces(rows, streets)
    assert [(r['street_edge_id'], r['ps_side']) for r in got] == [('1', 'left')]


def test_other_face_and_osm_side():
    assert nz.other_face('seattle:12:left') == 'seattle:12:right'
    assert nz.osm_side_value({'sidewalk': 'right'}, 'right') == 'present'
    assert nz.osm_side_value({'sidewalk': 'right'}, 'left') == 'absent'
    assert nz.osm_side_value({'sidewalk': 'no'}, 'left') == 'absent'
    assert nz.osm_side_value({'sidewalk:left': 'separate'}, 'left') == 'present'
    assert nz.osm_side_value({'sidewalk:both': 'no'}, 'right') == 'absent'
    assert nz.osm_side_value({'highway': 'residential'}, 'left') is None


def test_bootstrap_resamples_within_strata():
    rows = [{'stratum': 'D', 'street_edge_id': 1, 'v': 1},
            {'stratum': 'D', 'street_edge_id': 1, 'v': 2},
            {'stratum': 'A', 'street_edge_id': 2, 'v': 3}]
    reps = nz.bootstrap(rows, lambda rr: {'n': len(rr),
                                          'strata': sorted({r['stratum'] for r in rr})}, n_boot=20)
    assert all(r['n'] == 3 and r['strata'] == ['A', 'D'] for r in reps)


# --- review 1 of #201: tests that pin what the names above did not --------------------------

def test_view_heading_direction():
    # face due east, pano facing north: the view is 90 deg clockwise of the centre column
    assert nz.view_heading(90.0, 0.0) == pytest.approx(90.0)
    assert nz.view_heading(0.0, 90.0) == pytest.approx(270.0)


def test_preregistered_constants():
    """Section 1 of docs/overnight/nosidewalk_zeroshot.md fixed these before any score; a change
    here is a change to the pre-registration, not a tweak."""
    assert (nz.MAX_CROSS_TRACK_M, nz.END_BUFFER_M, nz.MIN_PANO_SPACING_M,
            nz.TANGENT_HALF_CHORD_M, nz.MAX_PANOS_PER_STREET) == (10.0, 12.0, 8.0, 10.0, 5)
    assert (nz.VIEW_SIZE, nz.VIEW_FOV_DEG, nz.VIEW_PITCH_DEG, nz.CAMERA_HEIGHT_M) == \
        (1024, 90.0, -30.0, 2.5)
    assert (nz.BAND_LATERAL_M, nz.BAND_ALONG_M, nz.BAND_STEP_M, nz.BAND_NEAR_FAR_SPLIT_M) == \
        ((3.0, 15.0), 15.0, 0.25, 8.0)
    assert (nz.OBSERVED_MIN_FRAC, nz.MIN_OBSERVED_PANOS, nz.POOL_PRIMARY, nz.TARGET_RECALL) == \
        (0.5, 2, 'q75', 0.67)
    assert nz.WALKWAY_CLASSES == ('Sidewalk', 'Pedestrian Area', 'Curb Cut')
    assert set(nz.OCCLUDER_CLASSES) == {
        'Car', 'Truck', 'Bus', 'Other Vehicle', 'Trailer', 'Caravan', 'Motorcycle', 'Bicycle',
        'On Rails', 'Wheeled Slow', 'Boat', 'Person', 'Bicyclist', 'Motorcyclist',
        'Other Rider', 'Car Mount', 'Ego Vehicle', 'Bird', 'Ground Animal'}


def test_project_clamps_to_the_edge_ends():
    g = nz.EdgeGeom(NORTH)
    s, cross, _ = g.project(47.6012, -122.30)          # ~22 m past the north end, on the line
    assert s == pytest.approx(g.length)
    assert abs(cross) > 20                             # distance to the end point, not to the line


def test_select_panos_boundaries():
    c = [dict(pano_id='upper', s_m=92, cross_m=0, date='2026-01'),   # inside the upper end buffer
         dict(pano_id='west', s_m=50, cross_m=-11, date='2026-01'),  # |cross| > 10 on the right
         dict(pano_id='a', s_m=40, cross_m=0, date='2025-01'),
         dict(pano_id='b', s_m=48, cross_m=0, date='2024-01'),       # exactly 8 m from a: kept
         dict(pano_id='c', s_m=55.9, cross_m=0, date='2023-01')]     # 7.9 m from b: dropped
    assert [x['pano_id'] for x in nz.select_panos(c, 100)] == ['a', 'b']


def test_view_score_boundaries_and_every_occluder():
    s = nz.view_score(hist(Sidewalk=50, Car=50), ID2LABEL)
    assert s['observed']                               # exactly 50% unoccluded counts
    s = nz.view_score(hist(Road=40, Sidewalk=10, Curb=10), ID2LABEL)
    assert s['walkcurb_share'] == pytest.approx(20 / 60)
    for name in nz.OCCLUDER_CLASSES:                   # every listed occluder is unobserved
        s = nz.view_score(hist(**{name.replace(' ', '_'): 60, 'Sidewalk': 40}), ID2LABEL)
        assert not s['observed'], name


def test_pool_mean():
    assert nz.pool([0.1, 0.2, 0.6], 'mean') == pytest.approx(0.3)


def test_weighted_auc_weights_the_present_side():
    # one absent face at 0.5; a heavy present face below it, a light one above
    assert nz.weighted_auc([0.5, 0.1, 0.9], [1, 0, 0], [1, 9, 1]) == pytest.approx(0.1)


def test_threshold_for_recall_uses_weights():
    s = [0.1, 0.2, 0.3, 0.4]
    y = [1, 1, 1, 1]
    assert nz.threshold_for_recall(s, y, [10, 1, 1, 1]) == 0.1      # 10/13 >= 0.67
    assert nz.threshold_for_recall(s, y) == 0.3                      # 3/4 unweighted


def test_decide_boundaries():
    assert nz.decide(0.80, 0.85, 0.20, True, 0.9)[0] == 'CONTINUE'      # >= 0.80 passes
    assert nz.decide(0.79, 0.85, 0.20, True, 0.9)[0] == 'INCONCLUSIVE'  # precision bar
    assert nz.decide(0.85, 0.79, 0.20, True, 0.9)[0] == 'INCONCLUSIVE'  # discordant AUC bar
    assert nz.decide(0.85, 0.70, 0.20, True, 0.9)[0] == 'INCONCLUSIVE'  # 0.70 is not < 0.70
    assert nz.decide(0.70, 0.85, 0.20, True, 0.9)[0] == 'INCONCLUSIVE'
    assert nz.decide(0.85, 0.85, 0.20, True, 0.50)[0] == 'CONTINUE'     # 50% is not < 50%
    # swap null ABOVE the discordant AUC by more than 0.05: not the margin clause
    v, c = nz.decide(0.85, 0.75, 0.85, True, 0.9)
    assert v == 'INCONCLUSIVE' and not c['stop:disc_auc_within_0.05_of_swap_null']


def test_eligibility_needs_a_binary_verdict():
    streets = {1: {'status': 'open'}}
    rows = [_face(1, 'left', 'none'), dict(_face(1, 'right', 'none'), truth2='ambiguous')]
    assert [r['ps_side'] for r in nz.eligible_faces(rows, streets)] == ['left']


def test_draw_sample_dev_fraction():
    faces = [f for e in range(1, 41) for f in (_face(e, 'left', 'none'),
                                               _face(e, 'right', 'present'))]
    faces += [_face(e, 'left', 'none') for e in range(100, 140)]
    faces += [_face(e, 'left', 'present') for e in range(200, 240)]
    for frac, want in ((0.0, 0), (0.5, 10 + 10 + 10)):
        smp = nz.draw_sample(faces, seed=3, n_d=20, n_a=20, n_p=20, dev_fraction=frac)[0]
        assert len({r['street_edge_id'] for r in smp if r['split'] == 'dev'}) == want


def test_osm_face_rows_follow_same_direction():
    edges = {7: {'properties': {'osm_way_id': 70, 'osm_ways': [
        {'osm_way_id': 71, 'same_direction': True},          # another way listed first
        {'osm_way_id': 70, 'same_direction': False}]}},
             8: {'properties': {'osm_way_id': 80, 'osm_ways': [{'osm_way_id': 80}]}},  # no key
             9: {'properties': {'osm_way_id': 90, 'osm_ways': []}}}
    tags = {70: {'sidewalk': 'right'}, 71: {'sidewalk': 'both'}, 80: {'sidewalk': 'left'},
            90: {'sidewalk': 'right'}}
    got = {r['face_uid']: r['osm_sidewalk'] for r in nz.osm_face_rows(edges, tags)}
    # edge 7 runs against ITS way (70, not the first listed): PS left is the way's right.
    # A missing same_direction key means same direction (edges 8 and 9).
    assert got == {'seattle:7:left': 'present', 'seattle:7:right': 'absent',
                   'seattle:8:left': 'present', 'seattle:8:right': 'absent',
                   'seattle:9:left': 'absent', 'seattle:9:right': 'present'}


def test_bootstrap_resamples_whole_streets_per_stratum():
    rows = [{'stratum': 'D', 'street_edge_id': e, 'side': s} for e in (1, 2, 3)
            for s in ('left', 'right')]
    rows += [{'stratum': 'A', 'street_edge_id': e, 'side': 'left'} for e in (10, 11, 12, 13)]
    reps = nz.bootstrap(rows, lambda rr: rr, n_boot=50)
    repeated = False
    for rr in reps:
        d = [r for r in rr if r['stratum'] == 'D']
        a = [r for r in rr if r['stratum'] == 'A']
        assert len(d) == 6 and len(a) == 4              # as many streets drawn as there are
        streets = Counter(r['street_edge_id'] for r in d)
        assert all(n % 2 == 0 for n in streets.values())   # both faces of a drawn street
        for e, n in streets.items():                       # ...each side as often as the other
            assert sum(r['side'] == 'left' for r in d if r['street_edge_id'] == e) == n // 2
        repeated |= len(streets) < 3
    assert repeated                                     # with replacement


def test_ci_is_the_central_95_percent():
    reps = [{'x': float(i)} for i in range(101)]
    assert nz.ci(reps, 'x') == [2.5, 97.5]
    assert nz.ci(reps[:9], 'x') is None
    assert nz.ci_above_zero([0.01, 0.4]) and not nz.ci_above_zero([-0.01, 0.4])
    assert not nz.ci_above_zero(None)
    assert not nz.ci_above_zero([0.0, 0.4])              # touching 0 does not exclude it


# A hand-computed scoring fixture: four faces on two discordant streets (D, weight 1), one
# absent face (A, weight 2), one present face (P, weight 4), and one unobserved face.
#   face   stratum truth   score
#   1:L    D       none    0.1
#   1:R    D       present 0.3
#   2:L    D       none    0.4
#   2:R    D       present 0.2
#   3:L    A       none    0.0
#   4:L    P       present 0.9
#   5:L    P       present None
SCORED = [('1', 'left', 'D', 'none', 0.1), ('1', 'right', 'D', 'present', 0.3),
          ('2', 'left', 'D', 'none', 0.4), ('2', 'right', 'D', 'present', 0.2),
          ('3', 'left', 'A', 'none', 0.0), ('4', 'left', 'P', 'present', 0.9),
          ('5', 'left', 'P', 'present', None)]
WEIGHT = {'D': 1.0, 'A': 2.0, 'P': 4.0}


def _scored_rows():
    return [{'face_uid': nz.face_uid(e, side), 'street_edge_id': int(e), 'stratum': h,
             'weight': WEIGHT[h], 'truth2': t, 'score': s} for e, side, h, t, s in SCORED]


def test_metric_block_hand_computed():
    m = nz._metric_block(_scored_rows(), 'score', tau=0.25)
    assert m['n'] == 6 and m['n_disc'] == 4
    # weighted AUC: absent weights 1,1,2 vs present 1,1,4 -> 22 of 24 pair-weight
    assert m['auc'] == pytest.approx(22 / 24)
    # discordant AUC, D only, unweighted: 0.1 < 0.3, 0.1 < 0.2; 0.4 above both -> 2 of 4
    assert m['disc_auc'] == pytest.approx(0.5)
    # absent at score <= 0.25: 1:L (w1), 2:R (w1, present), 3:L (w2) -> P 3/4, R 3/4
    assert (m['precision'], m['recall']) == (pytest.approx(0.75), pytest.approx(0.75))
    u = nz._metric_block(_scored_rows(), 'score', tau=0.25, weighted=False)
    assert u['auc'] == pytest.approx(7 / 9)
    assert (u['precision'], u['recall']) == (pytest.approx(2 / 3), pytest.approx(2 / 3))


def test_face_scores_from_views_pools_only_observed_views():
    views = [{'view_id': 'v1', 'face_uid': 'seattle:1:left', 'date': '2025-01'},
             {'view_id': 'v2', 'face_uid': 'seattle:1:left', 'date': '2024-01'},
             {'view_id': 'v3', 'face_uid': 'seattle:1:left', 'date': '2026-01'},  # 60% Car
             {'view_id': 'v4', 'face_uid': 'seattle:1:right', 'date': '2025-01'}]
    bands = {'v1': {'all': hist(Road=10)}, 'v2': {'all': hist(Road=8, Sidewalk=2)},
             'v3': {'all': hist(Sidewalk=4, Car=6)}, 'v4': {'all': hist(Sidewalk=10)}}
    out = nz.face_scores_from_views(views, bands, ID2LABEL)
    f = out['seattle:1:left']
    assert (f['n_views'], f['n_observed']) == (3, 2)
    assert f['score'] == pytest.approx(0.15)             # q75 of [0.0, 0.2]; v3's 1.0 left out
    assert f['newest_observed_date'] == '2025-01'        # v3 is newer but unobserved
    assert out['seattle:1:right']['score'] is None       # one observed view: unobserved face
    with pytest.raises(ValueError):                      # a view with no band record refuses
        nz.face_scores_from_views(views, {k: v for k, v in bands.items() if k != 'v2'},
                                  ID2LABEL)


def test_face_rows_controls_and_dev_threshold():
    sample = [{'face_uid': nz.face_uid(e, side), 'street_edge_id': int(e), 'stratum': h,
               'weight': WEIGHT[h], 'truth2': t, 'way_type': 'residential',
               'split': 'dev' if e in ('1', '3') else 'test'} for e, side, h, t, _ in SCORED]
    prim = {nz.face_uid(e, side): {'score': s, 'n_views': 5, 'n_observed': i}
            for i, (e, side, _, _, s) in enumerate(SCORED)}
    sp = {r['face_uid']: {'m1': f"m1-{r['face_uid']}", 'm2_k2': f"m2-{r['face_uid']}",
                          'ns': '1', 'audits': '1', 'arterial_label': 'x', 'mid_lat': '',
                          'mid_lng': ''} for r in sample}
    osm = {'seattle:1:left': {'osm_sidewalk': 'absent'}}
    rows = nz.face_rows(sample, prim, sp, osm, {'residential': 0.2})
    by = {r['face_uid']: r for r in rows}
    left, right = by['seattle:1:left'], by['seattle:1:right']
    # pass-through fields come from the face itself, not from its other face
    assert (left['n_observed'], right['n_observed']) == (0, 1)
    assert (left['ps_m1'], left['ps_m2_k2']) == ('m1-seattle:1:left', 'm2-seattle:1:left')
    assert (left['osm_sidewalk'], right['osm_sidewalk']) == ('absent', None)
    assert (left['swap_score'], right['swap_score']) == (0.3, 0.1)   # the OTHER face's score
    assert left['street_mean_score'] == pytest.approx(0.2)
    assert left['prior_score'] == -0.2                   # lower = absent, like the method
    assert by['seattle:4:left']['swap_score'] is None    # no other face sampled
    # tau is fitted on dev rows only: dev absent scores are 0.1 (w1) and 0.0 (w2)
    assert nz.dev_threshold(rows, 'score') == 0.1        # recall 3/3 at 0.1; 2/3 < 0.67 at 0.0
    for r in rows:
        r['split'] = 'test' if r['split'] == 'dev' else 'dev'
    assert nz.dev_threshold(rows, 'score') == 0.4        # the other split gives another tau
    for r in rows:
        r['split'] = 'test'
    assert nz.dev_threshold(rows, 'score') is None       # no dev rows: no threshold


def test_dev_threshold_reads_its_key_and_weights():
    rows = [{'split': 'dev', 'truth2': 'none', 'weight': 10.0, 'score': 0.0, 'swap_score': 0.2},
            {'split': 'dev', 'truth2': 'none', 'weight': 1.0, 'score': 0.5, 'swap_score': 0.6},
            {'split': 'dev', 'truth2': 'present', 'weight': 1.0, 'score': 0.7, 'swap_score': 0.1},
            {'split': 'test', 'truth2': 'none', 'weight': 1.0, 'score': 0.9, 'swap_score': None}]
    # weighted recall at the lowest absent score is 10/11 >= 0.67 (unweighted 1/2 would not be)
    assert nz.dev_threshold(rows, 'score') == 0.0
    assert nz.dev_threshold(rows, 'swap_score') == 0.2   # each variant gets its own tau
