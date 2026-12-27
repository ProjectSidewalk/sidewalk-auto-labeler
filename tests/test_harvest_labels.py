"""Crosswalk harvest training-label builder (#244): scripts/harvest_labels.py and the two rating
sheets' draw (scripts/harvest_review_sheet.py).

Synthetic Vistas grids only (512 x 1024, classes 1 and 2 are crosswalk paint), no network, GPU or
model. Pixel helpers: column c has centre x = (c + 0.5) / 1024 and row r has centre
y = (r + 0.5) / 512; the sendable band is rows 272..395.
"""
import csv
import hashlib
import json
import math

import numpy as np
import pytest
from PIL import Image

import geo
import harvest_labels as hl
import harvest_review_sheet as hrs
import review_sheet

H, W = 512, 1024


def cx(c):
    return (c + 0.5) / W


def ry(r):
    return (r + 0.5) / H


def grid():
    return np.zeros((H, W), np.uint8)


def paint(g, rows, cols, cls=1):
    for r in rows:
        for c in cols:
            g[r, c % W] = cls
    return g


def card(g, kind, x, y, verdict, reason='none', card_id=None, feature='', conf=''):
    return {'card_id': card_id or f'mlyh_{kind}_{int(x * 1e6)}_{int(y * 1e6)}', 'kind': kind,
            'x': x, 'y': y, 'conf': conf, 'feature': feature,
            'vistas_xw_002': hl.paint_near(g, x, y), 'verdict': verdict, 'reason_category': reason}


def proj(x, y, feature, card_id=None):
    return {'x': x, 'y': y, 'feature': feature, 'card_id': card_id}


def inv(g, x, y, verdict, reason='none', feature='f1', card_id='mlyh_00001'):
    c = card(g, 'inv', x, y, verdict, reason, card_id=card_id, feature=feature)
    return c, proj(x, y, feature, card_id)


def build(g, projections=(), cards=(), dets=(), empty_ok=False, ratings=None):
    return hl.build_pano('p', g, list(projections), list(cards), dets=list(dets), empty_ok=empty_ok,
                         ratings=ratings)


def whys(rec, field):
    return [e['why'] for e in rec[field]]


# --- 11. constants frozen by prep_opus ------------------------------------------------------


def test_gate_and_rig_equal_the_literals_prep_opus_froze():
    assert hl.GATE == 0.5 + 5.625 / 180
    assert hl.RIG == 0.5 + 49 / 180
    assert hl.BAND_ROWS == (272, 396)
    assert (hl.R_PAINT, hl.R_OPUS, hl.MIN_SEP, hl.MIN_PIECE_PX) == (0.02, 0.05, 0.03, 16)
    assert (hl.PIECE_RADIUS_M, hl.CAMERA_HEIGHT_M, hl.NEG_DISC_PX) == (9.0, 2.6, 30)


# --- 1. paint_near ------------------------------------------------------------------------


def test_paint_near_radius_edge():
    g = paint(grid(), [300], [520])           # centre 520.5: 20 px from 500.5
    assert hl.paint_near(g, 500.5 / W, ry(300)) == 1
    g = paint(grid(), [300], [521])           # 21 px > 20.48
    assert hl.paint_near(g, 500.5 / W, ry(300)) == 0


def test_paint_near_wraps_the_seam_and_counts_paint_above_the_gate():
    g = paint(grid(), [300], [1023])
    assert hl.paint_near(g, cx(0), ry(300)) == 1
    g = paint(grid(), [262], [500])           # above the gate row (272), 10 rows from the point
    assert hl.paint_near(g, cx(500), ry(272)) == 1


def test_disc_mask_agrees_with_paint_near():
    rng = np.random.default_rng(7)
    for _ in range(40):
        g = (rng.random((H, W)) < 0.0005).astype(np.uint8)
        x, y = rng.random(), hl.GATE + rng.random() * (hl.RIG - hl.GATE)
        assert int((hl.paint_mask(g) & hl.disc_mask(x, y, hl.R_PAINT)).any()) == hl.paint_near(g, x, y)


# --- 2. components --------------------------------------------------------------------------


def test_seam_straddling_paint_is_one_component():
    g = paint(grid(), range(300, 304), list(range(1020, 1024)) + [0, 1, 2, 3])
    lab, n = hl.label_components(hl.paint_mask(g))
    assert n == 1


def test_components_are_8_connected_including_across_the_seam():
    g = grid()
    g[300, 500] = g[301, 501] = 1                       # diagonal neighbours
    g[310, 1023] = g[311, 0] = 2                        # diagonal across the seam
    lab, n = hl.label_components(hl.paint_mask(g))
    assert n == 2
    assert lab[300, 500] == lab[301, 501] and lab[310, 1023] == lab[311, 0]


def test_components_are_labelled_before_the_band_clip():
    # A U: two bars in the band joined by a bar above the gate. One component, so one piece holds both bars.
    g = paint(grid(), range(262, 290), [500, 501])
    paint(g, range(262, 290), [510, 511])
    paint(g, [262, 263], range(500, 512))
    c, p = inv(g, cx(505), ry(280), 'crosswalk')
    rec = build(g, [p], [c]).record
    assert whys(rec, 'positives') == ['inventory_paint']
    piece = build(g, [p], [c]).pieces == 1
    assert piece[280, 500] and piece[280, 511] and not piece[262, 505]   # both bars; the bridge is clipped off


@pytest.mark.parametrize('npx,positive', [(15, False), (16, True)])
def test_piece_needs_16_in_band_pixels(npx, positive):
    g = paint(grid(), range(260, 272), [500])           # 12 px above the gate never count
    paint(g, range(272, 272 + npx), [500])
    c, p = inv(g, cx(500), ry(276), 'crosswalk')            # 20.6 m out: rows 272..287 are within 9 m
    rec = build(g, [p], [c]).record
    assert whys(rec, 'positives' if positive else 'ignores') == (['inventory_paint'] if positive
                                                                  else ['paint_no_piece'])


# --- 3. largest-near selection, snap, other paint -------------------------------------------


def test_largest_near_component_wins_over_the_nearer_one():
    g = paint(grid(), range(300, 305), range(503, 506))      # small, adjacent to the projection
    paint(g, range(300, 320), range(512, 520))               # large, farther (still inside 20.48 px)
    c, p = inv(g, cx(500), ry(302), 'crosswalk')
    res = build(g, [p], [c])
    assert res.pieces[310, 515] == 1 and res.pieces[302, 504] == 255


def test_largest_tie_goes_to_the_nearer_then_the_lower_first_pixel():
    g = paint(grid(), range(300, 304), range(504, 508))      # 16 px, 4 px away
    paint(g, range(300, 304), range(489, 493))               # 16 px, 8 px away
    c, p = inv(g, cx(500), ry(301), 'crosswalk')
    assert build(g, [p], [c]).pieces[301, 505] == 1
    g = paint(grid(), range(300, 304), range(504, 508))      # equidistant: 4 px each side
    paint(g, range(300, 304), range(493, 497))
    c, p = inv(g, 500.5 / W, ry(301), 'crosswalk')
    lab, _ = hl.label_components(hl.paint_mask(g))
    assert hl.choose_largest(lab, sorted({lab[301, 494], lab[301, 505]}), 500.5 / W, ry(301)) == lab[300, 493]


def test_point_snaps_onto_the_piece_when_its_centre_is_off_the_paint():
    # A ring: the centre is empty.
    g = paint(grid(), [300, 301, 318, 319], range(500, 520))
    paint(g, range(300, 320), [500, 501, 518, 519])
    c, p = inv(g, cx(510), ry(302), 'crosswalk')
    res = build(g, [p], [c])
    pos = res.record['positives'][0]
    assert res.pieces[int(pos['y'] * H), int(pos['x'] * W)] == 1


def test_circular_mean_in_x_across_the_seam():
    g = paint(grid(), range(300, 310), [1022, 1023, 0, 1])
    pt = hl.piece_point(hl.paint_mask(g))
    assert 0.0 <= pt[0] < 1.0 and round(pt[0], 6) < 1.0       # never x == 1.0 (review: Gemini 1)
    assert min(pt[0], 1 - pt[0]) < 1.0 / W
    assert hl.ignore_box(0.05 - 1e-12, 0.6)[0] == 0.0 and hl.wrap01(1.0) == 0.0


# --- 4. split and cap -----------------------------------------------------------------------


def test_split_between_two_projections_with_an_uncarded_seed():
    g = paint(grid(), range(300, 304), range(400, 440))      # one bar
    c, p = inv(g, cx(402), ry(301), 'crosswalk')
    other = proj(cx(437), ry(301), 'f2')                       # uncarded: lost its card to the separation cap
    res = build(g, [p, other], [c])
    piece = res.pieces == 1
    assert piece[301, 401] and not piece[301, 438]
    assert res.pieces[301, 438] == 255
    assert 'uncarded_projection' in whys(res.record, 'ignores')


def _pose(heading):
    return geo.pano_pose({'lat': 40.0, 'lng': -75.0, 'camera_heading': heading, 'camera_pitch': None,
                          'camera_roll': None, 'source': 'mapillary'})


@pytest.mark.parametrize('a,b', [((0.40, 0.62), (0.43, 0.60)), ((0.98, 0.70), (0.03, 0.66)),
                                 ((0.55, 0.58), (0.50, 0.75))])
def test_closed_form_ground_distance_matches_geo_on_a_nonzero_heading(a, b):
    pose = _pose(73.0)
    ga = geo.detection_ground_point(pose, *a, camera_height=2.6, apply_pose=False)
    gb = geo.detection_ground_point(pose, *b, camera_height=2.6, apply_pose=False)
    d_geo = geo.haversine_m(ga.lat, ga.lng, gb.lat, gb.lng)
    assert abs(hl.ground_distance_m(*a, *b) - d_geo) < 0.01


def test_cap_mask_is_the_9m_disc():
    x, y = cx(600), ry(330)
    m = hl.ground_cap_mask(x, y)
    for r, c in [(330, 600), (300, 610), (390, 620), (280, 600), (330, 700)]:
        assert m[r, c] == (hl.ground_distance_m(x, y, cx(c), ry(r)) <= 9.0)
    assert not m[:256].any()                                    # at or above the horizon: never


def test_cap_keeps_the_piece_whole_when_it_would_empty_it():
    g = paint(grid(), range(272, 276), range(495, 505))        # 24.6 to 26.4 m out
    c, p = inv(g, cx(500), ry(292), 'crosswalk')                # 11.4 m out: every paint cell > 9 m away
    res = build(g, [p], [c])
    assert whys(res.record, 'positives') == ['inventory_paint']
    assert (res.pieces == 1).sum() == 40


# --- 5. the 2.4 table ---------------------------------------------------------------------


def _inv_case(painted, verdict, reason='none', ratings=None):
    g = paint(grid(), range(300, 310), range(500, 510)) if painted else grid()
    c, p = inv(g, cx(504), ry(304), verdict, reason)
    rec = build(g, [p], [c], ratings=ratings).record
    return whys(rec, 'positives'), whys(rec, 'ignores'), whys(rec, 'negatives')


@pytest.mark.parametrize('painted,verdict,reason,ratings,want_pos,want_ign', [
    (True, 'crosswalk', 'none', None, ['inventory_paint'], []),
    (True, 'unsure', 'other', None, ['inventory_paint'], []),
    (True, 'not_crosswalk', 'lane_marking', None, [], ['pending_review']),
    (True, 'not_crosswalk', 'lane_marking', {'mlyh_00001': 'crosswalk'}, ['jon_review'], []),
    (True, 'not_crosswalk', 'lane_marking', {'mlyh_00001': 'not_crosswalk'}, [], ['jon_not_crosswalk']),
    (True, 'not_crosswalk', 'lane_marking', {'mlyh_00001': 'cant_tell'}, [], ['jon_cant_tell']),
    (True, 'not_crosswalk', 'lane_marking', {'mlyh_00001': None}, [], ['pending_review']),
    (False, 'crosswalk', 'none', None, [], ['vistas_blank_positive']),
    (False, 'not_crosswalk', 'car_roof', None, [], ['inventory_unconfirmed']),
    (False, 'unsure', 'other', None, [], ['inventory_unconfirmed']),
])
def test_inventory_card_outcomes(painted, verdict, reason, ratings, want_pos, want_ign):
    pos, ign, neg = _inv_case(painted, verdict, reason, ratings)
    assert (pos, ign, neg) == (want_pos, want_ign, [])     # an inv card never becomes a negative


def test_inventory_card_with_paint_but_no_qualifying_piece():
    g = paint(grid(), range(300, 303), range(500, 505))     # 15 px
    c, p = inv(g, cx(502), ry(301), 'crosswalk')
    assert whys(build(g, [p], [c]).record, 'ignores') == ['paint_no_piece']


@pytest.mark.parametrize('kind,painted,verdict,reason,want', [
    ('det', False, 'not_crosswalk', 'car_roof', 'negative'),
    ('det', False, 'not_crosswalk', 'shadow', 'negative'),
    ('vis', False, 'not_crosswalk', 'other', 'negative'),      # the hashed rule names det and vis
    ('det', False, 'not_crosswalk', 'lane_marking', 'lane_or_stop'),
    ('det', False, 'not_crosswalk', 'stop_line', 'lane_or_stop'),
    ('vis', True, 'not_crosswalk', 'stop_line', 'lane_or_stop'),
    ('det', True, 'not_crosswalk', 'car_roof', 'not_crosswalk_on_paint'),
    ('vis', True, 'not_crosswalk', 'other', 'not_crosswalk_on_paint'),
    ('det', True, 'crosswalk', 'none', 'crosswalk_no_inventory'),
    ('vis', True, 'crosswalk', 'none', 'crosswalk_no_inventory'),
    ('det', False, 'crosswalk', 'none', 'crosswalk_no_inventory'),
    ('det', False, 'unsure', 'car_roof', 'unsure'),
])
def test_det_and_vis_card_outcomes(kind, painted, verdict, reason, want):
    g = paint(grid(), range(300, 304), range(500, 504)) if painted else grid()
    c = card(g, kind, cx(501), ry(301), verdict, reason, conf=0.5 if kind == 'det' else '')
    rec = build(g, [], [c]).record
    if want == 'negative':
        assert whys(rec, 'negatives') == ['opus_not_crosswalk'] and rec['ignores'] == []
    else:
        assert whys(rec, 'ignores') == [want] and rec['negatives'] == []


def test_det_card_on_a_positive_component_adds_no_rampnet_ignore():
    g = paint(grid(), range(300, 320), range(500, 560))
    c, p = inv(g, cx(505), ry(305), 'crosswalk')
    d = card(g, 'det', cx(545), ry(310), 'crosswalk', conf=0.6, card_id='mlyh_00002')
    rec = build(g, [p], [c, d]).record
    ign = [e for e in rec['ignores'] if e['card_id'] == 'mlyh_00002'][0]
    assert ign['why'] == 'crosswalk_no_inventory' and ign['on_positive_component']
    js = hl.rampnet_json(rec, {'lat': 40.0, 'lng': -75.0, 'capture_date': '2021-01'}, 'dc')
    assert js['supervision']['ignore_points'] == []


# --- 6. negative demotions ----------------------------------------------------------------


def test_negative_near_a_positive_point_is_demoted():
    g = paint(grid(), range(300, 305), range(500, 505))
    c, p = inv(g, cx(502), ry(302), 'crosswalk')
    n = card(g, 'det', cx(540), ry(302), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00009')
    assert n['vistas_xw_002'] == 0
    rec = build(g, [p], [c, n]).record
    assert rec['negatives'] == [] and 'negative_near_positive' in whys(rec, 'ignores')


def test_negative_near_an_unresolved_card_or_projection_is_demoted():
    g = grid()
    n = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00009')
    u = card(g, 'det', cx(540), ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00010')
    rec = build(g, [], [n, u]).record
    assert rec['negatives'] == [] and 'negative_near_unresolved' in whys(rec, 'ignores')
    q = proj(cx(540), ry(330), 'f7')                          # uncarded in-band projection
    rec = build(g, [q], [n]).record
    assert rec['negatives'] == [] and 'negative_near_unresolved' in whys(rec, 'ignores')


def test_negative_whose_trainer_disc_touches_paint_is_demoted():
    g = paint(grid(), [320], [525])                           # 25 px: outside 0.02, inside the 30 px disc
    n = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4)
    assert n['vistas_xw_002'] == 0
    rec = build(g, [], [n]).record
    assert rec['negatives'] == [] and whys(rec, 'ignores') == ['negative_disc_on_paint']


def test_two_negatives_side_by_side_both_stay():
    g = grid()
    a = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00011')
    b = card(g, 'det', cx(540), ry(320), 'not_crosswalk', 'shadow', conf=0.4, card_id='mlyh_00012')
    assert len(build(g, [], [a, b]).record['negatives']) == 2


# --- 7. empty panos -------------------------------------------------------------------------


def test_empty_pano_has_one_far_band_box():
    g = paint(grid(), [100], [10])                            # paint above the horizon is allowed
    rec = build(g, empty_ok=True).record
    assert rec['supervision'] == 'empty'
    assert [e['box'] for e in rec['ignores']] == [list(hl.FAR_BAND_BOX)]
    # the trainer boxes rows floor(y_top * 512) .. ceil(y_bottom * 512): 0..271, never the first band row,
    # read from the value as exported (rounded to FLOAT_DP), not the constant
    js = json.loads(json.dumps(hl.rampnet_json(rec, REC, 'dc')))
    yb = js['supervision']['ignore_boxes'][0][3]
    assert yb == round(yb, hl.FLOAT_DP)
    assert math.ceil(yb * H) == hl.BAND_ROWS[0] - 1
    lab = json.loads(json.dumps(hl.rounded(rec)))
    assert math.ceil(lab['ignores'][0]['box'][3] * H) == hl.BAND_ROWS[0] - 1


def test_empty_pano_boxes_unsure_and_lane_cards_and_uncarded_detections():
    g = grid()
    u = card(g, 'det', 0.99, ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00020')
    lane = card(g, 'det', 0.5, ry(330), 'not_crosswalk', 'lane_marking', conf=0.3, card_id='mlyh_00021')
    dets = [[0.25, ry(340), 0.30],            # uncarded, in band, conf >= 0.23: boxed
            [0.30, ry(340), 0.10],            # below the send threshold: not boxed
            [0.35, ry(200), 0.90],            # above the gate: not boxed
            [0.99, ry(320), 0.30]]            # has its card (the unsure one): no second box
    rec = build(g, [], [u, lane], dets=dets, empty_ok=True).record
    assert rec['supervision'] == 'empty'
    boxes = {e['why']: e['box'] for e in rec['ignores'] if 'box' in e and e['why'] != 'far_band'}
    assert sorted(boxes) == ['lane_or_stop', 'uncarded_detection', 'unsure']
    xl, xr, yt, yb = boxes['unsure']
    assert xl > xr and math.isclose(xl, 0.94) and math.isclose(xr, 0.04)    # wraps the seam
    assert math.isclose(yb - yt, 0.2)                                          # 0.05 widths = 0.1 heights
    assert boxes['uncarded_detection'][0] == pytest.approx(0.20)


def test_empty_pano_with_a_crosswalk_card_or_a_projection_is_demoted():
    g = grid()
    xw = card(g, 'det', 0.3, ry(320), 'crosswalk', conf=0.5, card_id='mlyh_00030')
    neg = card(g, 'det', 0.7, ry(320), 'not_crosswalk', 'car_roof', conf=0.5, card_id='mlyh_00031')
    assert build(g, [], [xw, neg], empty_ok=True).record['supervision'] == 'sparse'
    assert build(g, [], [xw], empty_ok=True).record['supervision'] == 'none'
    q = proj(0.5, ry(320), 'f1')
    assert build(g, [q], [neg], empty_ok=True).record['supervision'] == 'sparse'


# --- 8. RampNet export ----------------------------------------------------------------------


REC = {'lat': 40.0, 'lng': -75.0, 'capture_date': '2021-01'}


def test_rampnet_sparse_mapping():
    g = paint(grid(), range(300, 310), range(500, 510))
    c, p = inv(g, cx(504), ry(304), 'crosswalk')
    # 27 px from the positive point, 20.7 px from the nearest paint (so not on the positive's component)
    near = card(g, 'det', cx(527), ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00040')
    far = card(g, 'det', cx(700), ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00041')
    neg = card(g, 'det', cx(900), ry(330), 'not_crosswalk', 'car_roof', conf=0.3, card_id='mlyh_00042')
    rec = build(g, [p], [c, near, far, neg]).record
    js = hl.rampnet_json(rec, REC, 'dc')
    sup = js['supervision']
    assert sup['mode'] == 'sparse' and sup['label_type'] == 'Crosswalk'
    assert len(js['curb_ramp_points_normalized']) == 1 and sup['point_ids'] == ['mlyh:mlyh_00001']
    assert sup['negative_points'] == [[round(cx(900), 6), round(ry(330), 6)]]
    assert sup['negative_ids'] == ['mlyh:mlyh_00042']
    assert sup['ignore_points'] == [[round(cx(527), 6), round(ry(320), 6)]]
    assert 'ignore_boxes' not in sup


def test_rampnet_empty_mapping():
    g = grid()
    u = card(g, 'det', 0.99, ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00050')
    neg = card(g, 'det', 0.5, ry(330), 'not_crosswalk', 'car_roof', conf=0.3, card_id='mlyh_00051')
    rec = build(g, [], [u, neg], empty_ok=True).record
    js = hl.rampnet_json(rec, REC, 'dc')
    sup = js['supervision']
    assert sup['mode'] == 'dense_ignore' and js['curb_ramp_points_normalized'] == []
    assert sup['ignore_boxes'][0] == [0.0, 1.0, 0.0, 0.529296]
    assert sup['ignore_boxes'][1][0] > sup['ignore_boxes'][1][1]
    assert sup['negative_points'] == [[0.5, round(ry(330), 6)]]
    assert 'ignore_points' not in sup


def test_rampnet_refuses_a_negative_within_the_trainer_distance():
    rec = {'pano_id': 'p', 'supervision': 'sparse',
           'positives': [{'x': 0.5, 'y': 0.6, 'card_id': 'a', 'why': 'inventory_paint'}],
           'negatives': [{'x': 0.52, 'y': 0.6, 'card_id': 'b', 'why': 'opus_not_crosswalk'}], 'ignores': []}
    with pytest.raises(ValueError, match='within'):
        hl.rampnet_json(rec, REC, 'dc')


# --- 9. refusals ----------------------------------------------------------------------------


def test_refuses_a_sealed_path_component_but_not_the_id_list():
    with pytest.raises(SystemExit, match='sealed'):
        hl.check_not_sealed_path('/x/mly_harvest/sealed/records.jsonl')
    hl.check_not_sealed_path('/x/mly_harvest/selection/sealed_ids.txt')


def test_refuses_a_det_card_within_min_sep_of_any_projection():
    g = grid()
    d = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4)
    q = proj(cx(510), ry(320), 'f1')                          # uncarded, 0.01 away
    with pytest.raises(ValueError, match='0.03'):
        build(g, [q], [d])


def test_refuses_a_flag_mismatch():
    g = paint(grid(), [320], [505])
    d = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4)
    d['vistas_xw_002'] = 0
    with pytest.raises(ValueError, match='vistas_xw_002'):
        build(g, [], [d])


# --- 10. end to end on a synthetic harvest root ---------------------------------------------


PANOS = [('1001', 'areaa', 'E', 1), ('1002', 'areaa', 'C', 0), ('1003', 'areab', 'E', 1)]


def _write_root(tmp_path, *, sealed=(), split='train', drop_result=None, dup_result=None,
                bad_verdict=None, bad_reason=None, flip_flag=None, bad_n_proj=False):
    root = tmp_path / 'root'
    for d in ('opus/results', 'train/vistas/train', 'vectors/areaa', 'vectors/areab', 'selection', 'train/store'):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / 'PLAN.md').write_text('plan\n')
    (root / 'selection/sealed_ids.txt').write_text(''.join(f'{s}\n' for s in ['9999', *sealed]))
    pose = {'lat': 40.0, 'lng': -75.0, 'camera_heading': 30.0, 'camera_pitch': None, 'camera_roll': None,
            'source': 'mapillary', 'capture_date': '2021-01'}
    recs, dets, cards, panos = [], [], [], []
    # pano 1002 carries one inventory feature with paint under it, a negative det and an unsure det
    g2 = grid()
    gp = geo.detection_ground_point(geo.pano_pose(pose), cx(300), ry(330), camera_height=2.6, apply_pose=False)
    feats = {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'id': 77, 'geometry': {'type': 'Point', 'coordinates': [gp.lng, gp.lat]},
         'properties': {}}]}
    (root / 'vectors/areaa/inventory.geojson').write_text(json.dumps(feats))
    q = geo.ground_point_to_pano(geo.pano_pose(pose), gp.lat, gp.lng)
    px, py = q.x_norm % 1.0, q.y_norm
    paint(g2, range(int(py * H) - 4, int(py * H) + 6), range(int(px * W) - 5, int(px * W) + 6))
    grids = {'1001': paint(grid(), [100], [5]), '1002': g2, '1003': grid()}
    n = 0
    for pid, area, stratum, empty_ok in PANOS:
        recs.append({'pano_id': pid, 'split': split, 'area': area, 'rig': 'Make|Model|someone', 'seq': 's' + pid,
                     'stratum': stratum,
                     'pano': dict(pose, panorama_id=pid, lat=40.0 if pid == '1002' else 40.01)})   # 1 km apart
        Image.fromarray(grids[pid]).save(root / 'train/vistas/train' / f'{pid}.png')
        d = [[cx(800), ry(320), 0.4], [cx(100), ry(330), 0.3]] if pid == '1002' else []
        if pid == '1003':
            d = [[0.6, ry(320), 0.5]]
        dets.append({'pano_id': pid, 'detections': d})
        pc = []
        if pid == '1002':
            pc = [('inv', px, py, '', '77'), ('det', cx(800), ry(320), 0.4, ''), ('det', cx(100), ry(330), 0.3, '')]
        for kind, x, y, conf, feat in pc:
            cid = f'mlyh_{n:05d}'
            cards.append({'n': f'{n:05d}', 'card_id': cid, 'pano_id': pid, 'kind': kind, 'x': x, 'y': y,
                          'conf': conf, 'feature': feat, 'vistas_xw_002': hl.paint_near(grids[pid], x, y),
                          'area': area, 'rig': 'Make|Model|someone', 'seq': 's' + pid})
            n += 1
        panos.append({'pano_id': pid, 'area': area, 'rig': 'Make|Model|someone', 'seq': 's' + pid,
                      'stratum': stratum, 'n_inv_proj': (1 + bad_n_proj) if pid == '1002' else 0,
                      'n_det_send': len(d), 'n_paint_pieces': 0, 'empty_ok': empty_ok})
    if flip_flag:
        cards[flip_flag]['vistas_xw_002'] = 1 - cards[flip_flag]['vistas_xw_002']
    with open(root / 'opus/cards.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cards[0]))
        w.writeheader()
        w.writerows(cards)
    with open(root / 'opus/panos.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(panos[0]))
        w.writeheader()
        w.writerows(panos)
    verdicts = [('crosswalk', 'none'), ('not_crosswalk', 'car_roof'), ('unsure', 'other')]
    res = [{'id': c['card_id'], 'type': 'succeeded', 'verdict': v, 'reason_category': r, 'reason': '...'}
           for c, (v, r) in zip(cards, verdicts)]
    # the unsure det at x=100 px is 700 px from the negative at 800 px, so the negative stays
    if bad_verdict:
        res[1]['verdict'] = 'maybe'
    if bad_reason:
        res[1]['reason_category'] = 'pothole'
    if dup_result:
        res.append(dict(res[0]))
    if drop_result is not None:
        res.pop(drop_result)
    (root / 'opus/results/r.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in res))
    (root / 'train/records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (root / 'train/dets_s4.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in dets))
    return root


def _args(root, out, *extra):
    return ['--root', str(root), '--opus-results', str(root / 'opus/results/r.jsonl'), '--out', str(out), *extra]


def test_end_to_end_build_is_deterministic_and_fully_hashed(tmp_path):
    root = _write_root(tmp_path)
    a, b = tmp_path / 'a', tmp_path / 'b'
    hl.main(_args(root, a))
    hl.main(_args(root, b))
    files_a = sorted(p.relative_to(a).as_posix() for p in a.rglob('*') if p.is_file())
    files_b = sorted(p.relative_to(b).as_posix() for p in b.rglob('*') if p.is_file())
    assert files_a == files_b
    for f in files_a:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    sums = dict(reversed(line.split('  ', 1)) for line in (a / 'SHA256SUMS').read_text().splitlines())
    assert set(sums) == set(files_a) - {'SHA256SUMS'}
    for f, h in sums.items():
        assert hashlib.sha256((a / f).read_bytes()).hexdigest() == h
    man = json.loads((a / 'MANIFEST.json').read_text())
    assert {'cards', 'panos', 'opus_results', 'records', 'dets_s4', 'sealed_ids', 'plan',
            'inventory:areaa', 'vistas'} <= set(man['inputs'])
    labels = [json.loads(x) for x in (a / 'labels.jsonl').read_text().splitlines()]
    assert [r['pano_id'] for r in labels] == ['1001', '1002', '1003']
    sup = {r['pano_id']: r['supervision'] for r in labels}
    assert sup == {'1001': 'empty', '1002': 'sparse', '1003': 'empty'}
    r2 = labels[1]
    assert whys(r2, 'positives') == ['inventory_paint'] and whys(r2, 'negatives') == ['opus_not_crosswalk']
    assert (a / 'rampnet/1002.json').exists() and (a / 'pieces/1002.png').exists()
    assert man['counts']['supervision'] == {'empty': 2, 'sparse': 1}
    hl.main(_args(root, a, '--check'))                        # rebuilds and compares


def test_expect_sha256_refuses_a_changed_input(tmp_path):
    root = _write_root(tmp_path)
    with pytest.raises(SystemExit, match='plan'):
        hl.main(_args(root, tmp_path / 'o', '--expect-sha256', 'plan=' + '0' * 64))
    with pytest.raises(SystemExit, match='more than once'):
        hl.main(_args(root, tmp_path / 'o', '--expect-sha256', 'plan=' + '0' * 64, '--expect-sha256', 'plan=' + '1' * 64))
    with pytest.raises(SystemExit, match='not inputs'):
        hl.main(_args(root, tmp_path / 'o', '--expect-sha256', 'nosuch=' + '0' * 64))
    with pytest.raises(SystemExit, match='at least 1'):
        hl.main(_args(root, tmp_path / 'o', '--limit', '0'))


@pytest.mark.parametrize('kw,match', [
    ({'sealed': ['1002']}, 'sealed'),
    ({'split': 'val'}, 'split'),
    ({'drop_result': 1}, 'no Opus result'),
    ({'dup_result': True}, 'duplicate'),
    ({'bad_verdict': True}, 'verdict'),
    ({'bad_reason': True}, 'reason'),
    ({'flip_flag': 1}, 'vistas_xw_002'),
    ({'bad_n_proj': True}, 'projections'),
])
def test_end_to_end_refusals(tmp_path, kw, match):
    root = _write_root(tmp_path, **kw)
    with pytest.raises((SystemExit, ValueError), match=match):
        hl.main(_args(root, tmp_path / 'o'))


def test_score_refuses_a_non_string_verdict(tmp_path):
    p = tmp_path / 'e.json'
    p.write_text(json.dumps({'sheet': 'harvest_j4_244', 'verdicts': {'a': ['crosswalk'], 'b': 'crosswalk'}}))
    with pytest.raises(SystemExit, match='not a string'):
        hrs.main(['score', '--export', str(p)])


def test_rating_ids_keep_a_dot_in_the_card_id(tmp_path):
    held = {'mlyh.x_00003': 'a' * 12}
    ids = [hl.sheet_a_id(c, h) for c, h in held.items()]
    p = tmp_path / 'r.json'
    p.write_text(json.dumps({'sheet': 'harvest_j2_244', 'items_sha256_16': review_sheet.items_sha(ids),
                             'verdicts': {ids[0]: 'crosswalk'}}))
    assert hl.load_ratings(p, held) == {'mlyh.x_00003': 'crosswalk'}
    assert hl.parse_rating_verdicts(p)[1] == {'mlyh.x_00003': 'crosswalk'}


def test_ratings_export_must_match_the_held_pieces(tmp_path):
    held = {'mlyh_00003': 'a' * 12, 'mlyh_00007': 'b' * 12}
    ids = [hl.sheet_a_id(c, h) for c, h in held.items()]
    ok = {'sheet': 'harvest_j2_244', 'items_sha256_16': review_sheet.items_sha(ids),
          'verdicts': {ids[0]: 'crosswalk', ids[1]: None}}
    p = tmp_path / 'r.json'
    p.write_text(json.dumps(ok))
    assert hl.load_ratings(p, held) == {'mlyh_00003': 'crosswalk', 'mlyh_00007': None}
    other_piece = dict(held, mlyh_00003='c' * 12)                  # same card, a different piece
    with pytest.raises(SystemExit, match='piece'):
        hl.load_ratings(p, other_piece)
    for bad in ({'sheet': 'other'}, {'items_sha256_16': 'x' * 16},
                {'verdicts': {ids[0]: 'maybe', ids[1]: None}},
                {'verdicts': {ids[0]: 'crosswalk', 'mlyh_00099.' + 'a' * 12: 'crosswalk'}}):
        p.write_text(json.dumps(dict(ok, **bad)))
        with pytest.raises(SystemExit):
            hl.load_ratings(p, held)


def test_end_to_end_ratings_rebuild(tmp_path):
    root = _write_root(tmp_path)
    p = root / 'opus/results/r.jsonl'
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows[0]['verdict'], rows[0]['reason_category'] = 'not_crosswalk', 'lane_marking'   # the inv card: held
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    hl.main(_args(root, tmp_path / 'b1'))
    mask = np.array(Image.open(tmp_path / 'b1/held/mlyh_00000.png')) > 0
    assert mask.sum() > 0
    man = json.loads((tmp_path / 'b1/MANIFEST.json').read_text())
    assert man['counts']['totals']['held_for_review'] == 1
    sid = hl.sheet_a_id('mlyh_00000', hl.piece_hash(mask))
    exp = {'sheet': 'harvest_j2_244', 'items_sha256_16': review_sheet.items_sha([sid]), 'verdicts': {sid: 'crosswalk'}}
    assert man['counts']['held_pieces_sha256_16'] == exp['items_sha256_16']
    (tmp_path / 'ex.json').write_text(json.dumps(exp))
    hl.main(_args(root, tmp_path / 'b2', '--ratings', str(tmp_path / 'ex.json')))
    rec = [json.loads(x) for x in (tmp_path / 'b2/labels.jsonl').read_text().splitlines()][1]
    assert whys(rec, 'positives') == ['jon_review']
    # sheet A on the rated build: the same held card (now a jon_review positive), the same items hash,
    # each crop at the piece window's half-width
    assert hrs.held_cards(tmp_path / 'b2/labels.jsonl') == [('mlyh_00000', '1002')]
    (root / 'train/store/10').mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (2048, 1024), (90, 90, 90)).save(root / 'train/store/10/1002.jpg')
    # this small piece's window is the default half-width, so widen it to see that the crop follows it
    seen, real_crop, real_window = [], hrs.crop, hrs.piece_window
    def spy(img, x, y, mask=None, half_w=hrs.CROP_HALF_W, **kw):
        seen.append(half_w)
        return real_crop(img, x, y, mask, half_w=half_w, **kw)
    hrs.crop, hrs.piece_window = spy, lambda m: real_window(m, min_half=0.2)
    try:
        hrs.main(['sheet-a', '--labels-dir', str(tmp_path / 'b2'), '--store-dir', str(root / 'train/store'),
                  '--out', str(tmp_path / 'sa')])
    finally:
        hrs.crop, hrs.piece_window = real_crop, real_window
    items = json.loads((tmp_path / 'sa/sheet_items.json').read_text())
    assert items['ids'] == [sid] and items['items_sha256_16'] == man['counts']['held_pieces_sha256_16']
    assert seen == [0.2, 0.2]
    exp['verdicts'] = {'mlyh_00000.' + '0' * 12: 'crosswalk'}       # rated against another piece
    exp['items_sha256_16'] = review_sheet.items_sha(exp['verdicts'])
    (tmp_path / 'ex.json').write_text(json.dumps(exp))
    with pytest.raises(SystemExit, match='piece'):
        hl.main(_args(root, tmp_path / 'b3', '--ratings', str(tmp_path / 'ex.json')))


def test_check_detects_a_changed_output_a_stray_file_and_a_changed_input(tmp_path):
    root = _write_root(tmp_path)
    out = tmp_path / 'a'
    hl.main(_args(root, out))
    lab = out / 'labels.jsonl'
    good = lab.read_bytes()
    lab.write_bytes(good + b'\n')
    with pytest.raises(SystemExit, match='labels.jsonl'):
        hl.main(_args(root, out, '--check'))
    lab.write_bytes(good)
    (out / 'stray.txt').write_text('x')
    with pytest.raises(SystemExit, match='stray'):
        hl.main(_args(root, out, '--check'))
    (out / 'stray.txt').unlink()
    hl.main(_args(root, out, '--check'))
    dets = root / 'train/dets_s4.jsonl'
    dets.write_text(dets.read_text().replace('0.5]', '0.45]'))
    with pytest.raises(SystemExit, match='differs'):
        hl.main(_args(root, out, '--check'))


def test_expect_projections_and_expect_vistas(tmp_path):
    root = _write_root(tmp_path)
    with pytest.raises(SystemExit, match='expected 2'):
        hl.main(_args(root, tmp_path / 'o1', '--expect-projections', '2'))
    hl.main(_args(root, tmp_path / 'o2', '--expect-projections', '1'))
    vs = json.loads((tmp_path / 'o2/MANIFEST.json').read_text())['inputs']['vistas']['sha256']
    hl.main(_args(root, tmp_path / 'o3', '--expect-sha256', 'vistas=' + vs))     # review: Gemini 3
    with pytest.raises(SystemExit, match='vistas'):
        hl.main(_args(root, tmp_path / 'o4', '--expect-sha256', 'vistas=' + '0' * 64))


def test_manifest_hashes_every_code_file_that_decides_the_output(tmp_path):
    root = _write_root(tmp_path)
    hl.main(_args(root, tmp_path / 'o'))
    code = json.loads((tmp_path / 'o/MANIFEST.json').read_text())['builder']['code_sha256']
    assert set(code) == {'scripts/harvest_labels.py', 'geo.py', 'detectors/__init__.py', 'detectors/registry.py',
                         'scripts/review_sheet.py'}
    assert code['geo.py'] == hashlib.sha256((hl.REPO / 'geo.py').read_bytes()).hexdigest()


# --- 12. sheets -----------------------------------------------------------------------------


def test_j4_draw_is_seeded_and_stable():
    pool = [f'mlyh_{i:05d}' for i in range(0, 3000, 3)]
    a = hrs.draw_j4(pool)
    assert a == hrs.draw_j4(list(reversed(pool)))              # order of the pool does not matter
    assert len(a) == 50 and len(set(a)) == 50 and set(a) <= set(pool)
    assert hrs.J4_SEED == '20261216-j4'
    assert hashlib.sha256(','.join(a).encode()).hexdigest()[:16] == 'ac8ea5ac7d78ad50'


def test_sheet_card_ids_pass_the_module_rule():
    for cid in ('mlyh_00000', 'mlyh_07531'):
        assert review_sheet._check_id(hrs.sheet_card_id(cid), 'card id') == cid
        sid = hrs.sheet_card_id(cid, 'ab12cd34ef56')
        assert sid == f'{cid}.ab12cd34ef56' and review_sheet._check_id(sid, 'card id') == sid


def test_trainer_gate_lifts_the_validators_without_importing_train_py(tmp_path):
    fake = tmp_path / 'train.py'
    fake.write_text('''import torch_that_is_not_installed
args = parse_args()
SUPERVISION_MODES = ('sparse', 'verified_empty', 'dense_ignore')
NEGATIVE_MIN_DIST = 0.05
def _point_list(raw, what):
    return [tuple(p) for p in raw]
def supervision_mode(data, points):
    return data['supervision']['mode'], []
def supervision_ignore_boxes(data):
    return data['supervision'].get('ignore_boxes', [])
def supervision_negative_points(data, points):
    raise ValueError('negative too close')
''')
    (tmp_path / 'rn').mkdir()
    (tmp_path / 'rn/a.json').write_text(json.dumps({'curb_ramp_points_normalized': [[0.5, 0.6]],
                                                    'supervision': {'mode': 'sparse'}}))
    got = hl.trainer_gate(fake, tmp_path / 'rn')
    assert got['checked'] == {'sparse': 1} and len(got['train_py_sha256']) == 64
    (tmp_path / 'rn/b.json').write_text(json.dumps({'curb_ramp_points_normalized': [],
                                                    'supervision': {'mode': 'sparse', 'negative_points': [[0.1, 0.6]]}}))
    with pytest.raises(SystemExit, match='b.json'):
        hl.trainer_gate(fake, tmp_path / 'rn')


# --- review round 1: rules that survived mutation --------------------------------------------


def test_sparse_ignore_points_reach_twice_the_disc_radius():
    rec = {'pano_id': 'p', 'supervision': 'sparse', 'negatives': [],
           'positives': [{'x': 0.5, 'y': 0.6, 'card_id': 'a', 'why': 'inventory_paint'}],
           'ignores': [{'card_id': 'b', 'kind': 'det', 'x': 0.5 + 59 / W, 'y': 0.6, 'why': 'unsure',
                        'on_positive_component': False},
                       {'card_id': 'c', 'kind': 'det', 'x': 0.5 - 61 / W, 'y': 0.6, 'why': 'unsure',
                        'on_positive_component': False}]}
    assert hl.IGNORE_POINT_PX == 60
    js = hl.rampnet_json(rec, REC, 'dc')
    assert js['supervision']['ignore_points'] == [[round(0.5 + 59 / W, 6), 0.6]]


def test_rampnet_refuses_an_empty_pano_with_positives():
    rec = {'pano_id': 'p', 'supervision': 'empty', 'negatives': [], 'ignores': [],
           'positives': [{'x': 0.5, 'y': 0.6, 'card_id': 'a', 'why': 'inventory_paint'}]}
    with pytest.raises(ValueError, match='empty pano'):
        hl.rampnet_json(rec, REC, 'dc')


def test_the_9m_cap_cuts_the_piece():
    g = paint(grid(), range(272, 396), [500])                 # one stripe from 26 m out to 2 m
    c, p = inv(g, cx(500), ry(330), 'crosswalk')               # 5.3 m out
    res = build(g, [p], [c])
    assert res.pieces[330, 500] == 1 and res.pieces[395, 500] == 1
    assert res.pieces[273, 500] == 255                         # 24 m out: beyond 9 m, other paint


def test_largest_counts_in_band_pixels_only():
    g = paint(grid(), range(200, 276), [495])                 # 76 px, only 4 in the band
    paint(g, range(300, 310), range(505, 508))                # 30 px, all in the band
    c, p = inv(g, cx(500), ry(285), 'crosswalk')
    assert build(g, [p], [c]).pieces[305, 506] == 1


def test_cap_comes_before_the_clip():
    # One component: a bar above the gate (inside 9 m), a column far to the side and a bar at the
    # camera (outside 9 m). Cap then clip leaves nothing in the band; clip then cap would empty and
    # fall back to the whole in-band paint.
    g = paint(grid(), range(266, 272), range(500, 701))
    paint(g, range(266, 396), range(700, 703))
    paint(g, range(380, 396), range(500, 703))
    c, p = inv(g, cx(500), ry(276), 'crosswalk')
    res = build(g, [p], [c])
    assert whys(res.record, 'ignores') == ['paint_no_piece']
    assert res.diag['paint_no_piece_cap_out_of_band'] == 1      # no in-band cell: no sliver fallback


def test_paint_no_piece_and_cap_fallback_diagnostics():
    g = paint(grid(), range(300, 303), range(500, 505))       # 15 px component
    c, p = inv(g, cx(502), ry(301), 'crosswalk')
    assert build(g, [p], [c]).diag['paint_no_piece_component_lt16'] == 1
    g = paint(grid(), range(272, 276), range(495, 505))       # every cell > 9 m away: fallback
    c, p = inv(g, cx(500), ry(292), 'crosswalk')
    assert build(g, [p], [c]).diag['cap_fallback_pieces'] == 1


def test_cap_sliver_falls_back_to_the_whole_share():
    # A column of 29 in-band cells; the 9 m cap around a projection at the gate keeps only the 9
    # nearest the gate (rows 272-280). That 1-15 px sliver now falls back to the whole band-clipped
    # share, as when the cap empties the piece (Jon's blind rating, 2026-12-16).
    g = paint(grid(), range(272, 301), [500])
    c, p = inv(g, cx(500), ry(272), 'crosswalk')
    share = g.astype(bool)
    capped = hl.clip_band(share & hl.ground_cap_mask(cx(500), ry(272)))
    assert 1 <= int(capped.sum()) < hl.MIN_PIECE_PX <= int(hl.clip_band(share).sum())
    res = build(g, [p], [c])
    assert whys(res.record, 'positives') == ['inventory_paint']
    assert ((res.pieces == 1) == hl.clip_band(share)).all()
    assert res.diag['cap_sliver_fallback_pieces'] == 1 and res.diag['cap_fallback_pieces'] == 0


def test_sliver_fallback_clips_the_share_to_the_band():
    # The share runs from row 250, above the gate (row 272), down to row 300; the cap around a
    # projection at the gate keeps a 1-15 cell in-band sliver. The fallback piece is the share
    # clipped to the band: none of the 22 cells above the gate may enter it.
    g = paint(grid(), range(250, 301), [500])
    c, p = inv(g, cx(500), ry(272), 'crosswalk')
    share = g.astype(bool)
    capped = hl.clip_band(share & hl.ground_cap_mask(cx(500), ry(272)))
    assert 1 <= int(capped.sum()) < hl.MIN_PIECE_PX <= int(hl.clip_band(share).sum())
    assert int(share.sum()) > int(hl.clip_band(share).sum())          # the share leaves the band
    res = build(g, [p], [c])
    assert whys(res.record, 'positives') == ['inventory_paint']
    assert res.diag['cap_sliver_fallback_pieces'] == 1
    assert ((res.pieces == 1) == hl.clip_band(share)).all()
    assert not (res.pieces[:hl.BAND_ROWS[0]] == 1).any()
    assert res.record['positives'][0]['piece_px'] == int(hl.clip_band(share).sum())

def test_negative_whose_disc_touches_a_positive_piece_is_near_positive():
    g = paint(grid(), range(300, 381), range(500, 504))       # a long piece; its point is near row 340
    c, p = inv(g, cx(502), ry(340), 'crosswalk')
    n = card(g, 'det', cx(530), ry(290), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00009')
    assert n['vistas_xw_002'] == 0
    rec = build(g, [p], [c, n]).record
    pos = rec['positives'][0]
    assert hl.dist_w(n['x'], n['y'], pos['x'], pos['y']) > hl.R_OPUS      # only the disc touches
    assert [e['why'] for e in rec['ignores'] if e['card_id'] == 'mlyh_00009'] == ['negative_near_positive']


def test_distances_halve_y_and_wrap_the_seam():
    g = grid()
    n = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00009')
    u = card(g, 'det', cx(500), ry(361), 'unsure', 'other', conf=0.3, card_id='mlyh_00010')   # 0.08 heights
    assert whys(build(g, [], [n, u]).record, 'negatives') == []
    n = card(g, 'det', cx(1), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00009')
    u = card(g, 'det', cx(1020), ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00010')  # 5 px across
    assert whys(build(g, [], [n, u]).record, 'negatives') == []
    assert hl.dist_w(0.999, 0.5, 0.001, 0.6) == pytest.approx(math.hypot(0.002, 0.05))


@pytest.mark.parametrize('col,demoted', [(530, True), (531, False)])
def test_trainer_disc_radius_is_30_px(col, demoted):
    g = paint(grid(), [320], [col])
    n = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4)
    rec = build(g, [], [n]).record
    assert whys(rec, 'ignores') == (['negative_disc_on_paint'] if demoted else [])


def test_split_wraps_the_seam():
    g = paint(grid(), range(300, 304), list(range(1000, 1024)) + list(range(0, 41)))
    c, p = inv(g, cx(5), ry(301), 'crosswalk')                 # col 1020 is 9 steps away across the seam
    other = proj(cx(1000), ry(301), 'f2')                       # and 20 steps from this seed
    res = build(g, [p, other], [c])
    assert res.pieces[301, 1020] == 1 and res.pieces[301, 1001] == 255


def test_split_is_8_connected():
    g = paint(grid(), range(300, 306), range(500, 506))       # A, the carded seed's block
    paint(g, range(306, 310), range(506, 561))                # B touches A only diagonally, then a bar
    c, p = inv(g, cx(502), ry(302), 'crosswalk')
    other = proj(cx(558), ry(308), 'f2')
    res = build(g, [p, other], [c])
    assert res.pieces[307, 507] == 1                           # B is nearer A's seed through the diagonal


def test_unknown_kind_and_verdict_refused_in_build_pano():
    g = grid()
    d = card(g, 'INV', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4)
    with pytest.raises(ValueError, match='kind'):
        build(g, [], [d])
    d = card(g, 'det', cx(500), ry(320), 'maybe', 'car_roof', conf=0.4)
    with pytest.raises(ValueError, match='verdict'):
        build(g, [], [d])


def test_loader_refuses_an_unknown_opus_verdict(tmp_path):
    root = _write_root(tmp_path, bad_verdict=True)
    with pytest.raises(SystemExit, match='unknown Opus verdict'):
        hl.main(_args(root, tmp_path / 'o'))


def test_items_role_precedence():
    pos = {'x': 0.5, 'y': 0.6, 'card_id': 'a', 'why': 'inventory_paint'}
    neg = {'x': 0.1, 'y': 0.6, 'card_id': 'b', 'why': 'opus_not_crosswalk'}
    row = lambda sup, p, n: hl.items_row({'pano_id': 'q', 'supervision': sup, 'positives': p, 'negatives': n,
                                          'ignores': []}, 'dc', 'x.jpg')['role']
    assert row('sparse', [pos], [neg]) == 'harvest_pos'
    assert row('empty', [], [neg]) == 'harvest_empty'
    assert row('sparse', [], [neg]) == 'harvest_neg'


def test_project_inventory_keeps_the_band_and_25_m():
    pano = {'lat': 40.0, 'lng': -75.0, 'camera_heading': 0.0, 'camera_pitch': None, 'camera_roll': None,
            'source': 'mapillary'}
    m = 1 / 111320.0
    pts = [(40.0 + 22 * m, -75.0, 'd22'),       # 22 m: in the band (dip 6.7 deg)
           (40.0 + 1.5 * m, -75.0, 'd1.5'),     # 1.5 m: past the rig mask (dip 60 deg)
           (40.0 + 30 * m, -75.0, 'd30'),       # 30 m: beyond 25 m
           (40.0 + 10 * m, -75.0, 'd10')]
    got = sorted(p['feature'] for p in hl.project_inventory(pano, pts))
    assert got == ['d10', 'd22']
    assert hl.INV_RADIUS_M == 25.0


def test_match_projections_uses_the_feature_id():
    projs = [{'x': 0.5, 'y': 0.6, 'feature': 'a', 'card_id': None},
             {'x': 0.5, 'y': 0.6, 'feature': 'b', 'card_id': None}]
    hl.match_projections('p', projs, [{'card_id': 'mlyh_1', 'feature': 'b', 'x': 0.5, 'y': 0.6}])
    assert [p['card_id'] for p in projs] == [None, 'mlyh_1']


def test_piece_window_holds_the_whole_piece():
    m = np.zeros((H, W), bool)
    m[280:390, 1000:1024] = True
    m[280:390, 0:200] = True                                   # 224 px wide across the seam, 110 rows tall
    x, y, half = hrs.piece_window(m)
    assert half >= 224 / W / 2 and 4 * half >= 110 / H
    assert hl.wrap_dx(x, (1000 + 1224) / 2 / W % 1.0) < 1e-9 and y == pytest.approx(335 / H)
    small = np.zeros((H, W), bool)
    small[300:304, 500:504] = True
    assert hrs.piece_window(small)[2] == hrs.CROP_HALF_W


def test_piece_window_splits_at_the_largest_gap():
    # columns 0..9 and 12..29: the first empty column (10) is inside the piece; the largest gap is 30..1023
    m = np.zeros((H, W), bool)
    m[300:310, 0:10] = True
    m[300:310, 12:30] = True
    x, y, half = hrs.piece_window(m)
    assert half == hrs.CROP_HALF_W and x == pytest.approx(15 / W)
    m = np.roll(m, -5, axis=1)                                 # the same piece across the seam
    x, _, half = hrs.piece_window(m)
    assert half == hrs.CROP_HALF_W and hl.wrap_dx(x, 10 / W) < 1e-9


def test_piece_window_widens_for_a_tall_narrow_piece():
    m = np.zeros((H, W), bool)
    m[272:396, 500:504] = True                                 # the whole band, 124 rows, 4 columns
    x, y, half = hrs.piece_window(m, margin=0.02)
    assert half == pytest.approx(124 / H / 4 + 0.02) and half > hrs.CROP_HALF_W
    assert y == pytest.approx(334 / H)


def test_piece_hash_tells_masks_apart():
    a = np.zeros((H, W), bool)
    a[300:310, 500:520] = True
    b = a.copy()
    b[300, 500] = False
    assert hl.piece_hash(a) == hl.piece_hash(a.copy()) == hl.piece_hash(a.astype(np.uint8) * 255)
    assert hl.piece_hash(a) != hl.piece_hash(b)
    assert hl.piece_hash(np.zeros((8, 16), bool)) != hl.piece_hash(np.zeros((16, 8), bool))


# --- Jon's decisions, 2026-12-16 ----------------------------------------------------------------


def test_demotion_cascades_strictly_to_a_fixpoint():
    # A is demoted (near the unsure card U); B is 0.039 from A only; C is 0.039 from B only. Under the
    # strict reading a demoted candidate is not a negative, so B then C go too, whatever the card order.
    g = grid()
    u = card(g, 'det', cx(460), ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00001')
    a = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00003')
    b = card(g, 'det', cx(540), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00002')
    c = card(g, 'det', cx(580), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00004')
    far = card(g, 'det', cx(700), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00005')
    # build_pano sorts cards by id, so vary the order by permuting the ids, not the list
    names = ['u', 'a', 'b', 'c', 'far']
    for perm in ([1, 3, 2, 4, 5], [5, 4, 3, 2, 1], [2, 5, 1, 3, 4]):
        cs = [dict(x, card_id=f'mlyh_{i:05d}') for x, i in zip([u, a, b, c, far], perm)]
        idn = {f'mlyh_{i:05d}': n for n, i in zip(names, perm)}
        rec = build(g, [], cs).record
        assert [idn[e['card_id']] for e in rec['negatives']] == ['far']
        rounds = {idn[e['card_id']]: e.get('demotion_round', 0) for e in rec['ignores'] if e['why'].startswith('negative')}
        assert rounds == {'a': 0, 'b': 1, 'c': 2}


def test_cascade_is_seeded_by_every_demotion_rule():
    # near positive: A is 38 px from the positive point; B is 40 px from A, 76 px from the piece
    g = paint(grid(), range(300, 305), range(500, 505))
    c, p = inv(g, cx(502), ry(302), 'crosswalk')
    a = card(g, 'det', cx(540), ry(302), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00009')
    b = card(g, 'det', cx(580), ry(302), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00010')
    rec = build(g, [p], [c, a, b]).record
    got = {e['card_id']: (e['why'], e.get('demotion_round', 0)) for e in rec['ignores']}
    assert rec['negatives'] == []
    assert got['mlyh_00009'] == ('negative_near_positive', 0) and got['mlyh_00010'] == ('negative_near_unresolved', 1)
    # disc on paint: A's 30 px disc touches the paint at 25 px; B is 40 px from A and 65 px from the paint
    g = paint(grid(), [320], [525])
    a = card(g, 'det', cx(500), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00011')
    b = card(g, 'det', cx(460), ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00012')
    rec = build(g, [], [a, b]).record
    got = {e['card_id']: (e['why'], e.get('demotion_round', 0)) for e in rec['ignores']}
    assert rec['negatives'] == []
    assert got['mlyh_00011'] == ('negative_disc_on_paint', 0) and got['mlyh_00012'] == ('negative_near_unresolved', 1)


def test_demotion_margin_covers_six_place_rounding():
    # a negative 0.0500015 from a positive on raw floats can round to within 0.05; it must be demoted
    assert hl.DEMOTE_EPS >= 2e-6
    g = grid()
    neg = card(g, 'det', 0.5 + 0.0500015, ry(320), 'not_crosswalk', 'car_roof', conf=0.4, card_id='mlyh_00021')
    other = card(g, 'det', 0.5, ry(320), 'unsure', 'other', conf=0.3, card_id='mlyh_00020')
    rec = build(g, [], [neg, other]).record
    assert rec['negatives'] == []


def test_projection_match_wraps_the_seam():
    projs = [{'x': 1.0 - 1e-12, 'y': ry(320), 'feature': 'a', 'card_id': None}]
    hl.match_projections('p', projs, [{'card_id': 'mlyh_1', 'feature': 'a', 'x': 0.0, 'y': ry(320)}])
    assert projs[0]['card_id'] == 'mlyh_1'
    g = grid()
    c = card(g, 'inv', 0.0, ry(320), 'crosswalk', card_id='mlyh_1', feature='a')
    build(g, [dict(projs[0])], [c])                            # the build_pano check wraps too
