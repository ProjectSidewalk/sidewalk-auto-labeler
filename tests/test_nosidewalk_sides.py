"""The side rules of scripts/nosidewalk_sides.py (follow-up to #208 / #209).

Pins the heading rule's sign convention end to end (prepare's `lateral_sin` and the reader
`heading_side`; left of the edge's digitized direction is 'left', as in #201 and Project Sidewalk),
what the review page draws for each face (marks, map faces, names, keys, colours), how hand sides
resolve #209's unknown faces, and the arithmetic `score` reports (bands, groups, corner test,
discordance and bootstrap strata). Tests after the first four were added in fix round 1 of PR 213,
each written against a mutant that the earlier tests let survive.
"""
import json
import re

import pytest

import nosidewalk_sides as ns
import nosidewalk_zeroshot as nz

NORTH = [(-94.85, 42.84), (-94.85, 42.841)]          # digitized due north, ~111 m


def test_heading_side_sign():
    # lateral_sin > 0 means the camera-to-label ray points left of the edge's direction
    assert ns.heading_side({'lateral_sin': '0.3'}) == 'left'
    assert ns.heading_side({'lateral_sin': '-0.01'}) == 'right'


def test_side_marks_use_orientation_only():
    # A due-north street, camera facing north, label straight ahead: neither face's bearing (E, W)
    # is inside the +-55 deg context crop, the street-ahead line is at its centre, and facing the
    # digitized direction its left face (blue) is on screen-left.
    m = ns.side_marks(tangent=0.0, label_bearing=0.0, camera_heading=0.0)
    assert m['ctx'] == []
    assert m['ctx_along'] == {'x': 50.0, 'name': 'N', 'screen_left': 'left'}
    # Facing south down the same street the colours swap sides.
    assert ns.side_marks(0.0, 180.0, 180.0)['ctx_along']['screen_left'] == 'right'
    # Looking due west across it, the left (west) face is dead ahead.
    assert ns.side_marks(0.0, 270.0, 270.0)['ctx'] == [{'side': 'left', 'x': 50.0}]


def test_hand_truth_resolves_only_unknown_faces():
    faces = [{'face_uid': 'laurens:1:left', 'truth': 'unknown'},
             {'face_uid': 'laurens:1:right', 'truth': 'absent'},
             {'face_uid': 'laurens:2:left', 'truth': 'unknown'},
             {'face_uid': 'laurens:2:right', 'truth': 'absent'},
             {'face_uid': 'laurens:3:left', 'truth': 'present'}]
    labels = {'laurens:10': {'street_edge_id': '1'}, 'laurens:11': {'street_edge_id': '2'}}
    # label 10 is on street 1's left face; label 11 is on street 2's right face (already absent)
    out = ns.hand_truth(faces, labels, {'laurens:10': 'left', 'laurens:11': 'right'})
    assert out == {'laurens:1:left': 'absent', 'laurens:1:right': 'absent',
                   'laurens:2:left': 'present', 'laurens:2:right': 'absent',
                   'laurens:3:left': 'present'}


def test_hand_truth_ignores_unsure_and_refuses_other_values():
    faces = [{'face_uid': 'laurens:1:left', 'truth': 'unknown'}]
    labels = {'laurens:10': {'street_edge_id': '1'}}
    assert ns.hand_truth(faces, labels, {'laurens:10': 'unsure'}) == {'laurens:1:left': 'present'}
    with pytest.raises(ValueError):
        ns.hand_truth(faces, labels, {'laurens:10': 'maybe'})


# --- fix round 1: the sign convention end to end -------------------------------------------------
def test_prepare_lateral_matches_the_edge_frame():
    # #201's frame: a point west of a north-running edge has cross > 0 (left). A label looking west
    # from the street must therefore read 'left', one looking east 'right'.
    g = nz.EdgeGeom(NORTH)
    _, cross, tangent = g.project(42.8405, -94.8501)
    assert cross > 0
    assert ns.lateral_sin(270.0, tangent) > 0.99
    assert ns.heading_side({'lateral_sin': str(round(ns.lateral_sin(270.0, tangent), 4))}) == 'left'
    assert ns.heading_side({'lateral_sin': str(round(ns.lateral_sin(90.0, tangent), 4))}) == 'right'
    # an edge digitized south-west (tangent 225): a label due south is to its left
    assert ns.lateral_sin(180.0, 225.0) > 0


def test_heading_side_reads_the_sign_of_a_rounded_zero():
    # prepare rounds to 4 decimals: -1e-6 is written '-0.0' and must still read right; +1e-6 is '0.0'
    assert str(round(-1e-6, 4)) == '-0.0' and str(round(1e-6, 4)) == '0.0'
    assert ns.heading_side({'lateral_sin': '0.0'}) == 'left'
    assert ns.heading_side({'lateral_sin': '-0.0'}) == 'right'


# --- fix round 1: what the review page draws ---------------------------------------------------
def test_compass8_boundaries():
    assert [ns.compass8(b) for b in (0, 22.4, 22.6, 30, 210, 337.6, 359.9)] == \
        ['N', 'N', 'NE', 'NE', 'SW', 'N', 'N']


def test_side_marks_off_centre():
    # Street digitized NNE (30); label at 250 (WSW); camera heading 200 (SSW).
    m = ns.side_marks(tangent=30.0, label_bearing=250.0, camera_heading=200.0)
    # left face normal 300 is 50 deg clockwise of the label: right of the crop centre, inside +-55
    assert m['ctx'] == [{'side': 'left', 'x': 95.45}]
    # the strip is centred on the camera heading: 300 is +100 deg, 120 is -80 deg
    assert m['strip'] == [{'side': 'left', 'x': 77.78}, {'side': 'right', 'x': 27.78}]
    # looking along the street: NE (digitized direction, left face on screen-left) and SW (reversed)
    assert m['strip_along'] == [{'x': 2.78, 'name': 'NE'}, {'x': 52.78, 'name': 'SW'}]
    # only SW (-40 deg from the label) is inside the crop; looking SW the left face is on screen-right
    assert m['ctx_along'] == {'x': 13.64, 'name': 'SW', 'screen_left': 'right'}
    # The label (x = 50) is right of that line, so the page's badge for it is the screen-right one,
    # 'left' -- the heading rule's answer for this geometry (B1 of review 1: the page draws it).
    assert ns.heading_side({'lateral_sin': str(ns.lateral_sin(250.0, 30.0))}) == 'left'


def test_offset_line_left_is_west_of_a_north_edge():
    g = nz.EdgeGeom(NORTH)
    left, right = ns.offset_line(g, 7.0), ns.offset_line(g, -7.0)
    m_per_deg_lng = 111_320.0 * 0.7333          # cos(42.84 deg)
    for (lat, lng), (lat2, lng2) in zip(left, right):
        assert lng < -94.85 < lng2
        assert abs((-94.85 - lng) * m_per_deg_lng - 7.0) < 0.1
        assert abs((lng2 + 94.85) * m_per_deg_lng - 7.0) < 0.1


def test_page_item_faces_names_and_marks():
    g = nz.EdgeGeom(NORTH)
    r = {'label_id': '5', 'label_uid': 'laurens:5', 'street_edge_id': '1', 'tags': '', 'geometry': 'ok',
         'tangent_deg': '0.0', 'bearing_deg': '270.0', 'cam_lat': '42.8405', 'cam_lng': '-94.85'}
    it = ns.page_item(r, g, camera_heading=270.0)
    assert (it['left_name'], it['right_name']) == ('W', 'E')
    assert all(lng < -94.85 for _, lng in it['left']) and all(lng > -94.85 for _, lng in it['right'])
    assert it['ray'][1][1] < it['cam'][1]                    # the viewing line points west
    assert it['marks']['ctx'] == [{'side': 'left', 'x': 50.0}]
    # no camera heading: no marks rather than a crash (review 1 N5)
    assert ns.page_item(r, g, camera_heading=None)['marks']['ctx'] == []


def test_page_keeps_blue_left_and_orange_right():
    P = ns.PAGE
    assert ("if (ev.key === '1') rate('left'); else if (ev.key === '2') rate('right'); "
            "else if (ev.key === '3') rate('unsure');") in P
    assert 'id="c-left" data-v="left">1 &middot; Blue face' in P
    assert 'id="c-right" data-v="right">2 &middot; Orange face' in P
    assert '.mark.left { border-color: #2b8cf0; }' in P and '.mark.right { border-color: #ff8c00; }' in P
    assert '.edge.left { background: #2b8cf0;' in P and '.edge.right { background: #ff8c00;' in P
    assert "L.polyline(it.left, {color: '#2b8cf0'" in P and "L.polyline(it.right, {color: '#ff8c00'" in P
    assert P.count("=== 'left' ? 'blue side' : 'orange side'") == 2


# --- fix round 1: score ------------------------------------------------------------------------
def _lab(uid, lateral, cross, stored='', pano='p', street='10', other=''):
    return {'label_uid': uid, 'stored_side': stored, 'lateral_sin': lateral, 'cam_cross_m': cross,
            'pano_id': pano, 'street_edge_id': street, 'other_edge_m': other}


LABELS = {r['label_uid']: r for r in [
    _lab('laurens:1', '0.5', '-5.0', pano='p1'),                    # left, 4-8 m (by |offset|)
    _lab('laurens:2', '-0.5', '4.0', pano='p1', other='3.0'),       # right, 4-8 m (edge), at a corner
    _lab('laurens:3', '0.2', '1.0', pano='p2', other='2.0'),        # rated unsure
    _lab('laurens:6', '0.3', '-0.5', pano='p3', street='11', other='0.4'),   # left, corner
    _lab('laurens:7', '-0.3', '2.0', pano='p3', street='11'),       # right
    _lab('laurens:8', '-0.3', '2.0', pano='p3', street='12'),       # right; same camera, another street
    _lab('laurens:4', '0.1', '-9.0', stored='left'),
    _lab('laurens:5', '0.1', '2.0', stored='right')]}
VERDICTS = {'laurens:1': 'left', 'laurens:2': 'left', 'laurens:3': 'unsure',
            'laurens:6': 'left', 'laurens:7': 'right', 'laurens:8': 'right'}


def test_rule_agreement_on_synthetic_labels():
    rule = ns.rule_agreement(LABELS, VERDICTS)
    assert (rule['hand_n_rated'], rule['hand_n_decided'], rule['hand_n_unsure']) == (6, 5, 1)
    assert rule['heading_agrees_with_hand'] == 4
    assert rule['heading_disagrees_with_hand'] == ['laurens:2']
    assert (rule['stored_n'], rule['heading_agrees_with_stored']) == (2, 1)
    assert rule['by_camera_offset'] == {'camera_0_4m': {'hand': [3, 3], 'stored': [0, 1]},
                                        'camera_4_8m': {'hand': [1, 2], 'stored': [0, 0]},
                                        'camera_8m_plus': {'hand': [0, 0], 'stored': [1, 1]}}
    # a group is one camera on one street: (p1, 10) answered left twice; (p3, 11) got left and
    # right; (p3, 12) is a group of its own
    assert rule['camera_street_groups'] == {'n': 3, 'n_mixed': 1}
    assert rule['corner_test']['misses_flagged'] == ['laurens:2']
    assert rule['corner_test']['agreements_flagged'] == 1


@pytest.mark.parametrize('verdicts', [
    {k: v for k, v in VERDICTS.items() if k != 'laurens:8'},       # one sideless label unrated
    dict(VERDICTS, **{'laurens:4': 'left'}),                        # a sided label rated
    dict(VERDICTS, **{'laurens:7': 'maybe'})])                      # not a verdict value
def test_rule_agreement_refuses_bad_verdicts(verdicts):
    with pytest.raises(SystemExit):
        ns.rule_agreement(LABELS, verdicts)


def _faces():
    rows = []
    for street, (tl, tr), pattern in ((1, ('absent', 'present'), 'AP'),
                                      (2, ('unknown', 'present'), 'PU'),
                                      (3, ('absent', 'absent'), 'AA')):
        for side, t in (('left', tl), ('right', tr)):
            rows.append({'face_uid': f'laurens:{street}:{side}', 'street_edge_id': str(street),
                         'street_side': side, 'truth': t, 'pattern': pattern, 'score_mly': '0.5'})
    return rows


def test_face_rows_discordance_and_strata():
    labels = {'laurens:10': {'street_edge_id': '2'}}
    rows = ns.face_rows(_faces(), labels, {'laurens:10': 'left'}, ('mly',))
    disc = {(r['street_edge_id'], r['street_side']): (r['disc_truth'], r['disc_truth_hand']) for r in rows}
    assert disc == {(1, 'left'): (True, True), (1, 'right'): (True, True),
                    (2, 'left'): (False, True), (2, 'right'): (False, True),
                    (3, 'left'): (False, False), (3, 'right'): (False, False)}
    assert rows[0]['score_mly'] == 0.5
    # #209's strata for each truth: street 2 is discordant only once the hand sides resolve it
    st = {t: {r['street_edge_id']: r['stratum'] for r in ns.stratified(rows, t)} for t in ns.TRUTH_KEYS}
    assert st == {'truth': {1: 'D', 2: 'O', 3: 'O'}, 'truth_hand': {1: 'D', 2: 'D', 3: 'O'}}


def test_face_rows_refuses_a_truth_that_disagrees_with_209s_pattern():
    faces = _faces()
    faces[4]['pattern'] = faces[5]['pattern'] = 'AP'                # street 3 is absent / absent
    with pytest.raises(SystemExit):
        ns.face_rows(faces, {}, {}, ('mly',))


def test_other_edge_m_ignores_edges_met_only_at_a_node():
    geoms = {1: nz.EdgeGeom(NORTH),
             2: nz.EdgeGeom([(-94.85, 42.84), (-94.851, 42.84)]),           # meets edge 1 at its south node
             3: nz.EdgeGeom([(-94.851, 42.8406), (-94.849, 42.8406)])}      # crosses it ~67 m north of the node
    # camera ~5.5 m north of the node, just east of edge 1: edge 2's nearest point is the node itself
    d = ns.other_edge_m(geoms, 1, 42.84005, -94.84999)
    assert 58 < d < 64                                               # edge 3, not edge 2 (~5.6 m) or edge 1
    assert ns.other_edge_m({1: geoms[1]}, 1, 42.84005, -94.84999) is None


def test_overlay_side_is_the_heading_rule():
    # B1 of review 1: the side the page's marks imply is the rule's side, here on three geometries
    assert ns.overlay_side({'tangent_deg': '30', 'bearing_deg': '250'}, 200.0) == ('left', 'both')
    assert ns.overlay_side({'tangent_deg': '0', 'bearing_deg': '270'}, 270.0) == ('left', 'mark')
    assert ns.overlay_side({'tangent_deg': '0', 'bearing_deg': '10'}, 0.0) == ('right', 'along')
    assert ns.heading_side({'lateral_sin': str(ns.lateral_sin(10.0, 0.0))}) == 'right'


def test_blind_page_carries_nothing_derived_from_heading_or_bearing():
    """The blind re-rate page (after review 1's B1): no marks, no viewing ray, no PS link, ticks covered,
    its own saved verdicts, and a sample fixed by the seed."""
    marks = {'ctx': [{'side': 'left', 'x': 40.0}], 'strip': [{'side': 'right', 'x': 10.0}],
             'ctx_along': {'x': 60.0, 'name': 'N', 'screen_left': 'left'}, 'strip_along': [{'x': 5.0, 'name': 'S'}]}
    items = [{'id': i, 'uid': f'laurens:{i}', 'street': 1, 'tags': '', 'cam': [42.0, -95.0],
              'ray': [[42.0, -95.0], [42.001, -95.0]], 'line': [], 'left': [], 'right': [],
              'left_name': 'W', 'right_name': 'E', 'marks': marks} for i in range(1, 21)]
    html, sample = ns.blind_page(items, 'https://example.org', 8, 7)
    assert sample == ns.blind_page(items, 'https://example.org', 8, 7)[1]
    assert len(set(sample)) == 8 and sample != sorted(sample)
    shown = json.loads(re.search(r'const ITEMS = (\[.*?\]);\n', html).group(1))
    assert [it['id'] for it in shown] == sample
    assert all(it['ray'] is None and not it['marks']['ctx'] and not it['marks']['strip']
               and it['marks']['ctx_along'] is None and not it['marks']['strip_along'] for it in shown)
    assert 'Open in Project Sidewalk' not in html and 'it.ray' not in html
    assert 'tickmask' in html and "_blind_7';" in html and 'side_verdicts_blind.json' in html


def test_blind_agreement_checks_the_draw_and_counts():
    """score's blind block: the exported sample must be page --blind's seeded draw, every sampled label
    rated, and agreement counted over left/right only (Wilson interval, disagreements listed)."""
    import random
    labels = {f'laurens:{i}': {'stored_side': '', 'lateral_sin': '0.5' if i % 2 else '-0.5'} for i in range(1, 31)}
    labels['laurens:99'] = {'stored_side': 'left', 'lateral_sin': '0.5'}          # sided: never sampled
    sample = [f'laurens:{i}' for i in random.Random(3).sample(list(range(1, 31)), 6)]
    rule = {u: ('left' if float(labels[u]['lateral_sin']) > 0 else 'right') for u in sample}
    v = dict(rule)
    flip = sample[0]
    v[flip] = 'right' if rule[flip] == 'left' else 'left'
    v[sample[1]] = 'unsure'
    blind = {'seed': 3, 'exported': 'x', 'sample': sample, 'verdicts': v}
    out = ns.blind_agreement(labels, blind, dict(rule))
    assert (out['n_decided'], out['n_unsure'], out['heading_agrees']) == (5, 1, 4)
    assert out['wilson95'] == ns.wilson95(4, 5) and out['wilson95'][0] < 0.8 < out['wilson95'][1]
    assert [d['label'] for d in out['disagreements']] == [flip] and out['agrees_with_marked_rating'] == 4
    with pytest.raises(SystemExit):
        ns.blind_agreement(labels, dict(blind, sample=sample[::-1]), rule)
    with pytest.raises(SystemExit):
        ns.blind_agreement(labels, dict(blind, verdicts={u: x for u, x in v.items() if u != flip}), rule)


def test_second_look_page_and_score_block():
    """The second look: those labels only, no marks or ray, the PS link and compass kept, its own saved
    verdicts; score requires it to rate exactly the blind disagreements and keeps it apart."""
    marks = {'ctx': [{'side': 'left', 'x': 40.0}], 'strip': [], 'ctx_along': None, 'strip_along': []}
    items = [{'id': i, 'uid': f'laurens:{i}', 'street': 1, 'tags': '', 'cam': [42.0, -95.0],
              'ray': [[42.0, -95.0], [42.001, -95.0]], 'line': [], 'left': [], 'right': [],
              'left_name': 'W', 'right_name': 'E', 'marks': marks} for i in range(1, 6)]
    html = ns.second_look_page(items, 'https://example.org', [4, 2])
    shown = json.loads(re.search(r'const ITEMS = (\[.*?\]);\n', html).group(1))
    assert [it['id'] for it in shown] == [4, 2]
    assert all(it['ray'] is None and not it['marks']['ctx'] for it in shown)
    assert 'Open in Project Sidewalk' in html and 'it.ray' not in html and 'tickmask' not in html
    assert "_adjudicate';" in html and 'side_verdicts_adjudicate.json' in html
    with pytest.raises(SystemExit):
        ns.second_look_page(items, 'https://example.org', [9])
    labels = {'laurens:4': {'lateral_sin': '0.5'}, 'laurens:2': {'lateral_sin': '-0.5'}}
    blind = {'disagreements': [{'label': 'laurens:4'}, {'label': 'laurens:2'}]}
    out = ns.second_look(labels, blind, {'exported': 'x', 'verdicts': {'laurens:4': 'left', 'laurens:2': 'left'}})
    assert out['agrees_with_rule'] == 1 and out['labels']['laurens:2'] == {'second_look': 'left', 'heading_rule': 'right'}
    with pytest.raises(SystemExit):
        ns.second_look(labels, blind, {'exported': 'x', 'verdicts': {'laurens:4': 'left'}})
