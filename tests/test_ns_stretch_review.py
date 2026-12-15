"""NoSidewalk stretch review sheet (#220, docs/nosidewalk-review-sheet-design.md section 13).

What the score consumes, and the mistakes already made on the artifact page: photos aimed off the
stretch, photos numbered out of display order, a band drawn off the frame. No imagery from the store,
no network, no remote host. Each test names the mutation it kills.
"""
import json
import math
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

import ground_grid as gg
import side_intervals as si
import ns_stretch_render as rr
import ns_stretch_review as R
import review_sheet

LAT0, LNG0 = 40.0, -83.0


def street(length_m=120.0):
    """One straight street running east from (LAT0, LNG0): left of travel is north."""
    lng1 = LNG0 + length_m / (111320.0 * math.cos(math.radians(LAT0)))
    return {1: {'coords': [(LNG0, LAT0), (lng1, LAT0)], 'status': 'open'}}


def at(streets, s, d, edge=1):
    ref = gg.RefSegments({edge: [(lat, lng) for lng, lat in streets[edge]['coords']]})
    return si.point_at(ref, edge, s, d)


def pano(pid, streets, s, d, heading=90.0):
    lat, lng = at(streets, s, d)
    return {'pano_id': pid, 'lat': lat, 'lng': lng, 'camera_heading': heading}


def key_card(side, s0=20.0, s1=44.0, views=()):
    return {'street_edge_id': 1, 'street_side': side, 'stretch': {'s0': s0, 's1': s1},
            'views': [{'pano_id': v} for v in views], 'group': 'D1', 'face_uid': 'columbus:1:' + side}


# --- geometry: the render worker and the marks ------------------------------------------------

def test_bearing_lands_on_the_predicted_crop_pixel_and_pannellum_yaw():
    """A dot painted in a synthetic equirect at a ground point's direction (pano heading 250) lands where
    the marks' projection puts it in the worker's crop, and the look-around yaw (bearing minus the pano's
    heading, Pannellum's own convention) is the dot's angle from the centre column.
    Kills: heading_rel = bearing + heading, a mirrored right axis, a pitch of the wrong sign, a yaw counted
    from the image's left edge."""
    W, H = 2048, 1024
    heading, cam = 250.0, (0.0, 0.0)
    target = (-6.0, 3.5, 0.0)                         # a ground point, ENU metres from the camera
    b_target = R.bearing_deg(target[0], target[1])
    view_bearing = R.norm180(b_target + 17.0) % 360   # aimed a little off it, so it lands off-centre
    rel = R.norm180(b_target - heading)
    elev = math.degrees(math.atan2(-R.CAMERA_HEIGHT, math.hypot(target[0], target[1])))
    xn, yn = (0.5 + rel / 360.0) % 1.0, 0.5 - elev / 180.0
    img = np.zeros((H, W, 3), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    img[(xx + 0.5 - xn * W) ** 2 + (yy + 0.5 - yn * H) ** 2 <= 9] = 255
    size = 384
    crop = rr.render_crop(img, R.norm180(view_bearing - heading), R.CROP_PITCH, size, R.CROP_FOV)
    ys, xs = np.nonzero(crop[..., 0] > 128)
    assert len(xs) > 3
    got = np.array([(xs.mean() + 0.5) / size * 100, (ys.mean() + 0.5) / size * 100])
    want = R.cam_to_pct(R.to_camera(cam, view_bearing, [target]), size=size)[0]
    assert np.abs(got - want).max() < 0.6, (got, want)
    assert abs(R.norm180((xn - 0.5) * 360.0 - rel)) < 1e-9          # Pannellum yaw = bearing - heading


def test_plumb_line_does_not_move_with_camera_height():
    """A gate's post projects onto one image line whatever the camera height: height slides marks along
    their line of sight only. On the view axis that line is the centre column.
    Kills: height mixed into the horizontal axes of to_camera."""
    for post_en, vb in (((3.0, 10.0), 30.0), ((0.0, 9.0), 0.0)):
        pts = []
        for h in (2.0, 2.6, 3.2):
            c = R.to_camera((0, 0), vb, [(post_en[0], post_en[1], 0.0), (post_en[0], post_en[1], R.POST_H)], h)
            pts += list(R.cam_to_pct(c))
        p = np.array(pts)
        d = p[1:] - p[0]
        cross = d[:, 0] * d[-1, 1] - d[:, 1] * d[-1, 0]
        assert np.abs(cross).max() < 1e-6
        if post_en[0] == 0.0:
            assert np.allclose(p[:, 0], 50.0)


def test_gate_line_with_an_end_behind_the_camera_is_clipped_not_flipped():
    """A ground line to the camera's right that runs behind it is cut at the near plane: every point drawn
    stays on the right. Projecting the behind end, as joining projected end points would, lands it on the
    left. Kills: projecting end points and joining them."""
    a, b = (3.0, 6.0, 0.0), (3.0, -6.0, 0.0)          # to the right, from in front to behind
    m = R.segment_mark((0, 0), 0.0, a, b, 'line')
    assert m is not None and all(x > 50 for x, _ in m['points'])
    naive = R.to_camera((0, 0), 0.0, [b])
    assert naive[0, 2] < 0
    with np.errstate(all='ignore'):
        assert R.cam_to_pct(naive)[0, 0] < 50             # the flip the clip prevents
    assert R.segment_mark((0, 0), 0.0, (3.0, -6.0, 0.0), (-3.0, -6.0, 0.0), 'line') is None
    assert R.clip_segment([0, 0, -1], [0, 0, -2]) is None


# --- order, names, aim ---------------------------------------------------------------------------

@pytest.mark.parametrize('side', ['left', 'right'])
def test_order_names_and_aim(side):
    """A is s0 on a left side and s1 on a right side; photos run from A to B and their numbers are the
    display order (problem 2); every aim point lies on its photo's vertical centre line (problem 3).
    Kills: stations always in increasing s, numbers assigned before reordering, a side-average heading."""
    st = street()
    panos = [pano(f'p{i}', st, s, 0.5) for i, s in enumerate((18.0, 27.0, 36.0, 45.0))]
    card = R.plan_card('c001', key_card(side), st, panos, set())
    sg = R.SIDES[side]
    assert (card['s_a'], card['s_b']) == ((20.0, 44.0) if side == 'left' else (44.0, 20.0))
    stations = [p['station'] for p in card['photos']]
    assert stations == sorted(stations, reverse=(side == 'right'))
    page = R.page_card(card, 1, 1)
    assert [p['k'] for p in page['photos']] == list(range(1, len(stations) + 1))
    assert [p['img'] for p in page['photos']] == [f'img/c001_{k}.jpg' for k in range(1, len(stations) + 1)]
    for ph in card['photos_out']:
        aim = (*ph['aim_en'], 0.0)
        x, _ = R.cam_to_pct(R.to_camera(ph['cam_en'], ph['view_bearing'], [aim]))[0]
        assert abs(x - 50.0) < 1e-6
        assert sg * ph['aim_d'] >= R.D_AIM
    assert page['photos'][0]['caption'].startswith(f'Aimed {round(abs(stations[0] - card["s_a"]))} m after A')


# --- the camera rule, on a toy street -------------------------------------------------------------

def C(s, key, model=False):
    return {'s': s, 'key': key, 'model': model}


def test_camera_rule_on_a_toy_street():
    """Cameras at 10 and 22 m, aim points at 4, 10 and 16 m: 10, 10, 22 (design section 13). The model
    pano preference; a first photo from beyond 12 m (the fallback); the 30 m cap; the 4 m side limit; a
    pano inside a junction. Kills: nearest-per-aim-point without the pair order, a cap on the fallback's
    along-street distance, a junction pano dropped, the side limit on the wrong side."""
    near = lambda j, i: 5.0  # noqa: E731
    assert R.pick_cameras([4.0, 10.0, 16.0], [C(10.0, 'a'), C(22.0, 'b')], near) == [
        (0, 'fallback'), (0, 'pair'), (1, 'pair')]
    # model preference: 2 m away beats 1 m away
    assert R.pick_cameras([11.0], [C(9.0, 'm', True), C(12.0, 'x')], near) == [(0, 'pair')]
    assert R.pick_cameras([11.0], [C(9.0, 'm', False), C(12.0, 'x')], near) == [(1, 'pair')]
    # beyond 12 m along the street: the fallback, within 30 m straight line, else none
    assert R.pick_cameras([4.0], [C(25.0, 'far')], lambda j, i: 22.0) == [(0, 'fallback')]
    assert R.pick_cameras([4.0], [C(25.0, 'far')], lambda j, i: 30.5) == [(None, None)]
    # candidates: 4 m toward the rated side at most (either side sign), any distance away from it
    assert R.candidate_ok(10, 4.0, 4.0, 99, 50, +1) and not R.candidate_ok(10, 4.5, 4.5, 99, 50, +1)
    assert R.candidate_ok(10, -9.0, 9.0, 99, 50, +1) and not R.candidate_ok(10, -4.5, 4.5, 99, 50, -1)
    # a pano in a junction (near both streets) counts; one 5 m nearer to the cross street does not
    assert R.candidate_ok(10, 1.0, 4.0, 2.0, 50, +1) and not R.candidate_ok(10, 1.0, 6.0, 1.0, 50, +1)
    # off the segment's ends, or beyond 10 m of it: no
    assert not R.candidate_ok(0.0, 1.0, 1.0, 99, 50, +1) and not R.candidate_ok(10, 1.0, 10.5, 99, 50, +1)


def test_a_missing_photo_and_gates_are_flagged():
    """An aim point with no candidate within 30 m gets no photo, its number is skipped (display order is
    still 1..n), and the card is flagged; a gate seen only from beyond 8 m flags gate_far.
    Kills: a photo slot left with no image, flags computed from the wrong gate distance."""
    st = street(200.0)
    panos = [pano('p0', st, 22.0, 0.0)]
    card = R.plan_card('c001', key_card('left', 20.0, 80.0), st, panos, set())
    assert 'photo_missing' in card['flags'] and 'gate_missing' in card['flags']
    page = R.page_card(card, 1, 1)
    assert [p['k'] for p in page['photos']] == list(range(1, len(page['photos']) + 1))
    assert page['notice']
    card = R.plan_card('c002', key_card('left', 20.0, 30.0), st, [pano('q', st, 39.0, 0.0)], set())
    assert card['gates_seen']['B'] and min(card['gates_seen']['B']) == pytest.approx(9.0, abs=0.01)
    assert 'gate_far' in card['flags']


# --- the rubric -----------------------------------------------------------------------------------

def test_rubric_gives_exactly_one_answer_and_its_yardstick():
    """Rubric v1's three clauses partition every stretch (rubric_verdict asserts it internally, over
    random stretches here); short pieces and the 2 m beside each gate are ignored; the yardstick is 5 m,
    or a third of a shorter stretch, to the metre. Kills: a stretch with nothing left read as present or
    missing_all, the gate zone ignored, the yardstick not rounded."""
    rng = random.Random(220)
    seen = set()
    for _ in range(3000):
        pieces = [(rng.choice(['sidewalk', 'missing']), rng.uniform(0.2, 15.0)) for _ in range(rng.randint(1, 6))]
        L = sum(x for _, x in pieces)
        seen.add(R.rubric_verdict(pieces, R.yardstick(L)))
    assert seen == {'present', 'missing_part', 'missing_all'}
    assert R.rubric_verdict([('sidewalk', 30)], 5) == 'present'
    assert R.rubric_verdict([('missing', 30)], 5) == 'missing_all'
    assert R.rubric_verdict([('sidewalk', 15), ('missing', 15)], 5) == 'missing_part'
    assert R.rubric_verdict([('sidewalk', 4), ('missing', 4)], 5) == 'missing_part'    # nothing left
    assert R.rubric_verdict([('missing', 3), ('sidewalk', 24)], 2) == 'present'        # within 2 m of A + short
    assert R.rubric_verdict([('sidewalk', 12), ('missing', 4), ('sidewalk', 12)], 5) == 'present'
    assert [R.yardstick(x) for x in (30, 15, 14, 10, 7.4)] == [5, 5, 5, 3, 2]
    assert 'exactly one of 1, 2 and 3' in R.RUBRIC and R.RUBRIC_SHA256 == review_sheet.hashlib.sha256(
        R.RUBRIC.encode()).hexdigest()


# --- blindness, privacy, bundle -------------------------------------------------------------------

def test_page_data_is_allow_listed_and_blind(tmp_path):
    """cards.json holds only allow-listed fields and no group, face id or pano id; check_private refuses a
    text that has one; the default bundle is git-ignored and a tracked path is refused.
    Kills: the key's fields copied onto the page, a pano id used as an image or panorama name, plan writing
    a bundle git would commit."""
    st = street()
    panos = [pano('PANOsecret1', st, 25.0, 0.5), pano('PANOsecret2', st, 38.0, -1.0)]
    card = R.plan_card('c007', key_card('right', views=['PANOsecret1']), st, panos, {'PANOsecret1'})
    page = R.page_card(card, 7, 98)
    text = json.dumps(page)
    assert set(page) <= R.CARD_KEYS and all(set(p) <= R.PHOTO_KEYS for p in page['photos'])
    for bad in ('PANOsecret', 'D1', 'columbus:', 'group', 'face_uid', 'street_edge'):
        assert bad not in text, bad
    assert page['photos'][0]['pano'] == 'c007_1'
    with pytest.raises(SystemExit):
        R.check_private(text + 'PANOsecret2', {'PANOsecret2'}, 'x')
    with pytest.raises(SystemExit):
        R.check_private('{"group": "D1"}', set(), 'x')
    assert R.bundle_is_safe(R.DEFAULT_BUNDLE)[0] and R.bundle_is_safe(R.PRACTICE_BUNDLE)[0]
    assert not R.bundle_is_safe(R.REPO_ROOT / 'docs' / 'ns_bundle_here')[0]
    assert R.bundle_is_safe(tmp_path / 'b')[0]                           # outside the repo


# --- bind, page, score ----------------------------------------------------------------------------

META = {'rater': 'jonf', 'rubric_version': 1, 'rubric_sha256': R.RUBRIC_SHA256, 'cards_sha256': 'c' * 64,
        'images_sha256': 'i' * 64, 'tool_commit': 'abc'}


def test_bind_hashes_the_rater_rubric_cards_and_images():
    """The items hash (and so the storage key and export) changes with the rater, the rubric, cards.json
    and images.sha256, and with nothing else. Kills: a field left out of the bind, the commit in it (a
    page rebuilt after a doc commit would lose its ratings)."""
    ids = ['c001', 'c002']
    base = review_sheet.items_sha(ids, R.bind_for(META))
    for k in ('rater', 'rubric_sha256', 'cards_sha256', 'images_sha256'):
        assert review_sheet.items_sha(ids, R.bind_for(dict(META, **{k: 'x'}))) != base, k
    assert review_sheet.items_sha(ids, R.bind_for(dict(META, tool_commit='def'))) == base
    assert base != review_sheet.items_sha(ids)


def toy_bundle(tmp_path, practice=False, verdicts=None, meta=None, interim_cards=()):
    """A bundle with a key of 4 groups, build.json with a page for jonf, and an export."""
    groups = {**{f'c{i:03d}': 'D1' for i in range(1, 11)}, **{f'c{i:03d}': 'C1' for i in range(11, 16)},
              **{f'c{i:03d}': 'C2' for i in range(16, 21)}, 'c021': 'D2'}
    key = {'seed': 1, 'cards': {c: {'group': g, 'face_uid': f'columbus:{i}:left', 'views': [{'pano_id': f'P{i}'}]}
                                for i, (c, g) in enumerate(sorted(groups.items()))}}
    (tmp_path / 'cards_key.json').write_text(json.dumps(key), encoding='utf-8')
    ids = sorted(groups)
    page = {'page_commit': 'abc', 'items_sha256_16': review_sheet.items_sha(ids, R.bind_for(META)),
            'export_meta': META}
    build = {'sheet': R.SHEET, 'practice': practice, 'cards_sha256': 'c' * 64,
             'inputs': {'key': {'sha256': R.sha256_file(tmp_path / 'cards_key.json')}},
             'rubric': {'sha256': R.RUBRIC_SHA256}, 'render': {'images_sha256': 'i' * 64},
             'seen_before': ['c001', 'c002'], 'flags': {'c003': ['gate_far'], 'c016': ['gate_missing']},
             'pages': {'jonf': page}}
    (tmp_path / 'build.json').write_text(json.dumps(build), encoding='utf-8')
    if verdicts is None:
        verdicts = {**{f'c{i:03d}': 'missing_part' for i in range(1, 9)}, 'c009': 'present', 'c010': 'cant_tell',
                    **{f'c{i:03d}': 'missing_all' for i in range(11, 15)}, 'c015': 'present',
                    **{f'c{i:03d}': 'present' for i in range(16, 20)}, 'c020': 'missing_part', 'c021': 'present'}
        for c in interim_cards:
            verdicts[c] = None
    export = {'sheet': R.SHEET, 'items_sha256_16': page['items_sha256_16'], 'exported_at': 'T',
              'image_adjustments': {}, 'review_notes': {'summary': ''}, 'verdicts': verdicts,
              'cards': {c: {'verdict': v, 'note': '', 'looked_around': False} for c, v in verdicts.items()},
              'meta': meta or META}
    (tmp_path / 'verdicts__jonf.json').write_text(json.dumps(export), encoding='utf-8')
    return NS(bundle=str(tmp_path), rater='jonf', verdicts=None, interim=False)


def test_score_reproduces_b1s_rule_on_a_toy_export(tmp_path, monkeypatch):
    """Missing share excludes can't tell; Wilson 95% bounds; the three-way D1 reading; the calibration
    flags; the seen-before and flagged-card shares leave out the right cards. Kills: can't tell in the
    denominator, a normal-approximation interval, calibration on the wrong group or threshold."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    monkeypatch.setattr(R, 'DEFAULT_BUNDLE', tmp_path)          # only the main bundle publishes
    R.cmd_score(toy_bundle(tmp_path))
    s = json.loads((tmp_path / 'score.json').read_text(encoding='utf-8'))
    d1 = s['groups']['D1']
    assert (d1['missing'], d1['rated_present_or_missing'], d1['cant_tell']) == (8, 9, 1)
    lo, hi = R.wilson(8, 9)
    assert d1['missing_share'] == round(8 / 9, 4) and d1['wilson95'] == [round(lo, 4), round(hi, 4)]
    assert R.wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)          # textbook value
    assert lo > 0.5 and s['b1']['reading'].startswith('D1 sides are correct detections')   # 8 of 9: lower 0.565
    assert s['groups']['C1']['missing_share'] == 0.8 and s['groups']['C2']['missing_share'] == 0.2
    assert s['b1']['calibration']['unreliable'] is False
    wo = s['descriptive']['without_seen_before']['groups']['D1']
    assert wo['cards'] == 8 and wo['missing'] == 6
    wf = s['descriptive']['without_flagged_cards']['groups']
    assert wf['D1']['cards'] == 9 and wf['C2']['cards'] == 4
    assert s['descriptive']['cant_tell_per_group']['D1'] == 1
    assert (tmp_path / 'pub' / 'score.json').exists()
    # the three-way reading and calibration on hand-made shares
    assert R.b1_reading({'D1': {'wilson95': [0.51, 0.9]}})['reading'].startswith('D1 sides are correct')
    assert R.b1_reading({'D1': {'wilson95': [0.1, 0.49]}})['reading'].startswith('D1 sides are real false')
    assert R.b1_reading({'D1': {'wilson95': [0.3, 0.7]}, 'C1': {'missing_share': 0.69}})['calibration']['unreliable']
    assert R.b1_reading({'D1': {'wilson95': [0.3, 0.7]}, 'C2': {'missing_share': 0.31}})['calibration']['unreliable']


def test_score_refuses_practice_wrong_meta_and_undecided(tmp_path, monkeypatch):
    """score refuses a practice bundle, an export whose meta or items hash differs from build.json's
    page, and undecided cards without --interim (which it then scores, unpublished).
    Kills: practice ratings scored, a page built on other images scored, a partial file read as final."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    for i, (kw, msg) in enumerate(((dict(practice=True), 'practice'), (dict(meta=dict(META, images_sha256='j' * 64)), 'meta'),
                                   (dict(interim_cards=['c005']), 'undecided'))):
        d = tmp_path / str(i)
        d.mkdir()
        with pytest.raises(SystemExit, match=msg):
            R.cmd_score(toy_bundle(d, **kw))
    d = tmp_path / 'x'
    d.mkdir()
    monkeypatch.setattr(R, 'DEFAULT_BUNDLE', d)          # the main bundle: a final score would publish
    a = toy_bundle(d, interim_cards=['c005'])
    a.interim = True
    R.cmd_score(a)
    assert json.loads((d / 'score_interim.json').read_text(encoding='utf-8'))['undecided'] == 1
    assert not (tmp_path / 'pub').exists()
    d = tmp_path / 'y'
    d.mkdir()
    a = toy_bundle(d)
    v = json.loads((d / 'verdicts__jonf.json').read_text(encoding='utf-8'))
    v['items_sha256_16'] = '0' * 16
    (d / 'verdicts__jonf.json').write_text(json.dumps(v), encoding='utf-8')
    with pytest.raises(SystemExit, match='items hash'):
        R.cmd_score(a)


# --- the render worker ----------------------------------------------------------------------------

def test_render_worker_is_byte_identical_to_the_repo():
    """ns_stretch_render (standalone, for recycle) crops and preps a panorama to the same arrays and JPEG
    bytes as panorama.normalize_image and footway_segmentation's tile geometry, at the sheet's geometry, on
    a synthetic panorama wider than 2:1 (so the crop step runs). Kills: any drift in the vendored copy."""
    rng = np.random.default_rng(7)
    img = Image.fromarray(rng.integers(0, 256, (128, 260, 3), dtype=np.uint8)).resize((1040, 512), Image.NEAREST)
    assert R.selftest(img) == 4
    jobs = {'version': 1, 'geometry': {}, 'panos': [{'pano_id': 'x', 'crops': [{'name': 'c1_1'}], 'equirects': ['c1_1']}]}
    import os
    assert rr.outputs(jobs['panos'][0], 'o') == [os.path.join('o', 'img', 'c1_1.jpg'), os.path.join('o', 'equirect', 'c1_1.jpg')]


# --- review 1 (PR 236): the lines S5 found unpinned --------------------------------------------------

def test_doctests_run():
    """The docstring examples of the sheet and the page module stay true (pytest does not collect them
    by itself; review 1 N2). Kills: aim_stations without its end inset, among others."""
    import doctest
    for mod in (R, review_sheet):
        r = doctest.testmod(mod)
        assert r.attempted > 0 and r.failed == 0, mod.__name__


def test_aim_stations_inset_and_count():
    """n = clamp(1 + ceil(L / 12), 2, 5) aim points, from e = min(4 m, L / 4) inside each end.
    Kills: no end inset, a fixed count."""
    assert R.aim_stations(0.0, 21.0) == [4.0, 10.5, 17.0]
    assert R.aim_stations(10.0, 18.0) == [12.0, 16.0]                     # L 8: e = 2, n = 2
    assert R.aim_stations(10.0, 70.0) == [14.0, 27.0, 40.0, 53.0, 66.0]   # L 60: n capped at 5
    assert len(R.aim_stations(0.0, 30.0)) == 4                            # 1 + ceil(2.5)


@pytest.mark.parametrize('side,heading', [('left', 70.0), ('right', 200.0)])
def test_crop_heading_yaw_and_pins_are_bearing_minus_pano_heading(side, heading):
    """For a pano whose centre column faces ``heading``, a compass bearing b sits at b - heading in the
    pano: the crop's heading_rel, the look-around's yaw and each gate pin's yaw are that, recomputed here
    from the camera, aim and gate positions. A dot painted in a synthetic pano at the aim point's direction
    lands on the crop's centre column. Kills: heading_rel = bearing + heading, the yaw's sign flipped, a pin
    yaw of bearing + heading."""
    st = street()
    panos = [pano(f'p{i}', st, s, 0.5 if side == 'left' else -0.5, heading) for i, s in enumerate((18.0, 30.0, 42.0))]
    card = R.plan_card('c001', key_card(side), st, panos, set())
    page = R.page_card(card, 1, 1)
    g, sg = card['geom'], card['side_sign']
    for ph, out in zip(card['photos_out'], page['photos']):
        vb = math.degrees(math.atan2(ph['aim_en'][0] - ph['cam_en'][0], ph['aim_en'][1] - ph['cam_en'][1]))
        rel = (vb - heading + 180.0) % 360.0 - 180.0
        assert ph['heading_rel'] == pytest.approx(rel, abs=1e-9)
        assert out['yaw'] == pytest.approx(rel, abs=0.006)
        for pin, s_gate in zip(out['pins'], (card['s_a'], card['s_b'])):
            foot = g.xy(s_gate, sg * R.D_AIM)
            pb = math.degrees(math.atan2(foot[0] - ph['cam_en'][0], foot[1] - ph['cam_en'][1]))
            assert pin['yaw'] == pytest.approx((pb - heading + 180.0) % 360.0 - 180.0, abs=0.006)
    ph = card['photos_out'][0]
    W, H = 1024, 512
    xn = (0.5 + R.norm180(R.bearing_deg(ph['aim_en'][0] - ph['cam_en'][0], ph['aim_en'][1] - ph['cam_en'][1])
                          - heading) / 360.0) % 1.0
    img = np.zeros((H, W, 3), np.uint8)
    img[:, int(xn * W) - 1:int(xn * W) + 2] = 255                       # a vertical stripe at the aim's bearing
    crop = rr.render_crop(img, ph['heading_rel'], R.CROP_PITCH, 200, R.CROP_FOV)
    cols = np.nonzero(crop[100, :, 0] > 128)[0]
    assert len(cols) and abs(cols.mean() + 0.5 - 100) < 3


def gate_groups(marks):
    """A photo's marks split per gate: gate_marks appends a gate's polylines, then its letter."""
    out, cur = {}, []
    for m in marks:
        cur.append(m)
        if m['kind'] == 'label':
            out[m['text']] = cur
            cur = []
    return out


@pytest.mark.parametrize('side', ['left', 'right'])
def test_gate_letters_sit_left_to_right_and_arrows_point_into_the_stretch(side):
    """In every photo, a drawn gate A's letter is left of gate B's, and each gate's arrow (from the post's
    foot to its tip) points toward the other gate. Kills: letters swapped in the marks, the arrow pointing
    out of the stretch."""
    st = street()
    d = 0.5 if side == 'left' else -0.5
    panos = [pano(f'p{i}', st, s, d) for i, s in enumerate((19.0, 25.0, 31.0))]
    card = R.plan_card('c001', key_card(side, 20.0, 30.0), st, panos, set())
    n_both = n_arrows = 0
    for ph in card['photos']:
        gg_ = gate_groups(ph['marks'])
        assert set(gg_) == {L for L in 'AB' if ph['gates'][L]['drawn']}
        if len(gg_) == 2:
            n_both += 1
            assert gg_['A'][-1]['x'] < gg_['B'][-1]['x']
        for L, ms in gg_.items():
            shaft = next((m for m in ms if m['kind'] == 'polyline' and m['role'] == 'arrow'), None)
            if shaft is None:
                continue
            n_arrows += 1
            (x0, _), (x1, _) = shaft['points'][:2]
            assert (x1 > x0) if L == 'A' else (x1 < x0), (L, shaft)
    assert n_both >= 1 and n_arrows >= 2


def test_gate_far_reads_the_nearest_camera_that_drew_the_gate():
    """gate_far flags a gate drawn only from beyond 8 m along the street: a gate also drawn from nearer is
    not far. Kills: gate_far taken from the farthest view."""
    st = street()
    panos = [pano(f'p{i}', st, s, 0.5) for i, s in enumerate((19.0, 31.0))]
    card = R.plan_card('c001', key_card('left', 20.0, 30.0), st, panos, set())
    seen = [v for v in card['gates_seen'].values() if v]
    assert seen and all(min(v) <= R.GATE_NEAR for v in seen)
    assert any(max(v) > R.GATE_NEAR for v in seen)            # a farther view also drew one: not far
    assert 'gate_far' not in card['flags']


@pytest.mark.parametrize('side', ['left', 'right'])
def test_minimap_puts_a_on_the_left(side):
    """The minimap's gate A (its tick and its letter) is left of B, and each letter sits on its own tick.
    Kills: the map mirrored (A on the right)."""
    import re
    st = street()
    panos = [pano(f'p{i}', st, s, 0.5 if side == 'left' else -0.5) for i, s in enumerate((18.0, 30.0, 42.0))]
    card = R.plan_card('c001', key_card(side), st, panos, set())
    svg = R.page_card(card, 1, 1)['minimap_svg']
    x = {m.group(2): float(m.group(1)) for m in re.finditer(r'class="nsm-gate-label" x="([-\d.]+)"[^>]*>([AB])<', svg)}
    ticks = [[float(v.split(',')[0]) for v in m.group(1).split()]
             for m in re.finditer(r'class="nsm-gate" points="([^"]+)"', svg)]     # A's tick, then B's
    assert x['A'] < x['B'] and max(ticks[0]) < min(ticks[1])
    for L, t in zip('AB', ticks):
        assert min(t) - 1 <= x[L] <= max(t) + 1


def test_check_private_refuses_face_ids_and_groups():
    """Kills: check_private reading only groups (a face id, or a key's city prefix, written to the page)."""
    for text in ('{"face_uid": "x"}', '"columbus:12:left"', '{"group": "D1"}'):
        with pytest.raises(SystemExit):
            R.check_private(text, set(), 'x')
    R.check_private('{"photos": []}', {'P1'}, 'x')


def test_b1_rule_is_strict_at_one_half():
    """B1: a lower bound of exactly 0.5 is not 'correct detections', an upper bound of exactly 0.5 is not
    'false alarms'. Kills: >= in place of >."""
    assert R.b1_reading({'D1': {'wilson95': [0.5, 0.9]}})['reading'] == 'inconclusive'
    assert R.b1_reading({'D1': {'wilson95': [0.1, 0.5]}})['reading'] == 'inconclusive'


def test_precision_rescore_counts_reviewed_present_flags_rated_missing():
    """B1's secondary: Columbus test partial vs present only; R flags R_call 1, Q flags q75 <= 0.28; a
    present side flagged and rated missing (D1 or D2) moves to a true detection, one rated present or
    can't tell does not, nor a C1 side. ``applies`` only on the correct-detections reading.
    Kills: D1 only, every rated card counted missing, the Q threshold moved."""
    rows = [dict(city='columbus', split='test', tier=t, face_uid=f, R_call=rc, q75=q)
            for t, f, rc, q in (('partial', 'f1', '1', '0.2'), ('present_clean', 'f2', '1', '0.2'),
                                ('present_mixed', 'f3', '1', '0.2'), ('present_clean', 'f4', '1', '0.2'),
                                ('present_clean', 'f5', '0', '0.40'), ('present_clean', 'f6', '1', '0.2'),
                                ('partial', 'f7', '0', '0.9'))]
    rows += [dict(city='columbus', split='dev', tier='present_clean', face_uid='f8', R_call='1', q75='0.1'),
             dict(city='laurens', split='test', tier='present_clean', face_uid='f9', R_call='1', q75='0.1'),
             dict(city='columbus', split='test', tier='absent', face_uid='f10', R_call='1', q75='0.1')]
    key = {'cards': {'c1': {'face_uid': 'f2', 'group': 'D1'}, 'c2': {'face_uid': 'f3', 'group': 'D2'},
                     'c3': {'face_uid': 'f4', 'group': 'D1'}, 'c4': {'face_uid': 'f5', 'group': 'D1'},
                     'c5': {'face_uid': 'f6', 'group': 'C1'}, 'c8': {'face_uid': 'f8', 'group': 'D1'}}}
    verdicts = {'c1': 'missing_all', 'c2': 'missing_part', 'c3': 'present', 'c4': 'missing_all',
                'c5': 'missing_all', 'c8': 'missing_all'}
    out = R.rescore_precision(rows, key, verdicts)
    assert out['R'] == {'flagged': 5, 'precision': 0.2, 'precision_rescored': 0.6,
                        'present_flags_rated_missing': 2, 'false_alarms': 4}
    assert out['Q']['flagged'] == 5 and out['Q']['present_flags_rated_missing'] == 2   # f5 (q75 0.40) not flagged
    yes = R.precision_rescore_block({'reading': R.CORRECT_DETECTIONS}, out)
    no = R.precision_rescore_block({'reading': 'inconclusive'}, out)
    assert yes['applies'] is True and no['applies'] is False and no['R'] == out['R']


def test_score_refuses_another_sheet_a_changed_key_and_unknown_answers(tmp_path, monkeypatch):
    """Kills: score skipping the sheet check, the key-hash check, or the check on unknown answers."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    d = tmp_path / 'sheet'
    d.mkdir()
    a = toy_bundle(d)
    v = json.loads((d / 'verdicts__jonf.json').read_text(encoding='utf-8'))
    (d / 'verdicts__jonf.json').write_text(json.dumps(dict(v, sheet='tilt_check_223')), encoding='utf-8')
    with pytest.raises(SystemExit, match='sheet'):
        R.cmd_score(a)
    d = tmp_path / 'key'
    d.mkdir()
    a = toy_bundle(d)
    with open(d / 'cards_key.json', 'a', encoding='utf-8') as f:
        f.write(' ')
    with pytest.raises(SystemExit, match='key'):
        R.cmd_score(a)
    d = tmp_path / 'answers'
    d.mkdir()
    toy_bundle(d)
    v = json.loads((d / 'verdicts__jonf.json').read_text(encoding='utf-8'))
    v['verdicts']['c001'] = 'probably'
    (d / 'verdicts__jonf.json').write_text(json.dumps(v), encoding='utf-8')
    with pytest.raises(SystemExit, match='unknown answers'):
        R.cmd_score(NS(bundle=str(d), rater='jonf', verdicts=None, interim=False))


# --- plan, render, page end to end on toy inputs (no store, no network) ---------------------------------

def toy_inputs(tmp_path, monkeypatch, shift=0.0, dims=None):
    """Pinned-looking inputs for cmd_plan: two cards on one street, panos near both, a store list. The pins
    are monkeypatched to these files' hashes. ``shift`` moves the panos (a different plan)."""
    import gzip
    import hashlib
    st = street(300.0)
    lng1 = st[1]['coords'][1][0]
    feats = [{'type': 'Feature', 'properties': {'street_edge_id': 1, 'status': 'open'},
              'geometry': {'type': 'LineString', 'coordinates': [[LNG0, LAT0], [lng1, LAT0]]}}]
    with gzip.open(tmp_path / 'streets.geojson.gz', 'wt', encoding='utf-8') as f:
        json.dump({'type': 'FeatureCollection', 'features': feats}, f)
    ps = [dict(pano(f'pL{i}', st, s + shift, 0.5, 70.0), width=8192, height=4096)
          for i, s in enumerate((18.0, 27.0, 36.0, 45.0))]
    ps += [dict(pano(f'pR{i}', st, s + shift, -0.5, 200.0), width=8192, height=4096)
           for i, s in enumerate((58.0, 66.0, 74.0, 82.0))]
    (tmp_path / 'panos.json').write_text(json.dumps(ps), encoding='utf-8')
    (tmp_path / 'store_list.txt').write_text(''.join(f'{p["pano_id"]}.jpg 123\n' for p in ps), encoding='utf-8')
    # the census (--store-dims): every file the recorded size unless ``dims`` says otherwise (None: not listed)
    dims = {p['pano_id']: (8192, 4096) for p in ps} | (dims or {})
    (tmp_path / 'store_dims.txt').write_text(''.join(f'{k} {v[0]} {v[1]}\n' for k, v in sorted(dims.items()) if v),
                                             encoding='utf-8')
    key = {'seed': 1, 'cards': {'c001': key_card('left', views=['pL1']), 'c002': key_card('right', 60.0, 80.0)}}
    (tmp_path / 'key.json').write_text(json.dumps(key), encoding='utf-8')
    names = {'key': 'key.json', 'streets': 'streets.geojson.gz', 'panos': 'panos.json', 'store_list': 'store_list.txt',
             'store_dims': 'store_dims.txt'}
    monkeypatch.setattr(R, 'PINS', {k: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for k, n in names.items()})
    return ['--key', str(tmp_path / 'key.json'), '--streets', str(tmp_path / 'streets.geojson.gz'),
            '--panos', str(tmp_path / 'panos.json'), '--store-list', str(tmp_path / 'store_list.txt'),
            '--store-dims', str(tmp_path / 'store_dims.txt')]


def fake_worker_output(bundle, out, stamp=True):
    """What ns_stretch_render writes for the bundle's render_jobs.json: a 1,536 px photo per crop and a
    4,096 x 2,048 panorama per equirect (flat colours), and the jobs stamp."""
    import hashlib
    jobs = R.read_json(bundle / 'render_jobs.json')
    for sub in ('img', 'equirect'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i, j in enumerate(jobs['panos']):
        for c in j['crops']:
            Image.new('RGB', (R.CROP_SIZE, R.CROP_SIZE), (i * 20 % 256, 90, 120)).save(out / 'img' / f'{c["name"]}.jpg')
        for n in j['equirects']:
            Image.new('RGB', (4096, 2048), (i * 20 % 256, 30, 30)).save(out / 'equirect' / f'{n}.jpg')
    if stamp:
        (out / R.JOBS_STAMP).write_text(hashlib.sha256((bundle / 'render_jobs.json').read_bytes()).hexdigest() + '\n',
                                        encoding='utf-8')


def test_plan_render_page_end_to_end(tmp_path, monkeypatch):
    """plan -> render --ingest -> page on toy inputs, then what review 1 found:
    - a re-plan that changes nothing the page binds (only --seen-before) keeps render and pages (S2);
    - page refuses a script whose rubric differs from the one plan recorded (S3);
    - page refuses a changed photo, a changed cards.json and a file the plan does not name (S9);
    - render --ingest refuses worker output stamped for other jobs, or not stamped (S9), and removes
      strays, so the manifest is the plan's files only;
    - a re-plan that changes the photos drops render and pages and renames the void page (N9);
    - a scratch bundle never writes the tracked docs/data copy (N1).
    Kills: page skipping the image or cards.json check, plan dropping render/pages, page ignoring the rubric
    hash, strays hashed into images.sha256, a scratch bundle published."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    inputs = toy_inputs(tmp_path, monkeypatch)
    b = tmp_path / 'bundle'
    R.main(['plan', *inputs, '--bundle', str(b)])
    assert not (tmp_path / 'pub').exists()                                  # N1: not the main bundle
    out = tmp_path / 'worker'
    fake_worker_output(b, out, stamp=False)
    with pytest.raises(SystemExit, match='stamp'):
        R.main(['render', '--ingest', str(out), '--bundle', str(b)])
    (out / R.JOBS_STAMP).write_text('0' * 64 + '\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='render jobs'):
        R.main(['render', '--ingest', str(out), '--bundle', str(b)])
    fake_worker_output(b, out)
    (b / 'img').mkdir()
    (b / 'img' / 'c009_1.jpg').write_bytes(b'left by an earlier plan')
    R.main(['render', '--ingest', str(out), '--bundle', str(b)])
    assert not (b / 'img' / 'c009_1.jpg').exists()
    jobs = R.read_json(b / 'render_jobs.json')
    manifest = (b / 'images.sha256').read_text(encoding='utf-8')
    assert [ln.split('  ')[1] for ln in manifest.splitlines()] == R.planned_images(jobs)
    R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    build = R.read_json(b / 'build.json')
    page = build['pages']['jonf']
    html = (b / 'index__jonf.html').read_text(encoding='utf-8')
    assert f'"itemsSha": "{page["items_sha256_16"]}"' in html
    assert page['export_meta']['images_sha256'] == build['render']['images_sha256'] == R.sha256_text(manifest)

    # S2: --seen-before only
    R.main(['plan', *inputs, '--bundle', str(b), '--seen-before', 'c001'])
    b2 = R.read_json(b / 'build.json')
    assert b2['seen_before'] == ['c001'] and b2['render'] == build['render'] and b2['pages'] == build['pages']
    R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    assert R.read_json(b / 'build.json')['pages']['jonf']['items_sha256_16'] == page['items_sha256_16']

    # S3: another rubric in the script
    monkeypatch.setattr(R, 'RUBRIC_SHA256', 'f' * 64)
    with pytest.raises(SystemExit, match='rubric'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    monkeypatch.undo()
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    inputs = toy_inputs(tmp_path, monkeypatch)

    # S9 / M30: a changed photo, a changed cards.json, a stray
    photo = b / R.planned_images(jobs)[0]
    good = photo.read_bytes()
    photo.write_bytes(good + b'\0')
    with pytest.raises(SystemExit, match='images differ'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    photo.write_bytes(good)
    cards = (b / 'cards.json').read_text(encoding='utf-8')
    (b / 'cards.json').write_text(cards.replace('Card 1 of 2', 'Card 1 of 3'), encoding='utf-8', newline='\n')
    with pytest.raises(SystemExit, match='cards.json'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    (b / 'cards.json').write_text(cards, encoding='utf-8', newline='\n')
    (b / 'pano' / 'c009_1.js').write_text('stray', encoding='ascii')
    with pytest.raises(SystemExit, match='not in the plan'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    (b / 'pano' / 'c009_1.js').unlink()
    R.main(['page', '--rater', 'jonf', '--bundle', str(b)])

    # N9: a plan that moves the photos voids the render and the page (asked for: review 2 S1)
    inputs = toy_inputs(tmp_path, monkeypatch, shift=1.5)
    R.main(['plan', *inputs, '--bundle', str(b), '--replace-pages'])
    b3 = R.read_json(b / 'build.json')
    assert 'render' not in b3 and 'pages' not in b3
    assert not (b / 'index__jonf.html').exists() and (b / 'index__jonf.void.html').exists()
    with pytest.raises(SystemExit, match='no render'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])

    # N1: the main bundle does publish (and only build.json's allow-listed content)
    monkeypatch.setattr(R, 'DEFAULT_BUNDLE', b)
    R.main(['plan', *inputs, '--bundle', str(b)])
    assert (tmp_path / 'pub' / 'build.json').read_text(encoding='utf-8') == (b / 'build.json').read_text(encoding='utf-8')


def test_plan_refuses_a_card_with_no_photo(tmp_path, monkeypatch):
    """A card with no usable pano near any aim point has nothing to rate, and the page cannot show it:
    plan refuses it by name (review 1 N14)."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    inputs = toy_inputs(tmp_path, monkeypatch)
    key = json.loads((tmp_path / 'key.json').read_text(encoding='utf-8'))
    key['cards']['c003'] = key_card('left', 200.0, 218.0)              # no pano within 30 m of it
    (tmp_path / 'key.json').write_text(json.dumps(key), encoding='utf-8')
    import hashlib
    R.PINS['key'] = hashlib.sha256((tmp_path / 'key.json').read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match=r"no usable panorama.*c003"):
        R.main(['plan', *inputs, '--bundle', str(tmp_path / 'b')])


def test_worker_stamps_its_output_and_checks_paths_by_component(tmp_path):
    """The worker refuses an --out rendered for other jobs, or holding unstamped output (it resumes by file
    name), and tells a sibling directory from one inside the store (review 1 S9, N12)."""
    out = tmp_path / 'out'
    rr.check_stamp(str(out), 'a' * 64)
    assert (out / rr.JOBS_STAMP).read_text(encoding='utf-8').strip() == 'a' * 64
    rr.check_stamp(str(out), 'a' * 64)                                    # the same jobs: resume
    with pytest.raises(SystemExit, match='other jobs'):
        rr.check_stamp(str(out), 'b' * 64)
    legacy = tmp_path / 'legacy'
    (legacy / 'img').mkdir(parents=True)
    (legacy / 'img' / 'c001_1.jpg').write_bytes(b'x')
    with pytest.raises(SystemExit, match='no jobs.sha256'):
        rr.check_stamp(str(legacy), 'a' * 64)
    assert rr.JOBS_STAMP == R.JOBS_STAMP
    store = tmp_path / 'store'
    store.mkdir()
    assert rr.inside(store / 'x', store) and rr.inside(store, store)
    assert not rr.inside(tmp_path / 'store-out', store)


def test_worker_crops_from_the_full_pano_and_writes_the_normalized_equirect(tmp_path):
    """render_pano cuts each photo from the store pano at full size (cropped to 2:1, never resized) and
    writes the look-around as normalize_image leaves it. Kills: crops cut from the 4,096 px equirect."""
    import io
    rng = np.random.default_rng(3)
    big = Image.fromarray(rng.integers(0, 256, (72, 150, 3), dtype=np.uint8)).resize((4800, 2304), Image.NEAREST)
    store, out = tmp_path / 'store', tmp_path / 'out'
    (store / 'ab').mkdir(parents=True)
    for sub in ('img', 'equirect'):
        (out / sub).mkdir(parents=True)
    big.save(store / 'ab' / 'abcd.jpg', format='PNG')        # any format PIL reads; the worker opens by content
    geom = {'crop_size': 128, 'fov_deg': 90.0, 'pitch_deg': -20.0, 'jpeg_quality': 90}
    job = {'pano_id': 'abcd', 'size': [4800, 2304], 'crops': [{'name': 'c001_1', 'heading_rel_deg': 33.0}],
           'equirects': ['c001_1']}
    row = rr.render_pano((job, geom, str(store), str(out)))
    assert row['status'] == 'ok' and (row['src_w'], row['src_h']) == (4800, 2304)

    def jpeg(a):
        b = io.BytesIO()
        (a if isinstance(a, Image.Image) else Image.fromarray(a)).save(b, format='JPEG', quality=90)
        return b.getvalue()

    full = np.asarray(rr.crop_2to1(big.convert('RGB')))
    assert full.shape[1] == 4608
    want = rr.render_crop(full, 33.0, -20.0, 128, 90.0)
    assert (out / 'img' / 'c001_1.jpg').read_bytes() == jpeg(want)
    assert (out / 'equirect' / 'c001_1.jpg').read_bytes() == jpeg(rr.normalize_image(big.convert('RGB')))


# --- review 2 (PR 236) -------------------------------------------------------------------------------

def built_toy_bundle(tmp_path, monkeypatch):
    """plan -> render --ingest -> page on toy inputs; returns (inputs, bundle, worker out)."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    inputs = toy_inputs(tmp_path, monkeypatch)
    b, out = tmp_path / 'bundle', tmp_path / 'worker'
    R.main(['plan', *inputs, '--bundle', str(b)])
    fake_worker_output(b, out)
    R.main(['render', '--ingest', str(out), '--bundle', str(b)])
    R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    return inputs, b, out


def snapshot(b):
    """Every file of a bundle, by relative path, as bytes."""
    return {str(p.relative_to(b)): p.read_bytes() for p in sorted(b.rglob('*')) if p.is_file()}


def test_a_replan_that_changes_the_plan_refuses_while_a_page_exists(tmp_path, monkeypatch):
    """Review 2 S1: plan compares before it writes. With a page built, a plan that would change cards.json,
    render_jobs.json or the rubric refuses and leaves every file as it was; --replace-pages goes ahead,
    drops the records and voids the page. Kills: plan writing first and voiding the page unasked."""
    inputs, b, _ = built_toy_bundle(tmp_path, monkeypatch)
    before = snapshot(b)
    moved = toy_inputs(tmp_path, monkeypatch, shift=1.5)
    with pytest.raises(SystemExit, match='--replace-pages'):
        R.main(['plan', *moved, '--bundle', str(b)])
    assert snapshot(b) == before
    inputs = toy_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(R, 'RUBRIC_SHA256', 'f' * 64)
    with pytest.raises(SystemExit, match='--replace-pages'):
        R.main(['plan', *inputs, '--bundle', str(b)])
    assert snapshot(b) == before
    monkeypatch.setattr(R, 'RUBRIC_SHA256', R.sha256_text(R.RUBRIC))
    moved = toy_inputs(tmp_path, monkeypatch, shift=1.5)
    R.main(['plan', *moved, '--bundle', str(b), '--replace-pages'])
    after = R.read_json(b / 'build.json')
    assert 'render' not in after and 'pages' not in after and (b / 'index__jonf.void.html').exists()


def test_same_plan_needs_every_clause():
    """Review 2 S2 and N8: the records carry over only with the same cards.json, render_jobs.json, rubric and
    practice flag. Kills: any one clause of same_plan removed."""
    prev = {'cards_sha256': 'c', 'render_jobs_sha256': 'j', 'rubric': {'sha256': 'r'}, 'practice': False}
    assert R.same_plan(prev, dict(prev))
    for k, v in (('cards_sha256', 'x'), ('render_jobs_sha256', 'x'), ('rubric', {'sha256': 'x'}), ('practice', True)):
        assert not R.same_plan(prev, dict(prev, **{k: v})), k


def test_manifest_literal_and_page_checks(tmp_path, monkeypatch):
    """Review 2 S2 and N3: the toy bundle's manifest, literally (photos, sorted, then panoramas, sorted, two
    spaces); page refuses a changed render_jobs.json, says to delete a stray non-image file, and refuses a
    missing planned photo by name rather than with a traceback.
    Kills: the manifest's order or format changed, page skipping the render_jobs.json check."""
    import re
    _, b, _ = built_toy_bundle(tmp_path, monkeypatch)
    lines = (b / 'images.sha256').read_text(encoding='utf-8').splitlines()
    assert all(re.fullmatch(r'[0-9a-f]{64}  (img/c00[12]_\d\.jpg|pano/c00[12]_\d\.js)', ln) for ln in lines)
    assert [ln[66:] for ln in lines] == [
        'img/c001_1.jpg', 'img/c001_2.jpg', 'img/c001_3.jpg', 'img/c002_1.jpg', 'img/c002_2.jpg', 'img/c002_3.jpg',
        'pano/c001_1.js', 'pano/c001_2.js', 'pano/c002_1.js', 'pano/c002_2.js', 'pano/c002_3.js']   # c001: 2 cameras
    jobs_text = (b / 'render_jobs.json').read_text(encoding='utf-8')
    (b / 'render_jobs.json').write_text(jobs_text + ' ', encoding='utf-8', newline='\n')
    with pytest.raises(SystemExit, match='render_jobs.json'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    (b / 'render_jobs.json').write_text(jobs_text, encoding='utf-8', newline='\n')
    (b / 'img' / 'Thumbs.db').write_bytes(b'x')
    with pytest.raises(SystemExit, match='delete'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    (b / 'img' / 'Thumbs.db').unlink()
    photo = b / 'img' / 'c002_2.jpg'
    keep = photo.read_bytes()
    photo.unlink()
    with pytest.raises(SystemExit, match=r'missing.*img/c002_2\.jpg'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])
    photo.write_bytes(keep)
    R.main(['page', '--rater', 'jonf', '--bundle', str(b)])


def test_render_checks_everything_before_it_writes(tmp_path, monkeypatch):
    """Review 2 S3: render validates every source file (sizes) and the bundle (no stray directory) before it
    changes anything, so a refused render leaves the bundle byte for byte; and once it starts copying, the
    render and page records are already dropped and the page voided, so an interrupted copy leaves nothing
    that claims the new bytes are the old images. Kills: copying as it checks."""
    _, b, out = built_toy_bundle(tmp_path, monkeypatch)
    before = snapshot(b)
    out2 = tmp_path / 'worker2'
    __import__('shutil').copytree(out, out2)
    for p in sorted((out2 / 'img').glob('*.jpg')):
        Image.new('RGB', (R.CROP_SIZE, R.CROP_SIZE), (7, 7, 7)).save(p)
    last = sorted((out2 / 'equirect').glob('*.jpg'))[-1]
    Image.new('RGB', (2048, 1024), (7, 7, 7)).save(last)
    with pytest.raises(SystemExit, match='4096 x 2048'):
        R.main(['render', '--ingest', str(out2), '--bundle', str(b)])
    assert snapshot(b) == before
    Image.new('RGB', (4096, 2048), (7, 7, 7)).save(last)
    (b / 'pano' / 'old_dir').mkdir()
    with pytest.raises(SystemExit, match='director'):
        R.main(['render', '--ingest', str(out2), '--bundle', str(b)])
    (b / 'pano' / 'old_dir').rmdir()
    assert snapshot(b) == before
    import shutil
    real, calls = shutil.copyfile, []

    def flaky(a, c):                      # the second copy fails: an interruption mid-render
        calls.append(a)
        if len(calls) == 2:
            raise OSError('disk full')
        return real(a, c)
    monkeypatch.setattr(R.shutil, 'copyfile', flaky)
    with pytest.raises(OSError):
        R.main(['render', '--ingest', str(out2), '--bundle', str(b)])
    mid = R.read_json(b / 'build.json')
    assert 'render' not in mid and 'pages' not in mid
    assert not (b / 'index__jonf.html').exists() and (b / 'index__jonf.void.html').exists()
    with pytest.raises(SystemExit, match='no render'):
        R.main(['page', '--rater', 'jonf', '--bundle', str(b)])


def test_render_keeps_the_page_when_the_images_are_the_same(tmp_path, monkeypatch):
    """Review 2 N4: re-ingesting output with the same bytes keeps the page records and the page file; other
    bytes drop them and rename the page. Kills: render leaving the void page file in place, render always
    voiding the page."""
    _, b, out = built_toy_bundle(tmp_path, monkeypatch)
    pages = R.read_json(b / 'build.json')['pages']
    R.main(['render', '--ingest', str(out), '--bundle', str(b)])
    assert R.read_json(b / 'build.json')['pages'] == pages and (b / 'index__jonf.html').exists()
    first = sorted((out / 'img').glob('*.jpg'))[0]
    Image.new('RGB', (R.CROP_SIZE, R.CROP_SIZE), (1, 200, 1)).save(first)
    R.main(['render', '--ingest', str(out), '--bundle', str(b)])
    assert 'pages' not in R.read_json(b / 'build.json')
    assert not (b / 'index__jonf.html').exists() and (b / 'index__jonf.void.html').exists()


def test_render_store_clears_a_render_dir_made_for_other_jobs(tmp_path, monkeypatch):
    """render --store clears <bundle>/_render when its stamp is not this plan's, before the worker runs.
    Kills: render --store reusing _render made for other jobs (the worker's own refusal aside)."""
    from pathlib import Path
    import ns_stretch_render
    _, b, out = built_toy_bundle(tmp_path, monkeypatch)
    stale = b / '_render'
    (stale / 'img').mkdir(parents=True)
    (stale / 'img' / 'old.jpg').write_bytes(b'old')
    (stale / R.JOBS_STAMP).write_text('0' * 64 + '\n', encoding='utf-8')
    seen = {}

    def fake_main(argv):
        o = Path(argv[argv.index('--out') + 1])
        seen['stale_left'] = (o / 'img' / 'old.jpg').exists()
        fake_worker_output(b, o)
        return 0
    monkeypatch.setattr(ns_stretch_render, 'main', fake_main)
    R.main(['render', '--store', str(tmp_path / 'store'), '--bundle', str(b)])
    assert seen == {'stale_left': False}


def test_interim_score_prints_no_shares(tmp_path, monkeypatch, capsys):
    """Review 1 N7: a rater may run --interim mid-review, so it prints no group shares or reading.
    Kills: --interim printing the shares."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    a = toy_bundle(tmp_path, interim_cards=['c005'])
    a.interim = True
    R.cmd_score(a)
    text = capsys.readouterr().out
    assert 'undecided' in text and 'D1' not in text and 'wilson' not in text.lower() and '0.' not in text


def test_counts_and_the_dirty_check():
    """cards_by_photos counts photos, not aim points (N14); tool_commit's dirty check covers what plan
    imports (N8). Kills: aim points counted, geo.py left out."""
    st = street(200.0)
    card = R.plan_card('c001', key_card('left', 20.0, 80.0), st, [pano('p0', st, 22.0, 0.0)], set())
    n_aim = len(card['photos'])
    n_photo = sum(p['pano_id'] is not None for p in card['photos'])
    assert n_photo < n_aim and R.counts([card])['cards_by_photos'] == {n_photo: 1}
    assert {'geo.py', 'ground_grid.py', 'side_intervals.py', 'scripts/nosidewalk_side_intervals_eval.py'} <= set(R.TOOL_FILES)


def test_plan_accepts_a_card_with_some_photos(tmp_path, monkeypatch):
    """Only a card with no photo at all is refused (N14); one with an aim point uncovered is planned and
    flagged. Kills: the refusal reading any missing photo."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    inputs = toy_inputs(tmp_path, monkeypatch)
    key = json.loads((tmp_path / 'key.json').read_text(encoding='utf-8'))
    key['cards']['c004'] = key_card('left', 60.0, 140.0)
    (tmp_path / 'key.json').write_text(json.dumps(key), encoding='utf-8')
    import hashlib
    R.PINS['key'] = hashlib.sha256((tmp_path / 'key.json').read_bytes()).hexdigest()
    R.main(['plan', *inputs, '--bundle', str(tmp_path / 'b')])
    assert 'photo_missing' in R.read_json(tmp_path / 'b' / 'build.json')['flags']['c004']


def test_ingest_refusal_says_how_to_stamp_older_output(tmp_path, monkeypatch):
    """Review 2 N2: output made before the worker stamped it can be ingested by writing the plan's
    render_jobs.json sha256 to jobs.sha256; the refusal says so and gives the hash."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    inputs = toy_inputs(tmp_path, monkeypatch)
    b, out = tmp_path / 'bundle', tmp_path / 'worker'
    R.main(['plan', *inputs, '--bundle', str(b)])
    fake_worker_output(b, out, stamp=False)
    jobs_sha = R.sha256_file(b / 'render_jobs.json')
    with pytest.raises(SystemExit, match=rf'(?s)before the worker stamped.*{jobs_sha}'):
        R.main(['render', '--ingest', str(out), '--bundle', str(b)])
    (out / R.JOBS_STAMP).write_text(jobs_sha + '\n', encoding='utf-8')
    R.main(['render', '--ingest', str(out), '--bundle', str(b)])


def test_scripts_parse_before_python_312():
    """Review 2 N1: the worker runs on whatever python3 a login host has, and the sheet ran on 3.10 before;
    no f-string nests a string in its own quote character (PEP 701, Python 3.12 only)."""
    import io
    import tokenize
    if not hasattr(tokenize, 'FSTRING_START'):
        pytest.skip('before 3.12 the interpreter itself refuses such a file at import')
    for name in ('ns_stretch_review.py', 'ns_stretch_render.py', 'review_sheet.py'):
        src = (R.REPO_ROOT / 'scripts' / name).read_text(encoding='utf-8')
        quotes, bad = [], []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in (tokenize.STRING, tokenize.FSTRING_START):
                q = tok.string.lstrip('rbfuRBFU')[:3]
                q = q if q in ('"""', "'''") else q[:1]
                # before 3.12 a nested string may not use its f-string's quote (a triple quote only clashes
                # with the same triple quote)
                if any((q[:3] == o) if len(o) == 3 else (q[0] == o) for o in quotes):
                    bad.append(tok.start[0])
                if tok.type == tokenize.FSTRING_START:
                    quotes.append(q)
            elif tok.type == tokenize.FSTRING_END:
                quotes.pop()
        assert not bad, (name, bad)


def test_b3_quotes_the_hashed_rubric_verbatim():
    """Review 2 N6: amendment B3's rubric block is RUBRIC, byte for byte."""
    import re
    doc = (R.REPO_ROOT / 'docs' / 'nosidewalk-side-intervals-eval.md').read_text(encoding='utf-8')
    block = re.search(r'```text\n(.*?)\n```', doc[doc.index('**Rubric v1**'):], re.S).group(1)
    assert block + '\n' == R.RUBRIC


# --- truncated store files (13312 x 6656 pieces of 16384 x 8192 panos) -----------------------------------

def test_worker_census_reads_only_the_listed_panos(tmp_path):
    """--census writes '<pano_id> <width> <height>' for each listed pano id, or '<pano_id> missing', sorted,
    reading only JPEG headers; it reads no pano that is not listed and writes nothing into the store."""
    store = tmp_path / 'store'
    for pid, size in (('aa1', (64, 32)), ('ab2', (52, 26)), ('zz9', (8, 4))):
        (store / pid[:2]).mkdir(parents=True, exist_ok=True)
        Image.new('RGB', size).save(store / pid[:2] / f'{pid}.jpg')
    (tmp_path / 'ids.txt').write_text('ab2\naa1\n\nnope\naa1\n', encoding='utf-8')
    out = tmp_path / 'dims.txt'
    assert rr.main(['--census', str(out), '--ids', str(tmp_path / 'ids.txt'), '--store', str(store)]) == 0
    assert out.read_text(encoding='utf-8') == 'aa1 64 32\nab2 52 26\nnope missing\n'
    with pytest.raises(SystemExit):
        rr.main(['--census', str(store / 'dims.txt'), '--ids', str(tmp_path / 'ids.txt'), '--store', str(store)])
    with pytest.raises(SystemExit):
        rr.main(['--census', str(out), '--store', str(store)])          # --ids is required


def test_plan_drops_panos_whose_store_file_is_not_the_recorded_size(tmp_path, monkeypatch):
    """A store file of another size than panos.json records (a truncated 13312 x 6656 file of a 16384 x 8192
    pano), or one the census does not list, is not usable: plan never aims a photo from it. The census is
    an input like the others (its sha256 in build.json), and each render job carries the pano's recorded
    size for the worker to check."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    b0 = tmp_path / 'b0'
    R.main(['plan', *toy_inputs(tmp_path, monkeypatch), '--bundle', str(b0)])
    used0 = {j['pano_id'] for j in R.read_json(b0 / 'render_jobs.json')['panos']}
    trunc, unlisted = sorted(used0)[0], sorted(used0)[-1]
    inputs = toy_inputs(tmp_path, monkeypatch, dims={trunc: (4096, 2048), unlisted: None})   # not 13/16: refused
    b = tmp_path / 'b'
    R.main(['plan', *inputs, '--bundle', str(b)])
    jobs = R.read_json(b / 'render_jobs.json')
    used = {j['pano_id'] for j in jobs['panos']}
    assert trunc not in used and unlisted not in used
    assert jobs['version'] == rr.JOBS_VERSION == 2 and all(j['size'] == [8192, 4096] for j in jobs['panos'])
    build = R.read_json(b / 'build.json')
    assert build['inputs']['store_dims']['sha256'] == R.sha256_file(tmp_path / 'store_dims.txt')
    assert '1 not in the census' in build['inputs_note'] and '1 of another size' in build['inputs_note']


def test_worker_refuses_a_store_file_of_another_size(tmp_path):
    """The synthetic 13312-style case: the store holds the top-left 13/16 of a pano recorded twice as large
    (equator at 8/13 of the file's height, 292.5 degrees wide), so every view cut from it would be mis-aimed
    and low. The worker refuses it (an error row, no output); a file of the recorded size renders."""
    rng = np.random.default_rng(5)
    full = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    store, out = tmp_path / 'store', tmp_path / 'out'
    (store / 'tr').mkdir(parents=True)
    (store / 'ok').mkdir(parents=True)
    Image.fromarray(full[:52, :104]).save(store / 'tr' / 'trunc.png', format='PNG')
    (store / 'tr' / 'trunc.png').rename(store / 'tr' / 'trunc.jpg')
    Image.fromarray(full).save(store / 'ok' / 'okay.png', format='PNG')
    (store / 'ok' / 'okay.png').rename(store / 'ok' / 'okay.jpg')
    for sub in ('img', 'equirect'):
        (out / sub).mkdir(parents=True)
    geom = {'crop_size': 32, 'fov_deg': 90.0, 'pitch_deg': -20.0, 'jpeg_quality': 90}
    bad = rr.render_pano(({'pano_id': 'trunc', 'size': [128, 64], 'crops': [{'name': 'c001_1', 'heading_rel_deg': 0.0}],
                           'equirects': ['c001_1']}, geom, str(store), str(out)))
    assert bad['status'].startswith('size') and (bad['src_w'], bad['src_h']) == (104, 52)
    assert not any(any((out / sub).iterdir()) for sub in ('img', 'equirect'))
    good = rr.render_pano(({'pano_id': 'okay', 'size': [128, 64], 'crops': [{'name': 'c002_1', 'heading_rel_deg': 0.0}],
                            'equirects': []}, geom, str(store), str(out)))
    assert good['status'] == 'ok' and (out / 'img' / 'c002_1.jpg').exists()
    with pytest.raises(SystemExit, match='version'):
        p = tmp_path / 'old_jobs.json'
        p.write_text(json.dumps({'version': 1, 'geometry': geom, 'panos': []}), encoding='utf-8')
        rr.load_jobs(str(p))


# --- padded panos: a store file that is the top-left 13/16 of its pano (Jon's decision: pad, don't drop) -------

def _ground_dot_equirect(w, h, az_rel, dep, r=3):
    """A black equirect (pano heading at the centre column) with a white dot at azimuth az_rel (degrees from
    the heading) and depression dep (degrees below the horizon)."""
    eq = np.zeros((h, w, 3), np.uint8)
    x, y = (0.5 + az_rel / 360.0) * w, (0.5 + dep / 180.0) * h
    yy, xx = np.mgrid[0:h, 0:w]
    eq[(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = 255
    return eq


def _dot_pct(img):
    a = np.asarray(img if isinstance(img, np.ndarray) else Image.open(img).convert('RGB'))
    ys, xs = np.nonzero(a[..., 0] > 128)
    return xs.mean() / a.shape[1] * 100, ys.mean() / a.shape[0] * 100


@pytest.mark.parametrize('bearing_rel,dist,side', [(0.0, 12.0, 0.0), (41.6, 8.0, 1.5), (-60.0, 10.0, -2.0)])
def test_worker_pads_a_truncated_file_and_the_dot_lands_on_its_mark(tmp_path, bearing_rel, dist, side):
    """The store file is the top-left 13/16 of a pano recorded at 1024 x 512 (the 13312 x 6656 of 16384 x
    8192 case, scaled). The worker places it at (0, 0) of a black frame of the recorded size, so a dot
    painted on the ground lands, in the crop, where the mark projection puts it, in x and y; and the
    look-around equirect is that padded frame, the missing columns and rows black. Kills: rendering the
    file as if it were the whole sphere (the dot 20+ points off), refusing it."""
    b = math.radians(bearing_rel)
    e, n = dist * math.sin(b) + side * math.cos(b), dist * math.cos(b) - side * math.sin(b)
    az = math.degrees(math.atan2(e, n))
    dep = math.degrees(math.atan2(R.CAMERA_HEIGHT, math.hypot(e, n)))
    full = _ground_dot_equirect(1024, 512, az, dep)
    store, out = tmp_path / 'store', tmp_path / 'out'
    (store / 'tr').mkdir(parents=True)
    Image.fromarray(full[:416, :832]).save(store / 'tr' / 'trunc.png', format='PNG')
    (store / 'tr' / 'trunc.png').rename(store / 'tr' / 'trunc.jpg')
    for sub in ('img', 'equirect'):
        (out / sub).mkdir(parents=True)
    geom = {'crop_size': 256, 'fov_deg': R.CROP_FOV, 'pitch_deg': R.CROP_PITCH, 'jpeg_quality': 95}
    job = {'pano_id': 'trunc', 'size': [1024, 512], 'source_kind': 'padded',
           'crops': [{'name': 'c001_1', 'heading_rel_deg': bearing_rel}], 'equirects': ['c001_1']}
    row = rr.render_pano((job, geom, str(store), str(out)))
    assert row['status'] == 'ok' and (row['src_w'], row['src_h']) == (832, 416)
    got = _dot_pct(out / 'img' / 'c001_1.jpg')
    want = R.cam_to_pct(R.to_camera((0.0, 0.0), bearing_rel, [(e, n, 0.0)]))[0]
    assert abs(got[0] - want[0]) < 1.5 and abs(got[1] - want[1]) < 1.5, (got, want)
    eq = np.asarray(Image.open(out / 'equirect' / 'c001_1.jpg').convert('RGB'))
    assert eq.shape == (2048, 4096, 3)
    gx, gy = _dot_pct(eq)
    assert abs(gx - (50 + az / 3.6)) < 0.5 and abs(gy - (50 + dep / 1.8)) < 0.5
    assert eq[:, 3400:].max() < 40 and eq[1700:, :].max() < 40          # x >= 13/16, y >= 13/16: black


def test_worker_pads_only_what_the_job_says_and_only_13_16(tmp_path):
    """Padding needs the job's source_kind 'padded' and a file exactly 13/16 of the recorded size in both
    directions; any other mismatch is still refused."""
    store, out = tmp_path / 'store', tmp_path / 'out'
    (store / 'ab').mkdir(parents=True)
    Image.new('RGB', (800, 416)).save(store / 'ab' / 'abc.png', format='PNG')
    (store / 'ab' / 'abc.png').rename(store / 'ab' / 'abc.jpg')
    for sub in ('img', 'equirect'):
        (out / sub).mkdir(parents=True)
    geom = {'crop_size': 32, 'fov_deg': 90.0, 'pitch_deg': -20.0, 'jpeg_quality': 90}
    row = rr.render_pano(({'pano_id': 'abc', 'size': [1024, 512], 'source_kind': 'padded',
                           'crops': [{'name': 'c001_1', 'heading_rel_deg': 0.0}], 'equirects': []},
                          geom, str(store), str(out)))
    assert row['status'].startswith('size')
    assert rr.padded_frame_size(832, 416) == (1024, 512) and rr.padded_frame_size(13312, 6656) == (16384, 8192)
    assert rr.padded_frame_size(800, 416) is None


def test_black_fraction_of_a_padded_crop():
    """The share of a crop that falls in a padded pano's missing region (never all of a 90-degree photo, since the
    wedge is 67.5 degrees wide): the columns beyond 292.5 degrees
    from the left edge (heading_rel 112.5 to 180) and the rows below -56.25 degrees."""
    ahead = R.padded_black_fraction(0.0)
    assert 0.02 < ahead < 0.10                     # only the bottom corners at -20 degrees pitch
    assert R.padded_black_fraction(146.25) > 0.6            # the wedge centred: 67.5 of 90 degrees, and more below
    assert R.padded_black_fraction(-60.0) == pytest.approx(ahead, abs=0.01)
    assert R.padded_black_fraction(100.0) > R.PADDED_MAX_BLACK > R.padded_black_fraction(60.0)


def test_plan_prefers_full_panos_and_rejects_black_crops():
    """Camera choice takes a full pano before a padded one, and never a padded crop more than
    PADDED_MAX_BLACK black; a padded photo is recorded (its black share), flagged and captioned."""
    st = street(200.0)
    kc = key_card('left', 20.0, 60.0)
    pad = dict(pano('pPad', st, 40.0, 0.0, 90.0), source_kind='padded')
    full = dict(pano('pFull', st, 48.0, 0.0, 90.0), source_kind='full')
    card = R.plan_card('c001', kc, st, [pad, full], set())
    used = [p['pano_id'] for p in card['photos'] if p['pano_id']]
    assert used and set(used) == {'pFull'} and 'padded_photo' not in card['flags']
    # padded only, heading turned so the camera's view of points ahead falls in the missing wedge
    only = dict(pano('pPad', st, 40.0, 0.0, 300.0), source_kind='padded')
    card = R.plan_card('c001', kc, st, [only], set())
    took = [p for p in card['photos'] if p['pano_id']]
    assert took and all(p['padded'] and p['black'] <= R.PADDED_MAX_BLACK for p in took)
    assert 'padded_photo' in card['flags'] and 'photo_missing' in card['flags']
    page = R.page_card(card, 1, 1)
    assert all('missing imagery' in ph['caption'] for ph in page['photos'])
    assert 'missing imagery' in page['notice']


def test_plan_marks_padded_panos_in_render_jobs(tmp_path, monkeypatch):
    """A census size of exactly 13/16 of the recorded size makes a pano 'padded' (kept, and its job says
    so); the counts report padded photos."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    b0 = tmp_path / 'b0'
    R.main(['plan', *toy_inputs(tmp_path, monkeypatch), '--bundle', str(b0)])
    used0 = sorted({j['pano_id'] for j in R.read_json(b0 / 'render_jobs.json')['panos']})
    inputs = toy_inputs(tmp_path, monkeypatch, dims={pid: (6656, 3328) for pid in used0})
    b = tmp_path / 'b'
    R.main(['plan', *inputs, '--bundle', str(b)])
    jobs = R.read_json(b / 'render_jobs.json')['panos']
    kinds = {j['pano_id']: j['source_kind'] for j in jobs}
    assert set(kinds.values()) <= {'full', 'padded'}
    build = R.read_json(b / 'build.json')
    assert build['counts']['photos_padded'] == sum(len(j['crops']) for j in jobs if j['source_kind'] == 'padded')
    assert build['params']['PADDED_MAX_BLACK'] == R.PADDED_MAX_BLACK


def test_plan_takes_a_padded_pano_when_it_is_the_only_candidate(tmp_path, monkeypatch):
    """Every pano's store file is the top-left 13/16 (closing check C4): plan keeps them as 'padded', writes
    padded render jobs, counts padded photos and flags the cards. Kills: a 13/16 file dropped (plan then has
    no photo and refuses), a 13/16 file kept as 'full', every job written as 'full'."""
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    ids = [f'pL{i}' for i in range(4)] + [f'pR{i}' for i in range(4)]
    inputs = toy_inputs(tmp_path, monkeypatch, dims={pid: (6656, 3328) for pid in ids})
    b = tmp_path / 'b'
    R.main(['plan', *inputs, '--bundle', str(b)])
    jobs = R.read_json(b / 'render_jobs.json')['panos']
    assert jobs and {j['source_kind'] for j in jobs} == {'padded'}
    build = R.read_json(b / 'build.json')
    assert build['counts']['photos_padded'] == sum(len(j['crops']) for j in jobs) > 0
    assert build['counts']['flags'].get('padded_photo', 0) > 0
    assert '8 kept padded' in build['inputs_note']


def test_camera_rule_caps_black_in_the_pair_round():
    """The 25% black cap (``ok``) applies in the closest-pairs round, not only in the fallback (closing check
    C4): the closest padded candidate is refused, and the next one within 12 m is the pair. Kills: the cap
    removed from the pair round."""
    near = lambda j, i: 5.0  # noqa: E731
    cands = [dict(C(10.0, 'black'), padded=True), dict(C(14.0, 'ok'), padded=True)]
    assert R.pick_cameras([10.0], cands, near) == [(0, 'pair')]                     # no cap: the closest
    assert R.pick_cameras([10.0], cands, near, ok=lambda j, i: i != 0) == [(1, 'pair')]
    assert R.pick_cameras([10.0], cands[:1], near, ok=lambda j, i: i != 0) == [(None, None)]


def test_plan_pins_the_census_for_the_main_bundle(tmp_path, monkeypatch):
    """The census decides the usable and the padded panos, so it is pinned like the key: plan refuses another
    census for the main bundle and records it as pinned; a practice bundle is not held to it (closing
    check C2). The pin is the scored bundle's census, recorded in the committed build.json."""
    committed = R.read_json(R.PUBLISH_DIR / 'build.json')
    assert R.PINS['store_dims'] == committed['inputs']['store_dims']['sha256']
    monkeypatch.setattr(R, 'PUBLISH_DIR', tmp_path / 'pub')
    inputs = toy_inputs(tmp_path, monkeypatch)
    b = tmp_path / 'b'
    R.main(['plan', *inputs, '--bundle', str(b)])
    assert R.read_json(b / 'build.json')['inputs']['store_dims']['pinned'] is True
    with open(tmp_path / 'store_dims.txt', 'a', encoding='utf-8', newline='\n') as f:
        f.write('pExtra 8192 4096\n')
    with pytest.raises(SystemExit, match='--store-dims: sha256'):
        R.main(['plan', *inputs, '--bundle', str(tmp_path / 'b2')])
    assert R.pinned_input('store_dims', practice=False) and not R.pinned_input('store_dims', practice=True)
    assert R.pinned_input('panos', practice=True) and not R.pinned_input('key', practice=True)
