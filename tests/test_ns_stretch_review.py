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

def toy_inputs(tmp_path, monkeypatch, shift=0.0):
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
    ps = [dict(pano(f'pL{i}', st, s + shift, 0.5, 70.0), width=8192) for i, s in enumerate((18.0, 27.0, 36.0, 45.0))]
    ps += [dict(pano(f'pR{i}', st, s + shift, -0.5, 200.0), width=8192) for i, s in enumerate((58.0, 66.0, 74.0, 82.0))]
    (tmp_path / 'panos.json').write_text(json.dumps(ps), encoding='utf-8')
    (tmp_path / 'store_list.txt').write_text(''.join(f'{p["pano_id"]}.jpg 123\n' for p in ps), encoding='utf-8')
    key = {'seed': 1, 'cards': {'c001': key_card('left', views=['pL1']), 'c002': key_card('right', 60.0, 80.0)}}
    (tmp_path / 'key.json').write_text(json.dumps(key), encoding='utf-8')
    names = {'key': 'key.json', 'streets': 'streets.geojson.gz', 'panos': 'panos.json', 'store_list': 'store_list.txt'}
    monkeypatch.setattr(R, 'PINS', {k: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for k, n in names.items()})
    return ['--key', str(tmp_path / 'key.json'), '--streets', str(tmp_path / 'streets.geojson.gz'),
            '--panos', str(tmp_path / 'panos.json'), '--store-list', str(tmp_path / 'store_list.txt')]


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

    # N9: a plan that moves the photos voids the render and the page
    inputs = toy_inputs(tmp_path, monkeypatch, shift=1.5)
    R.main(['plan', *inputs, '--bundle', str(b)])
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
    job = {'pano_id': 'abcd', 'crops': [{'name': 'c001_1', 'heading_rel_deg': 33.0}], 'equirects': ['c001_1']}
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
