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
