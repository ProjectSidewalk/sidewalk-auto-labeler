"""scripts/outline_sam.py: view geometry, mask to piece, grouping and the output record (no torch, no model)."""
import hashlib
import itertools
import json
import math

import numpy as np
import pytest
from PIL import Image

import outline_sam as s


def ground_piece(cx, cz, length, width, angle_deg, **kw):
    """A piece whose outline is a length x width rectangle on the ground at (east cx, north cz) metres."""
    a = math.radians(angle_deg)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    ring = [np.array([cx, cz]) + i * length / 2 * u + j * width / 2 * v for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return {'hull': [s.from_ground(p) for p in ring], 'score': 0.9, 'hat': 40.0, 'solid': 0.95, 'edge': False, **kw}


def at(x, z):
    return s.from_ground((x, z))


def near(ring, x, z, tol):
    return min(math.dist(s.to_ground(v), (x, z)) for v in ring) < tol


def test_view_round_trip_and_directions():
    view = s.View(yaw=170.0, pitch=-20.0, fov=80.0, size=64)
    xy = view.to_equirect(np.array([[32.0, 32.0], [64.0, 32.0], [32.0, 64.0]]))
    assert xy[0] == pytest.approx([(170 + 180) / 360, (90 + 20) / 180])        # the centre pixel is the axis
    assert xy[1][0] < 0.1                                                     # right of it is past the 0/360 seam
    assert xy[2][1] == pytest.approx((90 + 60) / 180)                          # the bottom edge is 40 deg lower
    assert view.to_pixels(xy) == pytest.approx(np.array([[32, 32], [64, 32], [32, 64]]), abs=1e-6)
    assert np.isnan(view.to_pixels(np.array([[0.47, 0.39]]))).all()           # behind the view


def test_render_reads_the_right_side_of_the_seam():
    src = np.zeros((90, 180, 3), np.uint8)
    src[:, :90, 0] = 200                                                       # west half red
    img = s.View(yaw=180.0, pitch=0.0, fov=60.0, size=32).render(src)          # looks across the seam
    assert img[16, 4, 0] == 0 and img[16, 28, 0] == 200
    src[:, 0], src[:, -1] = 100, 60                                            # the two columns that meet at the seam
    img = s.View(yaw=180.0, pitch=0.0, fov=4.0, size=33).render(src)
    assert img[16, 16, 0] == 80                                                # half of each, not one of them twice


def test_ground_round_trip_and_no_ground_above_the_horizon():
    assert s.to_ground(at(3.0, -7.0)) == pytest.approx((3.0, -7.0))
    assert s.to_ground((0.5, 0.75)) == pytest.approx((0.0, s.CAMERA_HEIGHT_M))
    assert s.to_ground((0.5, 0.49)) is None


def test_piece_from_mask():
    view = s.View(yaw=0.0, pitch=-20.0, fov=80.0, size=256)
    mask = np.zeros((256, 256), bool)
    mask[150:156, 60:200] = True
    h = np.full((256, 256), 30.0)
    p = s.piece_from_mask(mask, view, 0.8, h)
    r = s.rect_of(p)
    assert p['solid'] == pytest.approx(1.0) and not p['edge']
    assert r.length > 5 * r.width and abs(math.cos(r.angle)) > 0.99            # it runs east-west
    mask[150:156, :70] = True
    assert s.piece_from_mask(mask, view, 0.8, h)['edge']
    assert s.piece_from_mask(np.zeros((256, 256), bool), view, 0.8, h) is None


def test_piece_limits_are_for_the_part_that_is_kept():
    view, h = s.View(0.0, -20.0, 80.0, 256), np.full((256, 256), 30.0)
    dots = np.zeros((256, 256), bool)
    dots[100:103:2, 20:100:2] = dots[120:125, 120:127] = True                   # 80 single pixels and one of 35
    assert dots.sum() >= s.MIN_AREA_PX and s.piece_from_mask(dots, view, 0.8, h) is None
    line = np.zeros((256, 256), bool)
    line[150:156, 60:200] = line[200:206, 60:190] = True
    h[150:156] = 5.0                                                            # the longer line is no brighter
    assert h[line].mean() >= s.MIN_MASK_HAT and s.piece_from_mask(line, view, 0.8, h) is None
    ragged = np.zeros((256, 256), bool)
    ragged[100:104, 60:160] = ragged[100:200, 60:64] = True                     # an L: far less than its hull
    assert s.piece_from_mask(ragged, view, 0.8, np.full((256, 256), 30.0)) is None


def test_prompts_are_bright_spots_on_the_ground():
    view = s.View(0.0, 0.0, 80.0, 256)                                          # the horizon is row 128
    h = np.zeros((256, 256))
    for r in (40, 200):
        h[r - 2:r + 3, 98:103] = 50.0
    h[218:223, 198:203] = s.MIN_HAT - 1                                         # too dim
    assert [(int(c), int(r)) for c, r in s.prompt_points(h, view)] == [(99, 199)]


def test_distinct_masks_keep_the_best_scored_copy():
    m = np.zeros((4, 8, 8), bool)
    m[0, :4] = m[1, :4] = m[2, 5:] = True
    m[3, :2] = True                                                            # inside the first, but half its size
    assert s.distinct(m, np.array([.8, .9, .75, .7])) == [1, 2, 3]


def on_stripes(p, pieces):
    return s.on_stripes(p, [s.rect_of(q) for q in pieces], pieces)


def test_no_mask_left_is_no_piece_not_a_crash():
    assert s.distinct(np.zeros((0, 256, 256), bool), np.zeros(0)) == []


def test_a_vertical_or_balanced_direction_has_a_frame_or_no_outline():
    for up in (1.0, -1.0):
        assert np.isfinite(np.array(s._frame(np.array([0.0, up, 0.0])))).all()
    under = [at(x, z) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]           # a ring round the camera's foot
    assert np.isfinite(np.array(s.outline(under))).all()
    assert s.outline([(0.15, 0.25), (0.65, 0.75)]) is None                      # directions that cancel out exactly


def test_unwrap_never_starts_at_one():
    assert s.unwrap([[0.9999996, 0.6], [0.0001, 0.6]]) == [[0.0, 0.6], [0.0001, 0.6]]
    assert str(s.unwrap([[0.0001, 0.6], [0.9999999, 0.6]])[1][0]) == '0.0'         # not -0.0: the id hashes the text


def test_a_patch_or_blob_on_a_stripe_does_not_hide_the_stripe():
    row = [ground_piece(x, 10, 3, .6, 90) for x in (-1.25, 0, 1.25)]
    for extra in (ground_piece(0, 10, .5, .4, 90, score=.99), ground_piece(-.6, 10, 3, 1.9, 90, score=.99)):
        assert on_stripes((0, 10), row + [extra])


def test_two_lines_make_one_outline_round_both():
    lines = [ground_piece(0, 8, 10, .3, 0), ground_piece(0, 11, 10, .3, 2)]
    ring, how = s.shape_at(at(1, 9.5), lines)
    assert how == {'kind': 'pair', 'pieces': 2}
    for x, z in ((-5, 7.85), (5, 7.85), (5, 11.3), (-5, 11.0)):
        assert near(ring, x, z, 0.4)


def test_a_broken_line_is_joined():
    pieces = [ground_piece(-3, 8, 4, .3, 0), ground_piece(3.2, 8.1, 4, .3, 1), ground_piece(0, 11, 10, .3, 0)]
    ring, how = s.shape_at(at(0, 9.5), pieces)
    assert how == {'kind': 'pair', 'pieces': 3} and near(ring, 5.2, 8.1, 0.5)


def test_the_nearer_pair_beats_a_stop_line_in_any_order():
    near_line, far_line, stop = ground_piece(0, 8, 10, .3, 0), ground_piece(0, 11, 10, .3, 0), ground_piece(0, 13, 12, .5, 0)
    for pieces in ([near_line, far_line, stop], [stop, near_line, far_line]):
        ring, _ = s.shape_at(at(0, 9.5), pieces)
        assert near(ring, 5, 11.15, .3) and not near(ring, 5, 13, 1.0)


@pytest.mark.parametrize('pieces', [
    [ground_piece(0, 8, 10, .3, 0)],                                            # one line
    [ground_piece(0, 8, 10, .3, 0), ground_piece(0, 8.8, 10, .3, 0)],            # too close (a double line)
    [ground_piece(0, 5, 10, .3, 0), ground_piece(0, 14, 10, .3, 0)],             # too far apart
    [ground_piece(0, 8, 10, .3, 0), ground_piece(0, 11, 10, .3, 40)],            # not parallel
    [ground_piece(9, 8, 6, .3, 0), ground_piece(9, 11, 6, .3, 0)],               # the mark is past both ends
    [ground_piece(0, 8, 3.4, .6, 0), ground_piece(0, 11, 3.4, .6, 0)],           # two stripes of a zebra
    [ground_piece(-4, 8, 10, .3, 0), ground_piece(4, 11, 10, .3, 0)],            # hardly beside each other
    [ground_piece(0, 8, 60, .3, 0), ground_piece(0, 11, 60, .3, 0)],             # lane lines down the street
    [ground_piece(-1.5, 9, 6, .6, 90), ground_piece(.2, 5, 5, .6, 90)],          # one of them points at the camera
])
def test_no_shape_without_a_real_pair(pieces):
    assert s.shape_at(at(0, 9.5), pieces) is None


def test_stripes_veto_the_pair_that_two_of_them_would_make(monkeypatch):
    row = [ground_piece(x, 10, 5, .6, 90) for x in np.arange(-5, 5.1, 1.25)]     # a zebra seen square on
    mark = at(.6, 10)
    assert s.shape_at(mark, row) is None                                        # left to the page's next source
    monkeypatch.setattr(s, 'on_stripes', lambda *a: False)
    ring, _ = s.shape_at(mark, row)                                             # without the veto: a strip of it
    assert not near(ring, -5, 10, 3.0) and not near(ring, 5, 10, 2.0)


def test_on_stripes():
    row = [ground_piece(x, 10, 3, .6, 90) for x in (-1.25, 0, 1.25)]
    assert on_stripes((0, 10), row) and not on_stripes((0, 20), row)            # the mark is not on it
    assert not on_stripes((0, 10), row[:2] + [ground_piece(0, 10, 2.9, .6, 90)])   # the same stripe from two views
    assert not on_stripes((0, 10), row[:2] + [{**row[2], 'edge': True}])        # a cut-off stripe has no known size
    assert not on_stripes((0, 10), row[:2] + [ground_piece(6, 10, 3, .6, 90)])  # too far along to be the next one


def test_a_fragment_of_a_line_is_not_another_stripe():
    lines = [ground_piece(0, 9, 3.5, .3, 0), ground_piece(0, 11, 3.5, .3, 0)]
    assert not on_stripes((0, 10), lines + [ground_piece(1, 9, 1.8, .3, 0, score=.99)])
    assert s.shape_at(at(0, 10), lines + [ground_piece(1, 9, 1.8, .3, 0, score=.99)])


def test_on_stripes_does_not_depend_on_the_order_of_the_pieces():
    a, b, c = ground_piece(0, 10, 3, .6, 90), ground_piece(1.25, 10, 3, .6, 90), ground_piece(2.2, 11.1, 3, .6, 77)
    got = {on_stripes((1, 10), list(o)) for o in itertools.permutations((a, b, c))}
    assert got == {True}


def test_outline_is_unwrapped_over_the_seam_and_small():
    ring, _ = s.shape_at(at(0, -9.5), [ground_piece(0, -8, 10, .3, 0), ground_piece(0, -11, 10, .3, 0)])
    xs = [x for x, _ in ring]
    assert 0 <= xs[0] < 1 and max(xs) - min(xs) < 0.25
    circle = [at(3 * math.cos(t), 10 + 3 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
    assert 4 <= len(s.outline(circle)) <= s.MAX_VERTICES
    assert s.outline([(0.5, 0.6), (0.5, 0.52), (0.95, 0.52), (0.05, 0.52)]) is None   # wider than a plane can show


# --- the file -------------------------------------------------------------------------------


def test_a_piece_of_the_camera_car_is_dropped():
    assert s.on_vehicle(s.rect_of(ground_piece(.2, -4.5, 5, .5, 90)))           # a roof rail runs away from the camera
    assert not s.on_vehicle(s.rect_of(ground_piece(0, 4, 10, .3, 0)))           # a line across its path
    assert not s.on_vehicle(s.rect_of(ground_piece(0, 12, 3, .6, 90)))          # a stripe ahead


def prompts_doc():
    seeds = [{'id': 's1', 'kind': 'mark', 'x': at(0, 9.5)[0], 'y': at(0, 9.5)[1], 'unsure': False},
             {'id': 's2', 'kind': 'mark', 'x': at(-20, 1)[0], 'y': at(-20, 1)[1], 'unsure': False}]

    def comp(x, z, w=2.0, d=.5):
        return [at(x + i * w, z + j * d) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    props = [{'id': 'v0', 'source': 'vistas_grid', 'seed': 's1', 'vertices': comp(0, 9.5), 'score': None},
             {'id': 'v1', 'source': 'vistas_grid', 'seed': None, 'vertices': comp(0, 8), 'score': None},
             {'id': 'v2', 'source': 'vistas_grid', 'seed': None, 'vertices': comp(0, 11), 'score': None},
             {'id': 'v3', 'source': 'vistas_grid', 'seed': None, 'vertices': comp(20, 0), 'score': None}]
    return {'schema': 'outline_proposals/1', 'label_type': 'Crosswalk', 'frame': 'equirect_norm',
            'edge': 'great_circle', 'sources': [{'id': 'marks'}, {'id': 'vistas_grid'}],
            'panos': {'P1': {'mode': 'seeded', 'seeds': seeds, 'proposals': props}}}


LINES = [ground_piece(0, 8, 10, .3, 0), ground_piece(0, 11, 10, .3, 0)]
SOURCE = {'id': s.SOURCE_ID, 'model': s.MODEL, 'revision': 'r', 'params': {}, 'input_sha256': 'h'}


def test_only_pairs_at_marks_are_proposed():
    doc = s.shapes_document(prompts_doc(), {'P1': LINES}, SOURCE)
    assert (doc['schema'], doc['frame'], doc['edge']) == ('outline_proposals/1', 'equirect_norm', 'great_circle')
    assert [q['id'] for q in doc['sources']] == ['marks', 'sam21']
    p = doc['panos']['P1']
    assert p['seeds'] == prompts_doc()['panos']['P1']['seeds']
    [q] = p['proposals']                                                        # none at s2, none unprompted
    assert (q['seed'], q['source'], q['made']) == ('s1', 'sam21', {'prompt': 'mark', 'kind': 'pair', 'pieces': 2})
    # the id outline_proposals.py gives the same content: an export joins back on it
    text = json.dumps(['sam21', 's1', q['vertices']], separators=(',', ':'))
    assert q['id'] == 'v' + hashlib.sha256(text.encode()).hexdigest()[:8]


def test_a_pano_that_hides_its_marks_gets_nothing():
    doc = prompts_doc()
    doc['panos']['P1']['mode'] = 'upfront'
    assert s.shapes_document(doc, {'P1': LINES}, SOURCE)['panos']['P1']['proposals'] == []


# --- the commands ---------------------------------------------------------------------------


class FakeSam:
    made = 0

    def __init__(self, model, revision, device):
        FakeSam.made += 1
        self.provenance = {'model': model, 'revision': revision}

    def pieces(self, img, view):
        return LINES if (view.yaw, view.fov) == (0, 80.0) else []


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'Sam', FakeSam)
    monkeypatch.setattr(s, 'VIEW_PX', 8)
    monkeypatch.setattr(s, 'views', lambda: [s.View(0, -22.0, 80.0, 8), s.View(45, -22.0, 80.0, 8)])
    FakeSam.made = 0
    Image.new('RGB', (64, 32)).save(tmp_path / 'P1.jpg')
    (tmp_path / 'ids').write_text('P1\nP1\n')
    (tmp_path / 'marks.json').write_text(json.dumps(prompts_doc()))

    def go(cmd, *more):
        first = ['--ids', 'ids', '--images', '.'] if cmd == 'pieces' else ['--prompts', 'marks.json', '--pieces', 'pc']
        s.main([cmd, *first, '--out', 'pc' if cmd == 'pieces' else 'sam.json', *more])
    monkeypatch.chdir(tmp_path)
    return go


def test_the_two_commands_end_to_end(run, tmp_path, capsys):
    run('pieces')
    assert capsys.readouterr().out.startswith('1/1: 2 pieces')                  # an id given twice runs once
    run('pieces')
    assert FakeSam.made == 1                                                    # nothing left to do, no model
    run('shapes')
    doc = json.loads((tmp_path / 'sam.json').read_text())
    assert [q['seed'] for q in doc['panos']['P1']['proposals']] == ['s1']
    assert doc['sources'][1]['revision'] == s.REVISION


def test_pieces_refuses_before_the_model_loads(run, tmp_path):
    run('pieces')
    with pytest.raises(ValueError, match='another model'):
        run('pieces', '--revision', 'other')
    Image.new('RGB', (64, 32), 'white').save(tmp_path / 'P1.jpg')
    with pytest.raises(ValueError, match='not the one'):
        run('pieces')
    (tmp_path / 'pc/P1.json').unlink()
    Image.new('RGB', (64, 30)).save(tmp_path / 'P1.jpg')
    with pytest.raises(ValueError, match='not 2:1'):
        run('pieces')
    assert FakeSam.made == 1


@pytest.mark.parametrize('stray', [{'a': 1}, [1], {'schema': 'sam_pieces/1'}])      # /1 had another piece rule
def test_pieces_refuses_a_folder_with_anything_else_in_it(run, tmp_path, stray):
    (tmp_path / 'pc').mkdir()
    (tmp_path / 'pc/x.json').write_text(json.dumps(stray))
    with pytest.raises(ValueError, match='sam_pieces/2'):
        run('pieces')


@pytest.mark.parametrize('key, value', [('params', {}), ('schema', 'sam_pieces/1')])
def test_mixed_pieces_are_refused(run, tmp_path, key, value):
    run('pieces')
    one = json.loads((tmp_path / 'pc/P1.json').read_text())
    (tmp_path / 'pc/P2.json').write_text(json.dumps({**one, key: value}))
    with pytest.raises(ValueError, match='other settings|sam_pieces/2'):
        run('pieces')
    doc = prompts_doc()
    doc['panos']['P2'] = doc['panos']['P1']
    (tmp_path / 'marks.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='2 different'):
        run('shapes')


def test_shapes_says_what_is_wrong(run, tmp_path):
    with pytest.raises(ValueError, match='1 of 1 panos have no pieces'):
        run('shapes')
    (tmp_path / 'marks.json').write_text('{"schema": "x"}')
    with pytest.raises(ValueError, match='schema'):
        run('shapes')
    (tmp_path / 'marks.json').write_text(json.dumps({**prompts_doc(), 'panos': {}}))
    with pytest.raises(ValueError, match='names no pano'):
        run('shapes')
