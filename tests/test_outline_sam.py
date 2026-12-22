"""scripts/outline_sam.py: view geometry, mask to piece, grouping and the output record (no torch, no model)."""
import math

import numpy as np
import pytest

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


def test_ground_round_trip_and_no_ground_above_the_horizon():
    assert s.to_ground(at(3.0, -7.0)) == pytest.approx((3.0, -7.0))
    assert s.to_ground((0.5, 0.75)) == pytest.approx((0.0, s.CAMERA_HEIGHT_M))
    assert s.to_ground((0.5, 0.49)) is None


def test_piece_from_mask():
    view = s.View(yaw=0.0, pitch=-20.0, fov=80.0, size=256)
    mask = np.zeros((256, 256), bool)
    mask[150:156, 60:200] = True
    p = s.piece_from_mask(mask, view, 0.8, 30.0)
    r = s.rect_of(p)
    assert p['solid'] == pytest.approx(1.0) and not p['edge']
    assert r.length > 5 * r.width and abs(math.cos(r.angle)) > 0.99            # it runs east-west
    mask[150:156, :70] = True
    assert s.piece_from_mask(mask, view, 0.8, 30.0)['edge']
    assert s.piece_from_mask(np.zeros((256, 256), bool), view, 0.8, 30.0) is None


def test_distinct_masks_keep_the_best_scored_copy():
    m = np.zeros((4, 8, 8), bool)
    m[0, :4] = m[1, :4] = m[2, 5:] = True
    m[3, :2] = True                                                            # inside the first, but half its size
    assert s.distinct(m, np.array([.8, .9, .75, .7])) == [1, 2, 3]


def test_no_mask_left_is_no_piece_not_a_crash():
    assert s.distinct(np.zeros((0, 256, 256), bool), np.zeros(0)) == []


def test_two_lines_make_one_outline_round_both():
    lines = [ground_piece(0, 8, 10, .3, 0), ground_piece(0, 11, 10, .3, 2)]
    ring, how = s.shape_at(at(1, 9.5), lines)
    assert how == {'kind': 'pair', 'pieces': 2}
    for x, z in ((-5, 7.85), (5, 7.85), (5, 11.3), (-5, 11.0)):
        assert near(ring, x, z, 0.4)


def test_a_broken_line_is_joined_and_the_nearer_pair_beats_a_stop_line():
    pieces = [ground_piece(-3, 8, 4, .3, 0), ground_piece(3.2, 8.1, 4, .3, 1), ground_piece(0, 11, 10, .3, 0),
              ground_piece(0, 13, 10, .5, 0)]
    ring, how = s.shape_at(at(0, 9.5), pieces)
    assert how == {'kind': 'pair', 'pieces': 3}
    assert not near(ring, 5, 13, 1.0) and near(ring, 5.2, 8.1, 0.5)


@pytest.mark.parametrize('pieces', [
    [ground_piece(0, 8, 10, .3, 0)],                                            # one line
    [ground_piece(0, 8, 10, .3, 0), ground_piece(0, 8.8, 10, .3, 0)],            # too close (a double line)
    [ground_piece(0, 5, 10, .3, 0), ground_piece(0, 14, 10, .3, 0)],             # too far apart
    [ground_piece(0, 8, 10, .3, 0), ground_piece(0, 11, 10, .3, 40)],            # not parallel
    [ground_piece(9, 8, 6, .3, 0), ground_piece(9, 11, 6, .3, 0)],               # the mark is past both ends
    [ground_piece(0, 8, 3.4, .6, 0), ground_piece(0, 11, 3.4, .6, 0)],           # two stripes of a zebra
    [ground_piece(0, 8, 60, .3, 0), ground_piece(0, 11, 60, .3, 0)],             # lane lines down the street
    [ground_piece(-1.5, 9, 6, .6, 90), ground_piece(.2, 5, 5, .6, 90)],          # one of them points at the camera
])
def test_no_shape_without_a_real_pair(pieces):
    assert s.shape_at(at(0, 9.5), pieces) is None


def test_a_row_of_stripes_is_one_crosswalk_without_the_lane_line():
    row = [ground_piece(x, 10, 3, .6, 90) for x in np.arange(-5, 5.1, 1.25)]
    ring, how = s.shape_at(at(.6, 10), row + [ground_piece(0, 3.5, 6, .15, 90), ground_piece(12, 10, 3, .6, 90)])
    assert how == {'kind': 'row', 'pieces': 9}
    assert near(ring, -5.3, 8.5, .3) and near(ring, 5.3, 11.5, .3)
    assert s.shape_at(at(0, 20), row) is None                                   # the mark is not on it


def test_the_same_stripe_from_two_views_counts_once():
    row = [ground_piece(x, 10, 3, .6, 90) for x in (-1.25, 0, 1.25)]
    assert s.shape_at(at(0, 10), row + [ground_piece(0.05, 10.05, 3, .6, 91, score=.7)])[1]['pieces'] == 3
    two = [ground_piece(0, 10, 3, .6, 90), ground_piece(1.25, 10, 3, .6, 90), ground_piece(0, 10, 2.9, .6, 90)]
    assert s.shape_at(at(0, 10), two) is None                                   # two stripes are not a row


def test_outline_is_unwrapped_over_the_seam_and_small():
    ring, _ = s.shape_at(at(0, -9.5), [ground_piece(0, -8, 10, .3, 0), ground_piece(0, -11, 10, .3, 0)])
    xs = [x for x, _ in ring]
    assert 0 <= xs[0] < 1 and max(xs) - min(xs) < 0.25 and 4 <= len(ring) <= s.MAX_VERTICES


# --- the file -------------------------------------------------------------------------------


def test_a_piece_of_the_camera_car_is_dropped():
    assert s.on_vehicle(s.rect_of(ground_piece(.2, -4.5, 5, .5, 90)))           # a roof rail runs away from the camera
    assert not s.on_vehicle(s.rect_of(ground_piece(0, 4, 10, .3, 0)))           # a line across its path
    assert not s.on_vehicle(s.rect_of(ground_piece(0, 12, 3, .6, 90)))          # a stripe ahead


def test_a_row_is_used_only_where_the_other_source_has_nothing():
    row = [ground_piece(x, 9.5, 3, .6, 90) for x in (-2.5, -1.25, 0, 1.25, 2.5)]
    doc = prompts_doc()
    at_mark = [q for q in s.shapes_document(doc, {'P1': row}, SOURCE)['panos']['P1']['proposals'] if q['seed']]
    assert at_mark == []                                                        # the page falls back to that source
    del doc['panos']['P1']['proposals'][0]
    got = s.shapes_document(doc, {'P1': row}, SOURCE)['panos']['P1']['proposals']
    assert [(q['seed'], q['made']['kind']) for q in got][0] == ('s1', 'row')
    assert {q['made']['kind'] for q in got if q['seed'] is None} == {'component_unchanged'}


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


def test_document_seeded_unprompted_and_how_each_was_made():
    doc = s.shapes_document(prompts_doc(), {'P1': LINES}, SOURCE)
    assert (doc['schema'], doc['frame'], doc['edge']) == ('outline_proposals/1', 'equirect_norm', 'great_circle')
    p = doc['panos']['P1']
    assert p['seeds'] == prompts_doc()['panos']['P1']['seeds']
    by_seed = [(q['seed'], q['made']['prompt'], q['made']['kind']) for q in p['proposals']]
    # one shape at the mark; both line components lead to the same crosswalk, kept once; the lone one stays as it was
    assert by_seed == [('s1', 'mark', 'pair'), (None, 'vistas_component', 'pair'),
                       (None, 'vistas_component', 'component_unchanged')]
    assert {q['source'] for q in p['proposals']} == {s.SOURCE_ID} and len({q['id'] for q in p['proposals']}) == 3
    assert s.shapes_document(prompts_doc(), {'P1': LINES}, SOURCE) == doc


def test_unprompted_shapes_do_not_depend_on_the_marks():
    a, b = prompts_doc(), prompts_doc()
    b['panos']['P1']['seeds'] = []
    b['panos']['P1']['proposals'] = b['panos']['P1']['proposals'][1:]
    free = [[q for q in s.shapes_document(d, {'P1': LINES}, SOURCE)['panos']['P1']['proposals'] if q['seed'] is None]
            for d in (a, b)]
    assert free[0] == free[1] != []


def test_refuses_another_schema_and_a_pano_without_pieces():
    with pytest.raises(ValueError, match='schema'):
        s.shapes_document({**prompts_doc(), 'schema': 'x'}, {'P1': []}, SOURCE)
    with pytest.raises(ValueError, match='no pieces'):
        s.shapes_document(prompts_doc(), {}, SOURCE)
