"""outline_geom.py (issue 252): ring geometry on the sphere, against hand-computed cases."""
import json
import math
from pathlib import Path

import pytest

import outline_geom as og

CASES = json.loads((Path(__file__).parent / 'data/outline_cases.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('c', CASES['point_in_polygon'], ids=lambda c: c['name'])
def test_point_in_polygon(c):
    for x, y, want in c['points']:
        assert og.point_in_polygon(c['ring'], x, y) is want, (x, y)


def test_a_point_on_any_edge_or_corner_is_inside():
    ring = [[.31, .55], [.47, .56], [.45, .66], [.33, .64]]
    for k, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
        assert og.point_in_polygon(ring, *a), k
        dense = og.densify([a, b, b])
        x, y = dense[len(dense) // 4]                 # on the arc a-b
        assert og.point_in_polygon(ring, x, y), k


@pytest.mark.parametrize('c', CASES['distance_deg'], ids=lambda c: c['name'])
def test_distance_deg(c):
    assert og.distance_deg(c['ring'], *c['point']) == pytest.approx(c['expected'], abs=c['tol'])


def test_edges_are_great_circles():
    c = CASES['arc_midpoint']
    near = min(og.densify(c['edge'] + [[0.5, 0.9]]), key=lambda p: (abs(p[0] - c['x']) > 0.002, p[1]))
    assert (near[1] - 0.5) * 180 == pytest.approx(c['depression_deg'], abs=c['tol'])
    ring = og.densify(CASES['point_in_polygon'][0]['ring'])
    assert max(og.angle_deg(a, b) for a, b in zip(ring, ring[1:])) <= 0.5 + 1e-9


def test_unwrap():
    for c in CASES['unwrap']:
        assert og.unwrap(c['in']) == [pytest.approx(p) for p in c['out']]
    assert og.unwrap([[1.2, .5], [1.3, .5]])[0][0] == pytest.approx(.2)


def test_bowtie_is_reordered():
    b = CASES['bowtie']
    assert og.self_intersects(b['ring']) and not og.self_intersects(b['simple'])
    assert not og.self_intersects(CASES['opposite_sides']['ring'])
    fixed = og.reorder_convex(b['ring'])
    assert not og.self_intersects(fixed)
    assert sorted(map(tuple, fixed)) == sorted(map(tuple, b['ring'])) and fixed[0] == b['ring'][0]


@pytest.mark.parametrize('c', CASES['iou'], ids=lambda c: c['why'])
def test_iou(c):
    assert og.iou(c['a'], c['b']) == pytest.approx(c['expected'], abs=c['tol'])


def test_iou_of_a_ring_that_overlaps_itself():
    """Over more than one turn of x the folds cancel, as in point_in_polygon: counted here on a 1 deg grid."""
    ring = next(c['ring'] for c in CASES['point_in_polygon'] if 'more than one turn' in c['name'])
    other = [[.55, .7], [.95, .7], [.95, .8], [.55, .8]]
    both = either = 0.0
    for r in range(90, 180):
        y = (r + .5) / 180
        for k in range(360):
            a, b = (og.point_in_polygon(q, (k + .5) / 360, y) for q in (ring, other))
            both += (a and b) * math.sin(math.pi * y)
            either += (a or b) * math.sin(math.pi * y)
    assert og.iou(ring, other) == pytest.approx(both / either, abs=.01)
    assert og.iou(ring, ring) == pytest.approx(1)


def test_match_points():
    left = ('p2', [[.40, .55], [.45, .55], [.45, .60], [.40, .60]])
    right = ('p10', [[.47, .55], [.52, .55], [.52, .60], [.47, .60]])
    twin = ('p1', left[1])
    # 0.455 is 1.8 deg of yaw from left (about 1.7 deg on the sphere) and 5.4 from right.
    (pid, d, inside), hit, far = og.match_points([right, left], [(.455, .57), (.42, .57), (.8, .57)], 2.0)
    assert (pid, inside) == ('p2', False) and 1.6 < d < 1.8
    assert hit == ('p2', 0.0, True)
    assert far[0] is None and far[1] > 2 and far[2] is False
    assert og.match_points([left], [(.455, .57)], 1.0)[0][0] is None     # tolerance respected
    assert og.match_points([left, twin], [(.42, .57)], 0)[0][0] == 'p1'  # tie: by id
    with pytest.raises(TypeError):
        og.match_points([left], [(.42, .57)])                            # tol_deg has no default
