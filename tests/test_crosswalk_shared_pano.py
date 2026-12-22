"""Shared-pano crosswalk emission (scripts/crosswalk_shared_pano.py, #210/#228)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pandas')
pytest.importorskip('scipy')
pytest.importorskip('haversine')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import crosswalk_shared_pano as csp  # noqa: E402
import geo  # noqa: E402

FR = geo.LocalFrame(40.0, -75.0)


def make_area(pano_xy, inventory_xy=((500.0, 500.0),), dets=None, heading=30.0):
    panos = []
    for i, (e, n) in enumerate(pano_xy):
        lat, lng = FR.to_latlng(e, n)
        panos.append({'panorama_id': f'p{i}', 'lat': lat, 'lng': lng, 'width': 4096, 'height': 2048,
                      'camera_heading': heading, 'source': 'mapillary'})
    return csp.Area('t', panos, dets or {}, [FR.to_latlng(*q) for q in inventory_xy])


def rel(area, xy):
    """A test-frame position in the area's own frame."""
    return area.xy(*[[v] for v in FR.to_latlng(*xy)])[0]


def test_emit_lands_where_it_aims():
    a = make_area([(0, 0), (3, 4)])
    for target in ((8.0, -5.0), (-9.0, 9.0), (0.5, 14.0)):
        want = rel(a, target)
        pano, lat, lng = csp.emit(a, 1, want)
        assert pano == 1
        assert np.hypot(*(a.xy([lat], [lng])[0] - want)) < 0.1


def test_shared_pano_keeps_neighbours_apart_and_own_panos_merge():
    # Two crossings 8 m apart; each has its own closest-to-10 m pano, and pano 2 sees both.
    a = make_area([(-14, 0), (14, 0), (0, -9)])
    xs = [{'xy': rel(a, (-4, 0)), 'panos': {0}}, {'xy': rel(a, (4, 0)), 'panos': {1}}]
    shared = csp.emit_crossings(a, xs, True, 20.0)
    own = csp.emit_crossings(a, xs, False, 20.0)
    assert len({lab[0] for lab in shared}) == 1 and len({lab[0] for lab in own}) == 2
    assert len(csp.server_clusters(a, shared)[0]) == 2
    assert len(csp.server_clusters(a, own)[0]) == 1


def test_choose_panos_falls_back_outside_the_window_and_skips_the_unreachable():
    pano_xy = np.array([[0.0, 0.0]])
    xs = [{'xy': np.array([4.0, 0.0]), 'panos': set()}, {'xy': np.array([40.0, 0.0]), 'panos': set()}]
    assert csp.choose_panos(xs, pano_xy, [0]) == {0: 0}


def test_linked_groups_never_join_one_panos_detections():
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]])
    for method in ('complete', 'average'):
        g = csp.linked_groups(xy, np.array([7, 7, 8]), 5.0, method)
        assert g[0] != g[1] and len(set(g)) == 2


def test_match_is_one_to_one_and_prefers_more_pairs():
    inv = np.array([[0.0, 0.0], [6.0, 0.0]])
    # Nearest-first would give cluster 0 to crossing 1 and leave crossing 0 empty.
    centres = np.array([[3.5, 0.0], [9.0, 0.0]])
    assert csp.match(centres, inv, 5.0).tolist() == [0, 1]
    assert (csp.match(centres[:1], inv, 5.0) >= 0).sum() == 1
    assert csp.match(np.zeros((0, 2)), inv, 5.0).tolist() == [-1, -1]


def test_sendable_is_the_production_filter():
    assert csp.sendable((0.5, 272 / 512, 0.23))
    assert not csp.sendable((0.5, 271 / 512, 0.9))       # range gate
    assert not csp.sendable((0.5, 0.80, 0.9))            # rig mask
    assert not csp.sendable((0.5, 0.6, 0.229))


def test_loss_breakdown_names_a_server_merge():
    # Pano 0 labels only crossing 0, pano 1 only crossing 1, 7 m apart: one cluster, one hit.
    base = make_area([(-7, 1), (14, 1), (3, -9)], [(0, 0), (7, 0)])

    def det(pano, target):
        p = base.panos[pano]
        e, n = rel(base, target) - base.pano_xy[pano]
        x = ((np.degrees(np.arctan2(e, n)) - p['camera_heading'] + 180) / 360) % 1
        dip = np.degrees(np.arctan(csp.ps_placement.CAMERA_HEIGHT_M / np.hypot(e, n)))
        return [x, 0.5 + dip / 180, 0.9]

    a = make_area([(-7, 1), (14, 1), (3, -9)], [(0, 0), (7, 0)],
                  {'p0': [det(0, (0, 0))], 'p1': [det(1, (7, 0))]})
    assert a.scored.all()
    assert csp.loss_breakdown(a) == {'merged by the server': 1, 'missed': 1}
