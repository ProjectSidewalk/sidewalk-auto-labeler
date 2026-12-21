"""ground_grid: planted synthetic cases with known answers (no GPU, no network)."""
import math

import numpy as np
import pytest

import geo
import ground_grid as gg

LAT0, LNG0 = 47.6, -122.3
FRAME = geo.LocalFrame(LAT0, LNG0)
CH = 'crosswalk_paint'


def ll(e, n):
    return FRAME.to_latlng(e, n)


def pose_at(e, n, heading=0.0):
    lat, lng = ll(e, n)
    return geo.pano_pose({'lat': lat, 'lng': lng, 'camera_heading': heading, 'camera_pitch': None,
                          'camera_roll': None, 'source': 'gsv'})


def band_points(e0, n0, e1, n1, step=0.5):
    L = math.hypot(e1 - e0, n1 - n0)
    k = int(L / step)
    return [(e0 + (e1 - e0) * i / k, n0 + (n1 - n0) * i / k) for i in range(k + 1)]


def peaks_for(pose, pts, conf=1.0):
    """What a perfect detector would put in this pano for ground points ``pts`` (ENU)."""
    out = []
    for e, n in pts:
        pr = geo.ground_point_to_pano(pose, *ll(e, n))
        if pr is not None:
            out.append((pr.x_norm, pr.y_norm, conf))
    return out


def add(grid, pid, e, n, pts, conf=1.0, **kw):
    pose = pose_at(e, n)
    grid.add_pano(pid, [gg.footprint_from_points(pose, peaks_for(pose, pts, conf), CH, **kw)], pose)
    return pose


def ratio_at(grid, e, n, ch=CH):
    E, N = grid.cell_centres()
    i = np.unravel_index(np.argmin((E - e) ** 2 + (N - n) ** 2), E.shape)
    return grid.ratio(ch)[i], grid, i


def test_one_crossing_seen_from_three_sides():
    g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
    pts = band_points(-6, 0, 6, 0)                       # a 12 m band running east-west
    for pid, (e, n) in {'a': (0, -10), 'b': (0, 10), 'c': (-12, -6)}.items():
        add(g, pid, e, n, pts)
    xs = gg.readout_crossings(g)
    assert len(xs) == 1
    x = xs[0]
    ce, cn = FRAME.to_enu(x['lat'], x['lng'])
    assert math.hypot(ce, cn) < 0.5
    assert gg._axis_diff(x['axis_deg'], 90.0) < 5.0
    assert x['support'] >= 2 and set(x['panos']) == {'a', 'b', 'c'}
    # Round trip: the PS hand-off pixel raycasts back onto the centroid.
    h = x['handoff']
    back = geo.detection_ground_point(g.panos[h['pano_id']].pose, h['x_norm'], h['y_norm'], apply_pose=False)
    assert geo.haversine_m(back.lat, back.lng, x['lat'], x['lng']) < 0.01


def test_two_legs_of_one_corner_stay_two_crossings():
    g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
    a = band_points(-6, 8, 6, 8)        # crosses the north-south road
    b = band_points(8, -6, 8, 6)        # crosses the east-west road
    for pid, (e, n) in {'p0': (0, 0), 'p1': (0, 15), 'p2': (15, 0)}.items():
        add(g, pid, e, n, a + b)
    ref = gg.RefSegments({'ns': [ll(0, -40), ll(0, 40)], 'ew': [ll(-40, 0), ll(40, 0)]})
    xs = gg.readout_crossings(g, ref)
    assert len(xs) == 2
    axes = sorted(round(x['axis_deg']) % 180 for x in xs)
    assert gg._axis_diff(axes[0], 0.0) < 10 and gg._axis_diff(axes[1], 90.0) < 10


def test_far_view_blurs_more_than_near_view():
    pts = band_points(-1, 0, 1, 0)

    def evidence_area(dist):
        g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
        add(g, 'p', 0, -dist, pts, observe=False)
        return int((g.evidence[CH] > 0.1).sum())

    assert evidence_area(20.0) > evidence_area(5.0)


def test_one_pano_cannot_outvote_two():
    g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
    spot_a, spot_b = [(5.5, 5.5)], [(-5.5, -5.5)]   # cell centres
    pose = pose_at(0, 0)
    g.add_pano('many', [gg.footprint_from_points(pose, peaks_for(pose, spot_a), CH) for _ in range(10)], pose)
    add(g, 'x', 0, -3, spot_b)
    add(g, 'y', -3, 0, spot_b)
    _, _, ia = ratio_at(g, 5.5, 5.5)
    _, _, ib = ratio_at(g, -5.5, -5.5)
    assert g.evidence[CH][ia] <= 1.0 + 1e-9 and g.support[CH][ia] == 1
    assert g.evidence[CH][ib] > 1.5 and g.support[CH][ib] == 2


def test_lookalike_seen_once_fades_when_others_look():
    g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
    spot = band_points(-1, 0, 1, 0)
    add(g, 'saw', 0, -8, spot, conf=0.6)
    add(g, 'empty1', 0, 8, [])                    # observe the same ground, detect nothing
    add(g, 'empty2', 8, 0, [])
    r, _, _ = ratio_at(g, 0, 0)
    assert 0.1 < r < 0.35
    assert gg.readout_crossings(g) == []


@pytest.mark.parametrize('order', ['wide_first', 'tight_first'])
def test_views_combine_per_view_not_per_layer(order):
    """One pano, two views: a wide view that looked and saw nothing, and a weaker tight view with a peak. The
    cell takes the better-observing view whole, so the ratio is the wide view's 0, never 0.6/1."""
    g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
    pose = pose_at(0, -8)
    wide = gg.footprint_from_mask(pose, 0.0, CH, view_weight=1.0)
    tight = gg.footprint_from_points(pose, peaks_for(pose, [(0.0, 0.0)]), CH, view_weight=0.6, observe=False)
    views = [wide, tight] if order == 'wide_first' else [tight, wide]
    g.add_pano('p', views, pose)
    r, _, _ = ratio_at(g, 0, 0)
    assert r < 0.05


def test_weights_are_not_normalised_and_dates_are_kept():
    g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
    pose = pose_at(0, 0)
    g.add_pano('old', [gg.footprint_from_mask(pose, 1.0, CH, view_weight=0.5)], pose, capture_date='2011-07')
    assert abs(g.observed.max() - 0.5) < 1e-4
    assert abs(np.nanmax(g.ratio(CH)) - 1.0) < 1e-4
    assert g.panos['old'].capture_date == '2011-07'
    with pytest.raises(ValueError):
        g.add_pano('old', [], pose)


def test_footprint_from_view_covers_its_frustum_only():
    g = gg.GroundGrid(LAT0, LNG0, extent_m=80.0)
    pose = pose_at(0, 0, heading=0.0)
    g.add_pano('p', [gg.footprint_from_view(pose, 90.0, 90.0, -30.0, 1.0, 'sidewalk_present')], pose)
    assert ratio_at(g, 8, 0, 'sidewalk_present')[0] > 0.9          # east: inside the view
    assert np.isnan(ratio_at(g, -8, 0, 'sidewalk_present')[0])     # west: never seen


def test_ref_segments_s_side_d_on_an_l_shape():
    ref = gg.RefSegments({'L': [ll(0, 0), ll(100, 0), ll(100, 100)]})
    lk = ref.lookup_enu(FRAME, np.array([50.0, 105.0]), np.array([5.0, 50.0]))
    assert np.allclose(lk['s'], [50.0, 150.0], atol=0.01)
    assert list(lk['side']) == [1, -1]                  # north of an eastbound leg is left; east of northbound, right
    assert np.allclose(lk['d'], [5.0, -5.0], atol=0.01)
    assert np.allclose(lk['dir_deg'], [90.0, 0.0], atol=0.01)
    g = gg.GroundGrid(LAT0, LNG0, extent_m=20.0)
    assert ref.lookup_grid(g)['s'].shape == g.observed.shape


def test_side_profile_transition_stitched_over_tiles():
    """Present-evidence on s in [0, 40] m and observed-but-empty on [40, 100] m along a 6 m strip: the
    stitched profile reads ~1 then ~0, switching within 2 m of 40, across a tile seam at s = 50."""
    lat_a, lng_a = ll(0, 0)
    lat_b, lng_b = ll(100, 0)
    ref = gg.RefSegments({'side_st': [(lat_a, lng_a), (lat_b, lng_b)]})
    lo, hi = ll(-5, -15), ll(105, 15)
    tiles = gg.tiles_for_bounds(lo[0], hi[0], lo[1], hi[1], tile_m=55.0, overlap_m=10.0)
    assert len(tiles) >= 2
    for t in tiles:
        lk = ref.lookup_grid(t)
        strip = (lk['d'] >= 4) & (lk['d'] <= 8) & (lk['s'] > 0) & (lk['s'] < 100) & (lk['dist'] < 9)
        t.observed[strip] = 1.0
        t._channel('sidewalk_present')[strip & (lk['s'] < 40)] = 1.0
        t.n_panos[strip] = 1
    prof = gg.side_profiles(tiles, ref, 'sidewalk_present', d_range=(4, 8))[('side_st', 1)]
    s, r = prof['s'], prof['ratio']
    assert np.nanmean(r[(s > 2) & (s < 38)]) > 0.95
    assert np.nanmean(r[(s > 42) & (s < 98)]) < 0.05
    edge = s[np.flatnonzero(np.nan_to_num(r) < 0.5)[0]]
    assert abs(edge - 40) <= 2
    # The overlap is counted once: each bin's observed equals the strip's cells in it (4 or 5 per 1 m bin).
    assert prof['observed'][(s > 45) & (s < 55)].max() <= 5.0 + 1e-9


def test_long_segment_reads_the_same_s_in_distant_tiles():
    """s is tied to the segment, not the tile: a 20 km east-west street at 42N gives the same s for the same
    ground point whether looked up from a tile at its west end or one 10 km east."""
    lat0 = 42.0
    f = geo.LocalFrame(lat0, -71.0)
    ref = gg.RefSegments({'long': [f.to_latlng(0, 0), f.to_latlng(20000, 0)]})
    pt = f.to_latlng(10000, 5)
    for tile_e in (0.0, 10000.0, 20000.0):
        tf = geo.LocalFrame(*f.to_latlng(tile_e, 2000.0))
        e, n = tf.to_enu(*pt)
        lk = ref.lookup_enu(tf, np.array([e]), np.array([n]))
        assert abs(lk['s'][0] - 10000.0) < 0.05
        assert abs(lk['d'][0] - 5.0) < 0.05


def test_pano_record_keeps_its_own_observed_cells_and_evidence():
    """add_pano records, per pano, the cells it observed (>= OBSERVED_EPS, sorted), its weight there and its
    evidence per channel: for a lone pano these equal the grid's own layers at those cells."""
    lat0, lng0 = 47.6, -122.3
    g = gg.GroundGrid(lat0, lng0, extent_m=60.0)
    pose = geo.pano_pose({'lat': lat0, 'lng': lng0, 'camera_heading': 0.0, 'camera_pitch': None,
                          'camera_roll': None, 'source': 'gsv'})
    v = gg.footprint_from_view(pose, 0.0, 90.0, -30.0, 0.6, 'ch', view_weight=0.2)   # splat floor 0.2 e^-2 < EPS
    g.add_pano('a', [v], pose)
    rec = g.panos['a']
    want = np.flatnonzero(g.observed.ravel() >= gg.OBSERVED_EPS)
    assert len(want) and np.array_equal(rec.observed_cells, want)
    assert (g.observed.ravel() > 0).sum() > len(want)          # some cells fall under OBSERVED_EPS
    assert np.allclose(rec.observed_w, g.observed.ravel()[want], rtol=1e-6)
    assert np.allclose(rec.cell_evidence['ch'], g.evidence['ch'].ravel()[want], rtol=1e-6)
