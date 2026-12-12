"""side_intervals: the NoSidewalk readout on planted cases with known answers (no GPU, no network)."""
import numpy as np

import geo
import ground_grid as gg
import side_intervals as si

LAT0, LNG0 = 47.6, -122.3
FRAME = geo.LocalFrame(LAT0, LNG0)
CH = si.CHANNEL


def ll(e, n):
    return FRAME.to_latlng(e, n)


def profile(ratio, observed=None, n_panos=None):
    ratio = np.asarray(ratio, dtype=float)
    n = len(ratio)
    obs = np.ones(n) if observed is None else np.asarray(observed, dtype=float)
    return {'s': np.arange(n) + 0.5, 'ratio': np.where(obs > 0, ratio, np.nan), 'observed': obs,
            'n_panos': np.ones(n, dtype=int) if n_panos is None else np.asarray(n_panos)}


def spans(out):
    return [(iv['s0'], iv['s1']) for iv in out['intervals']]


def test_partial_side_gives_one_interval():
    out = si.side_intervals(profile(np.r_[np.ones(30), np.zeros(50)]))
    assert out['verdict'] == 'partial'
    assert spans(out) == [(30.0, 80.0)]
    assert out['absent_fraction'] == 50 / 80


def test_full_side_is_absent_and_present_side_is_present():
    assert si.side_intervals(profile(np.zeros(60)))['verdict'] == 'absent'
    assert si.side_intervals(profile(np.r_[np.zeros(5), np.ones(55)]))['verdict'] == 'present'  # 5 m < min


def test_unknown_is_never_absent():
    """A stretch nobody looked at is unknown: it neither makes an interval nor counts toward absent."""
    obs = np.r_[np.ones(20), np.zeros(40), np.ones(20)]
    out = si.side_intervals(profile(np.r_[np.ones(20), np.zeros(60)], observed=obs))
    assert spans(out) == [(60.0, 80.0)]
    assert out['observed_m'] == 40.0 and out['absent_m'] == 20.0
    out = si.side_intervals(profile(np.zeros(80), observed=np.r_[np.ones(30), np.zeros(50)]))
    assert out['verdict'] == 'unobserved'


def test_short_gaps_merge_long_present_stretches_split():
    r = np.r_[np.zeros(20), np.ones(4), np.zeros(20), np.ones(20), np.zeros(15)]
    assert spans(si.side_intervals(profile(r))) == [(0.0, 44.0), (64.0, 79.0)]
    hole = np.r_[np.ones(20), np.zeros(23)]
    obs = np.ones(43); obs[30:33] = 0                       # a 3 m unobserved hole inside the absent run
    assert spans(si.side_intervals(profile(hole, observed=obs))) == [(20.0, 43.0)]


def test_min_n_panos_makes_thin_bins_unknown():
    out = si.side_intervals(profile(np.zeros(40), n_panos=np.r_[np.full(15, 2), np.ones(25, dtype=int)]),
                            si.SideIntervalParams(min_n_panos=2))
    assert spans(out) == [(0.0, 15.0)] and out['verdict'] == 'unobserved'   # 15 of 40 m observed


def test_point_at_round_trips_through_ref_segments():
    ref = gg.RefSegments({'L': [ll(0, 0), ll(100, 0), ll(100, 100)]})
    for s, d in ((30.0, 6.5), (150.0, -6.5), (60.0, -4.0)):   # away from the corner, where the other leg is nearer
        lat, lng = si.point_at(ref, 'L', s, d)
        lk = ref.lookup_enu(FRAME, *map(np.atleast_1d, FRAME.to_enu(lat, lng)))
        assert abs(lk['s'][0] - s) < 0.01 and abs(lk['d'][0] - d) < 0.01


def _street_with_views(present_until_e, length=120.0, spacing=10.0, tile_m=55.0):
    """An east-west street from e=0 to e=length. Panos sit on the centreline every ``spacing`` m and each
    takes one north-facing teacher view (1024 px, 90 deg FOV, pitch -30, as the NoSidewalk teacher views) whose
    answer is p(present) = 1 west of ``present_until_e`` and 0 east of it. Nothing looks south."""
    ref = gg.RefSegments({'st': [ll(0, 0), ll(length, 0)]})
    lo, hi = ll(-30, -30), ll(length + 30, 30)
    tiles = gg.tiles_for_bounds(lo[0], hi[0], lo[1], hi[1], tile_m=tile_m, overlap_m=30.0)
    e = spacing / 2
    while e < length:
        lat, lng = ll(e, 0)
        pose = geo.pano_pose({'lat': lat, 'lng': lng, 'camera_heading': 90.0, 'camera_pitch': None,
                              'camera_roll': None, 'source': 'gsv'})
        v = gg.footprint_from_view(pose, 0.0, 90.0, -30.0, 1.0 if e < present_until_e else 0.0, CH)
        for t in tiles:
            t.add_pano(f'p{int(e)}', [v], pose, capture_date=f'2024-{int(e) % 12 + 1:02d}')
        e += spacing
    return tiles, ref


def test_real_views_over_tiles_find_where_the_sidewalk_ends():
    """End to end with footprint_from_view input, stitched over 55 m tiles: the sidewalk ends at e=60, so the
    north side reads partial with one interval from about 60 to the street's end; the south side, never looked
    at, is unobserved."""
    tiles, ref = _street_with_views(present_until_e=60.0)
    assert len(tiles) >= 3
    out = si.readout_side_intervals(tiles, ref)
    north, south = out[('st', 1)], out[('st', -1)]
    assert south['verdict'] == 'unobserved' and south['intervals'] == []
    assert north['verdict'] == 'partial'
    assert len(north['intervals']) == 1
    iv = north['intervals'][0]
    # Views are 10 m apart and each footprint spans about +-r at range r, so the edge lands within a view gap.
    assert abs(iv['s0'] - 60.0) <= 6.0
    assert iv['s1'] >= 110.0
    # Endpoints sit on the north strip, at the middle offset.
    e0, n0 = FRAME.to_enu(iv['lat0'], iv['lng0'])
    assert abs(e0 - iv['s0']) < 0.01 and abs(n0 - 6.5) < 0.01
    # The hand-off pixel raycasts back onto the interval's midpoint, from a pano that saw it.
    h = iv['handoff']
    assert h is not None and h['range_m'] <= 15.0
    rec = tiles[0].panos[h['pano_id']]
    back = geo.detection_ground_point(rec.pose, h['x_norm'], h['y_norm'], apply_pose=False)
    me, mn = FRAME.to_enu(back.lat, back.lng)
    assert abs(me - (iv['s0'] + iv['s1']) / 2) < 0.05 and abs(mn - 6.5) < 0.05


def test_real_views_full_and_none():
    out = si.readout_side_intervals(*_street_with_views(present_until_e=-1.0))
    assert out[('st', 1)]['verdict'] == 'absent'
    out = si.readout_side_intervals(*_street_with_views(present_until_e=1e9))
    assert out[('st', 1)]['verdict'] == 'present'


def test_handoff_prefers_the_newest_capture_then_the_nearest():
    """A sidewalk may have been built since an older capture, so the newest pano that sees the spot wins even
    when an older one is nearer; past max range a pano never wins."""
    def rec(pid, e, date):
        lat, lng = ll(e, 0)
        pose = geo.pano_pose({'lat': lat, 'lng': lng, 'camera_heading': 90.0, 'camera_pitch': None,
                              'camera_roll': None, 'source': 'gsv'})
        return gg.PanoRecord(pid, pose, date)
    spot = ll(0, 6.5)
    panos = {r.pano_id: r for r in (rec('near_old', 0, '2019-05'), rec('far_new', 8, '2024-05'),
                                    rec('too_far_newest', 18, '2025-01'))}
    assert si._handoff(panos, *spot, 15.0)['pano_id'] == 'far_new'
    panos['near_new'] = rec('near_new', 1, '2024-05')
    assert si._handoff(panos, *spot, 15.0)['pano_id'] == 'near_new'
