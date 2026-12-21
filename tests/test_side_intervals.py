"""side_intervals: the NoSidewalk readout on planted cases with known answers (no GPU, no network)."""
import numpy as np
import pytest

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


def _pose(e, n=0.0):
    lat, lng = ll(e, n)
    return geo.pano_pose({'lat': lat, 'lng': lng, 'camera_heading': 90.0, 'camera_pitch': None,
                          'camera_roll': None, 'source': 'gsv'})


def _add(tiles, pid, views, pose, only_touched=False, **kw):
    """Add one pano to every tile, or (``only_touched``) only to the tiles its views reach, as a city run would."""
    for t in tiles:
        if not only_touched or t._window(views) is not None:
            t.add_pano(pid, views, pose, **kw)


def _street_with_views(present_until_e, length=120.0, spacing=10.0, tile_m=55.0, heading_deg=0.0,
                       only_touched=False, camera_height=geo.DEFAULT_CAMERA_HEIGHT_M, absent_value=0.0):
    """An east-west street from e=0 to e=length. Panos sit on the centreline every ``spacing`` m and each
    takes one teacher view (1024 px, 90 deg FOV, pitch -30, as the NoSidewalk teacher views) facing
    ``heading_deg`` (0 = north, 180 = south) whose answer is p(present) = 1 west of ``present_until_e`` and 0 east
    of it. Nothing looks the other way."""
    ref = gg.RefSegments({'st': [ll(0, 0), ll(length, 0)]})
    lo, hi = ll(-30, -30), ll(length + 30, 30)
    tiles = gg.tiles_for_bounds(lo[0], hi[0], lo[1], hi[1], tile_m=tile_m, overlap_m=30.0)
    e = spacing / 2
    while e < length:
        pose = _pose(e)
        v = gg.footprint_from_view(pose, heading_deg, 90.0, -30.0, 1.0 if e < present_until_e else absent_value, CH,
                                   camera_height=camera_height)
        _add(tiles, f'p{int(e)}', [v], pose, only_touched, capture_date=f'2024-{int(e) % 12 + 1:02d}',
             camera_height=camera_height)
        e += spacing
    return tiles, ref


def _rec_of(tiles, pid):
    return next(t.panos[pid] for t in tiles if pid in t.panos)


def _back_to_enu(tiles, h):
    rec = _rec_of(tiles, h['pano_id'])
    back = geo.detection_ground_point(rec.pose, h['x_norm'], h['y_norm'], camera_height=rec.camera_height,
                                      apply_pose=False)
    return FRAME.to_enu(back.lat, back.lng)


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
    # Endpoints sit on the north strip, at the middle offset (s1 is clipped to the segment's end).
    e0, n0 = FRAME.to_enu(iv['lat0'], iv['lng0'])
    assert abs(e0 - iv['s0']) < 0.01 and abs(n0 - 6.5) < 0.01
    e1, n1 = FRAME.to_enu(iv['lat1'], iv['lng1'])
    assert abs(e1 - min(iv['s1'], 120.0)) < 0.01 and abs(n1 - 6.5) < 0.01
    # The hand-off pixel raycasts back onto the interval's anchor (an absent bin near its middle), from a pano
    # that looked there and whose own answer was absent.
    h = iv['handoff']
    assert h is not None and h['range_m'] <= 15.0 and h['own_absent'] is True
    assert abs(iv['anchor_s'] - (iv['s0'] + iv['s1']) / 2) <= 1.0
    assert int(h['pano_id'][1:]) > 60                      # panos east of 60 answered absent
    me, mn = _back_to_enu(tiles, h)
    assert abs(me - iv['anchor_s']) < 0.05 and abs(mn - 6.5) < 0.05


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


# -- review 1 (PR 233): hand-off pano choice (S1) ------------------------------------------------------------

def _north_handoff(out):
    ivs = out[('st', 1)]['intervals']
    assert len(ivs) == 1 and ivs[0]['handoff'] is not None
    return ivs[0]


def test_handoff_pano_looked_at_the_interval():
    """A newer pano in range that only looked south never saw the north side, so it cannot be the hand-off."""
    tiles, ref = _street_with_views(present_until_e=-1.0)
    pose = _pose(58.0)
    _add(tiles, 'south_only_new', [gg.footprint_from_view(pose, 180.0, 90.0, -30.0, 0.0, CH)], pose,
         capture_date='2026-01')
    iv = _north_handoff(si.readout_side_intervals(tiles, ref))
    assert iv['handoff']['pano_id'] != 'south_only_new'


def test_handoff_prefers_a_pano_whose_own_answer_was_absent():
    """Three older panos per station say absent and one 2025 pano says present: the side reads absent (ratio
    0.25 < tau), so the label goes on a capture that showed no sidewalk, not on the newest one that disagrees."""
    ref = gg.RefSegments({'st': [ll(0, 0), ll(120.0, 0)]})
    lo, hi = ll(-30, -30), ll(150, 30)
    tiles = gg.tiles_for_bounds(lo[0], hi[0], lo[1], hi[1], tile_m=55.0, overlap_m=30.0)
    for e in np.arange(5.0, 120.0, 10.0):
        for k, (val, date) in enumerate(((0.0, '2019-05'), (0.0, '2020-05'), (0.0, '2021-05'), (1.0, '2025-05'))):
            pose = _pose(e)
            v = gg.footprint_from_view(pose, 0.0, 90.0, -30.0, val, CH)
            _add(tiles, f'{"new" if val else "old"}{k}_{int(e)}', [v], pose, capture_date=date)
    out = si.readout_side_intervals(tiles, ref)
    assert out[('st', 1)]['verdict'] == 'absent'
    iv = _north_handoff(out)
    assert iv['handoff']['pano_id'].startswith('old')
    assert iv['handoff']['own_absent'] is True


def test_handoff_anchors_on_an_absent_bin_not_the_midpoint(monkeypatch):
    """Two absent runs merged across a 4 m present gap that holds the interval's midpoint: the hand-off pixel
    must land on an absent bin, not on the sidewalk in the gap."""
    tiles, ref = _street_with_views(present_until_e=-1.0)
    r = np.r_[np.ones(10), np.zeros(20), np.ones(4), np.zeros(20), np.ones(10)]
    prof = profile(r)
    monkeypatch.setattr(si.gg, 'side_profiles', lambda *a, **k: {('st', 1): prof})
    iv = _north_handoff(si.readout_side_intervals(tiles, ref))
    assert (iv['s0'], iv['s1']) == (10.0, 54.0)
    me, mn = _back_to_enu(tiles, iv['handoff'])
    assert r[int(me)] == 0.0 and abs(mn - 6.5) < 0.05


# -- review 1: chained merges (S2), verdict vs intervals (S3) ------------------------------------------------

def test_scattered_absent_bins_do_not_chain_into_an_interval():
    r = np.ones(60); r[::6] = 0                    # 1 m absent every 6 m: mostly present
    out = si.side_intervals(profile(r))
    assert out['intervals'] == [] and out['verdict'] == 'present'
    two = np.r_[np.ones(10), np.zeros(3), np.ones(5), np.zeros(3), np.ones(10)]   # 6 m absent, 11 m span
    assert si.side_intervals(profile(two))['intervals'] == []
    obs = np.ones(31); obs[13:18] = 0             # the same two runs across a 5 m unobserved hole
    assert si.side_intervals(profile(two, observed=obs))['intervals'] == []


def test_a_long_run_survives_noise_next_to_it():
    """Blips beside a real run do not dilute it away: the run is kept on its own."""
    r = np.r_[np.zeros(20), np.ones(5), np.zeros(1), np.ones(5), np.zeros(1), np.ones(28)]
    assert spans(si.side_intervals(profile(r))) == [(0.0, 20.0)]
    assert spans(si.side_intervals(profile(r[::-1]))) == [(40.0, 60.0)]    # blips before the run, too


def test_absent_verdict_always_carries_an_interval():
    out = si.side_intervals(profile(np.zeros(8)))                 # shorter than min_absent_m
    assert out['verdict'] == 'absent' and spans(out) == [(0.0, 8.0)]
    assert out['intervals'][0]['from_verdict'] is True
    obs = np.ones(24); obs[9:15] = 0                              # two 9 m runs split by a 6 m hole
    out = si.side_intervals(profile(np.zeros(24), observed=obs))
    assert out['verdict'] == 'absent' and spans(out) == [(0.0, 24.0)]
    assert out['intervals'][0]['absent_m'] == 18.0 and out['intervals'][0]['observed_m'] == 18.0
    full = si.side_intervals(profile(np.zeros(60)))
    assert spans(full) == [(0.0, 60.0)] and full['intervals'][0]['from_verdict'] is False


def test_wholly_unobserved_side_is_unobserved_at_any_threshold():
    out = si.side_intervals(profile(np.zeros(20), observed=np.zeros(20)),
                            si.SideIntervalParams(min_observed_fraction=0.0))
    assert out['verdict'] == 'unobserved'


# -- review 1: test gaps (S5) -------------------------------------------------------------------------------

def test_per_interval_stats():
    ratio = np.r_[np.ones(20), np.full(10, 0.1), np.ones(3), np.full(10, 0.2), np.ones(20)]
    obs = np.ones(63); obs[25] = 0
    npn = np.ones(63, dtype=int); npn[40] = 4; npn[60] = 9
    out = si.side_intervals(profile(ratio, observed=obs, n_panos=npn))
    (iv,) = out['intervals']
    assert (iv['s0'], iv['s1'], iv['length_m']) == (20.0, 43.0, 23.0)
    assert iv['observed_m'] == 22.0 and iv['absent_m'] == 19.0
    assert abs(iv['mean_ratio'] - (9 * 0.1 + 3 * 1.0 + 10 * 0.2) / 22) < 1e-12
    assert iv['max_n_panos'] == 4
    assert 20.0 < iv['anchor_s'] < 43.0 and ratio[int(iv['anchor_s'])] < 0.28


def test_absent_fraction_is_over_observed_length():
    obs = np.r_[np.ones(20), np.zeros(40), np.ones(20)]
    out = si.side_intervals(profile(np.r_[np.ones(20), np.zeros(60)], observed=obs))
    assert out['absent_fraction'] == 0.5 and out['span_m'] == 80.0


def test_boundaries():
    v = lambda r, **k: si.side_intervals(profile(r), si.SideIntervalParams(**k))
    assert v(np.r_[np.zeros(40), np.ones(10)])['verdict'] == 'absent'           # exactly full_fraction
    assert v(np.r_[np.zeros(39), np.ones(11)])['verdict'] == 'partial'
    assert v(np.full(20, 0.28))['intervals'] == []                              # ratio == tau is not absent
    assert v(np.full(20, 0.2799))['verdict'] == 'absent'
    assert spans(v(np.r_[np.zeros(10), np.ones(5), np.zeros(10), np.ones(30)])) == [(0.0, 25.0)]  # gap == 5 m
    assert spans(v(np.r_[np.zeros(10), np.ones(6), np.zeros(10), np.ones(30)])) == [(0.0, 10.0), (16.0, 26.0)]
    assert spans(v(np.r_[np.ones(10), np.zeros(10), np.ones(30)])) == [(10.0, 20.0)]  # length == min
    assert v(np.r_[np.ones(10), np.zeros(9), np.ones(30)])['intervals'] == []
    half = si.side_intervals(profile(np.zeros(40), observed=np.r_[np.ones(20), np.zeros(20)]))
    assert half['verdict'] == 'absent'                                          # observed == min fraction


def test_non_unit_bins():
    """Lengths use the profile's own bin width, and a gap of exactly max_gap_m merges at a bin width that is not
    exact in binary (0.2 m: the inferred width is 1 ULP off)."""
    s = (np.arange(400) + 0.5) * 0.2
    assert float(np.median(np.diff(s))) > 0.2                          # the float trap this guards against
    r = np.r_[np.zeros(50), np.ones(25), np.zeros(50), np.ones(275)]   # 10 m, 5 m gap, 10 m, then present
    prof = {'s': s, 'ratio': r, 'observed': np.ones(400), 'n_panos': np.ones(400, dtype=int)}
    out = si.side_intervals(prof)
    assert len(out['intervals']) == 1
    iv = out['intervals'][0]
    assert abs(iv['length_m'] - 25.0) < 1e-9 and abs(iv['absent_m'] - 20.0) < 1e-9
    assert abs(out['span_m'] - 80.0) < 1e-9


def test_readout_passes_its_params_to_side_profiles(monkeypatch):
    seen = {}
    real = si.gg.side_profiles

    def spy(grids, ref, channel, **kw):
        seen.update(kw, channel=channel)
        return real(grids, ref, channel, **kw)
    monkeypatch.setattr(si.gg, 'side_profiles', spy)
    strips = []
    real_strip = si.gg.strip_cells

    def strip_spy(grid, ref, d_range, max_dist_m):
        strips.append((d_range, max_dist_m))
        return real_strip(grid, ref, d_range, max_dist_m)
    monkeypatch.setattr(si.gg, 'strip_cells', strip_spy)
    tiles, ref = _street_with_views(present_until_e=60.0)
    p = si.SideIntervalParams(d_range=(2.0, 9.0), ds=0.5, max_dist_m=12.0)
    out = si.readout_side_intervals(tiles, ref, p)
    assert seen == {'channel': CH, 'd_range': (2.0, 9.0), 'ds': 0.5, 'max_dist_m': 12.0}
    assert strips and set(strips) == {((2.0, 9.0), 12.0)}         # the hand-off selects the same cells
    iv = _north_handoff(out)
    me, mn = _back_to_enu(tiles, iv['handoff'])
    assert abs(mn - 5.5) < 0.05 and iv['s0'] <= me <= iv['s1']
    assert iv['anchor_s'] % 0.5 == 0.25                                          # a 0.5 m bin centre


def test_south_side_endpoints_and_handoff():
    tiles, ref = _street_with_views(present_until_e=60.0, heading_deg=180.0)
    out = si.readout_side_intervals(tiles, ref)
    assert out[('st', 1)]['verdict'] == 'unobserved'
    south = out[('st', -1)]
    assert south['verdict'] == 'partial' and len(south['intervals']) == 1
    iv = south['intervals'][0]
    for k, s in (('0', iv['s0']), ('1', iv['s1'])):
        e, n = FRAME.to_enu(iv['lat' + k], iv['lng' + k])
        assert abs(e - min(s, 120.0)) < 0.01 and abs(n + 6.5) < 0.01
    me, mn = _back_to_enu(tiles, iv['handoff'])
    assert abs(me - iv['anchor_s']) < 0.05 and abs(mn + 6.5) < 0.05


def test_cross_tile_panos_and_camera_height():
    """Each pano goes only into the tiles its view reaches, so the far end's hand-off pano is not in the first
    tile; panos at 2.0 m camera height project the hand-off with that height."""
    tiles, ref = _street_with_views(present_until_e=60.0, only_touched=True, camera_height=2.0)
    iv = _north_handoff(si.readout_side_intervals(tiles, ref))
    assert iv['handoff']['pano_id'] not in tiles[0].panos
    me, mn = _back_to_enu(tiles, iv['handoff'])
    assert abs(me - iv['anchor_s']) < 0.05 and abs(mn - 6.5) < 0.05


def test_readout_accepts_an_iterator_of_tiles():
    tiles, ref = _street_with_views(present_until_e=60.0)
    iv = _north_handoff(si.readout_side_intervals(iter(tiles), ref))
    assert iv['handoff'] is not None


def test_point_at_clips_s_and_refuses_a_degenerate_segment():
    ref = gg.RefSegments({'L': [ll(0, 0), ll(100, 0)], 'dot': [ll(5, 5), ll(5, 5)]})
    assert si.point_at(ref, 'L', -5.0, 0.0) == si.point_at(ref, 'L', 0.0, 0.0)
    assert si.point_at(ref, 'L', 1e3, 0.0) == si.point_at(ref, 'L', 100.0, 0.0)
    e, n = FRAME.to_enu(*si.point_at(ref, 'L', 1e3, 2.0))
    assert abs(e - 100.0) < 0.01 and abs(n - 2.0) < 0.01
    with pytest.raises(ValueError):
        si.point_at(ref, 'dot', 0.0, 0.0)


def test_capture_date_order_is_by_date_not_text():
    """'2024-11' is newer than '2024-5'; a missing or NaN date is the oldest, never the newest."""
    spot = ll(0, 6.5)

    def rec(pid, e, date):
        return gg.PanoRecord(pid, _pose(e), date)
    panos = {r.pano_id: r for r in (rec('may', 0, '2024-5'), rec('nov', 2, '2024-11'))}
    assert si._handoff(panos, *spot, 15.0)['pano_id'] == 'nov'
    panos = {r.pano_id: r for r in (rec('nan', 0, float('nan')), rec('dated', 2, '2020-01'))}
    assert si._handoff(panos, *spot, 15.0)['pano_id'] == 'dated'


# -- review 2 (PR 233) ---------------------------------------------------------------------------------------

def _mirror(out, n):
    return sorted((n - b, n - a) for a, b in spans(out))


def test_merge_does_not_depend_on_walking_direction():
    """A segment's vertex order is arbitrary, so reversing a profile must mirror its intervals and keep its
    verdict (review 2's and Gemini's patterns, then random ones)."""
    cases = [np.r_[np.ones(10), np.zeros(6), np.ones(5), np.zeros(2), np.ones(2), np.zeros(6), np.ones(10)],
             np.r_[np.zeros(4), np.ones(3), np.zeros(3), np.ones(5), np.zeros(5), np.ones(40)]]
    rng = np.random.default_rng(20261220)
    for _ in range(300):
        cases.append(np.repeat(rng.integers(0, 2, 30), rng.integers(1, 6, 30)).astype(float))
    for r in cases:
        obs = (np.arange(len(r)) % 17 != 3).astype(float)        # some unobserved bins too
        fwd = si.side_intervals(profile(r, observed=obs))
        bwd = si.side_intervals(profile(r[::-1], observed=obs[::-1]))
        assert fwd['verdict'] == bwd['verdict']
        assert sorted(spans(fwd)) == _mirror(bwd, len(r))


def test_merge_share_boundary_and_unobserved_gaps():
    v = lambda r, obs=None: spans(si.side_intervals(profile(r, observed=obs)))
    assert v(np.r_[np.zeros(5), np.ones(5), np.zeros(5), np.ones(20)]) == [(0.0, 15.0)]   # 5 / (5 + 5) = 0.5
    assert v(np.r_[np.zeros(4), np.ones(5), np.zeros(6), np.ones(20)]) == []              # 4 / 9 < 0.5
    gap = np.r_[np.zeros(3), np.ones(5), np.zeros(8), np.ones(20)]
    obs = np.ones(36); obs[3:8] = 0                       # the 5 m gap was never seen: it does not count against
    assert v(gap, obs) == [(0.0, 16.0)]


def test_from_verdict_interval_spans_first_to_last_absent_bin():
    out = si.side_intervals(profile(np.r_[np.ones(1), np.zeros(8), np.ones(1)]))
    assert out['verdict'] == 'absent' and spans(out) == [(1.0, 9.0)] and out['intervals'][0]['from_verdict']


def test_degenerate_thresholds():
    """full_fraction 0 on a side with no absent bin, and an observed fraction not exact in binary."""
    out = si.side_intervals(profile(np.ones(20)), si.SideIntervalParams(full_fraction=0.0))
    assert out['intervals'] == []
    obs = np.r_[np.ones(55), np.zeros(45)]
    out = si.side_intervals(profile(np.ones(100), observed=obs), si.SideIntervalParams(min_observed_fraction=0.55))
    assert out['verdict'] == 'present'


def test_handoff_candidates_observed_the_anchor_bin_of_that_segment():
    """Panos that saw only another bin of the side, only cells outside the strip, or only the same bin of another
    segment are not candidates, however new and however absent their answer."""
    tiles, _ = _street_with_views(present_until_e=-1.0)
    ref = gg.RefSegments({'st': [ll(0, 0), ll(120, 0)], 'st2': [ll(120, 20), ll(0, 20)]})
    p48 = _pose(48.0)                                          # narrow view: sees e ~45-51 only
    _add(tiles, 'other_bin', [gg.footprint_from_view(p48, 0.0, 30.0, -30.0, 0.0, CH)], p48, capture_date='2026-01')
    p_off = _pose(60.0, 20.0)                                  # on st2, looking south, 8 m reach: st2's bin 60 only
    _add(tiles, 'other_segment', [gg.footprint_from_view(p_off, 180.0, 30.0, -30.0, 0.0, CH, max_range_m=8.0)],
         p_off, capture_date='2026-02')
    out = si.readout_side_intervals(tiles, ref)
    iv = out[('st', 1)]['intervals'][0]
    assert abs(iv['anchor_s'] - 60.5) <= 1.0
    assert iv['handoff']['pano_id'].startswith('p')
    # Without st2, the same south-looking pano sees only cells beyond the 3-10 m strip (d 12-17 m).
    tiles, ref = _street_with_views(present_until_e=-1.0)
    _add(tiles, 'beyond_strip', [gg.footprint_from_view(p_off, 180.0, 30.0, -30.0, 0.0, CH, max_range_m=8.0)],
         p_off, capture_date='2026-02')
    iv = si.readout_side_intervals(tiles, ref)[('st', 1)]['intervals'][0]
    assert iv['handoff']['pano_id'].startswith('p')


def test_handoff_own_absent_uses_tau_and_falls_back(monkeypatch):
    """Own-absent means the pano's own ratio is below tau (0.28), not merely low: newer panos answering 0.4 lose
    to older ones answering 0. With no own-absent observer in range, an observer still gets the hand-off,
    with own_absent False."""
    flat = profile(np.zeros(121))
    monkeypatch.setattr(si.gg, 'side_profiles', lambda *a, **k: {('st', 1): flat})
    tiles, ref = _street_with_views(present_until_e=-1.0, absent_value=0.4)
    for e in (55.0, 65.0):
        pose = _pose(e)
        _add(tiles, f'old{int(e)}', [gg.footprint_from_view(pose, 0.0, 90.0, -30.0, 0.0, CH)], pose,
             capture_date='2010-01')
    h = si.readout_side_intervals(tiles, ref)[('st', 1)]['intervals'][0]['handoff']
    assert h['pano_id'].startswith('old') and h['own_absent'] is True
    tiles, ref = _street_with_views(present_until_e=1e9)
    h = si.readout_side_intervals(tiles, ref)[('st', 1)]['intervals'][0]['handoff']
    assert h is not None and h['own_absent'] is False


def test_date_key_forms():
    import datetime
    assert si._date_key(datetime.date(2024, 5, 1)) == (2024, 5, 1)
    assert si._date_key('2024-05-15') > si._date_key('2024-05-02')
    assert si._date_key(np.datetime64('2025-05-01')) == (2025, 5, 1)
    assert si._date_key(np.datetime64('NaT', 'D')) == ()
    assert si._date_key('2024-05-15T10:00:00') == (2024, 5, 15)
    for bad in ('20240515', '2024/05/15', '99999', 2024):
        assert si._date_key(bad) == ()


# --- ties at tau (PR #234) -------------------------------------------------------------------------------------
# Sonnet answers sit on discrete levels and 0.28 == tau is one of them. A bin whose views all answered 0.28 has an
# exact ratio of 0.28; its float64 evidence / observed can land one ulp either side. Ties count as present.

def _weighted_tie(weights):
    """The float64 ratio side_profiles would compute for views that all answered 0.28 with these weights."""
    w = np.asarray(weights, dtype=np.float64)
    return float((0.28 * w).sum() / w.sum())


def test_ratio_is_absent_tie_band():
    tau = 0.28
    r = np.array([tau, np.nextafter(tau, 0.0), np.nextafter(tau, 1.0), tau - 0.5 * si.RATIO_TIE_EPS,
                  tau - 10 * si.RATIO_TIE_EPS, tau + 10 * si.RATIO_TIE_EPS, np.nan])
    assert si.ratio_is_absent(r, tau).tolist() == [False, False, False, False, True, False, False]
    assert not si.ratio_is_absent(np.array([0.0, 1.0]), 0.0).any()               # tau 0: nothing is absent


def test_rounding_cannot_decide_a_tie():
    below, above = _weighted_tie([0.66, 0.31, 0.09]), _weighted_tie([0.39, 0.59, 0.36])
    assert below < 0.28 < above                       # the case the bug was: both sides of tau by one ulp
    mixed = float(np.mean([0.0, 0.28, 0.34, 0.39, 0.39]))  # exact mean 0.28, float64 one ulp above
    for r in (0.28, below, above, (0.20 + 0.36) / 2, mixed):
        out = si.side_intervals(profile(np.full(30, r)))
        assert out['intervals'] == [] and out['verdict'] == 'present' and out['absent_m'] == 0.0
    # and a genuine value just under the tie band is absent
    assert si.side_intervals(profile(np.full(30, 0.28 - 1e-9)))['verdict'] == 'absent'


def test_tie_result_does_not_depend_on_view_order():
    import itertools
    w = [0.1, 0.2, 0.6]
    ties = {_weighted_tie([w[i] for i in p]) for p in itertools.permutations(range(3))}
    assert min(ties) < 0.28 < max(ties)                # the orders really round to both sides of tau
    verdicts = {si.side_intervals(profile(np.full(30, _weighted_tie([w[i] for i in p]))))['verdict']
                for p in itertools.permutations(range(3))}
    assert verdicts == {'present'}


def test_handoff_tie_is_not_own_absent(monkeypatch):
    """A pano whose own answer is exactly tau is a tie, not own-absent, so an older pano answering 0 wins the
    hand-off; with only tie panos in range, the hand-off still exists with own_absent False."""
    flat = profile(np.zeros(121))
    monkeypatch.setattr(si.gg, 'side_profiles', lambda *a, **k: {('st', 1): flat})
    tiles, ref = _street_with_views(present_until_e=-1.0, absent_value=0.28)
    rec = next(iter(tiles[0].panos.values()))
    assert rec.observed_w.dtype == np.float64 and rec.cell_evidence[CH].dtype == np.float64
    h = si.readout_side_intervals(tiles, ref)[('st', 1)]['intervals'][0]['handoff']
    assert h is not None and h['own_absent'] is False
    for e in (55.0, 65.0):
        pose = _pose(e)
        _add(tiles, f'old{int(e)}', [gg.footprint_from_view(pose, 0.0, 90.0, -30.0, 0.0, CH)], pose,
             capture_date='2010-01')
    h = si.readout_side_intervals(tiles, ref)[('st', 1)]['intervals'][0]['handoff']
    assert h['pano_id'].startswith('old') and h['own_absent'] is True
