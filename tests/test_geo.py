"""geo.py: the shared geodesy the fusion pipeline builds on."""
import doctest
import math

import pytest

import geo


def test_norm_deg_folds_gsv_style_angles():
    assert geo.norm_deg(359.4) == pytest.approx(-0.6)
    assert geo.norm_deg(-181.0) == pytest.approx(179.0)
    assert geo.norm_deg(180.0) == pytest.approx(-180.0)
    assert geo.norm_deg(45.0) == pytest.approx(45.0)


def test_haversine_one_degree_of_latitude():
    # 1 degree of latitude is ~111.19 km on the sphere geo.py uses
    assert geo.haversine_m(40.0, -74.0, 41.0, -74.0) == pytest.approx(111195, rel=2e-3)


def test_local_frame_round_trip_and_haversine_agreement():
    frame = geo.LocalFrame(40.9168, -74.1718)  # paterson-ish
    lat, lng = 40.9203, -74.1655
    e, n = frame.to_enu(lat, lng)
    back = frame.to_latlng(e, n)
    assert back[0] == pytest.approx(lat, abs=1e-9)
    assert back[1] == pytest.approx(lng, abs=1e-9)
    # ENU Euclidean distance matches the great-circle distance at ~600 m scale
    assert math.hypot(e, n) == pytest.approx(
        geo.haversine_m(frame.lat0, frame.lng0, lat, lng), rel=5e-3)


def test_grid_index_finds_neighbors_across_cell_borders():
    grid = geo.GridIndex(cell_m=8.0)
    grid.add(7.9, 0.0, "a")   # just left of a cell border
    grid.add(8.1, 0.0, "b")   # just right of it
    grid.add(100.0, 100.0, "far")
    near = set(grid.near(8.0, 0.0))
    assert near == {"a", "b"}


def _flat_pose(lat=44.05, lng=-121.31, heading=0.0, pitch=None, roll=None):
    return geo.pano_pose({'lat': lat, 'lng': lng, 'camera_heading': heading,
                          'camera_pitch': pitch, 'camera_roll': roll,
                          'source': 'launch'})


def _y_for_depression(depression_rad):
    """y_normalized whose pano-frame ray points depression_rad below the horizon."""
    return 0.5 + depression_rad / math.pi


def test_ground_point_to_pano_inverts_the_flat_raycast():
    # exact inverse of detection_ground_point's flat path, including across the
    # seam (x near 0 and near 1) and at both ends of the usable range
    for heading in (0.0, 10.0, 187.5, 359.0):
        pose = _flat_pose(heading=heading)
        for x, y in ((0.02, 0.6), (0.98, 0.55), (0.5, 0.75), (0.25, 0.54)):
            g = geo.detection_ground_point(pose, x, y, apply_pose=False)
            assert g is not None
            p = geo.ground_point_to_pano(pose, g.lat, g.lng)
            assert p.x_norm == pytest.approx(x, abs=1e-9)
            assert p.y_norm == pytest.approx(y, abs=1e-9)
            assert p.range_m == pytest.approx(g.range_m, abs=1e-6)
            assert p.bearing_deg == pytest.approx(g.bearing_deg, abs=1e-6)


def test_ground_point_to_pano_drops_what_the_forward_path_drops():
    pose = _flat_pose(heading=90.0)
    near = geo.detection_ground_point(pose, 0.5, 0.75, apply_pose=False)  # ~2.6 m
    assert geo.ground_point_to_pano(pose, near.lat, near.lng) is not None
    # beyond max range: 40 m due east of the camera
    far_lat, far_lng = geo.LocalFrame(pose.lat, pose.lng).to_latlng(40.0, 0.0)
    assert geo.ground_point_to_pano(pose, far_lat, far_lng) is None
    assert geo.ground_point_to_pano(pose, far_lat, far_lng, max_range_m=50.0) \
        .range_m == pytest.approx(40.0, abs=1e-6)
    # the camera's own footprint has no bearing
    assert geo.ground_point_to_pano(pose, pose.lat, pose.lng) is None


def test_ground_point_to_pano_refuses_the_posed_path():
    # parity with detection_ground_point's signature so a caller threading
    # params.apply_pose through both cannot get a forward/inverse mismatch
    posed = _flat_pose(heading=90.0, pitch=2.0, roll=-1.0)
    assert posed.has_pitch_roll
    g = geo.detection_ground_point(posed, 0.4, 0.6, apply_pose=False)
    assert geo.ground_point_to_pano(posed, g.lat, g.lng, apply_pose=False) is not None
    with pytest.raises(NotImplementedError):
        geo.ground_point_to_pano(posed, g.lat, g.lng, apply_pose=True)
    # a pose with no pitch/roll has nothing to apply, so it stays usable either way
    flat = _flat_pose(heading=90.0)
    assert geo.ground_point_to_pano(flat, g.lat, g.lng, apply_pose=True) is not None


def test_geo_docstring_examples_run():
    """geo.py's doctests are the only ones in the repo and pytest is not configured
    with --doctest-modules, so run them here rather than let them rot."""
    failures, tested = doctest.testmod(geo, verbose=False)
    assert tested > 0
    assert failures == 0


def test_raycast_hand_computed_flat_case():
    pose = _flat_pose(heading=90.0)
    y = _y_for_depression(math.atan(2.6 / 10.0))
    g = geo.detection_ground_point(pose, 0.5, y)
    assert g.range_m == pytest.approx(10.0)
    assert g.bearing_deg == pytest.approx(90.0)
    # 10 m due east of the pano
    assert g.lat == pytest.approx(pose.lat, abs=1e-7)
    east_m = (g.lng - pose.lng) * geo.METERS_PER_DEG_LAT * math.cos(math.radians(pose.lat))
    assert east_m == pytest.approx(10.0, rel=1e-3)


def test_raycast_bearing_wraps_across_north():
    pose = _flat_pose(heading=350.0)
    g = geo.detection_ground_point(pose, 0.6, _y_for_depression(0.3))
    assert g.bearing_deg == pytest.approx(350.0 + 36.0 - 360.0)


def test_raycast_horizon_guard_and_range_drop():
    pose = _flat_pose()
    assert geo.detection_ground_point(pose, 0.5, 0.5) is None      # exactly at horizon
    assert geo.detection_ground_point(pose, 0.5, _y_for_depression(0.015)) is None
    # just past max range: dropped, never clamped
    y = _y_for_depression(math.atan(2.6 / 25.5))
    assert geo.detection_ground_point(pose, 0.5, y, max_range_m=25.0) is None
    assert geo.detection_ground_point(pose, 0.5, y, max_range_m=26.0) is not None


def test_pitch_shifts_dead_ahead_elevation():
    # +2 deg pitch raises the forward axis: a pixel at pano-frame depression 5 deg
    # sits at world depression 3 deg. (Fusion runs with apply_pose=False — the
    # ablation showed GSV equirects are pre-rectified — but the rotation itself
    # must stay correct for experiments and unrectified sources.)
    pose = _flat_pose(pitch=2.0, roll=0.0)
    g = geo.detection_ground_point(pose, 0.5, _y_for_depression(math.radians(5.0)),
                                   max_range_m=100.0)
    assert g.range_m == pytest.approx(2.6 / math.tan(math.radians(3.0)), rel=1e-6)


def test_roll_shifts_side_elevation():
    # Roll carries Project Sidewalk's sign (#42): POSITIVE lowers the camera's right
    # axis, so -2 deg lifts the right side of the image (phi=90): same 5->3 deg shift
    pose = _flat_pose(pitch=0.0, roll=-2.0)
    g = geo.detection_ground_point(pose, 0.75, _y_for_depression(math.radians(5.0)),
                                   max_range_m=100.0)
    assert g.range_m == pytest.approx(2.6 / math.tan(math.radians(3.0)), rel=1e-6)


def test_exact_rotation_matches_first_order_formula():
    # elev ~= theta + pitch*cos(phi) - roll*sin(phi) (PS roll sign), good to second order
    pose = _flat_pose(heading=120.0, pitch=3.0, roll=1.0)
    phi_deg, depression_deg = 40.0, 6.0
    g = geo.detection_ground_point(
        pose, 0.5 + phi_deg / 360.0, _y_for_depression(math.radians(depression_deg)),
        max_range_m=200.0)
    expected_elev = (-math.radians(depression_deg)
                     + math.radians(3.0) * math.cos(math.radians(phi_deg))
                     - math.radians(1.0) * math.sin(math.radians(phi_deg)))
    assert g.range_m == pytest.approx(2.6 / math.tan(-expected_elev), rel=5e-3)


def test_pose_off_and_missing_pitch_roll_fall_back_to_flat():
    tilted = _flat_pose(pitch=2.0, roll=1.0)
    flat = geo.detection_ground_point(tilted, 0.3, 0.62, apply_pose=False)
    mapillary = geo.pano_pose({'lat': 44.05, 'lng': -121.31, 'camera_heading': 0.0,
                               'camera_pitch': None, 'camera_roll': None,
                               'source': 'mapillary'})
    assert not mapillary.has_pitch_roll
    assert geo.detection_ground_point(mapillary, 0.3, 0.62).range_m \
        == pytest.approx(flat.range_m)


def test_pano_pose_normalizes_wrapped_angles():
    pose = _flat_pose(pitch=1.5, roll=359.4)  # GSV stores roll in [0, 360)
    assert pose.roll_deg == pytest.approx(-0.6)
    assert pose.has_pitch_roll


def test_covariance_grows_along_ray_with_range():
    pose = _flat_pose()
    near = geo.detection_ground_point(pose, 0.5, _y_for_depression(math.atan(2.6 / 10)))
    far = geo.detection_ground_point(pose, 0.5, _y_for_depression(math.atan(2.6 / 20)))
    # super-linear growth: the angular term scales ~d^2, the height term ~d
    assert far.sigma_along_m / near.sigma_along_m > 2.2
    assert far.sigma_cross_m / near.sigma_cross_m == pytest.approx(2.0, rel=1e-2)
    assert near.sigma_along_m > near.sigma_cross_m          # anisotropy, always


def test_cov_en_orientation_follows_bearing():
    g_north = geo.GroundEstimate(0, 0, 10, 0.0, sigma_along_m=2.0, sigma_cross_m=0.5)
    a, b, c = g_north.cov_en(sigma_gps_m=1.0)
    assert c > a and b == pytest.approx(0.0, abs=1e-12)     # along-ray = north
    g_east = geo.GroundEstimate(0, 0, 10, 90.0, sigma_along_m=2.0, sigma_cross_m=0.5)
    a, b, c = g_east.cov_en(sigma_gps_m=1.0)
    assert a > c
    g_diag = geo.GroundEstimate(0, 0, 10, 45.0, sigma_along_m=2.0, sigma_cross_m=0.5)
    assert g_diag.cov_en(sigma_gps_m=1.0)[1] > 0


def test_sym2_identities():
    m = (4.0, 1.0, 3.0)
    inv = geo.sym2_inv(m)
    # m @ inv == identity
    assert m[0] * inv[0] + m[1] * inv[1] == pytest.approx(1.0)
    assert m[0] * inv[1] + m[1] * inv[2] == pytest.approx(0.0)
    assert m[1] * inv[1] + m[2] * inv[2] == pytest.approx(1.0)
    # quadratic form against a hand computation: [1, 2] m [1, 2]^T
    assert geo.sym2_quadform(m, 1.0, 2.0) == pytest.approx(4.0 + 2 * 1.0 * 2.0 + 3.0 * 4.0)
    assert geo.sym2_add((1, 2, 3), (10, 20, 30)) == (11, 22, 33)


# --- per-pano camera height (issue #40): opt-in, never a silent default

def _measured_pose(height, spread=0.0, source='launch'):
    return geo.pano_pose({'lat': 44.05, 'lng': -121.31, 'camera_heading': 0.0,
                          'camera_pitch': None, 'camera_roll': None, 'source': source,
                          'camera_height_m': height, 'camera_height_spread_m': spread})


def test_measured_height_is_ignored_unless_asked_for():
    pose = _measured_pose(1.8)
    y = _y_for_depression(math.atan(2.6 / 10.0))
    assert geo.detection_ground_point(pose, 0.5, y).range_m == pytest.approx(10.0)
    per_pano = geo.detection_ground_point(pose, 0.5, y, camera_height=geo.PER_PANO)
    assert per_pano.range_m == pytest.approx(10.0 * 1.8 / 2.6)


def test_per_pano_falls_back_to_the_default_without_a_measurement():
    assert geo.camera_height_for(_measured_pose(None), camera_height=geo.PER_PANO) \
        == (geo.DEFAULT_CAMERA_HEIGHT_M, geo.GSV_ERRORS.sigma_height_m)


def test_per_pano_sigma_widens_with_the_ground_plane_spread():
    _, tight = geo.camera_height_for(_measured_pose(2.0, 0.05), camera_height=geo.PER_PANO)
    _, loose = geo.camera_height_for(_measured_pose(2.0, 1.0), camera_height=geo.PER_PANO)
    assert tight == geo.GSV_ERRORS.sigma_height_m          # floored at the model's sigma
    assert loose == pytest.approx(1.0 / 2.563)


def test_per_pano_qc_flag_keeps_the_height_and_the_fixed_path_ignores_it():
    pose = geo.pano_pose({'lat': 44.05, 'lng': -121.31, 'camera_heading': 0.0,
                          'camera_pitch': None, 'camera_roll': None, 'source': 'launch',
                          'camera_height_m': 1.2, 'camera_height_spread_m': 0.02,
                          'ground_tilt_deg': 1.1, 'camera_height_vintage_m': 1.8})
    assert pose.ground_tilt_deg == 1.1
    assert geo.camera_height_for(pose, camera_height=geo.PER_PANO) == (
        1.2, geo.GSV_ERRORS.sigma_height_m)
    assert geo.camera_height_for(pose) == (2.6, geo.GSV_ERRORS.sigma_height_m)
    assert geo.camera_height_for(pose, camera_height=2.3) == (2.3, 0.15)


def test_ground_point_to_pano_inverts_the_per_pano_raycast():
    pose = _measured_pose(1.9)
    g = geo.detection_ground_point(pose, 0.3, 0.62, camera_height=geo.PER_PANO,
                                   apply_pose=False)
    p = geo.ground_point_to_pano(pose, g.lat, g.lng, camera_height=geo.PER_PANO)
    assert (p.x_norm, p.y_norm) == (pytest.approx(0.3), pytest.approx(0.62))


# --- per-rig camera height (issue #53): a table value, opt-in, never a silent default

def test_per_rig_uses_the_table_height_and_its_sigma():
    pose = _measured_pose(1.9, 0.4, source='mapillary')
    assert geo.camera_height_for(pose) == (2.6, geo.MAPILLARY_ERRORS.sigma_height_m)
    # the spread field is the group's 1-sigma under PER_RIG, floored at the model's
    assert geo.camera_height_for(pose, camera_height=geo.PER_RIG) == (1.9, 0.4)
    tight = _measured_pose(1.9, 0.05, source='mapillary')
    assert geo.camera_height_for(tight, camera_height=geo.PER_RIG) \
        == (1.9, geo.MAPILLARY_ERRORS.sigma_height_m)
    none = _measured_pose(None, None, source='mapillary')
    assert geo.camera_height_for(none, camera_height=geo.PER_RIG) \
        == (geo.DEFAULT_CAMERA_HEIGHT_M, geo.MAPILLARY_ERRORS.sigma_height_m)


def _axis_angle(R):
    """Rotation matrix -> axis-angle (the inverse of geo.rotation_matrix, away from pi)."""
    angle = math.acos(max(-1.0, min(1.0, (R[0][0] + R[1][1] + R[2][2] - 1) / 2)))
    k = (R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1])
    n = math.sqrt(sum(c * c for c in k))
    return [angle * c / n for c in k]


def test_road_relative_undoes_the_cross_slope_a_vehicle_camera_inherits():
    # A camera bolted level to a vehicle on a road that rises 4 deg to its RIGHT (travel
    # bearing = heading + 90), built from physical axes -- not from any sign convention --
    # as an OpenSfM world->camera rotation (rows right/down/forward, ENU).
    g, h = math.radians(4.0), math.radians(30.0)
    fwd = (math.sin(h), math.cos(h), 0.0)
    right = (math.cos(g) * math.cos(h), -math.cos(g) * math.sin(h), math.sin(g))  # uphill
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0])
    pose = geo.opensfm_pose(_axis_angle([list(right), [-c for c in up], list(fwd)]))
    assert pose['pitch_deg'] == pytest.approx(0.0, abs=1e-9)
    # PS sign: the right axis points UP the slope, so the roll is negative...
    assert pose['roll_deg'] == pytest.approx(-4.0, abs=1e-9)
    # ...the raycast agrees: the image's right-hand horizon sees the road surface, +4 deg
    p = geo.Pose(0.0, 0.0, pose['heading_deg'], pose['pitch_deg'], pose['roll_deg'], True,
                 'mapillary')
    elev, _ = geo._world_ray(p, math.pi / 2, 0.0)
    assert math.degrees(elev) == pytest.approx(4.0, abs=1e-9)
    # ...and relative to the road the camera is level, so a flat raycast is the right one.
    assert geo.road_relative_pitch_roll(pose['pitch_deg'], pose['roll_deg'],
                                        pose['heading_deg'], 4.0, 120.0) == \
        (pytest.approx(0.0, abs=1e-9), pytest.approx(0.0, abs=1e-9))


def test_heatmap_grid_constants_and_cell_distance():
    """#111: the coarse cell is 8 heatmap px; its uniform quantization is 8/sqrt(12)."""
    assert geo.HEATMAP_COARSE_CELL_PX == 8
    assert abs(geo.SIGMA_PEAK_COARSE_CELL_PX - 2.3094) < 1e-4
    # Chebyshev, x wrapping at the seam, in heatmap cells of a 16384x8192 pano (16 px each)
    assert geo.heatmap_cell_distance((0, 4000), (16384 - 112, 4000), 16384, 8192) == 7.0
    assert geo.heatmap_cell_distance((100, 100), (116, 228), 16384, 8192) == 8.0
    assert [geo.cell_shift_class(c) for c in (0.0, 0.9, 3.0, 7.2, 8.4, 9.0)] == \
        ['same_cell', 'grid_neighbour', 'off_grid', 'flip', 'flip', 'beyond']


def test_error_model_for_overrides_only_the_peak_term():
    gsv = geo.error_model_for('launch', sigma_peak_px=2.31)
    assert gsv.sigma_peak_px == 2.31 and gsv.sigma_gps_m == geo.GSV_ERRORS.sigma_gps_m
    assert geo.error_model_for('launch') is geo.GSV_ERRORS
    assert geo.error_model_for('mapillary', 2.31).sigma_gps_m == geo.MAPILLARY_ERRORS.sigma_gps_m


# --- LatLngSpacingIndex: the grid must agree with brute-force haversine -------------------

def test_spacing_index_matches_brute_force_at_high_latitude():
    """Regression for RampNet#250: at Juneau (58.3 N, 134.4 W) the longitude cell used to be
    sized with each point's own cos(lat), so points 16-28 m apart landed two cells apart and
    were never compared. Sequentially accept points and check every decision against a
    brute-force haversine over the accepted set."""
    import random
    from geo import LatLngSpacingIndex, haversine_m
    rng = random.Random(250)
    s = 30.0
    idx = LatLngSpacingIndex(s)
    accepted = []
    rejected_wrongly = accepted_wrongly = 0
    for _ in range(3000):
        lat = 58.3 + rng.uniform(-0.006, 0.006)      # ~1.3 km of latitude
        lng = -134.42 + rng.uniform(-0.02, 0.02)     # ~2.3 km of longitude
        truth = all(haversine_m(lat, lng, a, b) >= s for a, b in accepted)
        got = idx.far_enough(lat, lng)
        accepted_wrongly += got and not truth
        rejected_wrongly += truth and not got
        if got:
            idx.add(lat, lng)
            accepted.append((lat, lng))
    assert accepted_wrongly == 0, f"{accepted_wrongly} points accepted inside {s} m"
    assert rejected_wrongly == 0, f"{rejected_wrongly} points rejected outside {s} m"
    assert len(accepted) > 100


def test_spacing_index_juneau_pair_from_rampnet_250():
    """The closest pair the buggy index let through (15.8 m apart, same Mapillary sequence)."""
    from geo import LatLngSpacingIndex
    idx = LatLngSpacingIndex(30.0)
    idx.add(58.303391885291, -134.41809303219)
    assert not idx.far_enough(58.30353317289, -134.41806125281)


def test_placeholder_pose_survives_acos_rounding():
    """#222 review B1: acos near 1 cannot resolve below ~1.2e-6 deg, so an exactly level pose
    whose up component rounds two float steps below 1.0 read as 1.207e-6 deg and slipped past
    a `tilt_deg < 1e-6` test. The helper measures the horizontal part of the camera's down
    axis instead. Annapolis pano 206266861479582 (1.2074e-6 deg in floats, 2.1e-12 exact)."""
    rv = [1.4657859134922, -0.66736256892659, 0.66736256892659]          # annapolis 206266861479582
    assert geo.opensfm_pose(rv)['tilt_deg'] >= 1e-6                      # the old rule misses it
    assert geo.is_placeholder_pose(rv)
    assert geo.is_placeholder_pose([math.pi / 2, 0.0, 0.0])
    assert not geo.is_placeholder_pose([math.pi / 2, 1e-4, 0.0])         # 0.0057 deg: a measurement
    # The threshold itself (review 2 R2): 5e-7 deg is a placeholder, 2e-6 deg is not.
    tilt = lambda rv: math.degrees(math.hypot(*geo.rotation_matrix(rv)[1][:2]))  # noqa: E731
    lo, hi = ([math.pi / 2, math.radians(d) * math.pi / 2, 0.0] for d in (5e-7, 2e-6))   # pi/2 axis scale
    assert 4e-7 < tilt(lo) < 6e-7 and 1.5e-6 < tilt(hi) < 2.5e-6
    assert geo.is_placeholder_pose(lo) and not geo.is_placeholder_pose(hi)
    assert not geo.is_placeholder_pose([math.pi, 0.0, 0.0])              # over-tilt
    assert not geo.is_placeholder_pose(None) and not geo.is_placeholder_pose([1, 2])
    # Every level rotation about a vertical axis, at many headings: some hit the rounding edge.
    edge = 0
    for i in range(720):
        h = math.radians(i / 2)
        # world->camera for a level camera at heading h: quarter turn about east, then yaw.
        R = [[math.cos(h), -math.sin(h), 0.0], [0.0, 0.0, -1.0], [math.sin(h), math.cos(h), 0.0]]
        rv = _rvec_from_matrix(R)
        edge += geo.opensfm_pose(rv)['tilt_deg'] >= 1e-6
        assert geo.is_placeholder_pose(rv), i
        assert max(abs(a - b) for ra, rb in zip(geo.rotation_matrix(rv), R) for a, b in zip(ra, rb)) < 1e-9, i
    assert edge > 0, 'no heading hit the acos rounding edge; the test no longer pins B1'
    # The helper's half-turn branch on an axis with no x component (review 2 G9).
    n = [0.0, 0.6, -0.8]
    R = [[2 * n[i] * n[j] - (i == j) for j in range(3)] for i in range(3)]
    assert max(abs(a - b) for ra, rb in zip(geo.rotation_matrix(_rvec_from_matrix(R)), R) for a, b in zip(ra, rb)) < 1e-6   # acos at -1


def _rvec_from_matrix(R):
    """Inverse Rodrigues (test helper)."""
    tr = R[0][0] + R[1][1] + R[2][2]
    th = math.acos(max(-1.0, min(1.0, (tr - 1) / 2)))
    if th < 1e-12:
        return [0.0, 0.0, 0.0]
    if math.pi - th < 1e-6:
        # Near a half turn R = 2nn^T - I: take the largest axis component as positive and read
        # the others' signs from the off-diagonals (review 2 G9; the old branch keyed on x only).
        k = max(range(3), key=lambda i: R[i][i])
        n = [0.0, 0.0, 0.0]
        n[k] = math.sqrt(max(0.0, (R[k][k] + 1) / 2))
        for j in range(3):
            if j != k:
                n[j] = (R[k][j] + R[j][k]) / (4 * n[k])
        return [th * v for v in n]
    s = 2 * math.sin(th)
    return [th * (R[2][1] - R[1][2]) / s, th * (R[0][2] - R[2][0]) / s, th * (R[1][0] - R[0][1]) / s]
