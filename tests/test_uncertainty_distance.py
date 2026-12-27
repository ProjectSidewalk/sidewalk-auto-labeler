"""uncertainty_distance.py (#215): the range-aware clustering distance.

Numpy and stdlib only, so these run in CI. Geometry cases pass an explicit sigma_theta and
say so: the values are illustrative, chosen to make the geometry legible, not the fitted
constants (those are pinned against fit.json at the end of this file).
"""
import ast
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ps_placement  # noqa: E402
import uncertainty_distance as ud  # noqa: E402

H0 = ud.CAMERA_HEIGHT_M
LAT0, LNG0 = 47.0, -122.0
M_PER_DEG = ud.EARTH_RADIUS_KM * 1000.0 * math.pi / 180.0
BIG = sys.float_info.max
# Illustrative along-ray growth for the geometry cases (NOT a fitted value).
ILLUSTRATIVE = {'gsv': 1.5, 'mapillary': 1.5}


def depression_for_range(r_m):
    """Depression (deg) at which the flat raycast at the server's height lands r_m out."""
    return math.degrees(math.atan(H0 / r_m))


def at(east_m, north_m):
    """(lat, lng) east_m / north_m from (LAT0, LNG0) on the module's sphere."""
    return (LAT0 + north_m / M_PER_DEG,
            LNG0 + east_m / (M_PER_DEG * math.cos(math.radians(LAT0))))


def labels(rows):
    """Column arrays for condensed_km from rows of
    (east_m, north_m, user, pano, bearing_deg, depression_deg, source, estimator_placed)."""
    cols = list(zip(*rows))
    pts = [at(e, n) for e, n in zip(cols[0], cols[1])]
    return dict(lat=np.array([p[0] for p in pts]), lng=np.array([p[1] for p in pts]),
                user_id=np.array(cols[2], dtype=object), pano_id=np.array(cols[3], dtype=object),
                bearing_deg=np.array(cols[4], dtype=float),
                depression_deg=np.array(cols[5], dtype=float),
                source=np.array(cols[6], dtype=object),
                estimator_placed=np.array(cols[7], dtype=bool))


def dist(rows, sigma_theta_deg=ILLUSTRATIVE, threshold_km=0.0075, sigma0_m=None):
    return ud.condensed_km(**labels(rows), threshold_km=threshold_km,
                           sigma_theta_deg=sigma_theta_deg, sigma0_m=sigma0_m)


def ref_haversine_km(lat1, lng1, lat2, lng2):
    """Independent haversine (the `haversine` package's formula and radius)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlng = p2 - p1, math.radians(lng2 - lng1)
    d = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlng / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(d))


def random_rows(n, seed, spread_m=10.0, sources=('gsv', 'mapillary', 'panoramax')):
    rnd = random.Random(seed)
    rows = []
    for k in range(n):
        rows.append((rnd.uniform(-spread_m, spread_m), rnd.uniform(-spread_m, spread_m),
                     'u', f'p{k}', rnd.uniform(0, 360), rnd.uniform(7.0, 40.0),
                     rnd.choice(sources), True))
    return rows


# ------------------------------------------------------------------ geometry


def test_far_label_short_along_its_ray_merges_and_across_does_not():
    # Two labels on parallel rays (bearing 0, cameras to the south), one seen at 5 m and
    # one at 13.5 m. 8.5 m apart ALONG the rays: the far label's range error is large
    # there, so the distance shrinks below the 7.5 m cut. 8.5 m ACROSS the rays: nothing
    # stretches, so the distance is the haversine, 8.5 m.
    near = (0.0, 0.0, 'u', 'a', 0.0, depression_for_range(5.0), 'mapillary', True)
    along = (0.0, -8.5, 'u', 'b', 0.0, depression_for_range(13.5), 'mapillary', True)
    across = (8.5, 0.0, 'u', 'b', 0.0, depression_for_range(13.5), 'mapillary', True)
    d_along = dist([near, along])[0] * 1000
    d_across = dist([near, across])[0] * 1000
    assert d_along < 7.5
    assert d_across == pytest.approx(8.5, abs=1e-6)
    # The size of the stretch, pinned (review 1 of PR 217: a squared term or a degree/radian
    # slip kept every inequality above true). Hand check: alpha = J * 1.5 deg is 0.34 m at
    # 5 m and 2.10 m at 13.5 m; d = 8.5 * sqrt(2 * 1.747^2 / (2 * 1.747^2 + 0.34^2 + 2.10^2)).
    assert d_along == pytest.approx(6.44278, abs=1e-4)


def test_never_tighter_than_haversine():
    rows = random_rows(40, seed=1, spread_m=5.0)   # every pair inside MAX_PAIR_M
    d = dist(rows, sigma_theta_deg={'gsv': 3.0, 'mapillary': 2.0})
    lab = labels(rows)
    k = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            hav = ref_haversine_km(lab['lat'][i], lab['lng'][i], lab['lat'][j], lab['lng'][j])
            assert d[k] <= hav + 1e-12
            k += 1


def test_zero_growth_is_the_haversine_for_every_pair():
    rows = random_rows(40, seed=2, spread_m=5.0)
    d = dist(rows, sigma_theta_deg={'gsv': 0.0, 'mapillary': 0.0})
    lab = labels(rows)
    k = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            hav = ref_haversine_km(lab['lat'][i], lab['lng'][i], lab['lat'][j], lab['lng'][j])
            assert abs(d[k] - hav) <= 1e-9
            k += 1


def test_condensed_order_is_pdist_order():
    rows = random_rows(6, seed=3)
    d = dist(rows)
    k = 0
    for i in range(6):
        for j in range(i + 1, 6):
            pair = dist([rows[i], rows[j]])
            assert d[k] == pytest.approx(pair[0], rel=1e-12)
            k += 1
    assert len(d) == 15


@pytest.mark.parametrize('field,value', [
    ('bearing', float('nan')),          # pose missing
    ('depression', float('nan')),
    ('source', 'infra3d'),              # a source with no fitted value
    ('source', None),
    ('estimator', False),               # depth-placed (pre-2020-11-13) row
    ('depression', 6.0),                # flat range over 20 m
    ('depression', 0.0),                # the horizon
    ('depression', -3.0),               # above it
])
def test_fallback_labels_use_the_deployed_rule(field, value):
    base = dict(bearing=0.0, depression=depression_for_range(12.0), source='gsv',
                estimator=True)
    base[field] = value
    a = (0.0, 0.0, 'u', 'a', base['bearing'], base['depression'], base['source'],
         base['estimator'])
    b = (0.0, -9.0, 'u', 'b', base['bearing'], base['depression'], base['source'],
         base['estimator'])
    d = dist([a, b], sigma_theta_deg={'gsv': 5.0, 'mapillary': 5.0})[0]
    lab = labels([a, b])
    hav = ref_haversine_km(lab['lat'][0], lab['lng'][0], lab['lat'][1], lab['lng'][1])
    assert d == pytest.approx(hav, abs=1e-12)


def test_support_reasons():
    dep = np.array([20.0, float('nan'), 20.0, 20.0, 6.0, 0.0, 20.0])
    brg = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    src = np.array(['gsv', 'gsv', 'infra3d', 'gsv', 'gsv', 'gsv', 'panoramax'], dtype=object)
    est = np.array([True, True, True, False, True, True, True])
    reasons = ud.fallback_reason(brg, dep, src, est, {'gsv': 1.0, 'mapillary': 1.0})
    assert reasons.tolist() == ['', 'pose', 'source', 'not_estimator', 'range', 'range', '']


def test_a_source_without_a_fitted_value_falls_back():
    assert ud.fallback_reason(np.array([0.0]), np.array([20.0]),
                              np.array(['gsv'], dtype=object), np.array([True]),
                              {'gsv': None, 'mapillary': 1.0}).tolist() == ['source']


def test_parallel_rays_finite_and_symmetric():
    a = (0.0, 0.0, 'u', 'a', 90.0, depression_for_range(15.0), 'gsv', True)
    b = (-4.0, 0.0, 'u', 'b', 90.0, depression_for_range(15.0), 'gsv', True)
    d_ab = dist([a, b])[0]
    d_ba = dist([b, a])[0]
    assert math.isfinite(d_ab) and d_ab > 0
    assert d_ab == pytest.approx(d_ba, rel=1e-12)


def test_cannot_link_cap_and_coincident():
    a = (0.0, 0.0, 'u', 'p', 0.0, 20.0, 'gsv', True)
    same_pano = (1.0, 0.0, 'u', 'p', 0.0, 20.0, 'gsv', True)
    other_user = (1.0, 0.0, 'v', 'p', 0.0, 20.0, 'gsv', True)
    far = (0.0, 15.2, 'u', 'q', 0.0, 20.0, 'gsv', True)
    inside = (0.0, 14.8, 'u', 'q', 0.0, 20.0, 'gsv', True)
    coincident = (0.0, 0.0, 'u', 'r', 45.0, 30.0, 'mapillary', True)
    assert dist([a, same_pano])[0] == BIG
    assert dist([a, other_user])[0] < 0.0015
    assert dist([a, far])[0] == BIG
    assert dist([a, inside])[0] < BIG
    assert dist([a, coincident])[0] == 0.0


def test_permutation_symmetry():
    rows = random_rows(8, seed=4)
    perm = [5, 2, 7, 0, 3, 6, 1, 4]
    d = dist(rows)
    dp = dist([rows[k] for k in perm])

    def full(c, n):
        m = np.zeros((n, n))
        iu = np.triu_indices(n, 1)
        m[iu] = c
        return m + m.T

    m, mp = full(d, 8), full(dp, 8)
    for a in range(8):
        for b in range(8):
            assert mp[a, b] == pytest.approx(m[perm[a], perm[b]], rel=1e-12)


def test_rotation_invariance():
    rows = random_rows(10, seed=5)
    d = dist(rows)
    for theta in (37.0, 180.0, 271.5):
        t = math.radians(theta)
        rot = []
        for e, n, u, p, b, dep, s, est in rows:
            # rotate positions clockwise by theta (as a compass bearing increases)
            e2 = e * math.cos(t) + n * math.sin(t)
            n2 = -e * math.sin(t) + n * math.cos(t)
            rot.append((e2, n2, u, p, (b + theta) % 360, dep, s, est))
        # rtol 1e-5: the test's flat east/north -> lat/lng mapping, not the module
        assert np.allclose(dist(rot), d, rtol=1e-5, atol=1e-9)


def test_seam_wrap():
    b0, d0 = ud.ray_from_pixel(0, 1000, 4096, 2048, 123.0)
    bw, dw = ud.ray_from_pixel(4096, 1000, 4096, 2048, 123.0)
    assert b0 == pytest.approx(bw % 360) and d0 == dw
    assert 0.0 <= float(b0) < 360.0 and 0.0 <= float(bw) < 360.0


def test_sigma0_scales_an_isotropic_core():
    # unc_core: with no along-ray growth and a floor half the deployed tolerance's, every
    # pair reads twice as far apart.
    a = (0.0, 0.0, 'u', 'a', 0.0, 20.0, 'gsv', True)
    b = (3.0, 0.0, 'u', 'b', 0.0, 20.0, 'gsv', True)
    iso = ud.sigma_iso_m(0.0075)
    d = dist([a, b], sigma_theta_deg={'gsv': 0.0, 'mapillary': 0.0}, sigma0_m=iso / 2)[0]
    assert d * 1000 == pytest.approx(6.0, rel=1e-9)


def test_sigma_iso_is_the_deployed_tolerance():
    assert ud.sigma_iso_m(0.0075) == pytest.approx(7.5 / (math.sqrt(9.21) * math.sqrt(2)))
    assert ud.sigma_iso_m(0.0075) == pytest.approx(1.747, abs=1e-3)


# ------------------------------------------------------------------ parity


@pytest.mark.parametrize('x,y,w,h,head', [
    (1664, 4160, 13312, 6656, 10.0), (0, 1500, 4096, 2048, 350.0),
    (4095, 1100, 4096, 2048, 0.0), (2880, 1700, 5760, 2880, 181.3),
    (100, 2047, 4096, 2048, 271.0)])
def test_bearing_parity_with_ps_placement(x, y, w, h, head):
    b, _d = ud.ray_from_pixel(x, y, w, h, head)
    hp, _p = ps_placement.pov_from_pano_xy(x, y, w, h, head)
    assert float(b) == pytest.approx(hp % 360.0, abs=1e-9)


@pytest.mark.parametrize('dep', [11.25, 12.0, 20.0, 35.0, 60.0])
def test_range_parity_with_ps_placement_at_and_above_the_blend(dep):
    assert float(ud.flat_range_m(dep)) == pytest.approx(
        ps_placement.estimate_distance_m(dep), rel=1e-12)


def test_depression_from_pixel():
    _b, d = ud.ray_from_pixel(0, 1024 + 256, 4096, 2048, 0.0)
    assert float(d) == pytest.approx(22.5)


def test_sensitivity_is_the_raycast_derivative():
    # d r / d(depression) = -(r^2 + h^2) / h for r = h / tan(depression)
    dep = 14.0
    eps = 1e-6
    num = (ud.flat_range_m(dep - eps) - ud.flat_range_m(dep + eps)) / math.radians(2 * eps)
    assert float(ud.ray_sensitivity_m(dep)) == pytest.approx(num, rel=1e-6)


def test_haversine_matches_the_package():
    haversine = pytest.importorskip('haversine')
    rnd = random.Random(7)
    for _ in range(500):
        lat1, lng1 = rnd.uniform(-60, 60), rnd.uniform(-170, 170)
        lat2, lng2 = lat1 + rnd.uniform(-1e-3, 1e-3), lng1 + rnd.uniform(-1e-3, 1e-3)
        ours = float(ud.haversine_km(lat1, lng1, lat2, lng2))
        # Exact, not approximate: the same order of operations as the package, so a
        # distance on a cut boundary reads the same on both sides of the swap.
        assert ours == haversine.haversine((lat1, lng1), (lat2, lng2))


def test_imports_only_math_sys_numpy():
    tree = ast.parse((REPO_ROOT / 'uncertainty_distance.py').read_text(encoding='utf-8'))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or '').split('.')[0])
    assert mods <= {'math', 'sys', 'numpy'}


def test_frozen_constants_equal_the_committed_fit():
    # #215 commit 3: SIGMA_THETA_DEG is frozen from runs/_pooled/unc_distance/fit.json,
    # rounded to 0.01 degrees. A change to either without the other is caught here.
    import json
    fit = json.loads((REPO_ROOT / 'runs' / '_pooled' / 'unc_distance' / 'fit.json')
                     .read_text(encoding='utf-8'))
    assert ud.SIGMA_THETA_DEG == fit['frozen_sigma_theta_deg']
    for src, st in ud.SIGMA_THETA_DEG.items():
        assert st == round(fit['fits'][src]['primary']['sigma_theta_deg'], 2)
        assert fit['unc_lo_deg'][src] <= st <= fit['unc_hi_deg'][src]
    assert fit['git_clean']


def test_doctests_run():
    import doctest
    assert doctest.testmod(ud).failed == 0


def test_panoramax_takes_the_mapillary_value():
    a = (0.0, 0.0, 'u', 'a', 0.0, depression_for_range(5.0), 'panoramax', True)
    b = (0.0, -8.5, 'u', 'b', 0.0, depression_for_range(13.5), 'panoramax', True)
    as_mly = dist([a, b], sigma_theta_deg={'gsv': 0.0, 'mapillary': 1.5})[0]
    assert as_mly * 1000 == pytest.approx(6.44278, abs=1e-4)
    assert ud.SOURCE_PARAMETER == {'gsv': 'gsv', 'mapillary': 'mapillary',
                                   'panoramax': 'mapillary'}


def test_support_limit_is_20_m():
    brg = np.zeros(3)
    dep = np.array([depression_for_range(19.5), depression_for_range(19.99),
                    depression_for_range(20.01)])
    src = np.array(['gsv'] * 3, dtype=object)
    reasons = ud.fallback_reason(brg, dep, src, np.ones(3, bool), {'gsv': 1.0})
    assert reasons.tolist() == ['', '', 'range']
    assert ud.SUPPORT_RANGE_M == 20.0


def test_fallback_reason_order():
    # Several reasons at once: pose, then source, then not_estimator, then range.
    # Each row has the named reason and every later one, so a reordered check misreads it.
    nan = float('nan')
    r = ud.fallback_reason(np.array([nan, 0.0, 0.0, 0.0]), np.array([3.0, 3.0, 3.0, 3.0]),
                           np.array(['infra3d', 'infra3d', 'gsv', 'gsv'], dtype=object),
                           np.array([False, False, False, True]), {'gsv': 1.0})
    assert r.tolist() == ['pose', 'source', 'not_estimator', 'range']


def test_support_limit_is_inclusive():
    dep = np.array([10.0])
    at = float(ud.flat_range_m(dep)[0])
    args = (np.array([0.0]), dep, np.array(['gsv'], dtype=object), np.array([True]))
    assert ud.fallback_reason(*args, support_range_m=at).tolist() == ['']
    assert ud.fallback_reason(*args, support_range_m=np.nextafter(at, 0)).tolist() == ['range']


def test_antimeridian_pair_reads_as_the_same_pair_elsewhere():
    def pair(lng1, lng2):
        return ud.condensed_km(np.array([10.0, 10.00005]), np.array([lng1, lng2]),
                               np.array(['u', 'u'], dtype=object),
                               np.array(['a', 'b'], dtype=object), np.array([45.0, 45.0]),
                               np.array([10.0, 12.0]), np.array(['gsv', 'gsv'], dtype=object),
                               np.array([True, True]), 0.0075, {'gsv': 2.0})[0]
    assert pair(179.99997, -179.99998) == pytest.approx(pair(-0.00003, 0.00002), rel=1e-6)


def test_sigma0_never_applies_to_fallback_labels():
    a = (0.0, 0.0, 'u', 'a', 0.0, 20.0, 'gsv', False)
    b = (3.0, 0.0, 'u', 'b', 0.0, 20.0, 'gsv', False)
    iso = ud.sigma_iso_m(0.0075)
    d = dist([a, b], sigma_theta_deg={'gsv': 0.0, 'mapillary': 0.0}, sigma0_m=iso / 2)[0]
    assert d * 1000 == pytest.approx(3.0, rel=1e-9)
