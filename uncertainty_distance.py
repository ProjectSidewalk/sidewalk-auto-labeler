"""Range-aware clustering distance for point-type labels (#215) -- numpy and stdlib only.

Project Sidewalk clusters a label type with complete linkage over the haversine distance
between stored label positions, cut at a fixed tolerance (7.5 m for CurbRamp), with a
same-(user, pano) cannot-link (SidewalkWebpage `scripts/label_clustering.py`). A label's
stored position comes from a flat raycast along its pixel's bearing, so its error lies
mostly ALONG that ray and grows with range. This module keeps the deployed tolerance in
every direction and adds an along-ray term that grows with range, so two labels whose
offset lies along a far label's ray read closer than their haversine distance. It never
reads them farther apart, and no label is moved.

Per label, from what the server holds (pixel, pano size, camera heading, source):

    bearing    = (camera_heading - 180 + 360 * pano_x / pano_width) mod 360
    depression = 180 * pano_y / pano_height - 90
    r          = h0 / tan(depression)          flat range at the server's camera height h0
    J          = (r^2 + h0^2) / h0             |dr/d(depression)|, metres per radian
    Sigma      = s0^2 I + (J sigma_theta)^2 u u^T,   u = (sin bearing, cos bearing)

with s0 = sigma_iso = T / (sqrt(GATE_CHI2) sqrt 2) for the deployed tolerance T. For two
labels i, j at haversine distance hav and unit offset direction d (local east/north):

    d_eq = hav * sqrt(2 sigma_iso^2 * d^T (Sigma_i + Sigma_j)^-1 d)

Sigma_i + Sigma_j >= 2 sigma_iso^2 I, so d_eq <= hav, with equality when sigma_theta = 0
or when d is perpendicular to both rays. GATE_CHI2 is only a unit conversion here: sigma_iso
is the deployed tolerance, not a measured sigma.

sigma_theta is an EFFECTIVE growth coefficient on stored positions, fitted per imagery
source (scripts/unc_distance_study.py fit, docs/uncertainty-distance.md). It absorbs pitch
error, ground slope and the estimator tail's shortfall; it is not a physical pitch error.

Kept from the deployed rule: the same (user, pano) gives sys.float_info.max, and so does a
pair more than MAX_PAIR_M apart (bounds cluster diameter and keeps blocking exact). A label
takes Sigma = sigma_iso^2 I (the deployed rule) when its pose is missing, its source has no
fitted value, it was not placed by the estimator (depth-placed rows), or its flat range is
over SUPPORT_RANGE_M (including at or above the horizon).

Self-contained on purpose: SidewalkWebpage's label_clustering.py could import it unchanged.

Example:
    >>> import numpy as np
    >>> d = condensed_km(np.array([47.0, 47.0 - 8.5 / 111195.08]), np.array([-122.0, -122.0]),
    ...                  np.array(['u', 'u']), np.array(['a', 'b']),
    ...                  np.array([0.0, 0.0]), np.array([25.09, 9.84]),   # 5 m and 13.5 m
    ...                  np.array(['mapillary', 'mapillary']), np.array([True, True]),
    ...                  0.0075, sigma_theta_deg={'mapillary': 1.5})
    >>> round(float(d[0]) * 1000, 2)   # 8.5 m apart along the rays: reads under 7.5 m
    6.44
"""
import math
import sys

import numpy as np

# The server's camera height for the flat raycast (PanoDataService LatLngEstimation; the
# same constant as ps_placement.CAMERA_HEIGHT_M).
CAMERA_HEIGHT_M = 2.341219672825709
# The `haversine` package's mean Earth radius, which label_clustering.py calls.
EARTH_RADIUS_KM = 6371.0088
# chi-square(2 dof) 99th percentile: converts the deployed tolerance to sigma_iso.
GATE_CHI2 = 9.21
# Pairs farther apart than this never merge (sys.float_info.max), as for the widest cut
# the harness sweeps.
MAX_PAIR_M = 15.0
# Labels whose flat range exceeds this keep the deployed rule: the fit has no data there.
SUPPORT_RANGE_M = 20.0
# Along-ray growth per imagery source, degrees, frozen 2026-12-09 from
# runs/_pooled/unc_distance/fit.json `frozen_sigma_theta_deg` (the far-band mixture fit on
# seven non-Richmond cities, docs/uncertainty-distance.md section 3), before any Richmond or
# human-city score. tests/test_uncertainty_distance.py pins the two together. A source
# mapped to None would mean no fitted value, so the deployed rule.
SIGMA_THETA_DEG = {'gsv': 1.44, 'mapillary': 1.74}
# Which fitted value each pano_source uses. Panoramax takes Mapillary's (no fit city); a
# source not listed (infra3d) keeps the deployed rule.
SOURCE_PARAMETER = {'gsv': 'gsv', 'mapillary': 'mapillary', 'panoramax': 'mapillary'}

FLOAT_MAX = sys.float_info.max


def ray_from_pixel(pano_x, pano_y, pano_width, pano_height, camera_heading):
    """(bearing_deg in [0, 360), depression_deg) of a label's pixel, as the server reads it
    (calculatePovFromPanoXY; depression = -pitch). Accepts scalars or arrays.

    Example:
        >>> b, d = ray_from_pixel(1664, 4160, 13312, 6656, 10.0)
        >>> float(b), float(d)
        (235.0, 22.5)
    """
    x = np.asarray(pano_x, dtype=float)
    y = np.asarray(pano_y, dtype=float)
    bearing = np.mod(np.asarray(camera_heading, dtype=float) - 180.0
                     + 360.0 * x / np.asarray(pano_width, dtype=float), 360.0)
    depression = 180.0 * y / np.asarray(pano_height, dtype=float) - 90.0
    return bearing, depression


def flat_range_m(depression_deg, camera_height_m=CAMERA_HEIGHT_M):
    """Flat-ground range (m) at a depression; inf at or above the horizon (or NaN in, NaN
    out). Equals ps_placement.estimate_distance_m at 11.25 degrees and steeper.

    Example:
        >>> round(float(flat_range_m(45.0)), 6) == round(CAMERA_HEIGHT_M, 6)
        True
    """
    dep = np.asarray(depression_deg, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = camera_height_m / np.tan(np.radians(dep))
    return np.where(dep > 0, r, np.where(np.isnan(dep), np.nan, np.inf))


def ray_sensitivity_m(depression_deg, camera_height_m=CAMERA_HEIGHT_M):
    """J = (r^2 + h^2) / h, metres of flat range per radian of depression error."""
    r = flat_range_m(depression_deg, camera_height_m)
    return (r * r + camera_height_m ** 2) / camera_height_m


def sigma_iso_m(threshold_km, gate_chi2=GATE_CHI2):
    """The isotropic sigma (m) whose gate equals the deployed tolerance:
    T / (sqrt(gate) * sqrt(2)); 1.747 m for CurbRamp's 7.5 m."""
    return threshold_km * 1000.0 / (math.sqrt(gate_chi2) * math.sqrt(2.0))


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance (km), the `haversine` package's formula and radius, in its
    order of operations (radians first, then differences; radius times 2 asin). numpy's
    transcendental functions may still differ from `math`'s in the last bit."""
    p1 = np.radians(np.asarray(lat1, dtype=float))
    l1 = np.radians(np.asarray(lng1, dtype=float))
    p2 = np.radians(np.asarray(lat2, dtype=float))
    l2 = np.radians(np.asarray(lng2, dtype=float))
    d = np.sin((p2 - p1) * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) * 0.5) ** 2
    return EARTH_RADIUS_KM * (2.0 * np.arcsin(np.sqrt(d)))


def _parameter(source, sigma_theta_deg):
    """sigma_theta (deg) for one pano_source, or None (no fitted value)."""
    key = SOURCE_PARAMETER.get(source) if isinstance(source, str) else None
    return None if key is None else sigma_theta_deg.get(key)


def fallback_reason(bearing_deg, depression_deg, source, estimator_placed,
                    sigma_theta_deg=None, support_range_m=SUPPORT_RANGE_M):
    """Per label: '' when the range model applies, else why the deployed rule is kept:
    'pose' (bearing or depression missing), 'source' (no fitted value for it),
    'not_estimator' (not placed by the estimator), 'range' (flat range over the support
    limit, including at or above the horizon). The first that applies wins, in that order.

    Example:
        >>> fallback_reason(np.array([0.0, 0.0]), np.array([20.0, 5.0]),
        ...                 np.array(['gsv', 'gsv']), np.array([True, True]),
        ...                 {'gsv': 1.0}).tolist()
        ['', 'range']
    """
    sig = SIGMA_THETA_DEG if sigma_theta_deg is None else sigma_theta_deg
    b = np.asarray(bearing_deg, dtype=float)
    d = np.asarray(depression_deg, dtype=float)
    est = np.asarray(estimator_placed, dtype=bool)
    src = np.asarray(source, dtype=object)
    r = flat_range_m(d)
    out = np.full(len(b), '', dtype=object)
    for k in range(len(b)):
        if not (math.isfinite(b[k]) and math.isfinite(d[k])):
            out[k] = 'pose'
        elif _parameter(src[k], sig) is None:
            out[k] = 'source'
        elif not est[k]:
            out[k] = 'not_estimator'
        elif not r[k] <= support_range_m:
            out[k] = 'range'
    return out


def label_covariances(bearing_deg, depression_deg, source, estimator_placed, threshold_km,
                      sigma_theta_deg=None, sigma0_m=None):
    """(sxx, sxy, syy) per label in local (east, north) metres, and the fallback reasons.

    sigma0_m=None uses the deployed tolerance's sigma_iso as the floor (the `unc` arm); a
    number replaces it for labels the model covers (the descriptive `unc_core` arm).
    Fallback labels always take sigma_iso^2 I.
    """
    sig = SIGMA_THETA_DEG if sigma_theta_deg is None else sigma_theta_deg
    reasons = fallback_reason(bearing_deg, depression_deg, source, estimator_placed, sig)
    iso = sigma_iso_m(threshold_km)
    n = len(reasons)
    covered = reasons == ''
    st = np.zeros(n)
    src = np.asarray(source, dtype=object)
    for k in np.flatnonzero(covered):
        st[k] = math.radians(float(_parameter(src[k], sig)))
    b = np.radians(np.where(covered, np.asarray(bearing_deg, dtype=float), 0.0))
    dep = np.where(covered, np.asarray(depression_deg, dtype=float), 45.0)
    a2 = np.where(covered, (ray_sensitivity_m(dep) * st) ** 2, 0.0)
    s0 = np.where(covered, iso if sigma0_m is None else float(sigma0_m), iso)
    ux, uy = np.sin(b), np.cos(b)
    return (s0 * s0 + a2 * ux * ux, a2 * ux * uy, s0 * s0 + a2 * uy * uy), reasons


def condensed_km(lat, lng, user_id, pano_id, bearing_deg, depression_deg, source,
                 estimator_placed, threshold_km, sigma_theta_deg=None, sigma0_m=None):
    """Condensed distance vector (km, scipy pdist order) for complete linkage, cut at
    threshold_km exactly as the server cuts it.

    Arrays are aligned per label. `source` is the PS pano_source ('gsv', 'mapillary',
    'panoramax', ...). `estimator_placed` is False for rows the server placed with depth
    rather than the estimator. sigma_theta_deg defaults to SIGMA_THETA_DEG; sigma0_m=None
    is the `unc` arm (see label_covariances).
    """
    lat = np.asarray(lat, dtype=float)
    lng = np.asarray(lng, dtype=float)
    users = np.asarray(user_id, dtype=object)
    panos = np.asarray(pano_id, dtype=object)
    n = len(lat)
    i, j = np.triu_indices(n, 1)
    if not len(i):
        return np.zeros(0)
    (sxx, sxy, syy), _reasons = label_covariances(bearing_deg, depression_deg, source,
                                                  estimator_placed, threshold_km,
                                                  sigma_theta_deg, sigma0_m)
    iso = sigma_iso_m(threshold_km)
    hav = haversine_km(lat[i], lng[i], lat[j], lng[j])

    # Unit offset direction in a local east/north plane at the pair's mid-latitude; only
    # its direction is used, the length is the haversine.
    mid = np.radians((lat[i] + lat[j]) * 0.5)
    dx = np.radians(np.mod(lng[j] - lng[i] + 180.0, 360.0) - 180.0) * np.cos(mid)
    dy = np.radians(lat[j] - lat[i])
    norm = np.hypot(dx, dy)
    with np.errstate(invalid='ignore', divide='ignore'):
        ex = np.where(norm > 0, dx / norm, 0.0)
        ey = np.where(norm > 0, dy / norm, 0.0)
    axx, axy, ayy = sxx[i] + sxx[j], sxy[i] + sxy[j], syy[i] + syy[j]
    det = axx * ayy - axy * axy
    q = (ayy * ex * ex - 2.0 * axy * ex * ey + axx * ey * ey) / det
    factor = np.sqrt(2.0 * iso * iso * q)
    if sigma0_m is None:
        # <= 1 by construction when the floor is sigma_iso; the clip removes rounding so
        # d_eq never exceeds hav. (A smaller floor, unc_core, can legitimately exceed 1.)
        factor = np.minimum(factor, 1.0)
    # Pairs with no along-ray term on either side take the haversine itself (no factor).
    # haversine_km follows the package's order of operations, and was bit-identical to it
    # on 20,000 random pairs here, but numpy's sin/cos are not guaranteed to equal math's
    # in the last bit on every platform.
    plain = (axx == ayy) & (axy == 0.0) & (axx == 2.0 * iso * iso)
    d = np.where(plain | (norm == 0), hav, hav * factor)

    same = (users[i] == users[j]) & (panos[i] == panos[j])
    d = np.where(same | (hav * 1000.0 > MAX_PAIR_M), FLOAT_MAX, d)
    return d
