"""Google camera height by capture month, read from pairs of photos that see one ramp.

Two detections on two photos of the same month, cameras 4-30 m apart: their bearings cross
at a point, and each camera's height is then distance x tan(depression). A true pair gives
the same height twice and a wrong pair does not, so only pairs whose two heights agree
within 8% are kept (that rule favours no height). Chance pairs are measured by turning the
second photo's bearings 40 degrees each way, and their histogram is taken away. No depth,
no map record and no assumed height is used.

`fuse_sites.py --camera-height-m auto-era` reads 2018 with this, the year Google changed
cameras town by town; see docs/camera-height-study.md, "Height by camera era". Constants are
those of the frozen two-view test: changing one makes that test say nothing about this code.
"""
import math

import numpy as np

MIN_PAIRS = 40              # a month (or year) with fewer kept pairs has no reading
MIN_CONFIDENCE = 0.55
MIN_DEPRESSION_DEG = 9.0
BASELINE_M = (4.0, 30.0)    # distance between the two cameras
RANGE_M = (3.0, 18.0)       # camera to crossing point, both cameras
MIN_SIN_CROSSING = 0.5      # bearings must cross at 30 degrees or more
AGREE_LOG = 0.08
CHANCE_TURNS_DEG = (40.0, -40.0)
BANDWIDTH_M = 0.08
GRID_M = np.arange(1.0, 4.001, 0.01)


def pair_heights(cam, pano, bearing, depression, turn=0.0):
    """Heights (m) of the kept pairs. `cam` is n x 2 metres (one row per detection), `pano`
    integer photo ids, angles in degrees; `turn` rotates the second photo's bearings."""
    from scipy.spatial import cKDTree
    keep = depression >= MIN_DEPRESSION_DEG
    cam, pano, bearing, depression = (a[keep] for a in (cam, pano, bearing, depression))
    if len(cam) < 2:
        return np.empty(0)
    ij = cKDTree(cam).query_pairs(BASELINE_M[1], output_type='ndarray')
    ij = ij[pano[ij[:, 0]] != pano[ij[:, 1]]]
    base = cam[ij[:, 1]] - cam[ij[:, 0]]
    far = np.hypot(base[:, 0], base[:, 1]) > BASELINE_M[0]
    ij, base = ij[far], base[far]
    a, b = np.radians(bearing[ij[:, 0]]), np.radians(bearing[ij[:, 1]] + turn)
    ue, un, ve, vn = np.sin(a), np.cos(a), np.sin(b), np.cos(b)
    cross = ue * vn - un * ve
    ok = np.abs(cross) >= MIN_SIN_CROSSING
    ij, base, ue, un, ve, vn, cross = (x[ok] for x in (ij, base, ue, un, ve, vn, cross))
    ri = (base[:, 0] * vn - base[:, 1] * ve) / cross
    rj = (base[:, 0] * un - base[:, 1] * ue) / cross
    lo, hi = RANGE_M
    ok = (ri >= lo) & (ri <= hi) & (rj >= lo) & (rj <= hi)
    ij, ri, rj = ij[ok], ri[ok], rj[ok]
    hi_ = ri * np.tan(np.radians(depression[ij[:, 0]]))
    hj_ = rj * np.tan(np.radians(depression[ij[:, 1]]))
    agree = np.abs(np.log(hi_ / hj_)) < AGREE_LOG
    return np.sqrt(hi_ * hj_)[agree]


def _density(heights):
    if not len(heights):
        return np.zeros(len(GRID_M))
    return np.exp(-0.5 * ((GRID_M[:, None] - heights[None]) / BANDWIDTH_M) ** 2).sum(1)


def peak_height(pairs, chance_pairs):
    """The height at the top of (kept pairs - chance pairs / number of turns)."""
    density = _density(pairs) - _density(chance_pairs) / len(CHANCE_TURNS_DEG)
    return float(GRID_M[np.argmax(density)])


def month_readings(panos):
    """{'YYYY-MM': {'height_m', 'level', 'pairs'}} for the capture months in `panos`
    (fuse_sites.SlimPanos of ONE year; the caller filters source and year).

    Pairs are only ever formed inside one month. A month with MIN_PAIRS kept pairs reads
    itself ('month'); a thinner one takes all the year's months pooled ('year'); if that is
    thin too, height_m is None ('none'). A 'year' reading says which camera has more
    pairs, not which one took that month: the caller decides whether to trust it.
    """
    from detectors import on_camera_rig
    by_month = {}
    # One row per photo and month: a file may list a pano id twice, even under two dates.
    for p in {(p.capture_date[:7], p.pano_id): p for p in panos}.values():
        by_month.setdefault(p.capture_date[:7], []).append(p)
    if len({m[:4] for m in by_month}) > 1:
        raise ValueError(f'month_readings pools across months, so it takes one capture '
                         f'year, got {sorted(by_month)}')
    # A local plane is plenty for 30 m baselines; one origin so a rerun is identical.
    lat0 = min((p.lat for p in panos), default=0.0)
    lng0 = min((p.lng for p in panos), default=0.0)
    m_per_deg = math.pi / 180 * 6371000
    kept, chance = {}, {}
    for month, group in by_month.items():
        rows = [((p.lng - lng0) * m_per_deg * math.cos(math.radians(lat0)),
                 (p.lat - lat0) * m_per_deg, k,
                 p.camera_heading - 180 + 360 * x, 180 * y - 90)
                for k, p in enumerate(sorted(group, key=lambda p: p.pano_id))
                for _, x, y, conf in p.detections
                if conf >= MIN_CONFIDENCE and not on_camera_rig(y)]
        t = np.array(rows, float).reshape(-1, 5)
        args = t[:, :2], t[:, 2], t[:, 3], t[:, 4]
        kept[month] = pair_heights(*args)
        chance[month] = np.concatenate([pair_heights(*args, turn=d)
                                        for d in CHANCE_TURNS_DEG])
    out = {}
    for month in sorted(by_month):
        out[month] = {'height_m': None, 'level': 'none', 'pairs': len(kept[month])}
        for level, months in (('month', [month]), ('year', sorted(by_month))):
            h = np.concatenate([kept[m] for m in months])
            if len(h) >= MIN_PAIRS:
                c = np.concatenate([chance[m] for m in months])
                out[month] = {'height_m': round(peak_height(h, c), 2), 'level': level,
                              'pairs': len(h)}
                break
    return out
