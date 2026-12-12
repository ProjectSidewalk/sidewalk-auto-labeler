"""NoSidewalk readout on the shared ground grid: where along each street side the sidewalk is missing.

Issue #220. The per-face teacher checks (PR #230, PR #231) found that per-view answers are read correctly, but
pooling a side's views into one score (q75) turns a side whose sidewalk ends partway into "present" (Laurens
partial-absent face AUC 0.804, Columbus 0.848, against 0.977 and 0.975 for fully absent sides). So NoSidewalk
fuses per view on ``ground_grid`` and reads out *intervals* along each (segment, side), not one verdict per face.

Input: ``GroundGrid`` tiles whose ``sidewalk_present`` channel holds each view's p(present) (e.g.
``ground_grid.footprint_from_view`` with the teacher's or a student's score), plus ``RefSegments`` for the
street centrelines. ``side_profiles`` turns them into a 1-D profile per (segment, side) over the 3-10 m strip.

Readout, per profile (``side_intervals``):

1. A bin is **observed** when ``observed >= OBSERVED_EPS`` and at least ``min_n_panos`` panos looked at it;
   otherwise it is unknown, never absent.
2. An observed bin is **absent** when its ``evidence / observed`` ratio is below ``tau`` (low p(present)).
3. Absent bins form runs; runs separated by at most ``max_gap_m`` of anything (unknown or present bins: a
   driveway apron, a parked car, a missing view) merge. Runs shorter than ``min_absent_m`` are dropped.
4. Each kept interval carries ``s0``/``s1`` (global along-segment metres), its length, how much of it was
   observed, its mean ratio, its endpoints on the ground at the strip's middle offset, and a PS hand-off pixel.
5. The side gets a verdict: ``unobserved`` (observed under ``min_observed_fraction`` of the profile),
   ``absent`` (absent bins are at least ``full_fraction`` of the observed length, #221's 80% rule), ``partial``
   (at least one kept interval) or ``present``.

Defaults are provisional (``tau`` is Seattle's dev tau for Sonnet 5.5 per view, 0.28, PR #230; Columbus's dev
tau matched it, PR #231). They are not tuned on this readout; any change needs a pre-registered test.

Example:
    >>> import numpy as np
    >>> prof = {'s': np.arange(40) + 0.5, 'observed': np.ones(40), 'n_panos': np.ones(40, dtype=int),
    ...         'ratio': np.r_[np.ones(15), np.zeros(25)]}
    >>> out = side_intervals(prof)
    >>> out['verdict'], [(iv['s0'], iv['s1']) for iv in out['intervals']]
    ('partial', [(15.0, 40.0)])
"""
import math
from dataclasses import dataclass

import numpy as np

import geo
import ground_grid as gg

CHANNEL = 'sidewalk_present'


@dataclass(frozen=True)
class SideIntervalParams:
    channel: str = CHANNEL
    d_range: tuple = (3.0, 10.0)        # |d| strip that holds a sidewalk, as side_profiles
    ds: float = 1.0                     # profile bin, metres along s
    tau: float = 0.28                   # ratio (p present) below which an observed bin is absent
    min_n_panos: int = 1
    min_absent_m: float = 10.0          # shortest interval reported
    max_gap_m: float = 5.0              # absent runs this close merge
    full_fraction: float = 0.8          # side verdict 'absent' at or above this share of observed length
    min_observed_fraction: float = 0.5  # below this share of the profile observed, the side is 'unobserved'
    max_dist_m: float = None            # passed to side_profiles
    handoff_max_range_m: float = 15.0   # a hand-off pano must see the interval's midpoint within this range


def _runs(mask):
    """[(start, stop)) index pairs of True runs in a 1-D boolean array."""
    m = np.r_[False, np.asarray(mask, dtype=bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(d[0::2], d[1::2]))


def side_intervals(profile, params=SideIntervalParams()):
    """Absent intervals and a verdict for one side profile (one value of ``ground_grid.side_profiles``).

    Returns ``{'intervals': [...], 'verdict', 'observed_m', 'absent_m', 'span_m', 'absent_fraction'}``; each
    interval is ``{'s0', 's1', 'length_m', 'observed_m', 'mean_ratio', 'max_n_panos'}`` (bin edges in metres).
    """
    p = params
    s = np.asarray(profile['s'], dtype=float)
    ratio = np.asarray(profile['ratio'], dtype=float)
    observed = (np.asarray(profile['observed'], dtype=float) >= gg.OBSERVED_EPS) & ~np.isnan(ratio)
    observed &= np.asarray(profile['n_panos']) >= p.min_n_panos
    absent = observed & (np.nan_to_num(ratio, nan=1.0) < p.tau)
    ds = float(s[1] - s[0]) if len(s) > 1 else p.ds
    # Merge absent runs across short gaps of anything.
    runs = _runs(absent)
    merged = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * ds <= p.max_gap_m:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    intervals = []
    for a, b in merged:
        length = (b - a) * ds
        if length < p.min_absent_m:
            continue
        seg = slice(a, b)
        obs_here = observed[seg]
        intervals.append({
            's0': float(s[a] - ds / 2), 's1': float(s[b - 1] + ds / 2), 'length_m': float(length),
            'observed_m': float(obs_here.sum() * ds),
            'mean_ratio': float(np.mean(ratio[seg][obs_here])) if obs_here.any() else float('nan'),
            'max_n_panos': int(np.max(np.asarray(profile['n_panos'])[seg]))})
    span = len(s) * ds
    obs_m = float(observed.sum() * ds)
    abs_m = float(absent.sum() * ds)
    frac = abs_m / obs_m if obs_m > 0 else float('nan')
    if span == 0 or obs_m < p.min_observed_fraction * span:
        verdict = 'unobserved'
    elif frac >= p.full_fraction:
        verdict = 'absent'
    elif intervals:
        verdict = 'partial'
    else:
        verdict = 'present'
    return {'intervals': intervals, 'verdict': verdict, 'observed_m': obs_m, 'absent_m': abs_m,
            'span_m': float(span), 'absent_fraction': frac}


def point_at(ref, segment_id, s, d):
    """(lat, lng) at along-segment ``s`` and signed offset ``d`` (positive left), in the segment's own frame,
    the same frame ``RefSegments`` measures ``s`` and ``d`` in. ``s`` is clipped to the polyline."""
    pts = ref.coords[segment_id]
    f = geo.LocalFrame(*pts[0])
    xy = [f.to_enu(lat, lng) for lat, lng in pts]
    acc = 0.0
    last = None
    for (x0, y0), (x1, y1) in zip(xy, xy[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            continue
        last = (x0, y0, x1, y1, L, acc)
        if s <= acc + L:
            break
        acc += L
    x0, y0, x1, y1, L, acc = last
    t = min(max(s - acc, 0.0), L)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    # Left of travel is (-uy, ux).
    return f.to_latlng(x0 + t * ux - d * uy, y0 + t * uy + d * ux)


def _handoff(panos, lat, lng, max_range_m):
    """The newest pano (by capture date, then nearest) that sees (lat, lng) within ``max_range_m``, as PS's
    (pano_id, x, y). Newest, because a sidewalk built since an old capture would make an old view's
    "absent" wrong."""
    best = None
    for rec in panos.values():
        pr = geo.ground_point_to_pano(rec.pose, lat, lng, camera_height=rec.camera_height)
        if pr is None or pr.range_m > max_range_m:
            continue
        key = (str(rec.capture_date or ''), -pr.range_m)
        if best is None or key > best[0]:
            best = (key, rec.pano_id, pr)
    if best is None:
        return None
    _, pid, pr = best
    return {'pano_id': pid, 'x_norm': pr.x_norm, 'y_norm': pr.y_norm, 'range_m': pr.range_m}


def readout_side_intervals(grids, ref, params=SideIntervalParams()):
    """The NoSidewalk readout over tiles: ``{(segment_id, side): side_intervals(...)}``, with each interval
    also given ground endpoints (``lat0/lng0``, ``lat1/lng1``, at the strip's middle offset) and a PS
    ``handoff`` at its midpoint (or None when no pano sees it within ``handoff_max_range_m``)."""
    p = params
    profiles = gg.side_profiles(grids, ref, p.channel, d_range=p.d_range, ds=p.ds, max_dist_m=p.max_dist_m)
    panos = {}
    for g in grids:
        panos.update(g.panos)
    d_mid = (p.d_range[0] + p.d_range[1]) / 2
    out = {}
    for (seg_id, side), prof in profiles.items():
        res = side_intervals(prof, p)
        for iv in res['intervals']:
            iv['lat0'], iv['lng0'] = point_at(ref, seg_id, iv['s0'], side * d_mid)
            iv['lat1'], iv['lng1'] = point_at(ref, seg_id, iv['s1'], side * d_mid)
            mlat, mlng = point_at(ref, seg_id, (iv['s0'] + iv['s1']) / 2, side * d_mid)
            iv['handoff'] = _handoff(panos, mlat, mlng, p.handoff_max_range_m)
        out[(seg_id, side)] = res
    return out
