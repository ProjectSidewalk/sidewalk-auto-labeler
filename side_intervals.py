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
2. An observed bin is **absent** when its ``evidence / observed`` ratio is below ``tau`` (low p(present)), by
   more than ``RATIO_TIE_EPS`` (``ratio_is_absent``). A ratio equal to ``tau`` is present.
3. Absent bins form runs. Runs separated by at most ``max_gap_m`` of anything (unknown or present bins: a
   driveway apron, a parked car, a missing view) merge, but only when each of the two runs next to the gap holds
   at least ``min_merge_share`` of (its absent metres + the gap's observed metres). Each gap is judged on its
   two neighbours alone, so reversing the segment mirrors the result, and scattered blips never chain into a
   mostly-present interval (at exactly half they still merge: 1 m on / 1 m off reads as one interval). An
   interval needs ``min_absent_m`` of absent bins, except a ``from_verdict`` one (step 5). Unobserved gap bins
   do not count against a merge, so an interval over sparse views can be mostly unknown: read ``observed_m``.
4. Each kept interval carries ``s0``/``s1`` (global along-segment metres), its length, observed and absent
   metres, its mean ratio, an ``anchor_s`` (the absent bin nearest its middle), its endpoints on the ground at
   the strip's middle offset, and a PS hand-off pixel at the anchor from a pano that observed that bin.
5. The side gets a verdict: ``unobserved`` (observed under ``min_observed_fraction`` of the profile),
   ``absent`` (absent bins are at least ``full_fraction`` of the observed length: the full/partial tier of
   PR #231's ``docs/nosidewalk-claude-rural.md``), ``partial`` (at least one kept interval) or ``present``.
   An ``absent`` side always carries an interval (see ``side_intervals``).

Defaults are provisional and not tuned on this readout; any change needs a pre-registered test. ``tau`` = 0.28
is borrowed from PR #230: Seattle's Sonnet 5.5 *face-level* dev tau (``threshold_for_recall`` at 0.67 on dev
faces scored by the q75 of at least 2 views, absent at ``score <= tau``). Here it is applied with ``<`` to a
third statistic, the observed-weighted mean over panos in a bin. Columbus's own dev tau matched 0.28; Laurens'
was 0.88, and 0.28 gave recall 0.594 there (PR #231). ``min_merge_share`` (0.5) was added in review and is as
provisional as the rest.

Ties at ``tau`` (PR #234). Sonnet's answers sit on a few discrete levels, and 0.28 is one of them (11% of Laurens
answers, 6% of Columbus). A bin whose every view answered 0.28 has an exact ratio of 0.28, but its float64
``evidence / observed`` lands on 0.28 or one ulp either side, depending on summation order and platform. A plain
``ratio < tau`` therefore let floating-point rounding decide those bins, and two machines disagreed. The rule is
``ratio < tau - RATIO_TIE_EPS``: a ratio within 1e-12 of ``tau`` is a tie and counts as present, which is the
documented strict ``<`` in exact arithmetic. ``RATIO_TIE_EPS`` is a fixed constant, not a param: it is about
1.8e4 ulps at 0.28 and 1e10 times smaller than the answers' 0.01 steps. PR #230's face-level rule and PR #234's
baselines are ``score <= tau`` (inclusive): at the 0.28 level the readout is one step stricter than they are.

Example:
    >>> import numpy as np
    >>> prof = {'s': np.arange(40) + 0.5, 'observed': np.ones(40), 'n_panos': np.ones(40, dtype=int),
    ...         'ratio': np.r_[np.ones(15), np.zeros(25)]}
    >>> out = side_intervals(prof)
    >>> out['verdict'], [(iv['s0'], iv['s1']) for iv in out['intervals']]
    ('partial', [(15.0, 40.0)])
"""
import math
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

import geo
import ground_grid as gg

CHANNEL = 'sidewalk_present'
EPS_M = 1e-6        # tolerance on metre comparisons, so a bin width not exact in binary (0.1, 0.2 m) meets a limit
RATIO_TIE_EPS = 1e-12   # a ratio this close to tau is a tie (present), so float rounding cannot decide it (PR #234)


def ratio_is_absent(ratio, tau):
    """True where ``ratio`` is below ``tau`` by more than ``RATIO_TIE_EPS``; NaN is never absent.

    Compared in float64. The tolerance only absorbs float64 rounding: a ratio computed in float32 is already ~1e-8
    off and can land either side of it, so callers must build ratios from float64 sums (``ground_grid`` does).

    Example:
        >>> import numpy as np
        >>> ratio_is_absent(np.array([0.2, 0.28, np.nextafter(0.28, 0), 0.28 - 1e-9, np.nan]), 0.28).tolist()
        [True, False, False, True, False]
    """
    r = np.asarray(ratio, dtype=np.float64)
    return np.nan_to_num(r, nan=np.inf) < float(tau) - RATIO_TIE_EPS


@dataclass(frozen=True)
class SideIntervalParams:
    channel: str = CHANNEL
    d_range: tuple = (3.0, 10.0)        # |d| strip that holds a sidewalk, as side_profiles
    ds: float = 1.0                     # profile bin, metres along s
    tau: float = 0.28                   # ratio (p present) below which an observed bin is absent (ties: RATIO_TIE_EPS)
    min_n_panos: int = 1
    min_absent_m: float = 10.0          # fewest absent metres an interval must hold
    max_gap_m: float = 5.0              # absent runs this close may merge ...
    min_merge_share: float = 0.5        # ... if each side holds this share of its absent metres + the gap's seen metres
    full_fraction: float = 0.8          # side verdict 'absent' at or above this share of observed length
    min_observed_fraction: float = 0.5  # below this share of the profile observed, the side is 'unobserved'
    max_dist_m: Optional[float] = None  # passed to side_profiles
    handoff_max_range_m: float = 15.0   # a hand-off pano must see the interval's anchor within this range


def _runs(mask):
    """[(start, stop)) index pairs of True runs in a 1-D boolean array."""
    m = np.r_[False, np.asarray(mask, dtype=bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(d[0::2], d[1::2]))


def _bin_width(s, default):
    """The profile's bin width: the median spacing of its centres (``default`` for a one-bin profile)."""
    return float(np.median(np.diff(s))) if len(s) > 1 else float(default)


def side_intervals(profile, params=SideIntervalParams()):
    """Absent intervals and a verdict for one side profile (one value of ``ground_grid.side_profiles``).

    Returns ``{'intervals': [...], 'verdict', 'observed_m', 'absent_m', 'span_m', 'absent_fraction'}``. Each
    interval is ``{'s0', 's1', 'length_m', 'observed_m', 'absent_m', 'mean_ratio', 'max_n_panos', 'anchor_s',
    'from_verdict'}``: bin edges in metres; ``observed_m`` counts every observed bin in it, present ones too;
    ``anchor_s`` is the centre of the absent bin nearest the interval's middle (where the hand-off points).

    Contract between the verdict and the intervals: intervals are what a consumer emits labels from, and an
    ``absent`` side always has at least one. When no run meets the interval rules on a side that is
    ``absent`` by share (a side shorter than ``min_absent_m``, or runs split by a long unobserved hole), the
    side gets one interval from its first to its last absent bin, with ``from_verdict`` True. An ``unobserved``
    side may still carry intervals: each one is judged on its own observed bins.
    """
    p = params
    s = np.asarray(profile['s'], dtype=float)
    ratio = np.asarray(profile['ratio'], dtype=np.float64)
    n_panos = np.asarray(profile['n_panos'])
    observed = (np.asarray(profile['observed'], dtype=float) >= gg.OBSERVED_EPS) & ~np.isnan(ratio)
    observed &= n_panos >= p.min_n_panos
    absent = observed & ratio_is_absent(ratio, p.tau)
    ds = _bin_width(s, p.ds)

    def share(n_abs, a, b):
        """n_abs absent bins against them plus the observed bins of the gap [a, b)."""
        return n_abs / (n_abs + observed[a:b].sum())

    # Merge absent runs across short gaps of anything, but only when neither run next to the gap is a blip: each
    # of the two adjacent runs must hold min_merge_share of (its absent + the gap's observed metres). Each gap is
    # judged on its two neighbours alone, so the result does not depend on which way the segment is walked, and
    # scattered 1 m blips never chain into a mostly-present "absent" interval.
    runs = _runs(absent)
    merged = []
    for i, (a, b) in enumerate(runs):
        if merged:
            pa, pb = runs[i - 1]
            if ((a - pb) * ds <= p.max_gap_m + EPS_M and share(pb - pa, pb, a) >= p.min_merge_share
                    and share(b - a, pb, a) >= p.min_merge_share):
                a0, _, n0 = merged[-1]
                merged[-1] = (a0, b, n0 + (b - a))
                continue
        merged.append((a, b, b - a))

    def interval(a, b, from_verdict=False):
        seg = slice(a, b)
        obs_here = observed[seg]
        idx = np.flatnonzero(absent[seg]) + a
        mid = (a + b - 1) / 2
        anchor = int(idx[np.argmin(np.abs(idx - mid))])
        return {'s0': float(s[a] - ds / 2), 's1': float(s[b - 1] + ds / 2), 'length_m': float((b - a) * ds),
                'observed_m': float(obs_here.sum() * ds), 'absent_m': float(absent[seg].sum() * ds),
                'mean_ratio': float(np.mean(ratio[seg][obs_here])),
                'max_n_panos': int(np.max(n_panos[seg])), 'anchor_s': float(s[anchor]),
                'from_verdict': from_verdict}

    intervals = [interval(a, b) for a, b, n in merged if n * ds >= p.min_absent_m - EPS_M]
    n_obs, n_abs = int(observed.sum()), int(absent.sum())
    span = len(s) * ds
    frac = n_abs / n_obs if n_obs else float('nan')
    if n_obs == 0 or n_obs < p.min_observed_fraction * len(s) - 1e-9:
        verdict = 'unobserved'
    elif frac >= p.full_fraction:
        verdict = 'absent'
        if not intervals and n_abs:
            idx = np.flatnonzero(absent)
            intervals = [interval(int(idx[0]), int(idx[-1]) + 1, from_verdict=True)]
    elif intervals:
        verdict = 'partial'
    else:
        verdict = 'present'
    return {'intervals': intervals, 'verdict': verdict, 'observed_m': float(n_obs * ds),
            'absent_m': float(n_abs * ds), 'span_m': float(span), 'absent_fraction': frac}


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
    if last is None:
        raise ValueError(f'segment {segment_id!r} has no piece longer than 1e-6 m')
    x0, y0, x1, y1, L, acc = last
    t = min(max(s - acc, 0.0), L)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    # Left of travel is (-uy, ux).
    return f.to_latlng(x0 + t * ux - d * uy, y0 + t * uy + d * ux)


_DATE = re.compile(r'\s*(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?(?:[T ]|$)')


def _date_key(d):
    """A sortable key for a capture date: (year, month, day) as far as given, () when missing or unparseable,
    so ``'2024-11'`` sorts after ``'2024-5'`` and a NaN date is the oldest, not the newest.

    Takes ISO strings (``YYYY``, ``YYYY-M[M]``, ``YYYY-MM-DD``, optionally followed by a ``T`` or space time),
    ``date``/``datetime``/``Timestamp`` and ``numpy.datetime64``. Anything else, including compact
    ``'20240515'``, slashes, a bare integer year or an epoch number, reads as () (oldest). Every source writes
    zero-padded ``YYYY-MM`` today."""
    if d is None:
        return ()
    if isinstance(d, np.datetime64):
        if np.isnat(d):
            return ()
        d = str(d.astype('datetime64[D]'))
    elif hasattr(d, 'isoformat'):
        d = d.isoformat()
    if not isinstance(d, str):
        return ()
    m = _DATE.match(d)
    return tuple(int(x) for x in m.groups() if x is not None) if m else ()


def _handoff(panos, lat, lng, max_range_m, absent_ids=frozenset()):
    """PS's (pano_id, x, y) for (lat, lng) from the candidate ``panos`` (``{pano_id: PanoRecord}``) that see it
    within ``max_range_m``: first a pano in ``absent_ids`` (its own answer there was absent), then the newest
    capture, then the nearest. Newest among those, because a sidewalk built since an old capture would make an
    old view's "absent" wrong; how recency should weigh in the evidence itself is not settled (PR 233)."""
    best = None
    for rec in panos.values():
        pr = geo.ground_point_to_pano(rec.pose, lat, lng, camera_height=rec.camera_height)
        if pr is None or pr.range_m > max_range_m:
            continue
        key = (rec.pano_id in absent_ids, _date_key(rec.capture_date), -pr.range_m)
        if best is None or key > best[0]:
            best = (key, rec.pano_id, pr)
    if best is None:
        return None
    (own_absent, _, _), pid, pr = best
    return {'pano_id': pid, 'x_norm': pr.x_norm, 'y_norm': pr.y_norm, 'range_m': pr.range_m,
            'own_absent': own_absent}


def _strip_cells(grid, ref, p):
    """The cells of ``grid`` that ``side_profiles`` bins, with their segment index, side and bin, from the same
    selection helper (``ground_grid.strip_cells``) so the two can never diverge."""
    lk, flat = gg.strip_cells(grid, ref, p.d_range, p.max_dist_m)
    s = lk['s'].ravel()[flat]
    return {'flat': flat, 'seg': lk['seg'].ravel()[flat], 'side': lk['side'].ravel()[flat],
            'bin': np.floor_divide(s, p.ds).astype(int)}


def _bin_observers(grids, strips, seg_ix, side, b, channel):
    """{pano_id: (record, own observed, own evidence)} over every pano that observed a cell of bin ``b`` of
    (segment, side), summed over tiles (each tile counts only its core, so nothing is double-counted)."""
    out = {}
    for g, st in zip(grids, strips):
        cells = st['flat'][(st['seg'] == seg_ix) & (st['side'] == side) & (st['bin'] == b)]
        if not len(cells):
            continue
        for rec in g.panos.values():
            hit = np.isin(rec.observed_cells, cells, assume_unique=True)
            if not hit.any():
                continue
            ev = rec.cell_evidence.get(channel)
            o = float(rec.observed_w[hit].sum())
            v = float(ev[hit].sum()) if ev is not None else 0.0
            prev = out.get(rec.pano_id)
            out[rec.pano_id] = (rec, o, v) if prev is None else (prev[0], prev[1] + o, prev[2] + v)
    return out


def readout_side_intervals(grids, ref, params=SideIntervalParams()):
    """The NoSidewalk readout over tiles: ``{(segment_id, side): side_intervals(...)}``, with each interval
    also given ground endpoints (``lat0/lng0``, ``lat1/lng1``, at the strip's middle offset) and a PS
    ``handoff`` (or None when no candidate sees the anchor within ``handoff_max_range_m``).

    The hand-off points at the interval's ``anchor_s`` (an absent bin, never a present gap), at the strip's
    middle offset. Candidates are only the panos that observed a cell of that bin; one whose own answer there
    was absent (its own evidence / observed below ``tau``, by ``ratio_is_absent``) wins over one that was not, then newest, then nearest.
    """
    p = params
    grids = list(grids)
    profiles = gg.side_profiles(grids, ref, p.channel, d_range=p.d_range, ds=p.ds, max_dist_m=p.max_dist_m)
    strips = None
    seg_index = {k: i for i, k in enumerate(ref.ids)}
    d_mid = (p.d_range[0] + p.d_range[1]) / 2
    out = {}
    for (seg_id, side), prof in profiles.items():
        res = side_intervals(prof, p)
        for iv in res['intervals']:
            iv['lat0'], iv['lng0'] = point_at(ref, seg_id, iv['s0'], side * d_mid)
            iv['lat1'], iv['lng1'] = point_at(ref, seg_id, iv['s1'], side * d_mid)
            if strips is None:
                strips = [_strip_cells(g, ref, p) for g in grids]
            b = int(math.floor(iv['anchor_s'] / p.ds))
            obs = _bin_observers(grids, strips, seg_index[seg_id], side, b, p.channel)
            absent_ids = {pid for pid, (_, o, v) in obs.items() if o > 0 and ratio_is_absent(v / o, p.tau)}
            alat, alng = point_at(ref, seg_id, iv['anchor_s'], side * d_mid)
            iv['handoff'] = _handoff({pid: r for pid, (r, _, _) in obs.items()}, alat, alng,
                                     p.handoff_max_range_m, absent_ids)
        out[(seg_id, side)] = res
    return out
