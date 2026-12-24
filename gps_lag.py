"""Does a contributor's position trail (or lead) the camera? A check that needs no truth and no detections.

At a corner, the heading reconstructed from the IMAGES turns with the car. If the position fixes are late,
the travel direction they trace turns late too. The lag is the time shift at which the two agree best.

    pos(t) is where the car was at t - lag        lag > 0: the fix trails the camera; lag < 0: it leads
    corrected position of a pano taken at t = track(t + lag)   (`shift_positions`)

Found on Honolulu (one contributor, 2.3 to 3.7 s behind) and Laurens (1.2 s ahead by this test; about 1.4 s
when fitted to ramp positions, so the interval below is resampling spread, not accuracy). `position_check.py`
cannot see it: that check measures distance across the street, and a lag moves a pano along it.

Limits:
- The heading must come from the images (Mapillary's computed compass). A camera's own compass is often the GPS
  course: on Laurens it turns a 1.2 s lead into a 0.95 s trail.
- Run it on the raw GPS fix. On Mapillary's corrected (SfM) position it is nearly blind: heading and position come
  from one reconstruction, so they agree even when the whole track is displaced along the street.
- It needs turns taken at speed, with panos at most MAX_GAP_S apart around them.
- It is one number per contributor; `per_sequence` shows whether it is stable over sequences and dates.

Example (the interval needs at least MIN_SEQUENCES sequences):
    r = turn_lag(x, y, camera_heading, sequence_id, captured_at_s)
    r['status'], r['lag_s'], r['ci95']      # ('ok', -1.18, [-1.2, -1.16]) on Laurens' raw fix
"""
import numpy as np

LAGS_S = np.arange(-6, 8.01, 0.25)
COURSE_HALF_S = 1.5      # travel direction = displacement over 2 x this
MIN_COURSE_M = 3.0       # below this displacement the travel direction is noise
TURN_HALF_S = 4.0        # a turn sample: the image heading changes by TURN_DEG over 2 x this
TURN_DEG = (30.0, 200.0)
CONTEXT_S = 10.0         # the track must be unbroken this long on both sides of a sample
MAX_GAP_S = 6.0
MISFIT_CAP_DEG = 60.0
MIN_SEQ_SAMPLES = 8      # below this a sequence is not used
MIN_OWN_SAMPLES = 25     # a sequence gets its own lag from here
MIN_SAMPLES = 50         # a contributor is judged from here
MIN_SEQUENCES = 5        # and only then has an interval
MAX_MISFIT_DEG = 20.0    # a worse best fit means heading and travel do not follow each other


def _track(xy, t):
    """Unique times and the mean position at each."""
    times, inverse = np.unique(t, return_inverse=True)
    n = np.bincount(inverse)
    return times, np.column_stack([np.bincount(inverse, xy[:, c]) / n for c in (0, 1)])


def _at(times, track, when):
    return np.column_stack([np.interp(when, times, track[:, c]) for c in (0, 1)])


def _groups(names):
    unique, inverse = np.unique(np.asarray(names).astype(str), return_inverse=True)
    return {str(n): np.flatnonzero(inverse == i) for i, n in enumerate(unique)}


def _sequence_misfit(xy, heading, t):
    """(summed misfit in degrees at each of LAGS_S, number of turn samples) of one sequence, or None."""
    times, track = _track(xy, t)
    if len(times) < 15:
        return None
    # panos sharing a timestamp (whole-second clocks: 45% of one run's panos) get their mean heading, as
    # _track gives them their mean position
    inverse = np.unique(t, return_inverse=True)[1]
    h = np.radians(heading)
    turn = np.unwrap(np.arctan2(np.bincount(inverse, np.sin(h)), np.bincount(inverse, np.cos(h))))
    gaps = np.diff(times)
    lo, hi = np.searchsorted(times, times - CONTEXT_S), np.searchsorted(times, times + CONTEXT_S)
    unbroken = np.array([a > 0 and b < len(times) and gaps[a - 1:b].max() <= MAX_GAP_S for a, b in zip(lo, hi)])
    change = np.degrees(np.abs(np.interp(times + TURN_HALF_S, times, turn)
                               - np.interp(times - TURN_HALF_S, times, turn)))
    use = unbroken & (change > TURN_DEG[0]) & (change < TURN_DEG[1])
    if use.sum() < MIN_SEQ_SAMPLES:
        return None
    course = []
    for lag in LAGS_S:
        d = (_at(times, track, times[use] + lag + COURSE_HALF_S) - _at(times, track, times[use] + lag - COURSE_HALF_S))
        course.append(np.where(np.hypot(d[:, 0], d[:, 1]) > MIN_COURSE_M, np.arctan2(d[:, 0], d[:, 1]), np.nan))
    course = np.array(course)
    moving = np.isfinite(course).all(axis=0)            # the same samples at every lag
    if moving.sum() < MIN_SEQ_SAMPLES:
        return None
    z = np.exp(1j * (turn[use][moving][None] - course[:, moving]))
    mount = np.angle(np.median(z.real, axis=1) + 1j * np.median(z.imag, axis=1))     # the camera's angle on the car
    off = np.degrees(np.abs(np.angle(z * np.exp(-1j * mount)[:, None])))
    return np.minimum(off, MISFIT_CAP_DEG).sum(axis=1), int(moving.sum())


def _best(misfit):
    """The lag of least misfit, refined between grid points."""
    i = int(np.argmin(misfit))
    if 0 < i < len(LAGS_S) - 1:
        a, b, c = misfit[i - 1:i + 2]
        if a - 2 * b + c > 0:
            return float(LAGS_S[i] + (LAGS_S[1] - LAGS_S[0]) * 0.5 * (a - c) / (a - 2 * b + c))
    return float(LAGS_S[i])


def turn_lag(x, y, heading_deg, sequence, time_s, n_boot=1000, seed=0):
    """The lag of one contributor's positions.

    x, y: metres east and north, any position field. heading_deg: camera heading from the images. sequence: ids.
    time_s: capture time in seconds. Returns a dict of plain Python values:

    status            'ok', or 'cannot_judge' with `reason`
    lag_s, ci95       best lag and its 95% interval, resampling sequences (None when it cannot be judged)
    sequences, samples                           used by the test
    misfit_at_zero_deg, misfit_at_best_deg       mean heading misfit; a real lag lowers it clearly
    per_sequence      {id: {'lag_s' (None under MIN_OWN_SAMPLES), 'samples', 'start_s'}}
    """
    xy = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    heading, t = np.asarray(heading_deg, float), np.asarray(time_s, float)
    known = np.isfinite(xy).all(axis=1) & np.isfinite(heading) & np.isfinite(t)
    xy, heading, t, sequence = xy[known], heading[known], t[known], np.asarray(sequence)[known]
    used, per_sequence = [], {}
    for name, ix in _groups(sequence).items():
        found = _sequence_misfit(xy[ix], heading[ix], t[ix])
        if found is None:
            continue
        used.append(found)
        per_sequence[name] = {'lag_s': round(_best(found[0]), 2) if found[1] >= MIN_OWN_SAMPLES else None,
                              'samples': found[1], 'start_s': float(t[ix].min())}
    samples = sum(n for _m, n in used)
    out = {'status': 'cannot_judge', 'reason': None, 'lag_s': None, 'ci95': None, 'sequences': len(used),
           'samples': samples, 'misfit_at_zero_deg': None, 'misfit_at_best_deg': None, 'per_sequence': per_sequence}
    if not used:
        out['reason'] = 'no sequence has enough turns taken at speed'
        return out
    misfit = np.array([m for m, _n in used])
    total = misfit.sum(axis=0)
    out['misfit_at_zero_deg'] = round(float(total[int(np.argmin(np.abs(LAGS_S)))]) / samples, 1)
    out['misfit_at_best_deg'] = round(float(total.min()) / samples, 1)
    if len(used) < MIN_SEQUENCES or samples < MIN_SAMPLES:
        out['reason'] = (f'too few turns: {samples} samples in {len(used)} sequences '
                         f'(needs {MIN_SAMPLES} in {MIN_SEQUENCES})')
        return out
    if out['misfit_at_best_deg'] > MAX_MISFIT_DEG:
        out['reason'] = f"heading does not follow travel at any lag (misfit {out['misfit_at_best_deg']} degrees)"
        return out
    if int(np.argmin(total)) in (0, len(LAGS_S) - 1):
        out['reason'] = f'best lag is at the end of the range searched ({LAGS_S[0]:g} to {LAGS_S[-1]:g} s)'
        return out
    rng = np.random.default_rng(seed)
    boot = [_best(misfit[rng.integers(0, len(used), len(used))].sum(axis=0)) for _ in range(n_boot)]
    out.update(status='ok', lag_s=round(_best(total), 2),
               ci95=[round(float(v), 2) for v in np.percentile(boot, [2.5, 97.5])])
    return out


def turn_lag_by_contributor(contributor, x, y, heading_deg, sequence, time_s, **kwargs):
    """{contributor: turn_lag(...)}, one entry per contributor name."""
    columns = [np.asarray(c) for c in (x, y, heading_deg, sequence, time_s)]
    return {name: turn_lag(*(c[ix] for c in columns), **kwargs) for name, ix in _groups(contributor).items()}


def shift_positions(x, y, sequence, time_s, lag_s):
    """(x, y) with every pano moved along its own sequence's track to undo a lag. For analysis: moving panos whose
    labels are live duplicates those labels (see position_check.py)."""
    xy, t = np.column_stack([np.asarray(x, float), np.asarray(y, float)]), np.asarray(time_s, float)
    out = xy.copy()
    for ix in _groups(sequence).values():
        times, track = _track(xy[ix], t[ix])
        if len(times) >= 4:
            out[ix] += _at(times, track, t[ix] + lag_s) - _at(times, track, t[ix])
    return out[:, 0], out[:, 1]
