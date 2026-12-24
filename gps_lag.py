"""Does a contributor's position trail (or lead) the camera? A check that needs no truth and no detections.

At a corner, the heading reconstructed from the IMAGES turns with the car. If the position fixes are late,
the travel direction they trace turns late too. The lag is the time shift at which the two agree best.

    pos(t) is where the car was at t - lag        lag > 0: the fix trails the camera; lag < 0: it leads
    corrected position of a pano taken at t = track(t + lag)   (`shift_positions`)

Found on Honolulu (one contributor, 2.3 to 3.7 s behind) and Laurens (about 1.4 s ahead when fitted to ramp
positions; this test reads 1.18, so the interval below is resampling spread, not accuracy). `position_check.py`
cannot see it: that check measures distance across the street, and a lag moves a pano along it.

Limits:
- The heading must come from the images (Mapillary's computed compass). A camera's own compass is often the GPS
  course: on Laurens it turns the lead into a 0.95 s trail.
- Run it on the raw GPS fix. On Mapillary's corrected (SfM) position it is nearly blind: heading and position come
  from one reconstruction, so they agree even when the whole track is displaced along the street.
- It needs turns taken at speed, with panos at most MAX_GAP_S apart around them.
- It is one number per contributor, and an average when their sequences differ. `per_sequence` has each
  sequence's own lag where its turns alone pass the same guards; compare those before trusting the pooled one
  (`position_check.gps_timing` does).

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
MIN_SEQUENCES = 5        # and only then has an interval, which resamples sequences...
MIN_TURNS = 5            # ...as a sequence's own interval resamples its separate turns
MAX_MISFIT_DEG = 20.0    # a worse best fit means heading and travel do not follow each other


def _track(xy, t):
    """Unique times, the mean position at each, and the index of each pano's time."""
    times, inverse = np.unique(t, return_inverse=True)
    n = np.bincount(inverse)
    return times, np.column_stack([np.bincount(inverse, xy[:, c]) / n for c in (0, 1)]), inverse


def _at(times, track, when):
    return np.column_stack([np.interp(when, times, track[:, c]) for c in (0, 1)])


def _groups(names):
    unique, inverse = np.unique(np.asarray(names).astype(str), return_inverse=True)
    return {str(n): np.flatnonzero(inverse == i) for i, n in enumerate(unique)}


def _sequence_misfit(xy, heading, t):
    """(misfit in degrees summed over each turn, one row per turn and one column per LAGS_S; number of turn
    samples) of one sequence, or None. Samples within two heading windows (16 s) of a turn's first sample count
    as that turn, so a winding road is many turns and one corner is not many."""
    times, track, inverse = _track(xy, t)
    if len(times) < 15:
        return None
    # panos sharing a timestamp (whole-second clocks: 45% of one run's panos) get their mean heading, as
    # _track gives them their mean position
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
    when, starts = times[use][moving], [0]
    for i in range(1, len(when)):
        if when[i] - when[starts[-1]] > 4 * TURN_HALF_S:
            starts.append(i)
    return np.add.reduceat(np.minimum(off, MISFIT_CAP_DEG), starts, axis=1).T, int(moving.sum())


def _best(misfit):
    """The lag of least misfit, refined between grid points."""
    i = int(np.argmin(misfit))
    if 0 < i < len(LAGS_S) - 1:
        a, b, c = misfit[i - 1:i + 2]
        if a - 2 * b + c > 0:
            return float(LAGS_S[i] + (LAGS_S[1] - LAGS_S[0]) * 0.5 * (a - c) / (a - 2 * b + c))
    return float(LAGS_S[i])


def _reading(misfit, samples, min_samples, min_rows, rows_are, n_boot, seed):
    """The lag of a misfit table, with its interval from resampling the rows: sequences for a contributor,
    turns for one sequence. Both go through the same guards. `reason` is None only when there is a reading."""
    total = misfit.sum(axis=0)
    out = {'lag_s': None, 'ci95': None, 'reason': None,
           'misfit_at_zero_deg': round(float(total[int(np.argmin(np.abs(LAGS_S)))]) / samples, 1),
           'misfit_at_best_deg': round(float(total.min()) / samples, 1)}
    if len(misfit) < min_rows or samples < min_samples:
        out['reason'] = (f'too few turns: {samples} samples in {len(misfit)} {rows_are} '
                         f'(needs {min_samples} samples and {min_rows} {rows_are})')
    elif out['misfit_at_best_deg'] > MAX_MISFIT_DEG:
        out['reason'] = f"heading does not follow travel at any lag (misfit {out['misfit_at_best_deg']} degrees)"
    elif int(np.argmin(total)) in (0, len(LAGS_S) - 1):
        out['reason'] = f'best lag is at the end of the range searched ({LAGS_S[0]:g} to {LAGS_S[-1]:g} s)'
    else:
        draws = np.random.default_rng(seed).multinomial(len(misfit), np.full(len(misfit), 1 / len(misfit)), n_boot)
        boot = [_best(m) for m in draws @ misfit]
        out.update(lag_s=round(_best(total), 2),
                   ci95=[round(float(v), 2) for v in np.percentile(boot, [2.5, 97.5])])
    return out


def turn_lag(x, y, heading_deg, sequence, time_s, n_boot=1000, seed=0):
    """The lag of one contributor's positions.

    x, y: metres east and north, any position field. heading_deg: camera heading from the images. sequence: ids
    (compared as text, so leave out panos that have none). time_s: capture time in seconds. Returns a dict of plain Python values:

    status            'ok', or 'cannot_judge' with `reason`
    lag_s, ci95       best lag and its 95% interval, resampling sequences (None when it cannot be judged)
    sequences, samples                           used by the test
    misfit_at_zero_deg, misfit_at_best_deg       mean heading misfit; a real lag lowers it clearly
    per_sequence      {id: {'lag_s', 'ci95' (resampling its turns), 'reason', 'misfit_at_zero_deg',
                      'misfit_at_best_deg', 'rough_lag_s', 'samples', 'turns', 'start_s'}}: lag_s is None, with the
                      reason, where the sequence alone does not pass the guards. An interval can still be wide:
                      read it. rough_lag_s is always there and unguarded: which way a sequence leans, no more.
    """
    xy = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    heading, t = np.asarray(heading_deg, float), np.asarray(time_s, float)
    known = np.isfinite(xy).all(axis=1) & np.isfinite(heading) & np.isfinite(t)
    xy, heading, t, sequence = xy[known], heading[known], t[known], np.asarray(sequence)[known]
    used, per_sequence, samples = [], {}, 0
    for name, ix in _groups(sequence).items():
        found = _sequence_misfit(xy[ix], heading[ix], t[ix])
        if found is None:
            continue
        by_turn, n = found
        used.append(by_turn.sum(axis=0))
        samples += n
        per_sequence[name] = {**_reading(by_turn, n, MIN_OWN_SAMPLES, MIN_TURNS, 'turns', n_boot, seed),
                              'rough_lag_s': round(_best(by_turn.sum(axis=0)), 2), 'samples': n, 'turns': len(by_turn), 'start_s': float(t[ix].min())}
    if used:
        out = _reading(np.array(used), samples, MIN_SAMPLES, MIN_SEQUENCES, 'sequences', n_boot, seed)
    else:
        out = {'lag_s': None, 'ci95': None, 'reason': 'no sequence has enough turns taken at speed',
               'misfit_at_zero_deg': None, 'misfit_at_best_deg': None}
    return {'status': 'cannot_judge' if out['reason'] else 'ok', **out, 'sequences': len(used), 'samples': samples,
            'per_sequence': per_sequence}


def turn_lag_by_contributor(contributor, x, y, heading_deg, sequence, time_s, **kwargs):
    """{contributor: turn_lag(...)}, one entry per contributor name."""
    columns = [np.asarray(c) for c in (x, y, heading_deg, sequence, time_s)]
    return {name: turn_lag(*(c[ix] for c in columns), **kwargs) for name, ix in _groups(contributor).items()}


def shift_positions(x, y, sequence, time_s, lag_s):
    """(x, y, moved): every pano moved along its own sequence's track to undo a lag. `moved` is False, and the
    position unchanged, where that is not possible: the corrected time is off the end of the track, or a value
    is not finite. Leave those out of any statistic on the shift.

    For analysis: moving panos whose labels are live duplicates those labels (see position_check.py)."""
    xy, t = np.column_stack([np.asarray(x, float), np.asarray(y, float)]), np.asarray(time_s, float)
    out, moved = xy.copy(), np.zeros(len(t), bool)
    known = np.isfinite(xy).all(axis=1) & np.isfinite(t)
    for ix in _groups(sequence).values():
        ix = ix[known[ix]]
        times, track, _ = _track(xy[ix], t[ix])
        if not len(times):
            continue
        ix = ix[(t[ix] + lag_s >= times[0]) & (t[ix] + lag_s <= times[-1])]
        out[ix] += _at(times, track, t[ix] + lag_s) - _at(times, track, t[ix])
        moved[ix] = True
    return out[:, 0], out[:, 1], moved
