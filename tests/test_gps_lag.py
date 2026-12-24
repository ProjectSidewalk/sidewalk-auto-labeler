"""gps_lag: a late or early position fix is found from turns alone, and too little evidence is said so."""
import pytest

np = pytest.importorskip('numpy')
import gps_lag  # noqa: E402


def drive(lag_s, n_seq=6, seed=0, turns=True, mount=40.0):
    """Cars on a grid at 8 m/s, a pano every second; the recorded fix is where the car was lag_s earlier."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ('x', 'y', 'heading', 'sequence', 't')}
    for s in range(n_seq):
        fine = np.arange(-20, 420, 0.1)
        course = np.zeros(len(fine))
        if turns:
            legs = 90.0 * np.cumsum(rng.choice([-1, 1], 40))
            course = np.interp(fine, np.ravel([[20 * i, 20 * i + 16] for i in range(-1, 39)]), np.repeat(legs, 2))
        a = np.radians(course)
        xy = np.cumsum(0.8 * np.column_stack([np.sin(a), np.cos(a)]), axis=0)
        t = np.arange(0, 400, 1.0)
        out['x'].append(np.interp(t - lag_s, fine, xy[:, 0]) + rng.normal(0, 0.3, len(t)))
        out['y'].append(np.interp(t - lag_s, fine, xy[:, 1]) + rng.normal(0, 0.3, len(t)))
        out['heading'].append((np.interp(t, fine, course) + mount + rng.normal(0, 2, len(t))) % 360)
        out['sequence'].append([f's{s}'] * len(t))
        out['t'].append(t + 1e9 + 1000 * s)
    return [np.concatenate(out[k]) for k in ('x', 'y', 'heading', 'sequence', 't')]


@pytest.mark.parametrize('lag', [-1.2, 0.0, 3.7])
def test_lag_is_recovered_with_its_sign(lag):
    r = gps_lag.turn_lag(*drive(lag), n_boot=200)
    assert r['status'] == 'ok' and r['sequences'] == 6
    assert abs(r['lag_s'] - lag) < 0.2
    assert r['ci95'][0] - 0.1 <= lag <= r['ci95'][1] + 0.1
    assert all(abs(v['lag_s'] - lag) < 0.4 for v in r['per_sequence'].values())
    if lag:
        assert r['misfit_at_best_deg'] < r['misfit_at_zero_deg'] / 2


def test_shift_undoes_the_lag():
    x, y, h, s, t = drive(3.0)
    x2, y2 = gps_lag.shift_positions(x, y, s, t, 3.0)
    assert abs(gps_lag.turn_lag(x2, y2, h, s, t, n_boot=50)['lag_s']) < 0.2


def test_too_little_evidence_is_not_a_zero():
    straight = gps_lag.turn_lag(*drive(3.0, turns=False))
    assert (straight['status'], straight['lag_s'], straight['sequences']) == ('cannot_judge', None, 0)
    few = gps_lag.turn_lag(*drive(3.0, n_seq=2))
    assert few['status'] == 'cannot_judge' and 'too few' in few['reason'] and few['ci95'] is None
    x, y, h, s, t = drive(0.0)
    random = gps_lag.turn_lag(x, y, np.random.default_rng(1).uniform(0, 360, len(h)), s, t)
    assert random['status'] == 'cannot_judge'


def test_contributors_are_separate_and_missing_values_are_dropped():
    a, b = drive(0.0, seed=1), drive(3.0, seed=2)
    x, y, h, s, t = (np.concatenate(v) for v in zip(a, b))
    h[5] = np.nan
    r = gps_lag.turn_lag_by_contributor(np.repeat(['a', 'b'], [len(a[0]), len(b[0])]), x, y, h, s, t, n_boot=50)
    assert abs(r['a']['lag_s']) < 0.2 and abs(r['b']['lag_s'] - 3) < 0.2


def test_panos_sharing_a_timestamp_do_not_invent_a_lag():
    """A clock that writes whole seconds at two panos a second: position and heading are both averaged."""
    x, y, h, s, t = drive(0.0)
    half = [np.repeat(v, 2) for v in (x, y, h, s, t)]            # two panos per timestamp
    half[2] = (half[2] + np.tile([-25.0, 25.0], len(x))) % 360   # whose headings differ, in file order
    r = gps_lag.turn_lag(*half, n_boot=50)
    assert r['status'] == 'ok' and abs(r['lag_s']) < 0.2
