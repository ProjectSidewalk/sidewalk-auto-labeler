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
    x2, y2, moved = gps_lag.shift_positions(x, y, s, t, 3.0)
    assert moved.mean() > .9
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
    for column, at in ((x, 5), (h, 450), (t, 900)):      # one bad value would spoil its whole sequence
        column[at] = np.nan
    r = gps_lag.turn_lag_by_contributor(np.repeat(['a', 'b'], [len(a[0]), len(b[0])]), x, y, h, s, t, n_boot=50)
    assert abs(r['a']['lag_s']) < 0.2 and abs(r['b']['lag_s'] - 3) < 0.2
    assert r['a']['samples'] > gps_lag.turn_lag(*a, n_boot=1)['samples'] - 30
    x2, y2, moved = gps_lag.shift_positions(x, y, s, t, 3.0)
    assert not moved[[5, 900]].any() and np.isfinite(x2).sum() == len(x) - 1


def test_panos_sharing_a_timestamp_get_their_mean_heading():
    """A clock that writes whole seconds at two panos a second. The two headings differ by an amount that
    changes from second to second, so no single one of them, and no mount angle, stands in for the mean."""
    x, y, h, s, t = drive(0.0)
    half = [np.repeat(v, 2) for v in (x, y, h, s, t)]
    off = np.random.default_rng(3).uniform(-50, 50, len(x))
    half[2] = (half[2] + np.ravel(np.column_stack([-off, off]))) % 360
    r = gps_lag.turn_lag(*half, n_boot=50)
    assert r['status'] == 'ok' and abs(r['lag_s']) < 0.1
    assert r['misfit_at_best_deg'] < 5


def test_a_best_lag_at_the_end_of_the_range_is_not_a_reading():
    r = gps_lag.turn_lag(*drive(9.5), n_boot=50)
    assert r['status'] == 'cannot_judge' and 'end of the range' in r['reason']
    assert all(v['lag_s'] is None and 'end of the range' in v['reason'] for v in r['per_sequence'].values())


def test_a_sequence_is_read_alone_only_under_the_pooled_guards():
    x, y, h, s, t = drive(0.0)
    bad = s == 's2'
    h[bad] = np.random.default_rng(1).uniform(0, 360, bad.sum())
    seqs = gps_lag.turn_lag(x, y, h, s, t, n_boot=100)['per_sequence']
    assert all(v['ci95'][0] <= v['lag_s'] <= v['ci95'][1] for k, v in seqs.items() if k != 's2')
    assert seqs.get('s2', {}).get('lag_s') is None
    assert all(17 <= v['turns'] <= 20 for k, v in seqs.items() if k != 's2')     # a corner every 20 s for 380 s
    sparse = (t % 4 == 0) & (t % 1000 < 160)                    # enough turns, too few samples of them
    few = gps_lag.turn_lag(*(v[sparse] for v in drive(0.0)), n_boot=10)['per_sequence'].values()
    assert any(v['turns'] >= gps_lag.MIN_TURNS and v['samples'] < gps_lag.MIN_OWN_SAMPLES for v in few)
    assert all(v['lag_s'] is None and str(gps_lag.MIN_OWN_SAMPLES) in v['reason'] for v in few)
    thin = (t % 5 == 0) & (t % 1000 < 100)                      # enough sequences, too few samples in all
    r = gps_lag.turn_lag(*(v[thin] for v in drive(0.0)), n_boot=10)
    assert r['sequences'] >= gps_lag.MIN_SEQUENCES and r['samples'] < gps_lag.MIN_SAMPLES and r['lag_s'] is None
    # samples are not turns: one 60 s bend is 3 of them, however many panos it has
    t = np.arange(0, 60, 0.5)
    a = np.radians(6 * t)
    one = gps_lag.turn_lag(-80 * np.cos(a), 80 * np.sin(a), np.degrees(a), ['s'] * len(t), t)['per_sequence']['s']
    assert one['samples'] >= gps_lag.MIN_OWN_SAMPLES and one['turns'] == 3 and one['lag_s'] is None


def test_a_gap_in_the_track_or_a_standing_car_is_no_turn_sample():
    x, y, h, s, t = drive(0.0)
    gappy = (t % 1000) % 25 < 18                                 # 8 s without a pano in every 25
    assert gps_lag.turn_lag(*(v[gappy] for v in (x, y, h, s, t)), n_boot=10)['samples'] == 0
    assert gps_lag.turn_lag(x / 100, y / 100, h, s, t, n_boot=10)['samples'] == 0


def test_shift_says_which_panos_it_could_not_move():
    x, y, h, s, t = drive(3.0, n_seq=1)
    s[:2] = 'short'
    x2, y2, moved = gps_lag.shift_positions(x, y, s, t, 3.0)
    assert not moved[:2].any() and not moved[-3:].any() and moved[2:-3].all()    # no track 3 s past the end
    assert (x2[~moved] == x[~moved]).all()
