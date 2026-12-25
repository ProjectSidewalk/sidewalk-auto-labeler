"""contributor_offset on a made-up town with a planted fault: the verdict must follow the fault. No network."""
import http.client
import io
import json
import math
import urllib.error
import urllib.parse

import numpy as np
import pytest

import contributor_offset as co
import geo
import main
import position_check
import send_to_ps

FRAME = geo.LocalFrame(45.0, 5.0)
RELEASED = ('CurbRamp', .55)


def town(ahead_m=0.0, crossings=14, streets=24, faulty=range(99), source='mapillary', who=lambda k: 'someone'):
    """(records, streets, crossing ids): one drive per street, alternately east-west and north-south, both ways."""
    rng, records, ways, nodes = np.random.default_rng(0), [], [], set()
    for k in range(streets):
        ll = lambda a, b: FRAME.to_latlng(*((a, b + 400 * k) if k % 2 == 0 else (b + 400 * k - 30000, a)))  # noqa: B023, E731
        spots, sign = np.cumsum(rng.uniform(40, 130, crossings)), 1 if k % 4 < 2 else -1
        ends = [-50.0, *spots, spots[-1] + 50]
        ids = [1000 * k + i for i in range(len(ends))]
        ways.append({'type': 'way', 'nodes': ids, 'geometry': [dict(zip(('lat', 'lon'), ll(a, 0))) for a in ends]})
        nodes |= set(ids[1:-1])
        for i, a in enumerate(np.arange(0, spots[-1], 9.0)[::sign]):
            detections = []
            for forward, lateral in ((sign * (s - a), side + 1.7) for s in spots for side in (-4.0, 4.0)):
                r = math.hypot(forward, lateral)
                if 3.5 < r < 15 and rng.random() < 0.7:
                    turn = math.degrees(math.atan2(lateral, forward)) + rng.normal(0, 1.5)
                    detections.append({'x_normalized': (turn / 360 + 0.5) % 1, 'confidence': 0.6,
                                       'y_normalized': 0.5 + math.degrees(math.atan(2.5 / r)) / 180})
            t = int(1.7e12 + 1e7 * k + 1500 * i)
            lat, lng = ll(a + sign * ahead_m * (k in faulty), 1.7 * sign * (-1 if k % 2 == 0 else 1))
            records.append({'detections': detections, 'pano': {
                'panorama_id': f'p{k}_{i}', 'source': source, 'lat': lat, 'lng': lng, 'sequence_id': f's{k}', 'copyright': who(k),
                'camera_heading': (90 * (k % 2 == 0) + 180 * (sign < 0)) % 360,
                'source_metadata': {'captured_at': t, 'datetime': np.datetime64(t, 'ms').item().isoformat()}}})
    return records, {'elements': ways}, nodes


def fitted(records, streets, ids):
    return co.load_tracks(records, FRAME, RELEASED)['someone'], co.crossing_nodes(streets, ids, FRAME)


@pytest.fixture
def report(tmp_path):
    def make(records, streets, ids):
        (tmp_path / 'osm_crossings.json').write_text(json.dumps(sorted(ids)))
        return co.run(tmp_path, None, records, streets)
    return make


@pytest.mark.parametrize('kw,verdict,why', [
    ({}, 'none_found', ''), ({'source': 'panoramax', 'ahead_m': 8}, 'look', 'ahead'), ({'ahead_m': -8}, 'look', 'behind'),
    ({'streets': 4}, 'none_found', ''),                                   # few drives: read in 200 m blocks
    ({'ahead_m': 29}, 'cannot_check', 'end of the range'), ({'crossings': 2, 'streets': 8}, 'cannot_check', 'too few')])
def test_the_verdict_follows_the_fault(report, kw, verdict, why):
    row, = report(*town(**kw))['contributors']
    assert row['verdict'] == verdict and why in (row['reason'] or '')
    if verdict == 'cannot_check':
        assert row['offset_m'] is None and row['ci'] is None              # never a value from the edge of the search
    else:
        assert abs(row['offset_m'] - kw.get('ahead_m', 0)) <= 1 and row['ci'][0] <= row['offset_m'] <= row['ci'][1]


def test_contributors_are_read_apart_and_never_named(report):
    got = report(*town(ahead_m=8, faulty=range(12), who=lambda k: 'early' if k < 12 else 'on time'))
    assert sorted(r['verdict'] for r in got['contributors']) == ['look', 'none_found']
    assert got['readings'] == 2 and 'early' not in json.dumps(got)


def test_the_interval_decides_widens_with_the_readings_and_needs_places_that_vote(monkeypatch):
    d, nodes = fitted(*town(ahead_m=3.5, faulty=range(0, 24, 2)))         # half the drives
    one, many = co.fit(d, nodes, 1), co.fit(d, nodes, 200)['ci']
    low, high = one['ci']
    assert many[1] - many[0] > high - low > 0
    for limit, verdict in ((high, 'none_found'), (high - .1, 'cannot_check'), ((low + one['offset_m']) / 2, 'cannot_check')):
        monkeypatch.setattr(co, 'LIMIT_M', limit)
        assert co.fit(d, nodes, 1)['verdict'] == verdict
    monkeypatch.setattr(co, 'MIN_CROSSINGS', one['crossings'] + 1)
    assert 'too few crossings' in co.fit(d, nodes, 1)['reason']
    monkeypatch.setattr(co, 'MIN_CROSSINGS', 3)                           # 24 drives, crossings mapped at one place
    assert 'too few separate' in co.fit(d, nodes[:3], 1)['reason']


def test_crossings_that_match_nothing_are_no_answer(report):
    records, streets, ids = town()
    reasons = set()
    for seed in range(6):                                                 # each crossing somewhere else on its street
        rng = np.random.default_rng(seed)
        moved = [{**w, 'geometry': g[:1] + [{k: a[k] + (b[k] - a[k]) * x for k in a} for a, b, x in zip(g, g[1:], rng.uniform(.3, .7, 99))]}
                 for w in streets['elements'] for g in [w['geometry']]]
        row, = report(records, {'elements': moved}, ids)['contributors']
        assert row['verdict'] == 'cannot_check'
        reasons.add(row['reason'])
    assert 'no better than with the crossings moved at random' in reasons


def test_what_is_read_from_a_pano():
    """Confidence, dip, turns, the bearing's sign, travel from the raw fix, position as submitted, own street only."""
    def pano(i, y=.6, c=.55):
        e, n = 8 * min(i, 15), 8 * max(i - 15, 0)                         # east, then north
        (lat, lng), raw = FRAME.to_latlng(e, n + 50 + 5 * i), FRAME.to_latlng(e, n)
        return {'detections': [{'x_normalized': .75, 'y_normalized': y, 'confidence': c}], 'pano': {
            'source': 'mapillary', 'lat': lat, 'lng': lng, 'sequence_id': 's', 'camera_heading': 90, 'source_metadata': {
                'captured_at': 1e12 + 1000 * i, 'creator': {'username': 'someone'}, 'geometry': {'coordinates': raw[::-1]}}}}
    odd = {8: {'c': .54}, 9: {'y': .5 + 8 / 180}, 10: {'y': .5 + 50 / 180}}      # not firm, too far, the vehicle
    d = co.load_tracks([pano(i, **odd.get(i, {})) for i in range(31)], FRAME, RELEASED)['someone']
    east = d['xy'][:, 0] < 119
    assert d['xy'][east] == pytest.approx(np.array([[8 * i, 50 + 5 * i] for i in (3, 4, 5, 6, 7, 11)]), abs=.01)
    cot = 1 / math.tan(math.radians(18))
    assert (*d['u'][0], d['ahead'][0], d['right'][0]) == pytest.approx((1, 0, 0, cot), abs=1e-6)       # seen to the right
    assert (*d['u'][-1], d['ahead'][-1], d['right'][-1]) == pytest.approx((0, 1, -cot, 0), abs=1e-6)   # seen behind
    one = {'xy': np.zeros((1, 2)), 'u': np.array([[1., 0]])}
    assert co.pairs(one, np.array([[10., 0, 1, 0], [10, 0, 0, 1], [10, 0, -1, 0]]))[1].tolist() == [0, 2]


def test_another_curb_ramp_detector_is_read_at_its_own_cutoff(report, monkeypatch):
    spec = co.registry.SPECS['CurbRamp']._replace(operational_confidence=.35, benchmark_confidence=None)
    monkeypatch.setitem(co.registry.SPECS, 'CurbRampDINOv3', spec)        # registered or not, whatever main holds
    records, *osm = town(ahead_m=8)
    plain = report(records, *osm)
    for r in records:
        r['label_types'] = ['Crosswalk', 'CurbRampDINOv3']
        r['detections'] = [{**d, 'label_type': 'CurbRampDINOv3', 'confidence': .35} for d in r['detections']] + [
            {'x_normalized': .5, 'y_normalized': .6, 'label_type': 'Crosswalk', 'confidence': .9}] * 4
    got = report(records, *osm)
    assert got['contributors'] == plain['contributors'] and (got['confidence'], plain['confidence']) == (.35, .55)
    assert 'CurbRampDINOv3 at 0.35, much less tested' in position_check.offset_lines(got)[0]
    assert 'less tested' not in position_check.offset_lines(plain)[0]


def fake_overpass(monkeypatch, *replies):
    """Payloads or exceptions, in order. Returns the requests made and the waits."""
    calls, waits, replies = [], [], list(replies)

    def urlopen(request, timeout):
        calls.append(request)
        if isinstance(replies[0], Exception):
            raise replies.pop(0)
        return io.BytesIO(json.dumps(replies.pop(0)).encode())
    monkeypatch.setattr(co.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(co.fetch_crossings, '__defaults__', (co.fetch_crossings.__defaults__[0], waits.append))
    return calls, waits


def test_a_run_that_cannot_be_read_says_so_and_fetches_nothing(tmp_path, monkeypatch):
    calls, _ = fake_overpass(monkeypatch)
    other = co.run(tmp_path, None, [{**r, 'label_type': 'SomethingNew'} for r in town(streets=1)[0]], {'elements': []})
    assert 'CANNOT CHECK, no curb-ramp detector this version can read (the run has SomethingNew)' in position_check.offset_lines(other)[0]
    few = co.run(tmp_path, None, town(streets=1, crossings=1)[0], {'elements': []})
    assert 'too few curb ramps' in few['contributors'][0]['reason'] and calls == []


AREA = {'type': 'Polygon', 'coordinates': [[[5, 45], [5.25, 45], [5.25, 45.25], [5, 45]]]}
ANSWER = {'elements': [{'type': 'node', 'id': 7}, {'type': 'way', 'id': 9}]}


def test_the_query_and_the_join(tmp_path, monkeypatch):
    """The exact text: a wrong query answers "no crossings", which looks like a real answer."""
    calls, _ = fake_overpass(monkeypatch, ANSWER)
    assert co.load_or_fetch_crossings(tmp_path, AREA) == {7} == co.load_or_fetch_crossings(tmp_path, AREA)     # then cached
    request, = calls
    assert request.full_url == 'https://overpass-api.de/api/interpreter'
    assert request.get_header('User-agent').startswith('sidewalk-auto-labeler')
    assert urllib.parse.parse_qs(request.data.decode())['data'] == [
        '[out:json][timeout:60];node["highway"="crossing"](44.997,4.997,45.253,5.253);out ids;']
    way = {'nodes': [6, 7, 9], 'geometry': [dict(zip(('lat', 'lon'), FRAME.to_latlng(0, y))) for y in (0, 30, 60)]}
    assert co.crossing_nodes({'elements': [way, {'nodes': [7]}]}, {7}, FRAME) == pytest.approx(np.array([[0, 30, 0, 1]]), abs=1e-3)


def test_overpass_failures(tmp_path, monkeypatch):
    cache = tmp_path / 'osm_crossings.json'
    cache.write_text('[7, ')                                              # cut off: fetched again
    _, waits = fake_overpass(monkeypatch, {'elements': [], 'remark': 'timed out'}, http.client.IncompleteRead(b''), ANSWER)
    assert co.load_or_fetch_crossings(tmp_path, AREA) == {7} and waits == [30, 60]
    for error, tries in ((OSError('refused'), 3), (urllib.error.HTTPError('u', 400, 'Bad Request', {}, None), 1)):
        calls, _ = fake_overpass(monkeypatch, *[error] * 3)
        with pytest.raises(OSError):
            co.fetch_crossings((5, 45, 5.1, 45.1))
        assert len(calls) == tries
    cache.unlink()
    fake_overpass(monkeypatch, {'elements': []})
    assert co.load_or_fetch_crossings(tmp_path, AREA) == set() and not list(tmp_path.iterdir())      # empty: not kept


@pytest.fixture
def run_dir(tmp_path):
    records, streets, ids = town(ahead_m=8, source='panoramax')
    box = [[min(v), max(v)] for v in ([r['pano'][k] for r in records] for k in ('lng', 'lat'))]
    for name, v in (('manifest.json', {'imagery_source': 'panoramax'}), ('osm_streets.json', streets), ('osm_crossings.json', sorted(ids)),
                    ('area.geojson', {'type': 'Polygon', 'coordinates': [[[x, y] for x in box[0] for y in box[1]]]})):
        (tmp_path / name).write_text(json.dumps(v))
    (tmp_path / 'results.jsonl').write_text('\n'.join(map(json.dumps, records)) + '\n')
    return tmp_path


def test_reported_after_the_street_check_and_again_at_the_send_and_gates_nothing(run_dir, capsys, monkeypatch):
    stored = lambda: json.loads((run_dir / 'position_check.json').read_text())  # noqa: E731
    seen, real = [], co.run
    monkeypatch.setattr(co, 'run', lambda *a: seen.append(stored()) or real(*a))
    assert position_check.main([str(run_dir)]) == 0 and 'LOOK AT' in capsys.readouterr().out
    assert seen[0]['flagged_sequences'] == [] and 'contributor_offset' not in seen[0]       # already on disk
    send_to_ps.process_jsonl_file(str(run_dir / 'results.jsonl'), 'https://example.org/x', dry_run=True, limit=1)
    assert 'LOOK AT' in capsys.readouterr().out


def test_a_failure_costs_only_the_report_and_the_next_pass_fills_it_in(run_dir, monkeypatch, capsys):
    full, path = position_check.run_check(run_dir), run_dir / 'position_check.json'
    monkeypatch.setattr(position_check, 'run_check', lambda *a, **k: pytest.fail('street check re-run'))
    resume = lambda: main.run_position_check(run_dir, run_dir / 'manifest.json', {})  # noqa: E731
    for old in ({'error': 'x'}, {**full['contributor_offset'], 'rule': 'v0'}):
        path.write_text(json.dumps({**full, 'contributor_offset': old}))
        with monkeypatch.context() as m:
            m.setattr(co, 'run', lambda *a: 1 / 0)
            m.setattr(position_check, 'write_check', lambda *a: (_ for _ in ()).throw(OSError('disk full')))
            assert resume()['flagged_sequences'] == []
        out = capsys.readouterr().out
        assert 'NOT RUN, ZeroDivisionError' in out and 'disk full' in out
        resume()
        assert json.loads(path.read_text()) == json.loads(json.dumps(full))
    monkeypatch.setitem(__import__('sys').modules, 'contributor_offset', None)              # importing it raises
    for check in (full, {'imagery_source': 'gsv'}):                                         # nothing to add: not imported
        assert position_check.add_contributor_offset(run_dir, 'x', dict(check)) == check


def test_the_send_says_what_it_knows_about_this_exact_file(run_dir):
    results = run_dir / 'results.jsonl'
    digest = position_check.file_sha256(results)
    said = lambda d=digest: ' '.join(position_check.offset_warning(results, 'panoramax', d))  # noqa: E731
    assert 'NOT CHECKED' in said() and 'missing' in said()
    good = position_check.run_check(run_dir, report=False)
    assert 'LOOK AT' in said() and position_check.offset_warning(results, 'gsv', digest) == []
    assert 'file changed' in said('0' * 64) and 'LOOK AT' not in said('0' * 64)
    for change, why in (({'rule': 'v0'}, 'current rule'), ({'contributors': [{}]}, 'KeyError')):
        report = {**good['contributor_offset'], **change}
        (run_dir / 'position_check.json').write_text(json.dumps({**good, 'contributor_offset': report}))
        assert 'NOT CHECKED' in said() and why in said() and 'LOOK AT' not in said()
