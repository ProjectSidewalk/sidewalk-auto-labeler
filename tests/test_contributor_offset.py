"""contributor_offset on a made-up town with a planted fault: the verdict must follow the fault. No network."""
import json
import math
from datetime import datetime, timezone

import numpy as np
import pytest

import contributor_offset as co
import geo
import main
import position_check
import send_to_ps

FRAME = geo.LocalFrame(45.0, 5.0)


def town(ahead_m=0.0, delay_s=0.0, bad_drives=None, crossings=14, streets=24, source='mapillary', seed=0):
    """(records, streets, crossing ids): one drive per street, alternately east-west and north-south, both ways."""
    rng = np.random.default_rng(seed)
    records, ways, nodes = [], [], set()

    def ll(along, across, k):
        x, y = (along, across + 400 * k) if k % 2 == 0 else (across + 400 * k - 30000, along)
        return FRAME.to_latlng(x, y)

    for k in range(streets):
        spots = np.cumsum(rng.uniform(40, 130, crossings))
        ends = [-50.0, *spots, spots[-1] + 50]
        ids = [1000 * k + i for i in range(len(ends))]
        geometry = [dict(zip(('lat', 'lon'), ll(a, 0, k))) for a in ends]
        ways.append({'type': 'way', 'id': k, 'tags': {'highway': 'residential'}, 'nodes': ids, 'geometry': geometry})
        nodes |= set(ids[1:-1])
        sign, speed = (1 if k % 4 < 2 else -1), rng.uniform(3, 10)
        track = np.arange(0, spots[-1], 9.0)[::sign]
        off = ahead_m + delay_s * speed if bad_drives is None or k in bad_drives else 0.0
        for i, a in enumerate(track):
            detections = []
            for spot in spots:
                for side in (-4.0, 4.0):
                    forward, lateral = sign * (spot - a), side + 1.7
                    r = math.hypot(forward, lateral)
                    if 3.5 < r < 15 and rng.random() < 0.7:
                        turn = math.degrees(math.atan2(lateral, forward)) + rng.normal(0, 1.5)
                        detections.append({'x_normalized': (turn / 360 + 0.5) % 1, 'confidence': 0.9,
                                           'y_normalized': 0.5 + math.degrees(math.atan(2.5 / r)) / 180})
            t = 1.7e9 + 10000 * k + i * 9.0 / speed
            meta = {'captured_at': t * 1000} if source == 'mapillary' else {
                'datetime': datetime.fromtimestamp(t, timezone.utc).isoformat()}
            lat, lng = ll(a + sign * off, -1.7 * sign if k % 2 == 0 else 1.7 * sign, k)
            records.append({'detections': detections, 'pano': {
                'panorama_id': f'p{k}_{i}', 'source': source, 'lat': lat, 'lng': lng, 'sequence_id': f's{k}', 'copyright': 'someone',
                'camera_heading': ((90 if k % 2 == 0 else 0) + (0 if sign > 0 else 180)) % 360,
                'camera_make': 'x', 'camera_model': 'y', 'source_metadata': meta}})
    return records, {'elements': ways}, nodes


def judged(**kw):
    (row,) = co.check_records(*town(**kw))['contributors']
    return row


@pytest.mark.parametrize('source', ['mapillary', 'panoramax'])
def test_a_good_contributor_is_fine(source):
    row = judged(source=source)
    assert row['verdict'] == 'none_found' and abs(row['submitted']['offset_m']) <= 1


@pytest.mark.parametrize('fault,sign', [({'ahead_m': 8}, 1), ({'ahead_m': -8}, -1), ({'delay_s': 1.4}, 1)])
def test_a_planted_offset_is_held_with_its_sign(fault, sign):
    row = judged(**fault)
    assert row['verdict'] == 'look' and row['submitted']['offset_m'] * sign > 5
    assert ('ahead' if sign > 0 else 'behind') in row['reason']


def test_no_answer_is_never_fine():
    assert 'end of the range' in judged(ahead_m=29)['reason']
    few = judged(crossings=2, streets=8)
    assert few['verdict'] == 'cannot_check' and 'too few' in few['reason']


def test_a_bad_minority_of_drives_is_not_fine():
    assert judged(ahead_m=8, bad_drives=range(5))['verdict'] == 'cannot_check'


def test_crossings_that_match_nothing_are_not_an_answer():
    records, _, _ = town()
    other = town(seed=9)[1:]      # the same streets with crossings somewhere else
    (row,) = co.check_records(records, *other)['contributors']
    assert row['verdict'] == 'cannot_check'


def reading(offset, ci, reason=None):
    return {'offset_m': offset, 'ci': ci, 'reason': reason}


def test_judge_edges():
    good = reading(0.0, [-1.0, 1.0])
    assert co.judge(good, None, [])[0] == 'none_found'
    assert co.judge(good, reading(6.0, [3.5, 8.0]), [])[0] == 'look'
    assert co.judge(good, reading(6.0, [2.5, 8.0]), [])[0] == 'cannot_check'
    assert co.judge(reading(5.0, [3.0, 7.0]), None, [])[0] == 'cannot_check'       # touches the limit
    assert co.judge(reading(20.0, [15.0, 27.5]), None, [])[0] == 'cannot_check'    # reaches the search edge
    flips = [reading(5.0, None), reading(-5.0, None)]
    assert co.judge(reading(5.0, [4.0, 6.0]), None, flips)[0] == 'cannot_check'    # a map shift


def test_more_readings_widen_the_interval():
    r = {'draws': np.random.default_rng(0).normal(0, 1, 200000)}
    one, many = co.interval(r, 1), co.interval(r, 40)
    assert one == [-2.0, 2.0] and many[0] < -3 and many[1] > 3


def answer(monkeypatch, payloads):
    """Overpass, faked: each item is a payload or an exception. Returns the requests made and the waits."""
    calls, waits, queue = [], [], list(payloads)

    class Reply:
        def __init__(self, payload): self.payload = payload
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps(self.payload).encode()

    def urlopen(request, timeout):
        calls.append(request)
        got = queue.pop(0)
        if isinstance(got, Exception):
            raise got
        return Reply(got)
    monkeypatch.setattr(co.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(co.fetch_crossings, '__defaults__', (0.003, waits.append))
    return calls, waits


BOX = {'type': 'Polygon', 'coordinates': [[[5, 45], [5.1, 45], [5.1, 45.1], [5, 45.1], [5, 45]]]}


def test_overpass_backs_off_from_30_s_then_gives_up(monkeypatch):
    calls, waits = answer(monkeypatch, [OSError('refused')] * 9)
    with pytest.raises(RuntimeError, match='refused'):
        co.fetch_crossings((5.0, 45.0, 5.1, 45.1))
    assert waits == [30, 60, 120] and len(calls) == 4
    assert all('sidewalk-auto-labeler' in c.get_header('User-agent') for c in calls)
    assert {c.host for c in calls} == {'overpass-api.de'}


def test_a_partial_answer_is_refused_and_a_complete_one_is_cached(tmp_path, monkeypatch):
    whole = {'elements': [{'type': 'node', 'id': 7}]}
    calls, waits = answer(monkeypatch, [{**whole, 'remark': 'runtime error: timed out'}, whole])
    assert co.load_or_fetch_crossings(tmp_path, BOX) == {7} and waits == [30]
    assert co.load_or_fetch_crossings(tmp_path, BOX) == {7} and len(calls) == 2      # from the cache
    for bad in ('{"elem', json.dumps({**whole, 'remark': 'x'})):                     # a bad cache is not used
        (tmp_path / 'osm_crossings.json').write_text(bad)
        answer(monkeypatch, [{'elements': []}])
        assert co.load_or_fetch_crossings(tmp_path, BOX) == set()     # no crossings mapped is a real answer
    assert not list(tmp_path.glob('*.tmp'))


def test_a_run_that_cannot_be_read_says_so_and_fetches_nothing(tmp_path, monkeypatch):
    calls, _ = answer(monkeypatch, [])
    crosswalks = [{**r, 'label_type': 'Crosswalk'} for r in town(streets=2)[0]]
    few = [{**r, 'detections': r['detections'][:1]} for r in town(streets=2)[0][:9]]
    for records, why in ((crosswalks, 'no curb-ramp detections'), (few, 'no contributor has 40')):
        report = co.run(tmp_path, BOX, records, {'elements': []})
        assert why in report['reason'] and 'CANNOT CHECK' in co.lines(report)[0]
    assert calls == []


def test_only_the_curb_ramps_of_a_mixed_run_are_read():
    records, *osm = town()
    for r in records:
        noise = [{'x_normalized': .5, 'y_normalized': .6, 'confidence': .9, 'label_type': 'Crosswalk'}] * 5
        r['label_types'] = ['Crosswalk', 'CurbRamp']
        r['detections'] = [{**d, 'label_type': 'CurbRamp'} for d in r['detections']] + noise
    assert co.check_records(records, *osm)['contributors'][0]['submitted'] == judged()['submitted']


def test_contributors_without_usable_panos_and_odd_values_are_counted_not_lost():
    records, *osm = town(streets=12)
    for r in records[:50]:
        r['pano'].update(copyright='no time', source_metadata=None)
    records[60]['pano']['camera_heading'] = 'north'
    records[61]['pano']['camera_heading'] = float('nan')
    report = co.check_records(records, *osm)
    good, lost = report['contributors']
    assert lost['panos'] == 50 and lost['panos_usable'] == 0 and lost['verdict'] == 'cannot_check'
    assert good['panos_usable'] == good['panos'] - 2 and good['verdict'] != 'look'
    json.dumps(report, allow_nan=False)


def test_the_text_never_clears_and_never_gives_a_value_from_the_search_edge():
    bad = co.lines(co.check_records(*town(ahead_m=8)))
    assert 'LOOK AT' in bad[1] and 'too far ahead' in bad[1] and 'sequence s' in bad[1]
    assert 'Not a clearance' in co.lines(co.check_records(*town()))[1]
    edge = co.lines(co.check_records(*town(ahead_m=29)))
    assert '100% of the curb ramps' in edge[0] and 'end of the range' in edge[1] and ' m (' not in edge[1]
    few_bad = co.lines(co.check_records(*town(ahead_m=8, bad_drives=range(5))))
    assert sum('reads off on its own: +' in line and 'no interval' in line for line in few_bad) >= 3


def test_an_odd_drive_at_the_search_edge_has_no_value():
    report = co.check_records(*town(ahead_m=29, bad_drives=range(5)))
    assert report['contributors'][0]['verdict'] != 'look'
    edge = [o for o in report['contributors'][0]['odd_drives'] if o['offset_m'] is None]
    assert edge and any('no value' in line for line in co.lines(report))


# --------------------------------------------------------------------------- in the pipeline
def run_dir(tmp_path, source='panoramax', cached=True, **kw):
    records, streets, crossings = town(source=source, **kw)
    lngs, lats = [r['pano']['lng'] for r in records], [r['pano']['lat'] for r in records]
    a, b, c, d = min(lngs), min(lats), max(lngs), max(lats)
    write = lambda name, v: (tmp_path / name).write_text(json.dumps(v))  # noqa: E731
    write('manifest.json', {'imagery_source': source})
    write('area.geojson', {'type': 'Polygon', 'coordinates': [[[a, b], [c, b], [c, d], [a, d], [a, b]]]})
    write('osm_streets.json', streets)
    if cached:
        write('osm_crossings.json', {'elements': [{'type': 'node', 'id': i} for i in crossings]})
    (tmp_path / 'results.jsonl').write_text('\n'.join(map(json.dumps, records)) + '\n')
    return tmp_path


def stored(path):
    return json.loads((path / 'position_check.json').read_text())


@pytest.mark.parametrize('source', ['mapillary', 'panoramax'])
def test_the_position_check_reports_it_and_gates_nothing(tmp_path, capsys, source):
    run = run_dir(tmp_path, source, ahead_m=8)
    assert position_check.main([str(run)]) == 0
    assert 'LOOK AT' in capsys.readouterr().out
    text, check = (run / 'position_check.json').read_text(), stored(run)
    assert check['contributor_offset']['contributors'][0]['verdict'] == 'look' and 'someone' not in text
    assert check['rule'] == position_check.RULE and check['flagged_sequences'] == []


def test_the_street_check_is_on_disk_before_the_crossings_are_asked_for(tmp_path, monkeypatch, capsys):
    run, seen = run_dir(tmp_path, cached=False), []

    def outage(*a):
        seen.append(stored(run)['flagged_sequences'])
        raise RuntimeError('Overpass is down')
    monkeypatch.setattr(co, 'fetch_crossings', outage)
    position_check.run_check(run, report=False)
    assert seen == [[]] and 'Overpass is down' in stored(run)['contributor_offset']['error']
    assert 'NOT RUN' in capsys.readouterr().out


def test_an_unchanged_resume_fills_in_a_missing_failed_or_old_report_only(tmp_path, monkeypatch):
    run = run_dir(tmp_path)
    full = position_check.run_check(run)
    path = run / 'position_check.json'
    monkeypatch.setattr(position_check, 'run_check', lambda *a, **k: pytest.fail('street check re-run'))
    for old in (None, {'error': 'x', 'contributors': []}, {**full['contributor_offset'], 'rule': 'v0'}):
        path.write_text(json.dumps({**full, 'contributor_offset': old}))
        main.run_position_check(run, run / 'manifest.json', {})
        assert stored(run) == json.loads(json.dumps(full))
    before = path.stat().st_mtime_ns
    main.run_position_check(run, run / 'manifest.json', {})
    assert path.stat().st_mtime_ns == before      # nothing to add, nothing rewritten


def test_gsv_is_not_covered_and_makes_no_query(tmp_path, monkeypatch):
    calls, _ = answer(monkeypatch, [])
    run = run_dir(tmp_path, cached=False)
    (run / 'manifest.json').write_text(json.dumps({'imagery_source': 'gsv'}))
    assert 'contributor_offset' not in position_check.run_check(run, report=False) and calls == []
    assert position_check.offset_warning(run / 'results.jsonl', 'gsv') == []


def test_the_send_warning_says_what_it_knows_about_this_exact_file(tmp_path):
    run = run_dir(tmp_path, ahead_m=8)
    results, path = run / 'results.jsonl', run / 'position_check.json'
    said = lambda: ' '.join(position_check.offset_warning(results, 'panoramax'))  # noqa: E731
    assert 'NOT CHECKED' in said() and 'missing' in said()
    position_check.run_check(run, report=False)
    assert 'LOOK AT' in said()
    good = stored(run)
    for change, why in (({'contributor_offset': None}, 'no contributor_offset'),
                        ({'contributor_offset': {'error': 'boom', 'contributors': []}}, 'NOT RUN, boom'),
                        ({'contributor_offset': {'rule': 'v0', 'contributors': [{}]}}, 'NOT CHECKED')):
        path.write_text(json.dumps({**good, **change}))
        assert why in said()
    path.write_text(json.dumps(good))
    with open(results, 'a') as f:
        f.write('\n')
    assert 'file changed' in said() and 'LOOK AT' not in said()


def test_a_send_prints_the_warning_and_goes_on(tmp_path, monkeypatch, capsys):
    run = run_dir(tmp_path, ahead_m=8)
    position_check.run_check(run, report=False)
    capsys.readouterr()
    sent = []
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk', lambda *a, **k: sent.append(1) or pytest.fail('POST'))
    send_to_ps.process_jsonl_file(str(run / 'results.jsonl'), 'https://example.org/ai/submitLabelsOnPano',
                                  dry_run=True, limit=1)
    assert 'LOOK AT' in capsys.readouterr().out and not sent


@pytest.mark.parametrize('change,why', [
    ({}, None), ({'crossings': co.MIN_CROSSINGS - 1}, 'too few crossings'), ({'detections': 39}, 'too few detections'),
    ({'units': 4}, 'too few separate'), ({'peak_over_shifted': 1.0}, 'shifted at random'),
    ({'offset_m': -28.0}, 'end of the range'), ({'height_m': float(co.HEIGHTS_M[0])}, 'end of the range')])
def test_readable_gives_a_reason_for_every_non_answer(change, why):
    r = {'detections': 500, 'crossings': 50, 'units': 9, 'peak_over_shifted': 1.5, 'offset_m': 0.0, 'height_m': 2.6}
    reason = co.readable({**r, **change})
    assert (reason is None) if why is None else why in reason
