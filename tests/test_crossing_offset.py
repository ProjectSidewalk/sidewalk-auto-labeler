"""crossing_offset on a made-up town with a planted fault: the verdict must follow the fault. No network."""
import json
import math
from datetime import datetime, timezone

import numpy as np
import pytest

import crossing_offset as co
import geo

FRAME = geo.LocalFrame(45.0, 5.0)


def town(ahead_m=0.0, delay_s=0.0, bad_drives=None, crossings=14, streets=24, source='mapillary', seed=0):
    """(records, Overpass payload): one drive per street, alternately east-west and north-south, both ways."""
    rng = np.random.default_rng(seed)
    records, ways, nodes = [], [], []

    def ll(along, across, k):
        x, y = (along, across + 400 * k) if k % 2 == 0 else (across + 400 * k - 30000, along)
        return FRAME.to_latlng(x, y)

    for k in range(streets):
        spots = np.cumsum(rng.uniform(40, 130, crossings))
        ends = [-50.0, *spots, spots[-1] + 50]
        ids = [1000 * k + i for i in range(len(ends))]
        geometry = [dict(zip(('lat', 'lon'), ll(a, 0, k))) for a in ends]
        ways.append({'type': 'way', 'id': k, 'tags': {'highway': 'residential'}, 'nodes': ids, 'geometry': geometry})
        nodes += [{'type': 'node', 'id': i, 'lat': g['lat'], 'lon': g['lon'], 'tags': {'highway': 'crossing'}}
                  for i, g in list(zip(ids, geometry))[1:-1]]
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
                'source': source, 'lat': lat, 'lng': lng, 'sequence_id': f's{k}', 'copyright': 'someone',
                'camera_heading': ((90 if k % 2 == 0 else 0) + (0 if sign > 0 else 180)) % 360,
                'camera_make': 'x', 'camera_model': 'y', 'source_metadata': meta}})
    return records, {'elements': ways + nodes}


def judged(**kw):
    (row,) = co.check_records(*town(**kw))['contributors']
    return row


@pytest.mark.parametrize('source', ['mapillary', 'panoramax'])
def test_a_good_contributor_is_fine(source):
    row = judged(source=source)
    assert row['verdict'] == 'fine' and abs(row['submitted']['offset_m']) <= 1


@pytest.mark.parametrize('fault,sign', [({'ahead_m': 8}, 1), ({'ahead_m': -8}, -1), ({'delay_s': 1.4}, 1)])
def test_a_planted_offset_is_held_with_its_sign(fault, sign):
    row = judged(**fault)
    assert row['verdict'] == 'hold' and row['submitted']['offset_m'] * sign > 5
    assert ('ahead' if sign > 0 else 'behind') in row['reason']


def test_no_answer_is_never_fine():
    assert 'end of the range' in judged(ahead_m=29)['reason']
    few = judged(crossings=2, streets=8)
    assert few['verdict'] == 'cannot_tell' and 'too few' in few['reason']


def test_a_bad_minority_of_drives_is_not_fine():
    assert judged(ahead_m=8, bad_drives=range(5))['verdict'] == 'cannot_tell'


def test_crossings_that_match_nothing_are_not_an_answer():
    records, payload = town()
    other = town(seed=9)[1]      # the same streets with crossings somewhere else
    (row,) = co.check_records(records, other)['contributors']
    assert row['verdict'] == 'cannot_tell'


def reading(offset, ci, reason=None):
    return {'offset_m': offset, 'ci': ci, 'reason': reason}


def test_judge_edges():
    good = reading(0.0, [-1.0, 1.0])
    assert co.judge(good, None, [])[0] == 'fine'
    assert co.judge(good, reading(6.0, [3.5, 8.0]), [])[0] == 'hold'
    assert co.judge(good, reading(6.0, [2.5, 8.0]), [])[0] == 'cannot_tell'
    assert co.judge(reading(5.0, [3.0, 7.0]), None, [])[0] == 'cannot_tell'       # touches the limit
    assert co.judge(reading(20.0, [15.0, 27.5]), None, [])[0] == 'cannot_tell'    # reaches the search edge
    flips = [reading(5.0, None), reading(-5.0, None)]
    assert co.judge(reading(5.0, [4.0, 6.0]), None, flips)[0] == 'cannot_tell'    # a map shift


def test_more_readings_widen_the_interval():
    r = {'draws': np.random.default_rng(0).normal(0, 1, 200000)}
    one, many = co.interval(r, 1), co.interval(r, 40)
    assert one == [-2.0, 2.0] and many[0] < -3 and many[1] > 3


def test_gsv_is_not_covered_and_makes_no_query(tmp_path, monkeypatch):
    records, _ = town(streets=2)
    for r in records:
        r['pano'].update(source='launch', source_metadata={}, sequence_id=None)
    monkeypatch.setattr(co.position_check, 'load_run', lambda *a: ({}, {}, records))
    monkeypatch.setattr(co, 'fetch_crossings', lambda *a: pytest.fail('queried Overpass'))
    assert co.run_check(tmp_path) is None


def test_overpass_backs_off_from_30_s_then_gives_up(monkeypatch):
    waits, calls = [], []

    def refuse(request, timeout):
        calls.append(request.get_header('User-agent'))
        raise OSError('refused')
    monkeypatch.setattr(co.urllib.request, 'urlopen', refuse)
    with pytest.raises(RuntimeError, match='refused'):
        co.fetch_crossings((5.0, 45.0, 5.1, 45.1), sleep=waits.append)
    assert waits == [30, 60, 120, 240] and len(calls) == 5 and all('sidewalk-auto-labeler' in c for c in calls)


def test_run_check_writes_a_report_without_names(tmp_path):
    records, payload = town(ahead_m=8)
    (tmp_path / 'manifest.json').write_text('{}')
    (tmp_path / 'area.geojson').write_text('{}')
    (tmp_path / 'osm_crossings.json').write_text(json.dumps(payload))
    (tmp_path / 'results.jsonl').write_text('\n'.join(map(json.dumps, records)))
    assert co.main([str(tmp_path)]) == 0      # a report: `hold` does not fail anything
    text = (tmp_path / 'crossing_offset.json').read_text()
    assert json.loads(text)['contributors'][0]['verdict'] == 'hold' and 'someone' not in text


@pytest.mark.parametrize('change,why', [
    ({}, None), ({'crossings': co.MIN_CROSSINGS - 1}, 'too few crossings'), ({'detections': 39}, 'too few detections'),
    ({'units': 4}, 'too few separate'), ({'peak_over_shifted': 1.0}, 'shifted at random'),
    ({'offset_m': -28.0}, 'end of the range'), ({'height_m': float(co.HEIGHTS_M[0])}, 'end of the range')])
def test_readable_gives_a_reason_for_every_non_answer(change, why):
    r = {'detections': 500, 'crossings': 50, 'units': 9, 'peak_over_shifted': 1.5, 'offset_m': 0.0, 'height_m': 2.6}
    reason = co.readable({**r, **change})
    assert (reason is None) if why is None else why in reason
