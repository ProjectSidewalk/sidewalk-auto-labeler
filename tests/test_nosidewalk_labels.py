"""NoSidewalk labels from per-view answers (#220, proposal): placement, partial sides, one host per
point, the record PS would get, and the block on sending it."""
import json
import math

import numpy as np
import pytest

import geo
import nosidewalk_ground as ng
import nosidewalk_labels as nl
import ps_placement
import send_to_ps
from detectors import registry
from detectors.checkpoints import KNOWN_CHECKPOINTS, provenance_for_checkpoint

NS = registry.NO_SIDEWALK
P = nl.EmitParams()
F = geo.LocalFrame(42.84, -94.85)


def _street(*en):
    return [F.to_latlng(e, n) for e, n in en]


def _records(es, n=0.0, prefix='p', date='2025-11'):
    """Panoramas driving east along y = n, camera facing east."""
    out = []
    for i, e in enumerate(es):
        lat, lng = F.to_latlng(e, n)
        out.append({'pano': {'panorama_id': f'{prefix}{i}', 'lat': lat, 'lng': lng, 'camera_heading': 90.0,
                             'camera_pitch': None, 'camera_roll': None, 'source': 'mapillary',
                             'width': 5760, 'height': 2880, 'capture_date': date, 'copyright': 'x',
                             'source_metadata': {'computed_rotation': [1.5865, -0.0771, 0.0532]}}})
    return out


def _run(streets, records, answer, tags=None, params=P):
    """(hosted, lost, views): ``answer(seg, side, s)`` stands in for the model."""
    ref = nl.gg.RefSegments(streets)
    views = [{**v, 'p': answer(v['seg'], v['side'], v['s'])}
             for v in nl.plan_views(records, ref, tags or {}, params)]
    pts = nl.label_points(ref, nl.profiles(views, ref, params), params, tags)
    return (*nl.assign_hosts(pts, views, {r['pano']['panorama_id']: r['pano'] for r in records}, params), views)


def test_views_face_the_sides():
    ref = nl.gg.RefSegments({'a': _street((0, 0), (100, 0))})
    v = nl.plan_views(_records([50]), ref, {}, P)
    assert {x['side']: round(x['yaw']) for x in v} == {1: -90, -1: 90}      # left = north of an eastbound street


def test_no_view_from_an_unreconstructed_panorama():
    ref = nl.gg.RefSegments({'a': _street((0, 0), (100, 0))})
    level = [1.4657859134922, -0.66736256892659, 0.66736256892659]     # Mapillary's placeholder
    for rot in (None, level):
        recs = _records([50])
        recs[0]['pano']['source_metadata']['computed_rotation'] = rot
        assert nl.plan_views(recs, ref, {}, P) == []
    recs[0]['pano']['source'] = 'gsv'
    assert len(nl.plan_views(recs, ref, {}, P)) == 2


def test_sidewalk_that_ends_partway_is_labelled_only_where_missing():
    """90 of 120 m have a sidewalk: a 75th-percentile pool calls the side present; the profile must not."""
    hosted, lost, _ = _run({'a': _street((0, 0), (120, 0))}, _records(range(2, 120, 5)),
                           lambda seg, side, s: .95 if side == 1 and s > 90 else .05)
    assert not lost and {p['side'] for p in hosted} == {1}
    assert len(hosted) in (2, 3) and min(p['s'] for p in hosted) > 88


def test_one_label_per_place_on_the_right_ground():
    """Each point has one host, points are about 12 m apart, and the SERVER's own placement of the pixel
    lands on the point: 6 m north of the street."""
    recs = _records(range(2, 120, 5)) + _records(range(4, 120, 5), n=1.0, prefix='q', date='2024-05')
    hosted, _, _ = _run({'a': _street((0, 0), (120, 0))}, recs, lambda seg, side, s: .9 if side == 1 else .1)
    s = [p['s'] for p in hosted]
    assert len(s) == 10 and all(9 <= b - a <= 15 for a, b in zip(s, s[1:]))
    pano = {r['pano']['panorama_id']: r['pano'] for r in recs}
    for p in hosted:
        q = pano[p['pano_id']]
        assert p['pano_id'].startswith('p')          # the newer capture hosts
        lat, lng = ps_placement.label_latlng(q['lat'], q['lng'], p['x'] * 5760, p['y'] * 2880, 5760, 2880, 90.0)
        e, n = F.to_enu(lat, lng)
        assert math.hypot(e - p['s'], n - 6.0) < 0.1


def test_no_labels_in_junctions_or_between_twin_carriageways():
    cross = {'a': _street((0, 0), (120, 0)), 'b': _street((60, -50), (60, 50))}
    hosted, _, _ = _run(cross, _records(range(2, 120, 5)), lambda *k: .9)
    assert hosted and all(abs(p['s'] - 60) >= P.clear_m - .1 for p in hosted if p['seg'] == 'a')
    twin = {'a': _street((0, 0), (120, 0)), 'b': _street((120, 12), (0, 12))}
    hosted, _, _ = _run(twin, _records(range(2, 120, 5)), lambda *k: .9)
    assert {(p['seg'], p['side']) for p in hosted} == {('a', -1)}
    # A wide median (25 m) is caught by the one-way tags instead: only the outer sides stay.
    wide = {'a': _street((0, 0), (120, 0)), 'b': _street((120, 25), (0, 25))}
    recs = _records(range(2, 120, 5)) + _records(range(2, 120, 5), n=25.0, prefix='q')
    tags = {k: {'oneway': 'yes'} for k in wide}
    assert {(p['seg'], p['side']) for p in _run(wide, recs, lambda *k: .9, tags)[0]} == {('a', -1), ('b', -1)}
    assert len({(p['seg'], p['side']) for p in _run(wide, recs, lambda *k: .9)[0]}) == 4
    # A parallel carriageway 8 m off is not a junction: the outer side is still seen.
    twin = {'a': _street((0, 0), (120, 0)), 'b': _street((120, 8), (0, 8))}
    assert _run(twin, _records(range(2, 120, 5)), lambda *k: .9)[0]
    # The same road cut into two ways is one road: the joint is not a junction.
    joined = {'a': _street((0, 0), (60, 0)), 'b': _street((60, 0), (120, 0))}
    hosted, _, _ = _run(joined, _records(range(2, 120, 5)), lambda *k: .9)
    assert any(abs(p['s'] - 60) < 8 for p in hosted if p['seg'] == 'a')


def test_no_labels_on_a_roundabout_island():
    ring = [(20 * math.cos(math.radians(a)), 20 * math.sin(math.radians(a))) for a in range(0, 361, 10)]
    ref = nl.gg.RefSegments({'r': _street(*ring)})       # counterclockwise: the island is on the left
    views = [{'pano_id': 'p', 'seg': 'r', 'side': side, 's': float(s), 'p': .9} for s in range(2, 124, 5) for side in (1, -1)]
    pts = nl.label_points(ref, nl.profiles(views, ref, P), P, {'r': {'junction': 'roundabout'}})
    assert {p['side'] for p in pts} == {-1}


def test_unseen_is_not_missing_and_limited_access_is_skipped():
    st = {'a': _street((0, 0), (200, 0))}
    hosted, _, _ = _run(st, _records(range(2, 60, 5)), lambda *k: .9)
    assert max(p['s'] for p in hosted) < 66
    for tags in ({'highway': 'motorway_link'}, {'highway': 'trunk', 'motorroad': 'yes'}, {'foot': 'no'}):
        assert _run(st, _records(range(2, 60, 5)), lambda *k: .9, {'a': tags})[0] == []
    assert nl.expected({'highway': 'tertiary', 'sidewalk': 'no'}) and nl.expected({'highway': 'trunk'})


@pytest.fixture
def results_file(tmp_path):
    import emit_nosidewalk as cli
    sha = next(k for k, v in KNOWN_CHECKPOINTS.items() if v['label_type'] == NS)
    recs = _records(range(2, 60, 5))
    hosted, _, views = _run({'a': _street((0, 0), (60, 0))}, recs, lambda seg, side, s: .9 if side == 1 else .1)
    path = tmp_path / 'results.jsonl'
    path.write_text(''.join(json.dumps(x) + '\n' for x in cli.result_lines(
        recs, hosted, views, provenance_for_checkpoint(sha, label_type=NS), P)))
    return path, hosted


def test_command_end_to_end_from_cached_scores(tmp_path, monkeypatch):
    """The real command, as a user runs it, with the model's scores already cached."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(nl.__file__).parent
    run, out = tmp_path / 'src', tmp_path / 'out'
    run.mkdir(), out.mkdir()
    recs = _records(range(2, 60, 5))
    (run / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (run / 'manifest.json').write_text('{"imagery_source": "mapillary"}')
    (run / 'area.geojson').write_text('{"type": "Polygon", "coordinates": [[[-95,42],[-94,42],[-94,43],[-95,42]]]}')
    osm = {'elements': [{'type': 'way', 'id': 7, 'tags': {'highway': 'residential'},
                         'geometry': [{'lat': a, 'lon': b} for a, b in _street((0, 0), (60, 0))]}]}
    (run / 'osm_streets.json').write_text(json.dumps(osm))
    (out / 'view_scores.csv').write_text('pano_id,seg,side,p\n' + ''.join(
        f"{r['pano']['panorama_id']},7,{s},{.9 if s == 1 else .1}\n" for r in recs for s in (1, -1)) + 'p0,7,1,1')
    ck = tmp_path / 'heads.pt'
    ck.write_bytes(b'x')
    # The checkpoint's hash is unknown, so provenance is stubbed; everything else is the real main().
    code = ("import sys, runpy, detectors.checkpoints as c; real = c.provenance_for_checkpoint; "
            f"c.provenance_for_checkpoint = lambda sha, *a, **k: real({next(k for k, v in KNOWN_CHECKPOINTS.items() if v['label_type'] == NS)!r}, *a, **k); "
            f"sys.argv = ['emit', {str(run)!r}, '--checkpoint', {str(ck)!r}, '--out', {str(out)!r}]; "
            f"sys.path.remove({str(root)!r}); runpy.run_path({str(root / 'scripts/emit_nosidewalk.py')!r}, run_name='__main__')")
    done = subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {str(root)!r}); ' + code],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert sum(len(json.loads(x)['detections']) for x in (out / 'results.jsonl').read_text().splitlines()) == 5


def test_dots_move_to_visible_ground_and_the_map_follows():
    """Road to 4 m from the camera, a verge to 5 m, a wall behind: every dot goes to the verge, on its own side."""
    recs, streets = _records(range(2, 60, 5)), {'a': _street((0, 0), (60, 0))}
    before, _, views = _run(streets, recs, lambda seg, side, s: .9 if side == 1 else .1)
    names = {0: 'Wall', 1: 'Terrain', 2: 'Road', 3: 'Car'}
    seg = np.zeros((1024, 1024), np.uint8)
    seg[ng.view_pixel(0, ng.depression(5))[1]:], seg[ng.view_pixel(0, ng.depression(4))[1]:] = 1, 2
    panos = {r['pano']['panorama_id']: r['pano'] for r in recs}
    pts = [{k: v for k, v in p.items() if k not in ('pano_id', 'x', 'y', 'range_m')} for p in before]
    after, lost = nl.assign_hosts(pts, views, panos, P, ng.Settler(lambda v: seg, names))
    assert not lost and len(after) == len(before) and {p['ground'] for p in after} == {'moved'}
    for p, q in zip(before, after):
        assert q['x'] == p['x'] and q['range_m'] < p['range_m']
        pano = panos[q['pano_id']]
        lat, lng = ps_placement.label_latlng(pano['lat'], pano['lng'], q['x'] * 11000, q['y'] * 5500, 11000, 5500,
                                             pano['camera_heading'])
        assert geo.haversine_m(lat, lng, q['lat'], q['lng']) < 0.05        # where the server will put it
    # Nothing but a parked car in view: the label stays where it was, flagged.
    flagged, _ = nl.assign_hosts(pts, views, panos, P, ng.Settler(lambda v: np.full((1024, 1024), 3), names))
    assert [(p['x'], p['y'], p['ground']) for p in flagged] == [(p['x'], p['y'], 'flagged') for p in before]


def test_own_leg_counts_as_another_street_and_an_overpass_does_not():
    recs = _records(range(2, 100, 5))
    say = lambda seg, side, s: .9 if (seg, side) == ('a', 1) else .1        # noqa: E731
    hosted, _, _ = _run({'a': _street((0, 0), (100, 0))}, recs, say)
    # The same street turns back 9 m to the north: its far leg would run where the labels go.
    back, _, _ = _run({'a': _street((0, 0), (100, 0), (100, 9), (0, 9))}, recs, say)
    assert len(hosted) == 8 and len(back) == 1
    # A street that crosses mid-block breaks the labels there; one that passes over it does not.
    cross = {'a': _street((0, 0), (100, 0)), 'b': _street((50, -60), (50, 60))}
    def at_crossing(tags):
        return [p for p in _run(cross, recs, say, tags=tags)[0] if abs(p['s'] - 50) < P.clear_m]
    assert not at_crossing({}) and at_crossing({'b': {'bridge': 'yes', 'layer': '1'}})


def test_held_labels_stay_in_the_file_and_are_never_sent(tmp_path):
    import emit_nosidewalk as cli
    recs = _records(range(2, 60, 5))
    hosted, _, views = _run({'a': _street((0, 0), (60, 0))}, recs, lambda seg, side, s: .9 if side == 1 else .1)
    marked = [{**p, 'hold': nl.hold_reason({'ground': 'flagged' if i == 0 else 'kept'},
                                           {'expressway': 'yes'} if i == 1 else {})} for i, p in enumerate(hosted)]
    assert [p['hold'] for p in marked] == ['no visible ground', 'expressway'] + [None] * (len(hosted) - 2)
    prov = {**provenance_for_checkpoint(next(k for k, v in KNOWN_CHECKPOINTS.items() if v['label_type'] == NS),
                                        label_type=NS)}
    lines = list(cli.result_lines(recs, marked, views, prov, P))
    assert sum(len(x['detections']) for x in lines) == len(hosted)
    assert sum(len(send_to_ps.transform_record(x, label_type=NS)['labels']) for x in lines) == len(hosted) - 2
    path = tmp_path / 'r.jsonl'
    path.write_text(''.join(json.dumps(x) + '\n' for x in lines))
    assert send_to_ps.count_labels(path, set(range(1, len(lines) + 1)), .5) == len(hosted) - 2


def test_record_and_payload(results_file):
    path, hosted = results_file
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(lines) == 12 and all(registry.record_types(r) == [NS] for r in lines)
    assert lines[0]['models'][NS]['detection_decode'] == nl.FRAME
    sent = [send_to_ps.transform_record(r, label_type=NS) for r in lines]
    assert {s['label_type'] for s in sent} == {NS} and sum(len(s['labels']) for s in sent) == len(hosted)


def test_real_send_is_refused_and_dry_run_works(results_file, monkeypatch, capsys):
    path, _ = results_file
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk', lambda *a, **k: pytest.fail('sent'))
    with pytest.raises(ValueError, match='may only be dry-run'):
        send_to_ps.process_jsonl_file(str(path), 'https://x.example/ai/submitLabelsOnPano', 'key',
                                      ignore_guard=True, ignore_position_check=True)
    send_to_ps.process_jsonl_file(str(path), 'https://x.example/ai/submitLabelsOnPano', None, dry_run=True)
    assert 'NoSidewalk' in capsys.readouterr().out
    assert sorted(p.name for p in path.parent.iterdir()) == ['results.jsonl']


def test_main_refuses_it_as_a_per_pano_detector():
    with pytest.raises(SystemExit, match='emit_nosidewalk'):
        registry.load_detectors([NS])
