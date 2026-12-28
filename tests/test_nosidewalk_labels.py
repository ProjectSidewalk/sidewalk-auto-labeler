"""NoSidewalk labels from per-view answers (#220, proposal): placement, partial sides, one host per
point, the record PS would get, and the block on sending it."""
import json
import math
import sys
from pathlib import Path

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


# --- frozen scene (tests/fixtures/nosidewalk_frozen.json holds what commit 5d9e1b4e answers for it)
def frozen_scene():
    """Streets that reach every placement rule: a sidewalk that ends partway, a junction, a one-way pair, a
    roundabout, a hairpin, an overpass, an expressway with four lanes, and scores between 0 and 1."""
    f = geo.LocalFrame(42.84, -94.85)
    ring = [(300 + 20 * math.cos(math.radians(a)), 200 + 20 * math.sin(math.radians(a))) for a in range(0, 361, 10)]
    en = {'main': [(0, 0), (300, 0)], 'cross': [(150, -80), (150, 80)], 'over': [(230, -80), (230, 80)],
          'east': [(0, 200), (200, 200)], 'west': [(200, 222), (0, 222)], 'ring': ring,
          'hairpin': [(0, 400), (90, 400), (90, 409), (0, 409)], 'fast': [(0, 600), (200, 600)]}
    streets = {k: [f.to_latlng(*p) for p in v] for k, v in en.items()}
    tags = {k: {'highway': 'residential'} for k in en}
    tags['over'].update(bridge='yes', layer='1')
    tags['east']['oneway'] = tags['west']['oneway'] = 'yes'
    tags['ring']['junction'] = 'roundabout'
    tags['fast'] = {'highway': 'trunk', 'expressway': 'yes', 'lanes': '4'}
    records = []
    for k, pts in en.items():
        for (a, b), (c, d) in zip(pts, pts[1:]):
            n = max(1, round(math.hypot(c - a, d - b) / 9))
            for i in range(n):
                t = (i + .4) / n
                lat, lng = f.to_latlng(a + t * (c - a) + .7 * math.sin(i), b + t * (d - b) + .5 * math.cos(3 * i))
                j = len(records)
                records.append({'pano': {
                    'panorama_id': f'p{j:03d}', 'lat': lat, 'lng': lng, 'source': 'launch', 'width': 16384, 'height': 8192,
                    'camera_heading': (math.degrees(math.atan2(c - a, d - b)) + 5 * math.sin(j)) % 360,
                    'capture_date': f'202{j % 3 + 3}-0{j % 9 + 1}'}})
    return records, streets, tags


def frozen_scene_labels():
    records, streets, tags = frozen_scene()
    ref = nl.gg.RefSegments(streets)
    views = [{**v, 'p': .5 + .49 * math.sin(v['s'] / 23 + v['side'] + len(v['seg'])) + .01 * math.sin(7 * v['s'])}
             for v in nl.plan_views(records, ref, tags, nl.EmitParams())]
    names = {0: 'Wall', 1: 'Terrain', 2: 'Road', 3: 'Car', 4: 'Vegetation'}

    def seg_of(v):
        """By panorama: road then a verge at a varying distance, plants or a wall, a verge by the camera, or a parked car."""
        k, out = int(v['pano_id'][1:]), np.zeros((1024, 1024), np.uint8)
        row = [ng.view_pixel(0, ng.depression(d))[1] for d in (3.5 + k % 4, 2.8 + k % 4)]
        out[:] = 3 if k % 7 == 0 else 4 if k % 5 == 0 else 0
        if k % 7:
            out[row[0]:] = 2 if k % 5 == 0 else 1
            out[row[1]:] = 2
        if k % 5 == 1:
            out[out == 1] = 0
        if k % 11 == 3:
            out[:], out[ng.view_pixel(0, ng.depression(1.75))[1]:] = 0, 1
        return out
    pts = nl.label_points(ref, nl.profiles(views, ref, nl.EmitParams()), nl.EmitParams(), tags)
    panos = {r['pano']['panorama_id']: r['pano'] for r in records}
    hosted, lost = nl.assign_hosts(pts, views, panos, nl.EmitParams(), ng.Settler(seg_of, names))
    return [{**p, 'hold': nl.hold_reason(p, tags[p['seg']])} for p in hosted] + [{'lost': len(lost), 'hold': None}]
# --- end of the frozen scene


def test_labels_are_the_frozen_labelers():
    """The labeler that passed the Madison test and that the next human test uses is commit 5d9e1b4e. A change that
    moves, adds or drops one label is a new labeler: it needs a new test, not a new file here."""
    want = json.loads((Path(__file__).parent / 'fixtures/nosidewalk_frozen.json').read_text(encoding='utf-8'))
    got = frozen_scene_labels()
    assert len(got) == len(want) and nl.EmitParams() == nl.EmitParams(
        .5, 12., 10., 4., 8., 1., 10., 5., 12., 6., 8., 6., 8., (2.5, 15.))
    for g, w in zip(got, want):
        assert g.keys() == w.keys()
        for k in w:     # the last digits differ between processors
            assert g[k] == (pytest.approx(w[k], abs=1e-9) if isinstance(w[k], float) else w[k]), (w['seg'], w['s'], k)


def _emit_scene(**kw):
    import emit_nosidewalk as cli
    records, streets, tags = frozen_scene()
    ref = nl.gg.RefSegments(streets)
    scores = {(v['pano_id'], v['seg'], v['side']): .5 + .49 * math.sin(v['s'] / (6 if v['seg'] == 'main' else 15) + v['side'])
              for v in nl.plan_views(records, ref, tags, P)}
    ground = np.full((1024, 1024), 1, np.uint8)
    hosted, _, views, _ = cli.emit(records, streets, tags, scores, P, ng.Settler(lambda v: ground, {1: 'Terrain'}), **kw)
    prov = provenance_for_checkpoint(next(k for k, v in KNOWN_CHECKPOINTS.items() if v['label_type'] == NS), label_type=NS)
    return hosted, [json.dumps(x) for x in cli.result_lines(records, hosted, views, prov, P)]


def test_the_unsure_rule_is_off_by_default_and_only_holds():
    base, lines = _emit_scene()
    off, off_lines = _emit_scene(hold_unsure=False)
    assert base == off and lines == off_lines and {p['hold'] for p in base} == {None, 'expressway'}
    on, on_lines = _emit_scene(hold_unsure=True)
    strip = lambda ps: [{k: v for k, v in p.items() if k != 'hold'} for p in ps]        # noqa: E731
    assert strip(on) == strip(base) and on_lines != lines
    for a, b in zip(base, on):
        unsure = 'low confidence' if b['confidence'] < .7 else 'short stretch' if b['s1'] - b['s0'] < 20 else None
        assert b['hold'] == (a['hold'] or unsure)           # an older reason is never replaced
    assert {p['hold'] for p in on} == {None, 'expressway', 'low confidence', 'short stretch'}
    def sent(ls):
        return sum(len(send_to_ps.transform_record(json.loads(x), label_type=NS)['labels']) for x in ls)
    assert sent(on_lines) == sum(p['hold'] is None for p in on) < sent(lines) == sum(p['hold'] is None for p in base)


def test_the_command_applies_the_unsure_rule_only_when_asked(tmp_path, monkeypatch):
    import emit_nosidewalk as cli
    records, streets, tags = frozen_scene()
    run = tmp_path / 'src'
    run.mkdir()
    (run / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (run / 'manifest.json').write_text('{"imagery_source": "gsv"}')
    (run / 'area.geojson').write_text('{"type": "Polygon", "coordinates": [[[-95,42],[-94,42],[-94,43],[-95,42]]]}')
    (run / 'osm_streets.json').write_text(json.dumps({'elements': [
        {'type': 'way', 'id': k, 'tags': tags[k], 'geometry': [{'lat': a, 'lon': b} for a, b in v]} for k, v in streets.items()]}))
    (tmp_path / 'heads.pt').write_bytes(b'x')
    sha = next(k for k, v in KNOWN_CHECKPOINTS.items() if v['label_type'] == NS)
    monkeypatch.setattr(cli, 'provenance_for_checkpoint', lambda *a, **k: provenance_for_checkpoint(sha, label_type=NS))
    monkeypatch.setattr(cli, 'settler', lambda *a: ng.Settler(lambda v: np.ones((1024, 1024), np.uint8), {1: 'Terrain'}))
    monkeypatch.setattr(cli, 'score_views', lambda plan, path, *a: path.write_text('pano_id,seg,side,p\n' + ''.join(
        f"{v['pano_id']},{v['seg']},{v['side']},{.5 + .49 * math.sin(v['s'] / 6)}\n" for v in plan)) and set())

    def held(name, *flag):
        monkeypatch.setattr(sys, 'argv', ['emit', str(run), '--checkpoint', str(tmp_path / 'heads.pt'), '--segmenter', 'x',
                                          '--out', str(tmp_path / name), *flag])
        cli.main()
        text = (tmp_path / name / 'results.jsonl').read_text()
        return ({d.get('hold') for x in text.splitlines() for d in json.loads(x)['detections']},
                json.loads((tmp_path / name / 'manifest.json').read_text())['nosidewalk'])
    off, off_manifest = held('off')
    on, on_manifest = held('on', '--hold-unsure')
    assert off == {None, 'expressway'} and 'hold_unsure' not in off_manifest
    assert on == off | {'low confidence', 'short stretch'} and on_manifest['hold_unsure'] == nl.HOLD_UNSURE
    assert {k: v for k, v in on_manifest.items() if k not in ('held_back', 'hold_unsure')} \
        == {k: v for k, v in off_manifest.items() if k != 'held_back'}


def test_a_hold_with_an_empty_reason_still_holds():
    rec = _with_types(_curb_ramp_line(0), hold='')
    assert send_to_ps.transform_record(rec, label_type=NS)['labels'] == []


def test_a_hold_is_honoured_for_every_type_and_counted_apart(tmp_path, capsys):
    ramp = _curb_ramp_line(0)
    d = ramp['detections'][0]
    ramp['detections'] = [d, {**d, 'x_normalized': .6, 'hold': 'r'}, {**d, 'x_normalized': .7, 'hold': 'r'},
                          {**d, 'x_normalized': .8, 'confidence': .15}]
    assert len(send_to_ps.transform_record(ramp)['labels']) == 1
    path = tmp_path / 'r.jsonl'
    path.write_text(json.dumps(ramp) + '\n')
    send_to_ps.process_jsonl_file(str(path), 'https://x.example/ai/submitLabelsOnPano', None, dry_run=True)
    out = capsys.readouterr().out
    assert '(not submitted): 1\n' in out.split('below --min-confidence')[1]
    assert "marked 'hold' in the file (not submitted): 2\n" in out


def test_the_unsure_rule_at_its_limits():
    def why(c, m):
        return nl.unsure_reason({'confidence': c, 's0': 5., 's1': 5. + m})
    assert why(.7, 20.) is None and why(math.nextafter(.7, 0), 20.) == 'low confidence' and why(.7, 19.) == 'short stretch'


def test_an_output_folder_is_reused_only_for_the_same_inputs():
    import emit_nosidewalk as cli
    src = {'results': 'runs/a/r.jsonl', 'results_sha256': '1', 'osm_sha256': '2', 'checkpoint': '3'}
    assert cli.same_source({'nosidewalk': {'source': {**src, 'results': '/abs/runs/a/r.jsonl'}}}, src)
    for k in ('results_sha256', 'osm_sha256', 'checkpoint'):
        assert not cli.same_source({'nosidewalk': {'source': {**src, k: 'x'}}}, src)
    assert not cli.same_source({'run_name': 'some other run'}, src)


def test_store_files_that_are_not_the_whole_panorama_are_named(tmp_path, monkeypatch, capsys):
    """Scored all the same, as the frozen labeler does, but not silently."""
    from argparse import Namespace

    from PIL import Image

    import detectors.nosidewalk as dn
    import emit_nosidewalk as cli
    for pid, size in (('whole', (6000, 3000)), ('padded', (5200, 2600))):
        Image.new('RGB', size).save(tmp_path / f'{pid}.jpg')

    class Model:
        def __init__(self, *a):
            pass

        def score(self, views):
            return [.9] * len(views)
    monkeypatch.setattr(dn, 'NoSidewalkStudent', Model)
    monkeypatch.setattr(dn, 'lateral_view', lambda a, yaw: yaw)
    views = [{'pano_id': p, 'seg': 's', 'side': 1, 'yaw': 0.} for p in ('whole', 'padded', 'absent')]
    args = Namespace(panos=tmp_path, backbone='x', checkpoint='x', batch=2, workers=1)
    missing = cli.score_views(views, tmp_path / 'v.csv', args, {p: (6000, 3000) for p in ('whole', 'padded', 'absent')})
    assert missing == {'absent'} and set(cli.read_scores(tmp_path / 'v.csv')) == {('whole', 's', 1), ('padded', 's', 1)}
    out = capsys.readouterr().out
    assert '1 store files are NOT the whole panorama' in out and 'padded' in out and 'whole ...' not in out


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


def _curb_ramp_line(i, **extra):
    return {'detections': [{'x_normalized': .5, 'y_normalized': .6, 'confidence': .9, **extra}], 'label_type': 'CurbRamp',
            'model_id': 'rampnet-model@abc', 'model_training_date': '01-01-2025', 'api_version': '1.0.0',
            'pano': {**_records([5])[0]['pano'], 'panorama_id': f'cr{i}'}}


def _with_types(record, **detection):
    """A CurbRamp + NoSidewalk line, as a run of both types would write it."""
    prov = {k: record[k] for k in ('model_id', 'model_training_date', 'api_version')}
    d = record['detections'][0]
    return {**record, 'label_type': None, 'label_types': ['CurbRamp', NS], 'models': {'CurbRamp': prov, NS: prov},
            'detections': [{**d, 'label_type': 'CurbRamp'}, {**d, 'label_type': NS, **detection}]}


OVERRIDES = ['--ignore-submission-guard', '--ignore-position-check', '--reposition-live-city', '--allow-store-file',
             '--allow-mixed-decode', '--allow-mixed-border', '--allow-mixed-precision', '--no-crosswalk-gate',
             '--drop-ungated', '--allow-band-old-server', '--one-per-crossing']


@pytest.mark.parametrize('case', ['alone', 'both types', 'hidden detection', 'hidden model', 'line type only', 'last line'])
def test_no_flag_sends_it_however_the_file_holds_it(case, results_file, tmp_path, monkeypatch, capsys):
    """Every override flag of the real command at once, and files that try to pass as CurbRamp."""
    ramp = _curb_ramp_line(0)
    path = tmp_path / 'try.jsonl'
    lines = {'alone': [json.loads(x) for x in results_file[0].read_text().splitlines()],
             'both types': [_with_types(ramp)],
             'hidden detection': [_curb_ramp_line(0, label_type=NS)],
             'hidden model': [{**ramp, 'label_types': ['CurbRamp'], 'models': _with_types(ramp)['models']}],
             'line type only': [{**ramp, 'label_type': NS}],
             'last line': [_curb_ramp_line(i) for i in range(5)] + [_with_types(_curb_ramp_line(9))]}[case]
    path.write_text(''.join(json.dumps(x) + '\n' for x in lines))
    posted = []
    monkeypatch.setattr(send_to_ps.requests, 'post', lambda *a, **k: posted.append(k))
    argv = ['send_to_ps.py', str(path), '--endpoint', 'https://x.example/ai/submitLabelsOnPano']
    monkeypatch.setenv('PS_INTERNAL_API_KEY', 'k')
    for more in ([], OVERRIDES, OVERRIDES + ['--limit', '1']):
        monkeypatch.setattr(sys, 'argv', argv + more)
        with pytest.raises((SystemExit, ValueError)) as e:
            send_to_ps.main()
        assert 'may only be dry-run' in str(e.value) + ''.join(capsys.readouterr())
    assert posted == [] and not [p for p in tmp_path.iterdir() if 'submi' in p.name]


def test_overrides_above_are_every_override_the_command_has():
    """A new --allow / --ignore flag must be added to the list, so it is tried against the block too."""
    import re
    flags = set(re.findall(r'"(--[a-z-]+)",\s+action="store_true"', Path(send_to_ps.__file__).read_text(encoding='utf-8')))
    assert flags - {'--dry-run'} == set(OVERRIDES)


def test_the_post_itself_refuses_it(monkeypatch):
    monkeypatch.setattr(send_to_ps.requests, 'post', lambda *a, **k: pytest.fail('sent'))
    payload = send_to_ps.transform_record(_with_types(_curb_ramp_line(0)), label_type=NS)
    with pytest.raises(ValueError, match='may only be dry-run'):
        send_to_ps.send_to_project_sidewalk(payload, 'https://x.example/ai/submitLabelsOnPano', 'k')


def _posing_as_curb_ramp(record):
    """An emitted record with every mention of its type taken out; only the model identity is left."""
    out = {k: v for k, v in record.items() if k not in ('label_types', 'models')}
    out['detections'] = [{k: v for k, v in d.items() if k != 'label_type'} for d in record['detections']]
    return {**out, 'label_type': 'CurbRamp'}


NS_SHA = next(k for k, v in KNOWN_CHECKPOINTS.items() if v['label_type'] == NS)
IDENTITIES = {'model_id': f'nosidewalk-student@{NS_SHA[:12]}', 'model_revision': f'sha256:{NS_SHA}',
              'model_repo': KNOWN_CHECKPOINTS[NS_SHA]['model_repo']}


def _try_to_send(path, monkeypatch, *flags):
    """(payloads posted, printed or raised text) of a real send_to_ps.py run."""
    from types import SimpleNamespace
    posted = []
    monkeypatch.setattr(send_to_ps.requests, 'post', lambda *a, **k: posted.append(k['json']) or SimpleNamespace(status_code=200))
    monkeypatch.setenv('PS_INTERNAL_API_KEY', 'k')
    monkeypatch.setattr(sys, 'argv', ['send_to_ps.py', str(path), '--endpoint', 'https://x.example/ai/submitLabelsOnPano',
                                      '--ignore-position-check', *flags])
    try:
        send_to_ps.main()
        return posted, ''
    except (SystemExit, ValueError) as e:
        return posted, str(e)


@pytest.mark.parametrize('claim', ['CurbRamp', None])
def test_an_emitted_file_with_its_types_stripped_is_refused_by_its_model(claim, results_file, tmp_path, monkeypatch, capsys):
    path = tmp_path / 'posing.jsonl'
    lines = [_posing_as_curb_ramp(json.loads(x)) for x in results_file[0].read_text().splitlines()]
    for x in lines:
        x.pop('label_type') if claim is None else None
    path.write_text(''.join(json.dumps(x) + '\n' for x in lines))
    before = sorted(tmp_path.iterdir())
    posted, why = _try_to_send(path, monkeypatch, *OVERRIDES)
    assert not posted and 'may only be dry-run' in why + capsys.readouterr().out and sorted(tmp_path.iterdir()) == before


@pytest.mark.parametrize('field', ['model_id', 'model_revision', 'model_repo'])
@pytest.mark.parametrize('place', ['line', 'models'])
def test_one_model_field_is_enough_before_the_file_opens_and_at_the_post(place, field, tmp_path, monkeypatch, capsys):
    ramp = _curb_ramp_line(0)
    bad = ({**ramp, field: IDENTITIES[field]} if place == 'line' else
           {**ramp, 'label_types': ['CurbRamp'], 'models': {'CurbRamp': {'model_id': 'x', field: IDENTITIES[field]}}})
    path = tmp_path / 'r.jsonl'
    path.write_text(json.dumps(_curb_ramp_line(1)) + '\n' + json.dumps(bad) + '\n')
    posted, why = _try_to_send(path, monkeypatch, *OVERRIDES)
    assert not posted and 'may only be dry-run' in why + capsys.readouterr().out and len(list(tmp_path.iterdir())) == 1
    monkeypatch.setattr(send_to_ps.requests, 'post', lambda *a, **k: pytest.fail('sent'))
    with pytest.raises(ValueError, match='may only be dry-run'):
        send_to_ps.send_to_project_sidewalk(bad, 'https://x.example/ai/submitLabelsOnPano', 'k')


def test_the_sha_and_the_name_each_identify_the_model():
    for said in (NS_SHA, NS_SHA.upper(), f'renamed@{NS_SHA[:12]}', 'nosidewalk-student@000000000000', 'x/nosidewalk_student_v2_1024'):
        assert registry.dry_run_only_types({'label_type': 'CurbRamp', 'model_id': said}) == [NS], said


def test_real_curb_ramp_and_crosswalk_models_still_send(tmp_path, monkeypatch):
    from detectors import KNOWN_REVISIONS
    shas = [s for s, v in KNOWN_CHECKPOINTS.items() if v['label_type'] != NS]
    ids = [provenance_for_checkpoint(s, label_type=KNOWN_CHECKPOINTS[s]['label_type']) for s in shas]
    ids += [{'model_id': f'rampnet-model@{s[:12]}', 'model_revision': s, 'model_repo': 'projectsidewalk/rampnet-model'}
            for s in KNOWN_REVISIONS]
    for block in ids:
        assert registry.dry_run_only_types({**block, 'models': {'T': block}}) == []
    released = {**_curb_ramp_line(0), **ids[-1]}
    walk = _with_types(_curb_ramp_line(1))
    walk = {**walk, 'label_types': ['Crosswalk'], 'label_type': 'Crosswalk',
            'detections': [{**walk['detections'][1], 'label_type': 'Crosswalk'}],
            'models': {'Crosswalk': provenance_for_checkpoint(next(s for s in shas if KNOWN_CHECKPOINTS[s]['label_type'] == 'Crosswalk'))}}
    for name, rec, flags in (('ramp', released, []), ('walk', walk, ['--no-crosswalk-gate'])):
        (tmp_path / name).mkdir()
        path = tmp_path / name / 'r.jsonl'
        path.write_text(json.dumps(rec) + '\n')
        posted, why = _try_to_send(path, monkeypatch, *flags)
        assert [len(p['labels']) for p in posted] == [1], why


def test_what_happens_when_the_provenance_is_stripped_too(results_file, tmp_path, monkeypatch):
    """A null training date is refused by the provenance check. With the keys gone altogether nothing is left to
    recognise: such a file reads as an old CurbRamp one. This pins the limit; it is not a wish."""
    lines = [_posing_as_curb_ramp(json.loads(x)) for x in results_file[0].read_text().splitlines()]
    keys = ('model_id', 'model_revision', 'model_repo')
    for name, change in (('null', lambda x: {**x, **dict.fromkeys(registry.PROVENANCE_KEYS)}),
                         ('gone', lambda x: {k: v for k, v in x.items() if k not in registry.PROVENANCE_KEYS}),
                         ('no identity', lambda x: {k: v for k, v in x.items() if k not in keys})):
        path = tmp_path / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(change(x)) + '\n' for x in lines))
        posted, why = _try_to_send(path, monkeypatch, '--ignore-submission-guard')
        print(name, len(posted), why)
        assert bool(posted) == (name != 'null'), (name, why)


def test_a_later_detector_of_the_same_ps_type_is_blocked_too(monkeypatch):
    monkeypatch.setitem(registry.SPECS, 'NoSidewalkV2', registry.spec_for(NS))
    assert registry.dry_run_only_types({'label_types': ['NoSidewalkV2']}) == ['NoSidewalkV2']
    for ok in ({'label_types': ['CurbRamp', 'Crosswalk']}, {}, {'label_type': 'Bollard'}, 'text', {'detections': None}):
        assert registry.dry_run_only_types(ok) == []


def test_main_refuses_it_as_a_per_pano_detector():
    with pytest.raises(SystemExit, match='emit_nosidewalk'):
        registry.load_detectors([NS])
