"""Holding back a NoSidewalk label that a person already placed (#220): which labels count, on which block and side, how
near, and that the option changes nothing else."""
import csv
import json
import sys

import numpy as np
import pytest

import nosidewalk_ground as ng
import nosidewalk_people as people
from detectors import registry
from detectors.checkpoints import provenance_for_checkpoint
from tests.test_nosidewalk_labels import F, KNOWN_CHECKPOINTS, NS, _emit_scene, frozen_scene

CITY = 'town-xx'


def _way(way_id, *en, nodes=None):
    at = [F.to_latlng(e, n) for e, n in en]
    return {'type': 'way', 'id': way_id, 'tags': {}, 'geometry': [{'lat': a, 'lon': b} for a, b in at],
            'nodes': nodes or [f'{way_id}-{i}' for i in range(len(at))]}


def _label(e, n, way='1', uid='town-xx:1'):
    lat, lng = F.to_latlng(e, n)
    return {'uid': uid, 'way': way, 'lat': lat, 'lng': lng}


def _ours(e, n, way='1'):
    lat, lng = F.to_latlng(e, n)
    return {'seg': way, 'lat': lat, 'lng': lng}


def _near(ways, theirs, ours, **kw):
    placed, _ = people.place({'elements': ways}, theirs)
    return people.near_person(ours, placed, **kw)


STREET = [_way(1, (0, 0), (300, 0))]


def test_held_up_to_25_m_along_the_street():
    for gap, held in ((0, True), (24.9, True), (25.1, False), (-24.9, True), (-25.1, False)):
        assert bool(_near(STREET, [_label(100, 6)], _ours(100 + gap, 6))) is held, gap
    # The distance is along the street: how far each dot sits from the centreline does not matter.
    assert _near(STREET, [_label(100, 2)], _ours(124, 12)) == 'town-xx:1'


def test_only_on_the_same_side():
    assert _near(STREET, [_label(100, 6)], _ours(100, -6)) is None
    assert _near(STREET, [_label(100, -6)], _ours(100, -6)) == 'town-xx:1'
    for side in (6, -6):                    # on the centreline a person's label has no side: it holds both
        assert _near(STREET, [_label(100, 0.9)], _ours(100, side)) == 'town-xx:1'
    assert _near(STREET, [_label(100, 1.1)], _ours(100, -6)) is None


def test_only_on_the_same_block():
    """100 m along street 1 another street meets it, so labels 10 m either side of it are on different blocks."""
    main = _way(1, (0, 0), (100, 0), (300, 0), nodes=['a', 'x', 'b'])
    side = _way(2, (100, 0), (100, 80), nodes=['x', 'c'])
    theirs = [_label(95, 6)]
    assert _near([main, side], theirs, _ours(105, 6)) is None
    assert _near([main, side], theirs, _ours(85, 6)) == 'town-xx:1'
    # A bend is no intersection, and neither is a street that passes without a shared node.
    assert _near([main], theirs, _ours(105, 6)) == 'town-xx:1'
    over = _way(2, (100, -80), (100, 0), (100, 80), nodes=['d', 'e', 'c'])
    assert _near([main, over], theirs, _ours(105, 6)) == 'town-xx:1'


def test_another_street_and_a_far_label_do_not_count():
    twin = [STREET[0], _way(2, (0, 12), (300, 12))]
    assert _near(twin, [_label(100, 6, way='2')], _ours(100, 6)) is None
    placed, missed = people.place({'elements': STREET}, [_label(100, 31, uid='town-xx:2'), _label(9, 6, way='77', uid='town-xx:3'),
                                                         _label(100, 29, uid='town-xx:4')])
    assert missed == ['town-xx:2', 'town-xx:3'] and people.near_person(_ours(100, 6), placed) == 'town-xx:4'


def test_the_nearest_label_is_named():
    theirs = [_label(80, 6, uid='town-xx:80'), _label(110, 6, uid='town-xx:110'), _label(120, 6, uid='town-xx:120')]
    assert _near(STREET, theirs, _ours(100, 6)) == 'town-xx:110'


def test_streets_without_nodes_are_refused():
    way = _way(1, (0, 0), (300, 0))
    del way['nodes']
    with pytest.raises(ValueError, match='no node ids'):
        people.place({'elements': [way]}, [])


# ---- the export

ROW = {'label_id': '1', 'label_source': 'human', 'label_type': 'NoSidewalk', 'osm_way_id': '1', 'latitude': '1.5',
       'longitude': '2.5', 'correct': '', 'high_quality_user': 'true'}


def _export(path, *rows, columns=tuple(ROW)):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, columns, extrasaction='ignore')
        w.writeheader()
        w.writerows({**ROW, 'label_id': str(i + 1), **r} for i, r in enumerate(rows))
    return path


@pytest.mark.parametrize('correct, good, counts', [
    ('true', 'true', True), ('true', 'false', True), ('', 'true', True),
    ('', 'false', False), ('false', 'true', False), ('false', 'false', False), ('TRUE', 'false', True)])
def test_which_labels_count(tmp_path, correct, good, counts):
    got, n = people.read_export(_export(tmp_path / 'e.csv', {'correct': correct, 'high_quality_user': good}), CITY)
    assert [g['uid'] for g in got] == ['town-xx:1'] * counts and n['people'] == 1 and n['counted'] == counts


def test_other_types_ai_labels_and_labels_without_a_place_are_left_out(tmp_path):
    path = _export(tmp_path / 'e.csv', {'label_type': 'CurbRamp'}, {'label_source': 'ai'}, {'latitude': ''},
                   {'osm_way_id': ''}, {})
    got, n = people.read_export(path, CITY)
    assert got == [{'uid': 'town-xx:5', 'way': '1', 'lat': 1.5, 'lng': 2.5}]
    assert n == {'rows': 5, 'people': 3, 'counted': 3, 'no_place': 2}


def test_wrong_files_are_refused(tmp_path):
    def read(*a, city=CITY, **k):
        return people.read_export(_export(tmp_path / 'e.csv', *a, **k), city)
    with pytest.raises(ValueError, match='no column label_source'):
        read({}, columns=[c for c in ROW if c != 'label_source'])
    with pytest.raises(ValueError, match='town-xx:7 twice'):
        read({'label_id': '7'}, {'label_id': '7', 'label_type': 'CurbRamp'})
    with pytest.raises(ValueError, match='no labels'):
        read()
    for city in ('', None, 'a:b'):
        with pytest.raises(ValueError, match='bad city'):
            read({}, city=city)


# ---- in the command

def _scene_osm():
    _, streets, tags = frozen_scene()
    return {'elements': [{'type': 'way', 'id': k, 'tags': tags[k], 'nodes': [f'{a:.7f},{b:.7f}' for a, b in v],
                          'geometry': [{'lat': a, 'lon': b} for a, b in v]} for k, v in streets.items()]}


def test_it_only_holds_and_keeps_an_older_reason():
    base, lines = _emit_scene()
    held = next(p for p in base if p['hold'])                   # on the expressway
    sent = next(p for p in base if not p['hold'])
    theirs = [{'uid': f'town-xx:{i}', 'way': p['seg'], 'lat': p['lat'], 'lng': p['lng']} for i, p in enumerate((held, sent))]
    placed, missed = people.place(_scene_osm(), theirs)
    assert not missed
    on, on_lines = _emit_scene(people=placed)
    strip = lambda ps: [{k: v for k, v in p.items() if k not in ('hold', 'person_label')} for p in ps]     # noqa: E731
    assert strip(on) == strip(base) and len(on_lines) == len(lines)
    for a, b in zip(base, on):
        assert b['hold'] == (a['hold'] or (people.REASON if b['person_label'] else None))
    by = {(p['seg'], p['side'], p['s']): p for p in on}
    assert by[held['seg'], held['side'], held['s']]['hold'] == 'expressway'
    assert by[held['seg'], held['side'], held['s']]['person_label'] == 'town-xx:0'
    assert by[sent['seg'], sent['side'], sent['s']]['hold'] == people.REASON
    assert any(p['hold'] is None for p in on)
    assert _emit_scene(people=None) == (base, lines)            # off: the same labels and the same bytes


@pytest.fixture
def command(tmp_path, monkeypatch):
    """run(name, *flags) -> the output directory of the real main(), with the model stubbed out."""
    import emit_nosidewalk as cli
    records, _, _ = frozen_scene()
    run = tmp_path / 'src'
    run.mkdir()
    (run / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (run / 'manifest.json').write_text('{"imagery_source": "gsv"}')
    (run / 'area.geojson').write_text('{"type": "Polygon", "coordinates": [[[-95,42],[-94,42],[-94,43],[-95,42]]]}')
    (run / 'osm_streets.json').write_text(json.dumps(_scene_osm()))
    (tmp_path / 'heads.pt').write_bytes(b'x')
    sha = next(k for k, v in KNOWN_CHECKPOINTS.items() if v['label_type'] == NS)
    monkeypatch.setattr(cli, 'provenance_for_checkpoint', lambda *a, **k: provenance_for_checkpoint(sha, label_type=NS))
    monkeypatch.setattr(cli, 'settler', lambda *a: ng.Settler(lambda v: np.ones((1024, 1024), np.uint8), {1: 'Terrain'}))
    monkeypatch.setattr(cli, 'score_views', lambda plan, path, *a: path.write_text(
        'pano_id,seg,side,p\n' + ''.join(f"{v['pano_id']},{v['seg']},{v['side']},.9\n" for v in plan)) and set())

    def go(name, *flags):
        monkeypatch.setattr(sys, 'argv', ['emit', str(run), '--checkpoint', str(tmp_path / 'heads.pt'), '--segmenter', 'x',
                                          '--out', str(tmp_path / name), *flags])
        cli.main()
        return tmp_path / name
    return go


def _rows(out):
    with open(out / 'labels.csv', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def test_the_command(command, tmp_path):
    off = command('off')
    rows = _rows(off)
    p = next(r for r in rows if not r['hold'])
    path = _export(tmp_path / 'people.csv', {'label_id': '41', 'osm_way_id': p['seg'], 'latitude': p['lat'], 'longitude': p['lng']},
                   {'label_id': '42', 'osm_way_id': '404'})
    on = command('on', '--people-labels', str(path), '--people-city', CITY)
    more = _rows(on)
    assert 'person_label' not in rows[0] and [{k: v for k, v in r.items() if k not in ('hold', 'person_label')} for r in more] \
        == [{k: v for k, v in r.items() if k != 'hold'} for r in rows]
    newly = [r for a, r in zip(rows, more) if a['hold'] != r['hold']]
    assert newly and {(r['hold'], r['person_label']) for r in newly} == {(people.REASON, 'town-xx:41')}
    held = [d[registry.HOLD_KEY] for x in (on / 'results.jsonl').read_text().splitlines()
            for d in json.loads(x)['detections'] if registry.HOLD_KEY in d]
    assert held.count(people.REASON) == len(newly)
    a, b = (json.loads((o / 'manifest.json').read_text())['nosidewalk'] for o in (off, on))
    note = b.pop('people_labels')
    assert note.pop('sha256') and note == {'city': CITY, 'within_m': 25.0, 'people': 2, 'counted': 2, 'without_a_place': 0,
                                           'not_on_a_street_of_this_run': 1}
    assert b.pop('held_back')[people.REASON] == len(newly) and 'people_labels' not in a
    a.pop('held_back', None)
    assert a == b


@pytest.mark.parametrize('flags, why', [
    (['--people-labels', 'E'], 'go together'), (['--people-city', CITY], 'go together'),
    (['--people-labels', 'E', '--people-city', CITY], 'wrong city'),
    (['--people-labels', 'heads.pt', '--people-city', CITY], 'not a raw-labels export')])
def test_a_wrong_export_stops_the_command_before_it_writes(command, tmp_path, monkeypatch, flags, why):
    _export(tmp_path / 'E', {'osm_way_id': '404'})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match=why):
        command('bad', *flags)
    assert not (tmp_path / 'bad').exists()


def test_a_label_with_no_real_position_cannot_hide_its_neighbour(tmp_path):
    """Found in review: a `nan` latitude was read as a place, put on the street at no distance, and then won
    every "nearest" comparison on its side of the block, so the real label beside ours held nothing."""
    path = _export(tmp_path / 'raw.csv', {**ROW, 'label_id': '1', 'latitude': 'nan'}, {**ROW, 'label_id': '2', 'longitude': 'inf'},
                   {**ROW, 'label_id': '3'})
    good, n = people.read_export(path, CITY)
    assert [h['uid'] for h in good] == ['town-xx:3'] and n['no_place'] == 2
    lost = {'uid': 'town-xx:1', 'way': '1', 'lat': float('nan'), 'lng': F.to_latlng(100, -6)[1]}
    placed, missed = people.place({'elements': STREET}, [lost, _label(100, -6, uid='town-xx:3')])
    assert missed == ['town-xx:1'] and people.near_person(_ours(105, -6), placed) == 'town-xx:3'


def test_a_row_cut_short_is_refused_by_name(tmp_path):
    """A download that stopped half-way ends in a short row: say so, rather than die on it."""
    path = tmp_path / 'raw.csv'
    path.write_text(','.join(ROW) + '\n1,human,NoSidewalk,1,1.5,2.5,,true\n2,human,NoSidewalk,1,1.5\n', encoding='utf-8')
    with pytest.raises(ValueError, match='row 2 is cut short'):
        people.read_export(path, CITY)
