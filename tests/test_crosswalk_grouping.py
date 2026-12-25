"""One label per crosswalk (#210): scripts/crosswalk_grouping.py picks what the frozen study code
picked, and `send_to_ps.py --one-per-crossing` never lets grouped and ungrouped labels, or two
groupings, meet in one town. No network, no GPU."""
import gzip
import json
from pathlib import Path

import pytest

import crosswalk_gate as gate
import send_to_ps
from scripts import crosswalk_grouping as cg
from test_crosswalk_gate import CURB, PROD, _build, _line, _record, _write

FIXTURE = Path(__file__).parent / 'fixtures' / 'crosswalk_grouping_town.json.gz'
XW = [(0.50, 0.60, 0.90), (0.52, 0.61, 0.50), (0.75, 0.64, 0.40), (0.60, 0.61, 0.10)]


@pytest.mark.parametrize('second_view, golden', [(False, 'h'), (True, 'h5')])
def test_a_whole_town_gives_the_frozen_studys_picks(second_view, golden):
    """Harrisonburg: the picks the frozen study code made on the same file. A mismatch on another
    platform is a finding to report, not a list to regenerate."""
    town = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    nodes = [{'lat': a, 'lon': b} for a, b in town['nodes']]
    streets = {'elements': [{'type': 'way', 'tags': {'highway': c}, 'nodes': n,
                             'geometry': [nodes[i] for i in n]} for c, n in town['ways']]}
    rows, facts = cg.pick(town['panos'], town['dets'], streets, second_view)
    assert sorted(rows) == town[golden]
    assert facts['crossings'] == facts['on_street'] + facts['free'] == len(rows)


# --- a small run: six panos 11 m apart, driving north through one junction ------------------

def _way(run, **changes):
    way = {'type': 'way', 'id': 1, 'tags': {'highway': 'residential'}, 'nodes': [1, 2],
           'geometry': [{'lat': 44.04, 'lon': run['lng']}, {'lat': 44.06, 'lon': run['lng']}]}
    return {**way, **changes}


def _streets(path, *ways, **extra):
    lines = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    lat, lng = lines[0]['pano']['lat'], lines[0]['pano']['lng']
    box = [lng - .01, lat - .01, lng + .01, lat + .01]
    side = {'type': 'way', 'id': 2, 'tags': {'highway': 'residential'}, 'nodes': [3, 4, 5],
            'geometry': [{'lat': 44.0503, 'lon': lng + d} for d in (-.01, 0, .01)]}
    doc = {'elements': list(ways) or [_way({'lng': lng}), side], **extra}
    doc.setdefault('_query', {'bbox': box, 'highway': cg.position_check.STREET_HIGHWAY_RE})
    (path.parent / 'osm_streets.json').write_text(json.dumps(doc), encoding='utf-8')
    (path.parent / 'area.geojson').write_text(json.dumps({'type': 'Polygon', 'coordinates': [
        [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[1]]]]}), encoding='utf-8')


def _paint(path, dropped=()):
    """The paint gate: keeps everything but the (pano, index) pairs in `dropped`."""
    ids = [json.loads(s)['pano']['panorama_id'] for s in path.read_text(encoding='utf-8').splitlines()]
    _build(path, {(p, i): 0.001 for p in ids for i in range(3) if (p, i) not in dropped})


@pytest.fixture
def town(monkeypatch, tmp_path):
    """town(name, curb=...) -> a results file with its paint gate, streets and grouped gate."""
    def line(pid, curb=None):
        rec = _line(monkeypatch, pid, XW, curb)
        rec['pano']['camera_heading'] = 0.0
        rec['detections'].sort(key=lambda d: d.get('label_type') == 'Crosswalk')   # CurbRamp first
        return rec

    def make(name='xw', curb=None):
        lines = [line(f'G{i}', curb) for i in range(1, 7)]
        path = _write(tmp_path / 'runs' / name / 'results.jsonl', lines)
        _paint(path)
        _streets(path)
        cg.build(path, allow_source=True)
        assert len(_picks(path)) == 5               # of 18 the paint gate keeps
        return path
    make.line = line
    return make


def _picks(path):
    doc = json.loads(gate.gate_path_for(path, grouped=True).read_text(encoding='utf-8'))
    return {(p, r[1]) for p, e in doc['panos'].items() for r in e['dets'] if r[4]}


class Killed(BaseException):
    """The process dies: nothing after the POST runs."""


class Server:
    """What is live: Crosswalk labels as (pano, x)."""

    def __init__(self, monkeypatch):
        self.live, self.posts, self.die_after = [], [], None
        monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk', self.post)

    def post(self, payload, url, key=None):
        if self.die_after is not None and len(self.posts) >= self.die_after:
            raise Killed
        self.posts.append(payload)
        if payload['label_type'] == 'Crosswalk':
            pano = payload['pano']
            self.live += [(pano['pano_id'], lab['pano_x'] / pano['width']) for lab in payload['labels']]
        return type('Ok', (), {'status_code': 200, 'ok': True, 'text': ''})()

    def kill(self, path, after, **options):
        """A run that dies after `after` POSTs; the line in flight is settled by hand, as told."""
        self.die_after = len(self.posts) + after
        with pytest.raises(Killed):
            send_to_ps.process_jsonl_file(str(path), PROD, **options)
        self.die_after = None
        for sidecar in path.parent.glob('*.submitted'):
            sidecar.write_text(''.join(s for s in sidecar.read_text().splitlines(True) if '?' not in s))

    def holds_exactly(self, path):
        assert sorted((p, round(x, 3)) for p, x in self.live) == sorted(_picks(path))


@pytest.fixture
def server(monkeypatch):
    return Server(monkeypatch)


def _send(path, **options):
    send_to_ps.process_jsonl_file(str(path), PROD, **options)


def _refused(path, match, **options):
    with pytest.raises(ValueError, match=match):
        _send(path, **options)


GROUPED = {'one_per_crossing': True}


# --- the builder --------------------------------------------------------------------------

def test_the_builder_numbers_crosswalks_as_the_gate_does_and_sends_no_paint_rejected_label(
        town):
    """CurbRamp detections come first in these lines, so a number counted over the whole list
    would point at another detection. Dropping a pick in the paint gate moves the pick."""
    path = town(curb=CURB)
    assert {x for _, x in _picks(path)} <= {0.50, 0.52, 0.75}
    grouped = gate.gate_path_for(path, grouped=True)

    def keeps():
        return {(p, r[0]) for p, e in json.loads(grouped.read_text())['panos'].items()
                for r in e['dets'] if r[4]}
    lost = keeps()
    grouped.unlink()
    _paint(path, dropped=lost)
    doc = cg.build(path, allow_source=True)
    assert keeps() and not keeps() & lost
    assert doc['counts']['keep'] == doc['counts']['sendable_keep'] == len(keeps())


def test_the_builder_refuses_what_it_cannot_group(town):
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    grouped.unlink()
    with pytest.raises(ValueError, match='Mapillary only'):
        cg.build(path)
    for changes, extra, why in (({'nodes': None}, {}, 'nodes'),
                                ({'tags': {'highway': 'motorway'}}, {}, 'no street'),
                                ({}, {'_query': {'bbox': [0, 0, 1, 1]}}, 'outside the box'),
                                ({}, {'_query': {}}, 'which box')):
        lng = json.loads(path.read_text().splitlines()[0])['pano']['lng']
        _streets(path, _way({'lng': lng}, **changes), **extra)
        with pytest.raises(ValueError, match=why):
            cg.build(path, allow_source=True)
    _streets(path, remark='runtime error: Query timed out')
    with pytest.raises(SystemExit, match='timed out'):       # position_check's own check
        cg.build(path, allow_source=True, osm=path.parent / 'osm_streets.json')
    path.write_text(path.read_text() + path.read_text().splitlines(True)[0], newline='\n')
    with pytest.raises(ValueError, match='more than one line'):
        cg.build(path, allow_source=True)
    assert not grouped.exists()


def test_after_an_append_old_picks_stay_and_new_panos_send_nothing(town):
    path = town()
    old = _picks(path)
    body = path.read_text()
    path.write_text(body + ''.join(json.dumps(town.line(f'G{i}')) + '\n' for i in (30, 31)), newline='\n')
    _paint(path, dropped={('G30', 0)})
    for _ in range(2):                                       # and again on its own output
        doc = cg.build(path, allow_source=True)
        assert _picks(path) == old
        assert doc['grouping_build']['appended_not_sent'] == 5
    for change, why in (((lambda: _paint(path, dropped={('G1', 0), ('G30', 0)})), 'judges some'),
                        ((lambda: (path.write_text(body.replace('0.9', '0.8'), newline='\n'),
                                   _paint(path))), 'were changed')):
        change()
        with pytest.raises(ValueError, match=why):
            cg.build(path, allow_source=True)
    path.write_text(body, newline='\n')
    _paint(path)
    with pytest.raises(ValueError, match='were changed'):    # shorter than the file it covers
        cg.build(path, allow_source=True)


# --- the send -----------------------------------------------------------------------------

@pytest.mark.parametrize('curb', [None, CURB])
def test_only_the_picks_are_sent_and_recorded(town, server, curb):
    path = town(curb=curb)
    _send(path, **GROUPED)
    server.holds_exactly(path)
    entry = _record(path)['endpoints'][PROD]
    if curb:
        assert sum(len(p['labels']) for p in server.posts if p['label_type'] == 'CurbRamp') == 6
        assert 'crosswalk_gate' not in entry['types']['CurbRamp']
        entry = entry['types']['Crosswalk']
    assert entry['labels_submitted'] == len(server.live) == len(_picks(path))
    assert entry['crosswalk_gate']['rule'] == gate.GROUP_RULE
    assert entry['crosswalk_gate']['grouping'] == gate.rule_identity(False)['grouping']


def test_without_the_flag_a_grouped_file_changes_nothing(town, server, capsys):
    """A pin: the same payloads, record and output with and without the grouped file."""
    seen = []
    for name in ('a', 'b'):
        path = town(name)
        if name == 'b':
            gate.gate_path_for(path, grouped=True).unlink()
        capsys.readouterr()
        server.posts, server.live = [], []
        for record in path.parent.parent.glob('*/*.submission.json'):
            record.unlink()
        _send(path)
        record = _record(path)
        for k in ('first_submission_utc', 'last_submission_utc'):
            record['endpoints'][PROD].pop(k)
        seen.append((server.posts, record, capsys.readouterr().out.replace('runs/b', 'runs/a')))
    assert seen[0] == seen[1] and len(seen[0][0]) == 6


@pytest.mark.parametrize('curb', [None, CURB])
@pytest.mark.parametrize('after', [0, 3])
def test_a_killed_grouped_run_resumes_only_grouped(town, server, curb, after):
    """Killed after its record entry was written, with no line counted yet."""
    path = town(curb=curb)
    server.kill(path, after, **GROUPED)
    live = list(server.live)
    _refused(path, 'send gate')                                   # ungrouped, through the paint gate
    _refused(path, 'send gate', no_crosswalk_gate=True)
    grouped = gate.gate_path_for(path, grouped=True)
    mine = grouped.read_text()
    grouped.unlink()
    cg.build(path, need_second_view=True, allow_source=True)      # another rule
    _refused(path, 'send gate', **GROUPED)
    doc = json.loads(mine)
    row = doc['panos']['G6']['dets'][0]
    row[4] = not row[4]
    grouped.write_text(json.dumps(doc))                           # the same rule, another pick
    _refused(path, 'other crosswalk detections', **GROUPED)
    assert server.live == live
    grouped.write_text(mine)
    _send(path, **GROUPED)
    server.holds_exactly(path)


@pytest.mark.parametrize('curb', [None, CURB])
def test_a_run_killed_before_its_entry_sent_nothing(town, server, monkeypatch, curb):
    path = town(curb=curb)
    write = send_to_ps.write_submission_record

    def die(*a, **k):
        raise Killed
    monkeypatch.setattr(send_to_ps, 'write_submission_record', die)
    with pytest.raises(Killed):
        _send(path, **GROUPED)
    assert server.posts == []

    def full_disk(*a, **k):
        raise send_to_ps.RecordNotWritten('', OSError('disk full'))
    monkeypatch.setattr(send_to_ps, 'write_submission_record', full_disk)
    _refused(path, 'nothing was sent', **GROUPED)
    assert server.posts == []
    monkeypatch.setattr(send_to_ps, 'write_submission_record', write)
    _send(path, **GROUPED)
    server.holds_exactly(path)


@pytest.mark.parametrize('curb', [None, CURB])
@pytest.mark.parametrize('killed', [True, False])
def test_a_started_ungrouped_campaign_never_goes_on_grouped(town, server, curb, killed):
    """Killed, its lines are in the sidecar and in no record; stopped by --limit, in both."""
    path = town(curb=curb)
    if killed:
        server.kill(path, 3)
        assert not Path(f'{path}.submission.json').exists()
    else:
        _send(path, limit=2)
    live = list(server.live)
    _refused(path, 'twice' if killed else 'send gate', **GROUPED)
    assert server.live == live
    _send(path)                                                   # the way it started: fine
    assert len(server.live) == len(set(server.live)) == 18


def test_an_append_never_adds_a_second_label(town, server):
    """After a kill and after a complete campaign: the grouped file must be built again, and then
    the appended panos go out empty."""
    path = town()
    server.kill(path, 3, **GROUPED)
    picks = _picks(path)
    for new in ('G30', 'G31'):
        with path.open('a', newline='\n') as f:
            f.write(json.dumps(town.line(new)) + '\n')
        _refused(path, 'different version', **GROUPED)            # both gates are stale
        _paint(path)
        _refused(path, 'different version', **GROUPED)
        _refused(path, 'send gate')
        cg.build(path, allow_source=True)
        _send(path, **GROUPED)
        assert _picks(path) == picks
        server.holds_exactly(path)
        assert [len(p['labels']) for p in server.posts if p['pano']['pano_id'] == new] == [0]


@pytest.mark.parametrize('first, second, curb', [
    ({}, GROUPED, None), (GROUPED, {}, None), ({}, GROUPED, CURB), (GROUPED, {}, CURB)])
def test_a_town_with_the_other_kind_of_labels_is_refused(town, server, first, second, curb):
    """Another run of the same server sent Crosswalk the other way, even one killed half-way."""
    one, two = town('one', curb), town('two')
    if first:
        server.kill(one, 0, **first)
    else:
        _send(one, **first)
    live = list(server.live)
    _refused(two, 'label crosswalks twice', **second)
    assert server.live == live
    _send(two, **first)                                           # the same way is not refused
    send_to_ps.process_jsonl_file(str(two), PROD.replace('ps.', 'other.'), dry_run=True, **second)


def test_a_stale_or_mismatched_grouped_file_is_refused(town, server):
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    _refused(path, 'uses 0.5', min_confidence=0.5, **GROUPED)     # built at 0.23
    _refused(path, 'no-crosswalk-gate', no_crosswalk_gate=True, **GROUPED)
    doc = json.loads(grouped.read_text())
    doc['grouping']['settings'] = {**doc['grouping']['settings'], 'tau': 0.5}
    good, bad = grouped.read_text(), json.dumps(doc)
    grouped.write_text(bad)
    _refused(path, 'another rule', **GROUPED)
    grouped.write_text(good)
    _paint(path, dropped={('G1', 0)})
    _refused(path, 'was not built from', **GROUPED)
    grouped.unlink()
    for dry_run in (False, True):                                 # a dry run previews nothing else
        _refused(path, 'crosswalk_grouped_gate.json missing', dry_run=dry_run, **GROUPED)
    gate.gate_path_for(path).rename(grouped)                      # a paint gate is not a grouping
    _refused(path, 'another rule', **GROUPED)
    assert server.posts == []


def test_a_file_without_crosswalks_is_refused_under_the_flag(server, monkeypatch, tmp_path):
    line = _line(monkeypatch, 'G1', XW, CURB)
    line['detections'] = [d for d in line['detections'] if d.get('label_type') == 'CurbRamp']
    for key in ('label_types', 'models'):
        line.pop(key, None)
    path = _write(tmp_path / 'runs' / 'cr' / 'results.jsonl', [line])
    assert send_to_ps.file_label_types(path) == ['CurbRamp']
    _refused(path, 'holds no Crosswalk', **GROUPED)
    assert server.posts == []
