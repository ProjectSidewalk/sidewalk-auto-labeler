"""One label per crosswalk (#210): scripts/crosswalk_grouping.py picks what the frozen study code
picked, and `send_to_ps.py --one-per-crossing` never lets grouped and ungrouped labels, or two
groupings, meet in one town. No network, no GPU."""
import gzip
import inspect
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

import crosswalk_gate as gate
import send_to_ps
from detectors import checkpoints as ck
from detectors.registry import spec_for
from scripts import crosswalk_grouping as cg
from test_crosswalk_gate import CURB, PROD, XW_PROV, _build, _line, _record, _write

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
    assert facts['marks'] == (
        {'sent': 575, 'no_crossing': 742, 'one_view': 35, 'same_crossing': 6905} if second_view else
        {'sent': 605, 'no_crossing': 742, 'one_view': 0, 'same_crossing': 6910})
    assert sum(facts['marks'].values()) == len(town['dets'])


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
            _send(path, **options)
        self.die_after = None
        for sidecar in path.parent.glob('*.submitted'):
            sidecar.write_text(''.join(s for s in sidecar.read_text().splitlines(True) if '?' not in s))

    def holds_exactly(self, path):
        assert sorted((p, round(x, 3)) for p, x in self.live) == sorted(_picks(path))


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr(send_to_ps.curb_ramp_model_guard, 'CHECKOUT_RUNS', tmp_path / 'runs')
    monkeypatch.chdir(tmp_path)                    # neither this checkout's runs/ nor cwd's
    return Server(monkeypatch)


def _send(path, url=PROD, beside=False, **options):
    """An ungrouped send is refused beside a grouped file, so that file is moved away for its length,
    as an operator would, unless `beside`."""
    grouped = gate.gate_path_for(path, grouped=True)
    hide = not options.get('one_per_crossing') and not beside and grouped.exists()
    if hide:
        grouped.rename(f'{grouped}.away')
    try:
        send_to_ps.process_jsonl_file(str(path), url, **options)
    finally:
        if hide:
            Path(f'{grouped}.away').rename(grouped)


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
                                ({'nodes': [], 'geometry': []}, {}, 'nodes'),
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


def test_a_detection_the_send_drops_is_never_a_pick(town):
    """One on the vehicle, kept by the paint gate: picked, its crosswalk would get no label."""
    path = town()
    lines = [json.loads(s) for s in path.read_text().splitlines()]
    for line in lines:
        line['detections'][0]['y_normalized'] = 0.8          # the strongest one, at x 0.50
    _write(path, lines)
    _paint(path)
    gate.gate_path_for(path, grouped=True).unlink()
    cg.build(path, allow_source=True)
    assert _picks(path) and 0.50 not in {x for _, x in _picks(path)}


# --- every mark is accounted for, at the model's own cut-off --------------------------------

NEWER = 'b' * 64            # another crosswalk checkpoint, whose cut-off is 0.10


def _by(path, sha, only=None):
    """The run as if checkpoint `sha` had made it (or only the lines in `only`)."""
    lines = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    for n, line in enumerate(lines):
        if only is None or n in only:
            for holder in (line, line['models']['Crosswalk']):
                if 'model_id' in holder:
                    holder.update(model_id=f'rampnet-crosswalk@{sha[:12]}', model_revision=f'sha256:{sha}')
    _write(path, lines)
    gate.gate_path_for(path, grouped=True).unlink(missing_ok=True)


def _paint_at(path, floor, no_pixels=(), no_paint=(('G1', 1),)):
    """The paint gate at any cut-off, keeping all but the (pano, index) pairs in `no_paint`."""
    records = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    seen = {r['pano']['panorama_id']: {
        'no_pixels': 'failure: timeout' if r['pano']['panorama_id'] in no_pixels else None,
        'seg_dist': {i: None if (r['pano']['panorama_id'], i) in no_paint else 0.001
                     for i, _ in gate.candidates(r, floor)}} for r in records}
    gate.write_gate(gate.gate_path_for(path),
                    gate.build_gate(path, records, seen, floor, gate.SEGMENTER_REVISION))


def _marks(path):
    doc = json.loads(gate.gate_path_for(path, grouped=True).read_text(encoding='utf-8'))
    return {why: n for why, n in doc['grouping_build']['marks'].items() if n}


def test_a_gate_not_at_the_models_own_cut_off_is_refused(town, server, monkeypatch):
    """A gate built at production's 0.23 for a model whose cut-off is 0.10: the marks between the
    two used to be dropped without a word."""
    monkeypatch.setitem(ck.KNOWN_CHECKPOINTS, NEWER, {
        **ck.KNOWN_CHECKPOINTS[XW_PROV['model_revision'][7:]], 'name': 'newer', 'cut_off': 0.10})
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    _by(path, NEWER)
    _paint(path)
    with pytest.raises(ValueError, match=r'at confidence 0.23, but the cut-off of '
                                         r'rampnet-crosswalk@b{12} is 0.1\b.*--min-confidence 0.1$'):
        cg.build(path, allow_source=True)
    _paint_at(path, 0.05)                                    # lower: marks under the cut-off would vote
    with pytest.raises(ValueError, match='at confidence 0.05'):
        cg.build(path, allow_source=True)
    assert not grouped.exists()
    _paint_at(path, 0.10)
    doc = cg.build(path, allow_source=True)
    assert 'under_cut_off' not in _marks(path) and doc['counts']['sendable'] == 24     # not 18
    _refused(path, 'built at confidence 0.1, but this send uses 0.23.*--min-confidence 0.1', **GROUPED)
    _send(path, min_confidence=0.10, **GROUPED)
    server.holds_exactly(path)


def test_a_run_without_one_known_cut_off_is_refused(town, monkeypatch):
    path = town()
    _by(path, NEWER)
    _paint(path)
    with pytest.raises(ValueError, match=r'no confidence cut-off is known for rampnet-crosswalk@bbb.*sha256:b{64}'):
        cg.build(path, allow_source=True)
    monkeypatch.setitem(ck.KNOWN_CHECKPOINTS, NEWER, {'label_type': 'Crosswalk', 'cut_off': 0.23})
    _by(path, XW_PROV['model_revision'][7:], only={2})
    _paint(path)
    with pytest.raises(ValueError, match='2 models'):        # even at one cut-off
        cg.build(path, allow_source=True)
    ramps = [json.loads(s) for s in path.read_text().splitlines()]
    for line in ramps:
        line.update(label_types=['CurbRamp'], label_type='CurbRamp', detections=[])
    _write(path, ramps)
    _paint(path)
    with pytest.raises(ValueError, match='no Crosswalk detector ran'):
        cg.build(path, allow_source=True)


def test_the_released_models_cut_off_is_the_one_the_send_uses():
    cuts = [k['cut_off'] for k in ck.KNOWN_CHECKPOINTS.values() if k['label_type'] == 'Crosswalk']
    assert cuts == [spec_for('Crosswalk').operational_confidence] == [0.23]
    assert ck.cut_off_for(None) is None


def test_every_mark_is_counted_once_with_its_reason(town, capsys):
    """24 detections: one on the vehicle (and without paint: one reason each), one too far, one
    without paint, three on a pano without
    pixels (its weak one is under the cut-off first), and six under the cut-off."""
    path = town()
    lines = [json.loads(s) for s in path.read_text().splitlines()]
    lines[1]['detections'][0]['y_normalized'] = 0.8
    lines[2]['detections'][0]['y_normalized'] = 0.51
    _write(path, lines)
    _paint_at(path, 0.23, no_pixels=('G6',), no_paint={('G1', 1), ('G2', 0)})
    gate.gate_path_for(path, grouped=True).unlink()
    cg.main([str(path), '--allow-source'])
    marks = _marks(path)
    assert sum(marks.values()) == 24 and marks['sent'] == len(_picks(path))
    assert {k: marks[k] for k in ('under_cut_off', 'on_vehicle', 'too_far', 'no_paint', 'no_pixels')} == {
        'under_cut_off': 6, 'on_vehicle': 1, 'too_far': 1, 'no_paint': 1, 'no_pixels': 3}
    out = capsys.readouterr().out
    assert 'Every Crosswalk detection in the file (24)' in out
    assert all(text in out for text in cg.DROPPED.values())


def test_a_held_detection_is_never_a_pick(town, server):
    """send_to_ps never sends a detection marked `hold` (#220), so picking one would lose its crossing."""
    path = town()
    first, lines = _picks(path), [json.loads(s) for s in path.read_text().splitlines()]
    for rec in lines:
        for d in rec['detections']:
            if (rec['pano']['panorama_id'], d['x_normalized']) in first:
                d['hold'] = 'made up'
    _write(path, lines)
    _paint(path)
    gate.gate_path_for(path, grouped=True).unlink()
    cg.build(path, allow_source=True)
    marks, again = _marks(path), _picks(path)
    assert marks['held'] == len(first) and again and not set(again) & set(first)
    _send(path, **GROUPED)
    assert len(server.live) == marks['sent'] == len(again)


def test_an_append_is_counted_too(town):
    path = town()
    before = _marks(path)
    with path.open('a', newline='\n') as f:
        f.write(json.dumps(town.line('G30')) + '\n')
    _paint(path, dropped={('G30', 0)})
    for _ in range(2):                                       # and again on its own output
        cg.build(path, allow_source=True)
        assert _marks(path) == {**before, 'under_cut_off': 7, 'no_paint': 1, 'appended': 2}


def test_an_older_grouped_file_without_counts_is_not_carried_on(town):
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    doc = json.loads(grouped.read_text())
    del doc['grouping_build']['marks']
    grouped.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='older version'):
        cg.build(path, allow_source=True)


def test_crossings_that_share_or_lose_a_mark_stop_the_build(town, monkeypatch):
    """What a later step that joins crossings could get wrong; and one that gets it right."""
    path = town()
    before, group = _marks(path), cg.group
    grouped = gate.gate_path_for(path, grouped=True)
    grouped.unlink()

    def join(town_, streets):
        a, b, *rest = group(town_, streets)
        return [{**a, 'dets': [*a['dets'], *b['dets']]}, *rest]
    monkeypatch.setattr(cg, 'group', lambda *a: (s := group(*a)) + [s[0]])
    with pytest.raises(ValueError, match='more than one crossing'):
        cg.build(path, allow_source=True)
    pick = cg.pick
    monkeypatch.setattr(cg, 'group', join)
    cg.build(path, allow_source=True)
    after = _marks(path)
    assert after['sent'] == before['sent'] - 1
    assert after['same_crossing'] == before['same_crossing'] + 1
    grouped.unlink()

    def lossy(*a, **k):
        rows, facts = pick(*a, **k)
        facts['marks']['same_crossing'] -= 1
        return rows, facts
    monkeypatch.setattr(cg, 'pick', lossy)
    with pytest.raises(ValueError, match='do not add up'):
        cg.build(path, allow_source=True)
    assert not grouped.exists()


def test_malformed_files_are_refused_by_name(town):
    path = town()
    paint = gate.gate_path_for(path)
    good = json.loads(paint.read_text())
    for file, text in ((paint, '[]'), (paint, '{}'), (paint, None), (path, '')):
        before = file.read_text()
        file.unlink()
        file.mkdir() if text is None else file.write_text(text)
        with pytest.raises(SystemExit, match=file.name):
            cg.main([str(path), '--allow-source'])
        file.rmdir() if text is None else file.unlink()
        file.write_text(before, newline='\n')
    paint.write_text(json.dumps({**good, 'grouping': {'second_view': None}}))   # a stray key
    raw = path.read_bytes()
    loaded = gate.load_for_send(path, gate.file_digest(path)[0], len(raw), good['min_confidence'])
    assert 'grouping' not in loaded.identity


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


def test_another_street_file_is_refused_when_the_picks_are_carried_over(town):
    path = town()
    grouped, streets = gate.gate_path_for(path, grouped=True), path.parent / 'osm_streets.json'
    before = grouped.read_text()
    with pytest.raises(SystemExit, match='--osm would change nothing.*crosswalk_grouped_gate.json'):
        cg.main([str(path), '--allow-source', '--osm', str(streets)])
    assert grouped.read_text() == before
    grouped.unlink()
    cg.main([str(path), '--allow-source', '--osm', str(streets)])


def test_old_picks_are_not_carried_into_another_rule(town):
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    good = grouped.read_text()
    with pytest.raises(ValueError, match='other settings'):
        cg.build(path, need_second_view=True, allow_source=True)
    for key, value in (('rule', 'older'), ('min_confidence', 0.5)):
        grouped.write_text(json.dumps({**json.loads(good), key: value}))
        with pytest.raises(ValueError, match='other settings'):
            cg.build(path, allow_source=True)
    path.write_text(path.read_text().rstrip('\n'), newline='\n')     # its last line, unfinished
    grouped.unlink()
    _paint(path)
    cg.build(path, allow_source=True)
    path.write_text(path.read_text() + ' \n', newline='\n')
    _paint(path)
    with pytest.raises(ValueError, match='were changed'):
        cg.build(path, allow_source=True)


# --- the send -----------------------------------------------------------------------------

@pytest.mark.parametrize('curb', [None, CURB])
def test_only_the_picks_are_sent_and_recorded(town, server, curb):
    path = town(curb=curb)
    _send(path, dry_run=True, **GROUPED)
    assert not Path(f'{path}.submission.json').exists()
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


@pytest.mark.parametrize('curb', [None, CURB])
@pytest.mark.parametrize('after', [0, 3])
def test_a_killed_grouped_run_resumes_only_grouped(town, server, curb, after):
    """Killed after its record entry was written, with no line counted yet."""
    path = town(curb=curb)
    server.kill(path, after, **GROUPED)
    live = list(server.live)
    _refused(path, 'send gate', ignore_guard=True)                # ungrouped, through the paint gate
    _refused(path, 'send gate', no_crosswalk_gate=True)
    grouped = gate.gate_path_for(path, grouped=True)
    mine = grouped.read_text()
    grouped.unlink()
    cg.build(path, need_second_view=True, allow_source=True)      # another rule
    _refused(path, 'h1 .segmenter.*h1 with --second-view', **GROUPED)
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
    for ignore_guard in (False, True):
        _refused(path, 'twice' if killed else 'send gate', ignore_guard=ignore_guard, **GROUPED)
    assert server.live == live
    if killed:                # no record says how the sent lines went, and a grouped file is there
        _refused(path, 'move crosswalk_grouped_gate.json away', beside=True)
        gate.gate_path_for(path, grouped=True).unlink()
    _send(path)                                                   # the way it started: fine
    assert len(server.live) == len(set(server.live)) == 18


def test_an_append_never_adds_a_second_label(town, server):
    """After a kill and after a complete campaign: the grouped file must be built again, and then
    the appended panos go out empty."""
    path = town()
    server.kill(path, 3, **GROUPED)
    assert gate.started_campaigns(path) == {PROD: 6}          # bound, though no line is counted yet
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


def test_a_rebuilt_grouping_cannot_change_an_appended_line_in_flight(town, server):
    """The entry is written before every flagged run's first POST, so it covers the append."""
    path = town()
    _send(path, **GROUPED)
    with path.open('a', newline='\n') as f:
        f.write(json.dumps(town.line('G30')) + '\n')
    _paint(path)
    doc = cg.build(path, allow_source=True)
    server.kill(path, 0, **GROUPED)
    doc['panos']['G30']['dets'][0][4] = True
    gate.gate_path_for(path, grouped=True).write_text(json.dumps(doc))
    _refused(path, 'other crosswalk detections', **GROUPED)


@pytest.mark.parametrize('curb', [None, CURB])
@pytest.mark.parametrize('first, second', [({}, GROUPED), (GROUPED, {}), (GROUPED, GROUPED)])
@pytest.mark.parametrize('killed', [True, False])
def test_a_grouped_campaign_refuses_company(town, server, capsys, first, second, curb, killed):
    """Another run sent this server Crosswalk labels, finished or killed half-way: an ungrouped
    one killed so early has a sidecar and no record."""
    one, two = town('one', curb), town('two')
    server.kill(one, 3, **first) if killed else _send(one, **first)
    live = list(server.live)
    _send(two, dry_run=True, **second)
    assert 'crosswalk): a real run would REFUSE' in capsys.readouterr().out
    _refused(two, 'no submission record' if killed and not first else 'twice', **second)
    assert server.live == live
    if not killed:                                 # another server is another town
        _send(two, PROD.replace('ps.', 'other.'), **second)
    elif not first:                                # another results file in the same directory
        for sidecar in one.parent.glob('*.submitted'):
            sidecar.rename(two.parent / sidecar.name.replace('results', 'older'))
        _refused(two, 'two/older', **GROUPED)
        _send(two, ignore_guard=True, **GROUPED)


@pytest.mark.parametrize('linked, cwd, given', [
    ('', '.', 'runs/two/results.jsonl'), ('', 'runs', 'two/results.jsonl'),
    ('', 'runs/two', 'results.jsonl'), ('', 'runs/two', '../two/results.jsonl'),
    ('', '.', 'runs/one/../two/results.jsonl'), ('runs/two', '.', 'runs/two/results.jsonl'),
    ('runs/two', 'runs/two', 'results.jsonl'), ('runs/two', '.', 'far/results.jsonl'),
    ('runs/one', 'runs/two', 'results.jsonl'), ('runs', '.', 'runs/two/results.jsonl'),
    ('runs', 'runs/two', 'results.jsonl'), ('runs', '.', 'far/two/results.jsonl'),
    ('Runs', '.', 'Runs/two/results.jsonl'), ('Runs', 'Runs/two', 'results.jsonl'),
    ('runs/two/results.jsonl', '.', 'runs/two/results.jsonl'),
    ('runs/two/results.jsonl', 'runs/two', 'results.jsonl')])
def test_siblings_are_seen_however_the_file_is_named(
        town, server, tmp_path, monkeypatch, linked, cwd, given):
    """`linked` is a symlink to tmp_path/far, or runs/ under another case; `cwd` is where the
    command runs."""
    one = town('one')
    town('two')
    if linked == 'Runs':
        one = one.relative_to(tmp_path / 'runs')
        (tmp_path / 'runs').rename(tmp_path / 'Runs')
        one = tmp_path / 'Runs' / one
    elif linked:
        (tmp_path / linked).rename(tmp_path / 'far')
        (tmp_path / linked).symlink_to(tmp_path / 'far')
    if given.lower().startswith('runs') or linked == 'Runs':    # this code is in another checkout
        monkeypatch.setattr(send_to_ps.curb_ramp_model_guard, 'CHECKOUT_RUNS', tmp_path / 'none')
    monkeypatch.chdir(tmp_path / cwd)
    server.kill(one, 3)
    _refused(given, 'one/.*no submission record', **GROUPED)
    gate.gate_path_for(one, grouped=True).unlink()      # or its ungrouped run could not go on
    _send(one)
    cg.build(one, allow_source=True)
    _refused(given, 'one/.*twice', **GROUPED)
    for path in one.parent.glob('*.subm*'):
        path.unlink()
    server.kill(one, 0, **GROUPED)
    _refused(given, 'one/.*twice')


def test_a_refusal_and_its_override_name_every_neighbour(town, server, capsys):
    """One flag passes them all, so an operator has to see them all: a killed run, an unreadable
    record and a finished campaign."""
    killed, broken, done, mine = (town(n) for n in ('aaa', 'mmm', 'zzz', 'two'))
    server.kill(killed, 3)
    Path(f'{broken}.submission.json').write_text('{')
    _send(done)
    names = 'aaa/results.jsonl.submitted', 'mmm/results.jsonl.sub', 'zzz/results.jsonl.submission.json'
    with pytest.raises(ValueError) as refusal:
        _send(mine, **GROUPED)
    assert all(name in str(refusal.value) for name in names)
    assert 'starts a fresh record' not in str(refusal.value)       # advice for a file's own record
    capsys.readouterr()
    _send(mine, ignore_guard=True, **GROUPED)
    warning, = [s for s in capsys.readouterr().out.splitlines() if 'label crosswalks twice' in s]
    assert all(name in warning for name in names)


@pytest.mark.parametrize('url', [
    'http://ps.example/ai/submitLabelsOnPano', 'https://PS.example.:443/ai/submitLabelsOnPano/',
    'https://ps.example//ai/submitLabelsOnPano?x=1'])
def test_a_server_is_its_host_however_the_url_is_written(town, server, url):
    one, two = town('one'), town('two')
    for first, second in (({}, GROUPED), (GROUPED, {})):
        _send(one, **first)
        for path in (two, one):                    # a neighbour, and the file itself
            Path(f'{one}.submitted').unlink(missing_ok=True)
            live = len(server.live)
            with pytest.raises(ValueError, match='one/results.*twice'):
                _send(path, url, **second)
            assert len(server.live) == live
        Path(f'{one}.submission.json').unlink()


def test_a_file_is_not_its_own_neighbour_under_another_spelling(town, server, tmp_path):
    path = town()
    other = tmp_path / 'RUNS' / 'XW' / 'results.jsonl'
    if not other.exists():
        pytest.skip('case-sensitive disk')
    _send(path, limit=2, **GROUPED)
    _send(other, **GROUPED)
    server.holds_exactly(path)


@pytest.mark.parametrize('suffix', ['submitted', 'submission.json'])
def test_a_hard_link_to_the_files_own_state_is_not_a_neighbour(town, server, tmp_path, suffix):
    """The same rule on any disk. `zzz` sorts last, so the search returns that name."""
    path = town()
    _send(path, limit=2, **GROUPED)
    (tmp_path / 'runs' / 'zzz').mkdir()
    os.link(f'{path}.{suffix}', tmp_path / 'runs' / 'zzz' / f'results.jsonl.{suffix}')
    _send(path, **GROUPED)
    server.holds_exactly(path)


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='needs a folder it cannot list')
def test_a_run_folder_that_cannot_be_listed_stops_a_grouped_send(town, server, tmp_path, capsys):
    path, killed, shut = town(), town('zzz'), tmp_path / 'runs' / 'shut'
    Path(f'{killed}.submitted').write_text('1\n')
    shut.mkdir(mode=0)
    try:
        _refused(path, r'runs/shut cannot be read.*zzz/results.jsonl.submitted holds.*overrides all of it \(2\)',
                 **GROUPED)
        assert server.posts == []
        _send(path, ignore_guard=True, **GROUPED)
    finally:
        shut.chmod(0o700)
    assert 'runs/shut cannot be read' in capsys.readouterr().out
    server.holds_exactly(path)


def test_a_symlinked_files_own_storage_is_searched_too(town, server, tmp_path):
    """Sent under its other name, the same file has another sidecar and another record."""
    path = town()
    (tmp_path / 'far').mkdir()
    path.rename(tmp_path / 'far' / 'results.jsonl')
    path.symlink_to(tmp_path / 'far' / 'results.jsonl')
    (tmp_path / 'far' / 'results.jsonl.submitted').write_text('1\n')
    _refused(path, 'far/results.jsonl.submitted', **GROUPED)
    (tmp_path / 'far' / 'results.jsonl.submission.json').write_text('{')
    _refused(path, 'far/results.jsonl.submission.json.*cannot be read', **GROUPED)
    _send(path)


def test_only_unrecorded_crosswalk_lines_stop_a_grouped_send(town, server):
    """A resume killed after its record was written also leaves lines nothing counts."""
    one, two = town('one'), town('two')
    other = PROD.replace('ps.', 'other.')
    _send(one, other, limit=2)
    assert send_to_ps.unrecorded_sidecars(two) == []
    (two.parent / 'older.jsonl.submission.json').write_text(json.dumps(_record(one)))
    sidecar = Path(f'{one}.submitted')
    held = sidecar.read_text()
    sidecar.rename(f'{one}.type-CurbRamp.submitted').write_text('1\n')      # no crosswalk labels
    assert send_to_ps.unrecorded_sidecars(two) == []
    for more in ('3?\n', '3\n'):                    # in flight, or landed
        sidecar.write_text(held + more)
        _refused(two, 'one/results.jsonl.submitted', **GROUPED)
    three = town('three')
    server.kill(three, 0, ignore_guard=True, **GROUPED)
    # Its own grouped file is the first refusal; with that file away, the neighbour's is next.
    _refused(one, 'move crosswalk_grouped_gate.json away', ignore_guard=True, beside=True)
    gate.gate_path_for(one, grouped=True).unlink()
    _refused(one, 'three/results.*twice', ignore_guard=True)  # that flag says whose line 3 is, only
    Path(f'{three}.submission.json').unlink()
    ramps = [json.loads(s) for s in one.read_text().splitlines()]
    for line in ramps:
        line['detections'] = []
        line['label_type'] = 'CurbRamp'
        for key in ('label_types', 'models'):
            line.pop(key, None)
    one.write_text(''.join(json.dumps(line) + '\n' for line in ramps))
    assert send_to_ps.file_label_types(one) == ['CurbRamp']
    assert send_to_ps.unrecorded_sidecars(two) == []
    for path in (sidecar, Path(f'{one}.submission.json')):
        path.unlink()
    _refused(one, 'holds no Crosswalk', **GROUPED)
    _send(one)                                     # a CurbRamp campaign is no company
    _send(two, **GROUPED)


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


@pytest.mark.parametrize('curb', [None, CURB])
def test_a_grouped_campaign_whose_record_is_lost_never_goes_on_ungrouped(town, server, curb):
    """Sent lines that no record counts, beside a grouped file: an ungrouped run killed before its
    record, or a grouped one whose record was lost. The second must not go on ungrouped (found in
    review, 2026-12-27: it put 11 labels where the grouping picked 5)."""
    path = town(curb=curb)
    server.kill(path, 3, **GROUPED)
    record = Path(f'{path}.submission.json')
    kept = record.read_text()
    record.unlink()
    live = list(server.live)
    _refused(path, 'restore', **GROUPED)                          # names the way out, too
    for options in ({}, {'ignore_guard': True}, {'no_crosswalk_gate': True}):
        _refused(path, 'crosswalk_grouped_gate.json.*restore', beside=True, **options)
    _send(path, dry_run=True, beside=True)                                     # a dry run only says so
    assert server.live == live
    record.write_text(kept)
    _send(path, **GROUPED)
    server.holds_exactly(path)


@pytest.mark.parametrize('curb', [None, CURB])
@pytest.mark.parametrize('elsewhere', [{}, GROUPED])
def test_a_lost_entry_is_not_covered_for_by_another_servers(town, server, curb, elsewhere):
    """The record knows a test server only: its entry for this one was lost (`git restore`). That a
    campaign went to the test server, either way, says nothing about the lines sent here."""
    path = town(curb=curb)
    _send(path, PROD.replace('ps.', 'pstest.'), **elsewhere)
    for sidecar in path.parent.glob('*.submitted'):
        sidecar.rename(f'{sidecar}.test')
    record = Path(f'{path}.submission.json')
    before = record.read_text()
    server.live.clear()
    server.kill(path, 3, **GROUPED)
    kept, live = record.read_text(), list(server.live)
    assert live
    record.write_text(before)
    _refused(path, 'pstest.example')                              # main's own question, whose lines
    for options in ({}, {'no_crosswalk_gate': True}):
        _refused(path, r'crosswalk_grouped_gate.json lies beside.*sent to https://ps.*restore',
                 ignore_guard=True, beside=True, **options)
    _refused(path, 'not recorded as sent to https://ps', ignore_guard=True, **GROUPED)
    assert server.live == live
    record.write_text(kept)
    _send(path, ignore_guard=True, **GROUPED)                     # the flag says: these lines went here
    server.holds_exactly(path)


def test_an_entry_that_counts_no_line_yet_still_binds_the_host(town, server):
    path = town()
    server.kill(path, 3, **GROUPED)
    assert _record(path)['endpoints'][PROD]['submitted_lines'] == 0
    with pytest.raises(ValueError, match='same host, ps.example'):
        send_to_ps.process_jsonl_file(str(path), PROD.replace('https', 'http'), ignore_guard=True)


@pytest.mark.parametrize('record', [
    {'label_types': ['Crosswalk', 'CurbRamp'],
     'endpoints': {'http://ps.example/x': {'submitted_lines': 2, 'types': {'CurbRamp': {'submitted_lines': 2}}}}},
    {'endpoints': {'http://ps.example/x': {'submitted_lines': 2}}}])      # a CurbRamp campaign
def test_curb_ramps_sent_to_the_host_bind_nothing(town, server, record):
    path = town()
    Path(f'{path}.submission.json').write_text(json.dumps(record))
    _send(path, **GROUPED)
    server.holds_exactly(path)


@pytest.mark.parametrize('curb', [None, CURB])
@pytest.mark.parametrize('sidecar', ['kept', 'aside'])
@pytest.mark.parametrize('first, second', [({}, GROUPED), (GROUPED, {})])
@pytest.mark.parametrize('url', ['http://ps.example/ai/submitLabelsOnPano',
                                 'https://PS.example:8443/ai/submitLabelsOnPano'])
def test_no_option_mixes_groupings_of_one_file_on_one_host(
        town, server, capsys, url, first, second, sidecar, curb):
    """However the host is written; two servers on one machine count as one."""
    path = town(curb=curb)
    _send(path, limit=3, **first)
    if sidecar == 'aside':
        for held in path.parent.glob('*.submitted'):
            held.rename(f'{held}.aside')
    live = list(server.live)
    _send(path, url, dry_run=True, **second)
    assert 'two servers on one machine' in capsys.readouterr().out
    with pytest.raises(ValueError, match='same host, ps.example.*No option overrides'):
        _send(path, url, ignore_guard=True, **second)
    assert server.live == live
    if sidecar == 'aside':                                        # another host is another server
        _send(path, 'https://other.example/ai/submitLabelsOnPano', **second)


def test_the_same_grouping_twice_on_one_host_needs_the_flag(town, server):
    """Two servers on one machine, or one server under two addresses: only a person can tell."""
    path = town()
    _send(path, **GROUPED)
    Path(f'{path}.submitted').rename(f'{path}.submitted.aside')
    other = 'https://ps.example:8443/ai/submitLabelsOnPano'
    with pytest.raises(ValueError, match='xw/results.*sent as one label per crosswalk.*overrides all'):
        _send(path, other, **GROUPED)
    _send(path, other, ignore_guard=True, **GROUPED)
    assert sorted(server.live) == sorted(server.live[:5] * 2)      # the same picks, once per address


BAD_SIDECARS = {
    'link to nothing': lambda at: (at / 'x.jsonl.submitted').symlink_to(at / 'gone'),
    'no name': lambda at: (at / '.submitted').write_text('1\n'),
    'results file is a folder': lambda at: ((at / 'x.jsonl').mkdir(), (at / 'x.jsonl.submitted').write_text('1\n')),
    'record of another shape': lambda at: ((at / 'x.jsonl.submitted').write_text('1\n'), (
        at / 'x.jsonl.submission.json').write_text(
            '{"label_types": ["Crosswalk"], "endpoints": {"https://ps.example/x": {"submitted_lines": 1, "types": 3}}}')),
}


for kind, types in (('not a mapping', '3'), ('a count that is a list', '{"Crosswalk": {"submitted_lines": [1]}}')):
    BAD_SIDECARS[f'types: {kind}'] = lambda at, types=types: (
        (at / 'x.jsonl.type-Crosswalk.submitted').write_text('1\n'), (at / 'x.jsonl.submission.json').write_text(
            '{"endpoints": {"https://other.example/x": {"submitted_lines": 1, "types": %s}}}' % types))


@pytest.mark.parametrize('bad', BAD_SIDECARS)
def test_a_bad_neighbour_is_one_problem_in_the_list(town, server, tmp_path, capsys, bad):
    """It neither crashes the send nor hides the campaigns around it, so the override is informed."""
    first, mine, last = town('aaa'), town('two'), town('zzz')
    for path in (first, last):
        _send(path)
    (tmp_path / 'runs' / 'bbb').mkdir()
    BAD_SIDECARS[bad](tmp_path / 'runs' / 'bbb')
    names = 'aaa/results.jsonl', 'runs/bbb/', 'zzz/results.jsonl'
    with pytest.raises(ValueError, match='overrides all') as refusal:
        _send(mine, **GROUPED)
    assert all(name in str(refusal.value) for name in names)
    capsys.readouterr()
    _send(mine, ignore_guard=True, **GROUPED)
    warning, = [s for s in capsys.readouterr().out.splitlines() if 'label crosswalks twice' in s]
    assert all(name in warning for name in names)
    _send(town('new'), dry_run=True)                              # and without the flag


DAMAGED = [{'submitted_lines': 1, 'types': 3}, 3, None, []]


@pytest.mark.parametrize('damaged', DAMAGED)
@pytest.mark.parametrize('first', [True, False])
def test_a_grouped_campaign_is_seen_in_a_record_damaged_elsewhere(town, server, damaged, first):
    """Each entry is judged on its own, so a bad one hides no other, before it or after."""
    one, two = town('one'), town('two')
    _send(one, **GROUPED)
    record, bad = _record(one), {'https://aaa.example/x': damaged}
    record['endpoints'] = {**bad, **record['endpoints']} if first else {**record['endpoints'], **bad}
    Path(f'{one}.submission.json').write_text(json.dumps(record))
    live = list(server.live)
    _refused(two, 'sent as one label per crosswalk')
    _refused(two, 'sent as one label per crosswalk.*cannot be read in full', **GROUPED)
    assert server.live == live


def test_a_neighbour_whose_record_does_not_say_its_types_may_hold_crosswalks(town, server):
    one, two = town('one'), town('two')
    Path(f'{one}.submission.json').write_text(json.dumps({
        'label_types': 3, 'endpoints': {PROD.replace('https', 'http'): {'submitted_lines': 2}}}))
    _refused(two, 'sent ungrouped.*cannot be read in full', **GROUPED)
    _send(two)


def test_a_grouped_entry_without_a_line_count_is_still_seen(town, server):
    one, two = town('one'), town('two')
    _send(one, **GROUPED)
    record = _record(one)
    del record['endpoints'][PROD]['submitted_lines']
    Path(f'{one}.submission.json').write_text(json.dumps(record))
    _refused(two, 'sent as one label per crosswalk')


def test_another_servers_damaged_entry_does_not_stop_an_ungrouped_send(town, server):
    """As on main. Grouped, the send says that the file's own record cannot be read."""
    path = town()
    Path(f'{path}.submission.json').write_text(json.dumps({
        'label_types': ['Crosswalk'], 'endpoints': {'https://aaa.example/x': DAMAGED[0]}}))
    _refused(path, 'xw/results.jsonl.submission.json cannot be read', **GROUPED)
    _send(path)
    assert len(server.live) == 18


def test_lines_counted_for_another_address_of_the_host_do_not_count_here(town, server):
    """The entry is looked up by the exact URL, not by the host: 2 lines recorded as grouped at
    http:// do not say that the sidecar's lines went to https://."""
    path = town()
    _send(path, PROD.replace('https', 'http'), limit=2, **GROUPED)
    live = list(server.live)
    assert live
    _refused(path, 'not recorded as sent to https://ps', ignore_guard=True, **GROUPED)
    assert server.live == live


@pytest.mark.parametrize('flag, name', [('--one-per-crossing', 'one_per_crossing'),
                                        ('--allow-mixed-precision', 'allow_mixed_precision')])
def test_the_new_parameter_is_the_last_and_the_flags_reach_their_own(monkeypatch, flag, name):
    signature, calls = inspect.signature(send_to_ps.process_jsonl_file), []
    assert list(signature.parameters)[-1] == 'one_per_crossing'
    monkeypatch.setattr(send_to_ps, 'process_jsonl_file', lambda *a, **k: calls.append(signature.bind(*a, **k)))
    monkeypatch.setattr('sys.argv', ['send_to_ps.py', 'x.jsonl', '--endpoint', PROD, flag])
    send_to_ps.main()
    assert [k for k in ('one_per_crossing', 'allow_mixed_precision') if calls[0].arguments[k]] == [name]


@pytest.mark.parametrize('text', ['', '\n', 'not json\n', '5\n', '\xff\n', None, 'cut', 'curb ramps, cut'])
def test_a_neighbour_whose_label_types_are_unknown_is_not_passed_over(town, server, text):
    """Its results file is empty, corrupt, cut short or unreadable: the unrecorded lines in its sidecar
    may be crosswalks. Only a whole file without any is passed over."""
    one, two = town('one'), town('two')
    server.kill(one, 3)
    whole, ramps = one.read_text(), json.dumps({'label_type': 'CurbRamp', 'detections': []}) + '\n'
    one.write_bytes({'cut': whole[:200], 'curb ramps, cut': ramps + ramps[:20]}.get(text, text or '').encode('latin-1'))
    if text is None:
        one.unlink()
        one.mkdir()
    live = list(server.live)
    _refused(two, 'one/results.jsonl', **GROUPED)
    assert server.live == live
    if text is not None:
        one.write_text(ramps * 2)
        assert send_to_ps.unrecorded_sidecars(two) == []


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='needs a file it cannot read')
def test_a_neighbours_results_file_that_may_not_be_read_is_listed(town, server):
    one, two = town('one'), town('two')
    server.kill(one, 3)
    one.chmod(0)
    try:
        _refused(two, 'one/results.jsonl.submitted cannot be read.*Permission denied', **GROUPED)
        _send(two, dry_run=True)
    finally:
        one.chmod(0o600)


def test_only_the_sidecar_this_run_resumes_from_is_its_own(town, server):
    """No run writes these beside such a file; made by hand, they hold lines nothing counts."""
    for name, curb, suffix in (('one', None, '.type-Crosswalk'), ('two', None, '.band-0.23-0.5'),
                               ('three', CURB, '')):
        path = town(name, curb)
        odd = Path(f'{path}{suffix}.submitted')
        odd.write_text('1\n')
        why, = send_to_ps.unrecorded_sidecars(path)
        assert str(odd) in why
        if not curb:                              # else main's own refusal of a whole-line sidecar is first
            _refused(path, 'no submission record', **GROUPED)
        odd.unlink()
    assert server.posts == []


@pytest.mark.parametrize('first, second', [({}, GROUPED), (GROUPED, {})])
def test_a_refusal_offers_an_override_only_where_one_works(town, server, first, second):
    path = town()
    _send(path, limit=2, **first)
    with pytest.raises(ValueError, match=r'rules mid-campaign.*No option overrides this\.$') as refusal:
        _send(path, ignore_guard=True, **second)
    assert '--ignore-submission-guard' not in str(refusal.value)
    if not first:                                                 # paint gate to no gate: as on main
        _refused(path, '--ignore-submission-guard overrides', no_crosswalk_gate=True)


def test_a_flag_that_answers_another_question_does_not_pass_a_neighbour(town, server):
    """`mine` holds lines sent here that only a test server's entry could count."""
    neighbour, mine = town('one'), town('two')
    _send(mine, PROD.replace('ps.', 'pstest.'), limit=2)
    gate.gate_path_for(mine, grouped=True).unlink()
    _send(neighbour, ignore_guard=True, **GROUPED)
    posts = len(server.posts)
    _refused(mine, 'pstest.example.*has a count too')
    _refused(mine, 'one/results.*Not on this run, where it answers whose', ignore_guard=True)
    assert len(server.posts) == posts


@pytest.mark.parametrize('text', ['{', '{}', '[]', '{"results_bytes": 1, "grouping_build": 3}'])
def test_a_malformed_grouped_file_is_refused_by_name(town, text):
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    grouped.write_text(text)
    with pytest.raises(SystemExit, match='crosswalk_grouped_gate.json is malformed or unreadable .*git'):
        cg.main([str(path), '--allow-source'])
    _refused(path, 'crosswalk_grouped_gate.json', **GROUPED)
    assert grouped.read_text() == text


def test_a_grouped_file_that_is_a_folder_or_lost_its_panos_is_refused_by_name(town):
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    doc = json.loads(grouped.read_text())
    grouped.write_text(json.dumps({**doc, 'panos': []}))
    with pytest.raises(ValueError, match='crosswalk_grouped_gate.json is malformed or unreadable .*git'):
        cg.build(path, allow_source=True)
    grouped.unlink()
    grouped.mkdir()
    with pytest.raises(ValueError, match='crosswalk_grouped_gate.json is malformed or unreadable .*git'):
        cg.build(path, allow_source=True)


@pytest.mark.parametrize('state', ['unreadable', 'missing'])
def test_a_paint_gate_that_cannot_be_read_is_a_clean_refusal(town, server, state):
    path = town()
    paint = gate.gate_path_for(path)
    paint.unlink()
    if state == 'unreadable':
        paint.mkdir()
    _refused(path, 'crosswalk_gate.json .*cannot be read', **GROUPED)
    assert server.posts == []


def test_two_files_of_one_model_name_are_both_named(town, monkeypatch):
    monkeypatch.setitem(ck.KNOWN_CHECKPOINTS, NEWER, {'label_type': 'Crosswalk', 'cut_off': 0.23})
    path = town()
    lines = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    for holder in (lines[2], lines[2]['models']['Crosswalk']):
        if 'model_id' in holder:
            holder['model_revision'] = f'sha256:{NEWER}'
    _write(path, lines)
    _paint(path)
    gate.gate_path_for(path, grouped=True).unlink()
    with pytest.raises(ValueError, match='2 models .*sha256:bbbb.*sha256:ebad379b'):
        cg.build(path, allow_source=True)


# --- small rules the Harrisonburg fixture cannot tell apart ----------------------------------

def _flat(panos, dets):
    """A Town in metres from (0, 0): panos (x, y, heading), detections (pano, bearing, range at S['h'])."""
    town = cg.Town([(0.0, 0.0, h) for _, _, h in panos],
                   [(p, 0.5 + b / 360, 0.5 + math.degrees(math.atan2(cg.S['h'], r)) / 180, 0.6)
                    for p, b, r in dets])
    town.pano_xy = np.array([p[:2] for p in panos], float)
    town.tree = cg.cKDTree(town.pano_xy)
    town.xy = lambda lat, lng: np.column_stack([lng, lat]).astype(float)
    return town


def _line_of(*points, nodes):
    return {'type': 'way', 'id': nodes[0], 'tags': {'highway': 'residential'}, 'nodes': nodes,
            'geometry': [{'lon': x, 'lat': y} for x, y in points]}


def test_a_street_counts_to_30_m_from_a_pano():
    town = _flat([(0, 0, 0)], [])
    for y, seen in ((29.5, True), (30.5, False)):
        streets = cg.Streets(town, {'elements': [_line_of((-1, y), (1, y), nodes=[1, 2])]})
        assert bool(len(streets.xy)) == seen


def test_crossings_up_to_24_m_apart_avoid_each_others_labels():
    """Slot 0's best label would lie 6 m from slot 1's (another pano); its second best is clear."""
    for apart, first in ((23.0, 1), (25.0, 0)):
        town = _flat([(0, 0, 90), (0.0, 0.5, 90), (apart + 15, 0, 270)], [])
        spot = {0: (8.0, 0.0), 1: (-1.0, 0.0), 2: (apart - 9.0, 0.0)}
        town.own = np.array([0, 1, 2])
        town.dip = np.full(3, 30.0)
        r = cg.ground_range(town.dip, cg.ps_placement.CAMERA_HEIGHT_M)
        town.ray = np.array([(np.array(spot[k]) - town.pano_xy[k]) / r[k] for k in range(3)])
        t = np.zeros(2)
        rows = cg.choose(town, [{'xy': np.array([4.0, 0.0]), 'dets': [0, 1], 't': t},
                                {'xy': np.array([4.0 + apart, 0.0]), 'dets': [2], 't': t}])
        assert rows == [first, 2]


def test_votes_move_a_crossing_at_most_3_m_along_its_street(monkeypatch):
    """Two detections 1 m from a junction, where no crossing may lie: the pull is cut at 3 m."""
    seen = []
    monkeypatch.setattr(cg, '_toward_junction', lambda s, x, t, along, w: seen.append(along) or along)
    town = _flat([(0, -13, 0), (0, -14, 0), (0, -15, 0)], [(0, 0, 12), (1, 0, 13), (2, 0, 14)])
    cg.group(town, cg.Streets(town, {'elements': [
        _line_of((0, -40), (0, 0), nodes=[1, 2]), _line_of((-40, 0), (0, 0), (40, 0), nodes=[3, 2, 4])]}))
    assert max(map(abs, seen)) == 3


def test_support_off_the_streets_grows_to_4_m_from_a_junction():
    """2.5 m from it a point off the streets counts .3 x 3/4: two votes of 1.04 reach .45, of .97 do not."""
    for confidence, found in ((0.625, 1), (0.58, 0)):
        town = _flat([(0.5, 0, 90), (8.5, 0, 270)], [(0, 0, 4), (1, 0, 4)])      # both at (4.5, 0)
        town.conf = np.full(2, confidence)
        streets = cg.Streets(town, {'elements': [_line_of((2, 0), end, nodes=[1, n]) for n, end in
                                                 ((2, (2, 40)), (3, (2, -40)), (4, (-40, 0)))]})
        assert len(cg.group(town, streets)) == found


# --- the last untested lines ----------------------------------------------------------------

def test_a_grouped_file_whose_picks_were_edited_is_refused(town):
    path = town()
    grouped = gate.gate_path_for(path, grouped=True)
    doc = json.loads(grouped.read_text())
    next(r for e in doc['panos'].values() for r in e['dets'] if r[4])[4] = False
    grouped.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='do not add up'):
        cg.build(path, allow_source=True)


@pytest.mark.parametrize('on_street, free, warned', [(5, 5, False), (4, 6, True)])
def test_a_town_mostly_off_its_streets_is_warned_about(town, monkeypatch, capsys, on_street, free, warned):
    path = town()
    doc = json.loads(gate.gate_path_for(path, grouped=True).read_text())
    doc['grouping_build'].update(on_street=on_street, free=free)
    monkeypatch.setattr(cg, 'build', lambda *a: doc)
    cg.main([str(path)])
    assert ('WARNING: most crossings lie on no known street' in capsys.readouterr().out) == warned


def test_a_neighbour_with_two_names_is_found_once_and_the_file_itself_never(town, server):
    guard, one, two = send_to_ps.curb_ramp_model_guard, town('one'), town('two')
    for path in (one, two):
        Path(f'{path}.submission.json').write_text('{"endpoints": {}}')
    os.link(f'{one}.submission.json', one.parent / 'again.jsonl.submission.json')
    assert len(guard.files_near(two, '.submission.json')) == 2
    assert [Path(p).parent.name for p in guard.recorded_campaigns(two)] == ['one']


def test_a_disk_without_inode_numbers_hides_no_neighbour(town, server, monkeypatch):
    """Some network and FUSE disks report inode 0 for every file, which made all folders one folder
    already searched. The curb-ramp model guard uses the same search, without the flag too."""
    real = os.stat

    def no_inode(*args, **options):
        at = real(*args, **options)
        return os.stat_result((at.st_mode, 0, *at[2:]))
    guard, one, two = send_to_ps.curb_ramp_model_guard, town('one'), town('two')
    beside = one.with_name('older.jsonl.submission.json')
    for path in (one, two):
        Path(f'{path}.submission.json').write_text('{"endpoints": {}}')
    monkeypatch.setattr(os, 'stat', no_inode)
    assert len(guard.files_near(two, '.submission.json')) == 2    # one name in two folders
    assert [Path(p).parent.name for p in guard.recorded_campaigns(two)] == ['one']
    beside.write_text('{"endpoints": {}}')                        # and two names in one folder
    assert len(guard.files_near(two, '.submission.json')) == 3
    beside.unlink()
    _send(one, limit=2, **GROUPED)
    _refused(two, 'one/results.jsonl.submission.json.*twice', **GROUPED)
    assert [Path(p).parent.name for p in guard.recorded_campaigns(two)] == ['one']
    Path(f'{two}.submission.json').unlink()
    assert guard.recorded_campaigns(one) == {}                    # its own record is still its own
    again = one.parent.with_name('zzz')                           # and so it is by another path
    again.symlink_to(one.parent)
    assert guard.recorded_campaigns(again / one.name) == {}
    _send(one, **GROUPED)
    server.holds_exactly(one)


@pytest.mark.parametrize('curb', [None, CURB])
@pytest.mark.parametrize('traces', ['none', 'lost', 'ungrouped'])
def test_an_ungrouped_send_never_goes_beside_a_grouped_file(town, server, capsys, curb, traces):
    """On another machine the grouped file may be all that is left of a grouped campaign: with record
    and sidecar gone, an ungrouped send used to put 18 labels beside its 5."""
    path = town(curb=curb)
    if traces == 'lost':
        _send(path, **GROUPED)
        for trace in path.parent.glob('*.subm*'):
            trace.unlink()
    elif traces == 'ungrouped':                                   # built after the campaign started
        _send(path, limit=2)
    live = list(server.live)
    for options in ({}, {'ignore_guard': True}, {'no_crosswalk_gate': True, 'ignore_guard': True}):
        _refused(path, 'crosswalk_grouped_gate.json lies beside.*and its sidecar.*send nothing: '
                 '.*--one-per-crossing alone would send every line again.*No option overrides', beside=True, **options)
    assert server.live == live
    _send(path, dry_run=True, beside=True)
    assert 'a real run would REFUSE: crosswalk_grouped_gate.json lies beside' in capsys.readouterr().out
    if traces != 'lost':
        _send(path)                                               # moved away: nothing was sent through it
        assert len(server.live) == len(set(server.live)) == 18


def test_a_grouped_file_that_is_a_link_to_nothing_still_stops_an_ungrouped_send(town, server):
    """Path.exists() is false for a dangling link, and this check has no override to fall back on."""
    path = town()
    _send(path, **GROUPED)
    for trace in path.parent.glob('*.subm*'):
        trace.unlink()
    grouped = gate.gate_path_for(path, grouped=True)
    grouped.unlink()
    grouped.symlink_to(path.parent / 'gone.json')
    live = list(server.live)
    for options in ({}, {'ignore_guard': True}):
        _refused(path, 'crosswalk_grouped_gate.json lies beside.*No option overrides', beside=True, **options)
    assert grouped.is_symlink() and not grouped.exists()          # still the link that was refused
    assert server.live == live
