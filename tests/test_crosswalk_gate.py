"""The Crosswalk send gate (crosswalk_gate.py, send_to_ps.py, scripts/build_crosswalk_gate.py):
PS-contract tests, torch-free.

A Crosswalk send goes out only through the gate file built for that exact results file; the
gate drops exactly the detections it says to drop and never touches CurbRamp; a pano the gate
could not judge refuses the send unless --drop-ungated; a campaign cannot change its rule, or
its verdicts, mid-way. Nothing is POSTed and no segmenter runs: gate files are built from
synthetic distances, and the build script runs with a fake segmenter and a fake source.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import main
import send_to_ps
from conftest import make_process_result, make_provenance
from detectors import checkpoints as ck
from detectors import registry as reg

PROD = 'https://ps.example/ai/submitLabelsOnPano'
XW_PROV = ck.provenance_for_checkpoint(
    'ebad379b5f7c1645dc39ccb820cd18500109723ae5b1e5706c1e4521b2ab42b4')


class _Fake:
    """A detector's surface without torch (frame from the type's spec)."""

    def __init__(self, dets, provenance, decode, border, floor):
        self.provenance, self._dets = provenance, dets
        self.decode, self.border, self.storage_floor = decode, border, floor

    def detect(self, image):
        return list(self._dets)


def _line(monkeypatch, pid, xwalk, curb=None):
    """A line written by the real writer (main._process + build_output_line): Crosswalk, plus
    CurbRamp when `curb` is given."""
    dets = {'Crosswalk': _Fake(xwalk, XW_PROV, 'argmax', 'keep', 0.05)}
    prov = {'Crosswalk': XW_PROV}
    if curb is not None:
        dets['CurbRamp'] = _Fake(curb, make_provenance(), 'argmax', 'exclude', 0.1)
        prov['CurbRamp'] = make_provenance()
    monkeypatch.setattr(main, 'detectors', dets)
    monkeypatch.setattr(main, 'curb_ramp_detector', dets.get('CurbRamp'))
    fake = make_process_result()
    pano = dict(fake['pano'], panorama_id=pid, lat=44.05 + int(pid[1:]) * 1e-4)
    result = main._process(pid, lambda: {'status': 'success', 'pano': pano, 'image': object()})
    return json.loads(json.dumps(main.build_output_line(result, prov)))


def _write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in lines), encoding='utf-8', newline='\n')
    return path


def _capture(monkeypatch):
    sent = []
    ok = SimpleNamespace(status_code=200, ok=True, text='')
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk',
                        lambda payload, url, key=None: sent.append(payload) or ok)
    return sent


def _build(path, distances, no_pixels=()):
    """Write the gate for `path` from {(pano_id, index): distance}; panos in `no_pixels` had
    none."""
    import crosswalk_gate as cg
    records = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]
    measured = {}
    for rec in records:
        pid = rec['pano']['panorama_id']
        if cg.candidates(rec, 0.23):
            measured[pid] = {'no_pixels': 'failure: timeout' if pid in no_pixels else None,
                             'seg_dist': {i: distances.get((pid, i))
                                          for i, _ in cg.candidates(rec, 0.23)}}
    doc = cg.build_gate(path, records, measured, 0.23, cg.SEGMENTER_REVISION)
    doc['built_utc'] = '2026-12-08T00:00:00Z'    # equal verdicts -> equal bytes, at any clock
    cg.write_gate(cg.gate_path_for(path), doc)
    return doc


def _record(path):
    return json.loads(Path(f'{path}.submission.json').read_text(encoding='utf-8'))


# Three sendable Crosswalk detections (>= 0.23, off the rig, inside the range gate), and one
# stored below the operating point: the gate holds no verdict for it, so it must never be
# asked (the confidence filter runs first). One CurbRamp detection for the mixed lines.
XW = [(0.50, 0.60, 0.90), (0.25, 0.62, 0.50), (0.75, 0.64, 0.40), (0.60, 0.61, 0.10)]
CURB = [(0.40, 0.70, 0.80)]


# --- the send path ---------------------------------------------------------------------

def test_a_crosswalk_send_refuses_a_missing_gate(monkeypatch, tmp_path):
    """No gate file beside a Crosswalk results file: refused before anything is POSTed.
    --no-crosswalk-gate sends it ungated, and the record says so (without the rebuild hint)."""
    path = _write(tmp_path / 'runs' / 'xw' / 'results.jsonl', [_line(monkeypatch, 'G1', XW)])
    sent = _capture(monkeypatch)
    with pytest.raises(ValueError, match='crosswalk_gate.json'):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == [] and not list(path.parent.glob('*.submitted'))
    send_to_ps.process_jsonl_file(str(path), PROD, no_crosswalk_gate=True)
    assert len(sent[0]['labels']) == 3
    gate = _record(path)['endpoints'][PROD]['crosswalk_gate']
    assert gate['overridden'] is True and 'crosswalk_gate.json missing' in gate['reason']
    assert 'build_crosswalk_gate' not in gate['reason']


def test_the_gate_drops_its_keep_false_detections_and_never_curb_ramp(monkeypatch, tmp_path):
    """On a CurbRamp + Crosswalk line the gate drops exactly the Crosswalk detections it
    judged false (0.03 is outside 0.02; None is no paint within reach); the CurbRamp
    payload is the ungated one, and the record carries the gate for Crosswalk only."""
    import crosswalk_gate as cg
    line = _line(monkeypatch, 'G1', XW, curb=CURB)
    path = _write(tmp_path / 'runs' / 'mix' / 'results.jsonl', [line])
    doc = _build(path, {('G1', 0): 0.004, ('G1', 1): 0.03, ('G1', 2): None})
    assert doc['counts'] == {'candidates': 3, 'keep': 1, 'sendable': 3, 'sendable_keep': 1,
                             'sendable_no_pixels': 0, 'panos': 1, 'no_pixels_panos': 0}
    sent = _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    by_type = {p['label_type']: p for p in sent}
    assert [lab['confidence'] for lab in by_type['Crosswalk']['labels']] == [0.9]
    assert by_type['CurbRamp'] == send_to_ps.transform_record(line, label_type='CurbRamp')
    types = _record(path)['endpoints'][PROD]['types']
    assert 'crosswalk_gate' not in types['CurbRamp']
    gate = types['Crosswalk']['crosswalk_gate']
    assert gate['rule'] == cg.RULE and gate['segmenter']['revision'] == cg.SEGMENTER_REVISION
    assert gate['gate_sha256'] == cg.file_digest(cg.gate_path_for(path))[0]
    assert 'ungated_dropped' not in gate
    assert types['Crosswalk']['labels_submitted'] == 1      # recounted through the gate


def test_a_gate_with_unjudged_panos_refuses_unless_drop_ungated(monkeypatch, tmp_path, capsys):
    """A pano without pixels: its detections are dropped, and the send refuses until either
    the gate is rebuilt or --drop-ungated says so; the flag, count and panos are recorded."""
    path = _write(tmp_path / 'xw' / 'results.jsonl',
                  [_line(monkeypatch, 'G1', XW), _line(monkeypatch, 'G2', XW)])
    doc = _build(path, {('G1', 0): 0.004, ('G2', 0): 0.004}, no_pixels={'G2'})
    assert doc['no_pixels'] == {'G2': 'failure: timeout'}
    assert doc['counts']['sendable_no_pixels'] == 3 and doc['counts']['no_pixels_panos'] == 1
    assert not any(r[4] for r in doc['panos']['G2']['dets'])
    sent = _capture(monkeypatch)
    with pytest.raises(ValueError, match='could not judge 1 pano'):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
    assert 'a real run would REFUSE' in capsys.readouterr().out
    send_to_ps.process_jsonl_file(str(path), PROD, drop_ungated=True)
    assert [len(p['labels']) for p in sent] == [1, 0]
    state = _record(path)['endpoints'][PROD]
    assert state['labels_submitted'] == 1
    assert state['crosswalk_gate']['ungated_dropped'] == {'flag': '--drop-ungated', 'labels': 3,
                                                          'panos': ['G2']}


def test_a_one_byte_change_makes_the_gate_stale(monkeypatch, tmp_path):
    import crosswalk_gate as cg
    path = _write(tmp_path / 'xw' / 'results.jsonl', [_line(monkeypatch, 'G1', XW)])
    _build(path, {('G1', 0): 0.004})
    sha, size = cg.file_digest(path)
    assert cg.load_for_send(path, sha, size, 0.23).keeps('G1', 0, {
        'x_normalized': 0.5, 'y_normalized': 0.6, 'confidence': 0.9})
    text = path.read_text(encoding='utf-8')
    path.write_text(text.replace('"G1"', '"G2"', 1), encoding='utf-8', newline='\n')
    sha2, size2 = cg.file_digest(path)
    assert size2 == size
    with pytest.raises(ValueError, match='different version'):
        cg.load_for_send(path, sha2, size2, 0.23)
    with pytest.raises(ValueError, match='different version'):
        send_to_ps.process_jsonl_file(str(path), PROD)
    with pytest.raises(ValueError, match='reaches down to 0.1'):
        cg.load_for_send(path, sha, size, 0.1)     # a lower --min-confidence than it covers


@pytest.mark.parametrize('edit', [
    lambda d: d.update(radius=0.05),
    lambda d: d.update(rule='crosswalk_gate_v0'),
    lambda d: d['segmenter'].update(revision='deadbeef'),
    lambda d: d.update(no_pixels_policy='static'),
    lambda d: d.update(no_pixels=[]),
    lambda d: d.update(version=2),
    lambda d: d.update(min_confidence=None),
    lambda d: d.update(panos=[]),
    lambda d: d['panos']['G1']['dets'][0].pop(),
])
def test_another_rule_version_or_a_malformed_gate_is_refused(monkeypatch, tmp_path, edit):
    import crosswalk_gate as cg
    path = _write(tmp_path / 'xw' / 'results.jsonl', [_line(monkeypatch, 'G1', XW)])
    _build(path, {('G1', 0): 0.004})
    gp = cg.gate_path_for(path)
    doc = json.loads(gp.read_text(encoding='utf-8'))
    edit(doc)
    gp.write_text(json.dumps(doc), encoding='utf-8')
    sha, size = cg.file_digest(path)
    with pytest.raises(cg.GateRefused):
        cg.load_for_send(path, sha, size, 0.23)
    gp.write_text('[]', encoding='utf-8')
    with pytest.raises(cg.GateRefused, match='format version'):
        cg.load_for_send(path, sha, size, 0.23)
    gp.write_text('{"version": 1, "pan', encoding='utf-8')          # cut short
    with pytest.raises(cg.GateRefused, match='unreadable'):
        cg.load_for_send(path, sha, size, 0.23)


def test_the_rule_is_the_one_that_was_measured():
    """Mistake: an edited constant (a segmenter class id, a view, the radius) under the same
    rule name. New gates would then judge by a rule nobody measured. A real change of rule
    needs a new RULE name, a new prospective check and this digest updated."""
    import crosswalk_gate as cg
    assert (cg.RULE, cg.identity_sha256()) == (
        'crosswalk_gate_v1',
        'ba48f145e7848ff3f3d65872c0ea5909ac6b0ba79069f98c431e75a13d53b96b')


def test_a_missing_or_moved_verdict_stops_the_run(monkeypatch, tmp_path, capsys):
    """Neither passed nor silently dropped: the run stops at that line, sends nothing of it,
    marks nothing, and fails."""
    import crosswalk_gate as cg
    path = _write(tmp_path / 'xw' / 'results.jsonl',
                  [_line(monkeypatch, 'G1', XW), _line(monkeypatch, 'G2', XW)])
    _build(path, {('G1', 0): 0.004, ('G2', 0): 0.004})
    gp = cg.gate_path_for(path)
    doc = json.loads(gp.read_text(encoding='utf-8'))
    del doc['panos']['G1']
    gp.write_text(json.dumps(doc), encoding='utf-8')
    sent = _capture(monkeypatch)
    with pytest.raises(ValueError, match='stopped: Line 1: .*no verdict'):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == [] and (path.parent / 'results.jsonl.submitted').read_text() == ''
    gate = cg.SendGate(doc, gp, 'x')
    with pytest.raises(cg.MissingVerdict, match='but the gate judged'):
        gate.keeps('G2', 0, {'x_normalized': 0.51, 'y_normalized': 0.6, 'confidence': 0.9})


def test_resuming_under_another_rule_is_refused(monkeypatch, tmp_path, capsys):
    """A campaign sent gated cannot finish ungated, nor the reverse; the same rule resumes.
    A dry run says what the real run would refuse."""
    lines = [_line(monkeypatch, 'G1', XW), _line(monkeypatch, 'G2', XW)]
    gated = _write(tmp_path / 'a' / 'results.jsonl', lines)
    _build(gated, {('G1', 0): 0.004, ('G2', 0): 0.004})
    _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(gated), PROD, limit=1)
    with pytest.raises(ValueError, match='switching rules mid-campaign'):
        send_to_ps.process_jsonl_file(str(gated), PROD, no_crosswalk_gate=True)
    send_to_ps.process_jsonl_file(str(gated), PROD)                  # same rule: resumes
    assert _record(gated)['endpoints'][PROD]['labels_submitted'] == 2

    ungated = _write(tmp_path / 'b' / 'results.jsonl', lines)
    _build(ungated, {('G1', 0): 0.004, ('G2', 0): 0.004})
    send_to_ps.process_jsonl_file(str(ungated), PROD, limit=1, no_crosswalk_gate=True)
    capsys.readouterr()
    send_to_ps.process_jsonl_file(str(ungated), PROD, dry_run=True)
    assert 'a real run would REFUSE' in capsys.readouterr().out
    with pytest.raises(ValueError, match='--no-crosswalk-gate'):
        send_to_ps.process_jsonl_file(str(ungated), PROD)
    # A record from before the gate existed (no key) reads as ungated, too.
    rec_path = Path(f'{ungated}.submission.json')
    rec = json.loads(rec_path.read_text(encoding='utf-8'))
    del rec['endpoints'][PROD]['crosswalk_gate']
    rec_path.write_text(json.dumps(rec), encoding='utf-8')
    with pytest.raises(ValueError, match='sent before the gate existed'):
        send_to_ps.process_jsonl_file(str(ungated), PROD)
    send_to_ps.process_jsonl_file(str(ungated), PROD, no_crosswalk_gate=True)
    assert _record(ungated)['endpoints'][PROD]['labels_submitted'] == 6


def test_a_multi_type_resume_is_held_to_its_types_entry(monkeypatch, tmp_path):
    path = _write(tmp_path / 'm' / 'results.jsonl', [_line(monkeypatch, 'G1', XW, curb=CURB),
                                                     _line(monkeypatch, 'G2', XW, curb=CURB)])
    _build(path, {('G1', 0): 0.004, ('G2', 0): 0.004})
    _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    with pytest.raises(ValueError, match='switching rules'):
        send_to_ps.process_jsonl_file(str(path), PROD, no_crosswalk_gate=True)


def test_a_multi_type_record_counts_exactly_the_labels_sent(monkeypatch, tmp_path):
    """Mistake: recounting a type without the range gate it was sent under, so the record
    claims labels the server never got."""
    far = (0.2, 268 / 512, 0.8)                            # 4.2 deg down: Crosswalk's gate drops it
    path = _write(tmp_path / 'm' / 'results.jsonl', [_line(monkeypatch, 'G1', [*XW, far], CURB)])
    sent = _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, no_crosswalk_gate=True)
    entries = _record(path)['endpoints'][PROD]['types']
    assert {p['label_type']: len(p['labels']) for p in sent} == {'Crosswalk': 3, 'CurbRamp': 1} \
        == {t: e['labels_submitted'] for t, e in entries.items()}


def test_a_rebuilt_gate_resumes_only_on_the_same_verdicts(monkeypatch, tmp_path, capsys):
    """Same rule, new gate file: a resume is refused when the new gate judges a recorded line
    differently (the record would miscount what is live), and goes on when it judges every
    recorded line the same, as after a gap-fill append."""
    lines = [_line(monkeypatch, 'G1', XW), _line(monkeypatch, 'G2', XW)]
    path = _write(tmp_path / 'a' / 'results.jsonl', lines)
    _build(path, {('G1', 0): 0.004, ('G2', 0): 0.004})
    sent = _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    _build(path, {('G1', 0): 0.03, ('G1', 1): 0.01, ('G2', 0): 0.004})
    with pytest.raises(ValueError, match='different keep/drop verdicts'):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert [len(p['labels']) for p in sent] == [1]
    assert _record(path)['endpoints'][PROD]['labels_submitted'] == 1

    _build(path, {('G1', 0): 0.004, ('G2', 0): 0.004})      # the original verdicts back
    send_to_ps.process_jsonl_file(str(path), PROD)
    with open(path, 'a', encoding='utf-8', newline='\n') as f:      # a gap-fill append
        f.write(json.dumps(_line(monkeypatch, 'G3', XW)) + '\n')
    _build(path, {('G1', 0): 0.0041, ('G2', 0): 0.004, ('G3', 1): 0.01})
    capsys.readouterr()
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert 'judges all 2 recorded line(s) exactly as before' in capsys.readouterr().out
    state = _record(path)['endpoints'][PROD]
    assert [len(p['labels']) for p in sent] == [1, 1, 1] and state['labels_submitted'] == 3
    assert len(state['crosswalk_gate']['superseded_gate_sha256']) == 1


def test_the_rule_and_its_boundaries():
    import crosswalk_gate as cg
    assert reg.spec_for('Crosswalk').send_gate == cg.RULE
    assert reg.spec_for('CurbRamp').send_gate is None
    assert cg.verdict(0.02, None) and not cg.verdict(0.02001, None)
    assert not cg.verdict(0.0, 'failure: timeout')                # no pixels: dropped
    rec = {'label_types': ['Crosswalk'], 'detections': [
        {'x_normalized': .5, 'y_normalized': .6, 'confidence': c, 'label_type': 'Crosswalk'}
        for c in (0.23, 0.2299)]}
    assert [i for i, _ in cg.candidates(rec, 0.23)] == [0]
    v1 = {**cg.rule_identity(), 'gate_sha256': 'a'}
    v2 = {**v1, 'rule': 'crosswalk_gate_v2', 'gate_sha256': 'b'}
    assert cg.same_rule(v1, dict(v1, gate_sha256='c')) and not cg.same_rule(v1, v2)
    assert not cg.same_rule(v1, None) and cg.same_rule(None, {'overridden': True})


def test_mask_distance_wraps_x_at_the_seam():
    import build_crosswalk_gate as b
    m = np.zeros((1024, 2048), bool)
    m[512, 0] = True
    assert b.mask_distance(m, 1.0 - 0.5 / 2048, 512.5 / 1024) == round(1 / 2048, 5)
    assert b.mask_distance(m, 0.5, 0.5) is None


# --- the build step ----------------------------------------------------------------------

def test_ungated_dropped_counts_sent_lines_at_the_sends_floor_and_survives_a_rebuild(
        monkeypatch, tmp_path):
    """`ungated_dropped.labels` counts the labels the SENT lines lost, at the send's own
    floor; after an equal-verdict rebuild in which the pano was judged a drop after all, the
    record still names it."""
    path = _write(tmp_path / 'u' / 'results.jsonl',
                  [_line(monkeypatch, k, XW) for k in ('G1', 'G2', 'G3')])
    _build(path, {('G1', 0): 0.004, ('G3', 0): 0.004}, no_pixels={'G2'})
    _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.6, limit=1,
                                  drop_ungated=True)
    dropped = _record(path)['endpoints'][PROD]['crosswalk_gate']['ungated_dropped']
    assert dropped == {'flag': '--drop-ungated', 'labels': 0, 'panos': []}
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.6, drop_ungated=True)
    dropped = _record(path)['endpoints'][PROD]['crosswalk_gate']['ungated_dropped']
    assert dropped == {'flag': '--drop-ungated', 'labels': 1, 'panos': ['G2']}
    with open(path, 'a', encoding='utf-8', newline='\n') as f:      # a gap-fill append
        f.write(json.dumps(_line(monkeypatch, 'G4', XW)) + '\n')
    _build(path, {('G1', 0): 0.004, ('G3', 0): 0.004, ('G4', 0): 0.004})   # G2: no paint
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.6)
    gate = _record(path)['endpoints'][PROD]['crosswalk_gate']
    assert gate['ungated_dropped'] == dropped and gate['verdicts_lines'] == 4


def test_the_campaign_is_bound_to_the_verdicts_of_every_line_it_recorded(monkeypatch, tmp_path):
    """The verdict digest covers every line the file had at the last record write: a changed
    verdict on a later sent line refuses, and so does one on a line not yet sent (the
    whole-file binding, decision 10). A record without a digest refuses a rebuilt
    gate too."""
    import crosswalk_gate as cg
    lines = [_line(monkeypatch, k, XW) for k in ('G1', 'G2', 'G3')]
    base = {('G1', 0): 0.004, ('G2', 0): 0.004, ('G3', 0): 0.004}
    for flip, limit in ((('G2', 1), 2), (('G3', 1), 2), (('G3', 1), 1)):
        path = _write(tmp_path / f'{flip[0]}-{limit}' / 'results.jsonl', lines)
        _build(path, base)
        _capture(monkeypatch)
        send_to_ps.process_jsonl_file(str(path), PROD, limit=limit)
        _build(path, {**base, flip: 0.01})
        with pytest.raises(ValueError, match='sent or not'):
            send_to_ps.process_jsonl_file(str(path), PROD)
    path = _write(tmp_path / 'nodigest' / 'results.jsonl', lines)
    _build(path, base)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    rec_path = Path(f'{path}.submission.json')
    rec = json.loads(rec_path.read_text(encoding='utf-8'))
    del rec['endpoints'][PROD]['crosswalk_gate']['verdicts_sha256']
    rec_path.write_text(json.dumps(rec), encoding='utf-8')
    _build(path, {**base, ("G1", 0): 0.005})       # same verdicts, another file
    with pytest.raises(ValueError, match='different keep/drop verdicts'):
        send_to_ps.process_jsonl_file(str(path), PROD)
    records = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    with pytest.raises(ValueError, match='not the rule'):
        cg.build_gate(path, records, {}, 0.23, 'deadbeef')
    with pytest.raises(ValueError, match='no segmenter result'):
        cg.build_gate(path, records, {}, 0.23, cg.SEGMENTER_REVISION)
    spec = reg.spec_for('Crosswalk')
    assert cg.sendable({'y_normalized': 0.6})
    assert not cg.sendable({'y_normalized': 0.6, reg.HOLD_KEY: 'why'})  # held back in the file
    assert not cg.sendable({'y_normalized': 0.99})                      # on the rig
    assert not cg.sendable({'y_normalized': 0.5 + spec.min_depression_deg / 360})  # range gate


def test_build_main_retries_caches_and_lists_unjudged_panos(monkeypatch, tmp_path):
    """build_crosswalk_gate.main() with a fake segmenter and source: a transient failure (a
    failure status, or an exception) is retried, then listed; a deterministic skip is not
    retried; every pano without pixels is tried again on the next run; a measured pano is
    reused from the cache only under the same rule identity and candidate points; --store
    --no-fetch reads pixels from the store and never fetches."""
    import build_crosswalk_gate as b
    import crosswalk_gate as cg
    import sources
    path = _write(tmp_path / 'run' / 'results.jsonl',
                  [_line(monkeypatch, f'G{k}', XW) for k in (1, 2, 3, 4)])
    calls = {'fetch': [], 'mask': []}

    class FakeSegmenter:
        revision = cg.SEGMENTER_REVISION
        environment = {'torch': 'fake', 'transformers': 'fake', 'device': 'none'}

        def __init__(self, checkpoint=None):
            pass

        def crosswalk_mask(self, image, maps):
            calls['mask'].append(image.size)
            m = np.zeros((1024, 2048), bool)
            m[int(0.60 * 1024), int(0.50 * 2048)] = True      # paint under detection 0 only
            return m

    class FakeSource:
        def prepare(self):
            pass

        def fetch_pano(self, pid, lat, lng):
            calls['fetch'].append(pid)
            if pid == 'G2':
                return {'status': 'failure', 'reason': 'timeout'}
            if pid == 'G3':
                return {'status': 'skipped', 'reason': 'Image no longer exists'}
            if pid == 'G4':
                raise ConnectionError('reset by peer')
            return {'status': 'success', 'image': Image.new('RGB', (8, 4))}

    monkeypatch.setattr(b, 'Segmenter', FakeSegmenter)
    monkeypatch.setattr(b, 'view_maps', lambda yaw: None)
    monkeypatch.setattr(b.time, 'sleep', lambda s: None)
    monkeypatch.setattr(sources, 'get_source', lambda name: FakeSource())
    doc = b.main([str(path.parent), '--fetch-retries', '2', '--fetch-backoff', '0'])
    assert calls['fetch'] == ['G1', 'G2', 'G2', 'G2', 'G3', 'G4', 'G4', 'G4']
    assert len(calls['mask']) == 1
    assert sorted(doc['no_pixels']) == ['G2', 'G3', 'G4']
    assert '(after 3 tries)' in doc['no_pixels']['G2'] and 'ConnectionError' in doc['no_pixels']['G4']
    assert [r[4] for r in doc['panos']['G1']['dets']] == [True, False, False]
    assert doc['environments'] == [{'torch': 'fake', 'transformers': 'fake', 'device': 'none',
                                    'panos': 4}]
    sha, size = cg.file_digest(path)
    assert cg.load_for_send(path, sha, size, 0.23).no_pixels.keys() == {'G2', 'G3', 'G4'}

    calls['fetch'].clear()                       # every pano without pixels is tried again
    b.main([str(path.parent), '--fetch-retries', '0'])
    assert calls['fetch'] == ['G2', 'G3', 'G4'] and len(calls['mask']) == 1

    cache = b.cg.gate_path_for(path).with_name('crosswalk_gate.json.cache.jsonl')
    last = {e['pano_id']: e for e in map(json.loads, cache.read_text(encoding='utf-8').splitlines())}
    assert [last[k]['retryable'] for k in ('G1', 'G2', 'G3', 'G4')] == [False, True, False, True]
    g1 = [json.loads(x) for x in cache.read_text(encoding='utf-8').splitlines()
          if json.loads(x)['pano_id'] == 'G1'][-1]
    for stale in (dict(g1, identity='another rule'), dict(g1, points=g1['points'][:1])):
        with open(cache, 'a', encoding='utf-8') as f:
            f.write(json.dumps(stale) + '\n')
        calls['fetch'].clear()
        b.main([str(path.parent), '--fetch-retries', '0'])
        assert calls['fetch'][0] == 'G1'         # not reused: measured again

    store = tmp_path / 'store' / 'G2'
    store.mkdir(parents=True)
    Image.new('RGB', (6, 3)).save(store / 'G2.jpg')
    calls['fetch'].clear()
    doc = b.main([str(path), '--store', str(tmp_path / 'store'), '--no-fetch'])
    assert calls['fetch'] == [] and calls['mask'][-1] == (6, 3)
    assert doc['no_pixels'] == {'G3': 'not in --store (--no-fetch)',
                                'G4': 'not in --store (--no-fetch)'}


WHOLE, CUT = (16384, 8192), (13312, 6656)     # #238: a CUT file for a WHOLE pano is not whole


@pytest.fixture
def gate_env(monkeypatch, tmp_path):
    """main() on one pano recorded at WHOLE, a fake segmenter (paint under detection 0) and a
    fake source answering env.answer. env.masks / env.fetched count the work done."""
    from types import SimpleNamespace
    import build_crosswalk_gate as b
    import crosswalk_gate as cg
    import sources
    line = _line(monkeypatch, 'G1', XW)
    line['pano']['width'], line['pano']['height'] = WHOLE
    path = _write(tmp_path / 'run' / 'results.jsonl', [line])
    store = tmp_path / 'store'
    store.mkdir()
    env = SimpleNamespace(b=b, cg=cg, path=path, store=store, masks=[], fetched=[], line=line,
                          answer={'status': 'success', 'image': Image.new('RGB', (8, 4))},
                          cache=path.with_name('crosswalk_gate.json.cache.jsonl'))

    class FakeSegmenter:
        revision = cg.SEGMENTER_REVISION
        environment = {'torch': 'fake'}

        def __init__(self, checkpoint=None):
            pass

        def crosswalk_mask(self, image, maps):
            env.masks.append(image.size)
            m = np.zeros((1024, 2048), bool)
            m[int(0.60 * 1024), int(0.50 * 2048)] = True
            return m

    class FakeSource:
        def prepare(self):
            pass

        def fetch_pano(self, pid, lat, lng):
            env.fetched.append(pid)
            return dict(env.answer)

    monkeypatch.setattr(b, 'Segmenter', FakeSegmenter)
    monkeypatch.setattr(b, 'view_maps', lambda yaw: None)
    monkeypatch.setattr(b.time, 'sleep', lambda s: None)
    monkeypatch.setattr(sources, 'get_source', lambda name: FakeSource())

    def build(*extra, store=True):
        return b.main([str(path), *(['--store', str(env.store)] if store else []), *extra])

    def entries():
        return [json.loads(x) for x in env.cache.read_text(encoding='utf-8').splitlines()]

    def rewrite(**changes):
        """Rewrite the last cache entry; a change to None drops the key."""
        e = {k: v for k, v in {**entries()[-1], **changes}.items() if v is not None or k == 'no_pixels'}
        env.cache.write_text(json.dumps(e) + '\n', encoding='utf-8')

    def digest(n_lines=1):
        sha, size = cg.file_digest(path)
        return cg.load_for_send(path, sha, size, 0.23).verdict_digest(path, n_lines)

    env.build, env.entries, env.rewrite, env.digest = build, entries, rewrite, digest
    env.legacy = lambda: rewrite(pixels=None, native_size=None)
    env.gone = {'status': 'skipped', 'reason': 'Image no longer exists'}
    return env


def _jpeg(path, size, color=0):
    Image.new('RGB', size, color).save(path)


def test_a_fetched_measurement_survives_a_bad_store_file(gate_env):
    """#238: the pano was fetched because its store file is not the whole panorama. That
    measurement is good, so a rebuild keeps it: with the same store, with --no-fetch, once the
    source no longer serves the pano, and whatever the store file has become."""
    env, jpg = gate_env, gate_env.store / 'G1.jpg'
    _jpeg(jpg, CUT)
    doc = env.build()
    assert env.fetched == ['G1'] and env.masks == [(8, 4)] and doc['no_pixels'] == {}
    assert doc['pixel_origins'] == {'source': 1}
    before = env.digest()
    env.answer = env.gone
    env.build()
    env.build('--no-fetch')
    jpg.write_bytes(b'not a jpeg')
    env.build('--no-fetch')
    jpg.unlink()
    doc = env.build('--no-fetch')
    assert doc['no_pixels'] == {} and env.digest() == before
    assert env.fetched == ['G1'] and len(env.masks) == 1 and len(env.entries()) == 1


@pytest.mark.parametrize('bad, why', [(None, 'not in'), ('cut', 'wrong frame in'),
                                      ('text', 'unreadable in'), ('short', 'unreadable in')])
def test_an_unusable_store_file_is_fetched_or_listed_with_its_reason(gate_env, bad, why):
    """A missing, wrong-frame, non-JPEG or truncated file never stops the build."""
    env, jpg = gate_env, gate_env.store / 'G1.jpg'
    if bad == 'cut':
        _jpeg(jpg, CUT)
    elif bad == 'text':
        jpg.write_bytes(b'not a jpeg')
    elif bad == 'short':
        _jpeg(jpg, (640, 320))
        jpg.write_bytes(jpg.read_bytes()[:700])
    assert env.build('--no-fetch')['no_pixels'] == {'G1': f'{why} --store (--no-fetch)'}
    assert env.build()['no_pixels'] == {} and env.fetched == ['G1']


def test_a_store_measurement_records_its_size_and_is_reused_unless_wrong(gate_env):
    env = gate_env
    _jpeg(env.store / 'G1.jpg', (4096, 2048))
    assert env.build('--no-fetch')['pixel_origins'] == {'store': 1}
    assert (env.entries()[0]['pixels'], env.entries()[0]['native_size']) == ('store', [4096, 2048])
    env.build(store=False)
    assert len(env.masks) == 1 and not env.fetched
    env.rewrite(native_size=list(CUT))                      # no build writes this: a guard
    env.build(store=False)
    assert env.fetched == ['G1']


def test_a_legacy_measurement_of_unknown_origin_is_measured_again_once(gate_env):
    """An entry cached before origins were recorded may come from a wrong-frame file, and a
    store repaired since cannot clear it. Without pixels it fails closed. A pano whose recorded
    size rules a wrong frame out keeps its entry."""
    env = gate_env
    env.build()
    env.legacy()
    env.build(store=False)
    env.build(store=False)
    assert len(env.masks) == 2 and env.fetched == ['G1', 'G1']      # again, but only once
    for answer, extra in ((env.gone, ()), (None, ('--no-fetch',))):
        env.answer = {'status': 'success', 'image': Image.new('RGB', (8, 4))}
        env.build()
        env.legacy()
        env.answer = answer
        reason = env.build(*extra)['no_pixels']['G1']
        assert reason.startswith('legacy measurement of unknown pixel origin')
    env.answer = {'status': 'success', 'image': Image.new('RGB', (8, 4))}
    env.build()
    for size, again in (((3328, 1664), 1), ((13312, 6656), 1), ((5760, 2880), 0)):
        env.line['pano']['width'], env.line['pano']['height'] = size
        _write(env.path, [env.line])
        env.legacy()
        n = len(env.masks)
        env.build(store=False)
        assert len(env.masks) == n + again, size
    n = len(env.masks)
    assert env.build('--no-fetch')['pixel_origins'] == {'legacy': 1} and len(env.masks) == n


def test_a_started_campaign_keeps_its_verdicts_under_a_rebuild(gate_env, monkeypatch, capsys):
    """The verdicts a gated campaign is bound to do not move: its legacy entries are kept over a
    wrong-frame store file with --no-fetch, counted in the gate file, and the resume goes
    through. Not for an ungated campaign, for a line appended later, or for other points."""
    env = gate_env
    env.build()
    env.legacy()
    _jpeg(env.store / 'G1.jpg', CUT)
    second = json.loads(json.dumps(env.line))
    second['pano']['panorama_id'] = 'G2'
    before = env.digest()
    _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(env.path), PROD)
    rec_path = Path(f'{env.path}.submission.json')
    record = rec_path.read_text(encoding='utf-8')
    value = json.loads(record)['endpoints'][PROD]['crosswalk_gate']
    assert value['verdicts_sha256'] == before

    doc = env.build('--no-fetch')
    assert doc['no_pixels'] == {} and doc['pixel_origins'] == {'legacy_kept_started': 1}
    assert env.digest() == before and len(env.masks) == 1
    assert f'KEPT, unverified: bound by {PROD} (1 line(s))' in capsys.readouterr().out
    send_to_ps.process_jsonl_file(str(env.path), PROD)              # resumes, no refusal

    # Every bound endpoint, in either record shape.
    entry = json.loads(record)['endpoints'][PROD]
    short = dict(entry, crosswalk_gate=dict(value, verdicts_lines=0))
    started = env.cg.started_campaigns
    for endpoints, want in (({'a': short, 'b': entry}, {'b': 1}),
                            ({'a': {'types': {'Crosswalk': entry}}}, {'a': 1}),
                            ({'a': dict(entry, submitted_lines=0)}, {}),
                            ({'a': dict(entry, crosswalk_gate={'overridden': True})}, {}), ({}, {})):
        rec_path.write_text(json.dumps({'endpoints': endpoints}), encoding='utf-8')
        assert started(env.path) == want
    rec_path.write_text('{', encoding='utf-8')
    with pytest.raises(SystemExit, match='submission.json'):
        env.build('--no-fetch')
    rec_path.write_text(record, encoding='utf-8')

    # G2 is appended after the last record write, with a legacy entry of its own.
    _write(env.path, [env.line, second])
    g1 = env.entries()[-1]
    env.cache.write_text(''.join(json.dumps(dict(g1, pano_id=p)) + '\n' for p in ('G1', 'G2')),
                         encoding='utf-8')
    assert list(env.build('--no-fetch')['no_pixels']) == ['G2']
    assert env.digest() == before
    env.rewrite(pano_id='G1', no_pixels=None, seg_dist={}, points=[[0, 0.1, 0.1]])
    assert 'G1' in env.build('--no-fetch')['no_pixels']


def test_a_test_campaign_can_be_released_so_its_entries_are_measured_again(gate_env, monkeypatch, capsys):
    """#238: --remeasure-despite <endpoint> gives up the verdicts a disposable (test) campaign is
    bound to. The change is warned about, recorded in the gate file for good, and any other
    endpoint's binding still holds."""
    env, test_ep = gate_env, 'https://ps-test.example/ai/submitLabelsOnPano'
    env.build(store=False)
    env.rewrite(seg_dist={'0': None, '1': None, '2': None})    # the old mask missed the paint
    env.build(store=False)
    _capture(monkeypatch)
    send_to_ps.process_jsonl_file(str(env.path), test_ep)
    env.legacy()
    legacy = env.cache.read_text(encoding='utf-8')

    with pytest.raises(SystemExit, match='ps-test'):          # a typo names the choices
        env.build('--remeasure-despite', PROD, store=False)
    n = len(env.masks)
    capsys.readouterr()
    doc = env.build('--remeasure-despite', test_ep + '/', store=False)
    out = capsys.readouterr().out
    assert len(env.masks) == n + 1 and doc['pixel_origins'] == {'source': 1}
    want = {'endpoints': [test_ep], 'panos': 1, 'verdicts_changed': 1}
    assert doc['remeasured_despite'] == want
    assert 'WARNING' in out and test_ep in out and '1 verdict(s) changed' in out
    assert env.build(store=False)['remeasured_despite'] == want              # stays on record
    with pytest.raises(ValueError, match='different keep/drop verdicts'):
        send_to_ps.process_jsonl_file(str(env.path), test_ep, limit=1)       # its campaign is over

    # Another endpoint is bound too and was not released: nothing is measured again.
    rec_path = Path(f'{env.path}.submission.json')
    record = json.loads(rec_path.read_text(encoding='utf-8'))
    record['endpoints'][PROD] = record['endpoints'][test_ep]
    rec_path.write_text(json.dumps(record), encoding='utf-8')
    env.cache.write_text(legacy, encoding='utf-8')
    n = len(env.masks)
    capsys.readouterr()
    doc = env.build('--remeasure-despite', test_ep, store=False)
    assert len(env.masks) == n and doc['pixel_origins'] == {'legacy_kept_started': 1}
    assert 'remeasured_despite' not in doc and 'WARNING' not in capsys.readouterr().out

    # Released with no pixels to measure: the labels drop, and the record survives a later retry.
    del record['endpoints'][PROD]
    rec_path.write_text(json.dumps(record), encoding='utf-8')
    doc = env.build('--remeasure-despite', test_ep, '--no-fetch', store=False)
    assert doc['no_pixels'] and doc['remeasured_despite']['verdicts_changed'] == 0
    assert env.build(store=False)['remeasured_despite'] == want


def test_a_truncated_store_file_gives_no_pixels(tmp_path):
    """#238: 13312x6656 holds the top-left tiles of a 16384x8192 pano, so its pixels sit in
    the wrong place. A pano recorded at that size is whole."""
    import build_crosswalk_gate as b
    _jpeg(tmp_path / 'G1.jpg', CUT, (200, 100, 50))
    image, native, why = b.store_image(tmp_path, {'panorama_id': 'G1', 'width': 16384, 'height': 8192})
    assert image is None and native is None and why == 'wrong frame in --store'
    image, native, why = b.store_image(tmp_path, {'panorama_id': 'G1', 'width': 13312, 'height': 6656})
    assert native == CUT and why is None
    assert np.abs(np.asarray(image.convert('RGB')).mean((0, 1)) - (200, 100, 50)).max() < 3   # real pixels
