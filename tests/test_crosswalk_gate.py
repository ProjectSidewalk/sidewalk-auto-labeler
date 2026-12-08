"""The Crosswalk send gate (crosswalk_gate.py, send_to_ps.py): PS-contract tests, torch-free.

A Crosswalk send goes out only through the gate file built for that exact results file; the
gate drops exactly the detections it says to drop and never touches CurbRamp; the static rule
is the fallback for panos without pixels; and a campaign cannot change rules mid-way.
Nothing is POSTed and no segmenter runs: gate files are built from synthetic distances.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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
    """Write the gate for `path` from {(pano_id, index): distance}."""
    import crosswalk_gate as cg
    records = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]
    measured = {}
    for rec in records:
        pid = rec['pano']['panorama_id']
        if cg.candidates(rec, 0.23):
            measured[pid] = {'no_pixels': 'fetch failed' if pid in no_pixels else None,
                             'seg_dist': {i: distances.get((pid, i))
                                          for i, _ in cg.candidates(rec, 0.23)}}
    doc = cg.build_gate(path, records, measured, 0.23, cg.SEGMENTER_REVISION)
    cg.write_gate(cg.gate_path_for(path), doc)
    return doc


def _record(path):
    return json.loads(Path(f'{path}.submission.json').read_text(encoding='utf-8'))


# Three sendable Crosswalk detections (>= 0.23, off the rig, inside the range gate) and one
# CurbRamp detection on the same pano.
XW = [(0.50, 0.60, 0.90), (0.25, 0.62, 0.50), (0.75, 0.64, 0.40)]
CURB = [(0.40, 0.70, 0.80)]


# --- the send path ---------------------------------------------------------------------

def test_a_crosswalk_send_refuses_a_missing_gate(monkeypatch, tmp_path):
    """No gate file beside a Crosswalk results file: refused before anything is POSTed.
    --no-crosswalk-gate sends it ungated, and the record says so."""
    path = _write(tmp_path / 'runs' / 'xw' / 'results.jsonl', [_line(monkeypatch, 'G1', XW)])
    sent = _capture(monkeypatch)
    with pytest.raises(ValueError, match='crosswalk_gate.json'):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == [] and not list(path.parent.glob('*.submitted'))
    send_to_ps.process_jsonl_file(str(path), PROD, no_crosswalk_gate=True)
    assert len(sent[0]['labels']) == 3
    gate = _record(path)['endpoints'][PROD]['crosswalk_gate']
    assert gate['overridden'] is True and 'crosswalk_gate.json' in gate['reason']


def test_the_gate_drops_its_keep_false_detections_and_never_curb_ramp(monkeypatch, tmp_path):
    """On a CurbRamp + Crosswalk line the gate drops exactly the Crosswalk detections it
    judged false (0.03 is outside 0.02; None is no paint within reach); the CurbRamp
    payload is the ungated one, and the record carries the gate for Crosswalk only."""
    import crosswalk_gate as cg
    line = _line(monkeypatch, 'G1', XW, curb=CURB)
    path = _write(tmp_path / 'runs' / 'mix' / 'results.jsonl', [line])
    doc = _build(path, {('G1', 0): 0.004, ('G1', 1): 0.03, ('G1', 2): None})
    assert doc['counts'] == {'candidates': 3, 'keep': 1, 'static': 0,
                             'no_pixels_candidates': 0, 'panos': 1, 'no_pixels_panos': 0}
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
    assert types['Crosswalk']['labels_submitted'] == 1      # recounted through the gate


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


def test_resuming_under_another_rule_is_refused(monkeypatch, tmp_path):
    """A campaign sent gated cannot finish ungated, nor the reverse; the same rule resumes."""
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


def test_the_spec_names_the_modules_rule():
    import crosswalk_gate as cg
    assert reg.spec_for('Crosswalk').send_gate == cg.RULE
    assert reg.spec_for('CurbRamp').send_gate is None


# --- the static rule and the no-pixels fallback ------------------------------------------

def _mly(pid, seq, t, lat, dets):
    """A minimal Mapillary Crosswalk record: what static_flags and build_gate read."""
    return {'pano': {'panorama_id': pid, 'source': 'mapillary', 'sequence_id': seq,
                     'lat': lat, 'lng': -121.0, 'source_metadata': {'captured_at': t}},
            'label_types': ['Crosswalk'], 'label_type': 'Crosswalk',
            'detections': [{'x_normalized': x, 'y_normalized': y, 'confidence': c,
                            'label_type': 'Crosswalk'} for x, y, c in dets]}


def _sequence(seq, n, det_at, step_m=30.0):
    """n frames step_m apart, frame k carrying det_at(k)."""
    return [_mly(f'{seq}{k}', seq, 1000 + k, 38.0 + k * step_m / 111195.0, [det_at(k)])
            for k in range(n)]


def test_static_flag():
    """A fixed hotspot is static; a crosswalk moving across the frame is not; fewer than
    three other frames with a hit is never static, whatever the share."""
    import crosswalk_gate as cg
    fixed = _sequence('A', 10, lambda k: (0.30, 0.80, 0.5))
    moving = _sequence('B', 10, lambda k: (0.05 + 0.08 * k, 0.65, 0.5))
    short = _sequence('C', 3, lambda k: (0.30, 0.80, 0.5))     # 2 other frames: h = 2
    flags = cg.static_flags(fixed + moving + short, 0.23)
    assert all(flags[(f'A{k}', 0)] for k in range(10))
    assert not any(flags[(f'B{k}', 0)] for k in range(10))
    assert not any(flags[(f'C{k}', 0)] for k in range(3))
    # frames closer than 20 m thin away: 10 frames 1 m apart are one thinned frame
    close = _sequence('D', 10, lambda k: (0.30, 0.80, 0.5), step_m=1.0)
    assert not any(cg.static_flags(close, 0.23)[(f'D{k}', 0)] for k in range(10))


def test_no_pixels_falls_back_to_the_static_rule(tmp_path):
    """Without pixels a Mapillary detection is kept unless static; a GSV one is dropped."""
    import crosswalk_gate as cg
    recs = (_sequence('A', 10, lambda k: (0.30, 0.80, 0.5))
            + _sequence('B', 10, lambda k: (0.05 + 0.08 * k, 0.65, 0.5)))
    path = _write(tmp_path / 'm' / 'results.jsonl', recs)
    measured = {r['pano']['panorama_id']: {'no_pixels': 'fetch failed', 'seg_dist': {}}
                for r in recs}
    doc = cg.build_gate(path, recs, measured, 0.23, cg.SEGMENTER_REVISION)
    keep = {pid: e['dets'][0][5] for pid, e in doc['panos'].items()}
    assert not any(keep[f'A{k}'] for k in range(10))
    assert all(keep[f'B{k}'] for k in range(10))
    gsv = [dict(r, pano=dict(r['pano'], source='gsv')) for r in recs]
    doc = cg.build_gate(path, gsv, measured, 0.23, cg.SEGMENTER_REVISION)
    assert not any(e['dets'][0][5] for e in doc['panos'].values())
    assert all(e['dets'][0][4] is None for e in doc['panos'].values())   # no static flag


def test_mask_distance_wraps_x_at_the_seam():
    import build_crosswalk_gate as b
    m = np.zeros((1024, 2048), bool)
    m[512, 0] = True
    assert b.mask_distance(m, 1.0 - 0.5 / 2048, 512.5 / 1024) == round(1 / 2048, 5)
    assert b.mask_distance(m, 0.5, 0.5) is None
