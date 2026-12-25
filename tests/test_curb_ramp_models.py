"""CurbRampDINOv3, the second detector of PS's CurbRamp type (RampNet#107): its identity and
cut-off, where it may run, what PS receives, and that a server gets one curb-ramp model."""
import argparse
import json

import pytest

import curb_ramp_model_guard as guard
import detectors
import main
import send_to_ps
from detectors import checkpoints as ck
from detectors import registry as reg

DINO, XWALK, RAMP = 'CurbRampDINOv3', 'Crosswalk', 'CurbRamp'
SHA = {t: next(s for s, k in ck.KNOWN_CHECKPOINTS.items() if k['label_type'] == t)
       for t in (DINO, XWALK)}
HOST = 'https://sidewalk-newtown.cs.washington.edu/ai/submitLabelsOnPano'
RELEASED = {'model_id': 'rampnet-model@606a11956743', 'model_training_date': '08-07-2025',
            'api_version': detectors.API_VERSION, 'model_repo': 'projectsidewalk/rampnet-model',
            'model_revision': '606a11956743f7eb328d9207769034752f6191f4'}


def pano(source='mapillary', pid='p1'):
    return {'panorama_id': pid, 'source': source, 'width': 4096, 'height': 2048, 'lat': 45.0,
            'lng': -122.0, 'camera_heading': 0.0, 'camera_pitch': None, 'camera_roll': None,
            'capture_date': '2025-06', 'links': [], 'history': []}


def line(types=(DINO,), dets=((.1, .6, .9), (.2, .6, .349), (.3, .6, .35), (.4, .9, .8)),
         source='mapillary', pid='p1'):
    """What main.py writes: the same `dets` for every type. The last is on the camera rig."""
    if tuple(types) == (RAMP,):
        return main.build_output_line({'detections': list(dets), 'pano': pano(source, pid)}, RELEASED)
    prov = {t: RELEASED if t == RAMP else ck.provenance_for_checkpoint(SHA[t], label_type=t)
            for t in types}
    return main.build_output_line(
        {'detections': [(*d, t) for t in sorted(types) for d in dets],
         'label_types': sorted(types), 'pano': pano(source, pid)}, prov)


# --- identity and cut-off -------------------------------------------------------------------

def test_identity_is_the_studied_file():
    assert SHA[DINO] == 'a0500c73a087c463875cd6874c213d684ad6867103e010ea1ebc4939729b9ba3'
    assert ck.provenance_for_checkpoint(SHA[DINO], label_type=DINO) == {
        'model_id': 'rampnet-dinov3@a0500c73a087', 'model_training_date': '11-25-2026',
        'api_version': detectors.API_VERSION,
        'model_repo': 'unpublished:RampNet#107/dinov3_s1', 'model_revision': f'sha256:{SHA[DINO]}'}
    with pytest.raises(detectors.ModelProvenanceError):
        ck.provenance_for_checkpoint(SHA[XWALK], label_type=DINO)


def test_one_weights_file_per_cutoff():
    assert [k['label_type'] for k in ck.KNOWN_CHECKPOINTS.values()].count(DINO) == 1


def test_spec_differs_from_the_released_one_only_where_the_study_says():
    dino, released = reg.SPECS[DINO], reg.SPECS[RAMP]
    assert {f for f in dino._fields if getattr(dino, f) != getattr(released, f)} == {
        'module', 'cls', 'operational_confidence', 'benchmark_confidence', 'sources'}
    assert (dino.operational_confidence, dino.benchmark_confidence) == (.35, None)
    assert (released.operational_confidence, released.benchmark_confidence) == (.30, .55)
    assert reg.type_frame(DINO) == {'detection_decode': 'argmax', 'detection_border': 'exclude',
                                    'detection_storage_floor': .1}


# --- choosing it --------------------------------------------------------------------------------

def test_two_curb_ramp_detectors_are_refused_together():
    assert reg.parse_types('Crosswalk,CurbRampDINOv3') == [XWALK, DINO]
    with pytest.raises(argparse.ArgumentTypeError, match='choose one'):
        main.parse_types_arg('CurbRamp,CurbRampDINOv3')


@pytest.mark.parametrize('change, message', [
    ({}, None), ({'source': 'panoramax'}, None), ({'source': 'gsv'}, 'mapillary and panoramax'),
    ({'source': 'panoramax', 'panoramax_asset': 'sd'}, 'hd'), ({'border': 'keep'}, '--border'),
    ({'decode': 'gaussian'}, '--decode'), ({'dinov3_checkpoint': None}, '--dinov3-checkpoint'),
    ({'dinov3_checkpoint': None, 'scan_only': True}, None)])
def test_run_flags(tmp_path, capsys, change, message):
    pth = tmp_path / 'w.pth'
    pth.write_bytes(b'x')
    args = argparse.Namespace(**{
        'types': [DINO], 'source': 'mapillary', 'panoramax_asset': 'hd', 'decode': 'argmax',
        'border': 'exclude', 'scan_only': False, 'dinov3_checkpoint': str(pth),
        'crosswalk_checkpoint': None, **change})
    if message is None:
        main.check_type_flags(argparse.ArgumentParser(), args)
        assert main.detector_type_kwargs(args) == {DINO: {'checkpoint': args.dinov3_checkpoint}}
    else:
        with pytest.raises(SystemExit):
            main.check_type_flags(argparse.ArgumentParser(), args)
        assert message in capsys.readouterr().err


def test_a_run_dir_cannot_change_curb_ramp_model(tmp_path):
    for bound, wanted in ((RAMP, DINO), (DINO, RAMP)):
        with pytest.raises(SystemExit):
            main.bind_label_types({'label_types': [bound]}, [wanted], tmp_path)


# --- what PS receives, and who else may read the file ----------------------------------------------

def test_payload_is_ps_curb_ramp_at_35_with_the_models_own_provenance():
    for types in ((DINO,), (DINO, XWALK)):
        payload = dict(send_to_ps.split_record(line(types)))[DINO]
        assert payload['label_type'] == RAMP
        assert payload['model_id'] == 'rampnet-dinov3@a0500c73a087'
        assert [d['confidence'] for d in payload['labels']] == [.9, .35]
        assert DINO not in json.dumps(payload)
    old = send_to_ps.transform_record(line((RAMP,)))
    assert old['label_type'] == RAMP and [d['confidence'] for d in old['labels']] == [.9, .349, .35]


def test_readers_of_released_numbers_refuse():
    for refuse in (reg.require_released_model, reg.require_curb_ramp_only):
        assert refuse(line((RAMP,)), 'x') in (None, line((RAMP,)))
        with pytest.raises(ValueError):
            refuse(line(), 'x')


# --- one curb-ramp model per server -------------------------------------------------------------------

@pytest.fixture
def sent(monkeypatch):
    """process_jsonl_file against a fake server: the payloads it was POSTed."""
    calls = []
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk',
                        lambda payload, url, key=None: calls.append(payload) or 1)
    monkeypatch.setattr(guard, 'DINOV3_HOSTS', ('sidewalk-newtown.cs.washington.edu',))
    return calls


def write(tmp_path, name, *lines):
    path = tmp_path / 'runs' / name / 'results.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in lines))
    return path


def send(path, url=HOST, **kw):
    send_to_ps.process_jsonl_file(str(path), url, **{'ignore_position_check': True, **kw})


def test_only_listed_hosts_take_it_and_they_take_nothing_else(tmp_path, sent):
    dino, released = write(tmp_path, 'new', line()), write(tmp_path, 'old', line((RAMP,)))
    with pytest.raises(ValueError, match='not listed'):
        send(dino, HOST.replace('newtown', 'oldtown'))
    with pytest.raises(ValueError, match='listed in'):
        send(released)
    with pytest.raises(ValueError, match='listed in'):     # the override does not reach it
        send(released, ignore_guard=True)
    assert sent == []
    send(dino)
    assert [(p['label_type'], len(p['labels'])) for p in sent] == [(RAMP, 2)]


def test_the_shipped_host_list_is_empty():
    assert guard.DINOV3_HOSTS == ()


def test_a_recorded_campaign_of_the_other_model_refuses(tmp_path, sent):
    """A live city listed by mistake: its own record, or a sibling run's, still stops the send."""
    record = {'endpoints': {HOST: {'min_confidence': .3, 'submitted_lines': 1}}}
    path = write(tmp_path, 'new', line())
    for where in (write(tmp_path, 'live', line((RAMP,))), path):
        rec = where.with_name('results.jsonl.submission.json')
        rec.write_text(json.dumps(record))
        with pytest.raises(ValueError, match='already sent'):
            send(path, ignore_guard=True)
        rec.unlink()
    rec.write_text('{"endpoints"')       # and a record nobody can read is not "nothing was sent"
    with pytest.raises(ValueError, match='not a readable'):
        send(path, ignore_guard=True)
    assert sent == []


@pytest.mark.parametrize('lines, kw, message', [
    ([line()], {'min_confidence': .3}, 'sent at 0.35 only'),
    ([line(), line(source='gsv', pid='p2')], {}, "line 2 is a 'gsv' pano"),
    ([line(), line((RAMP,), pid='p2')], {}, 'choose one'),
    ([line()], {'min_confidence': .35, 'max_confidence': .55}, 'band')])
def test_files_that_may_not_be_sent(tmp_path, sent, lines, kw, message):
    with pytest.raises(ValueError, match=message):
        send(write(tmp_path, 'new', *lines), **kw)
    assert sent == []


def test_dry_run_says_what_a_send_would_refuse(tmp_path, sent, capsys):
    send(write(tmp_path, 'new', line()), HOST.replace('newtown', 'oldtown'), dry_run=True)
    assert 'a real run would REFUSE' in capsys.readouterr().out and sent == []


def test_crosswalk_only_files_go_to_either_kind_of_host():
    for host in (HOST, HOST.replace('newtown', 'oldtown')):
        guard.check_curb_ramp_model('unread', host, [XWALK], None, {})


def test_coverage_replay_names_the_type_as_ps_does(tmp_path, sent):
    """coverage_check.py and review_order.py ask PS for labels by this name."""
    from scripts import coverage_check
    path, seen = write(tmp_path, 'new', line()), []
    send(path)
    _, problems = coverage_check.replay_campaigns(
        path.parent, HOST, lambda c, n, rec, t, labels: seen.append((t, len(labels))))
    assert (seen, problems) == ([(RAMP, 2)], [])
