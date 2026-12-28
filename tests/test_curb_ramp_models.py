"""CurbRampDINOv3, the second detector of PS's CurbRamp type (RampNet#107): its identity and
cut-off, where it may run, what PS receives, and that a server gets one curb-ramp model."""
import argparse
import json
import os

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
        'border': 'exclude', 'precision': 'fp32', 'scan_only': False, 'dinov3_checkpoint': str(pth),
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
def sent(monkeypatch, tmp_path):
    """process_jsonl_file against a fake server: the payloads it was POSTed."""
    calls = []
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk',
                        lambda payload, url, key=None: calls.append(payload) or 1)
    monkeypatch.setattr(guard, 'CURB_RAMP_MODEL_HOSTS', {'sidewalk-newtown.cs.washington.edu': DINO})
    monkeypatch.setattr(guard, 'CHECKOUT_RUNS', tmp_path / 'checkout' / 'runs')     # not this repo's
    monkeypatch.chdir(tmp_path)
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
    with pytest.raises(ValueError, match='takes CurbRamp'):
        send(dino, HOST.replace('newtown', 'oldtown'))
    with pytest.raises(ValueError, match='takes CurbRampDINOv3'):
        send(released)
    with pytest.raises(ValueError, match='takes CurbRampDINOv3'):     # the override does not reach it
        send(released, ignore_guard=True)
    assert sent == []
    send(dino)
    assert [(p['label_type'], len(p['labels'])) for p in sent] == [(RAMP, 2)]


def test_the_shipped_host_table_is_well_formed():
    """A typo here would stop every curb-ramp send. Listing a town changes only the second line."""
    guard.check_hosts(guard.CURB_RAMP_MODEL_HOSTS)
    assert guard.CURB_RAMP_MODEL_HOSTS == {}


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
    ([line()], {'min_confidence': .4}, 'sent at 0.35 only'),
    ([{**line(), 'pano': None}], {}, 'line 1 has no pano'),
    ([{**line(), 'pano': 'p1'}], {}, 'line 1 has no pano'),
    ([line(), line(source='gsv', pid='p2')], {}, "line 2 is a 'gsv' pano"),
    ([line(), line((RAMP,), pid='p2')], {}, 'choose one'),
    ([line()], {'min_confidence': .35, 'max_confidence': .55}, 'band')])
def test_files_that_may_not_be_sent(tmp_path, sent, lines, kw, message):
    with pytest.raises(ValueError, match=message):
        send(write(tmp_path, 'new', *lines), **kw)
    assert sent == []


def test_dry_run_reports_the_host_and_the_files_own_record(tmp_path, sent, capsys):
    """Before the host is listed, the dry run already shows that the town is live on the other model."""
    path, old = write(tmp_path, 'new', line()), HOST.replace('newtown', 'oldtown')
    rec = path.with_name('results.jsonl.submission.json')
    rec.write_text(json.dumps({'endpoints': {old: {'min_confidence': .3, 'submitted_lines': 1}}}))
    send(path, old, dry_run=True)
    out = capsys.readouterr().out
    assert 'would REFUSE' in out and 'takes CurbRamp' in out and 'already sent' in out
    rec.write_text('{')
    send(path, old, dry_run=True, min_confidence=.3)      # and nothing cuts the list short
    out = capsys.readouterr().out
    assert all(m in out for m in ('not a readable', 'takes CurbRamp', 'sent at 0.35 only')) and sent == []


def check(host_url, types, records=None, hosts=None, min_confidence=None):
    """The guard on an empty file: only the server, the types and the records matter."""
    guard.check_curb_ramp_model(os.devnull, host_url, types, min_confidence, records or {},
                                {'sidewalk-newtown.cs.washington.edu': DINO} if hosts is None else hosts)


def test_crosswalk_only_files_go_to_either_kind_of_host():
    for host in (HOST, HOST.replace('newtown', 'oldtown')):
        check(host, [XWALK])


BARE = 'sidewalk-newtown.cs.washington.edu'
SPELLINGS = [HOST, HOST + '/', HOST.replace(BARE, BARE + ':443'), HOST.replace(BARE, BARE + '.'),
             HOST.replace(BARE, BARE.upper()), HOST.replace('https', 'http'),
             f'https://{BARE}/ai/other']


@pytest.mark.parametrize('url', SPELLINGS)
@pytest.mark.parametrize('live, new', [(RAMP, DINO), (DINO, RAMP)])
@pytest.mark.parametrize('folder', ['live', 'new'])        # the campaign's: a sibling run, or its own
def test_every_spelling_of_a_host_with_the_other_model_refuses(tmp_path, sent, monkeypatch, capsys,
                                                               url, live, new, folder):
    """One campaign is really sent, the table then says the other model (a mistake), and the second
    file goes to the same server under any name. Either of the two sends may be the odd spelling."""
    path = write(tmp_path, 'new', line((new,)))
    for k, (first, second) in enumerate(((HOST, url), (url, HOST))):
        other = write(tmp_path, folder, line((live,))).rename(
            tmp_path / 'runs' / folder / f'live{k}.jsonl')
        path = write(tmp_path, 'new', line((new,)))
        monkeypatch.setattr(guard, 'CURB_RAMP_MODEL_HOSTS', {BARE: DINO} if live == DINO else {})
        send(other, first)
        assert len(sent) == 1
        monkeypatch.setattr(guard, 'CURB_RAMP_MODEL_HOSTS', {BARE: DINO} if new == DINO else {})
        capsys.readouterr()
        send(path, second, dry_run=True)
        assert 'REFUSE' in (out := capsys.readouterr().out) and 'already sent' in out
        with pytest.raises(ValueError, match='already sent'):
            send(path, second, ignore_guard=True)
        with monkeypatch.context() as m:                    # and when run from inside the folder
            m.chdir(path.parent)
            with pytest.raises(ValueError, match='already sent'):
                send(path.name, second, ignore_guard=True)
        assert len(sent) == 1
        sent.clear()
        for f in other.parent.glob('live*'):
            f.unlink()


@pytest.mark.parametrize('url', SPELLINGS)
def test_every_spelling_of_a_listed_host_takes_only_its_model(tmp_path, sent, url):
    with pytest.raises(ValueError, match='takes CurbRampDINOv3'):
        send(write(tmp_path, 'old', line((RAMP,))), url)
    send(write(tmp_path, 'new', line()), url)
    assert len(sent) == 1


@pytest.mark.parametrize('folder', ['live', 'new'])
@pytest.mark.parametrize('text', ['{', '[]', '{"endpoints": "sent"}'])
def test_an_unreadable_neighbouring_record_stops_the_new_model(tmp_path, sent, monkeypatch,
                                                                    capsys, folder, text):
    """What it says was sent, and where, is unknown. Beside a sibling's, a released-model
    file still goes, as before."""
    path = write(tmp_path, 'new', line())
    bad = tmp_path / 'runs' / folder / 'other.jsonl.submission.json'
    bad.parent.mkdir(exist_ok=True)
    bad.write_text(text)
    send(path, dry_run=True)
    assert 'other.jsonl.submission.json is not a readable' in capsys.readouterr().out
    if text == '{"endpoints": "sent"}' and folder == 'new':
        with pytest.raises(AttributeError):         # an older guard trips on it first
            send(path, ignore_guard=True)
        return
    with pytest.raises(ValueError, match='other.jsonl.submission.json is not a readable'):
        send(path, ignore_guard=True)
    assert sent == []
    if folder == 'live':            # in its own folder another guard refuses it for every model
        monkeypatch.setattr(guard, 'CURB_RAMP_MODEL_HOSTS', {})
        send(write(tmp_path, 'new', line((RAMP,))))
        assert len(sent) == 1


@pytest.mark.parametrize('hosts', [
    {'Town.org': DINO}, {'https://town.org': DINO}, {'town.org:443': DINO}, {'town.org.': DINO},
    {'': DINO}, {7: DINO}, {'town.org': [DINO]}, {'town.org': RAMP}, {'town.org': XWALK}, {'town.org': 'CurbRampX'}, 'town.org',
    ('town.org',)])
def test_a_malformed_host_table_stops_every_curb_ramp_send(hosts):
    for types in ([RAMP], [DINO]):
        with pytest.raises(ValueError, match='CURB_RAMP_MODEL_HOSTS'):
            check('https://elsewhere.org/x', types, hosts=hosts)


def test_a_third_curb_ramp_model_is_held_to_the_same_rules(tmp_path, monkeypatch):
    seed2 = 'CurbRampSeed2'
    monkeypatch.setitem(reg.SPECS, seed2, reg.SPECS[DINO]._replace(operational_confidence=.24))
    with pytest.raises(ValueError, match='takes CurbRamp '):
        check('https://elsewhere.org/x', [seed2])
    with pytest.raises(ValueError, match='sent at 0.24 only'):
        check(HOST, [seed2], min_confidence=.3)
    with pytest.raises(ValueError, match=seed2):
        reg.require_released_model({'label_types': [seed2]}, 'x')
    monkeypatch.setitem(ck.MODEL_ID_PREFIX, seed2, 'rampnet-seed2')
    with pytest.raises(detectors.ModelProvenanceError, match='no override'):
        ck.provenance_for_checkpoint('f' * 64, allow_unknown=True, label_type=seed2)


@pytest.mark.parametrize('record, refused', [
    ({'endpoints': {HOST: {}}}, True),                                             # a legacy record
    ({'endpoints': {HOST.replace('newtown', 'elsewhere'): {}}}, False),                 # another host
    ({'label_types': [DINO], 'endpoints': {HOST: {}}}, False),
    ({'label_types': [XWALK], 'endpoints': {HOST: {}}}, False),
    ({'label_types': [RAMP, XWALK], 'endpoints': {HOST: {'types': {XWALK: {}}}}}, True),
    ({'endpoints': {HOST: {'types': {RAMP: {}, XWALK: {}}}}}, True),
    ({'endpoints': {HOST: {'types': {DINO: {}, XWALK: {}}}}}, False),
    ({'label_types': [RAMP], 'endpoints': {HOST: {'types': {}}}}, True)])
def test_which_records_count_as_the_other_model(record, refused):
    if refused:
        with pytest.raises(ValueError, match='r.json records CurbRamp'):
            check(HOST, [DINO], {'r.json': record})
    else:
        check(HOST, [DINO], {'r.json': record})


ELSEWHERE = 'https://sidewalk-elsewhere.org/x'


def test_an_unknown_type_sent_to_this_host_stops_every_model():
    record = {'label_types': ['NoCurbRamp'], 'endpoints': {HOST: {}}}
    for model, hosts in ((RAMP, {}), (DINO, None)):
        with pytest.raises(ValueError, match="r.json.*'NoCurbRamp'.*out of date"):
            check(HOST, [model], {'r.json': record}, hosts=hosts)


@pytest.mark.parametrize('record', [
    {'endpoints': [HOST]}, {'endpoints': {HOST: 'sent'}}, {'endpoints': {ELSEWHERE: 'sent'}},
    {'endpoints': {HOST: {'types': 1}}}, {'label_types': 'CurbRamp', 'endpoints': {ELSEWHERE: {}}},
    {'endpoints': {'no-scheme.org/x': {}}}, {'endpoints': {'https://[bad/x': {}}}, {}, [], None])
def test_an_unreadable_record_stops_the_new_model_only(record):
    """The released model goes on, as on main; an entry that can be read still counts for it."""
    with pytest.raises(ValueError, match='r.json is not a readable'):
        check(HOST, [DINO], {'r.json': record})
    check(HOST, [RAMP], {'r.json': record}, hosts={})
    if isinstance(record, dict) and isinstance(record.get('endpoints'), dict):
        other = HOST.replace('.edu', '.edu:443')
        endpoints = {**record['endpoints'], other: {'types': {DINO: {}}}}
        with pytest.raises(ValueError, match='already sent'):
            check(HOST, [RAMP], {'r.json': {**record, 'endpoints': endpoints}}, hosts={})


# Every way to name a file's folder: (what is a symlink, the folder the command starts in, the path
# it is given). R is the checkout, with runs/ in it; E is storage elsewhere; A is the absolute root.
WAYS = {
    'plain, from the root': ('', 'R', 'runs/new/f.jsonl'),
    'plain, dot': ('', 'R', './runs/./new/f.jsonl'),
    'plain, dot-dot': ('', 'R', 'runs/live/../new/f.jsonl'),
    'plain, absolute': ('', 'E', 'A/R/runs/new/f.jsonl'),
    'plain, from runs/': ('', 'R/runs', 'new/f.jsonl'),
    'plain, from inside': ('', 'R/runs/new', 'f.jsonl'),
    'plain, up from inside': ('', 'R/runs/new', '../new/f.jsonl'),
    'plain, from another run': ('', 'R/runs/live', '../new/f.jsonl'),
    'run folder linked': ('folder', 'R', 'runs/new/f.jsonl'),
    'run folder linked, absolute': ('folder', 'E', 'A/R/runs/new/f.jsonl'),
    'run folder linked, from inside': ('folder', 'R/runs/new', 'f.jsonl'),
    'run folder linked, up from inside': ('folder', 'R/runs/new', '../new-store/f.jsonl'),
    'run folder linked, dot-dot through it': ('folder', 'R', 'runs/new/../new-store/f.jsonl'),
    'run folder linked, named by its target': ('folder', 'R', '../E/new-store/f.jsonl'),
    'run folder linked, target, from elsewhere': ('folder', 'E', 'new-store/f.jsonl'),
    'run folder linked twice': ('folder twice', 'R', 'runs/new/f.jsonl'),
    'run folder linked to another runs/': ('folder to runs', 'R', 'runs/new/f.jsonl'),
    'runs/ linked': ('runs', 'R', 'runs/new/f.jsonl'),
    'runs/ linked, from inside': ('runs', 'R/runs/new', 'f.jsonl'),
    'runs/ linked, named by its target': ('runs', 'E', 'store/new/f.jsonl'),
    'runs/ and run folder linked': ('runs folder', 'R', 'runs/new/f.jsonl'),
    'file linked': ('file', 'R', 'runs/new/f.jsonl'),
    'file linked, named by its target': ('file', 'E', 'f-store.jsonl'),
    'file linked to another runs/': ('file to runs', 'R', 'runs/new/f.jsonl'),
    'sibling linked': ('sibling', 'R', 'runs/new/f.jsonl'),
    'checkout linked': ('checkout', 'E/alias', 'runs/new/f.jsonl'),
    'linked into runs/, which is linked on': ('folder hop', 'E', 'A/E/hop/f.jsonl'),
    'the same after a dot-dot': ('folder hop', 'E', 'A/E/foo/../hop/f.jsonl'),
    'nested in the run folder': ('nested', 'R', 'runs/new/part/f.jsonl'),
    'outside runs/': ('outside', 'R', 'f.jsonl')}


def lay_out(root, links):
    """The checkout R and the storage E. Every folder that could matter holds one record."""
    R, E = root / 'R', root / 'E'
    store = {'folder to runs': E / 'runs' / 'new', 'file to runs': E / 'runs' / 'new'}
    if 'runs' in links.split():
        (E / 'store').mkdir(parents=True)
        R.mkdir()
        (R / 'runs').symlink_to(E / 'store')
    (R / 'runs' / 'live' / 'old').mkdir(parents=True)
    E.mkdir(exist_ok=True)
    folder = R / 'runs' / 'new'
    if 'folder' in links:
        real = store.get(links, E / 'new-store')
        real.mkdir(parents=True)
        if links == 'folder twice':
            (E / 'hop').symlink_to(real)
            real = E / 'hop'
        folder.symlink_to(real)
    folder.mkdir(exist_ok=True)
    if links == 'nested':
        folder = folder / 'part'
        folder.mkdir()
    if links == 'outside':
        folder = R
    if links.startswith('file'):
        real = store[links] / 'g.jsonl' if links in store else E / 'f-store.jsonl'
        real.parent.mkdir(parents=True, exist_ok=True)
        real.touch()
        (folder / 'f.jsonl').symlink_to(real)
    if links == 'folder hop':
        (E / 'foo').mkdir()
        (E / 'hop').symlink_to(folder)
    if links == 'sibling':
        (E / 'far').mkdir()
        (R / 'runs' / 'far').symlink_to(E / 'far')
    if links == 'checkout':
        (E / 'alias').symlink_to(R)
    if (E / 'runs').exists():
        (E / 'runs' / 'live2').mkdir()
    (folder / 'f.jsonl').touch()
    (R / 'runs' / 'live' / 'loop').symlink_to(R / 'runs')           # and a loop must end
    return R


def brute_force(root, file):
    """Every record in the file's own folders, or anywhere under a runs/ through which some path
    from the root reaches the file. Knows nothing of how the file was named."""
    file, runs, folders = os.path.realpath(file), set(), set()

    def walk(at, seen):
        real = os.path.realpath(at)
        if real in seen:
            return
        for name in os.listdir(at):
            path = os.path.join(at, name)
            if os.path.isdir(path):
                walk(path, seen | {real})
            elif os.path.realpath(path) == file:
                folders.add(at)
                parts = path.split(os.sep)
                runs.update(os.sep.join(parts[:i + 1]) for i, p in enumerate(parts) if p == 'runs')
    walk(str(root), frozenset())
    found = {os.path.join(d, n) for d in folders for n in os.listdir(d)}

    def collect(at, seen):
        if os.path.realpath(at) not in seen:
            for name in os.listdir(at):
                path = os.path.join(at, name)
                found.add(path)
                if os.path.isdir(path):
                    collect(path, seen | {os.path.realpath(at)})
    for r in runs:
        collect(r, frozenset())
    return {os.path.realpath(p) for p in found if p.endswith('.submission.json')}


@pytest.mark.parametrize('way', WAYS)
@pytest.mark.parametrize('shell', [True, False])        # whether $PWD says how the folder was entered
@pytest.mark.parametrize('checkout', [True, False])     # whether the tool runs from this checkout
def test_every_way_to_name_the_file_finds_the_recorded_campaigns(tmp_path, sent, monkeypatch,
                                                                 capsys, way, shell, checkout):
    links, cwd, given = WAYS[way]
    if not checkout and ('target' in way or ('linked, ' in way and 'inside' in way and not shell)):
        pytest.skip('nothing in the path, the folder or the tool leads to that runs/')
    R = lay_out(tmp_path, links)
    if checkout:
        monkeypatch.setattr(guard, 'CHECKOUT_RUNS', R / 'runs')
    cwd = tmp_path / cwd
    path = given.replace('A/', f'{tmp_path}/', 1) if given.startswith('A/') else given
    monkeypatch.chdir(cwd)
    monkeypatch.setenv('PWD', str(cwd) if shell else '/')
    folders = {d for top in (R, tmp_path / 'E') for d, _, _ in os.walk(top, followlinks=False)}
    places = [os.path.join(d, 'other.jsonl.submission.json') for d in sorted(folders)]
    for k, p in enumerate(places):
        with open(p, 'w') as f:
            json.dump({'endpoints': {f'https://h{k}.org/x': {}}}, f)
    found = {os.path.realpath(p) for p in guard.recorded_campaigns(path)}
    wanted = brute_force(tmp_path, path)
    assert wanted <= found
    live_record = os.path.realpath(R / 'runs' / 'live' / 'other.jsonl.submission.json')
    assert live_record in found and (live_record in wanted or links == 'outside')
    for p in places:
        os.unlink(p)
    record = R / 'runs' / 'live' / 'live.jsonl.submission.json'     # and through the real send path
    for live, new in ((RAMP, DINO), (DINO, RAMP)):
        record.write_text(json.dumps({'label_types': [live], 'endpoints': {HOST: {}}}))
        with open(path, 'w') as f:
            f.write(json.dumps(line((new,))) + '\n')
        monkeypatch.setattr(guard, 'CURB_RAMP_MODEL_HOSTS', {BARE: DINO} if new == DINO else {})
        capsys.readouterr()
        send(path, HOST.replace(BARE, BARE + ':443'), dry_run=True)
        assert 'already sent' in capsys.readouterr().out
        with pytest.raises(ValueError, match='already sent'):
            send(path, HOST, ignore_guard=True)
    assert sent == []


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='needs a folder it cannot list')
def test_a_run_folder_that_cannot_be_listed_stops_the_new_model(tmp_path, sent):
    path, shut = write(tmp_path, 'new', line()), tmp_path / 'runs' / 'shut'
    shut.mkdir(mode=0)
    try:
        with pytest.raises(ValueError, match='shut is not a readable'):
            send(path)
    finally:
        shut.chmod(0o700)
    assert sent == []


def test_a_new_model_campaign_resumes(tmp_path, sent):
    path = write(tmp_path, 'new', line((DINO, XWALK)), line((DINO, XWALK), pid='p2'))
    send(path, limit=1, no_crosswalk_gate=True)
    send(path, no_crosswalk_gate=True)
    assert [(p['pano']['pano_id'], p['label_type']) for p in sent] == [
        ('p1', XWALK), ('p1', RAMP), ('p2', XWALK), ('p2', RAMP)]


# --- with the sending rules of #261: marks, repeated panos, credits ----------------------------------

TEST_HOST = HOST.replace('newtown', 'newtown-test')


def stop_in_flight(monkeypatch, path):
    """The server never clearly answers: the run stops with its line marked in the sidecar."""
    def unknown(payload, url, key=None):
        raise send_to_ps.OutcomeUnknown('no clear answer')
    with monkeypatch.context() as m:
        m.setattr(send_to_ps, 'send_to_project_sidewalk', unknown)
        with pytest.raises(ValueError, match='stopped'):
            send(path)


@pytest.mark.parametrize('types', [(DINO,), (DINO, XWALK)])
def test_a_line_in_flight_names_the_labels_as_the_server_does(tmp_path, sent, monkeypatch, types):
    """Someone told to look for 'CurbRampDINOv3' labels finds none, clears the mark, and the pano
    is sent twice."""
    path = write(tmp_path, 'new', line(types))
    sidecar = path.with_name('results.jsonl' + (f'.type-{DINO}' if len(types) > 1 else '')
                             + '.submitted')
    if len(types) > 1:                              # Crosswalk, sent first, is already done
        path.with_name(f'results.jsonl.type-{XWALK}.submitted').write_text('1\n')
        monkeypatch.setitem(reg.SPECS, XWALK, reg.SPECS[XWALK]._replace(send_gate=None))
    stop_in_flight(monkeypatch, path)
    assert sidecar.read_text() == '1?\n'
    for flags in ({}, {'ignore_guard': True}):
        with pytest.raises(ValueError, match="AI CurbRamp labels.*up to 2") as e:
            send(path, **flags)
        assert f"AI {DINO}" not in str(e.value)
    sidecar.write_text('')                                          # not live: sent once, at .35
    send(path)
    assert [(p['label_type'], [d['confidence'] for d in p['labels']]) for p in sent] == [
        (RAMP, [.9, .35])]


def test_a_mark_does_not_open_the_town_to_the_other_model(tmp_path, sent, monkeypatch):
    """An interrupted first send leaves no record; the host table still refuses."""
    path = write(tmp_path, 'new', line())
    stop_in_flight(monkeypatch, path)
    assert not path.with_name('results.jsonl.submission.json').exists()
    with pytest.raises(ValueError, match='takes CurbRampDINOv3'):
        send(write(tmp_path, 'released', line((RAMP,))), ignore_guard=True)
    assert sent == []


def test_a_repeated_pano_is_refused(tmp_path, sent):
    with pytest.raises(ValueError, match='p1 .lines 1, 2.'):
        send(write(tmp_path, 'new', line(), line()))
    assert sent == []


def test_lines_credited_by_hand_after_a_test_server(tmp_path, sent, monkeypatch):
    """Test server, then a production run killed before its record: --ignore-submission-guard
    credits its line, sends only the rest, and still cannot reach a host that is not listed."""
    monkeypatch.setitem(guard.CURB_RAMP_MODEL_HOSTS, 'sidewalk-newtown-test.cs.washington.edu', DINO)
    path = write(tmp_path, 'new', line(), line(pid='p2'))
    sidecar = path.with_name('results.jsonl.submitted')
    send(path, TEST_HOST)
    sidecar.write_text('1\n')                               # moved aside; one line sent since
    with pytest.raises(send_to_ps.UnclaimedLines):
        send(path)
    with pytest.raises(ValueError, match='takes CurbRamp '):
        send(path, HOST.replace('newtown', 'oldtown'), ignore_guard=True)
    del sent[:]
    send(path, ignore_guard=True)
    assert [p['pano']['pano_id'] for p in sent] == ['p2']
    record = json.loads(path.with_name('results.jsonl.submission.json').read_text())
    entry = record['endpoints'][HOST]
    assert record['label_types'] == [DINO] and entry['min_confidence'] == .35
    assert (entry['submitted_lines'], entry['labels_submitted']) == (2, 4)
    assert entry['credited_by_hand']['submitted_lines'] == 'from 0 to 1'
    with pytest.raises(ValueError, match='already sent'):      # a credited record still counts
        check(HOST, [RAMP], {'r': record}, hosts={})


# --- other consumers --------------------------------------------------------------------------------

def test_store_built_file_is_refused_by_ps_type(tmp_path):
    rec = line()
    rec['pano']['source_detail'] = send_to_ps.STORE_SOURCE_DETAIL
    with pytest.raises(ValueError, match='already live'):
        send_to_ps.check_store_built(write(tmp_path, 'store', rec))


def test_no_benchmark_bundle_without_a_benchmark_tier(tmp_path):
    from scripts import export_benchmark
    with pytest.raises(ValueError, match='no benchmark tier'):
        export_benchmark.write_bundle_records(write(tmp_path, 'new', line()), tmp_path / 'bundle',
                                              1, 1, 0, 0, label_type=DINO)
    assert not (tmp_path / 'bundle').exists()


@pytest.mark.parametrize('name', ['reinfer', 'run_census', 'thinning_experiment',
                                  'label_frame_beta', 'server_agree_check'])
def test_scripts_that_apply_released_numbers_refuse(tmp_path, name):
    import importlib
    script = importlib.import_module(f'scripts.{name}')
    path = write(tmp_path, 'new', line())
    (path.parent / 'manifest.json').write_text('{"imagery_source": "mapillary"}')
    (path.parent / 'area.geojson').write_text(
        '{"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}')
    read = {'reinfer': lambda: list(script.read_records(path)),
            'run_census': lambda: script.census([line()]),
            'thinning_experiment': lambda: script.load_run(path.parent),
            'label_frame_beta': lambda: script.load_run_panos(path, 'new'),
            'server_agree_check': lambda: script.load_tiers([path])}[name]
    with pytest.raises(ValueError, match="released curb-ramp model's thresholds"):
        read()


def test_detect_from_store_refuses(tmp_path, capsys):
    from scripts import detect_from_store
    with pytest.raises(SystemExit):
        detect_from_store.main_cli(['--run-dir', str(tmp_path), '--store', str(tmp_path),
                                    '--records', 'x', '--types', DINO])
    assert 'new towns' in capsys.readouterr().err


# --- the detector classes, without torch ------------------------------------------------------------

@pytest.mark.parametrize('label_type, module, border, backbone', [
    (DINO, 'dinov3_curb_ramp', 'exclude', 'dinov3'), (XWALK, 'crosswalk', 'keep', 'v2')])
def test_detector_loads_its_file_into_its_backbone(tmp_path, monkeypatch, label_type, module,
                                                   border, backbone):
    import importlib
    import sys
    from types import ModuleType
    built = {}

    class Base:
        def __init__(self, allow_unknown_revision, **kw):
            self.kw = kw
            self.model, self.provenance = self._load_model(allow_unknown_revision)

    class Keypoint:
        def __init__(self, **kw):
            built.update(kw)

        def load_state_dict(self, state, strict):
            built.update(state=state, strict=strict)

    def fake(name, **attrs):
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        if '.' in name:
            monkeypatch.setattr(detectors, name.split('.')[1], mod, raising=False)
    fake('torch', load=lambda f, **kw: {'weights': 1})
    fake('detectors.curb_ramp', CurbRampDetector=Base)
    fake('detectors.rampnet_keypoint', KeypointModel=Keypoint, BACKBONE_NAME='v2',
         DINOV3_CONVNEXT_BASE='dinov3')
    for name in ('crosswalk', module):
        monkeypatch.delitem(sys.modules, f'detectors.{name}', raising=False)
        monkeypatch.delattr(detectors, name, raising=False)
    loaded = importlib.import_module(f'detectors.{module}')
    for name in {'crosswalk', module}:      # leave no class built on the fakes behind
        del sys.modules[f'detectors.{name}']
        delattr(detectors, name)
    cls = getattr(loaded, reg.SPECS[label_type].cls)
    monkeypatch.setattr(loaded, 'sha256_hex', lambda data: SHA[label_type])
    pth = tmp_path / 'w.pth'
    pth.write_bytes(b'x')
    det = cls(checkpoint=str(pth))
    assert cls.LABEL_TYPE == label_type and det.provenance['model_revision'] == f'sha256:{SHA[label_type]}'
    assert (det.kw['decode'], det.kw['border']) == ('argmax', border)
    assert built == {'pretrained_backbone': False, 'backbone_name': backbone,
                     'state': {'weights': 1}, 'strict': True}
    monkeypatch.setattr(loaded, 'sha256_hex', lambda data: 'f' * 64)
    if label_type == DINO:                  # no cut-off is known for any other file
        with pytest.raises(detectors.ModelProvenanceError) as e:
            cls(checkpoint=str(pth), allow_unknown_revision=True)
        assert '--allow-unknown-model-revision' not in str(e.value)
    else:
        assert cls(checkpoint=str(pth), allow_unknown_revision=True).provenance[
            'model_training_date'] is None


def test_coverage_replay_names_the_type_as_ps_does(tmp_path, sent):
    """coverage_check.py and review_order.py ask PS for labels by this name."""
    from scripts import coverage_check
    path, seen = write(tmp_path, 'new', line()), []
    send(path)
    _, problems = coverage_check.replay_campaigns(
        path.parent, HOST, lambda c, n, rec, t, labels: seen.append((t, len(labels))))
    assert (seen, problems) == ([(RAMP, 2)], [])
