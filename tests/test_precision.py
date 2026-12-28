"""Half precision (`--precision fp16`): opt-in, marked wherever it is used, and never mixed
with 32-bit in one run, file or city. Torch-free: the detector tests run on a stub torch."""
import argparse
import contextlib
import hashlib
import importlib
import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import detectors
from test_border import PRE_130_LINE_SHA256
from test_decode_guards import ARGMAX_RECORD, PROD, _frozen_send, _results

KEY = 'detection_precision'


def _half(src, dst):
    """A copy of a results file as an fp16 run would have written it."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(''.join(json.dumps({**json.loads(line), KEY: 'fp16'}) + '\n'
                           for line in src.read_text().splitlines()))
    return dst


# --- the detector ---------------------------------------------------------------------------

class _Heat:
    """A model output that remembers whether it was cast to 32-bit."""

    def __init__(self, data, log):
        self.data, self.log = data, log

    def float(self):
        self.log.append('float')
        return _Heat(self.data.astype(np.float32), self.log)

    def squeeze(self):
        return _Heat(self.data.squeeze(), self.log)

    def cpu(self):
        return self

    def numpy(self):
        return self.data


@pytest.fixture
def curb_ramp(monkeypatch):
    """detectors.curb_ramp imported against a stub torch; `.log` lists what a forward did."""
    log = []

    @contextlib.contextmanager
    def autocast(device, dtype):
        log.append((device, dtype))
        yield

    tensor = SimpleNamespace(to=lambda dev: 'x', unsqueeze=lambda i: tensor)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        device=lambda name: SimpleNamespace(type=name), float16='float16',
        no_grad=contextlib.nullcontext, autocast=autocast, stack=lambda tensors: tensor,
        isfinite=lambda t: np.isfinite(t.data))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoModel=None))
    monkeypatch.setitem(sys.modules, 'torchvision', SimpleNamespace(transforms=None))
    for name in ('curb_ramp', 'crosswalk'):
        monkeypatch.delitem(sys.modules, f'detectors.{name}', raising=False)
        monkeypatch.delattr(detectors, name, raising=False)
    module = importlib.import_module('detectors.curb_ramp')

    def build(precision, value=0.5):
        det = object.__new__(module.CurbRampDetector)
        det.precision, det.DEVICE, det._batcher = precision, 'cuda', None
        det._inference_lock = contextlib.nullcontext()
        det._stats = SimpleNamespace(record=lambda *a: None)
        det._preprocess = lambda image: tensor
        dtype = np.float16 if precision == 'fp16' else np.float32
        det.model = lambda x: _Heat(np.full((1, 1, 2, 2), value, dtype), log)
        return det

    yield SimpleNamespace(module=module, build=build, log=log, tensor=tensor)
    for name in ('curb_ramp', 'crosswalk'):                 # the stub-torch modules; monkeypatch
        sys.modules.pop(f'detectors.{name}', None)          # then puts back any real ones
        vars(detectors).pop(name, None)


@pytest.mark.parametrize('batched', [False, True])
def test_forward_precision(curb_ramp, batched):
    """fp32 runs the model bare; fp16 runs it under CUDA float16 autocast and hands the
    decoder 32-bit values. Both paths (batch size 1 and more) go through it."""
    def heat(det):
        return det._forward_batch([curb_ramp.tensor])[0] if batched else det.heatmap(None)

    assert heat(curb_ramp.build('fp32')).dtype == np.float32
    assert curb_ramp.log == []
    assert heat(curb_ramp.build('fp16')).dtype == np.float32
    assert curb_ramp.log == [('cuda', 'float16'), 'float']


def test_an_overflowed_half_precision_heatmap_is_a_failure(curb_ramp):
    """NaN has no peaks, so it would be written as 'checked, nothing found'."""
    with pytest.raises(RuntimeError, match='not finite'):
        curb_ramp.build('fp16', np.nan).heatmap(None)


def test_half_precision_needs_cuda_and_a_known_name(curb_ramp):
    """Refused before any weights load, for the Crosswalk detector too."""
    from detectors import PrecisionError
    from detectors.crosswalk import CrosswalkDetector
    for build in (curb_ramp.module.CurbRampDetector,
                  lambda precision: CrosswalkDetector('x.pth', precision=precision)):
        with pytest.raises(PrecisionError, match='CUDA'):
            build(precision='fp16')
        with pytest.raises(PrecisionError, match='bf16'):
            build(precision='bf16')


# --- main.py: flags, records, manifest --------------------------------------------------------

def _args(types, precision):
    return SimpleNamespace(types=types, precision=precision, decode='argmax', border='exclude',
                           scan_only=False, source='mapillary', panoramax_asset='hd',
                           crosswalk_checkpoint=__file__, dinov3_checkpoint=__file__)


def test_flag_reaches_measured_detectors_only():
    import main
    kwargs = main.detector_type_kwargs(_args(['Crosswalk', 'CurbRamp'], 'fp16'))
    assert {t: kw['precision'] for t, kw in kwargs.items()} == {'Crosswalk': 'fp16',
                                                                'CurbRamp': 'fp16'}
    main.check_type_flags(argparse.ArgumentParser(), _args(['Crosswalk', 'CurbRamp'], 'fp16'))
    main.check_type_flags(argparse.ArgumentParser(), _args(['CurbRampDINOv3'], 'fp32'))
    with pytest.raises(SystemExit):
        main.check_type_flags(argparse.ArgumentParser(), _args(['CurbRampDINOv3'], 'fp16'))


def test_only_half_precision_lines_are_marked(monkeypatch):
    """A 32-bit line is byte-identical to the one main.py wrote before the flag."""
    import main
    from conftest import make_process_result, make_provenance
    prov = make_provenance()

    def line(precision, *types):
        det = SimpleNamespace(detect=lambda image: [(0.25, 0.5, 0.9)], precision=precision)
        monkeypatch.setattr(main, '_loaded_detectors', lambda: {t: det for t in types})
        fetched = {'status': 'success', 'image': None, 'pano': make_process_result()['pano']}
        return main.build_output_line(main._process('p', lambda: fetched),
                                      {t: prov for t in types})

    plain = main.build_output_line({**make_process_result(), 'precision': 'fp32'}, prov)
    assert hashlib.sha256(json.dumps(plain).encode()).hexdigest() == PRE_130_LINE_SHA256
    for types in (['CurbRamp'], ['Crosswalk'], ['Crosswalk', 'CurbRamp']):
        full, half = line('fp32', *types), line('fp16', *types)
        assert KEY not in full
        assert half == {**full, KEY: 'fp16'}


def test_run_directory_is_bound(tmp_path, monkeypatch):
    import main
    monkeypatch.chdir(tmp_path)

    def init(name, precision):
        return main.load_or_init_run_dir(tmp_path / 'runs' / name, 'a.geojson', {}, 'h', 'gsv',
                                         precision=precision)

    def stored(name):
        return json.loads((tmp_path / 'runs' / name / 'manifest.json').read_text())

    init('half', 'fp16')                                    # written by the first start
    assert stored('half')[KEY] == 'fp16'
    init('half', 'fp16')
    init('half', None)                                      # --scan-only
    assert stored('half')[KEY] == 'fp16'
    with pytest.raises(SystemExit, match='--precision fp16'):
        init('half', 'fp32')

    init('full', 'fp32')                                    # as every older manifest: no key
    assert KEY not in stored('full')
    (tmp_path / 'runs' / 'full' / 'results.jsonl').write_text('{}\n')
    with pytest.raises(SystemExit, match='--precision fp32'):
        init('full', 'fp16')
    init('full', 'fp32')
    assert KEY not in stored('full')

    for name in ('scanned', 'emptied'):                     # no records yet: takes the run's
        init(name, None)
        if name == 'emptied':
            (tmp_path / 'runs' / name / 'results.jsonl').write_text('')
        init(name, 'fp16')
        assert stored(name)[KEY] == 'fp16'


def test_run_labeler_binds_the_precision_it_is_given(tmp_path, monkeypatch):
    import main
    from conftest import make_provenance
    area = tmp_path / 'a.geojson'
    area.write_text('{"type": "Polygon", "coordinates": [[[0,0],[0,1],[1,1],[0,0]]]}')
    seen = []

    def stop(*args, **kwargs):
        seen.append(kwargs['precision'])
        raise SystemExit

    monkeypatch.setattr(main, 'load_or_init_run_dir', stop)
    for scan_only in (False, True):
        with pytest.raises(SystemExit):
            main.run_labeler(area, 'x', SimpleNamespace(NAME='gsv'), scan_only=scan_only,
                             provenance=make_provenance(), precision='fp16')
    assert seen == ['fp16', None]


def test_main_hands_the_flag_to_the_detectors_and_the_run(monkeypatch):
    import main
    from conftest import make_provenance
    from detectors import PrecisionError
    from detectors.batching import ForwardStats
    monkeypatch.setattr(sys, 'argv', ['main.py', 'a.geojson', '--precision', 'fp16'])
    monkeypatch.setattr(main, 'get_source', lambda name: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(main, 'detectors', {})
    monkeypatch.setattr(main, 'curb_ramp_detector', None)
    seen = []
    monkeypatch.setattr(main, 'run_labeler', lambda *a, **kw: seen.append(kw['precision']))

    def load(types, type_kwargs, **kw):
        seen.append(type_kwargs['CurbRamp']['precision'])
        return {'CurbRamp': SimpleNamespace(provenance=make_provenance(), close=lambda: None,
                                            stats=ForwardStats(1).snapshot)}

    monkeypatch.setattr(main.registry, 'load_detectors', load)
    main.main()
    assert seen == ['fp16', 'fp16']

    def refuse(*args, **kwargs):
        raise PrecisionError('needs a CUDA GPU')

    monkeypatch.setattr(main.registry, 'load_detectors', refuse)
    with pytest.raises(SystemExit, match='CUDA'):
        main.main()
    assert len(seen) == 2


# --- the other detector runners refuse it ------------------------------------------------------

@pytest.mark.parametrize('half', ['results.jsonl', 'results.f01.jsonl'])
@pytest.mark.parametrize('flags', [[], ['--verify'], ['--verify', '--write-band-file']])
def test_reinfer_refuses_half_precision(tmp_path, half, flags):
    import reinfer
    for name in ('results.jsonl', 'results.f01.jsonl'):
        _results(tmp_path / name, [None])
    _half(tmp_path / half, tmp_path / half)
    with pytest.raises(SystemExit, match='fp16'):
        reinfer.main_cli([str(tmp_path), *flags])


def test_store_runs_refuse_a_half_precision_run_dir(tmp_path):
    """One with no records yet: nothing else stops a store run from adopting it."""
    import detect_from_store as dfs
    from conftest import make_provenance
    (tmp_path / 'manifest.json').write_text(json.dumps(
        {'detection_storage_floor': 0.1, 'runs': [], KEY: 'fp16'}))
    with pytest.raises(SystemExit, match='fp16.*new --run-dir'):    # it has no --precision flag
        dfs.bind_manifest(tmp_path, make_provenance(), {'store': '/s'})


# --- send_to_ps.py: one precision per city -----------------------------------------------------

def test_send_refuses_a_file_that_mixes_precisions(tmp_path, monkeypatch):
    sp, sent = _frozen_send(monkeypatch)
    f = _results(tmp_path / 'results.jsonl', [None, None, None])
    lines = f.read_text().splitlines()
    f.write_text('\n'.join([*lines[:2], json.dumps({**json.loads(lines[2]), KEY: 'fp16'})]) + '\n')
    with pytest.raises(ValueError, match='mixes'):
        sp.process_jsonl_file(str(f), PROD)
    assert not sent
    sp.process_jsonl_file(str(f), PROD, allow_mixed_precision=True)
    assert len(sent) == 3 and all(KEY not in payload for payload in sent)
    record = json.loads((tmp_path / 'results.jsonl.submission.json').read_text())
    assert record[KEY] == {'fp16': 1, 'fp32': 2}
    assert 'mixes' in record['mixed_precision_override']['reason']
    # a later 32-bit file beside it is refused: half-precision labels are live there
    with pytest.raises(ValueError, match='mixed'):
        sp.process_jsonl_file(str(_results(tmp_path / 'more.jsonl', [None])), PROD)


@pytest.mark.parametrize('live_half', [False, True])
def test_send_refuses_the_other_precision_in_a_live_city(tmp_path, monkeypatch, live_half):
    """The re-run of a city is a sibling runs/<name>/ directory; both directions refuse, a
    part-sent campaign counts, and the override is recorded."""
    sp, sent = _frozen_send(monkeypatch)
    full = _results(tmp_path / 'runs_src.jsonl', [None, None, None])
    a, b = tmp_path / 'runs' / 'a' / 'results.jsonl', tmp_path / 'runs' / 'b' / 'results.jsonl'
    _half(full, a)
    _half(full, b)
    (b if live_half else a).write_bytes(full.read_bytes())
    sp.process_jsonl_file(str(a), PROD, limit=1)            # live, and only part sent
    record = json.loads((a.parent / 'results.jsonl.submission.json').read_text())
    assert record.get(KEY) == ('fp16' if live_half else None)
    with pytest.raises(ValueError, match=r'a/results\.jsonl\.submission\.json'):
        sp.process_jsonl_file(str(b), PROD)
    assert len(sent) == 1
    sp.process_jsonl_file(str(a), PROD)                     # its own campaign resumes
    assert len(sent) == 3
    sp.check_detection_precision(b, 'https://other.example/ai/submitLabelsOnPano',
                                 ['CurbRamp'], {})          # another city is not blocked

    monkeypatch.setattr(sys, 'argv', ['send_to_ps.py', str(b), '--endpoint', PROD,
                                      '--allow-mixed-precision'])
    sp.main()
    record = json.loads((b.parent / 'results.jsonl.submission.json').read_text())
    assert 'a/results.jsonl' in record['mixed_precision_override']['reason']
    assert sp.recorded_precision(record) == 'mixed'


@pytest.mark.parametrize('cwd, typed', [
    ('.', 'runs/b/results.jsonl'), ('runs', 'b/results.jsonl'), ('runs/b', 'results.jsonl'),
    ('runs/c', '../b/results.jsonl'), ('.', 'Runs/b/results.jsonl')])
@pytest.mark.parametrize('key, value, flag', [(KEY, 'fp16', 'allow-mixed-precision'),
                                              ('detection_decode', 'gaussian', 'allow-mixed-decode'),
                                              ('detection_border', 'keep', 'allow-mixed-border')])
def test_a_sibling_run_is_seen_however_the_path_is_typed(tmp_path, monkeypatch, cwd, typed, key,
                                                         value, flag):
    sp, sent = _frozen_send(monkeypatch)
    runs = tmp_path / ('Runs' if 'Runs' in typed else 'runs')
    for name in 'abc':
        (runs / name).mkdir(parents=True)
    live = _results(runs / 'a' / 'results.jsonl', [None])
    sp.process_jsonl_file(str(live), PROD)
    (runs / 'b' / 'results.jsonl').write_text(
        json.dumps({**json.loads(live.read_text()), key: value}) + '\n')
    monkeypatch.chdir(tmp_path / cwd)
    with pytest.raises(ValueError, match=flag):
        sp.process_jsonl_file(typed, PROD)
    assert len(sent) == 1


@pytest.mark.parametrize('full', ['repo', 'store'])
def test_siblings_are_seen_on_both_sides_of_a_symlinked_run(tmp_path, monkeypatch, full):
    """repo/runs/b links to store/runs/b, and each runs/ folder has its own `a`: from inside
    the link, neither is missed and neither hides the other."""
    sp, sent = _frozen_send(monkeypatch)
    live = _results(tmp_path / 'full.jsonl', [None])
    for side in ('repo', 'store'):
        a = _half(live, tmp_path / side / 'runs' / 'a' / 'results.jsonl')
        if side == full:
            a.write_bytes(live.read_bytes())
        sp.process_jsonl_file(str(a), PROD)
    link = tmp_path / 'repo' / 'runs' / 'b'
    link.symlink_to(_half(live, tmp_path / 'store' / 'runs' / 'b' / 'results.jsonl').parent)
    monkeypatch.chdir(link)
    monkeypatch.setenv('PWD', str(link))                    # as a shell's `cd` leaves it
    with pytest.raises(ValueError, match='allow-mixed-precision'):
        sp.process_jsonl_file('results.jsonl', PROD)
    assert len(sent) == 2


def test_send_refuses_a_file_replaced_under_its_own_campaign(tmp_path, monkeypatch, capsys):
    """--ignore-submission-guard waives the changed hash, not the precision. A dry run says so."""
    sp, sent = _frozen_send(monkeypatch)
    f = _results(tmp_path / 'results.jsonl', [None, None, None])
    sp.process_jsonl_file(str(f), PROD, limit=1)
    _half(f, f)
    with pytest.raises(ValueError, match='allow-mixed-precision'):
        sp.process_jsonl_file(str(f), PROD, ignore_guard=True)
    capsys.readouterr()
    sp.process_jsonl_file(str(f), PROD, dry_run=True)
    assert re.search('dry run, precision.*REFUSE.*another precision', capsys.readouterr().out)
    assert len(sent) == 1


@pytest.mark.parametrize('live_half', [False, True])
def test_a_replaced_file_cannot_hide_what_another_server_holds(tmp_path, monkeypatch, live_half):
    """One record covers every server the file went to, so a replaced file sent to a second one
    would overwrite the precision recorded for the first."""
    sp, sent = _frozen_send(monkeypatch)
    staging = 'https://staging.example/ai/submitLabelsOnPano'
    full = _results(tmp_path / 'full.jsonl', [None, None])
    f, other = tmp_path / 'runs' / 'b' / 'results.jsonl', tmp_path / 'runs' / 'c' / 'results.jsonl'
    _half(full, f)
    _half(full, other)
    (other if live_half else f).write_bytes(full.read_bytes())
    sp.process_jsonl_file(str(f), staging)
    f.write_bytes(other.read_bytes())
    f.with_name('results.jsonl.submitted').unlink()
    with pytest.raises(ValueError, match='allow-mixed-precision'):
        sp.process_jsonl_file(str(f), PROD, ignore_guard=True)
    assert len(sent) == 2
    sp.process_jsonl_file(str(f), PROD, ignore_guard=True, allow_mixed_precision=True)
    with pytest.raises(ValueError, match='mixed'):          # and the first server stays guarded
        sp.process_jsonl_file(str(other), staging)


def test_a_recorded_override_is_kept(tmp_path, monkeypatch):
    """Even by a later send that needs none: here, of another label type."""
    sp, _ = _frozen_send(monkeypatch)
    full = _results(tmp_path / 'full.jsonl', [None])
    sp.process_jsonl_file(str(full), PROD)
    f = _half(full, tmp_path / 'results.jsonl')
    sp.process_jsonl_file(str(f), PROD, allow_mixed_precision=True)
    f.write_text(json.dumps({**json.loads(f.read_text()), 'label_type': 'Crosswalk'}) + '\n')
    (tmp_path / 'results.jsonl.submitted').unlink()
    sp.process_jsonl_file(str(f), PROD, ignore_guard=True, no_crosswalk_gate=True)
    record = json.loads((tmp_path / 'results.jsonl.submission.json').read_text())
    assert record['label_types'] == ['Crosswalk']
    assert 'full.jsonl' in record['mixed_precision_override']['reason']


def test_precisions_compare_per_label_type(tmp_path, monkeypatch):
    """A half-precision Crosswalk file is no mix with the city's 32-bit curb ramps."""
    sp, _ = _frozen_send(monkeypatch)
    sp.process_jsonl_file(str(_results(tmp_path / 'results.jsonl', [None])), PROD)
    x = _half(tmp_path / 'results.jsonl', tmp_path / 'xwalk.jsonl')
    assert sp.check_detection_precision(x, PROD, ['Crosswalk'], {}) == ('fp16', None)
    with pytest.raises(ValueError, match='allow-mixed-precision'):
        sp.check_detection_precision(x, PROD, ['Crosswalk', 'CurbRamp'], {})


def test_a_32_bit_submission_record_is_unchanged(tmp_path, monkeypatch):
    sp, _ = _frozen_send(monkeypatch)
    sp.process_jsonl_file(str(_results(tmp_path / 'results.jsonl', [None] * 3)), PROD)
    assert (tmp_path / 'results.jsonl.submission.json').read_text() == ARGMAX_RECORD
