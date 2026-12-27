"""Per-type fusion (issue #168 item 4): FuseParams per label type, fuse_sites --label-type,
and the --label-type plumbing in eval_sites / eval_ps_clustering. A CurbRamp fuse must be
unchanged: same params, same sites.jsonl bytes, same output path. Torch-free, no network."""
import copy
import dataclasses
import json
import pickle

import pytest

import fuse_sites as fs
from detectors import registry as reg
from test_fuse_sites import _demo_city, _record_line


@pytest.fixture
def crosswalk_spec(monkeypatch):
    """A stand-in Crosswalk spec with its own fusion knobs (the real one has none tuned yet,
    #168). fuse_overrides is passed by keyword: it follows border and min_depression_deg."""
    monkeypatch.setitem(reg.SPECS, 'Crosswalk', reg.DetectorSpec(
        'Crosswalk', 'nowhere', 'Nothing', 0.2, 0.5, 0.6, False,
        fuse_overrides=(('max_match_m', 12.0), ('gate_chi2', 13.8))))


def _legacy_lines():
    return [_record_line(p) for p in _demo_city()]


def _two_type(line):
    """The same pano as a {CurbRamp, Crosswalk} line: CurbRamp's detections keep their
    indices, then one Crosswalk detection (straight ahead, 0.8) is appended."""
    rec = json.loads(line)
    rec['detections'] = ([{**d, 'label_type': 'CurbRamp'} for d in rec['detections']]
                         + [{'x_normalized': 0.5, 'y_normalized': 0.6, 'confidence': 0.8,
                             'label_type': 'Crosswalk'}])
    rec.update(label_type=None, label_types=['Crosswalk', 'CurbRamp'],
               models={'CurbRamp': {}, 'Crosswalk': {}})
    return json.dumps(rec)


def _write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


# --- FuseParams per type ------------------------------------------------------------------

def test_curb_ramp_params_are_the_defaults():
    """CurbRamp's spec values are FuseParams' defaults and its overrides are empty, so every
    bare FuseParams() an analysis script builds is still exactly CurbRamp's."""
    assert reg.spec_for('CurbRamp').fuse_overrides == ()
    assert fs.fuse_params_for('CurbRamp') == fs.FuseParams()
    assert fs.FuseParams().label_type == 'CurbRamp'
    # a None override is "flag not given": the type's value stands
    assert fs.fuse_params_for('CurbRamp', gate_chi2=None, floor=None) == fs.FuseParams()
    assert fs.fuse_params_for('CurbRamp', max_match_m=6.0).max_match_m == 6.0
    # label_type is the last field, so asdict order (sites_meta.json) only gains a key
    assert list(fs.asdict(fs.FuseParams()))[-1] == 'label_type'


def test_unknown_label_type_refuses():
    # NoCurbRamp is a server label type with no DetectorSpec (yet)
    with pytest.raises(reg.UnknownLabelTypeError, match='known: Crosswalk, CurbRamp'):
        fs.FuseParams(label_type='NoCurbRamp')
    with pytest.raises(reg.UnknownLabelTypeError):
        fs.fuse_params_for('NoCurbRamp')


def test_registered_crosswalk_params():
    """The real Crosswalk spec: its floor, operating point and rig mask; no fuse_overrides,
    so every association knob is FuseParams' default."""
    spec = reg.spec_for('Crosswalk')
    assert spec.fuse_overrides == ()
    p = fs.fuse_params_for('Crosswalk')
    assert (p.label_type, p.floor, p.min_confidence, p.mask_rig) == (
        'Crosswalk', spec.storage_floor, spec.operational_confidence, spec.mask_rig)
    d = fs.FuseParams()
    assert (p.max_match_m, p.gate_chi2, p.max_range_m, p.residual_per_dof_max) == (
        d.max_match_m, d.gate_chi2, d.max_range_m, d.residual_per_dof_max)


def test_spec_then_overrides_then_flags(crosswalk_spec):
    p = fs.fuse_params_for('Crosswalk')
    assert (p.label_type, p.floor, p.min_confidence, p.mask_rig) == ('Crosswalk', 0.2, 0.5,
                                                                      False)
    assert (p.max_match_m, p.gate_chi2) == (12.0, 13.8)
    assert p.residual_per_dof_max == fs.FuseParams.residual_per_dof_max   # not overridden
    q = fs.fuse_params_for('Crosswalk', max_match_m=9.0, min_confidence=0.7)
    assert (q.max_match_m, q.min_confidence, q.gate_chi2) == (9.0, 0.7, 13.8)


def test_flag_defaults_leave_the_type_in_charge():
    args = fs.build_parser().parse_args(['runs/x'])
    for flag in ('floor', 'min_confidence') + reg.FUSE_OVERRIDE_KEYS:
        assert getattr(args, flag) is None, flag


def test_spec_pickles_copies_and_serialises():
    """A DetectorSpec is plain data (#194): it pickles, deep-copies and serialises to JSON.
    A mapping-proxy fuse_overrides broke all three."""
    for spec in reg.SPECS.values():
        assert pickle.loads(pickle.dumps(spec)) == spec
        assert copy.deepcopy(spec) == spec
        json.dumps(spec._asdict())
        assert isinstance(spec.fuse_overrides, tuple)


def test_fuse_overrides_keys_are_pinned():
    """The FuseParams knobs a type may override (#194). Every one is a FuseParams field, and
    every registered spec stays inside the list."""
    assert reg.FUSE_OVERRIDE_KEYS == ('max_range_m', 'gate_chi2', 'max_match_m',
                                      'residual_per_dof_max', 'sigma_scale')
    fields = {f.name for f in dataclasses.fields(fs.FuseParams)}
    assert set(reg.FUSE_OVERRIDE_KEYS) <= fields
    for spec in reg.SPECS.values():
        assert {k for k, _v in spec.fuse_overrides} <= set(reg.FUSE_OVERRIDE_KEYS)


@pytest.mark.parametrize('overrides', [
    (('min_confidence', 0.9),),      # a spec field's own job
    (('apply_pose', 'road'),),       # the CLI always passes it, so it could never apply
    (('label_type', 'CurbRamp'),),   # was an obscure TypeError
    (('max_match_m', 12.0), ('max_match_m', 9.0)),   # a tuple can repeat a key
    {'max_match_m': 12.0},           # a mapping: the spec would stop hashing
    [('max_match_m', 12.0)],         # a list: unhashable too
    (('max_match_m',),),             # not a (field, value) pair
    {},                              # empty, as the docs once spelled the default
    (['max_match_m', 12.0],),        # a list pair: the spec would not hash
    (('max_match_m', 12.0, 'x'),),   # a 3-tuple
])
def test_stray_fuse_override_refuses(monkeypatch, overrides):
    monkeypatch.setitem(reg.SPECS, 'Crosswalk', reg.DetectorSpec(
        'Crosswalk', 'nowhere', 'Nothing', 0.2, 0.5, 0.6, False, fuse_overrides=overrides))
    with pytest.raises(ValueError, match='fuse_overrides'):
        fs.fuse_params_for('Crosswalk')


# --- the CLI: output paths and equivalence ------------------------------------------------

def test_curb_ramp_cli_fuse_is_unchanged(tmp_path):
    """The default fuse writes sites.jsonl, byte-identical to fusing with FuseParams() at a
    fixed height, and sites_meta.json records the type."""
    run = tmp_path / 'run'
    src = _write(run / 'results.jsonl', _legacy_lines())
    fs.main([str(run), '--camera-height-m', '2.6'])
    panos, _ = fs.load_results(src, read_heights=False)
    sites, frame, stats = fs.fuse(panos, fs.FuseParams())
    fs.write_sites(sites, frame, stats, fs.FuseParams(), tmp_path / 'ref.jsonl',
                   tmp_path / 'ref_meta.json')
    assert (run / 'sites.jsonl').read_bytes() == (tmp_path / 'ref.jsonl').read_bytes()
    meta = json.loads((run / 'sites_meta.json').read_text(encoding='utf-8'))
    assert meta['params']['label_type'] == 'CurbRamp'
    assert meta['params']['max_match_m'] == fs.FuseParams.max_match_m


def test_two_type_file_fuses_each_type_to_its_own_files(tmp_path, crosswalk_spec):
    """A CurbRamp fuse of a two-type file is byte-identical to the legacy file's; a Crosswalk
    fuse writes sites.Crosswalk.jsonl + sites.Crosswalk_meta.json under the type's params and
    never touches sites.jsonl."""
    legacy = tmp_path / 'legacy'
    two = tmp_path / 'two'
    _write(legacy / 'results.jsonl', _legacy_lines())
    _write(two / 'results.jsonl', [_two_type(line) for line in _legacy_lines()])
    for run in (legacy, two):
        fs.main([str(run), '--camera-height-m', '2.6'])
    assert (two / 'sites.jsonl').read_bytes() == (legacy / 'sites.jsonl').read_bytes()

    before = (two / 'sites.jsonl').read_bytes()
    fs.main([str(two), '--label-type', 'Crosswalk', '--camera-height-m', '2.6'])
    assert (two / 'sites.jsonl').read_bytes() == before
    meta = json.loads((two / 'sites.Crosswalk_meta.json').read_text(encoding='utf-8'))
    assert meta['params']['label_type'] == 'Crosswalk'
    assert (meta['params']['max_match_m'], meta['params']['min_confidence']) == (12.0, 0.5)
    members = [m for line in (two / 'sites.Crosswalk.jsonl').read_text(
        encoding='utf-8').splitlines() for m in json.loads(line)['members']]
    # every member is the appended Crosswalk detection (index 2), never a CurbRamp one
    assert members and {m['det_index'] for m in members} == {2}


def _crosswalk_only(line):
    """The same pano as a Crosswalk-only line, shaped as main._multitype_line writes one: every
    detection tagged, the line-level type set, and the spec's fixed frame in models.Crosswalk."""
    rec = json.loads(line)
    rec['detections'] = [{**d, 'label_type': 'Crosswalk'} for d in rec['detections']]
    rec.update(label_type='Crosswalk', label_types=['Crosswalk'],
               models={'Crosswalk': reg.type_frame('Crosswalk')})
    return json.dumps(rec)


def test_registered_crosswalk_cli_fuse(tmp_path):
    """End to end with the REGISTERED Crosswalk spec (no stand-in): the CLI writes
    sites.Crosswalk.jsonl, byte-identical to fusing at fuse_params_for('Crosswalk'), records
    the spec's floor / threshold / rig mask, never creates sites.jsonl, and a default
    (CurbRamp) fuse of the same file is refused."""
    run = tmp_path / 'run'
    src = _write(run / 'results.jsonl', [_crosswalk_only(line) for line in _legacy_lines()])
    fs.main([str(run), '--label-type', 'Crosswalk', '--camera-height-m', '2.6'])
    assert not (run / 'sites.jsonl').exists()
    params = fs.fuse_params_for('Crosswalk')
    panos, _ = fs.load_results(src, read_heights=False, label_type='Crosswalk')
    sites, frame, stats = fs.fuse(panos, params)
    fs.write_sites(sites, frame, stats, params, tmp_path / 'ref.jsonl',
                   tmp_path / 'ref_meta.json')
    assert (run / 'sites.Crosswalk.jsonl').read_bytes() == (tmp_path / 'ref.jsonl').read_bytes()
    assert sites
    meta = json.loads((run / 'sites.Crosswalk_meta.json').read_text(encoding='utf-8'))
    spec = reg.spec_for('Crosswalk')
    assert (meta['params']['label_type'], meta['params']['floor'],
            meta['params']['min_confidence'], meta['params']['mask_rig']) == (
        'Crosswalk', spec.storage_floor, spec.operational_confidence, spec.mask_rig)
    assert meta['params']['max_match_m'] == fs.FuseParams.max_match_m
    with pytest.raises(SystemExit, match='not CurbRamp'):
        fs.main([str(run), '--camera-height-m', '2.6'])
    assert not (run / 'sites.jsonl').exists()


# --- eval_sites / eval_ps_clustering plumbing ---------------------------------------------

def test_eval_sites_label_type_reaches_the_loader(tmp_path, crosswalk_spec):
    """eval_sites' loader keeps refusing a multi-type file for CurbRamp (its benchmark contract),
    and with --label-type loads only that type's detections."""
    import eval_sites
    bench = tmp_path / 'bench' / 'city'
    bench.mkdir(parents=True)
    (bench / 'verdicts.json').write_text(json.dumps({'panos': {}}), encoding='utf-8')
    (bench / 'records.jsonl').write_text('', encoding='utf-8')
    path = _write(tmp_path / 'results.jsonl', [_two_type(line) for line in _legacy_lines()])
    with pytest.raises(ValueError):
        eval_sites.load_city_at_height('city', tmp_path / 'bench', tmp_path, 2.6,
                                       results_path=path)
    _v, _b, panos, _h, _a = eval_sites.load_city_at_height(
        'city', tmp_path / 'bench', tmp_path, 2.6, results_path=path, label_type='Crosswalk')
    assert {d[0] for p in panos for d in p.detections} == {2}
    assert eval_sites.default_out_dir(tmp_path, 'CurbRamp').name == 'fusion_eval'
    assert eval_sites.default_out_dir(tmp_path, 'Crosswalk').name == 'fusion_eval.Crosswalk'


def test_eval_sites_refuses_a_bundle_of_another_type(tmp_path, crosswalk_spec):
    """A bundle is scored only as the one type its records ran (#194): a CurbRamp bundle is
    not Crosswalk ground truth, nor a Crosswalk bundle CurbRamp's, and a two-type bundle is
    neither. Every refusal names the bundle file, since the run loaders raise ValueError too."""
    import re

    import eval_sites
    root = tmp_path / 'bench'

    def bundle(city, lines):
        _write(root / city / 'records.jsonl', lines)
        (root / city / 'verdicts.json').write_text(json.dumps({'panos': {}}), encoding='utf-8')
        return re.escape(str(root / city / 'records.jsonl'))

    legacy = _legacy_lines()
    run = tmp_path / 'run'
    _write(run / 'results.jsonl', legacy)
    cw_run = tmp_path / 'cw_run'
    _write(cw_run / 'results.jsonl', [_crosswalk_only(line) for line in legacy])

    where = bundle('cr', legacy)
    with pytest.raises(ValueError, match=where):
        eval_sites.load_city_at_height('cr', root, cw_run, 2.6, label_type='Crosswalk')
    with pytest.raises(ValueError, match=where):
        eval_sites.load_city_files('cr', root, cw_run, read_heights=False,
                                   label_type='Crosswalk')
    where = bundle('cw', [_crosswalk_only(line) for line in legacy])
    with pytest.raises(ValueError, match=where):
        eval_sites.load_city_at_height('cw', root, run, 2.6)
    where2 = bundle('two', [_two_type(line) for line in legacy])
    for t in ('CurbRamp', 'Crosswalk'):
        with pytest.raises(ValueError, match=where2):
            eval_sites.load_benchmark('two', root, label_type=t)
    # every record is checked, and the message names the first one that fails
    where3 = bundle('mixed', [legacy[0], _crosswalk_only(legacy[1])])
    with pytest.raises(ValueError, match=where3 + ' line 2: '):
        eval_sites.load_benchmark('mixed', root)
    with pytest.raises(ValueError, match=where3 + ' line 1: '):
        eval_sites.load_benchmark('mixed', root, label_type='Crosswalk')
    # the matching type loads (directly: a registered-Crosswalk run is stopped later by
    # require_bundle_frame, since it stores `keep`-border peaks)
    _v, ops = eval_sites.load_benchmark('cw', root, label_type='Crosswalk')
    assert len(ops) == len(legacy)


def test_every_spec_is_a_server_label_type():
    """A spec's label_type goes out verbatim as the submission's labelType (PS's enum)."""
    assert len(reg.PS_LABEL_TYPES) == 9 and 'CurbRamp' in reg.PS_LABEL_TYPES
    for name, spec in reg.SPECS.items():
        assert spec.label_type in reg.PS_LABEL_TYPES
        assert name == spec.label_type or name == reg.CURB_RAMP_DINOV3


# --- review follow-ups ---------------------------------------------------------------------

def test_extra_run_meta_without_label_type_still_matches(tmp_path):
    """corner_inventory build --extra-run compares sites_meta params; a meta written before
    FuseParams gained label_type (#168) must read as CurbRamp, not as a differing run."""
    import corner_inventory as ci
    old = fs.asdict(fs.FuseParams())
    del old['label_type']
    base_meta = {'params': fs.asdict(fs.FuseParams())}
    run = tmp_path / 'extra'
    run.mkdir()
    (run / 'sites_meta.json').write_text(json.dumps({'params': old}), encoding='utf-8')
    _write(run / 'results.jsonl', [])
    (run / 'sites.jsonl').write_text('', encoding='utf-8')
    # No SystemExit on the params comparison (the function goes on to read the empty run).
    ci.load_extra_run(run, base_meta, set())


def test_eval_sites_refuses_a_type_at_another_benchmark_tier(tmp_path, crosswalk_spec,
                                                             monkeypatch):
    import eval_sites
    monkeypatch.setattr('sys.argv', ['eval_sites.py', 'city', '--label-type', 'Crosswalk',
                                     '--benchmark-root', str(tmp_path),
                                     '--run-dir', str(tmp_path)])
    with pytest.raises(SystemExit):
        eval_sites.main()
