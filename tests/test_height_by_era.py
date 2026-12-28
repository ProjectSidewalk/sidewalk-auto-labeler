"""`--camera-height-m auto-era`: 3.0 m for GSV photos of 2012-2017 (opt-in, curb ramps).

Synthetic streets only: cameras at a known true height whose detections are the exact
projections of planted ramps, so a rule that picks the wrong photos, the wrong height or the
wrong fallback puts a site in the wrong place. The mutants at the end plant such faults.
"""
import json
import math

import pytest

import fuse_sites as fs
import geo
import reprojection_residual as rr
from detectors import registry
from test_fuse_sites import FRAME, _record_line


def street(prefix, capture, true_h, n_ramps=30, e0=0.0, source='launch', measured=None):
    """Photos 8 m apart along a street, ramps 6 m to either side every 16 m, each photo
    seeing the ramps within 14 m from its true height."""
    ramps = [(16.0 * k, side) for k in range(n_ramps // 2) for side in (-6.0, 6.0)]
    panos = []
    for i in range(n_ramps):
        e, dets = 8.0 * i, []
        for re_, rn in ramps:
            d = math.hypot(re_ - e, rn)
            if d <= 14.0:
                bearing = math.degrees(math.atan2(re_ - e, rn))
                dets.append((len(dets), 0.5 + geo.norm_deg(bearing) / 360.0,
                             0.5 + math.atan(true_h / d) / math.pi, 0.9))
        lat, lng = FRAME.to_latlng(e0 + e, 0.0)
        panos.append(fs.SlimPano(f'{prefix}{i:03d}', lat, lng, 0.0, None, None, capture,
                                 source, dets, camera_height_m=measured))
    return panos


def heights(panos):
    """{pano_id: metres it is raycast at}, through the production lookup."""
    out, height, prov = fs.resolve_auto_era_height(panos)
    return {p.pano_id: geo.camera_height_for(geo.pano_pose(p.pose_fields()),
                                             camera_height=height)[0] for p in out}, prov


def one(pid, capture, measured=None, source='launch'):
    return fs.SlimPano(pid, 40.0, -74.0, 0.0, None, None, capture, source, [],
                       camera_height_m=measured)


def low_year(year='2026', n=60):
    return [one(f'low{i}', f'{year}-06', 1.8) for i in range(n)]


# --- which photos move
def test_only_2012_to_2017_moves_and_the_rest_keep_auto():
    h, prov = heights(low_year() + [
        one('a', '2007-05'), one('b', '2011-12'), one('c', '2012-01'), one('d', '2017-12'),
        one('e', '2018-01'), one('f', '2018'), one('g', '2019-01'), one('h', '2024-06')])
    assert (h['c'], h['d']) == (3.0, 3.0)
    assert {h[k] for k in 'abefgh'} == {2.5} and h['low0'] == 2.0          # as `auto`
    assert prov['era']['moved_by_year'] == {'2012': 1, '2017': 1}
    assert prov['era']['years'] == [2012, 2017]
    assert prov['assignment']['2017']['height_m'] == 2.5                   # auto's own table


def test_2018_stays_as_auto_however_high_its_photo_pairs_read():
    panos = street('s', '2018-06', 3.0)
    h, prov = heights(low_year() + panos)
    assert {h[p.pano_id] for p in panos} == {2.5} and prov['era']['moved'] == 0


@pytest.mark.parametrize('date', [None, '', 'none', '0000-00', '17-05', '2017-13',
                                  '2017-5', '2017/05', '20170501', '２０１７-05', 2017])
def test_unknown_date_is_todays_behaviour_and_is_counted(date):
    panos = low_year() + [one('u', date), one('old', '2015-06')]
    if isinstance(date, int):               # never written by a source; capture_year says None
        assert fs.capture_year(date) is None
        return
    auto, height, _ = fs.resolve_auto_height(panos)
    want = geo.camera_height_for(geo.pano_pose(
        next(p for p in auto if p.pano_id == 'u').pose_fields()), camera_height=height)[0]
    h, prov = heights(panos)
    assert h['u'] == want and h['old'] == 3.0
    assert prov['era']['undated'] == 1
    assert '1 GSV panos have no usable capture date' in fs.era_lines(prov['era'])[1]


def test_only_google_photos_move_or_are_counted():
    h, prov = heights([one('m', '2015-06', source='mapillary'),
                       one('x', None, source='mapillary'), one('p', '2012-06', source='panoramax')])
    assert set(h.values()) == {2.6}
    assert (prov['era']['moved'], prov['era']['undated']) == (0, 0)
    assert prov['resolved'] == 2.6 and prov['reason'] == 'no GSV panos'


def test_a_low_depth_reading_does_not_hold_an_old_photo_down():
    h, prov = heights([one(f'o{i}', '2015-06', 1.8) for i in range(60)])
    assert set(h.values()) == {3.0}
    assert prov['assignment']['2015']['height_m'] == 2.0         # what auto would have given


def test_without_depth_the_others_stay_at_the_constant_not_at_a_stray_measurement():
    """auto falls back to 2.6 m and leaves measured heights on the panos. A per-rig fuse
    would read them, so auto-era must clear them."""
    h, prov = heights([one('old', '2015-06'), one('new', '2024-06', 2.2), one('u', None, 1.9)])
    assert h == {'old': 3.0, 'new': 2.6, 'u': 2.6}
    assert prov['resolved'] == 'gsv-per-rig' and prov['era']['auto_resolved'] == 2.6
    assert prov['reason'].startswith("the rest at auto's 2.6 m: ")
    assert 'no capture year' in prov['reason']


# --- end to end
def write_run(tmp_path, panos):
    (tmp_path / 'results.jsonl').write_text(
        '\n'.join(_record_line(p) for p in panos) + '\n', encoding='utf-8')
    return tmp_path


def fuse_cli(run, *args, name='out'):
    fs.main([str(run), '--out', str(run / f'{name}.jsonl'), *args])
    return ((run / f'{name}.jsonl').read_bytes(),
            json.loads((run / f'{name}_meta.json').read_text(encoding='utf-8')))


def test_old_and_new_photos_of_a_ramp_meet_in_one_site(tmp_path):
    # n_ramps ramps, seen from 3.0 m in 2015 and from 2.6 m in 2024 (no depth: auto = 2.6)
    run = write_run(tmp_path, street('o', '2015-06', 3.0) + street('n', '2024-06', 2.6))
    _, auto = fuse_cli(run, name='auto')
    sites, era = fuse_cli(run, '--camera-height-m', 'auto-era', name='era')
    assert era['n_sites'] == 30 and auto['n_sites'] >= 30
    for line in sites.decode().splitlines():
        s = json.loads(line)
        e, n = FRAME.to_enu(s['lat'], s['lng'])
        assert abs(abs(n) - 6.0) < 0.05 and abs(e / 16.0 - round(e / 16.0)) < 0.01
    c = era['camera_heights']
    assert c['mode'] == 'auto-era' and era['params']['camera_height_m'] == geo.PER_RIG
    assert c['era']['moved_by_year'] == {'2015': 30} and c['applied_by_group'] == {'2015:3': 30}
    assert c['fallback'] == 30 and 'table' not in c


def test_missing_depth_is_still_warned_about_on_stderr(tmp_path, capsys):
    """Moving old photos must not hide that `auto` had no depth for the others."""
    run = write_run(tmp_path, street('o', '2015-06', 3.0) + street('n', '2024-06', 2.6))
    fuse_cli(run, name='auto')
    auto = capsys.readouterr()
    fuse_cli(run, '--camera-height-m', 'auto-era', name='era')
    era = capsys.readouterr()
    for text in (auto.err, era.err):
        assert 'harvest depth first' in text
    assert 'auto-era -> gsv-per-rig (the rest at auto' in era.err
    assert '30 GSV panos raycast at 3 m' in era.out and 'harvest depth' not in era.out


def test_off_by_default_and_equal_to_auto_when_nothing_is_old(tmp_path):
    assert fs.build_parser().parse_args(['x']).camera_height_m == 'auto'
    assert fs.FuseParams().camera_height_m == geo.DEFAULT_CAMERA_HEIGHT_M
    run = write_run(tmp_path, street('n', '2024-06', 2.6) + [one('u', None)])
    default, meta = fuse_cli(run, name='d')
    assert 'era' not in meta['camera_heights'] and meta['camera_heights']['mode'] == 'auto'
    assert fuse_cli(run, '--camera-height-m', 'auto', name='a') == (default, meta)
    era, era_meta = fuse_cli(run, '--camera-height-m', 'auto-era', name='e')
    assert era == default                              # same sites, byte for byte
    assert era_meta['camera_heights']['era']['moved'] == 0
    assert era_meta['camera_heights']['era']['undated'] == 1


@pytest.mark.parametrize('extra', [['--pose-ablation'], ['--implied-height'],
                                   ['--label-type', registry.CROSSWALK]])
def test_refused_where_it_was_not_tested(tmp_path, extra):
    run = write_run(tmp_path, street('n', '2015-06', 3.0))
    with pytest.raises(SystemExit, match='auto-era'):
        fs.main([str(run), '--camera-height-m', 'auto-era', *extra])


def test_reports_say_it_and_a_residual_run_does_not_take_it_for_a_mapillary_fuse(tmp_path):
    run = write_run(tmp_path, street('o', '2015-06', 3.0) + street('n', '2024-06', 2.6))
    panos, _, height, auto = fs.load_at_height(run / 'results.jsonl', 'auto-era')
    lines = fs.height_resolution_lines('auto-era', panos,
                                       fs.FuseParams(camera_height_m=height), auto)
    assert lines[0].startswith('- camera height mode `auto-era`: auto-era -> gsv-per-rig (')
    assert 'harvest depth first' in lines[0]
    assert any(ln.startswith('- 30 GSV panos raycast at 3 m') and '2015 30' in ln for ln in lines)
    assert fs.frame_suffix('auto-era') == '_auto-era'
    fuse_cli(run, '--camera-height-m', 'auto-era', name='sites')
    assert rr.fused_gsv_per_rig(run)


def test_a_residual_run_refuses_the_file_and_measures_each_photo_at_its_own_height(tmp_path):
    """reprojection_residual must not read an auto-era sites.jsonl as a per-rig fuse, and its
    own re-fuse must report the height each photo was raycast at, not one per run or year."""
    run = write_run(tmp_path, street('o', '2015-06', 3.0) + street('n', '2024-06', 2.6))
    fuse_cli(run, '--camera-height-m', 'auto-era', name='sites')
    panos, _, height, _ = fs.load_at_height(run / 'results.jsonl', 'auto-era')
    sites, frame, _, prov = rr.sites_for(run, panos, height, False)
    assert prov.startswith('re-fused in memory')
    rows = rr.gtfree_rows('x', 'auto-era', sites, frame,
                          {p.pano_id: p for p in panos}, height)
    used = {(r['pano_id'][0], r['camera_height_m']) for r in rows}
    assert used == {('o', 3.0), ('n', 2.6)}


# --- planted faults: each of these must be caught by the checks above
@pytest.mark.parametrize('name, value, check', [
    ('GSV_ERA_YEARS', (2011, 2017), test_only_2012_to_2017_moves_and_the_rest_keep_auto),
    ('GSV_ERA_YEARS', (2013, 2017), test_only_2012_to_2017_moves_and_the_rest_keep_auto),
    ('GSV_ERA_YEARS', (2012, 2016), test_only_2012_to_2017_moves_and_the_rest_keep_auto),
    ('GSV_ERA_YEARS', (2012, 2018), test_2018_stays_as_auto_however_high_its_photo_pairs_read),
    ('GSV_ERA_HEIGHT_M', 2.55, test_only_2012_to_2017_moves_and_the_rest_keep_auto),
    ('capture_year', lambda d: int(d[:4]) if d else 2012,
     lambda: test_unknown_date_is_todays_behaviour_and_is_counted(None)),
    ('source_kind', lambda s: 'gsv', test_only_google_photos_move_or_are_counted),
    ('apply_gsv_rig_heights', lambda panos, a: panos,
     test_without_depth_the_others_stay_at_the_constant_not_at_a_stray_measurement),
])
def test_planted_faults_are_caught(monkeypatch, name, value, check):
    monkeypatch.setattr(fs, name, value)
    with pytest.raises(AssertionError):
        check()
