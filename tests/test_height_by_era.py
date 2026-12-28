"""`--camera-height-m auto-era`: 3.0 m for GSV photos through 2017 (opt-in, curb ramps).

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
import two_view_height as tvh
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
def test_boundary_years_and_the_rest_keep_auto():
    h, prov = heights(low_year() + [
        one('a', '2007-05'), one('b', '2017-12'), one('c', '2018-01'), one('d', '2019-01'),
        one('e', '2024-06')])
    assert (h['a'], h['b']) == (3.0, 3.0)
    assert (h['c'], h['d'], h['e'], h['low0']) == (2.5, 2.5, 2.5, 2.0)     # as `auto`
    assert prov['era']['moved_by_year'] == {'2007': 1, '2017': 1}
    assert prov['assignment']['2017']['height_m'] == 2.5                   # auto's own table


@pytest.mark.parametrize('date', [None, '', 'none', '0000-00', '1970-01', '17-05', '2017-13',
                                  '2017-5', '2017/05', '20170501', '２０１７-05', 2017])
def test_unknown_date_is_todays_behaviour_and_is_counted(date):
    panos = low_year() + [one('u', date), one('old', '2015-06')]
    if isinstance(date, int):               # never written by a source; era_year says None
        assert fs.era_year(date) is None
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
                       one('x', None, source='mapillary'), one('p', '2012-06',
                                                               source='panoramax')])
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
    assert 'no capture year' in prov['era']['auto_reason'] and 'reason' not in prov


# --- 2018 by its own reading
@pytest.mark.parametrize('true_h, moved', [(3.0, True), (2.5, False), (2.05, False)])
def test_2018_moves_only_when_its_photo_pairs_read_high(true_h, moved):
    panos = street('s', '2018-06', true_h)
    h, prov = heights(low_year() + panos)
    reading = prov['era']['mixed_readings']['2018-06']
    assert reading['height_m'] == pytest.approx(true_h, abs=0.03)
    assert reading['level'] == 'month' and reading['pairs'] >= tvh.MIN_PAIRS
    assert {h[p.pano_id] for p in panos} == {3.0 if moved else 2.5}
    assert prov['era']['moved'] == (len(panos) if moved else 0)


def test_2018_months_are_read_apart():
    old, new = street('o', '2018-05', 3.0), street('n', '2018-10', 2.5, e0=5000)
    h, _ = heights(low_year() + old + new)
    assert {h[p.pano_id] for p in old} == {3.0} and {h[p.pano_id] for p in new} == {2.5}


def test_a_thin_2018_month_takes_the_year_and_a_thin_year_nothing():
    thick, thin = street('o', '2018-05', 3.0), street('t', '2018-09', 3.0, n_ramps=4, e0=5000)
    r = tvh.month_readings(thick + thin)
    assert r['2018-09']['level'] == 'year' and r['2018-09']['height_m'] >= 2.8
    alone = tvh.month_readings(thin)
    assert alone['2018-09']['height_m'] is None and 0 < alone['2018-09']['pairs'] < 40
    h, prov = heights(low_year() + thin)
    assert {h[p.pano_id] for p in thin} == {2.5} and prov['era']['moved'] == 0
    assert any('no reading, so auto' in ln for ln in fs.era_lines(prov['era']))


def test_a_photo_listed_under_two_2018_months_does_not_stop_the_fuse():
    """A resumed or merged results file can hold one pano id twice, with two dates. Each
    month is read from its own rows; neither is dropped."""
    first = street('s', '2018-06', 3.0)
    again = [fs.replace(p, capture_date='2018-07') for p in first]
    h, prov = heights(low_year() + first + again)
    r = prov['era']['mixed_readings']
    assert sorted(r) == ['2018-06', '2018-07']
    assert r['2018-06'] == r['2018-07'] == tvh.month_readings(first)['2018-06']
    assert set(h[p.pano_id] for p in first) == {3.0}


def test_a_thin_2018_month_keeps_auto_when_the_read_months_disagree():
    """Google changed cameras during 2018. Where one read month is the old camera and
    another the new one, the pooled year says only which has more pairs, so a thin month
    must not take it."""
    old = street('o', '2018-05', 3.0, n_ramps=40)
    new = street('n', '2018-10', 2.5, e0=5000)
    thin = street('t', '2018-12', 2.5, n_ramps=4, e0=9000)
    h, prov = heights(low_year() + old + new + thin)
    r = prov['era']['mixed_readings']
    assert (r['2018-12']['level'], r['2018-12']['height_m']) == ('year', 3.0)   # the trap
    assert {h[p.pano_id] for p in thin} == {2.5}
    assert {h[p.pano_id] for p in old} == {3.0} and {h[p.pano_id] for p in new} == {2.5}
    assert prov['era']['mixed_months_disagree'] is True
    assert prov['era']['moved'] == len(old)
    assert any(ln.startswith('2018-12:') and 'read months disagree, so auto' in ln
               for ln in fs.era_lines(prov['era']))
    # where the read months agree, a thin month still takes the year (as before)
    h, prov = heights(low_year() + old + street('t', '2018-09', 3.0, n_ramps=4, e0=9000))
    assert prov['era']['mixed_months_disagree'] is False
    assert h['t000'] == 3.0 and prov['era']['mixed_readings']['2018-09']['level'] == 'year'


def test_2018_never_borrows_from_another_year():
    thin = street('t', '2018-09', 3.0, n_ramps=4)
    rich = street('r', '2017-09', 3.0, e0=5000)
    h, prov = heights(low_year() + rich + thin)
    assert prov['era']['mixed_readings']['2018-09']['height_m'] is None
    assert {h[p.pano_id] for p in thin} == {2.5}
    with pytest.raises(ValueError, match='one capture year'):
        tvh.month_readings(rich + thin)


def test_reading_ignores_order_duplicates_weak_dots_and_the_car():
    panos = street('s', '2018-06', 3.0)
    base = tvh.month_readings(panos)
    assert tvh.month_readings(panos[::-1] + panos[:5]) == base
    noisy = [fs.replace(p, detections=p.detections + [(90, 0.3, 0.7, 0.54), (91, 0.3, 0.97, 0.9)])
             for p in panos]
    assert tvh.month_readings(noisy) == base


def test_reading_survives_wrong_pairs():
    """A second, unrelated set of dots on every photo: chance pairs are taken away."""
    import random
    rng = random.Random(3)
    panos = [fs.replace(p, detections=p.detections + [
        (50 + k, rng.random(), rng.uniform(0.56, 0.7), 0.9) for k in range(4)])
        for p in street('s', '2018-06', 3.0)]
    assert tvh.month_readings(panos)['2018-06']['height_m'] == pytest.approx(3.0, abs=0.08)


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
    assert lines[0] == '- camera height mode `auto-era`: auto-era -> gsv-per-rig'
    assert any(ln.startswith('- 30 GSV panos raycast at 3 m') and '2015 30' in ln for ln in lines)
    assert fs.frame_suffix('auto-era') == '_auto-era'
    fuse_cli(run, '--camera-height-m', 'auto-era', name='sites')
    assert rr.fused_gsv_per_rig(run)


# --- planted faults: each of these must be caught by the checks above
@pytest.mark.parametrize('name, value, check', [
    ('GSV_ERA_THROUGH', 2016, test_boundary_years_and_the_rest_keep_auto),
    ('GSV_ERA_THROUGH', 2018, test_boundary_years_and_the_rest_keep_auto),
    ('GSV_ERA_MIXED', 2019, test_2018_months_are_read_apart),
    ('GSV_ERA_HIGH_M', 2.55, test_boundary_years_and_the_rest_keep_auto),
    ('GSV_FIRST_YEAR', 1900, lambda: test_unknown_date_is_todays_behaviour_and_is_counted('1970-01')),
    ('GSV_ERA_READING_MIN_M', 2.4,
     lambda: test_2018_moves_only_when_its_photo_pairs_read_high(2.5, False)),
    ('GSV_ERA_READING_MIN_M', 3.2,
     lambda: test_2018_moves_only_when_its_photo_pairs_read_high(3.0, True)),
    ('source_kind', lambda s: 'gsv', test_only_google_photos_move_or_are_counted),
    ('era_reading_moves', lambda r, bar, disagree: r['height_m'] is not None
     and r['height_m'] >= bar, test_a_thin_2018_month_keeps_auto_when_the_read_months_disagree),
    ('apply_gsv_rig_heights', lambda panos, a: panos,
     test_without_depth_the_others_stay_at_the_constant_not_at_a_stray_measurement),
])
def test_planted_faults_are_caught(monkeypatch, name, value, check):
    monkeypatch.setattr(fs, name, value)
    with pytest.raises((AssertionError, KeyError)):     # KeyError: a month never read
        check()
