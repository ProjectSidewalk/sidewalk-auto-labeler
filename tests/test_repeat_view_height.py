"""Camera height from repeat views (scripts/repeat_view_height.py): it recovers a planted
height, abstains when it should, and reaches fusion through --camera-height-m repeat-view."""
import json
import math

import pytest

import eval_sites as es
import fuse_sites as fs
import geo
import repeat_view_height as rvh
from test_fuse_sites import FRAME, make_pano


def _record(pano, creator, captured_ms, model='Max'):
    return {'detections': [{'x_normalized': x, 'y_normalized': y, 'confidence': c}
                           for _, x, y, c in pano.detections],
            'label_type': 'CurbRamp',
            'pano': {'panorama_id': pano.pano_id, 'lat': pano.lat, 'lng': pano.lng,
                     'camera_heading': pano.camera_heading, 'camera_pitch': None,
                     'camera_roll': None, 'capture_date': '2026-06', 'source': pano.source,
                     'camera_model': model,
                     'source_metadata': {'creator': {'username': creator},
                                         'captured_at': captured_ms}}}


def _town(path, height, corners=60, same_drive=False, source='mapillary', creator='ann'):
    """Ramps 60 m apart along a street, each seen from both sides by two drives."""
    records = []
    for i in range(corners):
        e = 60.0 * i
        for drive, north in enumerate((-7.0, 9.0)):
            for j, offset in enumerate((-4.0, 3.0)):
                pano = make_pano(f'{creator}-{i}-{drive}-{j}', e + offset, north,
                                 [(e, 0.0, 0.9)], source=source, height=height)
                seconds = 10 * i if same_drive else 10 * i + 1e5 * drive
                records.append(_record(pano, creator, 1000 * (1.7e9 + seconds + j)))
    path.write_text('\n'.join(map(json.dumps, records)) + '\n', encoding='utf-8')
    return path


@pytest.mark.parametrize('height', [2.34, 2.6, 3.3])
def test_recovers_a_planted_height(tmp_path, height):
    heights, groups = rvh.pano_heights(_town(tmp_path / 'results.jsonl', height))
    g = groups['ann | Max']
    assert g.accepted and g.height_m == pytest.approx(height, abs=0.02)
    assert len(heights) == g.panos == 240


@pytest.mark.parametrize('corners, same_drive, reason', [
    (60, True, 'no repeat views'),            # one drive shares its GPS error: no evidence
    (12, False, 'under 100 detections')])
def test_abstains_without_enough_repeat_views(tmp_path, corners, same_drive, reason):
    heights, groups = rvh.pano_heights(
        _town(tmp_path / 'results.jsonl', 3.3, corners, same_drive))
    assert heights == {} and groups['ann | Max'].reason == reason


@pytest.mark.parametrize('change, reason', [
    ({}, ''), ({'start_spread_m': 0.06}, 'depends on the starting height'),
    ({'se_m': 0.11}, 'standard error too large'), ({'se_m': math.nan}, 'standard error too large'),
    ({'blocks': 9}, 'under 10 blocks'), ({'height_m': 4.6}, 'implausible height')])
def test_abstain_rule(change, reason):
    good = dict(height_m=2.5, start_spread_m=0.01, se_m=0.02, detections=500, blocks=50, panos=900)
    assert rvh.accept(rvh.GroupHeight(**{**good, **change})) == reason


def test_the_same_photo_uploaded_twice_is_not_a_repeat_view():
    import numpy as np
    dup = np.array([[0, 0, .5, .6], [.2, 0, .5, .6], [6, 0, .3, .6]])
    pairs = rvh.cross_drive_pairs(np.zeros((3, 2)), np.array([0, 1, 1]),
                                  np.array([0., 1e6, 2e6]), dup, 3.0)
    assert sorted(map(tuple, pairs)) == [(0, 2), (1, 2)]


def test_repeat_view_reaches_fusion_and_is_recorded(tmp_path):
    src = _town(tmp_path / 'results.jsonl', 3.3)
    out = tmp_path / 'sites.jsonl'
    fs.main([str(src), '--camera-height-m', 'repeat-view', '--out', str(out)])
    sites = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert len(sites) == 60                   # one per ramp, on the ramp
    e, n = FRAME.to_enu(sites[0]['lat'], sites[0]['lng'])
    assert abs(e - 60 * round(e / 60)) < 0.3 and abs(n) < 0.3
    meta = json.loads((tmp_path / 'sites_meta.json').read_text(encoding='utf-8'))
    recorded = json.dumps(meta)
    assert '"mode": "repeat-view"' in recorded and '1 of 1 groups calibrated' in recorded


def test_an_abstaining_group_falls_back_to_the_default(tmp_path):
    src = _town(tmp_path / 'results.jsonl', 3.3, corners=12)
    panos, _, height, provenance = fs.load_at_height(src, fs.HEIGHT_REPEAT_VIEW)
    assert height == geo.PER_RIG and all(p.camera_height_m is None for p in panos)
    counts = fs.resolved_height_counts(panos, fs.FuseParams(camera_height_m=height), provenance)
    assert (counts['mode'], counts['applied'], counts['fallback']) == ('repeat-view', 0, 48)
    line = fs.height_resolution_lines('repeat-view', panos,
                                      fs.FuseParams(camera_height_m=height), provenance)[0]
    assert line == '- camera height mode `repeat-view`: repeat-view -> 0 of 1 groups calibrated'


def test_gsv_is_refused(tmp_path):
    with pytest.raises(ValueError, match='crowdsourced sources only'):
        fs.load_at_height(_town(tmp_path / 'results.jsonl', 2.5, 2, source='launch'),
                          fs.HEIGHT_REPEAT_VIEW)


def test_eval_sites_takes_repeat_view_but_not_auto():
    assert es.eval_height_arg('repeat-view') == fs.HEIGHT_REPEAT_VIEW
    with pytest.raises(ValueError):
        es.eval_height_arg('auto')
