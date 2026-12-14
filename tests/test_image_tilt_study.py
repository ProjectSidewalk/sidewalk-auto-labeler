"""image_tilt_study (#225): the line-lean fitting math, the 2AFC pair sheet, and the scoring.

No OpenCV, no torch, no imagery: 3D lines are projected into the four 90-degree views by
hand, and the fit must recover the up vector they were built around. The pair sheet is drawn
from panoramas of an analytic scene.
"""
import csv
import doctest
import math
import re

import numpy as np
import pytest
from PIL import Image

import image_tilt_study as its


def _project(points, yaw_deg, size=its.VIEW_PX):
    """Pixel coordinates of pano-frame points in the view at yaw_deg, or None if behind."""
    f = (size / 2) / math.tan(math.radians(its.VIEW_FOV_DEG) / 2)
    b = points @ its.view_matrix(yaw_deg)          # = (V.T @ p) row-wise
    if np.any(b[:, 2] <= 0.1):
        return None
    return np.stack([f * b[:, 0] / b[:, 2] + size / 2, f * b[:, 1] / b[:, 2] + size / 2], 1)


def _segments_for_lines(lines):
    """lines: list of (p0, p1) pano-frame points -> (normals, lengths, mids) over the four views."""
    normals, lengths, mids = [], [], []
    for yaw in its.VIEW_YAWS:
        segs = []
        for p0, p1 in lines:
            px = _project(np.array([p0, p1]), yaw)
            if px is None or np.any(px < 0) or np.any(px > its.VIEW_PX):
                continue
            segs.append(px.reshape(-1))
        if segs:
            n, ln, md = its.segment_normals(np.array(segs), yaw)
            normals.append(n)
            lengths.append(ln)
            mids.append(md)
    return np.vstack(normals), np.concatenate(lengths), np.vstack(mids)


def _scene(up, n_poles=24, road_dir=None, n_road=0, seed=0):
    """Poles (segments along `up`) around the camera, plus road-parallel ground lines."""
    rng = np.random.default_rng(seed)
    up = its.unit(up)
    e1 = its.unit(np.cross(up, [0.3, 0.1, 1.0]))
    e2 = np.cross(up, e1)
    lines = []
    for k in range(n_poles):
        a = 2 * math.pi * k / n_poles + rng.uniform(-0.1, 0.1)
        base = 8.0 * (math.cos(a) * e1 + math.sin(a) * e2) - 2.5 * up
        lines.append((base, base + rng.uniform(4, 7) * up))
    if n_road:
        r = its.unit(road_dir - np.dot(road_dir, up) * up)
        side = np.cross(up, r)
        for k in range(n_road):
            off = (k % 4 - 1.5) * 2.0
            for s in (1.0, -1.0):
                p0 = s * 4.0 * r + off * side - 2.5 * up
                lines.append((p0, p0 + s * rng.uniform(6, 30) * r))
    return lines


def test_tilt_and_direction_round_trip():
    for tilt, d in [(0.0, 0.0), (3.0, 45.0), (20.0, 200.0), (89.0, 359.0)]:
        t2, d2 = its.tilt_and_direction(its.up_from_tilt(tilt, d))
        assert abs(t2 - tilt) < 1e-9
        assert tilt == 0.0 or its.dir_diff_deg(d2, d) < 1e-9


def test_fit_recovers_up_from_vertical_segments():
    for tilt, d in [(0.0, 0.0), (4.0, 90.0), (12.0, 300.0)]:
        up = its.up_from_tilt(tilt, d)
        n, w, mids = _segments_for_lines(_scene(up))
        r = its.fit_up(n, w, mids)
        assert r is not None
        assert float(its.angle_deg(r['up'], up)) < 0.05
        assert r['n_support'] >= its.MIN_SUPPORT


def test_pole_gate_and_prior_beat_heavier_road_lines():
    """Road-parallel lines outweigh the poles, but their vanishing point is not up."""
    up = its.up_from_tilt(6.0, 120.0)
    lines = _scene(up, n_poles=12, road_dir=np.array([0.0, 0.0, 1.0]), n_road=16)
    n, w, mids = _segments_for_lines(lines)
    r = its.fit_up(n, w, mids)
    assert r is not None and float(its.angle_deg(r['up'], up)) < 0.1


def test_pole_gate_alone_rejects_the_road_lines():
    """With the level prior off, only the gate keeps the fit off the road's vanishing point."""
    up = its.up_from_tilt(10.0, 200.0)
    road = its.unit(np.array([0.0, 0.0, 1.0]) - up[2] * up)
    n, w, mids = _segments_for_lines(_scene(up, n_poles=24, road_dir=np.array([0.0, 0.0, 1.0]), n_road=32))
    gated = its.fit_up(n, w, mids, prior_sigma_deg=0)
    assert float(its.angle_deg(gated['up'], up)) < 0.1
    open_ = its.fit_up(n, w, mids, prior_sigma_deg=0, min_pole_deg=0)
    assert min(float(its.angle_deg(open_['up'], s * road)) for s in (1, -1)) < 5      # the trap is real


def test_rotations_turn_the_documented_way():
    """Axes (right, down, forward). The scene builder above uses view_matrix itself, so pin the signs here."""
    assert np.allclose(its.view_matrix(90.0) @ [0, 0, 1], [1, 0, 0])       # heading 90 looks right
    assert np.allclose(its.rodrigues([0, 0, 1], math.pi / 2) @ [1, 0, 0], [0, 1, 0])     # right-handed
    for a, b in [(its.LEVEL_UP, its.up_from_tilt(35.0, 200.0)), (its.LEVEL_UP, -its.LEVEL_UP)]:
        G = its.rotation_taking(a, b)
        assert np.allclose(G @ a, b) and np.isclose(np.linalg.det(G), 1.0)


def test_combine_ups_weights_by_inverse_variance_and_inflates_on_disagreement():
    level, two = its.LEVEL_UP, its.up_from_tilt(2.0, 90.0)
    up, sigma, n = its.combine_ups([level, two], [1.0, 2.0])
    assert n == 2 and its.tilt_and_direction(up)[0] == pytest.approx(0.4, abs=1e-3)      # weights 4 : 1
    assert sigma == pytest.approx(1 / math.sqrt(1.25))                                   # they agree: no inflation
    up, sigma, n = its.combine_ups([level, two], [0.5, 0.5])
    # each is 1 degree = 2 sigma off: reduced chi-square 8 / 2 = 4, so the sigma doubles
    assert n == 2 and sigma == pytest.approx(2 * 0.5 / math.sqrt(2), rel=1e-3)


def test_combine_ups_drops_an_outlier_view():
    ups = [its.up_from_tilt(5.0, 90.0)] * 3 + [its.up_from_tilt(40.0, 0.0)]
    up, sigma, n_used = its.combine_ups(ups, [1.0, 1.0, 1.0, 1.0])
    assert n_used == 3
    assert abs(its.tilt_and_direction(up)[0] - 5.0) < 1e-9


def test_pair_order_is_per_card_and_roughly_balanced():
    ids = [str(i) for i in range(400)]
    order = its.pair_order(ids)
    assert its.pair_order(ids[:7]) == {i: order[i] for i in ids[:7]}   # independent of the other cards
    n_orig = sum(v == 'original' for v in order.values())
    assert 160 < n_orig < 240
    assert its.card_rank(ids) == its.card_rank(list(reversed(ids)))
    assert its.card_rank(ids) != sorted(ids)                           # shuffled, whatever order they came in


def test_pair_sheet_page_hides_the_answer_key(tmp_path):
    panos = tmp_path / 'pano'
    panos.mkdir()
    rng = np.random.default_rng(0)
    for pid in ('111', '222', '333'):
        Image.fromarray(rng.integers(0, 255, (64, 128, 3), dtype=np.uint8)).save(panos / f'{pid}.png')
    est = tmp_path / 'est.csv'
    est.write_text('pano_id,estimator,tilt_deg,direction,confidence\n111,geocalib,10,90,1\n'
                   '222,geocalib,0,0,1\n333,lines,5,5,1\n', encoding='utf-8')
    n, skipped = its.build_pair_sheet(panos, est, 'geocalib', tmp_path / 'out')
    assert (n, skipped) == (2, 1)
    page = (tmp_path / 'out' / 'index.html').read_text(encoding='utf-8').lower()
    for word in ('levelled', 'original', its.PAIR_MAPPING.lower(), 'est_tilt'):
        assert word not in page
    key = (tmp_path / 'out' / its.PAIR_MAPPING).read_text(encoding='utf-8')
    assert 'pair-111' in key and 'skipped' in key


def _tilted_panos(tilt_deg, h=256):
    """{heading: (equirect, strip of the level scene)} of one analytic scene, seen by cameras whose
    up leans tilt_deg toward heading 90 and heading 0. The camera-to-scene rotations are written
    out here, so a sign error in the study's own helpers cannot cancel."""
    import tilt_review_sheet as trs
    lon = ((np.arange(2 * h) + 0.5) / (2 * h) - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    b = np.stack([np.cos(LAT) * np.sin(LON), -np.sin(LAT), np.cos(LAT) * np.cos(LON)], -1)

    def scene(v):
        return np.clip(128 + 110 * v * [1.0, -1.0, 1.0], 0, 255).astype(np.uint8)
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    to_scene = {90.0: np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]),      # takes (s, -c, 0) to (0, -1, 0)
                0.0: np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])}       # takes (0, -c, s) to (0, -1, 0)
    level = np.asarray(trs.level_grid_strip(Image.fromarray(scene(b)))).astype(float)
    return {d: (scene(b @ R.T), level) for d, R in to_scene.items()}


def test_pair_mapping_names_the_strip_that_is_levelled(tmp_path):
    """The answer key against the pixels: the strip it calls levelled shows the level scene."""
    panos = tmp_path / 'pano'
    panos.mkdir()
    made = _tilted_panos(20.0)
    rows, level = ['pano_id,estimator,tilt_deg,direction,confidence'], {}
    for i in range(1, 5):
        d = (90.0, 0.0)[i % 2]
        eq, level[str(i)] = made[d]
        Image.fromarray(eq).save(panos / f'{i}.png')
        rows.append(f'{i},geocalib,20,{d},1')
    est = tmp_path / 'est.csv'
    est.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    its.build_pair_sheet(panos, est, 'geocalib', tmp_path / 'out')
    with open(tmp_path / 'out' / its.PAIR_MAPPING, encoding='utf-8') as fh:
        key = list(csv.DictReader(fh))
    assert {r['a_is'] for r in key} == {'original', 'levelled'}            # both orders are exercised
    for r in key:
        card = np.asarray(Image.open(tmp_path / 'out' / 'img' / f"{r['card_id']}.jpg")).astype(float)
        h = (len(card) - 8) // 2
        off = {r['a_is']: np.abs(card[:h] - level[r['pano_id']]).mean(),
               r['b_is']: np.abs(card[h + 8:] - level[r['pano_id']]).mean()}
        assert off['levelled'] < 4 and off['original'] > 12, r


def test_pair_strips_are_equally_sharp():
    """A second resample on either strip would tell a rater which one was levelled."""
    import tilt_review_sheet as trs
    eq = np.repeat(np.random.default_rng(0).integers(0, 255, (512, 1024, 1), dtype=np.uint8), 3, axis=2)

    def sharpness(strip):
        g = np.asarray(strip.convert('L')).astype(float)
        return np.var(g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1])
    original, levelled = its.pair_strips(eq, its.up_from_tilt(6.0, 30.0), trs)
    assert sharpness(levelled) / sharpness(original) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize('argv', [['estimate', '--panos', 'x'], ['pair-sheet', '--panos', 'x', '--estimates', 'x']])
def test_imagery_and_estimates_are_refused_inside_the_repo(argv):
    with pytest.raises(SystemExit, match='inside the repository'):
        its.main(argv + ['--out', str(its.ROOT / 'docs' / 'data' / 'x')])


@pytest.mark.parametrize('bad', ['0/0', '1/1', '-1/2', '3', 'a/b'])
def test_shard_refuses_what_would_skip_panos(bad):
    assert its.parse_shard('2/3') == (2, 3)
    with pytest.raises(SystemExit, match='shard'):
        its.parse_shard(bad)


def test_best_threshold_counts_a_missing_estimate_as_not_tilted():
    assert its.best_threshold([20.0, None], [1.0, 2.0]) == (2.0, 0.75)
    assert its.best_threshold([20.0], [1.0, None]) == (1.0, 1.0)


def test_no_estimator_is_an_error():
    with pytest.raises(SystemExit, match='no estimator'):
        its.make_estimators([])


def test_docstring_examples():
    """Among them: best_threshold's tie goes to the larger threshold."""
    result = doctest.testmod(its)
    assert result.attempted > 10 and result.failed == 0


def test_score_sheet_prints_the_study_docs_tables(capsys):
    """Section 8 of the doc, from the committed estimates and verdicts."""
    data = its.ROOT / 'docs' / 'data' / 'tilt_check_223'
    its.main(['score-sheet', '--estimates', str(data / 'estimates_2026-12-12.csv'),
              '--verdicts', str(data / 'verdicts_jonf_2026-12-12.json'), '--selection', str(data / 'selection.csv'),
              '--threshold', '8.29', '--flag', '1090594409446165',
              '--reference-sequence', 'vngsVZuQaY9U4lF7zJ6dro', '--disagreements'])
    doc = (its.ROOT / 'docs' / 'image-tilt-study.md').read_text(encoding='utf-8')
    block = re.search(r'<!-- score -->\n(.*?)<!-- /score -->', doc, re.S).group(1)
    assert capsys.readouterr().out.strip() == block.replace('#####', '####').strip()
