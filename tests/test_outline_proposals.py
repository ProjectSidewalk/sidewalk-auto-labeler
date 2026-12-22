"""scripts/outline_proposals.py (issue 252): shapes from synthetic paint grids, and the marks adapters."""
import json

import numpy as np
import pytest
from PIL import Image

import outline_geom as og
import outline_proposals as op

H, W = 512, 1024            # 0.3516 deg per cell


def grid(*boxes):
    """Paint in rows r0:r1, columns c0:c1 (columns wrap)."""
    m = np.zeros((H, W), bool)
    for r0, r1, c0, c1 in boxes:
        m[np.ix_(range(r0, r1), np.arange(c0, c1) % W)] = True
    return m


def test_component_over_the_seam_is_one_unwrapped_shape():
    m, = op.seeded_shapes(grid((290, 300, 1014, 1034)), [(0.0, 0.575)])
    ring = op.shape_of(m)
    xs = [x for x, _ in ring]
    assert 0 <= ring[0][0] < 1 and max(xs) - min(xs) == pytest.approx(20 / W, abs=0.002)
    assert og.point_in_polygon(ring, 0.001, 0.575) and og.point_in_polygon(ring, 0.995, 0.575)
    assert not og.point_in_polygon(ring, 0.5, 0.575)


def test_near_fragments_join_and_far_ones_do_not():
    # one blank column at row ~270 is 0.35 deg; two are 0.70; nine are 3.1 deg but still inside the 0.02 snap radius (20 cells)
    near = grid((268, 272, 500, 510), (268, 272, 511, 516))
    far = grid((268, 272, 500, 510), (268, 272, 519, 524))
    seed = [(505.5 / W, 270 / H)]
    assert op.seeded_shapes(near, seed)[0].sum() == near.sum()
    assert op.seeded_shapes(far, seed)[0].sum() == 40
    assert len(op.upfront_shapes(grid((280, 284, 500, 510), (280, 284, 511, 516)))) == 1
    assert len(op.upfront_shapes(grid((280, 284, 500, 510), (280, 284, 519, 524)))) == 2


def test_two_seeds():
    one = grid((290, 300, 400, 440))
    a, b = op.seeded_shapes(one, [(405 / W, 295 / H), (435 / W, 295 / H)])
    assert a.any() and b.any() and not (a & b).any() and (a | b).sum() == one.sum()
    # Two crosswalks whose paint is close: each seed keeps its own whole, neither is cut up for the other.
    two = grid((290, 300, 400, 420), (290, 300, 421, 440))
    a, b = op.seeded_shapes(two, [(405 / W, 295 / H), (435 / W, 295 / H)])
    assert a[:, 400:420].sum() == 200 == a.sum() and b.sum() == 190


def test_too_little_paint_or_too_far_from_the_seed():
    seed = [(0.5, 0.575)]
    y = int(0.575 * H)
    assert op.seeded_shapes(grid((y, y + 1, 512, 515)), seed) == [None]              # 3 cells
    assert op.seeded_shapes(grid((y, y + 1, 512, 516)), seed)[0].sum() == 4
    assert op.seeded_shapes(grid((y, y + 9, 540, 560)), seed) == [None]              # 28 cells off, snap is 20.5
    assert op.seeded_shapes(grid(), seed) == [None] and op.upfront_shapes(grid()) == []


def test_upfront_needs_16_cells_below_the_gate():
    assert op.upfront_shapes(grid((300, 303, 100, 105))) == []                       # 15 cells
    assert len(op.upfront_shapes(grid((300, 304, 100, 104)))) == 1                   # 16
    assert op.upfront_shapes(grid((268, 272, 100, 140))) == []                       # last row 271 is above the gate
    assert len(op.upfront_shapes(grid((268, 273, 100, 140)))) == 1


def test_shape_corners():
    yy, xx = np.mgrid[:H, :W]
    disc = (yy - 330) ** 2 + (xx - 500) ** 2 <= 40 ** 2
    ring = op.shape_of(disc)
    assert 6 <= len(ring) <= 12
    assert og.point_in_polygon(ring, 500.5 / W, 330.5 / H) and not og.point_in_polygon(ring, 550 / W, 330 / H)
    assert 4 <= len(op.shape_of(grid((290, 300, 400, 440)))) <= 6                    # a box, its long sides bowed
    assert op.shape_of(grid((290, 300, 100, 500))) is None                           # 140 deg wide


def test_marks_adapters(tmp_path):
    recall = {'panos': {'a': {'missed': [{'x': .2, 'y': .6}, {'x': .3, 'y': .61, 'unsure': True}]}, 'b': {'missed': []}}}
    exh = {'panos': {'a': {'done': True, 'marks': [[.2, .6]], 'note': ''}, 'b': {'done': True, 'marks': []}}}
    f = tmp_path / 'e.json'
    f.write_text(json.dumps(recall))
    d = op.marks_source(f, ['a', 'b'])
    assert d['panos']['a']['seeds'] == [{'id': 's1', 'kind': 'mark', 'x': .2, 'y': .6, 'unsure': False},
                                       {'id': 's2', 'kind': 'mark', 'x': .3, 'y': .61, 'unsure': True}]
    assert d['panos']['b']['seeds'] == [] and d['sources'][0]['adapter'] == 'recall285'
    f.write_text(json.dumps(exh))
    d = op.marks_source(f, ['a'])
    assert d['sources'][0]['adapter'] == 'exh244' and len(d['panos']['a']['seeds']) == 1
    with pytest.raises(ValueError, match='1 of 1 panos'):
        op.marks_source(f, ['zzz'])


def test_files_round_trip_and_merge(tmp_path):
    (tmp_path / 'e.json').write_text(json.dumps({'panos': {'a': {'missed': [{'x': 420 / W, 'y': 295 / H}]}}}))
    Image.fromarray(np.where(grid((290, 300, 400, 440)), 2, 3).astype(np.uint8)).save(tmp_path / 'a.png')
    (tmp_path / 'ids').write_text('a\n')
    f = {k: str(tmp_path / f'{k}.json') for k in ('marks', 'vistas', 'hand', 'all')}
    op.main(['marks', '--export', str(tmp_path / 'e.json'), '--ids', str(tmp_path / 'ids'), '--out', f['marks']])
    op.main(['vistas_grid', '--seeds', f['marks'], '--grids', str(tmp_path), '--out', f['vistas']])
    hand = op.document([{'id': 'hand'}], {'a': {'proposals': [
        {'id': 'any', 'source': 'hand', 'seed': 's1', 'vertices': [[.98, .55], [.02, .55], [.02, .6]]}]}})
    (tmp_path / 'hand.json').write_text(json.dumps(hand))
    op.main(['merge', f['marks'], f['vistas'], f['hand'], '--out', f['all']])
    d = op.load(f['all'])
    assert [s['id'] for s in d['sources']] == ['marks', 'vistas_grid', 'hand']
    got = d['panos']['a']['proposals']
    assert [(q['source'], q['seed']) for q in got] == [('vistas_grid', 's1'), ('vistas_grid', None), ('hand', 's1')]
    assert got[2]['vertices'] == [[.98, .55], [1.02, .55], [1.02, .6]] and len({q['id'] for q in got}) == 3
    bad = dict(hand, panos={'a': {'proposals': [dict(hand['panos']['a']['proposals'][0], seed='s9')]}})
    with pytest.raises(ValueError, match='names a seed'):
        op.merge([op.load(f['marks']), bad | {'panos': {'a': {**bad['panos']['a'], 'mode': 'seeded', 'seeds': []}}}])
