"""The #223 tilt sheet's draw (scripts/tilt_review_sheet.py), from synthetic records."""
import csv
import json
import math

import pytest

import tilt_review_sheet as trs

LEVEL = [math.pi / 2, 0.0, 0.0]            # exactly level: the placeholder
TILTED = [math.pi / 2, 0.1, 0.0]           # an ordinary pose, a few degrees off
UPSIDE = [math.pi, 0.0, 0.0]               # over-tilt


def pano(pid, run, seq, kind, tilt=None):
    return {'pano_id': pid, 'run': run, 'sequence': seq, 'kind': kind,
            'tilt': tilt if tilt is not None else {'placeholder': 0.0, 'ok': 5.0, 'over_tilt': 170.0}[kind]}


def synthetic():
    """Run A: one 12-pano placeholder sequence (always in) and 9 small ones; run B: 3 small;
    run C: 1 single-pano sequence; 2 over-tilt; ordinary panos in 12 sequences per run."""
    ps = [pano(f'A-big-{i}', 'A', 'big', 'placeholder') for i in range(12)]
    ps += [pano(f'A-s{j}-{i}', 'A', f's{j}', 'placeholder') for j in range(9) for i in range(1 + j % 3)]
    ps += [pano(f'B-s{j}-{i}', 'B', f't{j}', 'placeholder') for j in range(3) for i in range(4)]
    ps += [pano('C-only', 'C', 'u0', 'placeholder')]
    ps += [pano('A-up', 'A', 'x', 'over_tilt'), pano('C-up', 'C', 'y', 'over_tilt')]
    ps += [pano(f'{r}-ok{j}-{i}', r, f'ok{j}', 'ok') for r in 'ABC' for j in range(12) for i in range(3)]
    return ps


def test_classify_matches_the_rules():
    assert trs.classify(LEVEL) == 'placeholder'
    assert trs.classify(TILTED) == 'ok'
    assert trs.classify(UPSIDE) == 'over_tilt'
    assert trs.classify(None) is None and trs.classify([1, 2]) is None
    # B1: level, but acos reads 1.207e-6 deg (two float steps below up = 1.0)
    assert trs.classify([1.4657859134922, -0.66736256892659, 0.66736256892659]) == 'placeholder'


def test_draw_strata_allocation_weights_and_stability(monkeypatch, tmp_path):
    """8. The three strata and the always-included sequence; the allocation and the weights;
    no pano drawn twice; a stable seed; an excluded pano changes only its own sequence."""
    monkeypatch.setattr(trs, 'N_SMALL_SEQS', 5)
    monkeypatch.setattr(trs, 'N_CONTROLS', 7)
    ps = synthetic()
    rows = trs.draw(ps)
    by = {s: [r for r in rows if r['stratum'] == s] for s in trs.STRATA}
    assert {r['pano_id'] for r in by['over_tilt']} == {'A-up', 'C-up'}
    assert all(r['weight'] == '1' for r in by['over_tilt'])
    ph = by['placeholder']
    big = [r for r in ph if r['sequence'] == 'big']
    assert len(big) == 2 and all(r['weight'] == '6.0000' for r in big)        # 1 x 12/2
    # small sequences: 13 over runs A 9, B 3, C 1 -> 5 drawn as A 3, B 1, C 1
    small_seqs = {(r['run'], r['sequence']) for r in ph if r['sequence'] != 'big'}
    assert sorted(run for run, _ in small_seqs) == ['A', 'A', 'A', 'B', 'C']
    assert trs.allocate({'A': 9, 'B': 3, 'C': 1, 'D': 0}, 5) == {'A': 3, 'B': 1, 'C': 1, 'D': 0}
    for r in ph:
        if r['sequence'] == 'big':
            continue
        n_seqs = {'A': 9, 'B': 3, 'C': 1}[r['run']] / {'A': 3, 'B': 1, 'C': 1}[r['run']]
        assert int(r['seq_drawn']) == min(2, int(r['seq_count']))
        assert float(r['weight']) == pytest.approx(n_seqs * int(r['seq_count']) / int(r['seq_drawn']), abs=1e-4)
    assert [r for r in ph if r['run'] == 'C'][0]['weight'] == '1.0000'
    ctrl = by['control']
    assert len(ctrl) == 7 and len({(r['run'], r['sequence']) for r in ctrl}) == 7       # one per sequence
    assert sorted(r['run'] for r in ctrl).count('A') == 3                     # remainder to the largest runs
    assert all(r['sfm_tilt_deg'] == '5.0000' and r['weight'] == '' for r in ctrl)
    ids = [r['pano_id'] for r in rows]
    assert len(ids) == len(set(ids))
    assert trs.draw(ps) == rows                                              # a stable seed
    by_id = lambda rs_: sorted(rs_, key=lambda r: r['pano_id'])               # noqa: E731
    assert by_id(trs.draw(list(reversed(ps)))) == by_id(rows)                # input order does not matter
    # exclude one drawn small-sequence pano: only its sequence's rows change
    victim = next(r for r in ph if r['sequence'] != 'big' and int(r['seq_count']) > 2)
    after = trs.draw(ps, {victim['pano_id']})
    key = (victim['run'], victim['sequence'])
    assert [r for r in after if (r['run'], r['sequence']) != key] == [r for r in rows if (r['run'], r['sequence']) != key]
    mine = [r for r in after if (r['run'], r['sequence']) == key]
    assert victim['pano_id'] not in {r['pano_id'] for r in mine} and len(mine) == 2
    assert mine[0]['seq_count'] == str(int(victim['seq_count']) - 1)
    # a single-pano sequence gone: its run draws its next-ranked sequence, nothing else moves
    after_c = trs.draw(ps, {'C-only'})
    assert 'C-only' not in {r['pano_id'] for r in after_c}
    assert [r for r in after_c if r['run'] != 'C'] == [r for r in rows if r['run'] != 'C']


def test_load_panos_reports_missing_runs_and_keeps_a_pano_once(tmp_path):
    def rec(pid, seq, rv):
        return json.dumps({'pano': {'panorama_id': pid, 'sequence_id': seq,
                                    'source_metadata': {'computed_rotation': rv}}}) + '\n'
    (tmp_path / 'r1').mkdir()
    (tmp_path / 'r2').mkdir()
    (tmp_path / 'r1' / 'results.jsonl').write_text(rec('1', 's', LEVEL) + rec('1', 's', LEVEL) + rec('2', 's', None),
                                                   encoding='utf-8')
    (tmp_path / 'r2' / 'results.jsonl').write_text(rec('1', 's', LEVEL) + rec('3', 't', UPSIDE), encoding='utf-8')
    panos, missing, dup = trs.load_panos(tmp_path, ('r1', 'r2', 'r3'))
    assert missing == ['r3']
    assert [(p['pano_id'], p['run'], p['kind']) for p in panos] == [('1', 'r1', 'placeholder'), ('3', 'r2', 'over_tilt')]
    assert dup == [('1', 'r1', 'r2')]


def test_page_refuses_until_every_image_is_fetched(tmp_path):
    with open(tmp_path / 'selection.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=trs.COLS)
        w.writeheader()
        for pid in ('111', '222'):
            w.writerow({'pano_id': pid, 'run': 'r', 'sequence': 's', 'stratum': 'control'})
    for d in ('img', 'pano'):
        (tmp_path / d).mkdir()
    (tmp_path / 'img' / '111.jpg').write_bytes(b'x')
    (tmp_path / 'pano' / '111.js').write_text('', encoding='ascii')
    (tmp_path / 'img' / '222.jpg').write_bytes(b'x')          # its pano file is missing
    with pytest.raises(SystemExit, match='Run fetch first'):
        trs.page(tmp_path)
    assert not (tmp_path / 'index.html').exists()
    (tmp_path / 'pano' / '222.js').write_text('', encoding='ascii')
    html = trs.page(tmp_path).read_text(encoding='utf-8')
    assert 'id="card-111"' in html and 'id="card-222"' in html
    shown = html.split('<body>')[1].split('<script>')[0] + html.split('rsMount(')[1]   # body and card config
    for word in ('over_tilt', 'placeholder', 'stratum', 'sfm_tilt', 'control'):      # blind: nothing about pose
        assert word not in shown
