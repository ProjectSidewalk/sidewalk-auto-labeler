"""The #223 tilt sheet's draw (scripts/tilt_review_sheet.py), from synthetic records."""
import csv
import io
import json
import math

import pytest

import numpy as np
import review_sheet
import tilt_review_sheet as trs
from PIL import Image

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
    ps += [pano(f'{r}-tk{j}-{i}', r, f'tk{j}', 'ok', 20.0) for r in 'ABC' for j in range(4) for i in range(2)]
    ps += [pano(f'{r}-steep', r, 'steep', 'ok', 42.0) for r in 'ABC']        # in neither control band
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
    monkeypatch.setattr(trs, 'N_CONTROLS', 9)
    monkeypatch.setattr(trs, 'N_TILTED_CONTROLS', 2)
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
    tilted = by['control_tilted']                                             # review S4
    assert sorted(r['run'] for r in tilted) == ['A', 'B'] and all(r['sfm_tilt_deg'] == '20.0000' for r in tilted)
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


def test_page_refuses_until_every_image_is_fetched_and_shuffles(tmp_path):
    """page refuses while a file is missing or empty (N21), and the card order is the seeded
    shuffle, not selection.csv's stratum-grouped order (review S5)."""
    ids = [str(100 + i) for i in range(8)]
    with open(tmp_path / 'selection.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=trs.COLS)
        w.writeheader()
        for pid in ids:
            w.writerow({'pano_id': pid, 'run': 'r', 'sequence': 's', 'stratum': 'control'})
    for d in ('img', 'pano'):
        (tmp_path / d).mkdir()
    pano = review_sheet.pano_script('x', _jpeg_bytes(Image.new('RGB', (64, 32), (90, 120, 150))))
    for pid in ids:
        (tmp_path / 'img' / f'{pid}.jpg').write_bytes(b'x')
        (tmp_path / 'pano' / f'{pid}.js').write_text(pano, encoding='ascii')
    (tmp_path / 'pano' / '103.js').unlink()                   # missing
    with pytest.raises(SystemExit, match='Run fetch first'):
        trs.page(tmp_path)
    (tmp_path / 'pano' / '103.js').write_text('', encoding='ascii')   # zero bytes: an interrupted write
    with pytest.raises(SystemExit, match='Run fetch first'):
        trs.page(tmp_path)
    assert not (tmp_path / 'index.html').exists()
    (tmp_path / 'pano' / '103.js').write_text(pano, encoding='ascii')
    html = trs.page(tmp_path).read_text(encoding='utf-8')
    assert '<details class="rs-panel rs-reference"' not in html          # no reference pano fetched: no section
    assert sorted(f.name for f in (tmp_path / 'grid').iterdir()) == sorted(f'{pid}.jpg' for pid in ids)
    assert Image.open(tmp_path / 'grid' / '100.jpg').size == (4 * trs.GRID_VIEW_PX, trs.GRID_VIEW_PX)
    (tmp_path / 'reference').mkdir()
    (tmp_path / 'reference' / f'{trs.REFERENCE_PANO}.js').write_text(pano, encoding='ascii')
    html = trs.page(tmp_path).read_text(encoding='utf-8')
    assert html.count('class="rs-ref-fig"') == len(trs.REFERENCE_ROLLS) and 'rolled 45 degrees' in html
    assert 'Rolled 10&deg;: looks fine' in html and 'Rolled 20&deg;: clearly tilted' in html
    assert '<details class="rs-panel rs-reference" open>' in html
    shown_order = [m for m in __import__('re').findall(r'<article class="rs-card" id="card-(\d+)"', html)]
    assert shown_order == sorted(ids, key=lambda pid: trs._rank('card', pid)) and shown_order != ids
    shown = html.split('<body>')[1].split('<script>')[0] + html.split('rsMount(')[1]   # body and card config
    for word in ('over_tilt', 'placeholder', 'stratum', 'sfm_tilt', 'control'):      # blind: nothing about pose
        assert word not in shown
    # The reference panorama must never be a card: page refuses it.
    with open(tmp_path / 'selection.csv', 'a', encoding='utf-8', newline='') as f:
        csv.DictWriter(f, fieldnames=trs.COLS).writerow({'pano_id': trs.REFERENCE_PANO, 'run': 'r', 'sequence': 's',
                                                          'stratum': 'control'})
    (tmp_path / 'img' / f'{trs.REFERENCE_PANO}.jpg').write_bytes(b'x')
    (tmp_path / 'pano' / f'{trs.REFERENCE_PANO}.js').write_text(pano, encoding='ascii')
    with pytest.raises(SystemExit, match='reference panorama'):
        trs.page(tmp_path)


def test_reference_panorama_is_not_a_card():
    """Jon must not see a card's scene, unrotated and labelled, before rating it."""
    rows = trs.read_selection(trs.OUT)
    ids = {r['pano_id'] for r in rows}
    assert len(ids) == 100 and trs.REFERENCE_PANO not in ids
    # Same rig, same drive: the reference strip shows that rig level, a prior for those cards.
    # Two cards share its sequence (closing check 2; recorded in docs, flagged in analysis).
    assert sum(r['sequence'] == trs.REFERENCE_SEQUENCE for r in rows) == 2


def _jpeg_bytes(img):
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=95)
    return buf.getvalue()


def _lean_deg(view):
    """Lean of the one dark vertical stripe in a perspective view: degrees from vertical,
    positive when its top is to the right. Uses the stripe's centre column in the top and
    bottom quarters."""
    a = np.asarray(view.convert('L'), dtype=float)
    n = a.shape[0]
    def centre(rows):
        cols = np.arange(a.shape[1])
        w = np.clip(128 - a[rows], 0, None)                   # dark pixels
        return float((w * cols).sum() / w.sum())
    top, bot = centre(slice(n // 8, n // 4)), centre(slice(3 * n // 4, 7 * n // 8))
    return math.degrees(math.atan2(top - bot, (7 * n // 8 + 3 * n // 4) / 2 - (n // 8 + n // 4) / 2))


def test_level_grid_views_keep_verticals_and_show_roll():
    """A synthetic equirect with one black vertical stripe at heading 0 (the front) and one at
    180 (the back): level, the stripe is vertical in the front and back views; rolled 10 deg, it
    leans 10 deg, top right in the front view and top left in the back view. The right view of a
    level horizon band keeps it at mid-height; rolled, the horizon moves."""
    w, h = 2048, 1024
    eq = np.full((h, w, 3), 230, dtype=np.uint8)
    for col in (w // 2, 0):                                  # heading 0 and 180
        eq[h // 8: 7 * h // 8, (col - 6) % w: (col - 6) % w + 12] = 0
    eq[:, w // 2 + w // 4 - 3: w // 2 + w // 4 + 3, :] = 230  # nothing at the right heading
    for roll, sign in ((0, 0), (10, 1), (-10, -1)):
        front = _lean_deg(trs.perspective(eq, 0, 240, roll_deg=roll))
        back = _lean_deg(trs.perspective(eq, 180, 240, roll_deg=roll))
        assert abs(front - sign * 10) < 1.0 and abs(back + sign * 10) < 1.0, (roll, front, back)
    # horizon: a level dark band at the equator, seen in the right view
    eq2 = np.full((h, w, 3), 230, dtype=np.uint8)
    eq2[h // 2 - 4: h // 2 + 4] = 0
    def band_row(v):
        a = np.asarray(v.convert('L'), dtype=float)[:, 100:140].mean(axis=1)
        return int(np.argmin(a))
    assert abs(band_row(trs.perspective(eq2, 90, 240)) - 120) <= 2
    up = band_row(trs.perspective(eq2, 90, 240, roll_deg=10))
    assert abs(up - 120) > 15                                # tan(10 deg) x f(=120) = 21 px
    strip = trs.level_grid_strip(Image.fromarray(eq), size=200)
    assert strip.size == (800, 200)


# The draw of synthetic() under SEED (N_SMALL_SEQS 5, N_CONTROLS 9 with 2 tilted), recorded
# 2026-12-11: any change to the seed or the ranking moves it.
GOLDEN_PICKS = ['A-big-8', 'A-big-9', 'A-ok1-2', 'A-ok3-1', 'A-ok6-0', 'A-s0-0', 'A-s1-0', 'A-s1-1', 'A-s7-0',
                'A-s7-1', 'A-tk3-0', 'B-ok6-2', 'B-ok9-0', 'B-s0-0', 'B-s0-2', 'B-tk3-0', 'C-ok5-1', 'C-ok9-2',
                'C-only']


def test_exclusions_seed_and_golden_picks(monkeypatch):
    """Review S5: the seeded picks are pinned (an alphabetical ranking or another SEED fails);
    the large/small split and control allocation come from all panos; over-tilt and controls
    honour exclusions; weights follow the available panos."""
    monkeypatch.setattr(trs, 'N_SMALL_SEQS', 5)
    monkeypatch.setattr(trs, 'N_CONTROLS', 9)
    monkeypatch.setattr(trs, 'N_TILTED_CONTROLS', 2)
    assert trs.SEED == 'tilt_check_223:20261211'
    ps = synthetic()
    rows = trs.draw(ps)
    picks = sorted(r['pano_id'] for r in rows if r['stratum'] != 'over_tilt')
    assert picks == GOLDEN_PICKS
    # three of the 12-pano sequence gone: 9 left, still always-included (sizes from all panos)
    gone = {'A-big-0', 'A-big-1', 'A-big-2', 'A-up'}
    after = trs.draw(ps, gone)
    big = [r for r in after if r['sequence'] == 'big']
    assert len(big) == 2 and all(r['seq_count'] == '9' and r['weight'] == '4.5000' for r in big)
    assert not gone & {r['pano_id'] for r in after}
    assert [r['pano_id'] for r in after if r['stratum'] == 'over_tilt'] == ['C-up']
    # a drawn control gone: replaced within its run, every other control unchanged
    ctrl = [r for r in rows if r['stratum'] == 'control']
    victim = ctrl[0]
    after = [r for r in trs.draw(ps, {victim['pano_id']}) if r['stratum'] == 'control']
    assert victim['pano_id'] not in {r['pano_id'] for r in after}
    assert sorted(r['run'] for r in after) == sorted(r['run'] for r in ctrl)
    assert len({r['pano_id'] for r in after} ^ {r['pano_id'] for r in ctrl}) == 2
    # N18: an UNDRAWN ordinary pano gone moves nothing (allocation counted before exclusions)
    undrawn = next(p['pano_id'] for p in ps if p['kind'] == 'ok' and p['run'] == 'A'
                   and p['pano_id'] not in {r['pano_id'] for r in rows})
    assert trs.draw(ps, {undrawn}) == rows
    # Closing check 5: a whole undrawn small sequence gone shrinks its run's eligible count, so the
    # between-sequence factor of that run's drawn small sequences becomes 8 / drawn, not 9 / drawn.
    drawn_seqs = {r['sequence'] for r in rows if r['stratum'] == 'placeholder' and r['run'] == 'A'}
    lost = next(f's{j}' for j in range(9) if f's{j}' not in drawn_seqs)
    after = trs.draw(ps, {p['pano_id'] for p in ps if p['run'] == 'A' and p['sequence'] == lost})
    a_small = [r for r in after if r['stratum'] == 'placeholder' and r['run'] == 'A' and r['sequence'] != 'big']
    n_drawn = len({r['sequence'] for r in a_small})
    assert a_small and n_drawn < 8
    for r in a_small:
        factor = float(r['weight']) / (int(r['seq_count']) / int(r['seq_drawn']))
        assert abs(factor - 8 / n_drawn) < 1e-3, (r, factor)


def test_allocate_refuses_too_few():
    with pytest.raises(ValueError):
        trs.allocate({'a': 5, 'b': 5, 'c': 5}, 2)                          # N9: not a bare StopIteration


def test_fetch_one_marks_only_a_graph_400_or_404_gone(monkeypatch, tmp_path):
    """Review S3: an image 404 (an expired signed URL) is a retryable failure, never 'gone',
    and the status does not leak between attempts (G14)."""
    import requests

    class R:
        def __init__(self, code, body=None):
            self.status_code, self._body, self.content = code, body or {}, b''

        def json(self):
            return self._body

    def run(script):
        it = iter(script)

        def get(url, **kw):
            r = next(it)
            if isinstance(r, Exception):
                raise r
            return r
        monkeypatch.setattr(requests, 'get', get)
        monkeypatch.setattr(trs.time, 'sleep', lambda s: None)
        return trs.fetch_one('123', 'tok', tmp_path / 'i.jpg', tmp_path / 'p.js')

    meta = R(200, {'thumb_2048_url': 'https://img'})
    assert run([meta, R(404)] * 3) == ('failed', 'image 404')
    assert run([meta, R(404), requests.Timeout(), requests.Timeout()]) == ('failed', 'Graph API: Timeout')
    assert run([R(404)]) == ('gone', 'Graph API 404')
    assert run([R(400)]) == ('gone', 'Graph API 400')
    assert run([R(500)] * 3) == ('failed', 'Graph API 500')
    assert run([meta, requests.Timeout()] * 3) == ('failed', 'image: Timeout')     # N20: not "200"
    assert run([R(200, {})]) == ('gone', 'Graph API: no thumb_2048_url')            # review 2 R6


def test_token_blank_env_and_atomic_write(monkeypatch, tmp_path):
    """Review 2 R6/G8: a blank env token falls through to .env; a failed write leaves no .tmp."""
    monkeypatch.setenv('MAPILLARY_ACCESS_TOKEN', '   ')
    monkeypatch.setattr(trs, 'ROOT', tmp_path)
    (tmp_path / '.env').write_text('OTHER=1\nMAPILLARY_ACCESS_TOKEN="from-dotenv"\n', encoding='utf-8')
    assert trs.token() == 'from-dotenv'
    (tmp_path / '.env').write_text('MAPILLARY_ACCESS_TOKEN=\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='not set'):
        trs.token()
    target = tmp_path / 'f.jpg'
    trs._write_atomic(target, b'one')
    monkeypatch.setattr(trs.os, 'replace', lambda a, b: (_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError):
        trs._write_atomic(target, b'two')
    assert target.read_bytes() == b'one' and not (tmp_path / 'f.jpg.tmp').exists()
    assert not (tmp_path / 'i.jpg').exists()


def test_select_records_and_checks_its_frame(tmp_path, monkeypatch):
    """Review S6: select writes the run records' fingerprint and refuses a changed frame."""
    def rec(pid, seq, rv):
        return json.dumps({'pano': {'panorama_id': pid, 'sequence_id': seq,
                                    'source_metadata': {'computed_rotation': rv}}}) + '\n'
    runs = tmp_path / 'runs'
    for run in trs.RUNS:
        (runs / run).mkdir(parents=True)
        (runs / run / 'results.jsonl').write_text(rec(run + '1', 's', LEVEL) + rec(run + '2', 't', TILTED),
                                                  encoding='utf-8')
    monkeypatch.setattr(trs, 'N_SMALL_SEQS', 9)
    monkeypatch.setattr(trs, 'N_CONTROLS', 9)
    monkeypatch.setattr(trs, 'N_TILTED_CONTROLS', 0)
    out = tmp_path / 'out'
    trs.select(runs, out)
    side = json.loads((out / 'selection.json').read_text(encoding='utf-8'))
    assert side['records']['laurens']['lines'] == 2 and len(side['records']['laurens']['sha256']) == 64
    trs.select(runs, out)                                                     # same frame: fine
    with open(runs / 'laurens' / 'results.jsonl', 'a', encoding='utf-8') as f:
        f.write(rec('new', 'u', TILTED))
    with pytest.raises(SystemExit, match='laurens'):
        trs.select(runs, out)
    monkeypatch.setattr(trs, 'OUT', out)                                      # main() writes to OUT
    trs.main(['select', '--runs-root', str(runs), '--accept-changed-records'])   # the CLI passes the flag
    # Review 2 R6/R11: same line count, other content; the seed or rule; a lost or broken record.
    trs.select(runs, out, accept_changed_records=True)
    body = (runs / 'laurens' / 'results.jsonl').read_text(encoding='utf-8')
    (runs / 'laurens' / 'results.jsonl').write_text(body.replace('laurens2', 'laurensX'), encoding='utf-8')
    with pytest.raises(SystemExit, match='laurens'):
        trs.select(runs, out)
    trs.select(runs, out, accept_changed_records=True)
    good = (out / 'selection.json').read_text(encoding='utf-8')
    (out / 'selection.json').write_text(good.replace(trs.SEED, 'other-seed'), encoding='utf-8')
    with pytest.raises(SystemExit, match='other-seed'):
        trs.select(runs, out)
    (out / 'selection.json').write_text('{broken', encoding='utf-8')
    with pytest.raises(SystemExit, match='not valid JSON'):
        trs.select(runs, out)
    (out / 'selection.json').unlink()
    with pytest.raises(SystemExit, match='does not'):
        trs.select(runs, out)
    (out / 'selection.json').write_text(good, encoding='utf-8')
    (runs / 'clovis' / 'results.jsonl').unlink()
    with pytest.raises(SystemExit, match='clovis'):
        trs.select(runs, out)
