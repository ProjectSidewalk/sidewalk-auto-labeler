"""scripts/outline_gt.py (issue 252): the built folder, what the page may not carry, --sealed, and the report."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

import outline_gt as gt
import outline_proposals as op

DATA = Path(__file__).parent / 'data'
IDS = [f'synthpano{k}' for k in range(8)]


def box(x0, x1, y0=.55, y1=.6):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def proposals(ids=IDS, sources=('vistas_grid', 'sam')):
    """Per pano: one mark, a shape for it from each source, and one unprompted shape."""
    return op.document([{'id': 'marks', 'export_sha256': 'm', 'question': 'q'}] + [{'id': s} for s in sources], {
        i: {'mode': 'seeded', 'seeds': [{'id': 's1', 'kind': 'mark', 'x': .4219, 'y': .575, 'unsure': False}],
            'proposals': [op.proposal(s, 's1', box(.40 + k / 100, .45), score=.876543) for k, s in enumerate(sources)]
            + [op.proposal(sources[0], None, box(.7, .75))]} for i in ids})


@pytest.fixture
def made(tmp_path):
    """run(out_name, *args, ids=, doc=) -> build args as given, the folder's path."""
    images = tmp_path / 'images'
    images.mkdir()
    for k, i in enumerate(IDS):
        Image.new('RGB', (64, 32), (30 * k, 90, 90)).save(images / f'{i}.jpg')
    (tmp_path / 'rubric.md').write_text('Outline **every** crossing & </script> it.\n')

    def run(name, *args, ids=IDS[:2], doc=None, out=None):
        (tmp_path / 'ids.txt').write_text('\n'.join(ids) + '\n')
        (tmp_path / 'p.json').write_text(json.dumps(doc or proposals()))
        out = out or tmp_path / name
        gt.main(['build', '--ids', str(tmp_path / 'ids.txt'), '--images', str(images), '--proposals', str(tmp_path / 'p.json'),
                 '--rubric', str(tmp_path / 'rubric.md'), '--sheet', 'synth', '--out', str(out), *args])
        return out
    run.tmp, run.images = tmp_path, images
    return run


def config(folder):
    page = (folder / 'index.html').read_text()
    return json.loads(re.search(r'^ogMount\((.*)\);$', page, re.M).group(1))


def test_build(made, tmp_path):
    out = made('page')
    for line in (out / 'SHA256SUMS_page').read_text().splitlines():
        digest, name = line.split('  ')
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert sorted(p.name for p in out.iterdir()) == ['SHA256SUMS_page', 'index.html', 'page_items.json', 'pano', 'proposals.json']
    assert not (tmp_path / 'page.partial').exists()
    page, cfg = (out / 'index.html').read_text(), config(out)
    assert '__OG_' not in page and page.count('</script>') == 1
    assert '<strong>every</strong> crossing &amp; &lt;/script&gt;' in page
    assert cfg['rubricText'] == 'Outline **every** crossing & </script> it.'
    assert [p['mode'] for p in cfg['panos']] == ['seeded'] * 2 and cfg['shownToRater'] == ['prior_verdict', 'rule_prediction']
    # one shape for the mark, from the first source; no unprompted one; and no score anywhere on the page
    assert [q['source'] for q in cfg['panos'][0]['proposals']] == ['vistas_grid']
    assert '0.876543' not in page and set(cfg['panos'][0]['proposals'][0]) == {'id', 'source', 'seed', 'vertices'}
    assert cfg['build']['proposals_sha256'] == hashlib.sha256((out / 'proposals.json').read_bytes()).hexdigest()
    node = shutil.which('node')
    if node:
        js = tmp_path / 'inline.js'
        js.write_text(re.search(r'<script>\n(.*)</script>', page, re.S).group(1))
        assert subprocess.run([node, '--check', str(js)], capture_output=True).returncode == 0
    with pytest.raises(ValueError, match='exists'):
        made('page')
    # a built page is an image store too, and gives the same pixels
    again = tmp_path / 'again'
    gt.main(['build', '--ids', str(tmp_path / 'ids.txt'), '--images', str(out), '--proposals', str(tmp_path / 'p.json'),
             '--rubric', str(tmp_path / 'rubric.md'), '--sheet', 'synth', '--out', str(again)])
    assert config(again)['itemsSha'] == cfg['itemsSha']


def test_saved_work_is_keyed_by_the_panos_not_the_rubric_or_shapes(made, tmp_path):
    base = config(made('one'))
    (tmp_path / 'rubric.md').write_text('Other words.\n')
    other = config(made('two', doc=proposals(sources=('sam',))))
    assert other['rubricSha'] != base['rubricSha'] and other['build']['proposals_sha256'] != base['build']['proposals_sha256']
    assert other['itemsSha'] == base['itemsSha']
    Image.new('RGB', (64, 32), (1, 2, 3)).save(made.images / f'{IDS[0]}.jpg')
    assert config(made('three'))['itemsSha'] != base['itemsSha']


def test_modes(made):
    args = ('--modes-seed', 'x', '--upfront-fraction', '0.35')
    out = made('a', *args, ids=IDS)
    cfg = config(out)
    assert [p['mode'] for p in cfg['panos']] == [p['mode'] for p in config(made('b', *args, ids=IDS))['panos']]
    up = [p for p in cfg['panos'] if p['mode'] == 'upfront']
    assert len(up) == 3 and len(cfg['panos']) == 8
    for p in up:                                     # the hidden mark reaches neither the page nor proposals.json
        assert p['seeds'] == [] and [q['seed'] for q in p['proposals']] == [None]
        assert json.loads((out / 'proposals.json').read_text())['panos'][p['id']]['seeds'] == []
        held = json.loads((out / 'page_items.json').read_text())['panos'][p['id']]['held_back_seeds']
        assert held[0]['x'] == .4219
    all_up = made('c', '--modes-seed', 'x', '--upfront-fraction', '1', ids=IDS[:2])
    assert '0.4219' not in (all_up / 'index.html').read_text()


def test_cold_shows_nothing_and_bad_input_is_refused(made):
    doc = proposals()
    for p in doc['panos'].values():
        p['mode'] = 'cold'
    cfg = config(made('cold', doc=doc))
    assert all(p['seeds'] == [] == p['proposals'] for p in cfg['panos']) and cfg['shownToRater'] == []
    with pytest.raises(ValueError, match='repeats'):
        made('twice', ids=[IDS[0], IDS[0]])
    with pytest.raises(ValueError, match='not NoSidewalk'):
        made('type', '--label-type', 'NoSidewalk')
    nosw = config(made('nosw', '--label-type', 'NoSidewalk', doc=dict(proposals(), label_type='NoSidewalk')))
    assert nosw['itemsSha'] != config(made('xw'))['itemsSha']             # one label type's work never loads in another's
    Image.new('RGB', (64, 33)).save(made.images / f'{IDS[0]}.jpg')
    with pytest.raises(ValueError, match='not 2:1'):
        made('shape')


def test_the_page_does_not_depend_on_where_it_was_built(made, tmp_path):
    (tmp_path / 'other').mkdir()
    a, b = made('one'), made('two', out=tmp_path / 'other/dir')
    assert (a / 'SHA256SUMS_page').read_text() == (b / 'SHA256SUMS_page').read_text()
    assert str(tmp_path) not in (a / 'page_items.json').read_text()


def test_shape_order(made):
    first = config(made('a', '--shape-order', 'sam,vistas_grid'))
    assert [q['source'] for p in first['panos'] for q in p['proposals']] == ['sam', 'sam']
    doc = proposals()
    doc['panos'][IDS[0]]['proposals'].pop(1)         # sam has nothing for this pano: the next source's shape
    mixed = config(made('b', '--shape-order', 'sam,vistas_grid', doc=doc))
    assert [q['source'] for p in mixed['panos'] for q in p['proposals']] == ['vistas_grid', 'sam']
    drawn = [[q['source'] for p in config(made(n, '--shape-seed', 'z', ids=IDS))['panos'] for q in p['proposals']] for n in 'cd']
    assert drawn[0] == drawn[1] and set(drawn[0]) == {'sam', 'vistas_grid'}


def test_sealed(made, tmp_path, capsys):
    ok = proposals()
    for p in ok['panos'].values():
        p['proposals'] = p['proposals'][:2]
    allow = ('--sealed-sources', 'sam')
    made('fine', '--sealed', *allow, doc=ok)
    assert '2 panos' in capsys.readouterr().out

    def refused(doc=ok, *args, out=None):
        with pytest.raises(SystemExit) as e:
            made('no', '--sealed', *(args or allow), doc=doc, out=out)
        got = capsys.readouterr()
        assert 'synthpano' not in str(e.value) + got.out + got.err and e.value.__suppress_context__
        return str(e.value)
    assert 'not at one of' in refused(proposals())
    # sources by list: marks and vistas_grid, others only when named, and never one that fed the systems under test
    assert 'sam' in refused(ok, '--title', 'x')
    for s in (*gt.SEALED_REFUSED, 'massdot_crosswalk_poly'):
        more = dict(ok, sources=ok['sources'] + [{'id': s}])
        assert s in refused(more) and s in refused(more, '--sealed-sources', f'sam,{s}')

    def with_shape(seed, ring):
        doc = json.loads(json.dumps(ok))
        doc['panos'][IDS[0]]['proposals'].append(op.proposal('vistas_grid', seed, ring))
        return doc
    assert 'not at one of' in refused(with_shape('s9', box(.40, .45)))               # no such mark on that pano
    assert 'too far from' in refused(with_shape('s1', box(.78, .83)))                # 131 deg from the mark
    assert 'too far from' in refused(with_shape('s1', box(.40, .70)))                # holds it, but runs on
    other = json.loads(json.dumps(ok))
    other['panos'][IDS[0]]['seeds'][0]['kind'] = 'detection'
    assert 'not the rater' in refused(other)                                         # a seed must be his own mark
    nameless = json.loads(json.dumps(ok).replace('"sam"', '""'))
    for named in ('', 'sam,'):
        assert "['']" in refused(nameless, '--sealed-sources', named)                # an empty name vouches for nothing
    assert 'massdot' in refused(dict(ok, sources=ok['sources'] + [{'id': 'MassDOT'}]), '--sealed-sources', 'sam,MassDOT').lower()
    assert 'upfront' in refused(ok, *allow, '--modes-seed', 'x', '--upfront-fraction', '0.5')
    (tmp_path / 'repo/.git').mkdir(parents=True)
    assert 'git work tree' in refused(ok, out=tmp_path / 'repo/sub/page')
    (made.images / f'{IDS[1]}.jpg').unlink()
    assert 'withheld' in refused(ok)                 # an ordinary error would have named the pano


def test_report_counts():
    """tests/data/outline_export_expected.json, its second pano finished as a hidden-mark pano: in band there are
    two shapes (one kept, one refused); one mark lies in the refused place, one 0.9 deg outside the outline."""
    e = json.loads((DATA / 'outline_export_expected.json').read_text())
    b = e['panos']['b']
    drawn = dict(e['panos']['a']['polygons'][1], id='p1', vertices=box(.2, .25), seed=None)
    far = dict(drawn, id='p2', vertices=box(.8, .82, .515, .525), active_ms=2000)
    swapped = {'id': 'v2', 'source': 'vistas_grid', 'seed': None, 'vertices': box(.2, .225), 'status': 'replaced',
               'polygon_id': 'p1', 't_shown_ms': 0, 't_decided_ms': 34000}
    drawn['replaces'] = ['v2']
    b.update(done=True, active_ms=60000, polygons=[drawn, far], proposals=b['proposals'] + [swapped])
    marks = {'panos': {'b': {'missed': [{'x': .2525, 'y': .575}, {'x': .5, 'y': .575}, {'x': .81, 'y': .52}]}, 'a': {'missed': []}}}
    text = gt.report(e, marks, tol_deg=2.0)
    assert 't: 2 of 2 panos done' in text
    lines = [re.sub(r' +', ' ', s.strip()) for s in text.splitlines()]
    for want in (
            'seeded: n 1, median 2.0 s (2.0 to 2.0)', 'upfront: n 1, median 60.0 s (60.0 to 60.0)',
            'by outcome, accepted: n 1, median 4.3 s (4.3 to 4.3)', 'by outcome, rejected: n 1, median 2.0 s (2.0 to 2.0)',
            'by outcome, drawn at a mark: n 1, median 34.0 s (34.0 to 34.0)', 'by outcome, drawn cold: n 1, median 2.0 s (2.0 to 2.0)',
            'by shape source, vistas_grid: n 3, median 4.3 s (3.1 to 19.1)',
            'vistas_grid, kept as offered: 1 of 3 (33%, 6 to 79); in band 1 of 3 (33%, 6 to 79)',
            'vistas_grid, kept, then a corner moved: 0 of 3 (0%, 0 to 56); in band 0 of 3 (0%, 0 to 56)',
            'vistas_grid, rejected: 1 of 3 (33%, 6 to 79); in band 1 of 3 (33%, 6 to 79)',
            'vistas_grid, IoU of replaced shapes with the outline: n 1, median 0.49, range 0.49 to 0.49',   # half as wide; the wider edges bow more
            'drawn with no suggested shape: 2 of 4 (50%, 15 to 85); in band 1 of 3 (33%, 6 to 79); beyond the gate 1 of 1 (100%, 21 to 100)',
            'outlined: 2 of 2 (100%, 34 to 100); in band 2 of 2 (100%, 34 to 100)',
            'Panos whose earlier marks were hidden: 1',
            'at 0 deg: earlier marks in no outline: in band 2 of 2 (100%, 34 to 100); beyond the gate, not asked for: 0 of 1',
            'at 1 deg: earlier marks in no outline: in band 1 of 2 (50%, 9 to 91); beyond the gate, not asked for: 0 of 1',
            'at 0 deg: outlines with no earlier mark: in band 1 of 1 (100%, 21 to 100); beyond the gate, not asked for: 0 of 1',
            'at 2 deg (the tolerance asked for): outlines with no earlier mark: in band 0 of 1 (0%, 0 to 79); beyond the gate, not asked for: 0 of 1'):
        assert want in lines, want + '\n\n' + text
    assert '-0' not in text and 'clustered in panoramas' in text
    # every crosswalk was asked for: the far ones count too
    far_too = gt.report(dict(e, exhaustive_scope='all_visible'), marks)
    assert 'earlier marks in no outline: in band 2 of 2 (100%, 34 to 100); beyond the gate 0 of 1 (0%, 0 to 79)' in far_too
    # a kept shape whose corner he moved is not one that was right as offered
    kept = next(g for p in e['panos'].values() for g in p['polygons'] if g['origin'] == 'proposal')
    kept['origin'] = 'edited'
    text = gt.report(e)
    assert 'kept as offered: 0 of 3 (0%' in text and 'kept, then a corner moved: 1 of 3 (33%' in text
    e['panos']['b']['done'] = False
    assert 't: 1 of 2 panos done' in gt.report(e) and 'upfront' not in gt.report(e)


def test_rate_and_median():
    assert gt._rate(0, 53) == '0 of 53 (0%, 0 to 7)' and '-0' not in ''.join(gt._rate(0, n) for n in range(1, 200))
    assert gt._median([.2, .4, .6, .8]) == pytest.approx(.5) and gt._median([.2, .4, .9]) == .4


def test_a_shape_that_reaches_the_gate_is_in_band():
    """The gate lies at y 0.53125 and the rig mask at 0.7722: one corner on the near side is enough."""
    assert gt._band([.50, .54], 5.625) == 'in band'
    assert gt._band([.50, .53], 5.625) == 'beyond the gate'
    assert gt._band([.70, .90], 5.625) == 'in band'
    assert gt._band([.80, .90], 5.625) == 'under the rig mask'
