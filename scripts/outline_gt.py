"""Outline ground truth (issue 252): build a page where the rater outlines every crosswalk of each panorama,
starting from suggested shapes, and report on what he exports. Schema, rubric and sources: docs/outline-gt.md.

`build` writes a self-contained folder (open index.html from disk): the page, one pano/<id>.js per panorama
(the JPEG bytes as they are, base64), page_items.json (every input's hash, seeds held back from the page),
proposals.json (the suggestions as shown) and SHA256SUMS_page, written last. Built pages hold imagery: never
commit one. Saved work is keyed by the panoramas and their pixels, not by the rubric or the suggestions, so
either can be fixed and the page rebuilt without losing any.

A pano's mode: `seeded` shows the rater's earlier marks and the shapes made for them; `upfront` hides the marks
and shows the unprompted shapes; `cold` shows neither. --modes-seed draws upfront panos at random.

--sealed is for a set whose evaluation is still running: counts only on stdout; every shape at one of the rater's own
marks on that pano (outline_proposals.at_mark); only the sources marks and vistas_grid, others when --sealed-sources
names them, and never one that fed the systems under test; no upfront pano; no output inside a git work tree.

`report` prints counts and no pano id.

Usage:
    python scripts/outline_gt.py build --ids ids.txt --images <dir of <id>.jpg> --proposals proposals.json \\
        --rubric docs/outline-gt-rubric.md --sheet outline_252_recall285_pilot --out <dir> \\
        --modes-seed 252-pilot-modes-v1 --upfront-fraction 0.35
    python scripts/outline_gt.py report <export.json> --marks <earlier export> --tol-deg 2.0
"""
import argparse
import hashlib
import html
import io
import json
import math
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import detectors  # noqa: E402
import outline_geom as og  # noqa: E402
import outline_proposals as op  # noqa: E402
import review_sheet as rs  # noqa: E402
from detectors.registry import CROSSWALK, spec_for  # noqa: E402

PAGE_JS, PAGE_HTML = HERE / 'outline_page.js', HERE / 'outline_page.html'
PANNELLUM = 'https://cdn.jsdelivr.net/npm/pannellum@2.5.7/build/pannellum'
PANNELLUM_SRI = {'js': 'sha384-ynERiwwVeRMDw4sOcewUSlt3GqiEr7HYphSk4Hh0iDivZBoXpRf7nC6ULoJ9mSxc',
                 'css': 'sha384-r9OnhfpOsYbUcBsiA2HDe+U8gpr4hjc6k0a3ClCY7/U6QYh+MugK4+LiX0fHWFpH'}
SCOPES = ('within_gate', 'all_visible')
IDLE_CAP_MS = 30000
SEALED_ALLOWED = ('marks', 'vistas_grid')                         # any other source has to be named
SEALED_REFUSED = ('massdot', 'osm', 'detector', 'opus_finder')     # they fed, or are, the systems under test
TOLERANCES = (0.0, 1.0, 2.0, 3.6)


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# --- build ----------------------------------------------------------------------------------


def rubric_html(text):
    """The rubric's Markdown as HTML: paragraphs and **bold** only, everything else as typed.

        >>> rubric_html('One **two**\\nthree.\\n\\nA < b')
        '    <p>One <strong>two</strong> three.</p>\\n    <p>A &lt; b</p>'
    """
    paras = [' '.join(p.split()) for p in re.split(r'\n\s*\n', text.strip())]
    return '\n'.join('    <p>' + re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html.escape(p, quote=False)) + '</p>'
                     for p in paras)


def pano_bytes(images, pid):
    """A pano's JPEG bytes from <dir>/<id[:2]>/<id>.jpg, <dir>/<id>.jpg or a page's [pano/]<id>.js."""
    pid = rs._check_id(pid, 'pano_id', rs.PANO_ID_RE)
    for p in (images / pid[:2] / f'{pid}.jpg', images / f'{pid}.jpg'):
        if p.is_file():
            return p.read_bytes()
    for p in (images / f'{pid}.js', images / 'pano' / f'{pid}.js'):
        if p.is_file():
            import base64
            return base64.b64decode(re.search(r'base64,([^"]+)"', p.read_text(encoding='ascii')).group(1))
    raise ValueError(f'no image for pano {pid}')


def check_pannellum():
    """The page loads the viewer review_sheet.js pins; refuse if the two ever differ."""
    js = (HERE / 'review_sheet.js').read_text(encoding='utf-8')
    if any(v not in js for v in (PANNELLUM, *PANNELLUM_SRI.values())):
        raise ValueError('the Pannellum URL or integrity hashes differ from scripts/review_sheet.js')


def assign_modes(panos, ids, modes_seed=None, upfront_fraction=0.0):
    """{pano: mode}. With a seed, round(fraction * n) panos drawn over the sorted ids are upfront and the rest
    seeded; without one, each keeps the mode in the proposals file."""
    if modes_seed is None:
        return {i: panos[i]['mode'] for i in ids}
    up = set(random.Random(modes_seed).sample(sorted(ids), round(upfront_fraction * len(ids))))
    return {i: 'upfront' if i in up else 'seeded' for i in ids}


def choose_shapes(entry, mode, order):
    """The suggestions a pano shows in its mode. For each mark, the shape of the first source in `order` that
    has one; upfront, the unprompted shapes of the first source that has any."""
    if mode == 'cold':
        return []
    rank = {s: i for i, s in enumerate(order)}
    offered = [q for q in entry['proposals'] if (q['seed'] is None) == (mode == 'upfront') and q['source'] in rank]
    best = {}
    for q in offered:
        best[q['seed']] = min(best.get(q['seed'], len(rank)), rank[q['source']])
    return [q for q in offered if rank[q['source']] == best[q['seed']]]


def in_git(path):
    """Whether the path (which need not exist) is inside a git work tree."""
    path = Path(path).resolve()
    return any((p / '.git').exists() for p in (path, *path.parents))


def check_sealed(doc, ids, modes, out, named=()):
    sources = {s['id'] for s in doc['sources']}
    refused = sorted(s for s in sources if any(r in s.lower() for r in SEALED_REFUSED))
    if refused:
        raise ValueError(f'--sealed refuses the source(s) {refused}, named or not: they fed the systems under test')
    unknown = sorted(sources - set(SEALED_ALLOWED) - set(named))
    if unknown:
        raise ValueError(f'--sealed refuses the source(s) {unknown} unless --sealed-sources names them')
    away = 0
    for i in ids:
        marks = {s['id']: (s['x'], s['y']) for s in doc['panos'][i]['seeds']}
        for q in doc['panos'][i]['proposals']:
            if q['seed'] not in marks:
                raise ValueError('--sealed refuses a shape that is not at one of the rater\'s own marks on that pano')
            away += not op.at_mark(q['vertices'], *marks[q['seed']])
    if away:
        raise ValueError(f'--sealed refuses {away} shape(s) that lie or reach too far from their mark: '
                         'outline_proposals.py vistas_grid --sealed leaves such shapes out')
    if any(s['kind'] != 'mark' for i in ids for s in doc['panos'][i]['seeds']):
        raise ValueError('--sealed refuses a seed that is not the rater\'s own mark')
    if 'upfront' in modes.values():
        raise ValueError('--sealed refuses upfront panos')
    if in_git(out):
        raise ValueError('--sealed refuses an output path inside a git work tree')


def _commit():
    def git(*a):
        return subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True).stdout.strip()
    try:
        head = git('rev-parse', 'HEAD')
        return head + ('-dirty' if git('status', '--porcelain', '--untracked-files=no') else '') if head else None
    except OSError:
        return None


def build(a):
    check_pannellum()
    out, images = Path(a.out), Path(a.images)
    ids = Path(a.ids).read_text(encoding='utf-8').split()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('the id list is empty or repeats a pano')
    if out.exists():
        raise ValueError('the output folder exists; build into a new one')
    if not rs.SHEET_RE.match(a.sheet):
        raise ValueError(f'sheet {a.sheet!r} must match {rs.SHEET_RE.pattern}')
    doc = op.load(a.proposals)
    missing = [i for i in ids if i not in doc['panos']]
    if missing:
        raise ValueError(f'{len(missing)} of {len(ids)} panos are not in the proposals file')
    if doc['label_type'] != a.label_type:
        raise ValueError(f'the proposals are for {doc["label_type"]}, not {a.label_type}')
    modes = assign_modes(doc['panos'], ids, a.modes_seed, a.upfront_fraction)
    if a.sealed:
        check_sealed(doc, ids, modes, out, [s for s in (a.sealed_sources or '').split(',') if s])
    shape_sources = [s['id'] for s in doc['sources'] if s['id'] != 'marks']
    order = a.shape_order.split(',') if a.shape_order else shape_sources
    if set(order) - set(shape_sources):
        raise ValueError(f'--shape-order names a source the file does not have; it has {shape_sources}')

    rubric = Path(a.rubric).read_text(encoding='utf-8').strip()
    shown, held, page_panos, first = {}, {}, [], random.Random(a.shape_seed)
    tmp = out.with_name(out.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / rs.PANO_DIR).mkdir(parents=True)
    image_sha = {}
    for k, pid in enumerate(ids, 1):
        data = pano_bytes(images, pid)
        w, h = Image.open(io.BytesIO(data)).size
        if w != 2 * h:
            raise ValueError(f'pano {pid} is {w}x{h}, not 2:1')
        image_sha[pid] = hashlib.sha256(data).hexdigest()
        (tmp / rs.PANO_DIR / f'{pid}.js').write_text(rs.pano_script(pid, data), encoding='ascii', newline='\n')
        entry, mode = doc['panos'][pid], modes[pid]
        lead = first.choice(order) if a.shape_seed and order else None
        shapes = choose_shapes(entry, mode, sorted(order, key=lambda s: s != lead))
        seeds = entry['seeds'] if mode == 'seeded' else []
        held[pid] = [] if mode == 'seeded' else entry['seeds']
        shown[pid] = {'mode': mode, 'seeds': seeds, 'proposals': shapes}
        page_panos.append({'id': pid, 'label': f'Panorama {k}', 'source': a.source, 'image_sha256': image_sha[pid],
                           'width': w, 'height': h, 'mode': mode, 'seeds': seeds,
                           'proposals': [{k2: q[k2] for k2 in ('id', 'source', 'seed', 'vertices')} for q in shapes]})

    # Only what is shown is hashed and saved beside the page: held-back marks stay out of proposals.json too.
    proposals_text = json.dumps(op.document(doc['sources'], shown, doc['label_type']), indent=1) + '\n'
    (tmp / 'proposals.json').write_text(proposals_text, encoding='utf-8', newline='\n')
    images_sha = sha_text(''.join(f'{i} {image_sha[i]}\n' for i in sorted(ids)))
    code = {p.name: op.sha256_file(p) for p in (PAGE_JS, PAGE_HTML, Path(__file__), Path(op.__file__), Path(og.__file__))}
    any_seed = any(p['seeds'] for p in page_panos)
    any_shape = any(p['proposals'] for p in page_panos)
    cfg = {'sheet': a.sheet, 'itemsSha': rs.items_sha(ids, bind=f'{a.label_type}:{images_sha}'),
           'labelType': a.label_type, 'questionId': a.question_id, 'rubricText': rubric, 'rubricSha': sha_text(rubric),
           'scope': a.scope, 'rangeGateDeg': spec_for(CROSSWALK).min_depression_deg, 'rater': a.rater,
           'shownToRater': ['prior_verdict'] * any_seed + ['rule_prediction'] * any_shape,
           'build': {'builder_commit': _commit(), 'code_sha256': code, 'proposals_sha256': sha_text(proposals_text),
                     'images_sha256': images_sha},
           'proposalSources': doc['sources'], 'idleCapMs': IDLE_CAP_MS, 'pannellum': PANNELLUM, 'sri': PANNELLUM_SRI,
           'panoDir': rs.PANO_DIR, 'panos': page_panos}
    cfg['build']['config_sha256'] = sha_text(json.dumps(cfg, sort_keys=True))
    fill = {'TITLE': html.escape(a.title), 'INTRO': rubric_html(rubric), 'N': str(len(ids)),
            'JS': PAGE_JS.read_text(encoding='utf-8'), 'CONFIG': rs._json_for_script(cfg)}
    page = re.sub('__OG_(' + '|'.join(fill) + ')__', lambda m: fill[m.group(1)], PAGE_HTML.read_text(encoding='utf-8'))
    (tmp / 'index.html').write_text(page, encoding='utf-8', newline='\n')

    items = {'schema': 'outline_page/1', 'sheet': a.sheet, 'items_sha256_16': cfg['itemsSha'], 'build': cfg['build'],
             # names, not paths: the same page built elsewhere has the same hashes
             'args': {k: Path(v).name if k in ('ids', 'images', 'proposals', 'rubric') else v
                      for k, v in vars(a).items() if k not in ('cmd', 'out')},
             'inputs_sha256': {'ids': op.sha256_file(a.ids), 'proposals': op.sha256_file(a.proposals),
                               'rubric': op.sha256_file(a.rubric)},
             'panos': {i: {'mode': modes[i], 'image_sha256': image_sha[i], 'held_back_seeds': held[i]} for i in ids}}
    (tmp / 'page_items.json').write_text(json.dumps(items, indent=1) + '\n', encoding='utf-8', newline='\n')
    files = sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob('*') if p.is_file())
    (tmp / 'SHA256SUMS_page').write_text(''.join(f'{op.sha256_file(tmp / f)}  {f}\n' for f in files), encoding='utf-8',
                                         newline='\n')
    tmp.rename(out)
    n = {m: sum(v == m for v in modes.values()) for m in op.MODES}
    print(f'{len(ids)} panos ({n["seeded"]} seeded, {n["upfront"]} upfront, {n["cold"]} cold), '
          f'{sum(len(p["seeds"]) for p in page_panos)} marks and {sum(len(p["proposals"]) for p in page_panos)} shapes shown, '
          f'{sum(map(len, held.values()))} marks held back')
    return cfg


# --- report ---------------------------------------------------------------------------------


def wilson(k, n, z=1.96):
    """95% Wilson interval of k / n.

        >>> [round(v, 3) for v in wilson(5, 10)]
        [0.237, 0.763]
    """
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / d), min(1.0, (mid + half) / d)


def _rate(k, n):
    if n == 0:
        return '0 of 0'
    lo, hi = wilson(k, n)
    return f'{k} of {n} ({100 * k / n:.0f}%, {100 * lo:.0f} to {100 * hi:.0f})'


def _median(vals):
    s = sorted(vals)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2


def _quartiles(ms):
    s = sorted(v / 1000 for v in ms)
    if not s:
        return 'none'

    def q(f):
        i = f * (len(s) - 1)
        lo = math.floor(i)
        return s[lo] + (i - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])
    return f'n {len(s)}, median {q(.5):.1f} s ({q(.25):.1f} to {q(.75):.1f})'


def _band(ys, gate_deg):
    """'in band' when any of the depressions reaches the gate and the rig mask does not hide it all."""
    gate, rig = 0.5 + gate_deg / 180, detectors.NADIR_MASK_Y
    if max(ys) < gate:
        return 'beyond the gate'
    return 'in band' if min(ys) <= rig else 'under the rig mask'


BANDS = ('in band', 'beyond the gate', 'under the rig mask')


def report(export, marks=None, tol_deg=2.0):
    """The report as text: counts, no pano id. Panos not marked done are left out."""
    gate, cap = export['range_gate_deg'], export['idle_cap_ms']
    done = {i: p for i, p in export['panos'].items() if p['done']}
    lines = [f'{export["sheet"]}: {len(done)} of {export["n_panos"]} panos done; only those are counted. '
             f'Percentages carry 95% Wilson intervals.',
             'The intervals treat items as independent; they are clustered in panoramas, so the true ones are wider.',
             '', 'Seconds per pano']
    gated = export['exhaustive_scope'] == 'within_gate'

    def ring_band(ring):
        return _band([y for _, y in og.densify(ring)], gate)

    def split(rows):
        """rows: (band, hit) -> the overall rate and each band's."""
        return '; '.join([_rate(sum(h for _, h in rows), len(rows))] + [
            f'{b} {_rate(sum(h for c, h in rows if c == b), sum(c == b for c, _ in rows))}'
            for b in BANDS if any(c == b for c, _ in rows)])

    def asked(rows):
        """Each band's rate and no pooled one: beyond the gate he was told not to outline (within_gate)."""
        parts = []
        for b in BANDS:
            k, n = sum(h for c, h in rows if c == b), sum(c == b for c, _ in rows)
            if n or b == 'in band':
                far = gated and b == 'beyond the gate'
                parts.append(f'{b}, not asked for: {k} of {n}' if far else f'{b} {_rate(k, n)}')
        return '; '.join(parts)
    for mode in op.MODES:
        t = [p['active_ms'] for p in done.values() if p['mode'] == mode]
        if t:
            lines.append(f'  {mode}: {_quartiles(t)}')

    # One row per outline or refused item: (mode, shape source, outcome, band, ms).
    items = []
    for p in done.values():
        source = {q['id']: q['source'] for q in p['proposals']}
        for g in p['polygons']:
            v = g['proposal_id'] or (g['replaces'] or [None])[0]
            outcome = {'proposal': 'accepted', 'edited': 'edited'}.get(g['origin']) or (
                'replaced' if g['replaces'] else 'drawn at a mark' if g['seed'] else 'drawn cold')
            items.append((p['mode'], source.get(v, 'no shape'), outcome, ring_band(g['vertices']), g['active_ms']))
        for q in p['proposals'] + [s for s in p['seeds'] if s['id'] not in {v['seed'] for v in p['proposals']}]:
            if q['status'] in ('rejected', 'too_far', 'withdrawn'):
                ys = [y for _, y in q['vertices']] if 'vertices' in q else [q['y']]
                ms = q['t_decided_ms'] - (q['t_shown_ms'] if q['t_shown_ms'] is not None else q['t_decided_ms'])
                items.append((p['mode'], q.get('source', 'no shape'), q['status'].replace('_', ' '), _band(ys, gate),
                              min(ms, cap)))
    lines += ['', f'Seconds per item (from the moment the page showed it; gaps capped at {cap // 1000} s)']
    for name, col in (('mode', 0), ('shape source', 1), ('outcome', 2), ('band', 3)):
        for v in sorted({r[col] for r in items}):
            lines.append(f'  by {name}, {v}: {_quartiles([r[4] for r in items if r[col] == v])}')

    lines += ['', 'Suggested shapes']
    shapes = [(q, ring_band(q['vertices']), p) for p in done.values() for q in p['proposals']]
    for src in sorted({q['source'] for q, _, _ in shapes}):
        mine = [(q, b, p) for q, b, p in shapes if q['source'] == src]
        for name, origin in (('kept as offered', 'proposal'), ('kept, then a corner moved', 'edited')):
            lines.append(f'  {src}, {name}: ' + split([(b, any(
                g['proposal_id'] == q['id'] and g['origin'] == origin for g in p['polygons'])) for q, b, p in mine]))
        for status in ('replaced', 'rejected', 'too_far'):
            lines.append(f'  {src}, {status.replace("_", " ")}: ' + split([(b, q['status'] == status) for q, b, _ in mine]))
        for origin in ('replaced', 'edited'):
            vals = []
            for q, _, p in mine:
                g = next((g for g in p['polygons'] if g['id'] == q['polygon_id']), None)
                if g and (q['status'] == 'replaced' if origin == 'replaced' else g['origin'] == 'edited' and q['status'] == 'accepted'):
                    vals.append(og.iou(q['vertices'], g['vertices']))
            if vals:
                vals.sort()
                lines.append(f'  {src}, IoU of {origin} shapes with the outline: n {len(vals)}, '
                             f'median {_median(vals):.2f}, range {vals[0]:.2f} to {vals[-1]:.2f}')

    polys = [(g, ring_band(g['vertices'])) for p in done.values() for g in p['polygons']]
    seeds = [(s, _band([s['y']], gate)) for p in done.values() for s in p['seeds']]
    lines += ['', 'Outlines',
              '  drawn with no suggested shape: ' + split([(b, not g['proposal_id'] and not g['replaces']) for g, b in polys])]
    for f in ('faded', 'partly hidden', 'extent unsure'):
        lines.append(f'  {f}: ' + split([(b, f in g['flags']) for g, b in polys]))
    lines += ['', 'Earlier marks shown']
    for status in ('outlined', 'too_far', 'withdrawn'):
        lines.append(f'  {status.replace("_", " ")}: ' + split([(b, s['status'] == status) for s, b in seeds]))
    inside = [(b, og.point_in_polygon(next(g for g in p['polygons'] if g['id'] == s['polygon_id'])['vertices'], s['x'], s['y']))
              for p in done.values() for s in p['seeds'] for b in [_band([s['y']], gate)] if s['polygon_id']]
    lines.append('  inside the outline made from it (bookkeeping, not a check): ' + split(inside))

    if marks is not None:
        _, earlier = op.parse_marks(marks)
        hidden = {i: p for i, p in done.items() if p['mode'] != 'seeded' and i in earlier}
        lines += ['', f'Panos whose earlier marks were hidden: {len(hidden)}']
        for tol in sorted(set(TOLERANCES) | {tol_deg}):
            missed, empty = [], []
            for i, p in hidden.items():
                rings, pts = [(g['id'], g['vertices']) for g in p['polygons']], [(m['x'], m['y']) for m in earlier[i]]
                hits = og.match_points(rings, pts, tol)
                missed += [(_band([y], gate), h[0] is None) for (_, y), h in zip(pts, hits)]
                empty += [(ring_band(r), not any(og.distance_deg(r, x, y) <= tol for x, y in pts)) for _, r in rings]
            star = ' (the tolerance asked for)' if tol == tol_deg else ''
            lines += [f'  at {tol:g} deg{star}: earlier marks in no outline: {asked(missed)}',
                      f'  at {tol:g} deg{star}: outlines with no earlier mark: {asked(empty)}']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write the page folder')
    b.add_argument('--ids', required=True, help='one pano id per line, in page order')
    b.add_argument('--images', required=True, help='<id[:2]>/<id>.jpg, <id>.jpg, or a page\'s pano/<id>.js')
    b.add_argument('--proposals', required=True, help='an outline_proposals/1 file')
    b.add_argument('--rubric', required=True, help='Markdown: paragraphs and **bold**')
    b.add_argument('--sheet', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--title', default='Outline the crosswalks')
    b.add_argument('--label-type', default='Crosswalk')
    b.add_argument('--question-id', default='crosswalk_outline_v1')
    b.add_argument('--rater', default='jonf')
    b.add_argument('--source', default='mapillary', help='imagery source recorded in the export')
    b.add_argument('--scope', choices=SCOPES, default='within_gate')
    b.add_argument('--modes-seed', help='draw which panos are upfront with this string')
    b.add_argument('--upfront-fraction', type=float, default=0.0)
    b.add_argument('--shape-order', help='shape sources by preference, comma separated')
    b.add_argument('--shape-seed', help='draw each pano\'s preferred source from --shape-order with this string')
    b.add_argument('--sealed', action='store_true')
    b.add_argument('--sealed-sources', help='shape sources --sealed may show besides vistas_grid, comma separated')
    r = sub.add_parser('report', help='counts from an export')
    r.add_argument('export')
    r.add_argument('--marks', help='the earlier export of points, for the panos that hid them')
    r.add_argument('--tol-deg', type=float, default=2.0)
    a = ap.parse_args(argv)
    if a.cmd == 'report':
        marks = json.loads(Path(a.marks).read_text(encoding='utf-8')) if a.marks else None
        print(report(json.loads(Path(a.export).read_text(encoding='utf-8')), marks, a.tol_deg), end='')
        return
    op.guarded(lambda: build(a), a.sealed)


if __name__ == '__main__':
    main()
