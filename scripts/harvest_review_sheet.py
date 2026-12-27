"""Crosswalk harvest (#244): Jon's two offline rating sheets, built on the shared review-sheet module.

- Sheet A, `harvest_j2_244`: the inventory cards with a qualifying paint piece that Opus called
  `not_crosswalk` (held, ignore until rated). Each card is a crop with the candidate piece outlined
  beside the same crop unmarked; Opus's verdict and reason are not shown. Its export feeds
  `harvest_labels.py --ratings`.
- Sheet B, `harvest_j4_244`: a seeded random 50 of the non-inventory cards Opus called `crosswalk`,
  shown as the Opus card and its wide view. It estimates Opus precision on that stratum and
  changes no label.

Both pages have no pano look-around (it would make the download large). Paths come from the CLI.

Usage:
    python scripts/harvest_review_sheet.py draw-j4 --labels-dir <build> --out <dir>/draw_j4.json
    python scripts/harvest_review_sheet.py sheet-a --labels-dir <build> --store-dir <store> --out <dir>
    python scripts/harvest_review_sheet.py sheet-b --draw <dir>/draw_j4.json --opus-items <items.jsonl> --out <dir>
    python scripts/harvest_review_sheet.py score --export <verdicts.json>
"""
import argparse
import csv
import html
import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import harvest_labels  # noqa: E402  (puts the repo root on the path too)
import review_sheet  # noqa: E402
from store_frame import (WRONG_FRAME, frame_counts_text, frame_status,  # noqa: E402
                         wrong_frame_text)

SHEET_A, SHEET_B = 'harvest_j2_244', 'harvest_j4_244'
J4_SEED, J4_N = '20261216-j4', 50
A_ORDER_SEED = 'harvest_j2_244'       # sheet A's card order is shuffled so neighbours are not one pano
HELD_WHYS = ('pending_review', 'jon_not_crosswalk', 'jon_cant_tell')
VERDICTS = [('crosswalk', 'Crosswalk'), ('not_crosswalk', 'Not a crosswalk'), ('cant_tell', "Can't tell")]
CROP_HALF_W = 0.08                    # the Opus card's half width, in pano widths
CROP_PX = 480
OUTLINE = (255, 0, 255)               # magenta: reads on grey asphalt and white paint alike


def sheet_card_id(card_id, phash=None):
    """A sheet's card id, checked against the module's id rule. Sheet A passes the piece hash, so
    the id (and the export's items hash) names the exact piece shown: harvest_labels.sheet_a_id."""
    sid = card_id if phash is None else harvest_labels.sheet_a_id(card_id, phash)
    return review_sheet._check_id(sid, 'card id')


def piece_window(mask, min_half=CROP_HALF_W, margin=0.02):
    """(x, y, half_w) of a square crop that holds the whole piece: centred on the piece's extent
    (seam-aware in x), half_w at least min_half and at least the piece's half-extent plus margin on
    both axes (a square crop is 4 * half_w tall in pano heights). half_w is capped at 0.5."""
    h, w = mask.shape
    cols = mask.any(axis=0)
    occ = np.flatnonzero(cols)
    # Start the span just after the largest empty gap (circular), so a piece with an internal gap
    # that touches column 0 is not read as spanning the pano (PR 245 review 2). Ties: the first gap.
    gaps = np.diff(np.r_[occ, occ[0] + w])
    shift = int(occ[(int(np.argmax(gaps)) + 1) % len(occ)])
    rc = np.flatnonzero(np.roll(cols, -shift))
    c0, c1 = int(rc[0]), int(rc[-1]) + 1
    rows = np.flatnonzero(mask.any(axis=1))
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    x = ((c0 + c1) / 2 + shift) / w % 1.0
    y = (r0 + r1) / 2 / h
    half = max(min_half, (c1 - c0) / w / 2 + margin, (r1 - r0) / h / 4 + margin)
    return x, y, min(half, 0.5)


def draw_j4(pool, n=J4_N, seed=J4_SEED):
    """Simple random sample of n card ids from the pool (de-duplicated and sorted first, so the
    draw depends on the pool's content only)."""
    ids = sorted(set(pool))
    if len(ids) < n:
        raise ValueError(f'pool of {len(ids)} is smaller than {n}')
    return random.Random(seed).sample(ids, n)


def wilson(k, n, z=1.96):
    """Wilson score interval (low, high) for k successes in n.

        >>> [round(v, 3) for v in wilson(45, 50)]
        [0.786, 0.957]
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def crop(img, x, y, mask=None, half_w=CROP_HALF_W, out_px=CROP_PX):
    """A square crop of an equirect PIL image centred on (x, y), seam-wrapped in x and clamped in y,
    with `mask` (a grid in pano fractions, any resolution) outlined when given."""
    a = np.asarray(img.convert('RGB'))
    h, w = a.shape[:2]
    win = max(2, int(round(2 * half_w * w)))
    win_h = min(win, h)
    x0 = int(round(x * w)) - win // 2
    y0 = min(max(0, int(round(y * h)) - win_h // 2), h - win_h)
    cols = (x0 + np.arange(win)) % w
    rows = y0 + np.arange(win_h)
    out = a[rows][:, cols].copy()
    if mask is not None:
        mh, mw = mask.shape
        m = mask[(rows * mh) // h][:, (cols * mw) // w]
        edge = m & ~ndimage.binary_erosion(m)
        edge = ndimage.binary_dilation(edge, iterations=max(1, win // 240))
        out[edge] = OUTLINE
    return Image.fromarray(out).resize((out_px, int(round(out_px * win_h / win))), Image.BILINEAR)


def side_by_side(left, right, gap=8):
    w, h = left.width + gap + right.width, max(left.height, right.height)
    canvas = Image.new('RGB', (w, h), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + gap, 0))
    return canvas


def stacked(top, bottom, gap=8):
    w, h = max(top.width, bottom.width), top.height + gap + bottom.height
    canvas = Image.new('RGB', (w, h), (255, 255, 255))
    canvas.paste(top, ((w - top.width) // 2, 0))
    canvas.paste(bottom, ((w - bottom.width) // 2, top.height + gap))
    return canvas


def _jpeg(img, quality=88):
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=quality, optimize=True)
    return buf.getvalue()


def held_cards(labels_path):
    """[(card_id, pano_id)] of every held inventory card in a build's labels.jsonl: the unrated and
    rated ignores, and (in a rated build) the cards Jon's `crosswalk` turned into positives."""
    out = []
    with open(labels_path, encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            out += [(e['card_id'], rec['pano_id']) for e in rec['ignores'] if e['why'] in HELD_WHYS]
            out += [(e['card_id'], rec['pano_id']) for e in rec['positives'] if e['why'] == 'jon_review']
    return sorted(out)


INTRO_A = '''<p><b>One question per card: is the outlined piece a crosswalk?</b> Each card is a crop of a
Mapillary panorama around a mapped crosswalk, wide enough to hold the whole piece. On the left, the Vistas paint piece that would become the
training label is outlined in magenta; on the right is the same crop without marks. Answer for the
outlined piece: <i>Crosswalk</i> when it is crosswalk paint (any part of a marked crossing),
<i>Not a crosswalk</i> when it is something else (a lane line, a stop line, a car, a shadow),
<i>Can't tell</i> otherwise. Only <i>Crosswalk</i> turns the card into a training positive.</p>'''

INTRO_B = '''<p><b>One question per card: is there a crosswalk at the mark?</b> Each card shows the review crop
(the circle marks the spot) and below it a wider view without marks. No mapped crosswalk is near these spots.
Answer <i>Crosswalk</i> when a marked crosswalk lies inside the circle, <i>Not a crosswalk</i> when it does
not, <i>Can't tell</i> otherwise. This sheet estimates how often these spots are crosswalks; it changes no
label.</p>'''


def write_sheet(out, sheet, title, intro, question, cards, images):
    out = Path(out)
    (out / 'img').mkdir(parents=True, exist_ok=True)
    for cid, data in images.items():
        (out / 'img' / f'{cid}.jpg').write_bytes(data)
    doc = review_sheet.build_card_sheet(sheet=sheet, title=title, intro_html=intro, question=question,
                                        verdicts=VERDICTS, cards=cards, export_name=f'{sheet}_verdicts.json')
    (out / 'index.html').write_text(doc, encoding='utf-8', newline='\n')
    ids = [c['id'] for c in cards]
    (out / 'sheet_items.json').write_text(json.dumps(
        {'sheet': sheet, 'items_sha256_16': review_sheet.items_sha(ids), 'ids': ids}, indent=1) + '\n',
        encoding='utf-8')
    print(f'{sheet}: {len(cards)} cards -> {out / "index.html"}')


def cmd_draw_j4(a):
    with open(Path(a.labels_dir) / 'next_stage_candidates.csv', newline='', encoding='utf-8') as f:
        pool = [r['card_id'] for r in csv.DictReader(f) if r['why'] == 'crosswalk_no_inventory']
    ids = draw_j4(pool)
    doc = {'sheet': SHEET_B, 'seed': J4_SEED, 'n': J4_N, 'pool_size': len(set(pool)),
           'pool_items_sha256_16': review_sheet.items_sha(pool), 'ids': ids}
    out = Path(a.out)
    text = json.dumps(doc, indent=1) + '\n'
    if out.exists() and out.read_text(encoding='utf-8') != text:
        raise SystemExit(f'{out} exists with a different draw; a draw is written once')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    print(f'drew {len(ids)} of {doc["pool_size"]} -> {out}')


def recorded_sizes(records_path):
    """{pano_id: (width, height)} as the harvest's records.jsonl holds them (None where absent)."""
    return {r['pano_id']: (r['pano'].get('width'), r['pano'].get('height'))
            for r in harvest_labels.read_jsonl(records_path)}


def check_store_frames(pano_ids, store_dir, sizes):
    """Refuse (SystemExit, naming them) when a store file is not the whole panorama (#238); returns
    the line that says how many could not be checked. The whole sheet, not the card: a rating
    export is read back only against every held card of its build (harvest_labels.load_ratings)."""
    statuses, bad = [], []
    for pid in sorted(set(pano_ids)):
        if pid not in sizes:
            raise SystemExit(f'pano {pid}: not in the records file (--records), so its store file cannot be checked')
        with Image.open(Path(store_dir) / pid[:2] / f'{pid}.jpg') as im:      # the header only
            statuses.append(frame_status(im.size, sizes[pid]))
            if statuses[-1] == WRONG_FRAME:
                bad.append(f'  {pid}: {wrong_frame_text(im.size, sizes[pid])}')
    line = f'store files: {frame_counts_text(statuses)}'
    if bad:
        raise SystemExit('\n'.join([line, *bad, 'nothing written; replace those store files first']))
    return line


def cmd_sheet_a(a):
    labels_dir = Path(a.labels_dir)
    held = held_cards(labels_dir / 'labels.jsonl')
    records = a.records or json.loads((labels_dir / 'MANIFEST.json').read_text(encoding='utf-8'))['inputs']['records']['path']
    if not Path(records).is_file():
        raise SystemExit(f'{records}: no such records file; pass --records (the build\'s train/records.jsonl)')
    print(check_store_frames([pid for _, pid in held], a.store_dir, recorded_sizes(records)))
    random.Random(A_ORDER_SEED).shuffle(held)
    cards, images = [], {}
    for n, (cid, pid) in enumerate(held, start=1):
        img = Image.open(Path(a.store_dir) / pid[:2] / f'{pid}.jpg')
        mask = np.array(Image.open(labels_dir / 'held' / f'{cid}.png')) > 0
        x, y, half = piece_window(mask)
        images[cid] = _jpeg(side_by_side(crop(img, x, y, mask, half_w=half), crop(img, x, y, half_w=half)))
        cards.append({'id': sheet_card_id(cid, harvest_labels.piece_hash(mask)), 'label': f'Card {n}',
                      'img': f'img/{cid}.jpg',
                      'alt': f'Card {n}: left, a street crop with the candidate paint piece outlined in magenta; '
                             'right, the same crop unmarked'})
    write_sheet(a.out, SHEET_A, 'Harvest: is the outlined piece a crosswalk?', INTRO_A,
                'is the outlined piece a crosswalk?', cards, images)


def cmd_sheet_b(a):
    draw = json.loads(Path(a.draw).read_text(encoding='utf-8'))
    if draw.get('sheet') != SHEET_B or draw.get('seed') != J4_SEED:
        raise SystemExit(f'{a.draw} is not a {SHEET_B} draw')
    with open(a.opus_items, encoding='utf-8') as f:
        items = {d['id']: d for d in map(json.loads, filter(str.strip, f))}
    cards, images = [], {}
    for n, cid in enumerate(draw['ids'], start=1):
        it = items[cid]
        top = Image.open(it['card']).convert('RGB')
        wide = Image.open(it['wide']).convert('RGB')
        images[cid] = _jpeg(stacked(top, wide))
        cards.append({'id': sheet_card_id(cid), 'label': f'Card {n}', 'img': f'img/{cid}.jpg',
                      'alt': f'Card {n}: a street crop with a circle at the spot, above a wider unmarked view'})
    write_sheet(a.out, SHEET_B, 'Harvest: is there a crosswalk at the mark?', INTRO_B,
                'is there a crosswalk inside the circle?', cards, images)


def cmd_score(a):
    d = json.loads(Path(a.export).read_text(encoding='utf-8'))
    if d.get('sheet') not in (SHEET_A, SHEET_B):
        raise SystemExit(f"{a.export}: sheet {d.get('sheet')!r} is not {SHEET_A} or {SHEET_B}")
    v = list((d.get('verdicts') or {}).values())
    if any(x is not None and not isinstance(x, str) for x in v):
        raise SystemExit(f'{a.export}: a verdict that is not a string')
    unknown = sorted({x for x in v if x is not None} - {k for k, _ in VERDICTS})
    if unknown:
        raise SystemExit(f'{a.export}: unknown verdicts {unknown}')
    k, no, ct = v.count('crosswalk'), v.count('not_crosswalk'), v.count('cant_tell')
    lo, hi = wilson(k, k + no)
    print(json.dumps({'sheet': d.get('sheet'), 'items_sha256_16': d.get('items_sha256_16'), 'crosswalk': k,
                      'not_crosswalk': no, 'cant_tell': ct, 'unrated': v.count(None),
                      'precision': round(k / (k + no), 4) if k + no else None,
                      'precision_excludes_cant_tell': True,
                      'wilson95': [round(lo, 4), round(hi, 4)]}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('draw-j4', help="draw sheet B's 50 cards (written once)")
    p.add_argument('--labels-dir', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('sheet-a', help='render sheet A from a build')
    p.add_argument('--labels-dir', required=True)
    p.add_argument('--store-dir', required=True, help='the harvest pano store (<store>/<id[:2]>/<id>.jpg)')
    p.add_argument('--records', help="the harvest's records.jsonl, for each pano's recorded size "
                                     "(default: the path in the build's MANIFEST.json)")
    p.add_argument('--out', required=True)
    p = sub.add_parser('sheet-b', help='render sheet B from a draw')
    p.add_argument('--draw', required=True)
    p.add_argument('--opus-items', required=True, help="the Opus run's items.jsonl (card and wide paths)")
    p.add_argument('--out', required=True)
    p = sub.add_parser('score', help='precision and Wilson interval of an export')
    p.add_argument('--export', required=True)
    a = ap.parse_args(argv)
    {'draw-j4': cmd_draw_j4, 'sheet-a': cmd_sheet_a, 'sheet-b': cmd_sheet_b, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
