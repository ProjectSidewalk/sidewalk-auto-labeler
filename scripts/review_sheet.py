"""Shared review-sheet module (#222): one self-contained HTML page of image cards to rate.

A sheet script picks its items and writes their images; this module turns them into a page
with the behaviour every sheet shares: verdict toggle buttons, a note per card, a zoom view
with a Pannellum look-around, Project Sidewalk's own image adjustments, browser storage with
read-modify-write saves, number-key shortcuts, hide-decided passes and a JSON export whose
shape matches the NoSidewalk export on #221. The behaviour lives in scripts/review_sheet.js
and the layout in scripts/review_sheet_page.html; both are inlined at build time, because a
page opened from disk cannot load module imports.

Usage:
    from review_sheet import build_card_sheet, pano_script
    html = build_card_sheet(
        sheet='tilt_check_223', title='Is this panorama level?', intro_html='<p>...</p>',
        question='is the panorama level?',
        verdicts=[('level', 'level'), ('slight_tilt', 'slight tilt'), ('cant_tell', "can't tell")],
        cards=[{'id': '1234', 'label': 'Card 1', 'img': 'img/1234.jpg',
                'alt': 'Card 1: the whole panorama, flattened', 'pano_id': '1234'}],
        export_name='tilt_check_223_verdicts.json')
    (out / 'index.html').write_text(html, encoding='utf-8', newline='\\n')
    (out / 'pano' / '1234.js').write_text(pano_script('1234', jpeg_bytes), encoding='ascii')

The export's items_sha256_16 is items_sha() of the card ids. (In the frozen NoSidewalk
export on #221 the same key hashes card numbers 1 to 58 instead.)
"""
import base64
import hashlib
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / 'review_sheet_page.html'
MODULE_JS = HERE / 'review_sheet.js'
VENDOR_JS = HERE / 'vendor' / 'PanoImageAdjustments.js'

SHEET_RE = re.compile(r'[a-z0-9_-]+\Z')
ID_RE = re.compile(r'[A-Za-z0-9_.:-]+\Z')
PANO_ID_RE = re.compile(r'[A-Za-z0-9_.-]+\Z')   # also a file name: no ':' (an NTFS stream on Windows)
# Names an id must not take: the page keys plain JS objects by id (review N8).
JS_RESERVED = frozenset({'__proto__', 'constructor', 'hasOwnProperty', 'isPrototypeOf', 'propertyIsEnumerable',
                         'toLocaleString', 'toString', 'valueOf', '__defineGetter__', '__defineSetter__',
                         '__lookupGetter__', '__lookupSetter__'})
VERDICT_RE = re.compile(r'[a-z0-9_]+\Z')
MIN_VERDICTS, MAX_VERDICTS = 2, 9      # keys 1..9 set a verdict, 0 clears
PANO_DIR = 'pano'                       # where pano_script files sit, relative to the page


def items_sha(ids):
    """sha256 over the sorted ids (as strings) in compact JSON, first 16 hex characters.

    Order-insensitive, and 1 and '1' agree:
        >>> items_sha(['b', 'a']) == items_sha(['a', 'b']) and items_sha([1]) == items_sha(['1'])
        True
    """
    text = json.dumps(sorted(str(i) for i in ids), separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def _check_id(value, what, pattern=ID_RE):
    if value is None or isinstance(value, bool):
        raise ValueError(f'{what} is {value!r}')
    s = str(value)
    if not pattern.match(s) or s in JS_RESERVED or s in ('.', '..'):
        raise ValueError(f'{what} {value!r} must match {pattern.pattern} and not be a reserved name')
    return s


def pano_script(pano_id, jpeg_bytes):
    """The pano/<pano_id>.js file the zoom view loads: it sets window.PANO[pano_id] to a
    data: URI, because a page opened from disk cannot hand a file: image to WebGL."""
    pid = _check_id(pano_id, 'pano_id', PANO_ID_RE)
    data = base64.b64encode(jpeg_bytes).decode('ascii')
    return f'window.PANO = window.PANO || {{}}; window.PANO[{json.dumps(pid)}] = "data:image/jpeg;base64,{data}";\n'


def _json_for_script(obj):
    """JSON safe inside <script>: '<' is escaped, so no '</script>' or '<!--' can appear."""
    return json.dumps(obj, ensure_ascii=True).replace('<', '\\u003c')


def _verdict_buttons(verdicts, card_id=None, hints=None):
    hints = hints or {}
    e = html.escape
    data_id = f' data-id="{e(card_id)}"' if card_id is not None else ''
    return '\n'.join(
        f'        <button type="button" data-verdict="{e(v)}"{data_id} aria-pressed="false">'
        f'<span class="rs-key" aria-hidden="true">{i}</span> {e(t)}'
        + (f'<span class="rs-hint"><span class="rs-sr">: </span>{e(hints[v])}</span>' if hints.get(v) else '')
        + '</button>'
        for i, (v, t) in enumerate(verdicts, 1))


def _card_html(c, question, verdicts, hints=None):
    e = html.escape
    cid, label = c['id'], c['label']
    notice = (f'\n      <p class="rs-notice" id="notice-{e(cid)}">{e(c["notice"])}</p>'
              if c.get('notice') else '')
    return f'''    <article class="rs-card" id="card-{e(cid)}" data-id="{e(cid)}" tabindex="-1" aria-labelledby="label-{e(cid)}">
      <h2 id="label-{e(cid)}">{e(label)}</h2>
      <button type="button" class="rs-imgbtn" id="open-{e(cid)}" data-id="{e(cid)}">
        <img id="img-{e(cid)}" src="{e(c['img'])}" alt="{e(c['alt'])}" loading="lazy"><span class="rs-sr">: open the zoom view</span>
      </button>{notice}
      <fieldset><legend>{e(label)}: {e(question)}</legend>
{_verdict_buttons(verdicts, cid, hints)}
      </fieldset>
      <p class="rs-state" id="state-{e(cid)}">undecided</p>
      <label class="rs-note-label" for="note-{e(cid)}">Note on {e(label)} (optional)</label>
      <textarea id="note-{e(cid)}" data-id="{e(cid)}" rows="1"></textarea>
    </article>'''


def build_card_sheet(*, sheet, title, intro_html, question, verdicts, cards, export_name, reference_html=None,
                     reference_title='Reference examples', level_grid=False, card_min_px=460,
                     verdict_aliases=None):
    """One self-contained review page, as a string.

    Args:
        sheet: short slug, [a-z0-9_-]+; names the storage keys and the export.
        title: page title (escaped).
        intro_html: trusted HTML for the intro (the only unescaped string).
        question: the question each card answers (escaped).
        verdicts: 2 to 9 (value, label) pairs, or (value, label, hint) triples; values are
            [a-z0-9_]+. A hint is a short line shown under the label inside the button.
        cards: dicts with id (the item's identity, e.g. a pano id; [A-Za-z0-9_.:-]+), label
            (display text, e.g. 'Card 12'), img (URL of the card image), alt, and optional
            notice, pano_id (enables look-around from pano/<pano_id>.js), yaw and pitch
            (degrees, where look-around opens).
        export_name: file name of the exported JSON.
        reference_html: optional trusted HTML (like intro_html, not escaped) shown under the intro in a
            collapsible section, open by default: calibration examples, say. It is not part of the item
            list, so it never changes the storage key or the export.
        reference_title: that section's summary text (escaped).
        level_grid: draw cyan vertical lines and a red mid-height horizon over the zoom view's
            look-around, with a toggle (on by default) beside Next undecided. Off by default.
        verdict_aliases: optional {old value: new value} for a sheet whose verdicts changed after
            rating began. Stored and earlier work is read through it (the card keeps `verdict_was`
            until rated again), and the export records the map as `verdict_aliases`. Old values
            match [a-z0-9_]+; new values must be among the verdicts.
        card_min_px: the narrowest a card column may be; wider card images want a larger value
            (the tilt sheet passes its strip width, which gives one card per row on a desktop).

    Raises:
        ValueError: bad slug, too few or too many verdicts, a bad or repeated verdict value,
            a bad or duplicate card id (1 and '1' collide), a missing alt or label, a bad pano_id.
    """
    if not SHEET_RE.match(str(sheet)):
        raise ValueError(f'sheet {sheet!r} must match {SHEET_RE.pattern}')
    verdicts = [tuple(v) for v in verdicts]
    if any(len(v) not in (2, 3) for v in verdicts):
        raise ValueError('each verdict is (value, label) or (value, label, hint)')
    hints = {str(v[0]): str(v[2]) for v in verdicts if len(v) == 3 and v[2]}
    verdicts = [(str(v[0]), str(v[1])) for v in verdicts]
    if not MIN_VERDICTS <= len(verdicts) <= MAX_VERDICTS:
        raise ValueError(f'{len(verdicts)} verdicts: a sheet needs {MIN_VERDICTS} to {MAX_VERDICTS}')
    values = [v for v, _ in verdicts]
    if len(set(values)) != len(values) or not all(VERDICT_RE.match(v) for v in values):
        raise ValueError(f'verdict values must be distinct and match {VERDICT_RE.pattern}: {values}')
    aliases = {str(k): str(v) for k, v in (verdict_aliases or {}).items()}
    for old_v, new_v in aliases.items():
        if not VERDICT_RE.match(old_v) or new_v not in values:
            raise ValueError(f'verdict alias {old_v!r} -> {new_v!r}: the old value must match '
                             f'{VERDICT_RE.pattern} and the new one must be a verdict')
    cards = list(cards)
    if not cards:
        raise ValueError('a sheet needs at least one card')
    norm, seen = [], set()
    for c in cards:
        cid = _check_id(c.get('id'), 'card id')
        if cid in seen:
            raise ValueError(f'duplicate card id {cid!r}')
        seen.add(cid)
        for k in ('label', 'img', 'alt'):
            if not str(c.get(k) or '').strip():
                raise ValueError(f'card {cid!r} has no {k}')
        n = {'id': cid, 'label': str(c['label']), 'img': str(c['img']), 'alt': str(c['alt'])}
        if c.get('notice'):
            n['notice'] = str(c['notice'])
        if c.get('pano_id') is not None:
            n['pano_id'] = _check_id(c['pano_id'], 'pano_id', PANO_ID_RE)
        for k in ('yaw', 'pitch'):
            if c.get(k) is not None:
                n[k] = float(c[k])
        norm.append(n)

    keys = ', '.join(f'<kbd>{i}</kbd> {html.escape(t)}' for i, (_, t) in enumerate(verdicts, 1))
    config = {'sheet': sheet, 'itemsSha': items_sha(seen), 'exportName': str(export_name),
              'question': str(question), 'verdicts': verdicts, 'panoDir': PANO_DIR, 'levelGrid': bool(level_grid),
              'verdictAliases': aliases,
              'cards': norm}
    vendor = VENDOR_JS.read_text(encoding='utf-8').replace('export class PanoImageAdjustments',
                                                           'class PanoImageAdjustments', 1)
    fill = {
        'TITLE': html.escape(str(title)),
        'INTRO': intro_html,
        'KEYS_HELP': (f'Keys (when number-key shortcuts are on): {keys}; <kbd>0</kbd> clears; <kbd>Backspace</kbd> or <kbd>z</kbd> goes back to the card you last rated by key, even a hidden one. They rate the card '
                      'you are on, then move to the next undecided one. <kbd>Enter</kbd> opens the zoom view and '
                      '<kbd>Esc</kbd> closes it. Clicking the chosen verdict again clears it.'),
        'REFERENCE': (f'  <details class="rs-panel rs-reference" open>\n    <summary>{html.escape(str(reference_title))}'
                      f'</summary>\n{reference_html}\n  </details>' if reference_html else ''),
        'CARD_MIN': str(int(card_min_px)),
        'N': str(len(norm)),
        'CARDS_HTML': '\n'.join(_card_html(c, question, verdicts, hints) for c in norm),
        'ZOOM_VERDICTS': _verdict_buttons(verdicts, hints=hints),
        'VENDOR_JS': vendor,
        'MODULE_JS': MODULE_JS.read_text(encoding='utf-8'),
        'CONFIG': _json_for_script(config),
    }
    tpl = TEMPLATE.read_text(encoding='utf-8')
    return re.sub(r'__RS_([A-Z_]+)__', lambda m: fill[m.group(1)], tpl)
