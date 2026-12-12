"""Tilt-rating sheet (#223), the first sheet on the shared review-sheet module (#222).

Question: Mapillary panos whose pose is a placeholder (exactly level) or over-tilted (past 45
degrees): how many are actually tilted in the image? Jon rates each by eye in look-around.

Strata, drawn from the local run records of the nine Mapillary runs in RUNS:
  over_tilt    every pano whose pose geo.mapillary_pose_status calls POSE_OVER_TILT (a census;
               25 of the 30 are clovis, so results are reported per run).
  placeholder  panos whose computed_rotation is exactly level (geo.is_placeholder_pose), drawn
               by sequence, because a fallen rig stays fallen: every sequence with LARGE_MIN or
               more such panos, plus N_SMALL_SEQS of the others allocated to runs in proportion
               to their sequence counts (at least one per run that has any); up to PER_SEQ panos
               from each. Each row carries its inclusion weight,
                 (run's eligible small sequences / run's drawn) x (seq_count / seq_drawn),
               where the first factor is 1 for an always-included sequence.
  control      15 ordinary-pose panos under 15 degrees of SfM tilt, spread over the runs, at
               most one per sequence: they keep the sheet blind.
  control_tilted  5 ordinary-pose panos with SfM tilt 15 to 40 degrees, spread the same way.
               They test whether a high SfM tilt shows in the image at all (#223's premise); a
               high SfM tilt on an ordinary pose does not prove a tilted image, so a 'level'
               verdict here is not a miss (review 2 R1).
  Neither control stratum has a known answer. Score both by their recorded SfM tilt band
  (sfm_tilt_deg in selection.csv), not as 'level expected' (review 2, decision 2). No
  population rate comes from either control stratum.

Every pick is a ranking by sha256(SEED, ...), per run, per sequence, per pano, so excluding a
pano (unavailable.txt) changes only its own sequence's (or stratum's) pick. The page shows each
card as four level-grid views (front, right, back, left; see level_grid_strip), shuffled, with
nothing about pose or stratum. A reference section above the cards shows one panorama that is
not a card (REFERENCE_PANO), rolled by known angles and rendered the same way. Scoring (later, under #223) must
use the weights: the draw is not a simple random sample.

Usage:
    python scripts/tilt_review_sheet.py select --runs-root <checkout>/runs   # -> selection.csv + .json
    python scripts/tilt_review_sheet.py fetch    # Graph API -> img/, pano/, reference/ (gitignored)
    python scripts/tilt_review_sheet.py page     # -> grid/, index.html (gitignored), from local files only;
                                                 #    refuses until fetch is complete

A pano Mapillary no longer serves is appended to unavailable.txt by fetch; re-run select (which
replaces it within its own sequence or stratum, leaving every other card), then fetch and page.
Needs MAPILLARY_ACCESS_TOKEN in the environment or in the checkout's .env; it is never printed.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import geo  # noqa: E402
import review_sheet  # noqa: E402

OUT = ROOT / 'docs/data/tilt_check_223'
RUNS = ('annapolis', 'budapest_district5', 'clovis', 'desmoines_crosswalk', 'juneau_expansion', 'laurens',
        'morgantown', 'richmond', 'rio_linda')
SEED = 'tilt_check_223:20261211'
PLACEHOLDER_RULE = 'geo.is_placeholder_pose'   # recorded in selection.json and checked on re-select
LARGE_MIN = 10
N_SMALL_SEQS = 18
PER_SEQ = 2
N_CONTROLS = 20
N_TILTED_CONTROLS = 5                # of the 20: high SfM tilt; does it show in the image? (review 2 R1)
CONTROL_LEVEL_DEG = (0.0, 15.0)  # level controls: ordinary pose under 15 deg
TILTED_CONTROL_DEG = (15.0, 40.0)    # tilted controls: ordinary pose, 15 to 40 deg
COLS = ['pano_id', 'run', 'sequence', 'stratum', 'sfm_tilt_deg', 'seq_count', 'seq_drawn', 'weight']
STRATA = ('over_tilt', 'placeholder', 'control', 'control_tilted')
CARD_PX = (1024, 512)              # fetch's flattened equirect (the zoom view's placeholder image)
GRID_VIEW_PX = 320                 # each of the four level-grid views, square, 90 deg hfov
GRID_VIEWS = ((0, 'front'), (90, 'right'), (180, 'back'), (270, 'left'))   # heading from the centre column
GRID_SPACING_PX = 50               # cyan plumb lines
REFERENCE_PANO = '605609095941616'   # laurens, ordinary pose, SfM tilt 1.26 deg; never a card
REFERENCE_SEQUENCE = 'vngsVZuQaY9U4lF7zJ6dro'   # its Mapillary sequence: two cards share it (flag them in analysis)
REFERENCE_ROLLS = (0, 2, 5, 10, 20, 45, 90)
UA = {'User-Agent': 'sidewalk-auto-labeler-review-sheet/1.0'}
SHEET = 'tilt_check_223'
VERDICTS = [('level', 'level'), ('slight_tilt', 'slight tilt'), ('strong_tilt', 'strong tilt'),
            ('cant_tell', "can't tell")]


def classify(rvec):
    """'over_tilt', 'placeholder', 'ok' (an ordinary pose) or None (no usable pose)."""
    status = geo.mapillary_pose_status(rvec)
    if status == geo.POSE_OVER_TILT:
        return 'over_tilt'
    if status != geo.POSE_OK:
        return None
    return 'placeholder' if geo.is_placeholder_pose(rvec) else 'ok'


def load_panos(runs_root, runs=RUNS):
    """Every pano of the runs' results.jsonl with a usable pose, as dicts (pano_id, run,
    sequence, kind, tilt). A pano id met again, in this run or another, is kept once (first
    run in RUNS order). Returns (panos, missing_runs, duplicates_across_runs)."""
    panos, seen, missing, dup = [], {}, [], []
    for run in runs:
        path = Path(runs_root) / run / 'results.jsonl'
        if not path.exists():
            missing.append(run)
            continue
        with open(path, encoding='utf-8') as f:
            for line in f:
                p = json.loads(line)['pano']
                pid = str(p['panorama_id'])
                if pid in seen:
                    if seen[pid] != run:
                        dup.append((pid, seen[pid], run))
                    continue
                seen[pid] = run
                rv = (p.get('source_metadata') or {}).get('computed_rotation')
                kind = classify(rv)
                if kind:
                    panos.append({'pano_id': pid, 'run': run, 'sequence': str(p.get('sequence_id') or ''),
                                  'kind': kind, 'tilt': geo.opensfm_pose(rv)['tilt_deg']})
    return panos, missing, dup


def _rank(*parts):
    return hashlib.sha256(':'.join((SEED,) + tuple(str(p) for p in parts)).encode('utf-8')).hexdigest()


def allocate(counts, total):
    """Split `total` over runs in proportion to counts, at least one per run with any, never
    more than a run has (largest remainder; ties by run name).

        >>> allocate({'a': 16, 'b': 6, 'c': 6, 'd': 1, 'e': 0, 'f': 12, 'g': 20, 'h': 27, 'i': 6}, 18)
        {'a': 3, 'b': 1, 'c': 1, 'd': 1, 'e': 0, 'f': 2, 'g': 4, 'h': 5, 'i': 1}
    """
    n = sum(counts.values())
    if total < sum(1 for c in counts.values() if c):
        raise ValueError(f'cannot give each of {sum(1 for c in counts.values() if c)} runs one of {total}')
    quota = {r: total * c / n if n else 0 for r, c in counts.items()}
    alloc = {r: min(c, max(1, int(quota[r]))) if c else 0 for r, c in counts.items()}
    by_rem = sorted(counts, key=lambda r: (-(quota[r] - alloc[r]), r))
    while sum(alloc.values()) < min(total, n):
        r = next(r for r in by_rem if alloc[r] < counts[r])
        alloc[r] += 1
        by_rem.remove(r)
        by_rem.append(r)
    while sum(alloc.values()) > total:
        r = next(r for r in reversed(by_rem) if alloc[r] > 1)
        alloc[r] -= 1
        by_rem.remove(r)
        by_rem.insert(0, r)
    return alloc


def _row(p, stratum, seq_count='', seq_drawn='', weight=''):
    return {'pano_id': p['pano_id'], 'run': p['run'], 'sequence': p['sequence'], 'stratum': stratum,
            'sfm_tilt_deg': f"{p['tilt']:.4f}", 'seq_count': str(seq_count), 'seq_drawn': str(seq_drawn), 'weight': weight}


def draw(panos, unavailable=()):
    """The selection rows (COLS) for the four strata. Sequence sizes, the always-included set
    and the per-run allocation come from all panos, so they do not move when a pano is
    excluded; picks and weights use the panos still available."""
    unavailable = set(unavailable)
    rows = [_row(p, 'over_tilt', weight='1') for p in panos
            if p['kind'] == 'over_tilt' and p['pano_id'] not in unavailable]

    seqs = defaultdict(list)
    for p in panos:
        if p['kind'] == 'placeholder':
            seqs[(p['run'], p['sequence'])].append(p)
    large = sorted(k for k, v in seqs.items() if len(v) >= LARGE_MIN)
    small = defaultdict(list)
    for k in seqs:
        if len(seqs[k]) < LARGE_MIN:
            small[k[0]].append(k)
    alloc = allocate({r: len(small.get(r, ())) for r in sorted({k[0] for k in seqs})}, N_SMALL_SEQS)
    avail = {k: [p for p in v if p['pano_id'] not in unavailable] for k, v in seqs.items()}
    included = [(k, 1.0) for k in large if avail[k]]
    for run in sorted(small):
        eligible = sorted((k for k in small[run] if avail[k]), key=lambda k: _rank('seq', *k))
        chosen = eligible[:alloc[run]]
        included += [(k, len(eligible) / len(chosen)) for k in chosen]
    for k, factor in sorted(included):
        members = sorted(avail[k], key=lambda p: _rank('pano', p['pano_id']))
        taken = members[:PER_SEQ]
        w = factor * len(members) / len(taken)
        rows += [_row(p, 'placeholder', len(members), len(taken), f'{w:.4f}') for p in taken]

    rows += _controls(panos, unavailable, 'control', CONTROL_LEVEL_DEG, N_CONTROLS - N_TILTED_CONTROLS, '')
    rows += _controls(panos, unavailable, 'control_tilted', TILTED_CONTROL_DEG, N_TILTED_CONTROLS, 't')

    ids = [r['pano_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'a pano was drawn twice'
    return rows


def _controls(panos, unavailable, stratum, tilt_range, n, tag):
    """n ordinary-pose panos with SfM tilt in [lo, hi), at most one per sequence, spread evenly
    over the runs that have any (remainder to the runs with the most such panos). The run
    order and the per-run allocation come from all panos, so an exclusion never moves a
    control to another run; picks skip unavailable panos."""
    lo, hi = tilt_range
    pool = defaultdict(lambda: defaultdict(list))
    for p in panos:
        if p['kind'] == 'ok' and lo <= p['tilt'] < hi:
            pool[p['run']][p['sequence']].append(p)
    runs = sorted(pool, key=lambda r: (-sum(len(v) for v in pool[r].values()), r))
    per_run = {r: n // len(runs) + (i < n % len(runs)) for i, r in enumerate(runs)} if runs else {}
    out = []
    for run in sorted(per_run):
        seqs = {s: [p for p in v if p['pano_id'] not in unavailable] for s, v in pool[run].items()}
        ranked = sorted((s for s in seqs if seqs[s]), key=lambda s: _rank(tag + 'ctrl-seq', run, s))
        for seq in ranked[:per_run[run]]:
            out.append(_row(min(seqs[seq], key=lambda p: _rank(tag + 'ctrl', p['pano_id'])), stratum))
    if len(out) < n:                       # never a short stratum without saying so (review 2 R11, G7)
        raise ValueError(f'{stratum}: only {len(out)} of {n} controls could be drawn (too few sequences '
                         f'with SfM tilt in [{lo}, {hi}) in some run)')
    return out


def read_unavailable(out=OUT):
    """Pano ids in unavailable.txt (first token per line; '#' starts a comment)."""
    path = Path(out) / 'unavailable.txt'
    if not path.exists():
        return set()
    return {ln.split('#')[0].split()[0] for ln in path.read_text(encoding='utf-8').splitlines()
            if ln.split('#')[0].strip()}


def read_selection(out=OUT):
    with open(Path(out) / 'selection.csv', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def fingerprint(runs_root, runs=RUNS):
    """Per run, the line count and sha256 of results.jsonl: what a draw was taken from."""
    out = {}
    for run in runs:
        h, n = hashlib.sha256(), 0
        with open(Path(runs_root) / run / 'results.jsonl', 'rb') as f:
            for line in f:
                h.update(line)
                n += 1
        out[run] = {'lines': n, 'sha256': h.hexdigest()}
    return out


def select(runs_root, out=OUT, accept_changed_records=False):
    """Draw and write selection.csv plus selection.json (the run records' fingerprint). If a
    committed selection.json names different run records, refuse unless accept_changed_records:
    a re-select after an unavailable.txt change must draw from the same frame (review S6)."""
    out = Path(out)
    panos, missing, dup = load_panos(runs_root)
    if missing:
        sys.exit(f'select: no results.jsonl under {runs_root} for: {", ".join(missing)}. '
                 'The draw needs all nine runs.')
    records = fingerprint(runs_root)
    side = out / 'selection.json'
    if not accept_changed_records:
        if not side.exists() and (out / 'selection.csv').exists():
            sys.exit('select: selection.csv exists but selection.json does not, so the frame cannot be checked; '
                     'restore it from git, or pass --accept-changed-records to draw afresh.')
        try:
            recorded = json.loads(side.read_text(encoding='utf-8')) if side.exists() else {}
        except ValueError as e:
            sys.exit(f'select: selection.json is not valid JSON ({e}); restore it from git.')
        if recorded and (recorded.get('seed'), recorded.get('placeholder_rule')) != (SEED, PLACEHOLDER_RULE):
            sys.exit(f'select: selection.json records seed {recorded.get("seed")!r} and rule '
                     f'{recorded.get("placeholder_rule")!r}, not this script\'s {SEED!r} and {PLACEHOLDER_RULE!r}.')
        before = recorded.get('records', {}) if recorded else None
    if not accept_changed_records and before is not None:
        changed = sorted(r for r in RUNS if before.get(r) != records[r])
        if changed:
            sys.exit(f'select: the run records changed since the committed draw ({", ".join(changed)}). '
                     'Re-drawing would change the frame; pass --accept-changed-records if that is intended.')
    if dup:
        print(f'select: {len(dup)} pano ids appear in more than one run; each kept once (first run).')
    unavailable = read_unavailable(out)
    rows = draw(panos, unavailable)
    order = {s: i for i, s in enumerate(STRATA)}
    rows.sort(key=lambda r: (order[r['stratum']], r['run'], r['sequence'], r['pano_id']))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'selection.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    side.write_text(json.dumps({'seed': SEED, 'placeholder_rule': PLACEHOLDER_RULE,
                                'unavailable': len(unavailable), 'cards': len(rows), 'records': records},
                               indent=1) + '\n', encoding='utf-8', newline='\n')
    by = Counter((r['stratum'], r['run']) for r in rows)
    print(f'{len(rows)} cards -> {out / "selection.csv"}')
    for s in STRATA:
        runs = {run: n for (st, run), n in sorted(by.items()) if st == s}
        print(f'  {s}: {sum(runs.values())}  ' + ', '.join(f'{r} {n}' for r, n in runs.items()))
    return rows


def token():
    """MAPILLARY_ACCESS_TOKEN from the environment, else from .env in this checkout or in the
    main checkout this worktree belongs to. Never printed."""
    t = os.environ.get('MAPILLARY_ACCESS_TOKEN', '').strip()
    if t:
        return t
    envs = [ROOT / '.env']
    try:
        common = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                                capture_output=True, text=True, check=True).stdout.strip()
        envs.append(Path(common).parent / '.env')
    except (OSError, subprocess.CalledProcessError):
        pass
    for env in envs:
        if env.exists():
            for line in env.read_text(encoding='utf-8').splitlines():
                if line.startswith('MAPILLARY_ACCESS_TOKEN='):
                    t = line.split('=', 1)[1].strip().strip('"\'')
                    if t:
                        return t
    sys.exit('MAPILLARY_ACCESS_TOKEN not set (environment or .env)')


def perspective(eq, yaw_deg, size=GRID_VIEW_PX, hfov_deg=90.0, roll_deg=0.0):
    """A square pinhole view of an equirect (H x W x 3 uint8 array), level, facing heading yaw_deg.

    Column W/2 is heading 0 (the compass bearing, as on every source), headings grow to the
    right, row 0 is straight up. roll_deg rolls the rig about its heading-0 axis first (positive:
    its right side rises, so in the front view the scene turns clockwise and verticals lean
    their tops to the right), which is how the reference examples are made from a level pano.
    Nearest-neighbour samples at 2x, then a Lanczos downscale.

    Example: perspective(np.asarray(img), 90) is the view to the right of the heading.
    """
    h, w = eq.shape[:2]
    n = 2 * size
    f = (n / 2) / np.tan(np.radians(hfov_deg) / 2)
    c = np.arange(n) + 0.5 - n / 2
    right, down = np.meshgrid(c, c)
    x, y, z = np.full_like(right, f), right, -down               # forward, right, up
    yw = np.radians(yaw_deg)
    x, y = x * np.cos(yw) - y * np.sin(yw), x * np.sin(yw) + y * np.cos(yw)
    r = np.radians(roll_deg)
    y, z = y * np.cos(r) - z * np.sin(r), y * np.sin(r) + z * np.cos(r)
    lon, lat = np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))
    col = ((lon / (2 * np.pi) + 0.5) * w).astype(int) % w
    row = np.clip(((0.5 - lat / np.pi) * h).astype(int), 0, h - 1)
    return Image.fromarray(eq[row, col]).resize((size, size), Image.LANCZOS)


def level_grid_strip(img, roll_deg=0.0, size=GRID_VIEW_PX):
    """The card image: front, right, back and left views side by side, each overlaid with thin
    cyan plumb lines every GRID_SPACING_PX and a red level horizon at mid-height. On a level pano
    poles and building edges run parallel to the cyan lines; on a tilted one they lean."""
    eq = np.asarray(img.convert('RGB'))
    strip = Image.new('RGB', (size * len(GRID_VIEWS), size))
    draw = ImageDraw.Draw(strip)
    for k, (yaw, name) in enumerate(GRID_VIEWS):
        x0 = k * size
        strip.paste(perspective(eq, yaw, size, roll_deg=roll_deg), (x0, 0))
        for x in range(x0 + GRID_SPACING_PX // 2, x0 + size, GRID_SPACING_PX):
            draw.line([(x, 0), (x, size - 1)], fill=(0, 230, 255), width=1)
        draw.line([(x0, size // 2), (x0 + size - 1, size // 2)], fill=(255, 40, 40), width=2)
        draw.line([(x0, 0), (x0, size - 1)], fill=(255, 255, 255), width=2)
        tw = draw.textlength(name)
        draw.rectangle([x0 + 4, 4, x0 + 12 + tw, 18], fill=(0, 0, 0))
        draw.text((x0 + 8, 5), name, fill=(255, 255, 0))
    return strip


def read_pano_script(path):
    """The equirect inside a pano/<id>.js file (review_sheet.pano_script), as a PIL image."""
    text = Path(path).read_text(encoding='ascii')
    data = text.split('base64,', 1)[1].split('"', 1)[0]
    return Image.open(io.BytesIO(base64.b64decode(data))).convert('RGB')


def _alt(label):
    return (f'{label}: four level views of the panorama, front, right, back and left, each with cyan '
            f'vertical guide lines and a red horizon line at mid-height')


def reference_html(out=OUT):
    """The calibration section: REFERENCE_PANO rolled by each of REFERENCE_ROLLS and rendered as a
    card is. Writes reference/roll-<deg>.jpg; returns None (with a note) if the pano is not fetched."""
    out = Path(out)
    src = out / 'reference' / f'{REFERENCE_PANO}.js'
    if not src.exists():
        print(f'page: no reference panorama ({src.name}); run fetch to add the reference examples')
        return None
    img = read_pano_script(src)
    rows = []
    for deg in REFERENCE_ROLLS:
        name = f'roll-{deg}.jpg'
        _write_atomic(out / 'reference' / name, _jpeg(level_grid_strip(img, roll_deg=deg)))
        cat = ('level' if deg == 0 else 'level (within a couple of degrees)' if deg <= 2
               else 'slight tilt' if deg <= 15 else 'strong tilt')
        rows.append(f'    <figure class="rs-ref-fig"><img src="reference/{name}" width="{GRID_VIEW_PX * 4}" '
                    f'height="{GRID_VIEW_PX}" loading="lazy" alt="Reference: the same panorama rolled {deg} degrees '
                    f'about the front-back axis, in the four level views. Suggested answer: {cat}.">'
                    f'<figcaption>Rolled {deg}&deg; (suggested: {cat})</figcaption></figure>')
    return ('    <p>A calibration aid, not a rule from the study: one ordinary panorama that is <b>not</b> one of the '
            'cards, rolled by known angles about its front-back axis and drawn exactly the way the cards are. A roll '
            'shows in the front and back views as a lean (opposite ways) and in the right and left views as the horizon '
            'moving up or down. Suggested mapping: <b>level</b> under about 2&deg;, <b>slight tilt</b> about '
            '3&ndash;15&deg;, <b>strong tilt</b> beyond about 15&deg;, or sideways or upside down. This mapping is the '
            'rubric (see the list above). A real fallen rig tilts about some '
            'other axis too, so judge the worst direction.</p>\n' + '\n'.join(rows))


def _jpeg(img, quality=88):
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=quality)
    return buf.getvalue()


def _paths(out, pid):
    return Path(out) / 'img' / f'{pid}.jpg', Path(out) / 'pano' / f'{pid}.js'


def _fetched(out, pid):
    """True when both files exist and are not empty (writes are atomic, but be strict)."""
    return all(p.exists() and p.stat().st_size > 0 for p in _paths(out, pid))


def _write_atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)       # no stray .tmp on failure (review 2 G8)
        raise


def fetch_one(pid, tok, img_path, pano_path, attempts=3):
    """('ok' | 'gone' | 'failed', reason) for one pano. Only a Graph API 400/404 (or a Graph
    answer without a thumbnail URL) is 'gone'; an image 404 is a retryable failure, because
    Mapillary's signed image URLs expire (CLAUDE.md). Reasons never carry a URL."""
    import requests
    from sources.mapillary import GONE_STATUSES, GRAPH_URL

    reason = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(2 * attempt)
        stage = 'Graph API'
        try:
            meta = requests.get(f'{GRAPH_URL}/{pid}', params={'fields': 'thumb_2048_url', 'access_token': tok},
                                headers=UA, timeout=60)
            if meta.status_code in GONE_STATUSES:
                return 'gone', f'Graph API {meta.status_code}'
            if meta.status_code != 200:
                reason = f'Graph API {meta.status_code}'
                continue
            url = meta.json().get('thumb_2048_url')
            if not url:
                return 'gone', 'Graph API: no thumb_2048_url'
            stage = 'image'
            resp = requests.get(url, headers=UA, timeout=120)
            if resp.status_code != 200:
                reason = f'image {resp.status_code}'
                continue
            img = Image.open(io.BytesIO(resp.content)).convert('RGB')
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=90)
            card = io.BytesIO()
            img.resize(CARD_PX, Image.LANCZOS).save(card, 'JPEG', quality=88)
            _write_atomic(pano_path, review_sheet.pano_script(pid, buf.getvalue()).encode('ascii'))
            _write_atomic(img_path, card.getvalue())
            return 'ok', None
        except Exception as e:  # noqa: BLE001 -- report the class only: messages can carry the URL
            reason = f'{stage}: {type(e).__name__}'
    return 'failed', reason


def fetch(out=OUT):
    """Card image (whole equirect, 1024x512) and look-around file (2048 wide) per selected
    pano. Only status codes are printed, never a URL (it would carry the token)."""
    out = Path(out)
    rows = read_selection(out)
    (out / 'img').mkdir(exist_ok=True)
    (out / 'pano').mkdir(exist_ok=True)
    tok = token()
    gone, failed, done = [], [], 0
    for r in rows:
        pid = r['pano_id']
        if _fetched(out, pid):
            continue
        result, reason = fetch_one(pid, tok, *_paths(out, pid))
        if result == 'ok':
            done += 1
        elif result == 'gone':
            gone.append((pid, reason))
        else:
            failed.append((pid, reason))
    if gone:
        with open(out / 'unavailable.txt', 'a', encoding='utf-8', newline='\n') as f:
            for pid, reason in gone:
                f.write(f'{pid}  # {reason}, {time.strftime("%Y-%m-%d")}\n')
    print(f'fetched {done}; unavailable {len(gone)}; failed {len(failed)} of {len(rows)}')
    for pid, reason in failed:
        print(f'  failed {pid}: {reason} (retry fetch)')
    if gone:
        print('  unavailable panos were added to unavailable.txt: re-run select, then fetch.')
    ref = out / 'reference'
    ref.mkdir(exist_ok=True)
    if not (ref / f'{REFERENCE_PANO}.js').exists():
        result, reason = fetch_one(REFERENCE_PANO, tok, ref / f'{REFERENCE_PANO}.jpg', ref / f'{REFERENCE_PANO}.js')
        print(f'reference panorama: {result}' + (f' ({reason})' if reason else ''))
    if gone or failed:
        sys.exit(1)


INTRO = '''<p>Each card is one Mapillary panorama, shown as four level views: front, right, back and left, each a
90&deg; window drawn as a level camera would see it. Thin cyan lines are true verticals and the red line is the level
horizon. On a level panorama poles and building edges run parallel to the cyan lines and the horizon sits on the red
line; on a tilted one they lean, or the horizon rides up on one side and down on the other. Decide whether the panorama
is <b>level</b>. If the views leave you unsure, open the zoom view (click the image or press <kbd>Enter</kbd>): its
look-around opens level, the way Project Sidewalk shows it, with the same guide lines. While the lines are on, the
view turns left and right but stays level (it cannot tilt up or down, since the lines are true only then); switch them
off to look up or down. Nothing about the panorama's pose or why it is here is shown, and the order is shuffled.</p>
<p>The answer is decided by the tilt in degrees, as in the reference examples below; judge the worst direction:</p>
<ul>
  <li><b>level</b>: within about 2&deg; of level.</li>
  <li><b>slight tilt</b>: about 3&ndash;15&deg; off level.</li>
  <li><b>strong tilt</b>: beyond about 15&deg;, or sideways or upside down.</li>
  <li><b>can't tell</b>: say why in the note.</li>
</ul>
<p>Ratings save in this browser as you go. When you are done, press <b>Export JSON</b> and keep the file.</p>'''


def page(out=OUT):
    """index.html for the selection; refuses while any selected pano lacks its image or pano file."""
    out = Path(out)
    rows = read_selection(out)
    missing = [r['pano_id'] for r in rows if not _fetched(out, r['pano_id'])]
    if missing:
        raise SystemExit(f'page: {len(missing)} of {len(rows)} selected panos have no image or pano file yet '
                         f'(first: {missing[0]}). Run fetch first.')
    if REFERENCE_PANO in {r['pano_id'] for r in rows}:
        raise SystemExit(f'page: the reference panorama {REFERENCE_PANO} is one of the cards')
    ids = sorted((r['pano_id'] for r in rows), key=lambda pid: _rank('card', pid))
    (out / 'grid').mkdir(exist_ok=True)
    for pid in ids:                       # rendered from the local pano files: no network
        _write_atomic(out / 'grid' / f'{pid}.jpg', _jpeg(level_grid_strip(read_pano_script(out / 'pano' / f'{pid}.js'))))
    cards = [{'id': pid, 'label': f'Card {i}', 'img': f'grid/{pid}.jpg', 'pano_id': pid, 'yaw': 0, 'pitch': 0,
              'alt': _alt(f'Card {i}')}
             for i, pid in enumerate(ids, 1)]
    doc = review_sheet.build_card_sheet(
        sheet=SHEET, title='Is this panorama level? (blind tilt sheet, #223)', intro_html=INTRO,
        question='is this panorama level?', verdicts=VERDICTS, cards=cards,
        export_name=f'{SHEET}_verdicts.json', reference_html=reference_html(out),
        reference_title='Reference examples: what known tilt looks like', level_grid=True,
        card_min_px=GRID_VIEW_PX * 4)
    (out / 'index.html').write_text(doc, encoding='utf-8', newline='\n')
    print(out / 'index.html')
    return out / 'index.html'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select', help='draw the cards from the local run records -> selection.csv')
    s.add_argument('--runs-root', required=True, type=Path, help='the runs/ directory holding the nine Mapillary runs')
    s.add_argument('--accept-changed-records', action='store_true',
                   help='draw even though the run records differ from those in the committed selection.json')
    sub.add_parser('fetch', help='download card images and look-around files (Mapillary Graph API)')
    sub.add_parser('page', help='write index.html')
    a = ap.parse_args(argv)
    if a.cmd == 'select':
        select(a.runs_root, OUT, accept_changed_records=a.accept_changed_records)
    elif a.cmd == 'fetch':
        fetch(OUT)
    else:
        page(OUT)


if __name__ == '__main__':
    main()
