"""Tilt-rating sheet (#223), the first sheet on the shared review-sheet module (#222).

Question: Mapillary panos whose pose is a placeholder (exactly level) or over-tilted (past 45
degrees): how many are actually tilted in the image? Jon rates each by eye in look-around.

Strata, drawn from the local run records of the nine Mapillary runs in RUNS:
  over_tilt    every pano whose pose geo.mapillary_pose_status calls POSE_OVER_TILT (a census;
               25 of the 30 are clovis, so results are reported per run).
  placeholder  panos whose computed_rotation is exactly level (tilt under 1e-6 degrees), drawn
               by sequence, because a fallen rig stays fallen: every sequence with LARGE_MIN or
               more such panos, plus N_SMALL_SEQS of the others allocated to runs in proportion
               to their sequence counts (at least one per run that has any); up to PER_SEQ panos
               from each. Each row carries its inclusion weight,
                 (run's eligible small sequences / run's drawn) x (seq_count / seq_drawn),
               where the first factor is 1 for an always-included sequence.
  control      N_CONTROLS ordinary-pose panos spread over the runs, at most one per sequence.
               They keep the sheet blind and check the eye against a known SfM tilt; no
               population rate comes from them.

Every pick is a ranking by sha256(SEED, ...), per run, per sequence, per pano, so excluding a
pano (unavailable.txt) changes only its own sequence's (or stratum's) pick. The page shows the
whole equirect, shuffled, with nothing about pose or stratum. Scoring (later, under #223) must
use the weights: the draw is not a simple random sample.

Usage:
    python scripts/tilt_review_sheet.py select --runs-root <checkout>/runs   # -> selection.csv
    python scripts/tilt_review_sheet.py fetch    # Graph API -> img/ and pano/ (gitignored)
    python scripts/tilt_review_sheet.py page     # -> index.html (gitignored); refuses until fetch is complete

A pano Mapillary no longer serves is appended to unavailable.txt by fetch; re-run select (which
replaces it within its own sequence or stratum, leaving every other card), then fetch and page.
Needs MAPILLARY_ACCESS_TOKEN in the environment or in the checkout's .env; it is never printed.
"""
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import geo  # noqa: E402
import review_sheet  # noqa: E402

OUT = ROOT / 'docs/data/tilt_check_223'
RUNS = ('annapolis', 'budapest_district5', 'clovis', 'desmoines_crosswalk', 'juneau_expansion', 'laurens',
        'morgantown', 'richmond', 'rio_linda')
SEED = 'tilt_check_223:20261211'
PLACEHOLDER_TILT_DEG = 1e-6        # placeholder_pose_panos on #221
LARGE_MIN = 10
N_SMALL_SEQS = 18
PER_SEQ = 2
N_CONTROLS = 20
COLS = ['pano_id', 'run', 'sequence', 'stratum', 'sfm_tilt_deg', 'seq_count', 'seq_drawn', 'weight']
STRATA = ('over_tilt', 'placeholder', 'control')
CARD_PX = (1024, 512)              # the card shows the whole equirect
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
    return 'placeholder' if geo.opensfm_pose(rvec)['tilt_deg'] < PLACEHOLDER_TILT_DEG else 'ok'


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
    """The selection rows (COLS) for the three strata. Sequence sizes, the always-included set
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

    ok = defaultdict(lambda: defaultdict(list))
    for p in panos:
        if p['kind'] == 'ok' and p['pano_id'] not in unavailable:
            ok[p['run']][p['sequence']].append(p)
    runs = sorted(ok, key=lambda r: (-sum(len(v) for v in ok[r].values()), r))
    per_run = {r: N_CONTROLS // len(runs) + (i < N_CONTROLS % len(runs)) for i, r in enumerate(runs)} if runs else {}
    for run in sorted(per_run):
        for seq in sorted(ok[run], key=lambda s: _rank('ctrl-seq', run, s))[:per_run[run]]:
            rows.append(_row(min(ok[run][seq], key=lambda p: _rank('ctrl', p['pano_id'])), 'control'))

    ids = [r['pano_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'a pano was drawn twice'
    return rows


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


def select(runs_root, out=OUT):
    panos, missing, dup = load_panos(runs_root)
    if missing:
        sys.exit(f'select: no results.jsonl under {runs_root} for: {", ".join(missing)}. '
                 'The draw needs all nine runs.')
    if dup:
        print(f'select: {len(dup)} pano ids appear in more than one run; each kept once (first run).')
    rows = draw(panos, read_unavailable(out))
    order = {s: i for i, s in enumerate(STRATA)}
    rows.sort(key=lambda r: (order[r['stratum']], r['run'], r['sequence'], r['pano_id']))
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / 'selection.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    by = Counter((r['stratum'], r['run']) for r in rows)
    print(f'{len(rows)} cards -> {Path(out) / "selection.csv"}')
    for s in STRATA:
        runs = {run: n for (st, run), n in sorted(by.items()) if st == s}
        print(f'  {s}: {sum(runs.values())}  ' + ', '.join(f'{r} {n}' for r, n in runs.items()))
    return rows


def token():
    """MAPILLARY_ACCESS_TOKEN from the environment, else from .env in this checkout or in the
    main checkout this worktree belongs to. Never printed."""
    t = os.environ.get('MAPILLARY_ACCESS_TOKEN')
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
                    return line.split('=', 1)[1].strip().strip('"\'')
    sys.exit('MAPILLARY_ACCESS_TOKEN not set (environment or .env)')


def _paths(out, pid):
    return Path(out) / 'img' / f'{pid}.jpg', Path(out) / 'pano' / f'{pid}.js'


def fetch(out=OUT):
    """Card image (whole equirect, 1024x512) and look-around file (2048 wide) per selected
    pano. Only status codes are printed, never a URL (it would carry the token)."""
    import requests
    from PIL import Image
    from sources.mapillary import GONE_STATUSES, GRAPH_URL

    out = Path(out)
    rows = read_selection(out)
    (out / 'img').mkdir(exist_ok=True)
    (out / 'pano').mkdir(exist_ok=True)
    tok = token()
    gone, failed, done = [], [], 0
    for r in rows:
        pid = r['pano_id']
        img_path, pano_path = _paths(out, pid)
        if img_path.exists() and pano_path.exists():
            continue
        status = None
        for attempt in range(3):
            try:
                meta = requests.get(f'{GRAPH_URL}/{pid}', params={'fields': 'thumb_2048_url', 'access_token': tok},
                                    headers=UA, timeout=60)
                status = meta.status_code
                if status in GONE_STATUSES:
                    break
                meta.raise_for_status()
                url = meta.json().get('thumb_2048_url')
                if not url:
                    status = 'no thumb_2048_url'
                    break
                resp = requests.get(url, headers=UA, timeout=120)
                status = resp.status_code
                resp.raise_for_status()
                img = Image.open(io.BytesIO(resp.content)).convert('RGB')
                buf = io.BytesIO()
                img.save(buf, 'JPEG', quality=90)
                img.resize(CARD_PX, Image.LANCZOS).save(img_path, quality=88)
                pano_path.write_text(review_sheet.pano_script(pid, buf.getvalue()), encoding='ascii')
                status = 'ok'
                break
            except Exception as e:  # noqa: BLE001 -- report the class only: messages can carry the URL
                status = status if isinstance(status, int) else type(e).__name__
                time.sleep(2 * (attempt + 1))
        if status == 'ok':
            done += 1
        elif status in GONE_STATUSES or status == 'no thumb_2048_url':
            gone.append((pid, status))
        else:
            failed.append((pid, status))
    if gone:
        with open(out / 'unavailable.txt', 'a', encoding='utf-8', newline='\n') as f:
            for pid, status in gone:
                f.write(f'{pid}  # Graph API {status}, {time.strftime("%Y-%m-%d")}\n')
    print(f'fetched {done}; unavailable {len(gone)}; failed {len(failed)} of {len(rows)}')
    for pid, status in failed:
        print(f'  failed {pid}: {status} (retry fetch)')
    if gone:
        print('  unavailable panos were added to unavailable.txt: re-run select, then fetch.')
    if gone or failed:
        sys.exit(1)


INTRO = '''<p>Each card is one Mapillary panorama, shown whole: the 360&deg; image flattened, so its left and right
edges meet behind the camera. Decide whether the panorama is <b>level</b>. Judge it in the zoom view: click the image
(or press <kbd>Enter</kbd>), wait for the look-around, and drag or use the arrow keys to look along the street and at
building edges. The look-around opens level, the way Project Sidewalk shows it. Nothing about the panorama's pose or
why it is here is shown, and the order is shuffled.</p>
<ul>
  <li><b>level</b>: the horizon is level and vertical edges are upright in look-around.</li>
  <li><b>slight tilt</b>: the horizon is visibly off level, but the scene reads upright without turning your head.</li>
  <li><b>strong tilt</b>: the image is sideways, upside down, or rotated so far that ground and sky are not where they
    belong.</li>
  <li><b>can't tell</b>: say why in the note.</li>
</ul>
<p>Ratings save in this browser as you go. When you are done, press <b>Export JSON</b> and keep the file.</p>'''


def page(out=OUT):
    """index.html for the selection; refuses while any selected pano lacks its image or pano file."""
    out = Path(out)
    rows = read_selection(out)
    missing = [r['pano_id'] for r in rows if not all(p.exists() for p in _paths(out, r['pano_id']))]
    if missing:
        raise SystemExit(f'page: {len(missing)} of {len(rows)} selected panos have no image or pano file yet '
                         f'(first: {missing[0]}). Run fetch first.')
    ids = sorted((r['pano_id'] for r in rows), key=lambda pid: _rank('card', pid))
    cards = [{'id': pid, 'label': f'Card {i}', 'img': f'img/{pid}.jpg', 'pano_id': pid, 'yaw': 0, 'pitch': 0,
              'alt': f'Card {i}: the whole 360-degree panorama, flattened; open the zoom view to look around'}
             for i, pid in enumerate(ids, 1)]
    doc = review_sheet.build_card_sheet(
        sheet=SHEET, title='Is this panorama level? (blind tilt sheet, #223)', intro_html=INTRO,
        question='is this panorama level?', verdicts=VERDICTS, cards=cards,
        export_name=f'{SHEET}_verdicts.json')
    (out / 'index.html').write_text(doc, encoding='utf-8', newline='\n')
    print(out / 'index.html')
    return out / 'index.html'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select', help='draw the cards from the local run records -> selection.csv')
    s.add_argument('--runs-root', required=True, type=Path, help='the runs/ directory holding the nine Mapillary runs')
    sub.add_parser('fetch', help='download card images and look-around files (Mapillary Graph API)')
    sub.add_parser('page', help='write index.html')
    a = ap.parse_args(argv)
    if a.cmd == 'select':
        select(a.runs_root)
    elif a.cmd == 'fetch':
        fetch()
    else:
        page()


if __name__ == '__main__':
    main()
