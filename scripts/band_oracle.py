"""Human-oracle rating of the NoSidewalk ground band on the Laurens discordant streets (issue 246).

A STUDY, not production. Pre-registration and results: docs/band-oracle.md.

Question. On the 18 Laurens, IA streets with one absent and one present face (#208), every
segmenter in the #246 bench ranks the two faces at about chance. Is that because the segmenters
miss sidewalk a person sees inside the scored band, or because of the band, the pooling, the
views or the labels? Jon rates, blind, whether each view's scored band holds sidewalk; this
script compares those ratings with the segmenters view by view, and face by face.

    # 1. card plan (seeded; writes docs/data/band_oracle/cards.csv, the key: do not open before rating)
    python scripts/band_oracle.py plan
    # 2. fetch the raw views named in the plan from klone's #208 work dir into <src>, then
    python scripts/band_oracle.py render --views <src> --out <page dir>
    # 3. the page (one self-contained index.html beside img/)
    python scripts/band_oracle.py sheet --out <page dir>
    # 4. after rating: the page's export
    python scripts/band_oracle.py score --export band_oracle_246_verdicts.json
    python scripts/band_oracle.py score --mock      # dry run on a seeded fake export

Ids are city-scoped throughout (`laurens:<edge>:<side>`, from #208's tables).
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import nosidewalk_zeroshot as nz  # noqa: E402

LAU = ROOT / 'docs' / 'data' / 'nosidewalk_laurens'
BENCH = ROOT / 'docs' / 'data' / 'segmenter_bench'
OUT = ROOT / 'docs' / 'data' / 'band_oracle'
SHEET = 'band_oracle_246'

SEED = 20261217
N_WARMUP = 6                 # unscored, from non-discordant study streets, shown first
N_DUPLICATES = 24            # silent repeats of main views, for intra-rater agreement
MIN_STREET_GAP = 10          # no two cards of one street within this many positions
MIN_DUP_GAP = 100            # a repeat sits at least this many cards after its original
DUP_STREET_GAP = 5           # and at least this many cards from another card of its street
N_BOOT = 2000
BOOT_SEED = 20261208         # #208's bootstrap seed
DIM = 0.45                   # brightness kept outside the band
TICK_PX = 28

VERDICTS = [
    ('yes', 'yes', 'sidewalk runs through more than half the band width'),
    ('some', 'some', 'a piece: it ends, starts, or is a short stub'),
    ('no', 'no', 'no sidewalk anywhere in view'),
    ('outside', 'outside band', 'sidewalk visible, but not inside the band'),
    ('cant_tell', "can't tell", 'blocked, blurry, or too dark to judge'),
]
# Primary value of each verdict; None = unobserved. Sensitivities override these.
VALUE = {'yes': 1.0, 'some': 0.5, 'no': 0.0, 'outside': 0.0, 'cant_tell': None}
ARMS = ['baseline', 'eomt-cityscapes', 'eomt-dinov3-ade', 'oneformer-cityscapes', 'sam3']
POOLS = ['q75', 'mean', 'q25', 'min']


# --- tables --------------------------------------------------------------------------------

def read_csv(p):
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def faces():
    return {r['face_uid']: r for r in read_csv(LAU / 'face_scores.csv')}


def street_uid(face_uid):
    """'laurens:12:left' -> 'laurens:12' (city-scoped street id)."""
    city, edge, _side = face_uid.split(':')
    return f'{city}:{edge}'


def views():
    return read_csv(LAU / 'views_gsv.csv') + read_csv(LAU / 'views_mly.csv')


# --- 1. plan -------------------------------------------------------------------------------

def order_with_gap(items, rng, key, gap, ready=lambda x, placed: True):
    """Greedy shuffle: no two items with the same key within `gap` positions (relaxed only when
    nothing else can go), drawing from the key with the most items left so none piles up at the
    end. `ready(item, placed)` can hold an item back (a repeat until its original is far enough).

        >>> o = order_with_gap(list('aabbcc'), random.Random(1), lambda x: x, 2)
        >>> all(o[i] != o[i + 1] for i in range(len(o) - 1))
        True
    """
    left = list(items)
    rng.shuffle(left)
    out = []
    while left:
        avail = [i for i, x in enumerate(left) if ready(x, out)] or list(range(len(left)))
        for g in range(gap, -1, -1):
            recent = {key(x) for x in out[-g:]} if g else set()
            ok = [i for i in avail if key(left[i]) not in recent]
            if ok:
                n_left = Counter(key(x) for x in left)
                top = max(n_left[key(left[i])] for i in ok)
                out.append(left.pop(rng.choice([i for i in ok if n_left[key(left[i])] == top])))
                break
    return out


def cmd_plan(args):
    fs = faces()
    ap = {u for u, r in fs.items() if r['pattern'] == 'AP'}
    agree = sorted(u for u, r in fs.items() if r['pattern'] in ('AA', 'PP') and r['truth'] in ('absent', 'present'))
    allv = views()
    main = [v for v in allv if v['face_uid'] in ap]
    rng = random.Random(SEED)
    warm_faces = set(rng.sample(agree, N_WARMUP))
    warm_pool = [v for v in allv if v['face_uid'] in warm_faces]
    warm = []
    for u in sorted(warm_faces):        # one view per warm-up face
        warm.append(rng.choice([v for v in warm_pool if v['face_uid'] == u]))
    order = order_with_gap(main, rng, lambda v: street_uid(v['face_uid']), MIN_STREET_GAP)
    rows = [dict(kind='main', v=v) for v in order]
    # repeats: originals from early enough that a slot MIN_DUP_GAP later exists; each repeat
    # keeps DUP_STREET_GAP cards from its own street (the main cards keep MIN_STREET_GAP)
    for oi in sorted(rng.sample(range(len(order) - MIN_DUP_GAP - 20), N_DUPLICATES), reverse=True):
        v = order[oi]
        s = street_uid(v['face_uid'])
        at = next(i for i, r in enumerate(rows) if r['kind'] == 'main' and r['v'] is v)
        cands = [p for p in range(at + MIN_DUP_GAP, len(rows) + 1)
                 if all(street_uid(r['v']['face_uid']) != s for r in rows[max(0, p - DUP_STREET_GAP):p + DUP_STREET_GAP])]
        if not cands:
            raise SystemExit(f'no slot for the repeat of {v["view_id"]}')
        rows.insert(rng.choice(cands), dict(kind='dup', v=v))
    out = []
    for i, v in enumerate(warm, 1):
        out.append({'card_id': f'w{i:02d}', 'kind': 'warmup', 'view_id': v['view_id'], 'source': v['source'],
                    'face_uid': v['face_uid'], 'street_uid': street_uid(v['face_uid'])})
    for i, r in enumerate(rows, 1):
        v = r['v']
        out.append({'card_id': f'c{i:03d}', 'kind': r['kind'], 'view_id': v['view_id'], 'source': v['source'],
                    'face_uid': v['face_uid'], 'street_uid': street_uid(v['face_uid'])})
    first = {}
    for r in out:
        if r['kind'] == 'main':
            first[r['view_id']] = r['card_id']
    for r in out:
        r['dup_of'] = first[r['view_id']] if r['kind'] == 'dup' else ''
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'cards.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    c = Counter(r['kind'] for r in out)
    print(f'cards.csv: {dict(c)}; main views {len(main)} on {len(ap)} faces, '
          f'{len({street_uid(u) for u in ap})} streets')
    with open(OUT / 'views_needed.txt', 'w', encoding='utf-8') as f:
        for vid in sorted({r['view_id'] for r in out}):
            f.write(f'{vid}\n')


def plan_rows():
    return read_csv(OUT / 'cards.csv')


# --- 2. render -----------------------------------------------------------------------------

def band_mask(size=nz.VIEW_SIZE):
    """Boolean mask of the scored band in a view: per row, the column span of band_pixels.

    band_pixels samples the ground every 0.25 m, which leaves gaps between pixels and skips
    some pixel rows; the per-row span, interpolated across skipped rows, closes them."""
    b = nz.band_pixels()
    m = np.zeros((size, size), dtype=bool)
    rows = np.unique(b['row'])
    lo = np.array([b['col'][b['row'] == r].min() for r in rows])
    hi = np.array([b['col'][b['row'] == r].max() for r in rows])
    for r in range(rows[0], rows[-1] + 1):      # the grid skips some pixel rows: interpolate them
        m[r, int(np.floor(np.interp(r, rows, lo))):int(np.ceil(np.interp(r, rows, hi))) + 1] = True
    hit = np.zeros_like(m)
    hit[b['row'], b['col']] = True
    assert (hit & ~m).sum() == 0, 'a scored pixel lies outside the drawn band'
    near_far_row = int(round(float(np.mean(b['row'][np.abs(b['d'] - nz.BAND_NEAR_FAR_SPLIT_M) < nz.BAND_STEP_M / 2]))))
    return m, near_far_row


def manifest_sha():
    with gzip.open(LAU / 'input_manifest.json.gz', 'rt', encoding='utf-8') as f:
        files = json.load(f)['files']
    return {Path(k).stem: v['sha256'] for k, v in files.items() if '/views/' in k}


def cmd_render(args):
    from PIL import Image
    src, out = Path(args.views), Path(args.out)
    (out / 'img').mkdir(parents=True, exist_ok=True)
    want = manifest_sha()
    mask, nf_row = band_mask()
    rows = plan_rows()
    bad = []
    for r in rows:
        p = next(iter(src.rglob(r['view_id'] + '.jpg')), None)
        if p is None:
            bad.append((r['view_id'], 'missing'))
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != want.get(r['view_id']):
            bad.append((r['view_id'], 'sha256 mismatch'))
            continue
        a = np.asarray(Image.open(p).convert('RGB')).astype(np.float32)
        if a.shape[:2] != mask.shape:
            bad.append((r['view_id'], f'size {a.shape}'))
            continue
        a[~mask] *= DIM
        a = a.clip(0, 255).astype(np.uint8)
        for x0, x1 in ((0, TICK_PX), (mask.shape[1] - TICK_PX, mask.shape[1])):   # 8 m ticks at both edges
            a[nf_row - 2:nf_row + 2, x0:x1] = (255, 255, 255)
            a[nf_row - 3, x0:x1] = a[nf_row + 2, x0:x1] = (0, 0, 0)
        Image.fromarray(a).save(out / 'img' / f"{r['card_id']}.jpg", quality=90)
    if bad:
        raise SystemExit(f'{len(bad)} views refused: {bad[:5]}')
    print(f'rendered {len(rows)} cards into {out / "img"}; band rows {np.where(mask.any(1))[0][[0, -1]]}, 8 m at {nf_row}')


# --- 3. sheet ------------------------------------------------------------------------------

INTRO = '''<p>Each card is one view toward one side of a street in Laurens, IA, from a GSV or Mapillary
panorama. The <strong>undimmed strip</strong> is the ground band the NoSidewalk score reads (3 to 15 m
out from the camera); the short white ticks at both edges mark 8 m. Rate what is <em>inside the
undimmed strip</em>.</p>
<p>Cards w01 to w06 are a warm-up and are not scored. Some cards may appear twice; rate each as you
see it. Take a break about halfway. Please do not open <code>docs/data/band_oracle/cards.csv</code>
until you have exported.</p>'''

RUBRIC = '''<ul>
<li><strong>yes</strong>: a sidewalk (paved walkway along the street) runs through more than half the
band's width.</li>
<li><strong>some</strong>: sidewalk in the band over half its width or less: it ends, starts, or is a stub.</li>
<li><strong>no</strong>: no sidewalk anywhere in the view.</li>
<li><strong>outside band</strong>: a sidewalk is visible but does not enter the band (beyond 15 m, or
nearer than 3 m, or off to one side).</li>
<li><strong>can't tell</strong>: the band is blocked (car, tree, hedge), blurred or too dark to judge.</li>
</ul>
<p>Edge cases: a walk from the street to a front door, and a driveway apron, are <em>not</em> sidewalk.
Cracked, weathered or grass-edged concrete sidewalk <em>is</em>. Gravel or dirt paths are not. Judge
width left to right: a sidewalk running across the band counts by how much of the band's width it
spans, even if the band's top or bottom edge cuts it lengthwise (a curb-tight sidewalk half below the
3 m edge is still <strong>yes</strong> if it spans most of the width). A sidewalk that enters the band
only at one end or a corner counts as <strong>some</strong>. Use the note for any card where the band
edge cuts the sidewalk.</p>
<p>Any street's sidewalk counts, including a cross street's sidewalk running away from the camera near an
intersection; rate it by the share of the band's width it covers (usually <strong>some</strong>) and write
"cross street" in the note.</p>'''


def cmd_sheet(args):
    from review_sheet import build_card_sheet
    out = Path(args.out)
    cards = []
    for r in plan_rows():
        lab = f"Warm-up {int(r['card_id'][1:])}" if r['kind'] == 'warmup' else f"Card {int(r['card_id'][1:])}"
        cards.append({'id': r['card_id'], 'label': lab, 'img': f"img/{r['card_id']}.jpg",
                      'alt': f'{lab}: a view toward one side of a street; the scored ground band is the undimmed strip'})
    html = build_card_sheet(sheet=SHEET, title='Sidewalk inside the band? (Laurens, issue 246)', intro_html=INTRO,
                            question='is there sidewalk inside the undimmed band?', verdicts=VERDICTS, cards=cards,
                            export_name=f'{SHEET}_verdicts.json', reference_html=RUBRIC, reference_title='Rubric',
                            card_min_px=520)
    (out / 'index.html').write_text(html, encoding='utf-8', newline='\n')
    print(f'{out / "index.html"}: {len(cards)} cards')


# --- 4. score ------------------------------------------------------------------------------

def arm_view_shares(arm):
    """{view_id: {'walk_share', 'sidewalk_share', 'observed'}} from an arm's committed bands."""
    d = LAU if arm == 'baseline' else BENCH / arm / 'laurens'
    meta = json.loads((d / 'bands_meta.json').read_text(encoding='utf-8'))
    id2label = {int(k): v for k, v in meta['id2label'].items()}
    out = {}
    with gzip.open(d / 'view_bands.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            s = nz.view_score(r['all'], id2label)
            out[r['view_id']] = s
    return out


def arm_tau(arm):
    """The arm's own Seattle dev tau (#246 bench), the per-view cut for miss/false rates."""
    return json.loads((BENCH / arm / 'seattle' / 'metrics.json').read_text(encoding='utf-8'))['tau_dev']


def auc_high(scores, pos):
    """P(score_pos > score_neg), ties 1/2: a higher score should mean sidewalk."""
    s = np.asarray(scores, float)
    y = np.asarray(pos, bool)
    if y.all() or not y.any():
        return None
    a, b = s[y], s[~y]
    return float(((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])).mean())


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y).correlation
    return None if r != r else float(r)


def cluster_boot(units, fn, n=N_BOOT, seed=BOOT_SEED):
    """Street-cluster bootstrap: resample streets with replacement, fn(list of units) -> float|None."""
    by = defaultdict(list)
    for u in units:
        by[u['street_uid']].append(u)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        v = fn([u for i in pick for u in by[keys[i]]])
        if v is not None:
            reps.append(v)
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))] if len(reps) >= n // 2 else None


def pool_vals(vals, how, min_n):
    v = [x for x in vals if x is not None]
    if len(v) < min_n:
        return None
    return {'q75': lambda: float(np.percentile(v, 75)), 'mean': lambda: float(np.mean(v)),
            'q25': lambda: float(np.percentile(v, 25)), 'min': lambda: float(min(v))}[how]()


def face_table(view_rows, value, seg, how, min_n=nz.MIN_OBSERVED_PANOS, common=False, binarize=None):
    """Per AP face: oracle and segmenter pooled scores from the same views.

    common=True drops a view from the segmenter when the oracle has no value for it (and the
    reverse), so both pool the same view set."""
    by = defaultdict(list)
    for r in view_rows:
        by[r['face_uid']].append(r)
    out = {}
    for u, rs in by.items():
        o, s = [], []
        for r in rs:
            ov = value(r['verdict'])
            sv = seg.get(r['view_id'], {})
            sv = sv.get('walk_share') if sv.get('observed') else None
            if sv is not None and binarize is not None:
                sv = float(sv >= binarize)
            if common and (ov is None or sv is None):
                ov = sv = None
            o.append(ov)
            s.append(sv)
        out[u] = (pool_vals(o, how, min_n), pool_vals(s, nz.POOL_PRIMARY if how == 'q75' else how, min_n))
    return out


def disc_metrics(ft, fs):
    """Discordant AUC (absent scores lower) and within-street win/tie/loss, by clean/partial."""
    rows = []
    for u, (o, s) in ft.items():
        rows.append({'face_uid': u, 'street_uid': street_uid(u), 'absent': fs[u]['truth'] == 'absent',
                     'tier': fs[u]['tier'], 'o': o, 's': s})
    res = {}
    for k in ('o', 's'):
        ok = [r for r in rows if r[k] is not None]
        res[f'auc_{k}'] = nz.weighted_auc([r[k] for r in ok], [r['absent'] for r in ok]) if ok else None
    st = defaultdict(dict)
    for r in rows:
        st[r['street_uid']]['a' if r['absent'] else 'p'] = r
    for k in ('o', 's'):
        for grp in ('clean', 'partial', 'all'):
            w = t = l = 0
            for pair in st.values():
                a, p = pair.get('a'), pair.get('p')
                if not a or not p or a[k] is None or p[k] is None:
                    continue
                g = 'clean' if a['tier'] == 'full' else 'partial'
                if grp != 'all' and g != grp:
                    continue
                w += p[k] > a[k]
                t += p[k] == a[k]
                l += p[k] < a[k]
            res[f'wtl_{k}_{grp}'] = [w, t, l]
    return res, rows


def paired_diff_ci(rows):
    def f(sample):
        a = [r for r in sample if r['o'] is not None and r['s'] is not None]
        ao = nz.weighted_auc([r['o'] for r in a], [r['absent'] for r in a])
        as_ = nz.weighted_auc([r['s'] for r in a], [r['absent'] for r in a])
        return None if ao is None or as_ is None else ao - as_
    return f(rows), cluster_boot(rows, f)


def weighted_kappa(pairs, cats=('no', 'some', 'yes')):
    """Linear-weighted Cohen's kappa on ordinal pairs (outside counted as no; can't tell dropped)."""
    m = {'outside': 'no'}
    p = [(m.get(a, a), m.get(b, b)) for a, b in pairs]
    p = [(a, b) for a, b in p if a in cats and b in cats]
    if not p:
        return None, 0
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((k, k))
    for a, b in p:
        o[idx[a], idx[b]] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    w = np.abs(np.subtract.outer(range(k), range(k))) / (k - 1)
    den = (w * e).sum()
    return (None if den == 0 else float(1 - (w * o).sum() / den)), len(p)


def load_export(args, plan):
    if args.mock:
        rng = random.Random(1)
        fs = faces()
        verd = {}
        for r in plan:
            ab = fs[r['face_uid']]['truth'] == 'absent'
            verd[r['card_id']] = rng.choices(['yes', 'some', 'no', 'outside', 'cant_tell'],
                                             [1, 3, 5, 1, 1] if ab else [6, 2, 1, 1, 1])[0]
        return verd, 'mock'
    exp = json.loads(Path(args.export).read_text(encoding='utf-8'))
    from review_sheet import items_sha
    if exp.get('sheet') != SHEET or exp.get('items_sha256_16') != items_sha([r['card_id'] for r in plan]):
        raise SystemExit('export does not match this card plan (sheet or items_sha256_16)')
    args.notes = {k: (c.get('note') or '') for k, c in exp.get('cards', {}).items()}
    return exp['verdicts'], hashlib.sha256(Path(args.export).read_bytes()).hexdigest()


def cmd_score(args):
    plan = plan_rows()
    verd, export_sha = load_export(args, plan)
    fs = faces()
    missing = [r['card_id'] for r in plan if r['kind'] != 'warmup' and not verd.get(r['card_id'])]
    if missing and not args.mock:
        print(f'WARNING: {len(missing)} undecided scored cards, e.g. {missing[:5]}')
    main = [dict(r, verdict=verd.get(r['card_id'])) for r in plan if r['kind'] == 'main']
    dups = [(verd.get(r['dup_of']), verd.get(r['card_id'])) for r in plan if r['kind'] == 'dup']
    seg = {a: arm_view_shares(a) for a in ARMS}
    taus = {a: arm_tau(a) for a in ARMS}
    M = {'export_sha256': export_sha, 'n_main': len(main), 'verdict_counts': {}, 'per_view': {}, 'per_face': {},
         'sensitivity': {}, 'reliability': {}}
    for src in ('gsv', 'mly', 'all'):
        rs = [r for r in main if src == 'all' or r['source'] == src]
        M['verdict_counts'][src] = dict(Counter(r['verdict'] for r in rs))
        M['verdict_counts'][src + '_by_truth'] = {t: dict(Counter(r['verdict'] for r in rs if fs[r['face_uid']]['truth'] == t))
                                                 for t in ('absent', 'present')}
    # Stage 1: per view
    for arm in ARMS:
        for share in (('walk_share', 'sidewalk_share') if arm == 'baseline' else ('walk_share',)):
            for src in ('gsv', 'mly', 'all'):
                u = [dict(r, x=seg[arm][r['view_id']][share]) for r in main
                     if (src == 'all' or r['source'] == src) and seg[arm].get(r['view_id'], {}).get('observed')
                     and r['verdict'] in ('yes', 'some', 'no', 'outside')]
                yn = [r for r in u if r['verdict'] in ('yes', 'no', 'outside')]
                ordv = {'no': 0, 'outside': 0, 'some': 1, 'yes': 2}

                def auc_f(s):
                    s = [r for r in s if r['verdict'] in ('yes', 'no', 'outside')]
                    return auc_high([r['x'] for r in s], [r['verdict'] == 'yes' for r in s])

                def rho_f(s):
                    return spearman([r['x'] for r in s], [ordv[r['verdict']] for r in s]) if len(s) > 2 else None
                tau = taus[arm]
                yes = [r for r in u if r['verdict'] == 'yes']
                no = [r for r in u if r['verdict'] in ('no', 'outside')]
                M['per_view'][f'{arm}|{share}|{src}'] = {
                    'n': len(u), 'n_yes': len(yes), 'n_no': len(no),
                    'auc_yes_vs_no': auc_f(yn), 'auc_ci95': cluster_boot(yn, auc_f),
                    'auc_yessome_vs_no': auc_high([r['x'] for r in u], [r['verdict'] != 'no' and r['verdict'] != 'outside' for r in u]),
                    'spearman': rho_f(u), 'spearman_ci95': cluster_boot(u, rho_f),
                    'tau': tau,
                    'miss_rate_on_yes': (sum(r['x'] < tau for r in yes) / len(yes)) if yes else None,
                    'false_rate_on_no': (sum(r['x'] >= tau for r in no) / len(no)) if no else None,
                }
    yes_ids = [r['view_id'] for r in main if r['verdict'] == 'yes']
    missed_by = Counter()
    for v in yes_ids:
        k = sum(1 for a in ARMS if seg[a].get(v, {}).get('observed') and seg[a][v]['walk_share'] < taus[a])
        missed_by[k] += 1
    M['per_view']['yes_views_missed_by_k_arms'] = dict(sorted(missed_by.items()))

    # Stage 2: per face, discordant streets, per source
    def run(src, value=lambda v: VALUE.get(v) if v else None, how='q75', min_n=nz.MIN_OBSERVED_PANOS,
            common=False, binarize=None, arm='baseline'):
        rs = [r for r in main if r['source'] == src]
        ft = face_table(rs, value, seg[arm], how, min_n, common, binarize)
        res, rows = disc_metrics(ft, fs)
        d, ci = paired_diff_ci(rows)
        res['auc_oracle_minus_seg'] = d
        res['diff_ci95'] = ci
        res['auc_o_ci95'] = cluster_boot(rows, lambda s: nz.weighted_auc(
            [r['o'] for r in s if r['o'] is not None], [r['absent'] for r in s if r['o'] is not None]))
        res['n_faces_oracle'] = sum(r['o'] is not None for r in rows)
        return res
    for src in ('gsv', 'mly'):
        M['per_face'][f'{src}|q75'] = run(src)
        M['per_face'][f'{src}|q75|common'] = run(src, common=True)
        M['per_face'][f'{src}|q75|binarized_seg'] = run(src, binarize=taus['baseline'])
        for how in POOLS[1:]:
            M['per_face'][f'{src}|{how}'] = run(src, how=how)
        for arm in ARMS[1:]:
            M['per_face'][f'{src}|q75|vs_{arm}'] = run(src, arm=arm)
        sens = {
            'outside_as_1': lambda v: 1.0 if v == 'outside' else (VALUE.get(v) if v else None),
            'some_0': lambda v: 0.0 if v == 'some' else (VALUE.get(v) if v else None),
            'some_0.25': lambda v: 0.25 if v == 'some' else (VALUE.get(v) if v else None),
            'some_1': lambda v: 1.0 if v == 'some' else (VALUE.get(v) if v else None),
            'cant_tell_0': lambda v: 0.0 if v == 'cant_tell' else (VALUE.get(v) if v else None),
        }
        for name, fn in sens.items():
            for how in ('q75', 'mean'):
                M['sensitivity'][f'{src}|{how}|{name}'] = run(src, value=fn, how=how)
        M['sensitivity'][f'{src}|q75|min_n_1'] = run(src, min_n=1)
    # reliability
    k, n = weighted_kappa(dups)
    M['reliability']['dup_weighted_kappa'] = k
    M['reliability']['dup_pairs_used'] = n
    M['reliability']['dup_exact_agreement'] = (sum(a == b for a, b in dups if a and b) / max(1, sum(1 for a, b in dups if a and b)))
    half = len(plan) // 2
    pos = {r['card_id']: i for i, r in enumerate(plan)}
    M['reliability']['first_half'] = dict(Counter(r['verdict'] for r in main if pos[r['card_id']] < half))
    M['reliability']['second_half'] = dict(Counter(r['verdict'] for r in main if pos[r['card_id']] >= half))
    M['diagnostic'] = diagnostic(main, fs)
    notes = getattr(args, 'notes', {})          # descriptive (doc section 7): corner spill-over
    cross = [r for r in main if 'cross street' in notes.get(r['card_id'], '').lower()]
    M['cross_street_notes'] = {f"{src}|{t}": sum(1 for r in cross if r['source'] == src and fs[r['face_uid']]['truth'] == t)
                               for src in ('gsv', 'mly') for t in ('absent', 'present')}
    name = 'metrics_mock.json' if args.mock else 'metrics.json'
    (OUT / name).write_text(json.dumps(M, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    report(M)
    print(f'wrote {OUT / name}')


def diagnostic(main, fs):
    """Per discordant street where the oracle (mean pooling) does not rank the present face above
    the absent one, per source: tier, the absent face's expert-label count and mid-block count,
    and how many of its labels sit on panos outside the run records."""
    out = []
    ps = read_csv(LAU / 'panos_mly.csv') + read_csv(LAU / 'panos_gsv.csv')
    run_panos = {r.get('pano_id') for r in ps}
    labels = {}
    with gzip.open(LAU / 'snapshot_2026-12-09' / 'raw_labels.csv.gz', 'rt', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            labels[r['label_id']] = r
    by = defaultdict(lambda: defaultdict(list))
    for r in main:
        by[(street_uid(r['face_uid']), r['source'])][fs[r['face_uid']]['truth']].append(VALUE.get(r['verdict']) if r['verdict'] else None)
    for (st, src), d in sorted(by.items()):
        a = pool_vals(d.get('absent', []), 'mean', 1)
        p = pool_vals(d.get('present', []), 'mean', 1)
        if a is None or p is None or p > a:
            continue
        af = next(u for u in fs if street_uid(u) == st and fs[u]['truth'] == 'absent')
        lids = fs[af].get('label_ids', '').split() if 'label_ids' in fs[af] else []
        if not lids:
            lids = next((r['label_ids'].split() for r in read_csv(LAU / 'faces.csv') if r['face_uid'] == af), [])
        off = sum(1 for lid in lids if labels.get(lid, {}).get('pano_id') not in run_panos)
        fr = next(r for r in read_csv(LAU / 'faces.csv') if r['face_uid'] == af)
        out.append({'street_uid': st, 'source': src, 'oracle_mean_absent': a, 'oracle_mean_present': p,
                    'tier': fs[af]['tier'], 'n_labels': int(fr['n_labels']), 'n_mid_block': int(fr['n_mid_block']),
                    'n_labels_on_non_run_panos': off})
    return out


def report(M):
    f = lambda x: '-' if x is None else (f'{x:.3f}' if isinstance(x, float) else str(x))  # noqa: E731
    ci = lambda c: '' if not c else f' [{c[0]:.2f}, {c[1]:.2f}]'  # noqa: E731
    print('verdicts:', M['verdict_counts'])
    print('\nStage 1, per view (AUC: segmenter share, Jon yes vs no+outside)')
    for k, v in M['per_view'].items():
        if isinstance(v, dict) and 'auc_yes_vs_no' in v:
            print(f"  {k:42s} n={v['n']:3d} (yes {v['n_yes']}, no {v['n_no']}) AUC {f(v['auc_yes_vs_no'])}{ci(v['auc_ci95'])} rho {f(v['spearman'])}"
                  f" miss|yes {f(v['miss_rate_on_yes'])} false|no {f(v['false_rate_on_no'])}")
    print('  yes views missed by k arms:', M['per_view']['yes_views_missed_by_k_arms'])
    print('\nStage 2, per face (18 discordant streets)')
    for k, v in M['per_face'].items():
        print(f"  {k:30s} oracle {f(v['auc_o'])}{ci(v['auc_o_ci95'])} seg {f(v['auc_s'])} diff {f(v['auc_oracle_minus_seg'])}"
              f"{ci(v['diff_ci95'])} W/T/L oracle clean {v['wtl_o_clean']} partial {v['wtl_o_partial']}"
              f" | seg clean {v['wtl_s_clean']} partial {v['wtl_s_partial']}")
    print('\nreliability:', M['reliability'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    p = sub.add_parser('render')
    p.add_argument('--views', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('sheet')
    p.add_argument('--out', required=True)
    p = sub.add_parser('score')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--export')
    g.add_argument('--mock', action='store_true')
    a = ap.parse_args(argv)
    {'plan': cmd_plan, 'render': cmd_render, 'sheet': cmd_sheet, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
