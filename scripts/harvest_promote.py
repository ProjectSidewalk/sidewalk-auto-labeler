"""Crosswalk harvest, label set L2: promote the Opus-confirmed cards that have paint but no inventory (#247).

`scripts/harvest_labels.py` (#244) builds label set L1. Its positives need an inventory feature, so a
det or vis card that Opus called `crosswalk` with no inventory feature nearby stays ignore
(`crosswalk_no_inventory`). This post-pass reads a finished L1 build and writes L2 = L1 plus those
cards turned into positives, under the dated amendment's rule:

- (a) the card's L1 outcome is ignore `crosswalk_no_inventory`;
- (b) its frozen `vistas_xw_002` flag is 1 (Vistas paint within 0.02 widths of the card point);
- (c) it is not `on_positive_component` in L1 (read from the build, never recomputed);
- (d) the rater did not answer `not_crosswalk` or `cant_tell` for it on sheet B (`harvest_j4_244`);
- (e) it yields a qualifying piece: the builder's localisation with the card point as the seed;
- (f) its piece point is more than 0.05 (+2e-6) from every L1 negative, and no L1 negative's trainer
  disc touches its piece (tested with and without the seam wrap). Otherwise it stays ignore and is
  counted as `promotion_near_negative`.

The builder is not edited: every build's MANIFEST.json records its sha256, so an edit would fail the
`--check` of every existing build. This script imports the builder's geometry and refuses to run if
the builder file differs from the one that made the base build.

Duplicates on one crosswalk (decision PENDING): `--merge-radius R` merges promoted cards on one
component whose piece points chain within R into one positive; `--l1-positive-radius R` keeps a card
ignore (`promotion_near_l1_positive`) when its piece point is within R of an L1 positive point. A
build (--out) needs both given explicitly (0 = off, the plain split); --counts-only reads a missing one
as 0 and always reports the counts under both readings. The manifest records both values.

Outputs (--out): labels.jsonl, pieces/, rampnet/, held/, items_mlyh.jsonl, next_stage_candidates.csv,
VISTAS_SHA256SUMS (as the builder's), plus promotion_outcomes.csv (one row per candidate),
BASE_MANIFEST.json and BASE_SHA256SUMS (the base build's, copied), MANIFEST.json (`label_set: "L2"`)
and SHA256SUMS. Panos without a promoted card keep their files byte for byte.

Usage:
    python scripts/harvest_promote.py --base-build <L1 build> --root <harvest root> \\
        --sheet-b <sheet B export> --sheet-b-draw <draw_j4.json> \\
        --amendment <amendment.md> --clarifications <DECISIONS.md> \\
        --expect-sha256 base=<sha256 of the base SHA256SUMS> --expect-sha256 sheet_b=<...> \\
        --expect-sha256 sheet_b_draw=<...> --expect-sha256 amendment=<...> \\
        --expect-sha256 clarifications=<...> --counts-only
    ... the same with --out <dir> --merge-radius R --l1-positive-radius R to build (both required),
    and that plus --check to rebuild and compare.
"""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import harvest_labels as hl  # noqa: E402  (puts the repo root on the path too)
import harvest_review_sheet as hrs  # noqa: E402
import review_sheet  # noqa: E402

# --- the rule's constants (their own block; nothing is added to the builder's CONSTANTS) --------

SOURCE_WHY = 'crosswalk_no_inventory'
PROMOTE_WHY = 'opus_no_inventory'
CAND_KINDS = ('det', 'vis')
#: sheet B verdicts that keep a card ignore, and the outcome each gives (the builder's sheet A names)
REJECT_WHYS = {'not_crosswalk': 'jon_not_crosswalk', 'cant_tell': 'jon_cant_tell'}
#: the pre-registered window on promoted CARDS (not merged positives); outside it the build stops
COUNT_WINDOW = (900, 1208)
#: the proposed duplicate rule's radii (pending). A build must pass --merge-radius and --l1-positive-radius
#: explicitly; only --counts-only reads a missing one as 0
PROPOSED_MERGE_RADIUS = hl.R_OPUS
PROPOSED_L1_POSITIVE_RADIUS = hl.R_OPUS
DUPLICATE_RULE = 'provisional'          # becomes the decided rule's name once it is hashed
OUTCOMES = ('promoted', 'jon_not_crosswalk', 'jon_cant_tell', 'paint_no_piece', 'promotion_near_negative',
            'promotion_near_l1_positive')
PROMOTE_CONSTANTS = {k: globals()[k] for k in (
    'SOURCE_WHY', 'PROMOTE_WHY', 'CAND_KINDS', 'REJECT_WHYS', 'COUNT_WINDOW', 'PROPOSED_MERGE_RADIUS',
    'PROPOSED_L1_POSITIVE_RADIUS', 'OUTCOMES')}

REQUIRED_PINS = ('base', 'sheet_b', 'sheet_b_draw', 'amendment', 'clarifications')
OPTIONAL_PINS = ('cards', 'records', 'vistas')
ROOT_INPUTS = ('cards', 'records', 'sealed_ids', 'vistas_dir', 'store_dir')
CODE_FILES = ('scripts/harvest_promote.py', 'scripts/harvest_review_sheet.py') + hl.CODE_FILES


# --- geometry beyond the builder's ----------------------------------------------------------------


def trainer_disc_wrapped(x, y, shape=(hl.GRID_H, hl.GRID_W), radius=hl.NEG_DISC_PX):
    """hl.trainer_disc (rounded, clamped centre; 30 px) with x wrapped across the 0/360 seam.

    It contains the unwrapped disc, so `disc_touches` is the test "with and without the seam wrap":
        >>> bool(trainer_disc_wrapped(0.002, 0.6)[307, 1023]), bool(hl.trainer_disc(0.002, 0.6)[307, 1023])
        (True, False)
    """
    h, w = shape
    cx = max(0, min(int(round(x * w)), w - 1))
    cy = max(0, min(int(round(y * h)), h - 1))
    yy, xx = np.ogrid[:h, :w]
    dx = np.abs(xx - cx)
    dx = np.minimum(dx, w - dx)
    return (yy - cy) ** 2 + dx ** 2 <= radius * radius


def disc_touches(x, y, mask):
    return bool((hl.trainer_disc(x, y, mask.shape) & mask).any() or (trainer_disc_wrapped(x, y, mask.shape) & mask).any())


def near_negative(x, y, piece, negatives):
    """Step 3: the piece point within R_OPUS (+ the builder's margin, seam-wrapped) of an L1 negative,
    or an L1 negative's trainer disc on the piece."""
    return any(hl.dist_w(x, y, nx, ny) <= hl.R_OPUS + hl.DEMOTE_EPS or disc_touches(nx, ny, piece)
               for nx, ny, _ in negatives)


def localise(lab, comp, share, x, y, diag):
    """The builder's piece rule for one seed's share (harvest_labels.build_pano): the 9 m cap with the
    emptied-cap and 1-15 cell sliver fallbacks, the band clip, at least 16 in-band cells. Returns
    (piece or None, no-piece reason or None)."""
    capped, fallback = hl.cap_piece(share, x, y)
    piece = hl.clip_band(capped)
    n_piece, n_share = int(piece.sum()), int(hl.clip_band(share).sum())
    if 1 <= n_piece < hl.MIN_PIECE_PX <= n_share:
        piece, n_piece = hl.clip_band(share), n_share
        diag['cap_sliver_fallback_pieces'] += 1
    if n_piece >= hl.MIN_PIECE_PX:
        if fallback:
            diag['cap_fallback_pieces'] += 1
        return piece, None
    if int(hl.clip_band(lab == comp).sum()) < hl.MIN_PIECE_PX:
        return None, 'component_lt16'
    if n_share < hl.MIN_PIECE_PX:
        return None, 'share_lt16'
    return None, 'cap_out_of_band'


# --- steps 1 to 3, one pano -------------------------------------------------------------------------


def plan_pano(w, rejected):
    """Steps 1-3 for one pano. `w` holds the pano's grid, its L1 projections [(x, y, feature)], its
    candidates (cards meeting (a)-(c), rejected ones included: dicts card_id, kind, x, y), its L1
    negatives [(x, y, card_id)] and its L1 positive points [(x, y)]. `rejected` maps card_id to the
    outcome of a sheet B rejection. Input order never matters: every list is sorted here.

    Returns {'pid', 'res': {card_id: {'outcome', 'comp', 'piece', 'x', 'y', 'no_piece_why'}},
    'negatives', 'l1_points', 'diag'}. 'promoted' here is before step 4 (duplicates)."""
    pm = hl.paint_mask(w['grid'])
    lab, _ = hl.label_components(pm)
    projs = sorted(w['projections'], key=lambda p: (p[0], p[1], str(p[2])))
    cands = sorted(w['cands'], key=lambda c: c['card_id'])
    negs = sorted(w['negatives'], key=lambda n: n[2])
    near_p = [hl.near_components(lab, x, y) for x, y, _ in projs]
    near_c = {c['card_id']: hl.near_components(lab, c['x'], c['y']) for c in cands}
    res, chosen, diag = {}, {}, Counter()
    for c in cands:
        cid = c['card_id']
        if not near_c[cid]:
            raise ValueError(f"{w['pid']}: {cid} has flag 1 but no paint component in its disc")
        if cid in rejected:
            res[cid] = {'outcome': rejected[cid]}
        else:
            chosen[cid] = hl.choose_largest(lab, near_c[cid], c['x'], c['y'])
    for comp in sorted(set(chosen.values())):
        # Seeds: every L1 projection and every candidate (rejected ones included) whose 0.02 disc touches
        # the component; projections first, in the builder's order, then cards by id. Shares of seeds
        # that are not promoted are discarded.
        seed_pts = [(x, y) for (x, y, _), nr in zip(projs, near_p) if comp in nr]
        seed_ids = [None] * len(seed_pts)
        cseeds = [c for c in cands if comp in near_c[c['card_id']]]
        seed_pts += [(c['x'], c['y']) for c in cseeds]
        seed_ids += [c['card_id'] for c in cseeds]
        if len(cseeds) >= 2:
            diag['components_split_among_2plus_candidate_seeds'] += 1
        with_rejected = any(c['card_id'] in rejected for c in cseeds)
        shares = hl.split_component(lab == comp, seed_pts)
        for c in cseeds:
            cid = c['card_id']
            if chosen.get(cid) != comp:
                continue
            if with_rejected:
                diag['candidates_sharing_component_with_rejected_seed'] += 1
            piece, why = localise(lab, comp, shares[seed_ids.index(cid)], c['x'], c['y'], diag)
            if piece is None:
                res[cid] = {'outcome': 'paint_no_piece', 'comp': comp, 'no_piece_why': why}
                continue
            x, y = hl.piece_point(piece)
            res[cid] = {'outcome': 'promotion_near_negative' if near_negative(x, y, piece, negs) else 'promoted',
                        'comp': comp, 'piece': piece, 'x': x, 'y': y}
    l1 = sorted(w['l1_points'])
    surv = [cid for cid in sorted(res) if res[cid]['outcome'] == 'promoted']
    for i, a in enumerate(surv):
        ra = res[a]
        if any(hl.dist_w(ra['x'], ra['y'], lx, ly) <= hl.R_OPUS for lx, ly in l1):
            diag['promoted_points_within_r_opus_of_l1_positive'] += 1
        for b in surv[i + 1:]:
            rb = res[b]
            if hl.dist_w(ra['x'], ra['y'], rb['x'], rb['y']) <= hl.R_OPUS:
                diag['promoted_pairs_within_r_opus'] += 1
                if ra['comp'] == rb['comp']:
                    diag['promoted_pairs_within_r_opus_same_component'] += 1
    return {'pid': w['pid'], 'res': res, 'negatives': negs, 'l1_points': l1, 'diag': diag}


def plan_all(work, rejected):
    """plan_pano over every pano with a candidate, keyed and ordered by pano id."""
    return {p['pid']: p for p in sorted((plan_pano(w, rejected) for w in work), key=lambda p: p['pid'])}


def canonical(plans):
    """A comparable digest of plans: outcomes, piece hashes, rounded points and diagnostics."""
    out = {}
    for pid, p in plans.items():
        out[pid] = {'diag': dict(sorted(p['diag'].items())),
                    'res': {cid: [r['outcome'], r.get('comp'), r.get('no_piece_why'),
                                  hl.piece_hash(r['piece']) if 'piece' in r else None,
                                  hl.rounded([r.get('x'), r.get('y')])] for cid, r in sorted(p['res'].items())}}
    return json.dumps(out, sort_keys=True)


# --- step 4: duplicates (rule pending) --------------------------------------------------------------


def apply_duplicates(plan, merge_radius, l1_radius):
    """Step 4 on one planned pano. Returns (outcome by card_id, groups), groups ordered by their lowest
    card id: dicts lead, members, piece, x, y, near_negative and near_l1_positive (a merged point
    that moved within R_OPUS (+margin) of an L1 negative, or within l1_radius of an L1 positive point;
    the rule settles neither, so a build refuses on them and the counts report them)."""
    res = plan['res']
    outcome = {cid: r['outcome'] for cid, r in res.items()}
    surv = [cid for cid in sorted(res) if outcome[cid] == 'promoted']
    if l1_radius > 0:
        for cid in surv:
            if any(hl.dist_w(res[cid]['x'], res[cid]['y'], lx, ly) <= l1_radius for lx, ly in plan['l1_points']):
                outcome[cid] = 'promotion_near_l1_positive'
        surv = [cid for cid in surv if outcome[cid] == 'promoted']
    parent = {cid: cid for cid in surv}

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    if merge_radius > 0:
        for i, a in enumerate(surv):
            for b in surv[i + 1:]:
                ra, rb = res[a], res[b]
                if ra['comp'] == rb['comp'] and hl.dist_w(ra['x'], ra['y'], rb['x'], rb['y']) <= merge_radius:
                    pa, pb = find(a), find(b)
                    if pa != pb:
                        parent[max(pa, pb)] = min(pa, pb)
    members = defaultdict(list)
    for cid in surv:
        members[find(cid)].append(cid)
    groups = []
    for lead in sorted(members):
        ms = sorted(members[lead])
        piece = np.logical_or.reduce([res[m]['piece'] for m in ms])
        x, y = (res[lead]['x'], res[lead]['y']) if len(ms) == 1 else hl.piece_point(piece)
        nn = len(ms) > 1 and near_negative(x, y, piece, plan['negatives'])
        nl = len(ms) > 1 and l1_radius > 0 and any(hl.dist_w(x, y, lx, ly) <= l1_radius for lx, ly in plan['l1_points'])
        groups.append({'lead': lead, 'members': ms, 'piece': piece, 'x': x, 'y': y, 'near_negative': nn,
                       'near_l1_positive': nl})
    return outcome, groups


def scenario_counts(plans, merge_radius, l1_radius):
    c = Counter()
    for p in plans.values():
        outcome, groups = apply_duplicates(p, merge_radius, l1_radius)
        c['promoted_cards'] += sum(v == 'promoted' for v in outcome.values())
        c['promotion_near_l1_positive'] += sum(v == 'promotion_near_l1_positive' for v in outcome.values())
        c['promoted_positives'] += len(groups)
        c['merged_groups'] += sum(len(g['members']) > 1 for g in groups)
        c['merged_cards'] += sum(len(g['members']) for g in groups if len(g['members']) > 1)
        c['merged_points_near_negative'] += sum(g['near_negative'] for g in groups)
        c['merged_points_near_l1_positive'] += sum(g['near_l1_positive'] for g in groups)
        c['panos_touched'] += bool(groups)
    keys = ('promoted_cards', 'promoted_positives', 'merged_groups', 'merged_cards', 'promotion_near_l1_positive',
            'merged_points_near_negative', 'merged_points_near_l1_positive', 'panos_touched')
    return {'merge_radius': merge_radius, 'l1_positive_radius': l1_radius, **{k: c[k] for k in keys}}


# --- inputs ----------------------------------------------------------------------------------------


def _expect(value):
    return hl._expect(value)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--base-build', required=True, help='the finished harvest_labels build (L1)')
    ap.add_argument('--root', help='harvest root; --cards, --records, --sealed-ids, --vistas-dir and '
                                   '--store-dir default to its layout')
    for k in ROOT_INPUTS:
        ap.add_argument('--' + k.replace('_', '-'), help=f'default <root>/{hl.LAYOUT[k]}')
    ap.add_argument('--sheet-b', required=True, help='the sheet B export (harvest_j4_244)')
    ap.add_argument('--sheet-b-draw', required=True, help="sheet B's draw_j4.json")
    ap.add_argument('--amendment', required=True, help='the dated amendment text that defines the rule')
    ap.add_argument('--clarifications', required=True, help='the dated clarifications (DECISIONS.md)')
    ap.add_argument('--expect-sha256', action='append', type=_expect, metavar='NAME=HASH',
                    help=f'required for {", ".join(REQUIRED_PINS)}; optional for {", ".join(OPTIONAL_PINS)}')
    ap.add_argument('--merge-radius', type=float,
                    help=f'0 = off; proposed {PROPOSED_MERGE_RADIUS}. Required with --out (the rule is '
                         'pending, so a build never takes a default); --counts-only reads a missing one as 0')
    ap.add_argument('--l1-positive-radius', type=float,
                    help=f'0 = off; proposed {PROPOSED_L1_POSITIVE_RADIUS}. Required with --out, as --merge-radius')
    ap.add_argument('--count-window', type=int, nargs=2, default=list(COUNT_WINDOW), metavar=('MIN', 'MAX'),
                    help='promoted-card window outside which the build stops (default: the hashed 900 1208)')
    ap.add_argument('--trainer-py', help='RampNet stage_two/train.py to validate every exported JSON with')
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', help='output directory (never overwritten)')
    mode.add_argument('--counts-only', action='store_true', help='steps 1-4 and the counts; writes nothing')
    ap.add_argument('--check', action='store_true', help='with --out: rebuild and compare instead of writing')
    a = ap.parse_args(argv)
    if a.check and not a.out:
        ap.error('--check needs --out')
    if a.out is not None and not a.out.strip():
        ap.error('--out must name a directory')
    if a.out and (a.merge_radius is None or a.l1_positive_radius is None):
        ap.error('--out needs both --merge-radius and --l1-positive-radius given explicitly (the duplicate '
                 'rule is pending; 0 0 is the plain split, 0.05 0.05 the proposal)')
    a.merge_radius = 0.0 if a.merge_radius is None else a.merge_radius
    a.l1_positive_radius = 0.0 if a.l1_positive_radius is None else a.l1_positive_radius
    for r in (a.merge_radius, a.l1_positive_radius):
        if not math.isfinite(r) or r < 0:
            ap.error(f'radii must be finite and >= 0, not {r}')
    a.merge_radius += 0.0                 # -0.0 -> 0.0, so the manifest and --check see one value
    a.l1_positive_radius += 0.0
    return a


def _file_input(path):
    p = Path(path)
    return {'path': str(p), 'sha256': hl.sha256_file(p), 'bytes': p.stat().st_size}


def _read_sums(path):
    out = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        h, f = line.split('  ', 1)
        out[f] = h
    return out


def verify_base(base, pin):
    """The base build's SHA256SUMS hashes to the pin, and every file in the build is listed and matches
    it. Runs before anything else in the build is read."""
    sums_path = base / 'SHA256SUMS'
    if not sums_path.is_file():
        raise SystemExit(f'{base}: no SHA256SUMS')
    got = hl.sha256_file(sums_path)
    if got != pin:
        raise SystemExit(f'base SHA256SUMS hashes to {got}, expected {pin}')
    sums = _read_sums(sums_path)
    for f, h in sums.items():
        if not (base / f).is_file() or hl.sha256_file(base / f) != h:
            raise SystemExit(f'base build: {f} does not match its SHA256SUMS')
    present = {p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()} - {'SHA256SUMS'}
    if present != set(sums):
        raise SystemExit(f'base build: files not in SHA256SUMS: {sorted(present - set(sums))[:3]}')
    return sums


def load_context(a):
    """Verify and read every input, and build the per-pano work for plan_pano. No output is written."""
    base = Path(a.base_build)
    root = Path(a.root) if a.root else None
    paths = {}
    for k in ROOT_INPUTS:
        v = getattr(a, k)
        if v is None:
            if root is None:
                raise SystemExit(f'--{k.replace("_", "-")} or --root is required')
            v = root / hl.LAYOUT[k]
        paths[k] = Path(v)
    for p in [base, Path(a.sheet_b), Path(a.sheet_b_draw), Path(a.amendment), Path(a.clarifications),
              *paths.values()] + ([Path(a.out)] if a.out else []) + ([Path(a.trainer_py)] if a.trainer_py else []):
        hl.check_not_sealed_path(p)
    pins = dict(a.expect_sha256 or [])
    names = [k for k, _ in a.expect_sha256 or []]
    if len(names) != len(pins):
        raise SystemExit(f'--expect-sha256 names {sorted({k for k in names if names.count(k) > 1})} more than once')
    unknown = sorted(set(pins) - set(REQUIRED_PINS) - set(OPTIONAL_PINS))
    if unknown:
        raise SystemExit(f'--expect-sha256 names {unknown}; known: {list(REQUIRED_PINS + OPTIONAL_PINS)}')
    missing = [k for k in REQUIRED_PINS if k not in pins]
    if missing:
        raise SystemExit(f'--expect-sha256 is required for {missing}')

    sums = verify_base(base, pins['base'])
    man = json.loads((base / 'MANIFEST.json').read_text(encoding='utf-8'))
    if man.get('label_set') not in (None, 'L1'):
        raise SystemExit(f"base build is label set {man.get('label_set')!r}, not an L1 build")
    builder_now = hl.sha256_file(hl.REPO / 'scripts/harvest_labels.py')
    if man['builder']['sha256'] != builder_now:
        raise SystemExit(f"scripts/harvest_labels.py is {builder_now}, but the base build was made by "
                         f"{man['builder']['sha256']}: run this from the builder's commit")
    code_now = hl._code_hashes()
    changed = sorted(f for f in set(code_now) | set(man['builder']['code_sha256'])
                     if code_now.get(f) != man['builder']['code_sha256'].get(f))
    if changed:
        raise SystemExit(f"{changed} differ from the files that made the base build (builder.code_sha256): "
                         "run this from the builder's commit")
    if json.loads(json.dumps(hl.CONSTANTS)) != man['constants']:
        raise SystemExit("the builder's constants differ from the base build's")
    if man.get('limit') is not None:
        raise SystemExit('the base build is a --limit smoke build')

    inputs = {k: _file_input(p) for k, p in (('sheet_b', a.sheet_b), ('sheet_b_draw', a.sheet_b_draw),
                                              ('amendment', a.amendment), ('clarifications', a.clarifications),
                                              ('cards', paths['cards']), ('records', paths['records']),
                                              ('sealed_ids', paths['sealed_ids']))}
    for k in ('cards', 'records', 'sealed_ids'):
        if inputs[k]['sha256'] != man['inputs'][k]['sha256']:
            raise SystemExit(f"input {k} hashes to {inputs[k]['sha256']}, the base build read "
                             f"{man['inputs'][k]['sha256']}")
    inputs['vistas'] = {'sha256': sums['VISTAS_SHA256SUMS'], 'path': str(paths['vistas_dir'])}
    for k, v in pins.items():
        if k != 'base' and inputs[k]['sha256'] != v:
            raise SystemExit(f"input {k} hashes to {inputs[k]['sha256']}, expected {v}")

    # the base build's labels and the cards
    lines = (base / 'labels.jsonl').read_text(encoding='utf-8').splitlines()
    recs = [(json.loads(t)['pano_id'], t, json.loads(t)) for t in lines]
    if [r[0] for r in recs] != sorted({r[0] for r in recs}):
        raise SystemExit('base labels.jsonl is not sorted by unique pano id')
    with open(paths['cards'], newline='', encoding='utf-8') as f:
        cards = {c['card_id']: c for c in csv.DictReader(f)}
    sealed = set(paths['sealed_ids'].read_text(encoding='utf-8').split())
    records = {}
    for r in hl.read_jsonl(paths['records']):
        if r.get('split') != 'train':
            raise SystemExit(f"record {r['pano_id']} has split {r.get('split')!r}, not train")
        records[r['pano_id']] = r
    if sorted(records) != [r[0] for r in recs]:
        raise SystemExit('records.jsonl and the base labels.jsonl list different panos')
    if set(records) & sealed:
        raise SystemExit('training records are in the sealed id list')

    def raw(cid):
        c = cards[cid]
        return float(c['x']), float(c['y'])

    pool, base_counts = [], Counter()
    work, vistas_sums = [], dict(reversed(s.split('  ', 1)) for s in
                                 (base / 'VISTAS_SHA256SUMS').read_text(encoding='utf-8').splitlines())
    for pid, _, rec in recs:
        cands = []
        for e in rec['ignores']:
            if e.get('why') != SOURCE_WHY:
                continue
            cid = e['card_id']
            pool.append(cid)
            c = cards.get(cid)
            if c is None or c['pano_id'] != pid or c['kind'] != e['kind'] or e['kind'] not in CAND_KINDS:
                raise SystemExit(f'{cid}: base entry does not match cards.csv')
            x, y = raw(cid)
            if round(x, hl.FLOAT_DP) != e['x'] or round(y, hl.FLOAT_DP) != e['y']:
                raise SystemExit(f'{cid}: base point differs from cards.csv')
            if not int(c['vistas_xw_002']):
                base_counts[f"not_promotable|flag0|{e['kind']}"] += 1
            elif e.get('on_positive_component'):
                base_counts[f"not_promotable|on_positive_component|{e['kind']}"] += 1
            else:
                cands.append({'card_id': cid, 'kind': e['kind'], 'x': x, 'y': y})
        if not cands:
            continue
        vp = paths['vistas_dir'] / f'{pid}.png'
        if hl.sha256_file(vp) != vistas_sums.get(f'{pid}.png'):
            raise SystemExit(f'pano {pid}: Vistas grid differs from the base VISTAS_SHA256SUMS')
        g = np.array(Image.open(vp))
        for c in cands:
            if hl.paint_near(g, c['x'], c['y']) != 1:
                raise SystemExit(f"{c['card_id']}: frozen vistas_xw_002 = 1 does not reproduce on the grid")
        projs = []
        for e in rec['positives'] + rec['ignores']:
            if e.get('kind') == 'inv':
                projs.append((*raw(e['card_id']), str(cards[e['card_id']]['feature'])))
            elif e.get('why') == 'uncarded_projection':
                projs.append((e['x'], e['y'], str(e['feature'])))
        negs = [(*raw(e['card_id']), e['card_id']) for e in rec['negatives']]
        l1 = []
        if rec['positives']:
            png = np.array(Image.open(base / 'pieces' / f'{pid}.png'))
            for e in rec['positives']:
                pt = hl.piece_point(png == e['piece'])
                if hl.rounded(list(pt)) != [e['x'], e['y']]:
                    raise SystemExit(f"pano {pid}: L1 piece {e['piece']} does not give its recorded point")
                l1.append(pt)
        work.append({'pid': pid, 'area': rec['area'], 'grid': g, 'projections': projs, 'cands': cands,
                     'negatives': negs, 'l1_points': l1})
        for c in cands:
            base_counts[f"candidates|{c['kind']}"] += 1

    # sheet B, bound to this base build
    ex = json.loads(Path(a.sheet_b).read_text(encoding='utf-8'))
    draw = json.loads(Path(a.sheet_b_draw).read_text(encoding='utf-8'))
    if ex.get('sheet') != hrs.SHEET_B or draw.get('sheet') != hrs.SHEET_B:
        raise SystemExit(f'sheet B export and draw must both be {hrs.SHEET_B}')
    verdicts = ex.get('verdicts')
    if not isinstance(verdicts, dict):
        raise SystemExit(f'{a.sheet_b}: no verdicts object')
    pool_set = set(pool)
    outside = sorted(set(verdicts) - pool_set)
    if outside:
        raise SystemExit(f'sheet B: {len(outside)} ids are not a {SOURCE_WHY} card of the base build, e.g. {outside[0]}')
    for cid, v in verdicts.items():
        if v not in hl.RATING_VERDICTS:
            raise SystemExit(f'sheet B: verdict {v!r} for {cid} is not one of {hl.RATING_VERDICTS} '
                             '(an unrated card is refused: the rule needs every drawn card rated)')
    if ex.get('items_sha256_16') != review_sheet.items_sha(verdicts):
        raise SystemExit("sheet B: items_sha256_16 does not match the export's own ids")
    if draw.get('pool_items_sha256_16') != review_sheet.items_sha(pool):
        raise SystemExit(f'sheet B draw: pool hash differs from the base build\'s {SOURCE_WHY} ids')
    n = draw.get('n')
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= len(pool_set):
        raise SystemExit(f'sheet B draw: n = {n!r} is not a draw size for a pool of {len(pool_set)}')
    if draw.get('seed') != hrs.J4_SEED or draw.get('ids') != hrs.draw_j4(pool, n=n, seed=draw['seed']):
        raise SystemExit('sheet B draw: its ids are not the seeded draw from this pool')
    if review_sheet.items_sha(draw['ids']) != ex['items_sha256_16']:
        raise SystemExit('sheet B: the export rates other cards than the draw')
    rejected = {cid: REJECT_WHYS[v] for cid, v in verdicts.items() if v in REJECT_WHYS}
    sheet = {'sheet': ex['sheet'], 'items_sha256_16': ex['items_sha256_16'],
             'pool_items_sha256_16': draw['pool_items_sha256_16'], 'pool_size': len(pool_set), 'n': draw['n'],
             'seed': draw['seed'], 'verdicts': dict(sorted(Counter(str(v) for v in verdicts.values()).items()))}
    return types.SimpleNamespace(a=a, base=base, paths=paths, sums=sums, manifest=man, inputs=inputs, recs=recs,
                                 cards=cards, records=records, work=work, rejected=rejected, sheet=sheet,
                                 base_counts=base_counts, vistas_read=len(work))


# --- counts ----------------------------------------------------------------------------------------


def promotion_counts(ctx, plans, merge_radius, l1_radius, window):
    """counts.promotion under the applied reading, plus both readings of the pending duplicate rule."""
    c = Counter(ctx.base_counts)
    by_area, by_rig, diag = Counter(), Counter(), Counter()
    area = {w['pid']: w['area'] for w in ctx.work}
    kind = {cand['card_id']: cand['kind'] for w in ctx.work for cand in w['cands']}
    for pid, p in plans.items():
        diag.update(p['diag'])
        outcome, groups = apply_duplicates(p, merge_radius, l1_radius)
        for cid, o in outcome.items():
            c[f'{o}|{kind[cid]}'] += 1
            if o == 'paint_no_piece':
                c[f"paint_no_piece_{p['res'][cid]['no_piece_why']}"] += 1
            if o == 'promoted':
                by_area[area[pid]] += 1
                by_rig[hl._rig_make_model(ctx.cards[cid]['rig'])] += 1
        c['promoted_positives'] += len(groups)
        c['merged_groups'] += sum(len(g['members']) > 1 for g in groups)
        c['merged_points_near_negative'] += sum(g['near_negative'] for g in groups)
        c['merged_points_near_l1_positive'] += sum(g['near_l1_positive'] for g in groups)
        c['panos_touched'] += bool(groups)
    promoted = sum(v for k, v in c.items() if k.startswith('promoted|'))
    for k in CAND_KINDS:
        c[f'eligible|{k}'] = c[f'candidates|{k}'] - sum(c[f'{w}|{k}'] for w in REJECT_WHYS.values())
    lo, hi = window
    return {'outcomes': dict(sorted(c.items())), 'promoted_cards': promoted,
            'promoted_positives': c['promoted_positives'], 'merged_groups': c['merged_groups'],
            'promoted_cards_by_area': dict(sorted(by_area.items())),
            'promoted_cards_by_rig': dict(sorted(by_rig.items())),
            'diagnostics': {k: diag[k] for k in ('promoted_pairs_within_r_opus',
                                                 'promoted_pairs_within_r_opus_same_component',
                                                 'promoted_points_within_r_opus_of_l1_positive',
                                                 'components_split_among_2plus_candidate_seeds',
                                                 'candidates_sharing_component_with_rejected_seed',
                                                 'cap_fallback_pieces', 'cap_sliver_fallback_pieces')},
            'scenarios': {'plain': scenario_counts(plans, 0.0, 0.0),
                          'proposed': scenario_counts(plans, PROPOSED_MERGE_RADIUS, PROPOSED_L1_POSITIVE_RADIUS)},
            'applied': {'merge_radius': merge_radius, 'l1_positive_radius': l1_radius,
                        'duplicate_rule': DUPLICATE_RULE},
            'window': [lo, hi], 'window_ok': lo <= promoted <= hi}


# --- assembly and assertions ------------------------------------------------------------------------


def _strip(e):
    return {k: v for k, v in e.items() if k != 'on_promoted_component'}


def check_pano_identity(base_rec, new_rec, base_png, new_png, promoted):
    """L2 contains L1 on this pano: L1 positives are the first k entries, field for field, with the same
    piece masks; negatives identical; every other base entry unchanged apart from the added
    on_promoted_component; only promoted cards left the ignores; supervision only none -> sparse."""
    pid = base_rec['pano_id']
    k = len(base_rec['positives'])
    if new_rec['positives'][:k] != base_rec['positives']:
        raise SystemExit(f'pano {pid}: an L1 positive changed or moved')
    extra = new_rec['positives'][k:]
    ids = [m for e in extra for m in e.get('merged_card_ids', [e['card_id']])]
    if any(e['why'] != PROMOTE_WHY for e in extra) or set(ids) != set(promoted) or len(ids) != len(set(ids)):
        raise SystemExit(f'pano {pid}: the positives after the L1 ones are not exactly the promoted cards')
    for n in range(1, k + 1):
        if not ((base_png == n) == (new_png == n)).all():
            raise SystemExit(f'pano {pid}: the mask of L1 piece {n} changed')
    if new_rec['negatives'] != base_rec['negatives']:
        raise SystemExit(f'pano {pid}: negatives changed')
    want = [e for e in base_rec['ignores'] if e.get('card_id') not in promoted]
    got = [_strip(e) for e in new_rec['ignores']]
    if got != want:
        diff = sorted({str(e.get('card_id', e.get('why'))) for e in got if e not in want} |
                      {str(e.get('card_id', e.get('why'))) for e in want if e not in got})
        raise SystemExit(f'pano {pid}: ignores differ from the base beyond on_promoted_component: {diff or "order"}')
    for f in set(base_rec) | set(new_rec):
        if f not in ('positives', 'negatives', 'ignores', 'supervision') and base_rec.get(f) != new_rec.get(f):
            raise SystemExit(f'pano {pid}: field {f} changed')
    if new_rec['supervision'] != base_rec['supervision'] and not (
            base_rec['supervision'] == 'none' and new_rec['supervision'] == 'sparse' and promoted):
        raise SystemExit(f"pano {pid}: supervision {base_rec['supervision']} -> {new_rec['supervision']}")


def assemble(ctx, w, base_rec, groups):
    """The L2 record and pieces image of a touched pano (raw floats; the caller rounds on write)."""
    pid = base_rec['pano_id']
    if base_rec['supervision'] not in ('sparse', 'none'):
        raise SystemExit(f"pano {pid}: a promoted card on a {base_rec['supervision']} pano")
    pm = hl.paint_mask(w['grid'])
    lab, _ = hl.label_components(pm)
    k = len(base_rec['positives'])
    ign_by = {e['card_id']: e for e in base_rec['ignores'] if 'card_id' in e}
    if base_rec['positives'] or base_rec['negatives']:
        img = np.array(Image.open(ctx.base / 'pieces' / f'{pid}.png'))
    else:
        img = np.where(pm, 255, 0).astype(np.uint8)
    base_png = img.copy()
    if k + len(groups) > 254:
        raise SystemExit(f'pano {pid}: {k + len(groups)} positives do not fit a uint8 piece map')
    new_pos, promoted, union = [], set(), np.zeros(pm.shape, bool)
    for n, g in enumerate(groups, start=k + 1):
        e0 = ign_by[g['lead']]
        e = {kk: vv for kk, vv in e0.items() if kk != 'on_positive_component'}
        e.update(why=PROMOTE_WHY, x_card=e0['x'], y_card=e0['y'], x=g['x'], y=g['y'], piece=n,
                 piece_px=int(g['piece'].sum()))
        if len(g['members']) > 1:
            e['merged_card_ids'] = g['members']
        new_pos.append(e)
        promoted.update(g['members'])
        if (img[g['piece']] != 255).any():
            raise SystemExit(f"pano {pid}: promoted piece of {g['lead']} overlaps an L1 piece")
        img[g['piece']] = n
        union |= g['piece']
    comps = set(int(v) for v in np.unique(lab[union]) if v)
    ignores = []
    for e in base_rec['ignores']:
        if e.get('card_id') in promoted:
            continue
        e = dict(e)
        if e.get('kind') in CAND_KINDS:
            c = ctx.cards[e['card_id']]
            e['on_promoted_component'] = bool(comps & set(hl.near_components(lab, float(c['x']), float(c['y']))))
        ignores.append(e)
    rec = dict(base_rec, supervision='sparse', positives=base_rec['positives'] + new_pos, ignores=ignores)
    return rec, img, base_png, promoted


def next_stage_lines(lines, promoted):
    """The base next_stage_candidates.csv lines (header first) without the promoted cards' rows."""
    return [lines[0]] + [line for line in lines[1:] if next(csv.reader([line]))[0] not in promoted]


def rule1_demotes(ctx, rec, img):
    """The builder's negative_near_positive rule over the L2 positives: the card ids it would demote."""
    n = len(rec['positives'])
    pos_mask = (img >= 1) & (img <= n)
    pts = [hl.piece_point(img == k) for k in range(1, n + 1)]      # raw points, as the builder compares
    out = []
    for e in rec['negatives']:
        c = ctx.cards[e['card_id']]
        x, y = float(c['x']), float(c['y'])
        if any(hl.dist_w(x, y, px, py) <= hl.R_OPUS + hl.DEMOTE_EPS for px, py in pts) or \
                (hl.trainer_disc(x, y) & pos_mask).any():
            out.append(e['card_id'])
    return out


def _repo_state():
    try:
        commit = subprocess.run(['git', '-C', str(hl.REPO), 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(hl.REPO), 'status', '--porcelain', '--', *CODE_FILES],
                               capture_output=True, text=True, check=True).stdout.strip()
        return {'commit': commit, 'code_modified': bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'code_modified': None}


def build(ctx, plans, promo, out):
    """Write L2 into `out` (which must not exist), asserting L1 nesting throughout. Returns the manifest."""
    a = ctx.a
    work = {w['pid']: w for w in ctx.work}
    touched = {}
    for pid, p in plans.items():
        _, groups = apply_duplicates(p, a.merge_radius, a.l1_positive_radius)
        for flag, what in (('near_negative', 'an L1 negative'), ('near_l1_positive', 'an L1 positive')):
            bad = [g['lead'] for g in groups if g[flag]]
            if bad:
                raise SystemExit(f'pano {pid}: a merged positive point lies near {what} ({bad[0]}); '
                                 'the rule does not settle this case')
        if groups:
            touched[pid] = groups
    if out.is_dir():
        if any(out.iterdir()):
            raise SystemExit(f'{out} is not empty')
    else:
        out.mkdir(parents=True)
    for d in ('pieces', 'rampnet', 'held'):
        (out / d).mkdir()
    base_items = {}
    for line in (ctx.base / 'items_mlyh.jsonl').read_text(encoding='utf-8').splitlines():
        base_items[json.loads(line)['key']] = line
    counts = defaultdict(Counter)
    all_promoted, items_lines = set(), []
    with open(out / 'labels.jsonl', 'w', encoding='utf-8', newline='\n') as lf:
        for pid, text, base_rec in ctx.recs:
            if pid not in touched:
                lf.write(text + '\n')
                rec = base_rec
                for d, ext in (('pieces', 'png'), ('rampnet', 'json')):
                    f = f'{d}/{pid}.{ext}'
                    if f in ctx.sums:
                        shutil.copyfile(ctx.base / f, out / f)
                if rec['supervision'] != 'none':
                    items_lines.append(base_items['mlyh:' + pid])
            else:
                rec, img, base_png, promoted = assemble(ctx, work[pid], base_rec, touched[pid])
                all_promoted |= promoted
                Image.fromarray(img).save(out / 'pieces' / f'{pid}.png')
                new_png = np.array(Image.open(out / 'pieces' / f'{pid}.png'))
                rec_r = hl.rounded(rec)
                check_pano_identity(base_rec, rec_r, base_png, new_png, promoted)
                demoted = rule1_demotes(ctx, rec, new_png)
                if demoted:
                    raise SystemExit(f'pano {pid}: the builder\'s negative_near_positive rule would demote {demoted}')
                lf.write(json.dumps(rec_r, sort_keys=True) + '\n')
                export = dict(rec, ignores=[e for e in rec['ignores'] if not e.get('on_promoted_component')])
                try:
                    js = hl.rampnet_json(export, ctx.records[pid]['pano'], rec['area'])
                except ValueError as e:
                    raise SystemExit(f'pano {pid}: {e}') from e
                (out / 'rampnet' / f'{pid}.json').write_text(json.dumps(js, sort_keys=True) + '\n', encoding='utf-8')
                store = str(ctx.paths['store_dir'] / pid[:2] / f'{pid}.jpg')
                row = hl.items_row(rec, rec['area'], store)
                row['n_merged'] = [len(e.get('merged_card_ids', [1])) for e in rec_r['positives']]
                if 'mlyh:' + pid in base_items and json.loads(base_items['mlyh:' + pid])['path'] != store:
                    raise SystemExit(f'pano {pid}: store path {store} differs from the base items row')
                items_lines.append(json.dumps(row, sort_keys=True))
                rec = rec_r
            counts['supervision'][rec['supervision']] += 1
            for f in ('positives', 'negatives', 'ignores'):
                for e in rec[f]:
                    counts['outcomes'][f"{e['kind']}|{f[:-1] if f != 'ignores' else 'ignore'}|{e['why']}"] += 1
            if rec['positives']:
                counts['totals']['panos_with_positive'] += 1
            counts['totals']['positives'] += len(rec['positives'])
            counts['totals']['negatives'] += len(rec['negatives'])
    (out / 'items_mlyh.jsonl').write_text(''.join(x + '\n' for x in items_lines), encoding='utf-8')
    for f in ctx.sums:
        if f.startswith('held/'):
            shutil.copyfile(ctx.base / f, out / f)
    shutil.copyfile(ctx.base / 'VISTAS_SHA256SUMS', out / 'VISTAS_SHA256SUMS')
    shutil.copyfile(ctx.base / 'MANIFEST.json', out / 'BASE_MANIFEST.json')
    shutil.copyfile(ctx.base / 'SHA256SUMS', out / 'BASE_SHA256SUMS')
    ns = (ctx.base / 'next_stage_candidates.csv').read_text(encoding='utf-8').splitlines()
    kept = next_stage_lines(ns, all_promoted)
    (out / 'next_stage_candidates.csv').write_text(''.join(x + '\n' for x in kept), encoding='utf-8')

    # outcomes per candidate
    cols = ['card_id', 'pano_id', 'kind', 'outcome', 'merged_into', 'piece_px', 'x', 'y', 'no_piece_why', 'area', 'rig']
    rows = []
    for pid, p in plans.items():
        outcome, groups = apply_duplicates(p, a.merge_radius, a.l1_positive_radius)
        into = {m: g['lead'] for g in groups for m in g['members'] if len(g['members']) > 1}
        for cid, r in p['res'].items():
            c = ctx.cards[cid]
            rows.append({'card_id': cid, 'pano_id': pid, 'kind': c['kind'], 'outcome': outcome[cid],
                         'merged_into': into.get(cid, ''), 'piece_px': int(r['piece'].sum()) if 'piece' in r else '',
                         'x': round(r['x'], hl.FLOAT_DP) if 'x' in r else '',
                         'y': round(r['y'], hl.FLOAT_DP) if 'y' in r else '',
                         'no_piece_why': r.get('no_piece_why') or '', 'area': work[pid]['area'],
                         'rig': hl._rig_make_model(c['rig'])})
    with open(out / 'promotion_outcomes.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: r['card_id']))

    # global assertions
    if len(all_promoted) != promo['promoted_cards']:
        raise SystemExit('promoted card count differs between the plan and the build')
    base_rows = list(csv.DictReader(ns))
    new_rows = list(csv.DictReader((out / 'next_stage_candidates.csv').read_text(encoding='utf-8').splitlines()))
    if new_rows != [r for r in base_rows if r['card_id'] not in all_promoted] or \
            len(base_rows) - len(new_rows) != len(all_promoted):
        raise SystemExit('next_stage_candidates.csv is not the base minus exactly the promoted cards')
    held = {}
    for f in sorted(ctx.sums):
        if f.startswith('held/'):
            held[Path(f).stem] = hl.piece_hash(np.array(Image.open(out / f)) > 0)
    held_sha = review_sheet.items_sha(hl.sheet_a_id(c, h) for c, h in held.items())
    if held_sha != ctx.manifest['counts']['held_pieces_sha256_16']:
        raise SystemExit('held pieces changed: sheet A no longer binds')
    base_empty = {pid for pid, _, r in ctx.recs if r['supervision'] == 'empty'}
    l2_lines = (out / 'labels.jsonl').read_text(encoding='utf-8').splitlines()
    if {json.loads(t)['pano_id'] for t in l2_lines if json.loads(t)['supervision'] == 'empty'} != base_empty:
        raise SystemExit('the empty set changed')
    for (pid, text, _), t in zip(ctx.recs, l2_lines):
        if pid not in touched and t != text:
            raise SystemExit(f'pano {pid}: untouched labels line changed')
    for f, h in ctx.sums.items():
        stem = Path(f).stem
        if (f.startswith(('pieces/', 'rampnet/')) and stem not in touched) or f.startswith('held/') or \
                f == 'VISTAS_SHA256SUMS':
            if hl.sha256_file(out / f) != h:
                raise SystemExit(f'{f}: not byte-identical to the base build')

    gate = hl.trainer_gate(a.trainer_py, out / 'rampnet') if a.trainer_py else None
    if gate:
        ctx.inputs['trainer_py'] = _file_input(a.trainer_py)
    code = {f: hl.sha256_file(hl.REPO / f) for f in CODE_FILES}
    manifest = {
        'label_set': 'L2',
        'promoter': {'sha256': hl.sha256_file(Path(__file__)), 'code_sha256': code, **_repo_state()},
        'base': {'path': str(ctx.base), 'sha256sums_sha256': hl.sha256_file(ctx.base / 'SHA256SUMS'),
                 'manifest_sha256': ctx.sums['MANIFEST.json'], 'builder_sha256': ctx.manifest['builder']['sha256'],
                 'builder_code_sha256': ctx.manifest['builder']['code_sha256']},
        'constants': json.loads(json.dumps(hl.CONSTANTS)),
        'rule': {'constants': json.loads(json.dumps(PROMOTE_CONSTANTS)), 'merge_radius': a.merge_radius,
                 'l1_positive_radius': a.l1_positive_radius, 'duplicate_rule': DUPLICATE_RULE,
                 'count_window': list(a.count_window)},
        'inputs': dict(sorted(ctx.inputs.items())), 'sheet_b': ctx.sheet, 'versions': hl._versions(),
        'trainer_gate': gate,
        'counts': {**{k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
                   'held_pieces_sha256_16': held_sha, 'promotion': promo},
    }
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())
    (out / 'SHA256SUMS').write_text(''.join(f'{hl.sha256_file(out / f)}  {f}\n' for f in files), encoding='utf-8')
    return manifest


def run(a, out):
    """Load, plan, check the window, build into `out`."""
    ctx = load_context(a)
    plans = plan_all(ctx.work, ctx.rejected)
    promo = promotion_counts(ctx, plans, a.merge_radius, a.l1_positive_radius, a.count_window)
    if not promo['window_ok']:
        raise SystemExit(f"{promo['promoted_cards']} promoted cards, outside the window {promo['window']}: stop")
    return build(ctx, plans, promo, out)


def main(argv=None):
    a = parse_args(argv)
    if a.counts_only:
        ctx = load_context(a)
        plans = plan_all(ctx.work, ctx.rejected)
        promo = promotion_counts(ctx, plans, a.merge_radius, a.l1_positive_radius, a.count_window)
        print(json.dumps(promo, indent=1, sort_keys=True))
        return
    out = Path(a.out)
    hl.check_not_sealed_path(out)
    if a.check:
        if not (out / 'SHA256SUMS').exists():
            raise SystemExit(f'--check: {out} has no SHA256SUMS')
        tmp = Path(tempfile.mkdtemp(prefix='promote_check_', dir=out.resolve().parent))
        try:
            run(a, tmp / 'out')
            want, got = (out / 'SHA256SUMS').read_text(), (tmp / 'out' / 'SHA256SUMS').read_text()
            if want != got:
                diff = sorted(set(want.splitlines()) ^ set(got.splitlines()))
                raise SystemExit(f'--check: rebuild differs in {len(diff)} lines, e.g. {diff[:3]}')
            listed = set()
            for line in want.splitlines():
                h, f = line.split('  ', 1)
                listed.add(f)
                if not (out / f).is_file() or hl.sha256_file(out / f) != h:
                    raise SystemExit(f'--check: {f} no longer matches SHA256SUMS')
            present = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()} - {'SHA256SUMS'}
            if present != listed:
                raise SystemExit(f'--check: files not in SHA256SUMS: {sorted(present - listed)[:3]}')
        finally:
            shutil.rmtree(tmp)
        print(f'--check: {out} reproduces')
        return
    if out.exists() or out.is_symlink():
        raise SystemExit(f'{out} exists; pick a new --out (builds are never overwritten)')
    tmp = out.with_name(out.name + '.partial')
    if tmp.exists() or tmp.is_symlink():
        raise SystemExit(f'{tmp} exists (a failed or running build?); remove it by hand after checking')
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp.mkdir()                       # claimed now: the cleanup below only ever removes this run's own
    except FileExistsError:
        raise SystemExit(f'{tmp} appeared meanwhile (another build?); not touching it') from None
    try:
        manifest = run(a, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(out)
    print(json.dumps(manifest['counts']['supervision'], sort_keys=True))
    print(json.dumps({k: manifest['counts']['promotion'][k] for k in
                      ('promoted_cards', 'promoted_positives', 'merged_groups')}, sort_keys=True))


if __name__ == '__main__':
    main()
