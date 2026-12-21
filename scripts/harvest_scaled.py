#!/usr/bin/env python3
"""Label sets for the scaled Crosswalk harvest (issue 244), built with the pilot's own code.

`harvest_labels.py` (L1) and `harvest_promote.py` (L2) stay byte for byte what the pilot used. This
script only (1) rewrites the scaled cards into the inputs L1 expects, applying the rules approved for
the scaled build, and (2) runs L2's promotion without the pilot's sheet B, which the scaled set has none of.

    prepare  --shard i/n   -> <out>/{cards,panos}.csv, records/dets/opus_results.jsonl, vistas/, card_rules.csv
    promote  --base-build <L1 build of that shard> --inputs <prepare's out> --out <L2 build>  [--check]
    merge    --builds <dir> ... --out <rampnet dir>    one folder of pano JSONs, refusing collisions

Rules (every card's rule and original verdict is in card_rules.csv):
  * inventory + crosswalk paint, not sent to Opus: positive. Audited: the verdict stands ("not" is held).
  * inventory without paint: ignore.
  * a card whose two Opus answers disagree: ignore.
  * negatives need no crosswalk paint within R_OPUS (0.05), and then stop lines count; lane markings never do.
  * a "crosswalk" that Opus describes as green bike-lane paint: ignore.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import tempfile
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import harvest_labels as hl  # noqa: E402
import harvest_promote as hp  # noqa: E402

GREEN_BIKE = re.compile(r'\bgreen\b.*\b(bike|bicycle|cycl)|\b(bike|bicycle|cycl)\w*\b.*\bgreen\b', re.I)
IGNORE = ('unsure', 'other')                  # det / vis: the builder's 'unsure' ignore
HOLD = ('not_crosswalk', 'other')             # inv with paint: held for review, so an ignore
NOT_NEGATIVE = ('not_crosswalk', 'lane_marking')      # det / vis: the builder's 'lane_or_stop' ignore


def shard_of(pid, n):
    return int(hashlib.sha1(pid.encode()).hexdigest(), 16) % n


def card_rule(card, answer, paint05, flipped=False, excluded=False):
    """(verdict, reason_category, rule) handed to the L1 builder for one scaled card.

    `card`: kind and vistas_xw_002. `answer`: the Opus row, or None when it was never sent. `paint05`:
    crosswalk paint within R_OPUS. `excluded`: the card's audit stratum is left out.

    >>> card_rule({'kind': 'inv', 'vistas_xw_002': 1}, None, 1)
    ('crosswalk', 'none', 'inv_paint')
    >>> card_rule({'kind': 'det', 'vistas_xw_002': 0}, {'verdict': 'not_crosswalk', 'reason_category': 'stop_line'}, 0)
    ('not_crosswalk', 'other', 'stop_line_negative')
    """
    inv, paint = card['kind'] == 'inv', int(card['vistas_xw_002'])
    if inv and not paint:
        return (*IGNORE, 'inv_no_paint')
    if inv and excluded:
        return (*HOLD, 'stratum_excluded')
    if flipped:
        return (*(HOLD if inv else IGNORE), 'self_disagreed')
    if answer is None:
        if not inv:
            raise ValueError(f"{card.get('card_id')}: a {card['kind']} card with no Opus answer")
        return ('crosswalk', 'none', 'inv_paint')
    v, why = answer['verdict'], answer['reason_category']
    if inv:
        return (v, why, 'inv_paint_audited')
    if v == 'crosswalk' and GREEN_BIKE.search(answer.get('reason') or ''):
        return (*IGNORE, 'green_bike_paint')
    if v == 'not_crosswalk' and why != 'lane_marking':
        if paint05:
            return (*NOT_NEGATIVE, 'negative_paint_in_circle')
        if why == 'stop_line':
            return ('not_crosswalk', 'other', 'stop_line_negative')
    return (v, why, 'opus')


def read_answers(paths):
    out = {}
    for p in paths:
        for r in hl.read_jsonl(p):
            if r.get('verdict'):
                if r['id'] in out:
                    raise SystemExit(f"duplicate Opus answer for {r['id']}")
                out[r['id']] = r
    return out


def prepare(a):
    i, n = map(int, a.shard.split('/'))
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists')
    for p in (a.cards, a.panos, a.records, a.out, *a.answers):
        hl.check_not_sealed_path(Path(p))
    sealed = set(Path(a.sealed_ids).read_text().split())
    recs = [r for r in hl.read_jsonl(a.records) if shard_of(r['pano_id'], n) == i]
    ids = {r['pano_id'] for r in recs}
    if ids & sealed:
        raise SystemExit('a sealed pano in the training records')
    answers = read_answers(a.answers)
    flips = {line.split('\t')[0] for line in Path(a.flips).read_text().splitlines() if line.strip()}
    excluded = set(a.exclude_stratum or [])
    tmp = out.with_name(out.name + '.partial')
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / 'vistas').mkdir(parents=True)
    grids = {}
    for t in sorted(Path(a.gpu).glob('vistas_s*_p*.tar')):
        with tarfile.open(t) as tf:
            for m in tf:
                pid = Path(m.name).stem
                if m.name.endswith('.png') and pid in ids:
                    data = tf.extractfile(m).read()
                    (tmp / 'vistas' / f'{pid}.png').write_bytes(data)
                    grids[pid] = np.array(Image.open(io.BytesIO(data)))
    if set(grids) != ids:
        raise SystemExit(f'{len(ids - set(grids))} panos have no Vistas grid')
    dets = {}
    for f in sorted(Path(a.gpu).glob('dets_s4_shard*.jsonl')):
        for d in hl.read_jsonl(f):
            if d['pano_id'] in ids:
                dets[d['pano_id']] = d
    if set(dets) != ids:
        raise SystemExit('detections and records list different panos')

    def rows(path):
        with open(path, newline='', encoding='utf-8') as f:
            return [r for r in csv.DictReader(f) if r['pano_id'] in ids]

    def write_csv(path, rs):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rs)

    def write_jsonl(path, rs):
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.writelines(json.dumps(r, sort_keys=True) + '\n' for r in rs)

    cards = rows(a.cards)
    results, rules, counts = [], [], Counter()
    for c in cards:
        ans = answers.get(c['card_id'])
        stratum = f"{c['family']}|{c['region']}"
        p05 = hl.paint_near(grids[c['pano_id']], float(c['x']), float(c['y']), hl.R_OPUS)
        v, why, rule = card_rule(c, ans, p05, c['card_id'] in flips, stratum in excluded)
        results.append({'id': c['card_id'], 'type': 'succeeded', 'verdict': v, 'reason_category': why})
        rules.append({'card_id': c['card_id'], 'rule': rule, 'verdict': v, 'reason_category': why, 'paint_005': int(p05),
                      'opus_verdict': (ans or {}).get('verdict', ''), 'opus_reason': (ans or {}).get('reason_category', ''),
                      'stratum': stratum})
        counts[f"{c['kind']}|{rule}|{v}"] += 1
    write_csv(tmp / 'cards.csv', cards)
    write_csv(tmp / 'card_rules.csv', rules)
    write_csv(tmp / 'panos.csv', rows(a.panos))
    write_jsonl(tmp / 'records.jsonl', recs)
    write_jsonl(tmp / 'dets_s4.jsonl', [dets[p] for p in sorted(dets)])
    write_jsonl(tmp / 'opus_results.jsonl', results)
    src = {k: hl.sha256_file(getattr(a, k)) for k in ('cards', 'panos', 'records', 'flips', 'sealed_ids')}
    src.update({f'answers:{Path(p).name}': hl.sha256_file(p) for p in a.answers})
    (tmp / 'PREPARE.json').write_text(json.dumps({'shard': a.shard, 'sources': src, 'excluded_strata': sorted(excluded),
                                                  'script_sha256': hl.sha256_file(__file__),
                                                  'counts': dict(sorted(counts.items()))}, indent=1) + '\n')
    tmp.rename(out)
    print(json.dumps(dict(sorted(counts.items()))))


def promotion_context(a):
    """harvest_promote.load_context for an L1 build that has no sheet B: same checks and candidates, no
    card rejected by a person."""
    base, inp = Path(a.base_build), Path(a.inputs)
    sums = hp.verify_base(base, hl.sha256_file(base / 'SHA256SUMS'))
    man = json.loads((base / 'MANIFEST.json').read_text())
    if man['builder']['code_sha256'] != hl._code_hashes() or man.get('limit') is not None:
        raise SystemExit('the base build is a smoke build or was made by other code')
    paths = {'cards': inp / 'cards.csv', 'records': inp / 'records.jsonl', 'vistas_dir': inp / 'vistas',
             'store_dir': Path(a.store_dir)}
    inputs = {k: hp._file_input(paths[k]) for k in ('cards', 'records')}
    for k in inputs:
        if inputs[k]['sha256'] != man['inputs'][k]['sha256']:
            raise SystemExit(f'{k} is not the file the base build read')
    recs = [(r['pano_id'], t, r) for t in (base / 'labels.jsonl').read_text().splitlines() for r in [json.loads(t)]]
    with open(paths['cards'], newline='', encoding='utf-8') as f:
        cards = {c['card_id']: c for c in csv.DictReader(f)}
    vsum = dict(reversed(s.split('  ', 1)) for s in (base / 'VISTAS_SHA256SUMS').read_text().splitlines())

    def raw(cid):
        return float(cards[cid]['x']), float(cards[cid]['y'])

    work, counts = [], Counter()
    for pid, _, rec in recs:
        cands = []
        for e in rec['ignores']:
            if e.get('why') != hp.SOURCE_WHY:
                continue
            cid = e['card_id']
            if not int(cards[cid]['vistas_xw_002']):
                counts[f"not_promotable|flag0|{e['kind']}"] += 1
            elif e.get('on_positive_component'):
                counts[f"not_promotable|on_positive_component|{e['kind']}"] += 1
            else:
                x, y = raw(cid)
                cands.append({'card_id': cid, 'kind': e['kind'], 'x': x, 'y': y})
                counts[f"candidates|{e['kind']}"] += 1
        if not cands:
            continue
        vp = paths['vistas_dir'] / f'{pid}.png'
        if hl.sha256_file(vp) != vsum[f'{pid}.png']:
            raise SystemExit(f'pano {pid}: Vistas grid differs from the base build')
        projs = [(*raw(e['card_id']), str(cards[e['card_id']]['feature'])) for e in rec['positives'] + rec['ignores']
                 if e.get('kind') == 'inv']
        projs += [(e['x'], e['y'], str(e['feature'])) for e in rec['ignores'] if e.get('why') == 'uncarded_projection']
        l1 = []
        if rec['positives']:
            png = np.array(Image.open(base / 'pieces' / f'{pid}.png'))
            l1 = [hl.piece_point(png == e['piece']) for e in rec['positives']]
        work.append({'pid': pid, 'area': rec['area'], 'grid': np.array(Image.open(vp)), 'projections': projs,
                     'cands': cands, 'negatives': [(*raw(e['card_id']), e['card_id']) for e in rec['negatives']],
                     'l1_points': l1})
    return types.SimpleNamespace(a=a, base=base, paths=paths, sums=sums, manifest=man, inputs=inputs, recs=recs,
                                 cards=cards, records={r['pano_id']: r for r in hl.read_jsonl(paths['records'])},
                                 work=work, rejected={}, sheet=None, base_counts=counts, vistas_read=len(work))


def settle_merged(plans, a):
    """A merged point that lands near a negative or an L1 positive is undecided by the pilot's rule, which
    stops there. Here its cards stay ignore. Returns how many cards that kept out."""
    n = 0
    for p in plans.values():
        while True:
            _, groups = hp.apply_duplicates(p, a.merge_radius, a.l1_positive_radius)
            bad = [m for g in groups if g['near_negative'] or g['near_l1_positive'] for m in g['members']]
            if not bad:
                break
            for m in bad:
                p['res'][m]['outcome'] = 'promotion_near_negative'
            n += len(bad)
    return n


def promote(a):
    a.merge_radius, a.l1_positive_radius = hp.PROPOSED_MERGE_RADIUS, hp.PROPOSED_L1_POSITIVE_RADIUS
    a.count_window = [0, 10 ** 9]              # the pilot's window is about the pilot's cards
    out = Path(a.out)

    def run(dst):
        ctx = promotion_context(a)
        plans = hp.plan_all(ctx.work, {})
        kept_out = settle_merged(plans, a)
        promo = hp.promotion_counts(ctx, plans, a.merge_radius, a.l1_positive_radius, a.count_window)
        promo['merged_cards_left_undecided'] = kept_out
        return hp.build(ctx, plans, promo, dst)

    if a.check:
        tmp = Path(tempfile.mkdtemp(prefix='scaled_check_', dir=out.parent))
        try:
            run(tmp / 'out')
            if (tmp / 'out' / 'SHA256SUMS').read_text() != (out / 'SHA256SUMS').read_text():
                raise SystemExit('--check: the rebuild differs')
        finally:
            shutil.rmtree(tmp)
        hp.verify_base(out, hl.sha256_file(out / 'SHA256SUMS'))
        print(f'--check: {out} reproduces')
        return
    if out.exists():
        raise SystemExit(f'{out} exists')
    tmp = out.with_name(out.name + '.partial')
    shutil.rmtree(tmp, ignore_errors=True)
    man = run(tmp)
    tmp.rename(out)
    print(json.dumps({k: man['counts'][k] for k in ('supervision', 'totals')}))


def merge(a):
    out = Path(a.out)
    out.mkdir(parents=True)
    seen, tot = set(), defaultdict(Counter)
    for b in a.builds:
        c = json.loads((Path(b) / 'MANIFEST.json').read_text())['counts']
        for k in ('supervision', 'totals', 'outcomes'):
            tot[k].update(c[k])
        for p in sorted((Path(b) / 'rampnet').glob('*.json')):
            if p.name in seen:
                raise SystemExit(f'{p.name} is in two builds')
            seen.add(p.name)
            shutil.copyfile(p, out / p.name)
    print(json.dumps({'panos': len(seen), **{k: dict(sorted(v.items())) for k, v in tot.items()}}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    for k in ('cards', 'panos', 'records', 'gpu', 'flips', 'sealed-ids', 'out', 'shard'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--answers', nargs='+', required=True)
    p.add_argument('--exclude-stratum', action='append', help='family|region left out by the audit')
    p = sub.add_parser('promote')
    for k in ('base-build', 'inputs', 'store-dir', 'out'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--trainer-py')
    p.add_argument('--check', action='store_true')
    p = sub.add_parser('merge')
    p.add_argument('--builds', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    {'prepare': prepare, 'promote': promote, 'merge': merge}[a.cmd](a)


if __name__ == '__main__':
    main()
