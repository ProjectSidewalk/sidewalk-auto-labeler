"""Score a blind Crosswalk rating page against its sample and the gate verdicts frozen before rating.

The prospective check of the Crosswalk send gate (docs/crosswalk-send-gate.md): Jon rated the
Rio Linda (stratified) and Richmond pages blind on 2026-12-08; the E1 gate's verdict on every
card had been committed before any rating (the freeze file). This prints, per gate, the
precision of the kept set, the estimated labels kept, and the estimated share of real
crosswalks kept.

Usage (the committed evidence; prints both tables in docs/crosswalk-send-gate.md):

    python scripts/crosswalk_gate_score.py --page rio_linda_strat
    python scripts/crosswalk_gate_score.py --page richmond

Inputs default to docs/figures/crosswalk-send-gate/data/ (sample_<page>.json, ratings_<page>.csv,
e1_freeze_rating_pages_2026-12-08.json). --probe adds the Mapillary-detection gate row (a card
is kept iff a Mapillary crosswalk detection polygon contains the point or lies within 0.02).
The per-card probe file is not committed; its sha256 is in the doc.

Estimates: "unsure" cards are left out. A stratified page weights each stratum by its share of
the population (static / non-static, the page's sampling strata); the kept set's precision
weights each stratum by its estimated kept labels, with a normal-approximation 95% interval.
The Wilson interval on the raw kept cards (k/n) is printed beside it, which is the honest
interval when every kept card is a crosswalk.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'docs' / 'figures' / 'crosswalk-send-gate' / 'data'
MLY_RADIUS = 0.02


def wilson(k, n, z=1.96):
    if not n:
        return (float('nan'),) * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(c - h, 3), round(c + h, 3)


def load_verdicts(sample, ratings_path):
    """{card_id: verdict}, matching each CSV row (x, y to 4 decimals) to the sample card on the
    same pano nearest in (x, y), within 0.001."""
    v, notes = {}, []
    with open(ratings_path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            cand = [c for c in sample['cards'] if c['pano_id'] == r['pano_id']]
            best = min(cand, key=lambda c: abs(c['x'] - float(r['x'])) + abs(c['y'] - float(r['y'])))
            assert abs(best['x'] - float(r['x'])) < 1e-3 and abs(best['y'] - float(r['y'])) < 1e-3, r
            assert best['card_id'] not in v, f"two ratings for {best['card_id']}"
            v[best['card_id']] = r['verdict']
            if r['note'].strip():
                notes.append((r['verdict'], r['note'].strip()))
    return v, notes


def score(sample, v, keep):
    """(precision, lo, hi, labels kept, real crosswalks kept, share kept, parts, k, n)."""
    decided = [c for c in sample['cards'] if v.get(c['card_id']) in ('crosswalk', 'not_crosswalk')]
    strata = sorted({c.get('stratum') or 'all' for c in decided})
    N = sample['population']
    Nh = ({'all': N} if strata == ['all'] else
          {'static': sample['population_static'], 'non_static': N - sample['population_static']})
    kept_labels = kept_true = true = 0.0
    parts, pw, k_all, n_all = [], [], 0, 0
    for h in strata:
        dh = [c for c in decided if (c.get('stratum') or 'all') == h]
        kh = [c for c in dh if keep(c['card_id'])]
        yes = sum(v[c['card_id']] == 'crosswalk' for c in kh)
        yes_all = sum(v[c['card_id']] == 'crosswalk' for c in dh)
        kept_labels += Nh[h] * len(kh) / len(dh)
        kept_true += Nh[h] * yes / len(dh)
        true += Nh[h] * yes_all / len(dh)
        parts.append(f'{h} {yes}/{len(kh)}')
        k_all, n_all = k_all + yes, n_all + len(kh)
        if kh:
            pw.append((Nh[h] * len(kh) / len(dh), yes / len(kh), len(kh)))
    tot = sum(K for K, _, _ in pw)
    est = sum(K / tot * p for K, p, _ in pw)
    var = sum((K / tot) ** 2 * p * (1 - p) / max(1, n - 1) for K, p, n in pw)
    h95 = 1.96 * math.sqrt(var)
    return (est, max(0.0, est - h95), min(1.0, est + h95), kept_labels, kept_true,
            kept_true / true if true else float('nan'), parts, k_all, n_all, true)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--page', required=True, help='rio_linda_strat or richmond')
    ap.add_argument('--sample')
    ap.add_argument('--ratings')
    ap.add_argument('--freeze', default=str(DATA / 'e1_freeze_rating_pages_2026-12-08.json'))
    ap.add_argument('--probe', help='per-card Mapillary-detection distances (not committed)')
    ap.add_argument('--notes', action='store_true', help='print the rater\'s notes')
    a = ap.parse_args()
    sample = json.load(open(a.sample or DATA / f'sample_{a.page}.json', encoding='utf-8'))
    v, notes = load_verdicts(sample, a.ratings or DATA / f'ratings_{a.page}.csv')
    fz = {c['card_id']: c for c in json.load(open(a.freeze, encoding='utf-8'))['cards']
          if c['page'] == a.page}
    assert set(fz) == {c['card_id'] for c in sample['cards']}, 'freeze does not cover the sample'
    gates = {'as sent': lambda cid: True, 'E1 gate': lambda cid: fz[cid]['e1_keep']}
    if a.probe:
        pr = {c['card']: c for c in json.load(open(a.probe, encoding='utf-8'))
              if c['sample'] == a.page}
        gates['Mapillary-detection gate'] = lambda cid: bool(pr.get(cid)) and bool(
            pr[cid].get('xw_in') or (pr[cid].get('xw_dist') is not None
                                     and pr[cid]['xw_dist'] <= MLY_RADIUS))
    print(f"{sample['city']}: {len(v)} rated, verdicts {dict(Counter(v.values()))}; "
          f"population {sample['population']:,} labels as sent")
    for name, keep in gates.items():
        est, lo, hi, kept, kept_true, share, parts, k, n, true = score(sample, v, keep)
        wl, wh = wilson(k, n)
        print(f'  {name:25s} precision {est:.3f} [{lo:.3f}, {hi:.3f}] ({", ".join(parts)}; '
              f'Wilson on {k}/{n} [{wl:.2f}, {wh:.2f}]); labels kept ~{kept:,.0f} of '
              f'{sample["population"]:,}; real crosswalks kept ~{kept_true:,.0f} of {true:,.0f} '
              f'({share:.2f})')
    if a.notes:
        for verdict, note in notes:
            print(f'    [{verdict}] {note}')


if __name__ == '__main__':
    main()
