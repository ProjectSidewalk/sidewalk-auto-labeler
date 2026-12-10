"""Apply the count-page pass bar (heldout/FROZEN.md addendum 2026-12-09; PLAN_v3 decision 3) to Jon's verdicts.

    python score_count_page.py count_verdicts_stlouis.json [--key cards_key.json] [--out score.json]

Bar, as recorded before rating: PASS iff FROZEN's extra clusters per crosswalk, after removing the dots Jon marks
as on no crosswalk, is at most 0.25, AND FROZEN's raw over-count is below today's.

Per rated card (can't-tell cards dropped): C = crosswalk count ('5+' -> 5), nF / nT = FROZEN / today clusters on
the card, k = dots on no crosswalk ('3+' -> 3, capped at nF).
    extra per crosswalk = sum max(nF - k - C, 0) / sum C
    raw over-count      = sum max(n - C, 0) for n = nF (FROZEN) and n = nT (today)
NOT SCORED if a card is unrated or incomplete, the verdict file is for another key or is a placeholder build, or
sum C = 0. Reported and not gated: arterial vs other cards, under-counts sum max(C - n, 0), and Jon's count
against the OSM 6/4 units near each intersection.

Example (synthetic): C = [2, 1], nF = [3, 1], k = [1, 0], nT = [5, 2] -> extra = 0/3 = 0.0, raw FROZEN 1 < today 4,
so PASS.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BAR_EXTRA = 0.25
COUNT = {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5+': 5}
DOTS = {'0': 0, '1': 1, '2': 2, '3+': 3}   # aerial page (build_count_page.py); capped at 3+
DIFFERS = ('yes', 'no', 'unsure')          # street-view page only: does the 2022 aerial differ?


def parse_dots(d):
    """Dots on no crosswalk: the aerial page's '0'..'2', '3+' (-> 3), or the street-view page's exact
    count '0'..'n' (build_count_page_sv.py, no cap). None when not a valid answer.

    >>> parse_dots('3+'), parse_dots('4'), parse_dots(None), parse_dots('x')
    (3, 4, None, None)
    """
    if d in DOTS:
        return DOTS[d]
    return int(d) if isinstance(d, str) and d.isdigit() else None


def tally(rows):
    sc = sum(r['C'] for r in rows)
    over = lambda n: sum(max(r[n] - r['C'], 0) for r in rows)  # noqa: E731
    under = lambda n: sum(max(r['C'] - r[n], 0) for r in rows)  # noqa: E731
    clean = sum(max(r['nF'] - r['k'] - r['C'], 0) for r in rows)
    return {'cards': len(rows), 'crosswalks': sc,
            'frozen_clusters': sum(r['nF'] for r in rows), 'today_clusters': sum(r['nT'] for r in rows),
            'dots_on_no_crosswalk': sum(r['k'] for r in rows),
            'frozen_over_raw': over('nF'), 'today_over_raw': over('nT'), 'frozen_over_clean': clean,
            'frozen_under_raw': under('nF'), 'today_under_raw': under('nT'),
            'frozen_under_clean': sum(max(r['C'] - (r['nF'] - r['k']), 0) for r in rows),
            'frozen_extra_per_crosswalk_clean': clean / sc if sc else None,
            'frozen_extra_per_crosswalk_raw': over('nF') / sc if sc else None,
            'today_extra_per_crosswalk_raw': over('nT') / sc if sc else None}


def score(verdicts, key, key_sha):
    problems = []
    if verdicts.get('key_sha256') != key_sha:
        problems.append(f"verdicts are for key {str(verdicts.get('key_sha256'))[:16]}, not {key_sha[:16]}")
    if verdicts.get('placeholder'):
        problems.append('verdicts come from a placeholder build (no aerials)')
    V = verdicts.get('verdicts', {})
    street_view = str(verdicts.get('page_id', '')).endswith('_sv')
    rows, cant = [], []
    for cd in key['cards']:
        v = V.get(cd['card_id'])
        if not v or 'count' not in v:
            problems.append(f"{cd['card_id']}: unrated"); continue
        if v['count'] == 'cant_tell':
            cant.append(cd['card_id']); continue
        if v['count'] not in COUNT:
            problems.append(f"{cd['card_id']}: bad count {v['count']!r}"); continue
        d = v.get('no_crosswalk_dots')
        if cd['n_frozen'] == 0 and d is None:
            d = '0'
        k = parse_dots(d)
        if k is None:
            problems.append(f"{cd['card_id']}: dots step incomplete ({d!r})"); continue
        if street_view and v.get('aerial_differs') not in DIFFERS:
            problems.append(f"{cd['card_id']}: aerial-differs step incomplete"); continue
        rows.append({'card_id': cd['card_id'], 'arterial': cd['arterial'], 'C': COUNT[v['count']],
                     'nF': cd['n_frozen'], 'nT': cd['n_today'], 'k': min(k, cd['n_frozen']),
                     'osm_units': len(cd['osm_units_within_ring']), 'count_label': v['count'],
                     'aerial_differs': v.get('aerial_differs')})
    # Jon's free-text comments (optional, any card): carried through for reading, never scored.
    comments = {cd['card_id']: V[cd['card_id']]['comment'] for cd in key['cards']
                if (V.get(cd['card_id']) or {}).get('comment')}
    extra_ids = sorted(set(V) - {cd['card_id'] for cd in key['cards']})
    if extra_ids:
        problems.append(f'verdicts for unknown cards: {extra_ids[:5]}')
    allr = tally(rows)
    res = {'bar': {'extra_per_crosswalk_clean_max': BAR_EXTRA, 'frozen_over_raw_below_today': True},
           'cant_tell': cant, 'problems': problems, 'all': allr, 'comments': comments,
           'arterial': tally([r for r in rows if r['arterial']]), 'other': tally([r for r in rows if not r['arterial']]),
           'ground_truth': 'street view 2026' if street_view else 'Esri z20 aerial (2022-03-09)',
           'aerial_differs': {a: tally([r for r in rows if r['aerial_differs'] == a]) for a in DIFFERS} if street_view else None,
           'osm_vs_jon': {'cards': len(rows), 'sum_osm_units': sum(r['osm_units'] for r in rows),
                          'sum_jon_count': allr['crosswalks'],
                          'cards_osm_below_jon': sum(r['osm_units'] < r['C'] for r in rows),
                          'cards_osm_equal_jon': sum(r['osm_units'] == r['C'] for r in rows),
                          'cards_osm_above_jon': sum(r['osm_units'] > r['C'] for r in rows),
                          'note': "'5+' counted as 5; OSM units are the camera-filtered 6/4 units, nearest intersection <= 25 m"},
           'per_card': rows}
    if problems or not allr['crosswalks']:
        res['verdict'] = 'NOT SCORED'
    else:
        a = allr['frozen_extra_per_crosswalk_clean'] <= BAR_EXTRA
        b = allr['frozen_over_raw'] < allr['today_over_raw']
        res['checks'] = {'extra_per_crosswalk_clean_ok': a, 'frozen_over_raw_below_today_ok': b}
        res['verdict'] = 'PASS' if a and b else 'FAIL'
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('verdicts')
    ap.add_argument('--key', default=os.path.join(HERE, 'cards_key.json'))
    ap.add_argument('--out')
    args = ap.parse_args()
    key_sha = hashlib.sha256(open(args.key, 'rb').read()).hexdigest()
    res = score(json.load(open(args.verdicts, encoding='utf-8')), json.load(open(args.key, encoding='utf-8')), key_sha)
    res['inputs'] = {'verdicts': os.path.basename(args.verdicts),
                     'verdicts_sha256': hashlib.sha256(open(args.verdicts, 'rb').read()).hexdigest(),
                     'key': os.path.basename(args.key), 'key_sha256': key_sha}
    a = res['all']
    print(f"verdict: {res['verdict']}" + (f"  problems: {res['problems'][:5]}" if res['problems'] else ''))
    if a['crosswalks']:
        print(f"cards {a['cards']} (can't tell {len(res['cant_tell'])}), crosswalks {a['crosswalks']}; "
              f"FROZEN extra/crosswalk clean {a['frozen_extra_per_crosswalk_clean']:.3f} (bar <= {BAR_EXTRA}); "
              f"raw over-count FROZEN {a['frozen_over_raw']} vs today {a['today_over_raw']}")
        for g in ('arterial', 'other'):
            t = res[g]
            if t['crosswalks']:
                print(f"  {g}: cards {t['cards']}, crosswalks {t['crosswalks']}, clean extra {t['frozen_extra_per_crosswalk_clean']:.3f}, "
                      f"raw over FROZEN {t['frozen_over_raw']} / today {t['today_over_raw']}, under FROZEN {t['frozen_under_raw']}")
    for cid, text in res['comments'].items():
        print(f'  comment {cid}: {text}')
    if args.out:
        with open(args.out, 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(res, fh, indent=1, sort_keys=True); fh.write('\n')
    sys.exit(0 if res['verdict'] != 'NOT SCORED' else 2)


if __name__ == '__main__':
    main()
