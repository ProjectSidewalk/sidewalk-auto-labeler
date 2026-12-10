"""Synthetic tests for score_count_page.py (no real verdicts, no real key). Run: python -m pytest test_score_count_page.py"""
import json
import os
import subprocess
import sys

import score_count_page as S

HERE = os.path.dirname(os.path.abspath(__file__))


def key(cards):
    return {'cards': [dict(card_id=cid, arterial=art, n_frozen=nf, n_today=nt, osm_units_within_ring=['u'] * osm)
                      for cid, art, nf, nt, osm in cards]}


KEY = key([('a', True, 3, 5, 1), ('b', True, 1, 2, 1), ('c', False, 2, 2, 0), ('d', False, 0, 1, 0)])


def ver(v, sha='K', placeholder=False):
    return {'key_sha256': sha, 'placeholder': placeholder, 'verdicts': v}


def test_pass_docstring_example_plus_cant_tell_and_no_dot_card():
    v = {'a': {'count': '2', 'no_crosswalk_dots': '1'}, 'b': {'count': '1', 'no_crosswalk_dots': '0'},
         'c': {'count': 'cant_tell'}, 'd': {'count': '1'}}           # d has no FROZEN dots: step 2 skipped
    r = S.score(ver(v), KEY, 'K')
    a = r['all']
    assert r['verdict'] == 'PASS' and r['cant_tell'] == ['c']
    assert (a['crosswalks'], a['frozen_over_clean'], a['frozen_over_raw'], a['today_over_raw']) == (4, 0, 1, 4)
    assert a['frozen_under_raw'] == 1 and a['frozen_extra_per_crosswalk_clean'] == 0.0
    assert r['arterial']['cards'] == 2 and r['other']['cards'] == 1
    assert r['osm_vs_jon']['cards_osm_below_jon'] == 2          # a: 1 < 2, d: 0 < 1


def test_fail_on_extra_and_on_raw_not_below_today():
    v = {'a': {'count': '1', 'no_crosswalk_dots': '0'}, 'b': {'count': '1', 'no_crosswalk_dots': '0'},
         'c': {'count': '1', 'no_crosswalk_dots': '0'}, 'd': {'count': '1'}}
    r = S.score(ver(v), KEY, 'K')
    # FROZEN over: a 2, b 0, c 1, d 0 = 3 over 4 crosswalks = 0.75 > 0.25; today over: 4+1+1+0 = 6 > 3
    assert r['verdict'] == 'FAIL' and r['checks'] == {'extra_per_crosswalk_clean_ok': False, 'frozen_over_raw_below_today_ok': True}
    k2 = key([('a', True, 2, 2, 0)])
    r2 = S.score(ver({'a': {'count': '2', 'no_crosswalk_dots': '0'}}), k2, 'K')
    assert r2['verdict'] == 'FAIL' and r2['checks']['frozen_over_raw_below_today_ok'] is False  # 0 < 0 is false


def test_caps_five_plus_and_three_plus():
    k = key([('a', True, 2, 9, 0)])
    r = S.score(ver({'a': {'count': '5+', 'no_crosswalk_dots': '3+'}}), k, 'K')
    row = r['per_card'][0]
    assert (row['C'], row['k']) == (5, 2)                       # 3+ capped at the 2 dots shown


def test_not_scored_cases():
    full = {c: {'count': '1', 'no_crosswalk_dots': '0'} for c in 'abc'} | {'d': {'count': '1'}}
    assert S.score(ver(full, sha='other'), KEY, 'K')['verdict'] == 'NOT SCORED'
    assert S.score(ver(full, placeholder=True), KEY, 'K')['verdict'] == 'NOT SCORED'
    missing = dict(full); del missing['b']
    assert S.score(ver(missing), KEY, 'K')['verdict'] == 'NOT SCORED'
    half = dict(full); half['a'] = {'count': '2'}                 # dots step not done on a card with dots
    assert S.score(ver(half), KEY, 'K')['verdict'] == 'NOT SCORED'
    zero = {c: {'count': '0', 'no_crosswalk_dots': '0'} for c in 'abc'} | {'d': {'count': '0'}}
    assert S.score(ver(zero), KEY, 'K')['verdict'] == 'NOT SCORED'    # no crosswalks at all
    assert S.score(ver(full | {'zz': {'count': '1'}}), KEY, 'K')['verdict'] == 'NOT SCORED'


def test_cli_on_synthetic_files(tmp_path):
    kp = tmp_path / 'key.json'; kp.write_text(json.dumps(KEY))
    import hashlib
    sha = hashlib.sha256(kp.read_bytes()).hexdigest()
    v = {'a': {'count': '2', 'no_crosswalk_dots': '1'}, 'b': {'count': '1', 'no_crosswalk_dots': '0'},
         'c': {'count': 'cant_tell'}, 'd': {'count': '1'}}
    vp = tmp_path / 'v.json'; vp.write_text(json.dumps(ver(v, sha=sha)))
    out = tmp_path / 'score.json'
    p = subprocess.run([sys.executable, os.path.join(HERE, 'score_count_page.py'), str(vp), '--key', str(kp), '--out', str(out)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert 'verdict: PASS' in p.stdout and json.loads(out.read_text())['verdict'] == 'PASS'


def sv(v, sha='K'):
    return {'page_id': 'count_page_stlouis_6117_step4_sv', 'key_sha256': sha, 'placeholder': False, 'verdicts': v}


def test_street_view_exact_dots_and_aerial_differs():
    # 4 dots, all off, 0 crosswalks: the aerial page's 3+ left 1 extra; the exact count leaves none.
    k = key([('a', True, 4, 6, 0), ('b', True, 1, 1, 0)])
    v = {'a': {'count': '0', 'no_crosswalk_dots': '4', 'aerial_differs': 'yes'},
         'b': {'count': '1', 'no_crosswalk_dots': '0', 'aerial_differs': 'no'}}
    r = S.score(sv(v), k, 'K')
    assert r['verdict'] == 'PASS' and r['all']['frozen_over_clean'] == 0
    assert r['ground_truth'] == 'street view 2026'
    assert r['aerial_differs']['yes']['cards'] == 1 and r['aerial_differs']['no']['crosswalks'] == 1
    del v['a']['aerial_differs']                                  # the third question is required on this page
    assert S.score(sv(v), k, 'K')['verdict'] == 'NOT SCORED'
    assert S.score(ver({'a': {'count': '0', 'no_crosswalk_dots': '3+'}, 'b': {'count': '1', 'no_crosswalk_dots': '0'}}),
                   k, 'K')['all']['frozen_over_clean'] == 1      # aerial-page verdicts score as before
