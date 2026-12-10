"""Other-side leg of the NoSidewalk Gemini arm (scripts/nosidewalk_gemini_otherside.py).

The 1,635 GSV views of the unsampled faces on test streets: the all-faces side-swap AUC and the
street-mean rows for Gemini. No network and no google-genai import. Each test names the bug it
exists to catch; tests marked "pin" pass by construction and only hold a number in place.
"""
import gzip
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import nosidewalk_gemini as ng  # noqa: E402
import nosidewalk_gemini_otherside as ngo  # noqa: E402

# #203's committed artifacts: the other-side leg must leave every one of them as it is.
COMMITTED_203 = {
    'metrics.json', 'face_scores.csv', 'dev_choice.json', 'usage_ledger.jsonl',
    'answers_neon_p1_test.csv', 'answers_flash_p1_test.csv', 'answers_neon_p1_dev.csv',
    'answers_neon_p2_dev.csv', 'answers_flash_p1_dev.csv', 'answers_flash_p2_dev.csv'}


# --- --stop-after -------------------------------------------------------------------------------

def test_stop_after_is_read_in_its_own_zone():
    """Kills: 05:00 PST read as 05:00 UTC (eight hours early) or as local time."""
    assert ngo.parse_stop_after('2026-12-07T05:00:00-08:00') == datetime(
        2026, 12, 7, 13, 0, tzinfo=timezone.utc)


def test_stop_after_can_only_shorten_the_deadline():
    """Kills: a --stop-after that extends the pre-registered 06:00 PST deadline."""
    assert ngo.parse_stop_after('2026-12-08T00:00:00-08:00') == ng.DEADLINE_UTC


def test_stop_after_refuses_a_naive_time():
    """Kills: a time with no zone silently taken as UTC or local."""
    with pytest.raises(ValueError):
        ngo.parse_stop_after('2026-12-07T05:00:00')


def test_run_passes_the_clamped_deadline_to_the_leg(tmp_path, monkeypatch):
    """Kills: --stop-after parsed but never handed to run_leg (the leg would run to 06:00), and
    the spend-bearing passthrough lost: --budget (the per-process cap), --leg (it names the
    ledger file that `ledger` globs) and --concurrency (a non-default value, so the default
    cannot stand in for it)."""
    seen = {}
    views = ngo.ng.view_list('test-other')[:3]
    vd = tmp_path / 'views'
    vd.mkdir()
    for v in views:
        (vd / f"{v['view_id']}.jpg").write_bytes(b'x')
    monkeypatch.setattr(ng, 'VIEWS_DIR', vd)
    monkeypatch.setattr(ng, 'VertexClient', lambda: object())

    def fake_run_leg(vv, mk, pid, client, **kw):
        seen.update(kw, n=len(vv), model=mk, prompt=pid)
        return {'status': 'ok'}
    monkeypatch.setattr(ng, 'run_leg', fake_run_leg)
    ngo.main(['run', '--leg', 'test-other-x', '--budget', '1.5', '--limit', '3',
              '--concurrency', '3', '--stop-after', '2026-12-07T05:00:00-08:00'])
    assert seen['deadline'] == datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
    assert (seen['model'], seen['prompt'], seen['n']) == ('neon', 'p1', 3)
    assert seen['budget'] == 1.5
    assert seen['leg'] == 'test-other-x'
    assert seen['concurrency'] == 3 != ng.CONCURRENCY


# --- verify-views -------------------------------------------------------------------------------

def _fake_store(tmp_path, n=3):
    vd = tmp_path / 'views'
    vd.mkdir()
    files = {}
    for i in range(n):
        b = f'jpeg bytes {i}'.encode() * 10
        (vd / f'v{i}.jpg').write_bytes(b)
        files[ngo.MANIFEST_PREFIX + f'v{i}.jpg'] = {
            'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
    return vd, files, [f'v{i}' for i in range(n)]


def test_verify_views_accepts_matching_files(tmp_path):
    vd, files, ids = _fake_store(tmp_path)
    assert ngo.verify_views(ids, vd, files) == []


@pytest.mark.parametrize('damage', ['missing', 'flipped', 'truncated', 'not_in_manifest'])
def test_verify_views_catches_each_damage(tmp_path, damage):
    """Kills: a check on byte length only (a same-size flipped byte passes it), a check on
    existence only, and a view the manifest does not know being waved through."""
    vd, files, ids = _fake_store(tmp_path)
    p = vd / 'v1.jpg'
    if damage == 'missing':
        p.unlink()
    elif damage == 'flipped':
        b = bytearray(p.read_bytes())
        b[5] ^= 0x01
        p.write_bytes(bytes(b))
    elif damage == 'truncated':
        p.write_bytes(p.read_bytes()[:-1])
    else:
        del files[ngo.MANIFEST_PREFIX + 'v1.jpg']
    problems = ngo.verify_views(ids, vd, files)
    assert [vid for vid, _ in problems] == ['v1'], problems


# --- swap and street mean (synthetic, hand-computed) --------------------------------------------

def _row(uid, stratum, truth, weight=1.0):
    e = int(uid.split(':')[1])
    return {'face_uid': uid, 'stratum': stratum, 'truth2': truth, 'weight': weight,
            'street_edge_id': e, 'split': 'test', 'way_type': 'residential'}


def _ans(uid, scores):
    return [{'view_id': f'{uid}-{i}', 'face_uid': uid, 'p_present': s}
            for i, s in enumerate(scores)]


def test_ap_face_takes_its_pooled_other_side_and_d_face_is_unchanged():
    """Kills: the swap read from the face itself, an A/P partner left unpooled (raw view), a D
    face's swap changed by the other-side answers, and a street mean taken with one face."""
    rows = [_row('c:1:left', 'D', 'none'), _row('c:1:right', 'D', 'present'),
            _row('c:2:left', 'A', 'none'), _row('c:3:right', 'P', 'present')]
    test_ans = (_ans('c:1:left', [0.1, 0.2]) + _ans('c:1:right', [0.9, 0.8])
                + _ans('c:2:left', [0.0, 0.0]) + _ans('c:3:right', [0.7, 0.9]))
    other_ans = (_ans('c:2:right', [0.2, 0.4, 0.6, 0.8])      # q75 = 0.65
                 + _ans('c:3:left', [0.5]))                    # one view: cannot pool
    gem = ngo.combined_face_scores(test_ans, other_ans)
    seg = {r['face_uid']: {'score': None, 'swap_score': None, 'street_mean_score': None}
           for r in rows}
    out = {r['face_uid']: r for r in ngo.attach(rows, gem, seg)}
    assert out['c:1:left']['gem_swap'] == pytest.approx(0.875)        # q75 of [0.9, 0.8]
    assert out['c:1:right']['gem_swap'] == pytest.approx(0.175)
    assert out['c:2:left']['gem_swap'] == pytest.approx(0.65)
    assert out['c:2:left']['gem_street_mean'] == pytest.approx((0.0 + 0.65) / 2)
    assert out['c:3:right']['gem_swap'] is None                       # partner unobserved
    assert out['c:3:right']['gem_street_mean'] is None
    assert out['c:1:left']['gem_street_mean'] == pytest.approx((0.175 + 0.875) / 2)


def test_overlapping_face_ids_are_refused():
    """Kills: a sampled face scored again from the other-side list (a join error that would
    silently replace its score)."""
    with pytest.raises(ValueError):
        ngo.combined_face_scores(_ans('c:1:left', [0.1, 0.2]), _ans('c:1:left', [0.3, 0.4]))


def test_swap_auc_weighted_and_common_set_needs_all_four_scores():
    """Kills: an unweighted swap AUC, `higher = absent` inverted, and a paired difference taken
    on faces one arm does not observe."""
    rows = [dict(_row('c:1:left', 'A', 'none', 3.0), gem=0.1, gem_swap=0.2, seg=0.1, seg_swap=0.3),
            dict(_row('c:2:left', 'P', 'present', 1.0), gem=0.9, gem_swap=0.6, seg=0.8, seg_swap=0.1),
            dict(_row('c:3:left', 'P', 'present', 2.0), gem=0.8, gem_swap=0.1, seg=0.7,
                 seg_swap=None),
            # Gemini has no swap here: out of Gemini's swap set and out of the common set
            dict(_row('c:4:left', 'A', 'none', 1.0), gem=0.2, gem_swap=None, seg=0.2,
                 seg_swap=0.05)]
    for r in rows:
        r['gem_street_mean'] = r['seg_street_mean'] = None
    m = ngo.metrics(rows)
    # Gemini own set: absent swap 0.2 vs present 0.6 (w 3*1, correct) and 0.1 (w 3*2, wrong)
    assert m['gem_swap_auc_w'] == pytest.approx(3 / 9)
    assert m['gem_swap_n'] == 3
    # segmentation own set: c:3 has no swap; absent 0.3 (w 3) vs present 0.1 is wrong, absent
    # 0.05 (w 1) vs present 0.1 is right -> 1/4. The common set below (c:4 excluded) gives 0.0,
    # so a common-set AUC taken on the segmentation's own set would show as 0.25.
    assert m['seg_swap_auc_w'] == pytest.approx(0.25)
    assert m['seg_swap_n'] == 3
    # common set: c:1 and c:2 only (c:3 lacks seg_swap, c:4 lacks gem_swap)
    assert m['common_n'] == 2
    assert m['common_gem_swap_auc_w'] == pytest.approx(1.0)
    assert m['common_seg_swap_auc_w'] == pytest.approx(0.0)
    assert m['diff_swap_auc_w'] == pytest.approx(1.0)


def test_street_mean_discordant_auc_is_one_half_by_construction():
    """Pin: on discordant streets (one absent and one present face, both scored) the street
    mean is the same on both faces, so its discordant AUC is exactly 0.5."""
    rows = []
    for e, (a, b) in enumerate([(0.1, 0.9), (0.4, 0.5), (0.7, 0.2)], start=1):
        for side, truth, s in (('left', 'none', a), ('right', 'present', b)):
            r = _row(f'c:{e}:{side}', 'D', truth)
            r.update(gem=s, seg=s, gem_swap=None, seg_swap=None,
                     gem_street_mean=(a + b) / 2, seg_street_mean=(a + b) / 2)
            rows.append(r)
    m = ngo.metrics(rows)
    assert m['gem_street_mean_disc_auc'] == 0.5 and m['seg_street_mean_disc_auc'] == 0.5


# --- the real view list (pins) -------------------------------------------------------------------

def test_view_list_pins():
    """Pin: the 1,635 views the leg runs, disjoint from dev and test, all in #201's manifest."""
    other = ng.view_list('test-other')
    ids = [v['view_id'] for v in other]
    assert len(ids) == 1635 and len(set(ids)) == 1635
    assert ng.view_list_sha(ids) == ngo.VIEW_LIST_SHA256
    seen = {v['view_id'] for s in ('dev', 'test') for v in ng.view_list(s)}
    assert not seen & set(ids)
    assert len(seen) + len(ids) + 288 == 4716
    files = ngo.load_manifest()
    assert sum(files[ngo.MANIFEST_PREFIX + f'{i}.jpg']['bytes'] for i in ids) == 727_179_772


# --- real data -----------------------------------------------------------------------------------

def test_segmentation_arm_reproduces_pr_201_in_this_bootstrap():
    """Kills: a bootstrap that is not #201's (row order, seed, strata, face set) or a swap read
    from the wrong column. The gate in `score`: without it no Gemini number is reported."""
    rows = ngo.face_rows(gem_all={})
    point, cis = ngo.run_bootstrap(rows, 2000)
    zs = json.loads((ng.ZS_DIR / 'metrics.json').read_text(encoding='utf-8'))
    assert ngo.reproduces_201(point, cis, zs) == []
    assert point['seg_swap_n'] == 496


def _copy_answers(tmp_path, monkeypatch):
    src = ng.DATA_DIR
    for p in src.glob('answers_*.csv'):
        shutil.copy(p, tmp_path / p.name)
    shutil.copy(src / 'dev_choice.json', tmp_path / 'dev_choice.json')
    monkeypatch.setattr(ng, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ngo, 'out_dir', lambda: tmp_path)
    return src


def test_score_regenerates_the_committed_otherside_files(tmp_path, monkeypatch):
    """Kills: any change that moves a committed other-side number; red until the leg's results
    are committed. Runs the 2,000-rep bootstrap (about 10 s)."""
    src = ng.DATA_DIR
    assert (src / 'answers_neon_p1_test-other.csv').exists(), 'other-side answers not committed'
    assert (src / 'metrics_otherside.json').exists(), 'other-side results not committed'
    _copy_answers(tmp_path, monkeypatch)
    ngo.main(['score'])
    for name in ('metrics_otherside.json', 'face_scores_otherside.csv'):
        assert (tmp_path / name).read_bytes() == (src / name).read_bytes(), name
        raw = (src / name).read_bytes()
        assert b'\r' not in raw, name


def test_d_face_swaps_match_pr_203(tmp_path, monkeypatch):
    """Kills: the other-side answers leaking into a D face's swap (which #203 already scored)."""
    src = ng.DATA_DIR
    assert (src / 'face_scores_otherside.csv').exists(), 'other-side results not committed'
    old = {r['face_uid']: r for r in ng.nsz.read_csv(src / 'face_scores.csv')}
    new = ng.nsz.read_csv(src / 'face_scores_otherside.csv')
    d = [r for r in new if r['stratum'] == 'D']
    assert len(d) == 152
    # every face whose partner is sampled (the 152 D faces and 12 A faces on 6 streets with
    # both faces sampled) keeps PR 203's swap; every face keeps PR 203's own score
    sampled_partner = [r for r in new if r['partner_uid'] in old]
    assert len(sampled_partner) == 164
    for r in sampled_partner:
        assert r['gem_swap'] == old[r['face_uid']]['gem_swap'], r['face_uid']
    for r in new:
        assert r['gem'] == old[r['face_uid']]['gem'], r['face_uid']


def test_pr_203_artifacts_are_unchanged():
    """Pin: the other-side leg writes new files only; every #203 artifact keeps its bytes
    (sha256 recorded from e22e6c2).

    Kept on purpose while this PR is stacked on #203: it is the only check in CI that the
    leg changed no #203 file. If #203 legitimately changes one of these files, this PR's
    results depend on it too (they read #203's answers and dev choice), so the fix is to
    re-run `score`, confirm the gate, and update PR203_SHA256 in the same commit; once #203
    merges, the pin can go."""
    for name, sha in ngo.PR203_SHA256.items():
        assert hashlib.sha256((ng.DATA_DIR / name).read_bytes()).hexdigest() == sha, name
    assert set(ngo.PR203_SHA256) == COMMITTED_203


# --- review 1: the gate, the score guards, the run wiring, verify-views, ledger -------------------

def _zs_reference():
    """PR 201's metrics.json and the (point, cis) that reproduce it exactly."""
    zs = ngo.load_zs_metrics()
    point = {'seg_swap_auc_w': zs['primary']['swap_auc_w'],
             'seg_swap_disc_auc': zs['primary']['swap_disc_auc'],
             'seg_street_mean_disc_auc': zs['primary']['street_mean_disc_auc']}
    cis = {'seg_swap_auc_w': list(zs['ci95']['swap_auc_w']),
           'seg_swap_disc_auc': list(zs['ci95']['swap_disc_auc']),
           'seg_street_mean_disc_auc': list(zs['ci95']['street_mean_disc_auc'])}
    return zs, point, cis


def test_gate_accepts_the_exact_reference():
    zs, point, cis = _zs_reference()
    assert ngo.reproduces_201(point, cis, zs) == []


@pytest.mark.parametrize('key', ['seg_swap_auc_w', 'seg_swap_disc_auc',
                                 'seg_street_mean_disc_auc'])
@pytest.mark.parametrize('where', ['point', 'ci_lo', 'ci_hi', 'missing_point', 'missing_ci'])
def test_gate_flags_each_row_point_and_ci(key, where):
    """Kills: a gate that always passes, one that skips the CI or the point, one rounded too
    coarsely (2e-6 must be caught at 6 decimals), and one that drops a row."""
    zs, point, cis = _zs_reference()
    if where == 'point':
        point[key] += 2e-6
    elif where == 'ci_lo':
        cis[key][0] += 2e-6
    elif where == 'ci_hi':
        cis[key][1] -= 2e-6
    elif where == 'missing_point':
        del point[key]
    else:
        del cis[key]
    bad = ngo.reproduces_201(point, cis, zs)
    assert len(bad) == 1 and bad[0].startswith(key), bad


def test_score_exits_and_writes_nothing_when_the_gate_fails(tmp_path, monkeypatch):
    """Kills: `score` writing results although the segmentation arm does not reproduce #201."""
    _copy_answers(tmp_path, monkeypatch)
    zs, point, cis = _zs_reference()
    bad_zs = json.loads(json.dumps(zs))
    bad_zs['primary']['swap_auc_w'] += 1e-3
    monkeypatch.setattr(ngo, 'load_zs_metrics', lambda: bad_zs)
    monkeypatch.setattr(ngo, 'run_bootstrap', lambda rows, n: (dict(point), dict(cis)))
    with pytest.raises(SystemExit) as e:
        ngo.main(['score'])
    assert 'does not reproduce' in str(e.value.code)
    assert not (tmp_path / 'metrics_otherside.json').exists()
    assert not (tmp_path / 'face_scores_otherside.csv').exists()


def _drop_first_row(path):
    lines = path.read_bytes().split(b'\n')
    path.write_bytes(b'\n'.join(lines[:1] + lines[2:]))


GUARD_MESSAGES = {'other_partial': 'answers cover', 'test_partial': 'answers cover',
                  'other_missing': 'missing answers', 'test_missing': 'missing answers',
                  'wrong_primary': 'dev_choice primary'}


@pytest.mark.parametrize('damage', sorted(GUARD_MESSAGES))
def test_score_guards_refuse_and_write_nothing(tmp_path, monkeypatch, damage):
    """Kills: D7's "a partial leg is not scored" (and the test-split twin) not enforced, a
    missing answers file read as empty, and a different dev-chosen primary scored as neon/P1."""
    _copy_answers(tmp_path, monkeypatch)
    monkeypatch.setattr(ngo, 'run_bootstrap', lambda rows, n: pytest.fail('guard did not stop'))
    other = tmp_path / 'answers_neon_p1_test-other.csv'
    test = tmp_path / 'answers_neon_p1_test.csv'
    if damage == 'other_partial':
        _drop_first_row(other)
    elif damage == 'test_partial':
        _drop_first_row(test)
    elif damage == 'other_missing':
        other.unlink()
    elif damage == 'test_missing':
        test.unlink()
    else:
        dc = tmp_path / 'dev_choice.json'
        d = json.loads(dc.read_text(encoding='utf-8'))
        d['primary'] = 'flash/p1'
        dc.write_text(json.dumps(d), encoding='utf-8')
    with pytest.raises(SystemExit) as e:
        ngo.main(['score'])
    # a refusal, not a silent success: exit(0) or a bare exit() would pass a `&&` chain
    assert e.value.code not in (0, None)
    assert GUARD_MESSAGES[damage] in str(e.value.code), e.value.code
    assert not (tmp_path / 'metrics_otherside.json').exists()
    assert not (tmp_path / 'face_scores_otherside.csv').exists()


def _fake_run(tmp_path, monkeypatch, status='ok', make_files=True, n_files=None):
    """Point `run` at fake views and a fake run_leg; returns the list of captured calls."""
    calls = []
    vd = tmp_path / 'views'
    vd.mkdir(exist_ok=True)
    if make_files:
        for v in ng.view_list('test-other')[:n_files]:
            (vd / f"{v['view_id']}.jpg").write_bytes(b'x')
    monkeypatch.setattr(ng, 'VIEWS_DIR', vd)
    monkeypatch.setattr(ng, 'VertexClient', lambda: object())

    def fake_run_leg(vv, mk, pid, client, **kw):
        calls.append([v['view_id'] for v in vv])
        return {'status': status}
    monkeypatch.setattr(ng, 'run_leg', fake_run_leg)
    return calls


def test_run_shards_partition_the_list(tmp_path, monkeypatch):
    """Kills: --shard ignored (each shard would bill all 1,635 views) or shards overlapping."""
    calls = _fake_run(tmp_path, monkeypatch)
    for k in (0, 1):
        ngo.main(['run', '--leg', f's{k}', '--budget', '1', '--shard', f'{k}/2',
                  '--stop-after', '2026-12-07T05:00:00-08:00'])
    a, b = (set(c) for c in calls)
    assert len(calls[0]) == 818 and len(calls[1]) == 817
    assert not a & b
    assert a | b == {v['view_id'] for v in ng.view_list('test-other')}


@pytest.mark.parametrize('status,code', [('failures', 2), ('stalled', 3), ('budget', 5),
                                         ('deadline', 6)])
def test_run_exit_code_per_status(tmp_path, monkeypatch, status, code):
    """Kills: a failed, stalled, over-budget or past-deadline leg exiting 0 (it would look
    successful to a `&&` chain)."""
    _fake_run(tmp_path, monkeypatch, status=status, n_files=2)   # the run uses --limit 2
    with pytest.raises(SystemExit) as e:
        ngo.main(['run', '--leg', 'x', '--budget', '1', '--limit', '2',
                  '--stop-after', '2026-12-07T05:00:00-08:00'])
    assert e.value.code == code


def test_run_refuses_missing_views_before_any_call(tmp_path, monkeypatch):
    """Kills: a leg started with views absent from disk."""
    calls = _fake_run(tmp_path, monkeypatch, make_files=False)
    with pytest.raises(SystemExit) as e:
        ngo.main(['run', '--leg', 'x', '--budget', '1', '--limit', '2',
                  '--stop-after', '2026-12-07T05:00:00-08:00'])
    assert 'missing' in str(e.value.code) and calls == []


def _fake_verify_store(tmp_path, monkeypatch):
    """Every test-other view written as small bytes, with a manifest that matches them."""
    vd = tmp_path / 'views'
    vd.mkdir()
    files = {}
    for v in ng.view_list('test-other'):
        b = v['view_id'].encode()
        (vd / f"{v['view_id']}.jpg").write_bytes(b)
        files[ngo.MANIFEST_PREFIX + f"{v['view_id']}.jpg"] = {
            'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
    monkeypatch.setattr(ngo, 'load_manifest', lambda: files)
    return vd


def test_verify_views_cli_exits_nonzero_on_a_mismatch(tmp_path, monkeypatch, capsys):
    """Kills: a mismatch that exits 0 (D7's "all match before any call" rests on the exit)."""
    vd = _fake_verify_store(tmp_path, monkeypatch)
    ngo.main(['verify-views', '--views-dir', str(vd)])          # all match: no exit
    assert '1635 of 1635' in capsys.readouterr().out
    p = sorted(vd.iterdir())[0]
    p.write_bytes(p.read_bytes() + b'!')
    with pytest.raises(SystemExit) as e:
        ngo.main(['verify-views', '--views-dir', str(vd)])
    assert e.value.code == 1
    assert '1634 of 1635' in capsys.readouterr().out


def test_verify_views_cli_refuses_a_different_view_list(tmp_path, monkeypatch):
    """Kills: verifying a list that is not the pre-registered one (and reporting success)."""
    vd = _fake_verify_store(tmp_path, monkeypatch)
    monkeypatch.setattr(ngo, 'VIEW_LIST_SHA256', '0' * 64)
    with pytest.raises(SystemExit) as e:
        ngo.main(['verify-views', '--views-dir', str(vd)])
    assert 'pre-registered' in str(e.value.code)


def test_ledger_copies_only_this_legs_rows_lf_and_sorted(tmp_path, monkeypatch):
    """Kills: the glob widened to PR 203's legs or narrowed to one shard, CRLF output, and
    unsorted keys (each breaks the byte-for-byte copy of usage_ledger_otherside.jsonl)."""
    ld = tmp_path / 'ledger'
    ld.mkdir()
    (ld / 'test-neon-p1-s0.jsonl').write_text('{"kind": "chunk", "est_cost_usd": 9.0}\n',
                                              encoding='utf-8', newline='')
    (ld / 'test-other-neon-p1-s0.jsonl').write_text(
        '{"z": 1, "kind": "chunk", "est_cost_usd": 1.0}\n', encoding='utf-8', newline='')
    (ld / 'test-other-neon-p1-s1.jsonl').write_text(
        '{"kind": "chunk", "est_cost_usd": 2.0}\n', encoding='utf-8', newline='')
    monkeypatch.setattr(ng, 'LEDGER_DIR', ld)
    monkeypatch.setattr(ngo, 'out_dir', lambda: tmp_path)
    ngo.main(['ledger'])
    assert (tmp_path / 'usage_ledger_otherside.jsonl').read_bytes() == (
        b'{"est_cost_usd": 1.0, "kind": "chunk", "z": 1}\n'
        b'{"est_cost_usd": 2.0, "kind": "chunk"}\n')


def test_committed_ledger_regenerates_from_the_leg_files(tmp_path, monkeypatch):
    """The committed usage_ledger_otherside.jsonl is exactly `ledger` over the per-leg files
    (skipped where those files are absent, e.g. CI)."""
    if not list(ng.LEDGER_DIR.glob(ngo.LEDGER_GLOB)):
        pytest.skip('per-leg ledger files not on this machine')
    monkeypatch.setattr(ngo, 'out_dir', lambda: tmp_path)
    ngo.main(['ledger'])
    assert (tmp_path / 'usage_ledger_otherside.jsonl').read_bytes() == (
        ng.DATA_DIR / 'usage_ledger_otherside.jsonl').read_bytes()
