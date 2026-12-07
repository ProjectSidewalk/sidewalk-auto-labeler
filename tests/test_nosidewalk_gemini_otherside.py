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
    """Kills: --stop-after parsed but never handed to run_leg (the leg would run to 06:00)."""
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
    ngo.main(['run', '--leg', 'x', '--budget', '1', '--limit', '3',
              '--stop-after', '2026-12-07T05:00:00-08:00'])
    assert seen['deadline'] == datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
    assert (seen['model'], seen['prompt'], seen['n']) == ('neon', 'p1', 3)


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
                 seg_swap=None)]
    for r in rows:
        r['gem_street_mean'] = r['seg_street_mean'] = None
    m = ngo.metrics(rows)
    # Gemini own set: absent swap 0.2 vs present 0.6 (w 3*1, correct) and 0.1 (w 3*2, wrong)
    assert m['gem_swap_auc_w'] == pytest.approx(3 / 9)
    assert m['gem_swap_n'] == 3
    # segmentation own set: c:3 has no swap; absent 0.3 vs present 0.1 -> wrong
    assert m['seg_swap_auc_w'] == pytest.approx(0.0)
    assert m['seg_swap_n'] == 2
    # common set: c:1 and c:2 only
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
    (sha256 recorded from e22e6c2)."""
    for name, sha in ngo.PR203_SHA256.items():
        assert hashlib.sha256((ng.DATA_DIR / name).read_bytes()).hexdigest() == sha, name
    assert set(ngo.PR203_SHA256) == COMMITTED_203
