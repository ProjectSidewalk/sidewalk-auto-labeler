"""scripts/corner_prerater_s1.py (issue #185, Stage 1) on synthetic corners: what reaches the
model (rubric verbatim, no filename, no inventory, no verdict), the call ids per arm, the
nearest-crop rule, the unit-level catch, the flag rate with no_answer counted as a flag, and
the pre-registered kill rule. CPU only, no network, no model."""
import json

import pytest

import corner_prerater_s1 as s1
from conftest import REPO_ROOT


def req(key, blind, crops=((5.0, '2023-05'), (3.0, '2021-01')), final=None, gallery='g243',
        unit=None):
    unit = unit or key.split(':', 1)[1].split('#')[0]
    return {'key': key, 'gallery': gallery, 'unit': unit, 'corner': int(key.split('#')[1]),
            'rubric': 'RUBRIC TEXT v1\n', 'aerial': {'path': 'D:/x/aerial/secret_name.png'},
            'crops': [{'i': i + 1, 'path': f'D:/x/crops/pano_{i}.jpg', 'dist_m': d, 'date': dt}
                      for i, (d, dt) in enumerate(crops)],
            'nearest': s1.nearest_view([{'dist_m': d} for d, _ in crops]) + 1,
            'truth': {'blind': blind, 'blind_kind': None, 'final': final or blind,
                      'used_live_imagery': False}}


def texts(parts):
    return ' '.join(p for k, p in parts if k == 'text')


def test_prompt_carries_the_rubric_verbatim_and_no_filename_or_truth():
    q = req('g243:vancouver:res:n1#2', 'present')
    for mode in ('multi', 'noaerial'):
        parts = s1.prompt_parts(q, mode)
        t = texts(parts)
        assert 'RUBRIC TEXT v1\n' in t and 'corner 2' in t
        assert 'secret_name' not in t and 'pano_' not in t and 'present,' in t
        assert 'inventory is not available' in t
    multi = s1.prompt_parts(q, 'multi')
    assert [p for k, p in multi if k == 'image'][0].endswith('secret_name.png')
    assert sum(k == 'image' for k, _ in multi) == 3
    assert sum(k == 'image' for k, _ in s1.prompt_parts(q, 'noaerial')) == 2
    single = s1.prompt_parts(q, 'single', 2)
    assert [p for k, p in single if k == 'image'] == ['D:/x/crops/pano_1.jpg']
    assert 'Crop 1: captured 2021-01, camera 3.0 m' in texts(single)


#: the digest frozen in commit 8292305 before any paid call (stage1/requests.json)
FROZEN_PROMPT_SHA256 = 'f3fd9e7bcc4c9ce6a64f0e5afaf8053f8ed5a47050fa99bb2d13ed5691d39ca3'
STAGE1 = REPO_ROOT / 'runs' / 'vancouver' / 'corner_prerater185' / 'stage1'


def test_prompt_digest_is_pinned_to_the_frozen_prompt():
    """An edit to any prompt piece or the schema fails here, re-export or not."""
    assert s1.prompt_sha256() == FROZEN_PROMPT_SHA256
    meta = json.loads((STAGE1 / 'requests.json').read_text(encoding='utf-8'))
    assert meta['prompt_sha256'] == FROZEN_PROMPT_SHA256
    assert meta['kill_arms'] == list(s1.KILL_ARMS)


def test_kill_arms_are_the_pre_registered_four():
    assert s1.KILL_ARMS == ('argon_multi_r1', 'flash_multi', 'argon_single', 'flash_single')
    assert (s1.KILL_MAX_UNITS, s1.KILL_MAX_FLAG) == (2, 0.10)
    assert s1.LIVE_IMAGERY_KEY == 'g243:vancouver:res:n47287760#2'


def test_nearest_view_and_call_keys():
    assert s1.nearest_view([{'dist_m': 4}, {'dist_m': 2}, {'dist_m': 2}]) == 1
    reqs = [req('g243:vancouver:res:n1#0', 'absent'), req('g243:vancouver:res:n2#1', 'absent')]
    assert s1.call_keys(reqs, 'argon_multi_r1') == [r['key'] for r in reqs]
    assert s1.call_keys(reqs, 'flash_single', views='nearest') == [
        'g243:vancouver:res:n1#0@2', 'g243:vancouver:res:n2#1@2']
    assert s1.call_keys(reqs, 'flash_single', views='rest') == [
        'g243:vancouver:res:n1#0@1', 'g243:vancouver:res:n2#1@1']
    assert len(s1.call_keys(reqs, 'argon_single', keys=[reqs[0]['key']])) == 2


def test_smoke_keys_are_seeded():
    reqs = [req(f'g243:vancouver:res:n{i}#0', 'absent') for i in range(50)]
    assert s1.smoke_keys(reqs) == s1.smoke_keys(list(reversed(reqs)))
    assert len(s1.smoke_keys(reqs)) == s1.SMOKE_N


def build(n_absent=20):
    reqs = [req('g243:vancouver:art:n9#0', 'present'), req('g243:vancouver:art:n9#1', 'present'),
            req('g243:vancouver:res:n8#0', 'present'), req('g169:vancouver:res:n7#2', 'present',
                                                            gallery='g169', final='cant_tell')]
    reqs += [req(f'g243:vancouver:res:a{i}#0', 'absent') for i in range(n_absent)]
    return reqs


def test_unit_is_caught_only_when_every_present_corner_is():
    reqs = build()
    ans = {q['key']: 'absent' for q in reqs}
    ans['g243:vancouver:art:n9#0'] = 'present'              # one of two: unit not caught
    ans['g243:vancouver:res:n8#0'] = 'present'
    s = s1.score_arm(reqs, ans)
    assert s['present_blind']['units'] == 3
    assert s['present_blind']['units_caught'] == 1
    assert s['present_blind']['corners_caught'] == 2
    assert s['present_final']['units'] == 2                 # the g169 corner left the final set


def test_flag_rate_counts_present_cant_tell_and_no_answer():
    reqs = build(n_absent=20)
    ans = {q['key']: 'absent' for q in reqs}
    ans['g243:vancouver:res:a0#0'] = 'present'
    ans['g243:vancouver:res:a1#0'] = 'cant_tell'
    ans['g243:vancouver:res:a2#0'] = 'no_answer'
    s = s1.score_arm(reqs, ans)
    assert s['flagged'] == 3 and s['flag_rate'] == pytest.approx(3 / 20)
    assert (s['flag_present'], s['flag_cant_tell'], s['flag_no_answer']) == (1, 1, 1)


def test_absent_set_and_present_set_read_the_blind_verdict_not_the_final():
    reqs = build(n_absent=20)
    # blind can't tell, revised to absent after the reveal: not in the blind absent set
    reqs.append(req('g243:vancouver:res:r1#0', 'cant_tell', final='absent'))
    reqs.append(req('g243:vancouver:res:r3#0', 'cant_tell', final='absent'))
    # blind absent, revised to present: in the absent set, and not a present unit (blind)
    reqs.append(req('g243:vancouver:res:r2#0', 'absent', final='present'))
    ans = {q['key']: 'absent' for q in reqs}
    for k in ('r1', 'r2', 'r3'):
        ans[f'g243:vancouver:res:{k}#0'] = 'present'
    s = s1.score_arm(reqs, ans)
    assert (s['absent'], s['flagged']) == (21, 1)      # reading `final` would give (22, 2)
    assert s['present_blind']['units'] == 3 and s['present_blind']['units_caught'] == 0
    assert s['present_final']['units'] == 3 and s['present_final']['units_caught'] == 1


def test_score_arm_filters_by_gallery_and_stratum():
    reqs = build(n_absent=4)
    ans = {q['key']: 'present' for q in reqs}
    art = s1.score_arm(reqs, ans, 'g243', 'art')
    assert (art['corners'], art['absent'], art['present_blind']['units']) == (2, 0, 1)
    res = s1.score_arm(reqs, ans, 'g243', 'res')
    assert (res['corners'], res['absent'], res['present_blind']['units_caught']) == (5, 4, 1)
    assert s1.score_arm(reqs, ans, 'g169', 'art')['corners'] == 0
    assert s1.stratum(reqs[0]) == 'art'


def test_kind_crosstab_keeps_the_rater_null_kind_apart():
    reqs = [req(f'g243:vancouver:res:k{i}#0', 'absent') for i in range(4)]
    for q, kind in zip(reqs, (None, 'curb_no_ramp', 'no_sidewalk', 'no_sidewalk')):
        q['truth']['blind_kind'] = kind
    resp = [{'call_id': q['key'], 'verdict': 'absent', 'absent_kind': k}
            for q, k in zip(reqs, ('no_sidewalk', 'no_sidewalk', 'no_sidewalk', 'curb_no_ramp'))]
    assert s1.kind_crosstab(reqs, resp, 'flash_multi') == {
        'curb_no_ramp|no_sidewalk': 1, 'no_sidewalk|curb_no_ramp': 1,
        'no_sidewalk|no_sidewalk': 1, 'null|no_sidewalk': 1}
    assert s1.kind_agreement(reqs, resp, 'flash_multi') == {
        'both': 1, 'model_only': 2, 'rater_only': 1}
    # left out: the model did not answer absent; the rater's blind read was not absent
    # (even though the final read is); kept: blind absent, final revised
    extra = [req('g243:vancouver:res:k8#0', 'absent'),
             req('g243:vancouver:res:k9#0', 'cant_tell', final='absent'),
             req('g243:vancouver:res:k7#0', 'absent', final='cant_tell')]
    resp2 = resp + [{'call_id': extra[0]['key'], 'verdict': 'present', 'absent_kind': None},
                    {'call_id': extra[1]['key'], 'verdict': 'absent', 'absent_kind': 'no_sidewalk'},
                    {'call_id': extra[2]['key'], 'verdict': 'absent', 'absent_kind': 'curb_no_ramp'}]
    assert s1.kind_crosstab(reqs + extra, resp2, 'flash_multi') == {
        'curb_no_ramp|no_sidewalk': 1, 'no_sidewalk|curb_no_ramp': 1,
        'no_sidewalk|no_sidewalk': 1, 'null|curb_no_ramp': 1, 'null|no_sidewalk': 1}


def test_no_live_sets_drop_the_live_imagery_corner():
    live = s1.LIVE_IMAGERY_KEY
    reqs = [req(live, 'present'), req(live.replace('#2', '#0'), 'present'),
            req('g243:vancouver:art:n9#0', 'present')]
    sets = s1.present_sets(reqs)
    unit = 'g243:' + live.split(':', 1)[1].split('#')[0]
    for name in ('blind', 'final'):
        assert live in sets[name][unit]
        assert live not in sets[f'{name}_no_live'][unit]
        assert len(sets[f'{name}_no_live']) == 2
    only_live = s1.present_sets([req(live, 'present')])
    assert only_live['blind_no_live'] == {} and only_live['final_no_live'] == {}


def scores_for(units_caught, flag):
    return {'called': 10, 'corners': 10, 'flag_rate': flag,
            'present_blind': {'units_caught': units_caught, 'units': 6}}


def test_kill_rule():
    all_fail = {a: scores_for(2, 0.05) for a in s1.KILL_ARMS}
    assert s1.kill_verdict(all_fail)[0].startswith('KILL')
    one_ok = dict(all_fail, flash_single=scores_for(3, 0.10))   # 10% exactly is not > 10%
    v, per = s1.kill_verdict(one_ok)
    assert v.startswith('NO KILL') and per['flash_single'] == 'pass'
    flagged = dict(all_fail, flash_single=scores_for(6, 0.101))
    assert s1.kill_verdict(flagged)[0].startswith('KILL')
    partial = dict(all_fail)
    partial['argon_single'] = dict(scores_for(6, 0.0), called=9)
    assert s1.kill_verdict(partial)[0].startswith('NOT DECIDED')
    no_absent = dict(all_fail, argon_single=scores_for(6, None))    # no flag rate to judge
    v, per = s1.kill_verdict(no_absent)
    assert v.startswith('NOT DECIDED') and per['argon_single'] == 'incomplete'
    # a subset with too few present units cannot fail every arm into a KILL
    few = {a: dict(scores_for(2, 0.0), present_blind={'units_caught': 2, 'units': 2})
           for a in s1.KILL_ARMS}
    v, per = s1.kill_verdict(few)
    assert v.startswith('NOT DECIDED') and set(per.values()) == {'incomplete'}


def test_arm_answers_reads_the_nearest_crop_for_single_view():
    reqs = [req('g243:vancouver:res:n1#0', 'absent')]
    resp = [{'call_id': 'g243:vancouver:res:n1#0@1', 'verdict': 'present'},
            {'call_id': 'g243:vancouver:res:n1#0@2', 'verdict': 'absent'}]
    assert s1.arm_answers(reqs, resp, 'argon_single') == {'g243:vancouver:res:n1#0': 'absent'}
    resp = [{'call_id': 'g243:vancouver:res:n1#0@2', 'verdict': None}]
    assert s1.arm_answers(reqs, resp, 'argon_single') == {'g243:vancouver:res:n1#0': 'no_answer'}


def test_kappa():
    assert s1.kappa([('a', 'a'), ('b', 'b')]) == pytest.approx(1.0)
    assert s1.kappa([]) is None


def test_to_img_maps_the_bbox_corners():
    a = {'zoom': 20, 'px': 512}
    x0, y0 = s1.world_px(45.6, -122.6, 20)
    a['world_px'] = {'x0': x0, 'x1': x0 + 512, 'y0': y0, 'y1': y0 + 512}
    assert s1.to_img(a, 45.6, -122.6) == pytest.approx((0, 0))
