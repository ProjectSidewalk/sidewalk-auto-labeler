"""Gemini arm of the NoSidewalk study (scripts/nosidewalk_gemini.py): pure logic only.

No network and no google-genai import: the client is a fake with the same `.generate`.
Each test names the bug it exists to catch.
"""
import csv
import gzip
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import nosidewalk_gemini as ng  # noqa: E402

FAR = datetime(2100, 1, 1, tzinfo=timezone.utc)


# --- parsing and the score mapping --------------------------------------------------------

@pytest.mark.parametrize('text,want', [
    ('{"sidewalk": "yes", "confidence": 90}', ('yes', 90.0)),
    ('{"sidewalk": "no", "confidence": 0}', ('no', 0.0)),
    ('{"sidewalk": "cannot_tell", "confidence": 40}', ('cannot_tell', 40.0)),
    ('```json\n{"sidewalk": "no", "confidence": 70}\n```', ('no', 70.0)),
    ('{"sidewalk": "maybe", "confidence": 50}', None),        # label outside the enum
    ('{"sidewalk": "yes", "confidence": 101}', None),         # out of range
    ('{"sidewalk": "yes", "confidence": -1}', None),
    ('{"sidewalk": "yes", "confidence": true}', None),        # bool is not a number here
    ('{"sidewalk": "yes"}', None),
    ('Yes, there is a sidewalk.', None),
    ('', None), (None, None), ('[1, 2]', None),
])
def test_parse_answer(text, want):
    """Kills: a parser that accepts out-of-range or non-enum answers, or reads prose as yes."""
    assert ng.parse_answer(text) == want


def test_score_mapping_and_unobserved_views():
    """Kills: `no` mapped to confidence (inverted), cannot_tell scored as 0.5, and a
    non-STOP finish counted as an answer just because its text parses."""
    assert ng.p_present('yes', 80.0) == pytest.approx(0.8)
    assert ng.p_present('no', 80.0) == pytest.approx(0.2)
    assert ng.p_present('cannot_tell', 80.0) is None
    ok = {'finish_reason': 'STOP', 'text': '{"sidewalk": "no", "confidence": 90}'}
    assert ng.view_record_score(ok) == pytest.approx(0.1)
    assert ng.view_record_score(dict(ok, finish_reason='MAX_TOKENS')) is None
    assert ng.view_record_score(dict(ok, text='not json')) is None
    assert ng.view_record_score(None) is None


def test_call_cost_bills_thinking_as_output():
    """Kills: thinking tokens left out of the cost (they dominate Neon's output)."""
    assert ng.call_cost('gemini-4-neon', 1_000_000, 0, 1_000_000) == pytest.approx(18.0)


def test_cache_key_covers_model_and_output_cap(tmp_path, monkeypatch):
    """Kills: a cache key that ignores the model, or the output cap (D1 says the 8,192-token
    smoke answers were not reused at 16,384)."""
    a = ng.cache_path(tmp_path, 'gemini-4-neon', 'p1', 'v')
    assert a != ng.cache_path(tmp_path, 'gemini-3.8-flash', 'p1', 'v')
    monkeypatch.setattr(ng, 'MAX_OUTPUT_TOKENS', 8192)
    assert a != ng.cache_path(tmp_path, 'gemini-4-neon', 'p1', 'v')


def test_faces_pool_like_the_segmentation_arm():
    """Kills: Gemini faces pooled differently from #201 (q75, >= 2 observed views), or an
    unobserved view counted toward the minimum."""
    rows = [{'face_uid': 'seattle:1:left', 'p_present': x} for x in (0.1, 0.1, 0.9, None)]
    rows += [{'face_uid': 'seattle:2:left', 'p_present': x} for x in (0.9, None, None)]
    rows += [{'face_uid': 'seattle:3:left', 'p_present': x} for x in (0.2, 0.4, None)]
    fs = ng.face_scores(rows)
    assert fs['seattle:3:left']['score'] == pytest.approx(0.35)  # exactly 2 observed is enough
    assert fs['seattle:1:left']['score'] == pytest.approx(0.5)   # numpy q75 of 0.1, 0.1, 0.9
    assert fs['seattle:1:left']['n_observed'] == 3
    assert fs['seattle:2:left']['score'] is None


# --- guards -----------------------------------------------------------------------------------

def test_budget_guard_counts_in_flight_calls():
    """Kills: a guard that checks only settled spend, letting 4 concurrent worst-case calls
    overrun the cap."""
    g = ng.Guard(budget=1.0, deadline=FAR)
    r1 = g.reserve(0.3)
    g.reserve(0.3)
    g.reserve(0.3)
    with pytest.raises(ng.BudgetRefused):
        g.reserve(0.3)
    g.settle(r1, 0.01)       # the call was cheap: its unused reservation is freed
    g.reserve(0.3)
    assert g.spent == pytest.approx(0.01)


def test_deadline_guard_refuses_before_any_call(tmp_path):
    """Kills: a deadline checked only at leg start (or after the call), so calls keep
    starting past the deadline."""
    views, client = _setup(tmp_path, n=3)
    past = ng.DEADLINE_UTC + timedelta(seconds=1)
    d = dict(_dirs(tmp_path), deadline=ng.DEADLINE_UTC)
    s = ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=10.0, now=lambda: past, **d)
    assert client.calls == 0
    assert s['status'] == 'deadline'


def test_budget_refusal_stops_the_leg(tmp_path):
    """Kills: a leg that ignores its budget once spend is near the cap."""
    views, client = _setup(tmp_path, n=5)
    wc = ng.worst_case_cost('gemini-3.8-flash')
    s = ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=wc + 0.0004, concurrency=1,
                   **_dirs(tmp_path))
    assert s['status'] == 'budget'
    assert client.calls == 1


def test_global_cap_counts_earlier_legs(tmp_path):
    """Kills: a per-leg budget that forgets what earlier legs already spent."""
    views, client = _setup(tmp_path, n=2)
    ng.append_ledger(tmp_path / 'ledger.jsonl', {'kind': 'chunk', 'est_cost_usd': 249.99})
    ng.append_ledger(tmp_path / 'ledger.jsonl',
                     {'kind': 'leg_summary', 'est_cost_usd': 249.99})   # not double counted
    s = ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=100.0, **_dirs(tmp_path))
    assert s['status'] == 'budget' and client.calls == 0


# --- the cache, rate limits, failures -------------------------------------------------------

def test_cache_hit_makes_no_client_call(tmp_path):
    """Kills: a re-run that re-bills cached views, or a cache key that ignores the prompt."""
    views, client = _setup(tmp_path, n=3)
    s1 = ng.run_leg(views, 'flash', 'p1', client, leg='a', budget=10.0, **_dirs(tmp_path))
    assert client.calls == 3 and s1['billed'] == 3
    s2 = ng.run_leg(views, 'flash', 'p1', client, leg='a', budget=10.0, **_dirs(tmp_path))
    assert client.calls == 3 and s2['cache_hits'] == 3 and s2['billed'] == 0
    ng.run_leg(views, 'flash', 'p2', client, leg='b', budget=10.0, **_dirs(tmp_path))
    assert client.calls == 6


def test_rate_limits_back_off_and_are_not_failures(tmp_path):
    """Kills: a 429 counted as a real failure (tripping the 2% stop) or never retried."""
    views, _ = _setup(tmp_path, n=2)
    client = FakeClient(rate_limit_first=3)
    slept = []
    s = ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=10.0, concurrency=1,
                   sleep=slept.append, **_dirs(tmp_path))
    assert s['status'] == 'ok' and s['failures'] == 0 and s['billed'] == 2
    assert s['rate_limited'] == 3 and len(slept) == 3
    assert s['concurrency_halvings'] == []          # limit 1 cannot halve


def test_limiter_halves_on_sustained_rate_limits():
    lim = ng.Limiter(4, now=lambda: 0.0)
    for _ in range(ng.RATE_LIMIT_HALVE_AFTER):
        lim.on_rate_limit()
    assert lim.limit == 2


def test_real_failures_above_two_percent_fail_the_leg(tmp_path):
    """Kills: failures swallowed silently; and failed views must stay uncached (retryable)."""
    views, _ = _setup(tmp_path, n=4)
    client = FakeClient(fail_ids={views[0]['view_id']})
    s = ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=10.0, **_dirs(tmp_path))
    assert s['status'] == 'failures' and s['failures'] == 1
    assert not ng.cache_path(tmp_path / 'cache', 'gemini-3.8-flash', 'p1',
                             views[0]['view_id']).exists()


def test_failed_call_releases_its_budget_reservation(tmp_path):
    """Kills: a failed call whose worst-case reservation is never released, which would
    starve the rest of the leg."""
    views, _ = _setup(tmp_path, n=2)
    client = FakeClient(fail_ids={views[0]['view_id']})
    wc = ng.worst_case_cost('gemini-3.8-flash')
    s = ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=wc + 0.0004, concurrency=1,
                   **_dirs(tmp_path))
    assert s['billed'] == 1 and s['failures'] == 1 and s['status'] == 'failures'


def test_ledger_rows_per_chunk_sum_to_the_leg(tmp_path):
    """Kills: a ledger written only at leg end (a kill loses everything) or chunk rows that
    do not add up to the summary."""
    views, client = _setup(tmp_path, n=5)
    s = ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=10.0, chunk=2,
                   **_dirs(tmp_path))
    rows = ng.read_ledger(tmp_path / 'ledger.jsonl')
    chunks = [r for r in rows if r['kind'] == 'chunk']
    assert [r['n_calls'] for r in chunks] == [2, 2, 1]
    assert ng.ledger_spent(rows) == pytest.approx(s['est_cost_usd'], abs=1e-6)
    assert all(r['view_list_sha256'] == s['view_list_sha256'] for r in chunks)
    assert chunks[0]['thoughts_tokens'] == 2 * FakeClient.THOUGHTS


def test_jpeg_bytes_are_sent_unchanged(tmp_path):
    """Kills: a client path that re-encodes or resizes the view."""
    views, client = _setup(tmp_path, n=1)
    ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=10.0, **_dirs(tmp_path))
    assert client.seen[views[0]['view_id']] == (tmp_path / 'views' /
                                                f"{views[0]['view_id']}.jpg").read_bytes()


# --- dev choice and the comparison rule --------------------------------------------------------

def test_dev_choice_uses_faces_every_config_observes():
    """Kills: picking on each config's own observed faces, where abstaining on hard faces
    wins. On the 4 faces both observe, `honest` is perfect (AUC 1.0) and `abstain` is not
    (0.75); on own faces `abstain` looks better (0.75 vs 0.444) because it skipped f4 and f5,
    which `honest` gets wrong. Fixture from review 1 of PR 203."""
    dev = [{'face_uid': f'f{i}', 'truth2': t, 'weight': 1.0, 'stratum': 'A'}
           for i, t in enumerate(['none', 'none', 'present', 'present', 'none', 'present'])]
    honest = {'f0': .1, 'f1': .2, 'f2': .8, 'f3': .9, 'f4': .95, 'f5': .05}
    abstain = {'f0': .1, 'f1': .85, 'f2': .8, 'f3': .9, 'f4': None, 'f5': None}
    best, table, n_common = ng.choose_config(dev, {'honest': honest, 'abstain': abstain})
    assert n_common == 4
    assert table['abstain']['own_auc_w'] > table['honest']['own_auc_w']    # the trap is real
    assert best == 'honest'
    assert table['abstain']['coverage'] == pytest.approx(4 / 6)


@pytest.mark.parametrize('disc,auc,want', [
    ([0.01, 0.2], [-0.019, 0.1], 'BETTER'),
    ([0.01, 0.2], [-0.021, 0.1], 'NOT SHOWN'),     # AUC non-inferiority margin fails
    ([0.0, 0.2], [0.0, 0.1], 'NOT SHOWN'),         # CI touching 0 is not above it
    ([-0.2, -0.001], [0.0, 0.1], 'WORSE'),
    ([-0.2, 0.0], [0.0, 0.1], 'NOT SHOWN'),
    (None, None, 'NOT SHOWN'),
])
def test_comparison_rule(disc, auc, want):
    assert ng.comparison_verdict(disc, auc) == want


# --- byte-stable artifacts ----------------------------------------------------------------------

def test_artifacts_are_byte_stable(tmp_path):
    """Kills: CRLF on Windows, unrounded floats, and a gzip header carrying the write time.
    Asserts on read_bytes(), never on splitlines()."""
    ng.write_csv(tmp_path / 'a.csv', [{'x': 1 / 3, 'y': 'a'}], ['x', 'y'])
    assert (tmp_path / 'a.csv').read_bytes() == b'x,y\n0.333333,a\n'
    ng.write_json(tmp_path / 'a.json', {'b': [2 / 3], 'a': 1})
    assert (tmp_path / 'a.json').read_bytes() == b'{\n "a": 1,\n "b": [\n  0.666667\n ]\n}\n'
    ng.write_gzip_text(tmp_path / 'a.gz', 'hello\n')
    b1 = (tmp_path / 'a.gz').read_bytes()
    assert b1[4:8] == b'\x00\x00\x00\x00'            # mtime field
    ng.write_gzip_text(tmp_path / 'b.gz', 'hello\n')
    assert (tmp_path / 'b.gz').read_bytes() == b1
    assert gzip.decompress(b1) == b'hello\n'


def test_committed_artifacts_are_lf_and_rounded():
    """Kills: a hand-edited or older-writer artifact (CRLF, or more digits than the writer
    rounds to), which would break the byte-for-byte re-score claim in the doc."""
    import re
    d = ng.DATA_DIR
    for name in ('metrics.json', 'dev_choice.json', 'face_scores.csv'):
        p = d / name
        if not p.exists():
            pytest.skip('results not committed yet')
        raw = p.read_bytes()
        assert b'\r' not in raw, name
        assert not re.search(rb'\d\.\d{7,}', raw), name


def test_answers_csv_round_trips(tmp_path):
    views, client = _setup(tmp_path, n=2)
    ng.run_leg(views, 'flash', 'p1', client, leg='t', budget=10.0, **_dirs(tmp_path))
    rows = ng.answers_rows(views, 'flash', 'p1', cache_dir=tmp_path / 'cache')
    ng.write_csv(tmp_path / 'ans.csv', rows, ng.ANSWER_FIELDS)
    raw = (tmp_path / 'ans.csv').read_bytes()
    assert b'\r' not in raw
    assert [r['p_present'] for r in rows] == [pytest.approx(0.25)] * 2


def test_shards_partition_the_view_list():
    """Kills: overlapping or missing shards (a view billed twice, or never run)."""
    views = [{'view_id': f'v{i:02d}'} for i in range(11)]
    parts = [ng.shard(views, k, 3) for k in range(3)]
    ids = [v['view_id'] for p in parts for v in p]
    assert sorted(ids) == [v['view_id'] for v in views]


def test_prompts_frozen():
    """Kills: a silent prompt edit after the pre-registration (the shas are in the doc)."""
    assert ng.prompt_sha('p1') == PROMPT_SHA['p1']
    assert ng.prompt_sha('p2') == PROMPT_SHA['p2']
    assert ng.PROMPTS['p2'].startswith(ng.P1)


PROMPT_SHA = {
    'p1': 'b6e9c757cf43a874dce5a3d4488f11033bd0ef900d8e26982711d228e27e72ab',
    'p2': 'f8dd6f8162222568ecf600ddeb7c541a43ad6d1c8d723d8eadeec5757cbbfd7d',
}


# --- helpers ----------------------------------------------------------------------------------

class RateLimited(Exception):
    code = 429


class FakeClient:
    THOUGHTS = 50

    def __init__(self, rate_limit_first=0, fail_ids=()):
        self.calls = 0
        self.rate_limit_left = rate_limit_first
        self.fail_ids = set(fail_ids)
        self.seen = {}

    def generate(self, model_id, image_bytes, prompt, labels):
        assert labels['experiment'] == ng.EXPERIMENT_LABEL
        if self.rate_limit_left:
            self.rate_limit_left -= 1
            raise RateLimited('429 RESOURCE_EXHAUSTED')
        vid = image_bytes.decode()[len('JPEG:'):]
        if vid in self.fail_ids:
            raise ConnectionError('dropped')
        self.calls += 1
        self.seen[vid] = image_bytes
        return {'text': '{"sidewalk": "no", "confidence": 75}', 'finish_reason': 'STOP',
                'prompt_tokens': 1000, 'candidates_tokens': 10,
                'thoughts_tokens': self.THOUGHTS, 'model_version': 'fake'}


def _setup(tmp_path, n):
    (tmp_path / 'views').mkdir(exist_ok=True)
    views = []
    for i in range(n):
        vid = f'gsv_p{i}_1_left'
        (tmp_path / 'views' / f'{vid}.jpg').write_bytes(f'JPEG:{vid}'.encode())
        views.append({'view_id': vid, 'face_uid': f'seattle:{i}:left', 'pano_id': f'p{i}',
                      'street_edge_id': str(i), 'street_side': 'left'})
    return views, FakeClient()


def _dirs(tmp_path):
    return {'cache_dir': tmp_path / 'cache', 'ledger_path': tmp_path / 'ledger.jsonl',
            'views_dir': tmp_path / 'views', 'log': lambda *_: None,
            'deadline': FAR}   # the real deadline would fail these tests once it passes


# --- the committed results regenerate byte for byte (choose + score, real data) ---------------

class _Boot:
    n_boot = 2000


def _committed(tmp_path, monkeypatch, dev_choice=False):
    """Copy the committed answers (and dev_choice.json) to tmp_path and point DATA_DIR there."""
    src = ng.DATA_DIR
    assert (src / 'metrics.json').exists(), 'committed results missing'
    for p in src.glob('answers_*.csv'):
        shutil.copy(p, tmp_path / p.name)
    if dev_choice:
        shutil.copy(src / 'dev_choice.json', tmp_path / 'dev_choice.json')
    monkeypatch.setattr(ng, 'DATA_DIR', tmp_path)
    return src


def test_choose_and_score_regenerate_the_committed_files(tmp_path, monkeypatch, capsys):
    """Kills changes that move a committed number: the dev choice, tau, the paired set, the
    swap null, the discordant AUC, the difference signs, the `<=` at tau. It cannot see code
    paths the committed run never takes (a P2 primary, a tie that only a float path creates);
    the tests below cover those. Runs the full 2,000-rep bootstrap (about 15 s)."""
    src = _committed(tmp_path, monkeypatch)
    ng.cmd_choose(None)
    assert (tmp_path / 'dev_choice.json').read_bytes() == (src / 'dev_choice.json').read_bytes()

    ng.cmd_score(_Boot)
    for name in ('metrics.json', 'face_scores.csv'):
        assert (tmp_path / name).read_bytes() == (src / name).read_bytes(), name


def test_views_split_dev_and_test_and_smoke_stays_on_dev():
    """Kills: smoke drawn from test views, or a view list that ignores the split (either
    would put test-view calls before the pre-registration)."""
    dev = {v['view_id'] for v in ng.view_list('dev')}
    test = {v['view_id'] for v in ng.view_list('test')}
    assert (len(dev), len(test)) == (426, 2367)
    assert not dev & test
    smoke = {v['view_id'] for v in ng.smoke_views(4)}
    assert len(smoke) == 4 and smoke <= dev


def _f(uid, truth2, stratum, weight):
    return {'face_uid': uid, 'truth2': truth2, 'weight': weight, 'stratum': stratum}


@pytest.mark.parametrize('better, worse, better_first', [
    ('b_better_disc', 'z_worse_disc', True),
    ('b_better_disc', 'z_worse_disc', False),   # kills: first listed wins
    ('z_better_disc', 'b_worse_disc', True)])   # kills: smaller name wins
def test_dev_tie_break_is_discordant_auc(better, worse, better_first):
    """Kills: dropping the tie-break, so that the choice falls to the name or to the order.
    Both configs have weighted AUC 1.0 on the pooled faces; only `better` also separates the
    two stratum-D faces, so it must win whatever its name and position."""
    dev = [_f('a0', 'none', 'A', 1.0), _f('p0', 'present', 'P', 1.0),
           _f('d0', 'none', 'D', 0.0), _f('d1', 'present', 'D', 0.0)]
    good = {'a0': 0.1, 'p0': 0.9, 'd0': 0.2, 'd1': 0.8}
    bad = {'a0': 0.1, 'p0': 0.9, 'd0': 0.8, 'd1': 0.2}
    configs = {better: good, worse: bad} if better_first else {worse: bad, better: good}
    best, table, _ = ng.choose_config(dev, configs)
    assert table[better]['common_auc_w'] == table[worse]['common_auc_w']
    assert best == better


@pytest.mark.parametrize('names', [('b_auc', 'z_disc'), ('z_auc', 'b_disc')])
def test_dev_choice_ranks_weighted_auc_before_discordant_auc(names):
    """Kills: ranking on discordant AUC first. `auc` has the higher weighted AUC and the lower
    discordant AUC, so the pre-registered order picks it."""
    auc, disc = names
    dev = [_f('a0', 'none', 'A', 1.0), _f('a1', 'none', 'A', 1.0),
           _f('p0', 'present', 'P', 1.0), _f('p1', 'present', 'P', 1.0),
           _f('d0', 'none', 'D', 0.0), _f('d1', 'present', 'D', 0.0)]
    configs = {auc: {'a0': .1, 'a1': .2, 'p0': .8, 'p1': .9, 'd0': .9, 'd1': .1},
               disc: {'a0': .1, 'a1': .85, 'p0': .8, 'p1': .9, 'd0': .1, 'd1': .9}}
    best, t, _ = ng.choose_config(dev, configs)
    assert t[auc]['common_auc_w'] > t[disc]['common_auc_w']
    assert t[auc]['common_disc_auc'] < t[disc]['common_disc_auc']
    assert best == auc


def test_dev_tie_break_uses_common_faces_not_own_faces():
    """Kills: breaking the weighted-AUC tie on each config's own-face discordant AUC.
    `z_common` separates the common discordant faces better (0.75 vs 0.5); `b_own` also observes
    four more discordant faces that it ranks perfectly, which lifts its own-face AUC above."""
    dev = [_f('a0', 'none', 'A', 1.0), _f('p0', 'present', 'P', 1.0),
           _f('n0', 'none', 'D', 0.0), _f('n1', 'none', 'D', 0.0),
           _f('q0', 'present', 'D', 0.0), _f('q1', 'present', 'D', 0.0),
           _f('n2', 'none', 'D', 0.0), _f('n3', 'none', 'D', 0.0),
           _f('q2', 'present', 'D', 0.0), _f('q3', 'present', 'D', 0.0)]
    common = {'z_common': {'a0': .1, 'p0': .9, 'n0': .1, 'n1': .3, 'q0': .2, 'q1': .9},
              'b_own': {'a0': .1, 'p0': .9, 'n0': .6, 'n1': .7, 'q0': .5, 'q1': .9,
                        'n2': .01, 'n3': .02, 'q2': .99, 'q3': .98}}
    best, t, _ = ng.choose_config(dev, common)
    assert t['z_common']['common_auc_w'] == t['b_own']['common_auc_w']
    assert t['z_common']['common_disc_auc'] > t['b_own']['common_disc_auc']
    assert t['z_common']['own_disc_auc'] < t['b_own']['own_disc_auc']
    assert best == 'z_common'


def test_exploratory_label_only_for_a_p2_better():
    assert ng.comparison_label('BETTER', True) == 'BETTER (exploratory: P2 won dev)'
    assert ng.comparison_label('BETTER', False) == 'BETTER'
    assert ng.comparison_label('NOT SHOWN', True) == 'NOT SHOWN'


def test_a_tie_at_tau_is_absent_whatever_the_float_path():
    """Kills: the side of tau a tied face falls on depending on a CSV round trip. Views that
    say `no` at 98 give 1 - 0.98 = 0.020000000000000018 straight from the model."""
    raw = [{'face_uid': 'seattle:1:left', 'p_present': ng.p_present('no', 98.0)}] * 4
    via_csv = [{'face_uid': 'seattle:1:left', 'p_present': 0.02}] * 4
    s_raw = ng.face_scores(raw)['seattle:1:left']['score']
    s_csv = ng.face_scores(via_csv)['seattle:1:left']['score']
    assert s_raw > 0.02                                   # the float path really differs
    assert ng.absent(s_raw, 0.02) and ng.absent(s_csv, 0.02)
    assert not ng.absent(0.020001, 0.02)


def test_partial_leg_is_refused():
    """Kills: scoring a leg with uncached views silently, with fewer views per face."""
    rows = [{'view_id': v['view_id']} for v in ng.view_list('dev')][:-1]
    with pytest.raises(SystemExit):
        ng.check_complete(rows, 'dev', 'x')
    ng.check_complete(rows + [{'view_id': ng.view_list('dev')[-1]['view_id']}], 'dev', 'x')


def test_gem_block_counts_a_tie_at_tau_as_absent():
    """Kills: gem_block deciding `absent` with a raw `<=` (a view `no` at 98 pools to
    0.020000000000000018, above tau 0.02 by float noise only)."""
    rows = [{'s': 1 - 98 / 100, 'truth2': 'none', 'weight': 1.0, 'stratum': 'A'},
            {'s': 0.9, 'truth2': 'present', 'weight': 1.0, 'stratum': 'P'}]
    m = ng.gem_block(rows, 's', 0.02)
    assert (m['precision'], m['recall']) == (1.0, 1.0)


def test_score_decides_every_gemini_tie_through_absent(tmp_path, monkeypatch):
    """Kills: any Gemini path in cmd_score deciding `absent` with a raw `<=` (gem_block, the
    paired rows, the cross errors, the second-model arm, the slices). Every pooled score is
    raised by 4e-7, under the 6-decimal rounding: absent() still counts the 3 Neon and 92 Flash
    ties as absent, and a raw `<=` would not. Ranks do not change, so every committed number
    must come back. Runs the full 2,000-rep bootstrap (about 15 s)."""
    src = _committed(tmp_path, monkeypatch, dev_choice=True)
    pool = ng.face_scores
    monkeypatch.setattr(ng, 'face_scores', lambda rows: {
        fu: dict(f, score=None if f['score'] is None else f['score'] + 4e-7)
        for fu, f in pool(rows).items()})
    ng.cmd_score(_Boot)
    assert (tmp_path / 'face_scores.csv').read_bytes() == (src / 'face_scores.csv').read_bytes()
    got, want = (json.loads((d / 'metrics.json').read_text(encoding='utf-8'))
                 for d in (tmp_path, src))
    for m in (got, want):   # counts raw floats, which the nudge can merge (see the doc's Ties)
        m['reported']['gemini_ties'].pop('distinct_face_scores')
    assert got == want


def test_a_p2_dev_win_labels_the_comparison_exploratory(tmp_path, monkeypatch):
    """Kills: cmd_choose never setting `exploratory_if_better`, or cmd_score not passing it
    to comparison_label. The committed run has P1 primary, so a P2 win is forced here."""
    src = _committed(tmp_path, monkeypatch)
    choose = ng.choose_config
    monkeypatch.setattr(ng, 'choose_config',
                        lambda dev, configs: ('neon/p2',) + choose(dev, configs)[1:])
    ng.cmd_choose(None)
    choice = json.loads((tmp_path / 'dev_choice.json').read_text(encoding='utf-8'))
    assert (choice['primary'], choice['exploratory_if_better']) == ('neon/p2', True)
    shutil.copy(src / 'answers_neon_p1_test.csv', tmp_path / 'answers_neon_p2_test.csv')
    monkeypatch.setattr(ng, 'comparison_verdict', lambda disc, auc: 'BETTER')

    class FewReps:
        n_boot = 20
    ng.cmd_score(FewReps)
    metrics = json.loads((tmp_path / 'metrics.json').read_text(encoding='utf-8'))
    assert metrics['comparison'] == 'BETTER (exploratory: P2 won dev)'


def _damage(path, how):
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if how == 'drop':
        rows = rows[:-1]
    elif how == 'extra':
        rows.append(dict(rows[-1], view_id=rows[-1]['view_id'] + '_extra'))
    else:
        rows.append(dict(rows[-1]))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize('how', ['drop', 'extra', 'duplicate'])
def test_choose_and_score_refuse_an_incomplete_leg(tmp_path, monkeypatch, how):
    """Kills: dropping the check_complete call from cmd_choose or from cmd_score, or a check
    that accepts unexpected or duplicated views (a duplicate gives its face an extra view)."""
    src = _committed(tmp_path, monkeypatch, dev_choice=True)
    _damage(tmp_path / 'answers_flash_p2_dev.csv', how)
    with pytest.raises(SystemExit, match='flash/p2'):
        ng.cmd_choose(None)
    shutil.copy(src / 'answers_flash_p2_dev.csv', tmp_path / 'answers_flash_p2_dev.csv')
    _damage(tmp_path / 'answers_neon_p1_test.csv', how)
    with pytest.raises(SystemExit, match='neon/p1'):
        ng.cmd_score(_Boot)


def test_score_refuses_a_missing_primary_leg(tmp_path, monkeypatch):
    """Kills: scoring with no primary test answers, which reported STOP / NOT SHOWN."""
    _committed(tmp_path, monkeypatch, dev_choice=True)
    (tmp_path / 'answers_neon_p1_test.csv').unlink()
    with pytest.raises(SystemExit, match='answers_neon_p1_test.csv'):
        ng.cmd_score(_Boot)


# --- `ledger` copies this PR's legs only (PR 205 review 2, N2) ---------------------------------

def _ledger_dir(tmp_path):
    ld = tmp_path / 'ledger'
    ld.mkdir()
    (ld / 'dev-neon-p1.jsonl').write_text('{"kind": "chunk", "est_cost_usd": 1.0}\n',
                                          encoding='utf-8', newline='')
    (ld / 'test-neon-p1-s0.jsonl').write_text('{"kind": "chunk", "est_cost_usd": 2.0}\n',
                                              encoding='utf-8', newline='')
    return ld


def test_ledger_ignores_the_other_side_legs(tmp_path, monkeypatch):
    """Kills: `ledger` sweeping a later study's per-leg files (the other-side legs of PR 205,
    `test-other-*.jsonl`) into this PR's committed usage_ledger.jsonl."""
    ld = _ledger_dir(tmp_path)
    out = tmp_path / 'out'
    monkeypatch.setattr(ng, 'LEDGER_DIR', ld)
    monkeypatch.setattr(ng, 'DATA_DIR', out)
    ng.cmd_ledger(None)
    before = (out / 'usage_ledger.jsonl').read_bytes()
    assert before.count(b'\n') == 2
    (ld / 'test-other-x.jsonl').write_text('{"kind": "chunk", "est_cost_usd": 9.0}\n',
                                           encoding='utf-8', newline='')
    ng.cmd_ledger(None)
    assert (out / 'usage_ledger.jsonl').read_bytes() == before


def test_global_cap_still_counts_the_other_side_legs(tmp_path):
    """Kills: the exclusion leaking into the spend cap, which must count every leg on disk."""
    ld = _ledger_dir(tmp_path)
    (ld / 'test-other-x.jsonl').write_text('{"kind": "chunk", "est_cost_usd": 9.0}\n',
                                           encoding='utf-8', newline='')
    assert ng.ledger_spent(ng.read_ledger_dir(ld)) == pytest.approx(12.0)
