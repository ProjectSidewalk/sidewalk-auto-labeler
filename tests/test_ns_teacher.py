"""NoSidewalk teacher batch (scripts/ns_teacher.py, scripts/ns_teacher_render.py): pure logic only.

Each test names the bug it exists to catch.
"""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ns_teacher as nt  # noqa: E402
import ns_teacher_render as ntr  # noqa: E402


def test_split_is_per_street_deterministic_and_keyed_on_city():
    """Catches a split that depends on the view (a street in two splits), on run order, or on
    the street id alone (PS street ids are per city)."""
    assert nt.split_for('seattle-wa', 186) == nt.split_for('seattle-wa', '186')
    h = hashlib.sha256(b'ns-teacher-220:seattle-wa:186').hexdigest()
    u = int(h[:8], 16) / 2 ** 32
    assert nt.split_for('seattle-wa', 186) == ('train' if u < 0.8 else 'val' if u < 0.9 else 'test')
    differ = sum(nt.split_for('seattle-wa', e) != nt.split_for('laurens-ia', e) for e in range(2000))
    assert differ > 300


def test_split_proportions():
    """Catches a wrong threshold order (e.g. test getting 80%)."""
    from collections import Counter
    c = Counter(nt.split_for('x', e) for e in range(20000))
    assert abs(c['train'] / 20000 - 0.8) < 0.02
    assert abs(c['val'] / 20000 - 0.1) < 0.01
    assert abs(c['test'] / 20000 - 0.1) < 0.01


def test_city_quotas_cap_and_total():
    """Catches a big city taking over the batch, or quotas summing past the target."""
    q = nt.city_quotas({'big': 100000, 'mid': 5000, 'small': 300}, 20000)
    assert q['small'] == 300
    assert q['big'] <= 0.25 * 20000 and q['mid'] <= 0.25 * 20000
    assert sum(q.values()) <= 20000
    assert nt.city_quotas({'a': 10, 'b': 20}, 1000) == {'a': 10, 'b': 20}


def test_us_cities_excludes_held_out_and_foreign():
    """Catches the held-out test city, Rio Linda or a non-US city leaking into the batch."""
    cj = {'cities': [{'city_id': c, 'country_id': k} for c, k in (
        ('columbia-sc', 'usa'), ('rio-linda-ca', 'usa'), ('worcester-ma', 'usa'),
        ('validation-study', 'usa'), ('seattle-wa', 'usa'), ('zurich-infra3d', 'switzerland'),
        ('taipei', 'taiwan'), ('burnaby', 'canada'))]}
    assert nt.us_cities(cj) == ['seattle-wa']


def test_truncated_store_file_detection():
    """Catches a 13312 x 6656 store file read as a whole sphere (PR 231's mis-framed views) or a
    file of another size padded as if it were 13/16."""
    assert ntr.source_kind((13312, 6656), (16384, 8192)) == 'padded'
    assert ntr.source_kind((16384, 8192), (16384, 8192)) == 'full'
    assert ntr.source_kind((13312, 6656), (13312, 6656)) == 'full'
    assert ntr.source_kind((8192, 4096), (16384, 8192)) == 'other_size'
    assert ntr.source_kind((13312, 6656), (16384, 8191)) == 'other_size'


def test_only_the_one_truncated_size_is_padded():
    """Catches any 13:16 size pair read as truncated (review 1, S3). 6656 x 3328 is also the full
    size of an older pano one zoom level down, so padding it into 8192 x 4096 would be a guess."""
    assert ntr.source_kind((6656, 3328), (8192, 4096)) == 'other_size'
    assert ntr.source_kind((3328, 1664), (4096, 2048)) == 'other_size'
    assert ntr.padded_frame_size(6656, 3328) is None
    assert ntr.padded_frame_size(13312, 6656) == (16384, 8192)


def test_view_black_fraction_geometry():
    """Catches the missing region placed on the wrong side or the pitch sign flipped: the nadir
    cut costs every view about 14%; the missing columns are 112.5-180 deg right of the centre."""
    assert abs(ntr.view_black_fraction(0.0) - 0.14) < 0.01
    assert abs(ntr.view_black_fraction(270.0) - 0.14) < 0.01      # left: present columns
    assert ntr.view_black_fraction(146.25) > 0.6                    # centre of the missing band
    assert ntr.view_black_fraction(90.0) > ntr.view_black_fraction(0.0)


def test_usd_per_view_uses_measured_batch_rows_only():
    """Catches estimates or submit rows counted as spend."""
    rows = [{'kind': 'batch_submitted', 'usd': 0.0, 'estimate_usd': 5.0},
            {'kind': 'batch', 'usd': 1.0, 'n_succeeded': 500},
            {'kind': 'batch', 'usd': 1.0, 'n_succeeded': 500}]
    assert nt.usd_per_view(rows) == 2.0 / 1000
    assert nt.usd_per_view([]) is None


def test_teacher_view_id_carries_city():
    assert nt.teacher_view_id('seattle-wa', 'abc', 12, 'left') == 'seattle-wa__gsv_abc_12_left'


def test_custom_id_fits_the_batches_api():
    """Catches a long city + pano id + street id going over the API's 64-character custom_id."""
    import re
    v = 'west-chester-pa__gsv_' + 'A' * 22 + '_1234567_right'
    c = nt.custom_id(v)
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,64}', c) and c == nt.custom_id(v)
    assert c != nt.custom_id(v.replace('right', 'left'))


# --- collect (review 1, S2 and S4) ----------------------------------------------------------

def _fake_batch_env(tmp_path, monkeypatch, results):
    """A run dir and ledger under tmp_path, a fake Batches client returning ``results``
    [(custom_id, result type)], and a stub record builder (no API, no key)."""
    from types import SimpleNamespace
    monkeypatch.setattr(nt, 'RUNS', {'main': {'dir': tmp_path / 'main'}})
    monkeypatch.setattr(nt, 'LEDGER', tmp_path / 'ledger.jsonl')

    def fake_record(message, view_id, **kw):
        return {'view_id': view_id, 'answer_of': message, 'input_tokens': 100,
                'cache_creation_input_tokens': 0, 'cache_read_input_tokens': 0,
                'output_tokens': 10, 'usd': 0.25}
    monkeypatch.setattr(nt.nc, 'record_from_message', fake_record)
    res = [SimpleNamespace(custom_id=c, result=SimpleNamespace(type=t, message=f'msg-{c}'))
           for c, t in results]
    return SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(
        results=lambda batch_id: iter(res))))


def test_collect_files_each_answer_under_its_own_view(tmp_path, monkeypatch):
    """Catches results mapped to the wrong view (e.g. all to the batch's first view, M8)."""
    import json
    vids = ['seattle-wa__gsv_a_1_left', 'seattle-wa__gsv_a_1_right', 'knox-tn__gsv_b_2_left']
    client = _fake_batch_env(tmp_path, monkeypatch, [(nt.custom_id(v), 'succeeded') for v in vids])
    b = {'id': 'msgbatch_x', 'n': 3, 'view_ids': vids}
    nt.collect(client, 'main', b)
    for v in vids:
        rec = json.loads(nt.cache_path('main', v).read_text(encoding='utf-8'))
        assert rec['view_id'] == v and rec['answer_of'] == f'msg-{nt.custom_id(v)}'
    assert b['collected'] and b['not_succeeded'] == []


def test_collect_counts_and_resends_errored_and_expired(tmp_path, monkeypatch, capsys):
    """Catches an errored or expired request that is marked sent and never re-sent (S4)."""
    vids = ['c__gsv_a_1_left', 'c__gsv_a_1_right', 'c__gsv_b_2_left', 'c__gsv_b_2_right']
    client = _fake_batch_env(tmp_path, monkeypatch, [
        (nt.custom_id(vids[0]), 'succeeded'), (nt.custom_id(vids[1]), 'errored'),
        (nt.custom_id(vids[2]), 'expired')])                  # vids[3]: no result line at all
    b = {'id': 'msgbatch_y', 'n': 4, 'view_ids': vids}
    state = {'batches': [b, {'id': 'msgbatch_z', 'n': 1, 'view_ids': ['c__gsv_q_9_left']}]}
    nt.collect(client, 'main', b)
    assert b['not_succeeded'] == sorted(vids[1:])
    assert 'NOT SUCCEEDED: 3' in capsys.readouterr().out
    (row,) = nt.read_ledger()
    assert row['n_succeeded'] == 1 and row['results'] == {'succeeded': 1, 'errored': 1, 'expired': 1,
                                                   'no_result': 1}
    # only the uncollected batch blocks a re-send; the three unanswered views are sendable again
    assert nt.in_flight_view_ids(state) == {'c__gsv_q_9_left'}
    assert nt.unanswered_sent_view_ids(state, {vids[0]}) == sorted(vids[1:])


def test_collect_never_double_counts_a_batch_in_the_ledger(tmp_path, monkeypatch):
    """Catches a re-collect (crash after the ledger row, before the state save) adding spend twice,
    a measured spend that ignores the ledger (the cap would never bind, M14), and a de-dup that
    matches the ``batch_submitted`` row ``batch`` always writes first, so the spend row is never
    written and measured spend stays 0 (review 2, A9)."""
    vids = ['c__gsv_a_1_left', 'c__gsv_a_1_right']
    client = _fake_batch_env(tmp_path, monkeypatch, [(nt.custom_id(v), 'succeeded') for v in vids])
    nt.append_ledger({'kind': 'batch_submitted', 'batch_id': 'msgbatch_w', 'n_requests': 2,
                      'estimate_usd': 0.6, 'usd': 0.0})
    nt.collect(client, 'main', {'id': 'msgbatch_w', 'n': 2, 'view_ids': vids})
    nt.collect(client, 'main', {'id': 'msgbatch_w', 'n': 2, 'view_ids': vids})
    assert [r['kind'] for r in nt.read_ledger()] == ['batch_submitted', 'batch']
    assert nt.measured_usd() == 0.5


def test_collect_accepts_a_raw_view_id_as_custom_id(tmp_path, monkeypatch):
    """Catches the fix run's results refused: that run sent each view id itself as custom_id,
    not its hash (review 2, A5)."""
    import json
    vid = 'columbus-oh__gsv_a_1_left'
    client = _fake_batch_env(tmp_path, monkeypatch, [(vid, 'succeeded')])
    b = {'id': 'msgbatch_f', 'n': 1, 'view_ids': [vid]}
    nt.collect(client, 'main', b)
    assert json.loads(nt.cache_path('main', vid).read_text(encoding='utf-8'))['view_id'] == vid
    assert b['not_succeeded'] == [] and nt.measured_usd() == 0.25


def test_collect_refuses_an_unknown_custom_id(tmp_path, monkeypatch):
    """Catches a result filed under its hash (a cache file no view reads) instead of failing."""
    import pytest
    client = _fake_batch_env(tmp_path, monkeypatch, [('vdeadbeef', 'succeeded')])
    with pytest.raises(SystemExit):
        nt.collect(client, 'main', {'id': 'msgbatch_v', 'n': 1, 'view_ids': ['c__gsv_a_1_left']})
    assert nt.read_ledger() == []


# --- batch and export on a tmp run dir with a fake client (review 2, should-fix 2) -----------

ANSWER = '{"sidewalk": "no", "confidence": 85}'


def _run_dir(tmp_path, monkeypatch, views):
    """A tmp run dir with views.csv and a small jpg per view ([(view_id, city, pano_id, split,
    bench)]); the ledger under tmp_path; the benchmark panos stubbed. Returns the run dir."""
    from PIL import Image
    d = tmp_path / 'main'
    (d / 'views').mkdir(parents=True)
    monkeypatch.setattr(nt, 'RUNS', {'main': {'dir': d}})
    monkeypatch.setattr(nt, 'LEDGER', tmp_path / 'ledger.jsonl')
    monkeypatch.setattr(nt, 'benchmark_panos', lambda: {('c', 'B')})
    rows = []
    for i, (vid, city, pano, split, bench) in enumerate(views):
        Image.new('RGB', (16, 16), (10 * i, 0, 0)).save(d / 'views' / f'{vid}.jpg', quality=90)
        rows.append({'view_id': vid, 'city': city, 'pano_id': pano, 'street_edge_id': str(i),
                     'split': split, 'bench': bench,
                     'sha256': hashlib.sha256((d / 'views' / f'{vid}.jpg').read_bytes()).hexdigest()})
    nt.write_csv(d / 'views.csv', rows, list(rows[0]))
    return d


def _answer(vid, batch_id='msgbatch_0'):
    """A cached answer for ``vid``, in the record shape export reads."""
    nt.nc.write_json_atomic(nt.cache_path('main', vid), {
        'view_id': vid, 'text': ANSWER, 'finish_reason': 'STOP', 'model': 'm',
        'stop_reason': 'end_turn', 'input_tokens': 1, 'output_tokens': 1, 'usd': 0.001,
        'batch_id': batch_id})


def _state(batches):
    nt.nc.write_json_atomic(nt.state_path('main'), {'batches': batches})


def test_export_writes_the_derived_columns_and_warns_about_unanswered_views(tmp_path, monkeypatch, capsys):
    """Catches the derived columns missing, ``drop_one_pano_one_split`` inverted, ``bench_pano``
    written as a copy of ``bench`` (review 2, A14 to A16), the pool-based rule 3 column reading
    the sent views only (should-fix 1), and the warning about a collected batch's unanswered view
    removed (A19)."""
    from types import SimpleNamespace
    d = _run_dir(tmp_path, monkeypatch, [
        ('vPt', 'c', 'P', 'train', 'False'), ('vPv', 'c', 'P', 'val', 'False'),   # two splits
        ('vB', 'c', 'B', 'train', 'False'),          # a non-bench street of a benchmark pano
        ('vQ', 'c', 'Q', 'train', 'True'),           # a bench street
        ('vU', 'c', 'U', 'train', 'False'),          # sent, errored, never answered
        ('vRt', 'c', 'R', 'train', 'False'), ('vRv', 'c', 'R', 'val', 'False')])   # vRv never sent
    for v in ('vPt', 'vPv', 'vB', 'vQ', 'vRt'):
        _answer(v)
    _state([{'id': 'msgbatch_0', 'n': 6, 'collected': True, 'not_succeeded': ['vU'],
             'view_ids': ['vPt', 'vPv', 'vB', 'vQ', 'vU', 'vRt']}])
    nt.cmd_export(SimpleNamespace(run='main'))
    out = capsys.readouterr().out
    got = {r['view_id']: (r['pano_multi_split'], r['drop_one_pano_one_split'], r['bench_pano'],
                          r['drop_one_pano_one_split_pool']) for r in nt.read_csv(d / 'answers.csv')}
    assert got == {'vPt': ('True', 'True', 'False', 'True'), 'vPv': ('True', 'False', 'False', 'False'),
                   'vB': ('False', 'False', 'True', 'False'), 'vQ': ('False', 'False', 'True', 'False'),
                   'vRt': ('False', 'False', 'False', 'True')}     # rule 3 on the pool drops vRt
    assert 'WARNING: 1 sent views have no answer' in out


def test_benchmark_panos_counts_on_the_tracked_samples():
    """Catches a human-truth sample left out of the bench-pano set, e.g. PR 231's Columbus panos
    (review 2, A17): the counts are pinned on the tracked CSVs."""
    from collections import Counter
    assert Counter(c for c, _ in nt.benchmark_panos()) == {
        'seattle-wa': 2358, 'columbus-oh': 1477, 'laurens-ia': 740}


class _FakeBatches:
    """A Batches client: ``create`` records the custom ids and returns a new id; ``retrieve``
    says in progress (so ``batch`` collects nothing); no API, no key."""
    def __init__(self):
        from types import SimpleNamespace
        self.created = []
        self.messages = SimpleNamespace(batches=SimpleNamespace(
            create=self.create, results=lambda bid: iter(()),
            retrieve=lambda bid: SimpleNamespace(processing_status='in_progress', request_counts=SimpleNamespace(
                processing=1, succeeded=0, errored=0))))

    def create(self, requests):
        from types import SimpleNamespace
        self.created.append([r['custom_id'] for r in requests])
        return SimpleNamespace(id=f'msgbatch_new{len(self.created)}')


def test_reserve_export_reads_the_split_of_a_pano_from_main_too(tmp_path, monkeypatch):
    """Catches the reserve's pool column blind to views that are in main: a reserve train view whose
    pano has a test view in main must be dropped."""
    from types import SimpleNamespace
    main = _run_dir(tmp_path, monkeypatch, [
        ('vTest', 'c', 'P', 'test', 'False'), ('vTrain', 'c', 'P', 'train', 'False'),
        ('vOther', 'c', 'O', 'train', 'False')])
    pool, d = nt.read_csv(main / 'views.csv'), tmp_path / 'reserve'
    d.mkdir()
    nt.write_csv(d / 'views.csv', pool[1:], list(pool[0]))
    monkeypatch.setitem(nt.RUNS, 'reserve', {'dir': d, 'pool': main / 'views.csv'})
    for v in ('vTrain', 'vOther'):
        nt.nc.write_json_atomic(nt.cache_path('reserve', v), {
            'view_id': v, 'text': ANSWER, 'finish_reason': 'STOP', 'model': 'm', 'stop_reason': 'end_turn',
            'input_tokens': 1, 'output_tokens': 1, 'usd': 0.001, 'batch_id': 'msgbatch_0'})
    nt.cmd_export(SimpleNamespace(run='reserve'))
    got = {r['view_id']: r['drop_one_pano_one_split_pool'] for r in nt.read_csv(d / 'answers.csv')}
    assert got == {'vTrain': 'True', 'vOther': 'False'}


def test_the_real_reserve_run_takes_its_pool_from_main():
    assert nt.RUNS['reserve']['pool'] == nt.RUNS['main']['dir'] / 'views.csv'


def test_main_batch_refuses_once_the_reserve_was_sent(tmp_path, monkeypatch):
    """Catches a second paid send of the views the reserve run already labelled."""
    _run_dir(tmp_path, monkeypatch, [('v0', 'c', 'p0', 'train', 'False')])
    monkeypatch.setitem(nt.RUNS, 'reserve', {'dir': tmp_path / 'reserve'})
    assert len(_batch(monkeypatch).created) == 1                      # control: no reserve batches yet
    nt.nc.write_json_atomic(nt.state_path('reserve'), {'batches': [{'id': 'msgbatch_9'}]})
    with pytest.raises(SystemExit, match='pay twice'):
        _batch(monkeypatch)


def _batch(monkeypatch, **kw):
    """Runs cmd_batch with the fake client and the two ``anthropic`` type modules stubbed (the
    package is not a test dependency). Returns the fake client."""
    import types
    for name in ('anthropic', 'anthropic.types', 'anthropic.types.message_create_params',
                 'anthropic.types.messages', 'anthropic.types.messages.batch_create_params'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules['anthropic.types.message_create_params'].MessageCreateParamsNonStreaming = dict
    sys.modules['anthropic.types.messages.batch_create_params'].Request = dict
    fake = _FakeBatches()
    monkeypatch.setattr(nt, 'make_client', lambda: fake)
    monkeypatch.setattr(nt.nc, 'check_prompt', lambda: None)
    from types import SimpleNamespace
    a = dict(run='main', order_seed=None, limit=0, max_usd=nt.HARD_CAP_USD, no_wait=True,
             prior_usd_per_view=0.001847, wait=False)
    a.update(kw)
    nt.cmd_batch(SimpleNamespace(**a))
    return fake


def test_batch_resends_unanswered_views_and_never_an_in_flight_one(tmp_path, monkeypatch):
    """Catches ``cmd_batch`` skipping every view of every batch again (review 2, A11: S4 undone
    at the call site), and an in-flight or answered view sent twice."""
    _run_dir(tmp_path, monkeypatch, [(f'v{i}', 'c', f'p{i}', 'train', 'False') for i in range(4)])
    _answer('v0')
    _state([{'id': 'msgbatch_0', 'n': 2, 'collected': True, 'not_succeeded': ['v1'],
             'view_ids': ['v0', 'v1']},                       # v1 errored: send it again
            {'id': 'msgbatch_1', 'n': 1, 'view_ids': ['v2']}])  # in flight: do not
    fake = _batch(monkeypatch)
    assert fake.created == [[nt.custom_id('v1'), nt.custom_id('v3')]]


def test_batch_stops_resending_a_view_after_max_attempts(tmp_path, monkeypatch, capsys):
    """Catches an always-failing request re-sent by every ``batch`` run without bound (review 2,
    nit), a view given up before its third failure, and the give-up not recorded."""
    import json
    _run_dir(tmp_path, monkeypatch, [(f'v{i}', 'c', f'p{i}', 'train', 'False') for i in range(3)])
    _state([{'id': f'msgbatch_{i}', 'n': 2, 'collected': True, 'view_ids': ['v0', 'v1'],
             'not_succeeded': ['v0', 'v1'] if i < 2 else ['v0']} for i in range(nt.MAX_ATTEMPTS)])
    fake = _batch(monkeypatch)                     # v0 failed 3 times, v1 twice, v2 never sent
    assert fake.created == [[nt.custom_id('v1'), nt.custom_id('v2')]]
    assert json.loads(nt.state_path('main').read_text(encoding='utf-8'))['given_up'] == ['v0']
    assert '1 views failed in 3 batches and are not sent again' in capsys.readouterr().out


def test_export_does_not_warn_about_a_view_resent_and_in_flight(tmp_path, monkeypatch, capsys):
    """Catches export's warning counting a view that failed once and is in flight again (review 2,
    nit): only views no batch is working on are lost."""
    from types import SimpleNamespace
    _run_dir(tmp_path, monkeypatch, [('v0', 'c', 'p0', 'train', 'False'), ('v1', 'c', 'p1', 'train', 'False')])
    _answer('v0')
    _state([{'id': 'msgbatch_0', 'n': 2, 'collected': True, 'not_succeeded': ['v1'], 'view_ids': ['v0', 'v1']},
            {'id': 'msgbatch_1', 'n': 1, 'view_ids': ['v1']}])
    nt.cmd_export(SimpleNamespace(run='main'))
    assert 'WARNING' not in capsys.readouterr().out


def test_batch_cap_stops_a_chunk_before_it_is_created(tmp_path, monkeypatch, capsys):
    """Catches the cap that never stops a chunk (C1), ``HARD_CAP_USD`` ignored (C2) and in-flight
    batches left out of the committed spend (C3): review 2 of PR 240."""
    _run_dir(tmp_path, monkeypatch, [('v0', 'c', 'p0', 'train', 'False')])
    in_flight = {'id': 'msgbatch_0', 'n': 1000, 'view_ids': ['other']}   # est 1000 x 0.001847 x 1.15
    _state([dict(in_flight, n=0)])
    assert len(_batch(monkeypatch, max_usd=2.0).created) == 1            # control: it would send
    _state([dict(in_flight, n=0)])
    assert _batch(monkeypatch, max_usd=0.001).created == []              # C1: below one chunk
    monkeypatch.setattr(nt, 'HARD_CAP_USD', 0.001)
    assert _batch(monkeypatch, max_usd=1000.0).created == []             # C2: the hard cap binds
    monkeypatch.setattr(nt, 'HARD_CAP_USD', 87.0)
    _state([in_flight])
    assert _batch(monkeypatch, max_usd=2.0).created == []                # C3: in flight counts
    assert capsys.readouterr().out.count('STOP:') == 3


# --- plan, one pano one split, bench by pano (review 1, B1, S1, S2) ---------------------------

def _rule(city, e):
    """The pre-registered split rule, written out independently of ns_teacher."""
    u = int(hashlib.sha256(f'ns-teacher-220:{city}:{e}'.encode()).hexdigest()[:8], 16) / 2 ** 32
    return 'train' if u < 0.8 else 'val' if u < 0.9 else 'test'


def test_split_matches_the_written_rule_for_every_split():
    """Catches val and test swapped (M2): the proportions are symmetric, so pin vectors of all
    three splits against the rule as written in docs/ns-teacher-220.md."""
    got = {(c, e): nt.split_for(c, e) for c in ('seattle-wa', 'knox-tn') for e in range(300)}
    assert got == {k: _rule(*k) for k in got}
    assert set(got.values()) == {'train', 'val', 'test'}


def test_take_streets_gives_each_street_one_split_and_its_bench_flag():
    """Catches a split assigned per view (M12) and a bench flag that never matches (M11)."""
    city = 'seattle-wa'
    e = next(e for e in range(1000) if _rule(city, e) != _rule(city, e + 1))
    streets = [(e, [{'v': i} for i in range(4)]), (e + 1, [{'v': 9}]), (e + 2, [{'v': 10}])]
    rows, n = nt.take_streets(city, streets, 5, {(city, e + 1)})
    assert n == 5 and len(rows) == 5                     # whole streets, then the quota stops
    assert [r['split'] for r in rows] == [_rule(city, e)] * 4 + [_rule(city, e + 1)]
    assert [r['bench'] for r in rows] == [False] * 4 + [True]


def test_one_pano_one_split_keeps_the_highest_priority_split():
    """Catches a pano left in two splits, or the wrong split kept: bake-off section 4, rule 3
    (test, then val, then train). Panos are keyed with their city."""
    def v(city, pano, split, i):
        return {'city': city, 'pano_id': pano, 'split': split, 'view_id': f'{city}:{pano}:{split}:{i}'}
    rows = [v('a', 'p', 'train', 0), v('a', 'p', 'train', 1), v('a', 'p', 'val', 0),   # val wins
            v('a', 'q', 'train', 0), v('a', 'q', 'test', 0), v('a', 'q', 'val', 0),    # test wins
            v('a', 'r', 'val', 0), v('a', 'r', 'val', 1),                              # one split
            v('a', 's', 'train', 0), v('b', 's', 'test', 0)]                           # two cities
    assert nt.one_pano_one_split_drops(rows) == {
        'a:p:train:0', 'a:p:train:1', 'a:q:train:0', 'a:q:val:0'}
    left = [r for r in rows if r['view_id'] not in nt.one_pano_one_split_drops(rows)]
    assert all(len(s) == 1 for s in nt.pano_splits(left).values())
    assert nt.pano_splits(rows)[('a', 'q')] == {'train', 'val', 'test'}


def test_one_pano_one_split_on_the_pool_drops_a_sent_view_whose_pano_has_unsent_higher_splits():
    """Catches the ``pool`` option ignored (a sent train view kept although its pano has an unsent
    test view, review 2 of PR 240, should-fix 1), a pool view returned as a drop, and the default
    changed (it stays the sent rows alone, as the bake-off registered)."""
    def v(pano, split, i):
        return {'city': 'a', 'pano_id': pano, 'split': split, 'view_id': f'{pano}:{split}:{i}'}
    sent = [v('p', 'train', 0), v('q', 'train', 0), v('q', 'val', 0)]
    pool = sent + [v('p', 'test', 1), v('q', 'test', 1), v('r', 'val', 0), v('r', 'train', 1)]
    assert nt.one_pano_one_split_drops(sent) == {'q:train:0'}
    assert nt.one_pano_one_split_drops(sent, pool=pool) == {'p:train:0', 'q:train:0', 'q:val:0'}


def test_bench_pano_flags_a_non_bench_street_view_of_a_benchmark_pano():
    """Catches a view cut from a benchmark pano left unflagged because its street is not a bench
    street (S1), and a flag that ignores the city."""
    rows = [{'view_id': 'v1', 'city': 'columbus-oh', 'pano_id': 'P', 'bench': 'False'},
            {'view_id': 'v2', 'city': 'columbus-oh', 'pano_id': 'Q', 'bench': 'True'},
            {'view_id': 'v3', 'city': 'columbus-oh', 'pano_id': 'R', 'bench': 'False'},
            {'view_id': 'v4', 'city': 'seattle-wa', 'pano_id': 'P', 'bench': False}]
    assert nt.bench_pano_flags(rows, {('columbus-oh', 'P')}) == {
        'v1': True, 'v2': True, 'v3': False, 'v4': False}


def test_custom_id_is_41_characters_and_does_not_collide():
    """Catches a custom_id cut short enough to collide (M10; the doctest alone is not run by CI)."""
    ids = {nt.custom_id(f'c__gsv_p{i}_{i % 97}_{"left" if i % 2 else "right"}') for i in range(20000)}
    assert len(ids) == 20000
    assert all(len(c) == 41 for c in ids)


# --- render_pano on a small synthetic truncated pano (review 1, S2) ---------------------------

def _render(tmp_path, monkeypatch, views, max_black):
    """A white 1664 x 832 store file for a pano recorded as 2048 x 1024 (the 13/16 case at a
    small size, so the test is fast), rendered by render_pano. Returns (log rows, out dir)."""
    from PIL import Image
    monkeypatch.setattr(ntr, 'PADDED_SIZES', {(1664, 832): (2048, 1024)})
    store, out = tmp_path / 'store', tmp_path / 'out'
    (store / 'c' / 'pa').mkdir(parents=True)
    (out / 'views').mkdir(parents=True)
    Image.new('RGB', (1664, 832), (255, 255, 255)).save(store / 'c' / 'pa' / 'pano1.jpg', quality=95)
    rows = ntr.render_pano(('c', 'pano1', (2048, 1024), views, '', str(store), str(out), max_black))
    return {r['view_id']: r for r in rows}, out


def _dark_share(path):
    import numpy as np
    from PIL import Image
    return float((np.asarray(Image.open(path).convert('L')) < 40).mean())


def test_render_pano_pads_a_truncated_file_at_the_top_left(tmp_path, monkeypatch):
    """Catches the file pasted anywhere but (0, 0) of the black frame (M6, and review 2's B5: 1/16
    of the width to the right, which only a view at the band's edge sees): the black in each view
    must be where view_black_fraction predicts, the missing columns 112.5-180 deg right."""
    views = [('right', 146.25), ('left', 270.0), ('edge', 112.5)]   # 112.5: the band's edge (B5)
    rows, out = _render(tmp_path, monkeypatch, views, max_black=1.0)
    assert {r['status'] for r in rows.values()} == {'ok'} and rows['left']['kind'] == 'padded'
    for v, h in views:
        assert abs(_dark_share(out / 'views' / f'{v}.jpg') - ntr.view_black_fraction(h)) < 0.05


def test_render_pano_skips_views_over_max_black(tmp_path, monkeypatch):
    """Catches the too-black test inverted (M7): a view aimed into the missing band is skipped and
    not written; one aimed at the present columns is written."""
    rows, out = _render(tmp_path, monkeypatch, [('right', 146.25), ('left', 270.0)], max_black=0.25)
    assert rows['right']['status'] == 'too_black' and not (out / 'views' / 'right.jpg').exists()
    assert rows['left']['status'] == 'ok' and (out / 'views' / 'left.jpg').exists()


def test_reserve_is_the_unsent_pool_with_splits_unchanged():
    """Catches the reserve re-sending a view main answered or has in flight, or re-deriving its
    split (D12: the reserve keeps main's split column)."""
    pool = [{'view_id': f'v{i}', 'split': s} for i, s in enumerate(['train', 'val', 'test', 'train'])]
    got = nt.reserve_rows(pool, answered_ids={'v0'}, sent_ids={'v0', 'v1'})
    assert got == [{'view_id': 'v2', 'split': 'test'}, {'view_id': 'v3', 'split': 'train'}]
    got[0]['split'] = 'x'
    assert pool[2]['split'] == 'test'          # the pool rows are not mutated


def test_reserve_reads_main_views_and_keeps_its_own_ledger_and_cap():
    """Catches the reserve writing main's ledger, state or cache, or spending under main's cap."""
    r, m = nt.RUNS['reserve'], nt.RUNS['main']
    assert nt.views_dir('reserve') == m['dir'] / 'views' == nt.views_dir('main')
    assert r['dir'] != m['dir'] and r['ledger'] != nt.LEDGER and r['ledger'].parent == r['dir']
    assert nt.state_path('reserve') != nt.state_path('main')
    assert nt.cache_path('reserve', 'v').parent.parent == r['dir']
    assert r['cap'] == 16.0
