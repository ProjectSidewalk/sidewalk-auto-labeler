"""NoSidewalk teacher batch (scripts/ns_teacher.py, scripts/ns_teacher_render.py): pure logic only.

Each test names the bug it exists to catch.
"""
import hashlib
import sys
from pathlib import Path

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
    and a measured spend that ignores the ledger (the cap would never bind, M14)."""
    vids = ['c__gsv_a_1_left', 'c__gsv_a_1_right']
    client = _fake_batch_env(tmp_path, monkeypatch, [(nt.custom_id(v), 'succeeded') for v in vids])
    nt.collect(client, 'main', {'id': 'msgbatch_w', 'n': 2, 'view_ids': vids})
    nt.collect(client, 'main', {'id': 'msgbatch_w', 'n': 2, 'view_ids': vids})
    assert len(nt.read_ledger()) == 1
    assert nt.measured_usd() == 0.5


def test_collect_refuses_an_unknown_custom_id(tmp_path, monkeypatch):
    """Catches a result filed under its hash (a cache file no view reads) instead of failing."""
    import pytest
    client = _fake_batch_env(tmp_path, monkeypatch, [('vdeadbeef', 'succeeded')])
    with pytest.raises(SystemExit):
        nt.collect(client, 'main', {'id': 'msgbatch_v', 'n': 1, 'view_ids': ['c__gsv_a_1_left']})
    assert nt.read_ledger() == []


# --- one pano one split, bench by pano (review 1, B1, S1)-----------------------------------------------------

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


def test_bench_pano_flags_a_non_bench_street_view_of_a_benchmark_pano():
    """Catches a view cut from a benchmark pano left unflagged because its street is not a bench
    street (S1), and a flag that ignores the city."""
    rows = [{'view_id': 'v1', 'city': 'columbus-oh', 'pano_id': 'P', 'bench': 'False'},
            {'view_id': 'v2', 'city': 'columbus-oh', 'pano_id': 'Q', 'bench': 'True'},
            {'view_id': 'v3', 'city': 'columbus-oh', 'pano_id': 'R', 'bench': 'False'},
            {'view_id': 'v4', 'city': 'seattle-wa', 'pano_id': 'P', 'bench': False}]
    assert nt.bench_pano_flags(rows, {('columbus-oh', 'P')}) == {
        'v1': True, 'v2': True, 'v3': False, 'v4': False}
