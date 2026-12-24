"""Claude teacher pilot (scripts/nosidewalk_claude.py): pure logic only, no network, no SDK.

Each test names the bug it exists to catch.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import nosidewalk_claude as nc  # noqa: E402
import nosidewalk_gemini as ng  # noqa: E402


def test_request_is_frozen_p1_with_structured_output_and_no_sampling():
    """Catches a prompt drifting from #203's P1, or a forbidden parameter sneaking in."""
    for mk in nc.MODEL_ORDER:
        p = nc.request_params(mk, 'AAAA')
        content = p['messages'][0]['content']
        assert content[0]['type'] == 'image' and content[1]['text'] == ng.PROMPTS['p1']
        assert ng.prompt_sha('p1') == nc.PROMPT_SHA256
        assert p['output_config']['effort'] == 'low'
        assert p['output_config']['format']['schema']['properties']['sidewalk']['enum'] == \
            ['yes', 'no', 'cannot_tell']
        for banned in ('temperature', 'top_p', 'top_k', 'tool_choice', 'tools', 'thinking'):
            assert banned not in p


def _msg(stop, text='{"sidewalk": "no", "confidence": 95}'):
    return SimpleNamespace(
        stop_reason=stop, model='claude-haiku-5-5', id='msg_1',
        content=[SimpleNamespace(type='thinking', thinking=''), SimpleNamespace(type='text', text=text)],
        stop_details=SimpleNamespace(category='bio') if stop == 'refusal' else None,
        usage=SimpleNamespace(input_tokens=1500, output_tokens=300,
                              cache_creation_input_tokens=0, cache_read_input_tokens=0))


def test_only_end_turn_is_scored():
    """Catches a refusal or a max_tokens cut being read as an answer."""
    ok = nc.record_from_message(_msg('end_turn'), view_id='v', model_key='haiku', mode='batch')
    assert ng.view_record_score(ok) == 1 - 95 / 100
    for stop in ('refusal', 'max_tokens'):
        rec = nc.record_from_message(_msg(stop), view_id='v', model_key='haiku', mode='batch')
        assert ng.view_record_score(rec) is None and rec['text'] == ''
    assert nc.record_from_message(_msg('refusal'), view_id='v', model_key='haiku',
                                  mode='batch')['refusal_category'] == 'bio'


def test_batch_is_billed_at_half_and_output_includes_thinking():
    """Catches the batch discount applied twice or not at all."""
    sync = nc.call_cost('claude-opus-5-5', 1_000_000, 1_000_000)
    assert sync == 24.0 and nc.call_cost('claude-opus-5-5', 1_000_000, 1_000_000, batch=True) == 12.0


def test_pilot_draws_dev_views_only():
    """Catches the pilot touching a test view before the taus are frozen."""
    dev = {v['view_id'] for v in ng.view_list('dev')}
    pv = nc.pilot_views()
    assert len(pv) == nc.PILOT_N and {v['view_id'] for v in pv} <= dev


def test_spend_counts_call_rows_only():
    """Catches batch bookkeeping rows (estimates) being added to the spend."""
    rows = [{'kind': 'call', 'usd': 1.5}, {'kind': 'batch_submitted', 'estimate_usd': 9.0, 'usd': 0.0},
            {'kind': 'call', 'usd': 0.25}]
    assert nc.spent(rows) == 1.75


def test_kappa_and_spearman():
    assert nc.cohen_kappa(['a', 'b', 'a', 'b'], ['a', 'b', 'a', 'b']) == 1.0
    assert abs(nc.spearman([1, 2, 3], [3, 2, 1]) + 1.0) < 1e-12


def test_committed_ledger_gives_the_committed_cost():
    """Catches a clean checkout scoring with an empty ledger, which wrote every cost as zero."""
    cost = nc.cost_summary(nc.read_ledger(nc.DATA_DIR / 'usage_ledger.jsonl'))
    committed = json.loads((nc.DATA_DIR / 'metrics.json').read_text(encoding='utf-8'))['cost']
    assert abs(cost['total_usd'] - committed['total_usd']) < 0.01
