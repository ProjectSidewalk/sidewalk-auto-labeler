"""Claude teacher pilot for NoSidewalk (#220): Claude answers #203's frozen P1 on the same views.

docs/nosidewalk-claude-teacher.md holds the pre-registration and the results. A STUDY, not
production: Claude (like Gemini) is a teacher and a ceiling, never part of the shipped pipeline
(#220, "production runs on our own or open-weight models").

Everything that decides a score is reused from scripts/nosidewalk_gemini.py (#203): the prompt
text (``ng.PROMPTS['p1']``, byte for byte), the view lists, the answer parser, the
``p_present`` mapping, the q75 face pooling, ``absent()`` at tau, and #201's bootstrap,
threshold and verdict rule. Only the client differs: the official ``anthropic`` SDK, with the
answer schema enforced by structured outputs (``output_config.format``).

Subcommands:

    python scripts/nosidewalk_claude.py verify-views            # dev + test views vs #201's manifest
    python scripts/nosidewalk_claude.py pilot --model haiku     # 30 seeded dev views, synchronous
    python scripts/nosidewalk_claude.py batch --model haiku --split dev   # Message Batches API
    python scripts/nosidewalk_claude.py export --model haiku --split dev  # answers CSV from the cache
    python scripts/nosidewalk_claude.py choose                  # per-model dev tau -> dev_choice.json
    python scripts/nosidewalk_claude.py score                   # test metrics, Gemini comparison
    python scripts/nosidewalk_claude.py ledger                  # copy the usage ledger in

`pilot` and `batch` need the `anthropic` package and an API key in ANTHROPIC_API_KEY (scoped to
the one command). `export`, `choose`, `score` and `ledger` make no network call.
"""
import argparse
import base64
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np  # noqa: E402

import nosidewalk_gemini as ng  # noqa: E402
import nosidewalk_zeroshot as nsz  # noqa: E402

DATA_DIR = REPO_ROOT / 'docs' / 'overnight' / 'data' / 'nosidewalk_claude'
CACHE_DIR = ng.WORK_ROOT / 'claude_cache'
LEDGER_PATH = ng.WORK_ROOT / 'claude_ledger' / 'ledger.jsonl'
BATCH_STATE_DIR = ng.WORK_ROOT / 'claude_batches'

MODELS = {'opus': 'claude-opus-5-5', 'sonnet': 'claude-sonnet-5-5', 'haiku': 'claude-haiku-5-5'}
MODEL_ORDER = ('haiku', 'sonnet', 'opus')       # cheapest first: an abort costs the dearest one

# USD per 1M tokens, Anthropic first-party list prices (claude-api skill table, cached
# 2026-11-03). Thinking is billed inside output_tokens. Batches bill 50% of these. Haiku 5.5's
# price holds for prompts up to 100K tokens; ours are about 1.5K.
PRICING = {
    'claude-opus-5-5': {'input_per_m': 4.00, 'output_per_m': 20.00},
    'claude-sonnet-5-5': {'input_per_m': 2.00, 'output_per_m': 10.00},
    'claude-haiku-5-5': {'input_per_m': 0.10, 'output_per_m': 0.50},
}
BATCH_DISCOUNT = 0.5

# --- frozen request (pre-registered) ---------------------------------------------------------
PROMPT_ID = 'p1'
PROMPT = ng.PROMPTS[PROMPT_ID]                  # #203's P1 + its output instruction, verbatim
PROMPT_SHA256 = 'b6e9c757cf43a874dce5a3d4488f11033bd0ef900d8e26982711d228e27e72ab'
EFFORT = {'opus': 'low', 'sonnet': 'low', 'haiku': 'low'}
MAX_TOKENS = 16384                              # #203's output cap
ANSWER_SCHEMA = {
    'type': 'object',
    'properties': {
        'sidewalk': {'type': 'string', 'enum': list(ng.ANSWERS)},
        'confidence': {'type': 'integer'},
    },
    'required': ['sidewalk', 'confidence'],
    'additionalProperties': False,
}

# --- guards -----------------------------------------------------------------------------------
CAP_USD = 50.0                                  # approved by Jon Froehlich, 2026-12-12
ABORT_AT_USD = 45.0                             # no new call or batch once spend could pass this
DEADLINE_UTC = datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc)   # 12:00 PST
PILOT_N = 30
PILOT_CONCURRENCY = 4
BATCH_MAX_BYTES = 150 * 1024 * 1024             # under the 256 MB request limit, base64 included
BATCH_SAFETY = 2.0                              # chunk estimate = n x pilot mean x 0.5 x this
BATCH_POLL_S = 30


def check_prompt():
    if ng.prompt_sha(PROMPT_ID) != PROMPT_SHA256:
        sys.exit('P1 is not the frozen #203 prompt')


def request_params(model_key, image_b64):
    """The one request shape every call uses (pilot and batch alike)."""
    return {
        'model': MODELS[model_key],
        'max_tokens': MAX_TOKENS,
        'output_config': {'effort': EFFORT[model_key],
                          'format': {'type': 'json_schema', 'schema': ANSWER_SCHEMA}},
        'messages': [{'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                         'data': image_b64}},
            {'type': 'text', 'text': PROMPT},
        ]}],
    }


def config_sha(model_key):
    sig = dict(request_params(model_key, '<image>'), prompt_sha256=PROMPT_SHA256)
    return ng.sha256_text(json.dumps(sig, sort_keys=True))


def image_b64(view_id):
    return base64.standard_b64encode((ng.VIEWS_DIR / f'{view_id}.jpg').read_bytes()).decode()


# --- records, cost ----------------------------------------------------------------------------

def call_cost(model_id, input_tokens, output_tokens, batch=False, cache_write=0, cache_read=0):
    """USD from usage; output_tokens already includes thinking."""
    pr = PRICING[model_id]
    usd = ((input_tokens or 0) + 1.25 * (cache_write or 0) + 0.1 * (cache_read or 0)) \
        * pr['input_per_m'] / 1e6 + (output_tokens or 0) * pr['output_per_m'] / 1e6
    return usd * (BATCH_DISCOUNT if batch else 1.0)


def worst_case_cost(model_key, batch=False, input_tokens=3000):
    return call_cost(MODELS[model_key], input_tokens, MAX_TOKENS, batch)


def record_from_message(msg, *, view_id, model_key, mode, batch_id=None):
    """A cache record from a Message. stop_reason is checked before any content is read: only
    end_turn gives a finish_reason of STOP (so ng.view_record_score scores it); refusal and
    max_tokens leave the view unobserved."""
    stop = msg.stop_reason
    text = ''
    if stop == 'end_turn':
        text = next((b.text for b in msg.content if b.type == 'text'), '')
    details = getattr(msg, 'stop_details', None)
    u = msg.usage
    rec = {
        'view_id': view_id, 'model': msg.model, 'model_key': model_key,
        'config_sha256': config_sha(model_key), 'mode': mode, 'batch_id': batch_id,
        'stop_reason': stop,
        'finish_reason': 'STOP' if stop == 'end_turn' else str(stop).upper(),
        'refusal_category': getattr(details, 'category', None) if stop == 'refusal' else None,
        'text': text,
        'input_tokens': u.input_tokens, 'output_tokens': u.output_tokens,
        'cache_creation_input_tokens': getattr(u, 'cache_creation_input_tokens', 0) or 0,
        'cache_read_input_tokens': getattr(u, 'cache_read_input_tokens', 0) or 0,
        'message_id': msg.id, 'at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    rec['usd'] = call_cost(MODELS[model_key], rec['input_tokens'], rec['output_tokens'],
                           batch=(mode == 'batch'), cache_write=rec['cache_creation_input_tokens'],
                           cache_read=rec['cache_read_input_tokens'])
    return rec


def cache_path(model_key, mode, view_id):
    """Pilot and batch answers live apart: pilot answers are never scored."""
    return CACHE_DIR / MODELS[model_key] / f'{mode}-{config_sha(model_key)[:12]}' / f'{view_id}.json'


def read_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True), encoding='utf-8')
    os.replace(tmp, p)


# --- ledger -----------------------------------------------------------------------------------

_LOCK = threading.Lock()


def append_ledger(row, path=None):
    path = Path(path or LEDGER_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(path, 'a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')


def read_ledger(path=None):
    path = Path(path or LEDGER_PATH)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def spent(rows=None):
    rows = read_ledger() if rows is None else rows
    return sum(r.get('usd', 0.0) for r in rows if r.get('kind') == 'call')


def pilot_mean_cost(model_key, rows=None):
    """Mean synchronous USD per pilot call (None before the pilot)."""
    rows = read_ledger() if rows is None else rows
    c = [r['usd'] for r in rows if r.get('kind') == 'call' and r.get('mode') == 'pilot'
         and r.get('model_key') == model_key]
    return sum(c) / len(c) if c else None


def ledger_row(rec, split):
    return {'kind': 'call', 'split': split, **{k: rec[k] for k in (
        'view_id', 'model', 'model_key', 'mode', 'batch_id', 'stop_reason', 'refusal_category',
        'input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens',
        'usd', 'at', 'message_id')}}


def guard_time():
    if datetime.now(timezone.utc) >= DEADLINE_UTC:
        sys.exit(f'past the deadline {DEADLINE_UTC.isoformat()}: no new call')


# --- view sets --------------------------------------------------------------------------------

def pilot_views():
    """30 seeded dev views (dev only: the pilot never touches a test view)."""
    dev = ng.view_list('dev')
    return sorted(random.Random(nsz.SEED).sample(dev, PILOT_N), key=lambda v: v['view_id'])


def chunk_by_bytes(views, max_bytes=BATCH_MAX_BYTES):
    """Consecutive chunks whose base64 images stay under max_bytes."""
    chunks, cur, size = [], [], 0
    for v in views:
        b = 4 * (((ng.VIEWS_DIR / f'{v["view_id"]}.jpg').stat().st_size + 2) // 3) + 2048
        if cur and size + b > max_bytes:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(v)
        size += b
    if cur:
        chunks.append(cur)
    return chunks


# --- pilot (synchronous) ----------------------------------------------------------------------

def make_client():
    import anthropic
    return anthropic.Anthropic(max_retries=4, timeout=600.0)


def cmd_pilot(args):
    check_prompt()
    guard_time()
    mk = args.model
    views = pilot_views()
    client = make_client()
    state = {'spent': spent(), 'inflight': 0.0}
    lock = threading.Lock()
    wc = worst_case_cost(mk)

    def one(v):
        path = cache_path(mk, 'pilot', v['view_id'])
        if path.exists():
            return read_json(path)
        with lock:
            if state['spent'] + state['inflight'] + wc > ABORT_AT_USD:
                return {'skipped': 'budget'}
            state['inflight'] += wc
        try:
            msg = client.messages.create(**request_params(mk, image_b64(v['view_id'])))
            rec = record_from_message(msg, view_id=v['view_id'], model_key=mk, mode='pilot')
            write_json_atomic(path, rec)
            append_ledger(ledger_row(rec, 'dev-pilot'))
            with lock:
                state['spent'] += rec['usd']
            return rec
        finally:
            with lock:
                state['inflight'] -= wc

    with ThreadPoolExecutor(PILOT_CONCURRENCY) as ex:
        recs = list(ex.map(one, views))
    summary = summarize(recs, mk, 'pilot')
    summary['spent_total_usd'] = spent()
    print(json.dumps(ng._round(summary), indent=1, sort_keys=True))


def summarize(recs, mk, mode):
    ok = [r for r in recs if r and 'usd' in r]
    inp = [r['input_tokens'] for r in ok]
    out = [r['output_tokens'] for r in ok]
    usd = [r['usd'] for r in ok]
    stops = defaultdict(int)
    for r in ok:
        stops[r['stop_reason']] += 1
    parsed = sum(ng.view_record_score(r) is not None for r in ok)
    return {'model': MODELS[mk], 'mode': mode, 'calls': len(ok),
            'skipped': len(recs) - len(ok), 'stop_reasons': dict(stops),
            'observed': parsed,
            'input_tokens_mean': float(np.mean(inp)) if inp else None,
            'output_tokens_mean': float(np.mean(out)) if out else None,
            'output_tokens_max': max(out) if out else None,
            'usd_total': sum(usd), 'usd_per_view': float(np.mean(usd)) if usd else None,
            'usd_per_view_batch_equiv': (float(np.mean(usd)) * (BATCH_DISCOUNT if mode == 'pilot'
                                                                else 1.0)) if usd else None}


# --- batch ------------------------------------------------------------------------------------

def chunk_estimate(mk, n, rows=None):
    m = pilot_mean_cost(mk, rows)
    if m is None:
        sys.exit(f'no pilot for {mk}: run `pilot --model {mk}` first')
    return n * m * BATCH_DISCOUNT * BATCH_SAFETY


def collect_batch(client, batch_id, mk, split):
    """Write every result of an ended batch into the cache, keyed by custom_id (results come
    in any order). Returns {result type: count}."""
    counts = defaultdict(int)
    for res in client.messages.batches.results(batch_id):
        vid = res.custom_id
        t = res.result.type
        counts[t] += 1
        if t != 'succeeded':
            append_ledger({'kind': 'batch_error', 'batch_id': batch_id, 'view_id': vid,
                           'model_key': mk, 'split': split, 'type': t,
                           'error': str(getattr(res.result, 'error', ''))[:500], 'usd': 0.0})
            continue
        path = cache_path(mk, 'batch', vid)
        if path.exists():
            continue
        rec = record_from_message(res.result.message, view_id=vid, model_key=mk, mode='batch',
                                  batch_id=batch_id)
        write_json_atomic(path, rec)
        append_ledger(ledger_row(rec, split))
    return dict(counts)


def wait_batch(client, batch_id):
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == 'ended':
            return b
        rc = b.request_counts
        print(f'  {batch_id}: {b.processing_status}, processing {rc.processing}, '
              f'succeeded {rc.succeeded}, errored {rc.errored}', flush=True)
        time.sleep(BATCH_POLL_S)


def cmd_batch(args):
    check_prompt()
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    mk, split = args.model, args.split
    if split == 'test' and not (DATA_DIR / 'dev_choice.json').exists():
        sys.exit('test is read only after dev_choice.json (the frozen taus) is committed')
    client = make_client()
    state_path = BATCH_STATE_DIR / f'{mk}-{split}.json'
    state = read_json(state_path) or {'batches': []}
    # finish anything submitted earlier (a resumed run never resubmits a pending batch)
    for b in state['batches']:
        if not b.get('collected'):
            print(f'resuming {b["id"]}', flush=True)
            wait_batch(client, b['id'])
            b['counts'] = collect_batch(client, b['id'], mk, split)
            b['collected'] = True
            write_json_atomic(state_path, state)
    todo = [v for v in ng.view_list(split) if not cache_path(mk, 'batch', v['view_id']).exists()]
    if args.limit:
        todo = todo[:args.limit]
    # Submit every chunk first (they run in parallel on the server), then collect. Each
    # submission is guarded by spent + the estimates of chunks submitted but not yet collected.
    pending_est = 0.0
    for chunk in chunk_by_bytes(todo):
        guard_time()
        est = chunk_estimate(mk, len(chunk))
        now = spent()
        if now + pending_est + est > ABORT_AT_USD:
            print(f'STOP: spent ${now:.2f} + pending ${pending_est:.2f} + chunk estimate '
                  f'${est:.2f} > ${ABORT_AT_USD}')
            break
        reqs = [Request(custom_id=v['view_id'],
                        params=MessageCreateParamsNonStreaming(
                            **request_params(mk, image_b64(v['view_id']))))
                for v in chunk]
        batch = client.messages.batches.create(requests=reqs)
        print(f'submitted {batch.id}: {len(chunk)} {split} views on {MODELS[mk]} '
              f'(estimate ${est:.2f}, spent ${now:.2f})', flush=True)
        state['batches'].append({'id': batch.id, 'n': len(chunk), 'estimate_usd': est,
                                 'submitted_at': datetime.now(timezone.utc).isoformat(
                                     timespec='seconds')})
        write_json_atomic(state_path, state)
        append_ledger({'kind': 'batch_submitted', 'batch_id': batch.id, 'model_key': mk,
                       'split': split, 'n': len(chunk), 'estimate_usd': est, 'usd': 0.0})
        pending_est += est
    for b in state['batches']:
        if not b.get('collected'):
            wait_batch(client, b['id'])
            b['counts'] = collect_batch(client, b['id'], mk, split)
            b['collected'] = True
            write_json_atomic(state_path, state)
            print(f'  {b["id"]} collected: {b["counts"]}; spent ${spent():.2f}', flush=True)
    recs = [read_json(cache_path(mk, 'batch', v['view_id'])) for v in ng.view_list(split)]
    s = summarize([r for r in recs if r], mk, 'batch')
    s['missing'] = sum(r is None for r in recs)
    s['spent_total_usd'] = spent()
    print(json.dumps(ng._round(s), indent=1, sort_keys=True))
    cmd_export(args)


# --- export, scoring --------------------------------------------------------------------------

ANSWER_FIELDS = ['view_id', 'face_uid', 'pano_id', 'street_edge_id', 'street_side', 'model',
                 'prompt_id', 'stop_reason', 'finish_reason', 'refusal_category', 'answer',
                 'confidence', 'p_present', 'input_tokens', 'output_tokens', 'usd', 'text']


def answers_path(mk, split, data_dir=None):
    return Path(data_dir or DATA_DIR) / f'answers_{mk}_{PROMPT_ID}_{split}.csv'


def cmd_export(args):
    mk, split = args.model, args.split
    rows = []
    for v in ng.view_list(split):
        rec = read_json(cache_path(mk, 'batch', v['view_id']))
        if rec is None:
            continue
        parsed = ng.parse_answer(rec['text']) if rec['finish_reason'] == 'STOP' else None
        rows.append({**{k: v[k] for k in ('view_id', 'face_uid', 'pano_id', 'street_edge_id',
                                          'street_side')},
                     'model': rec['model'], 'prompt_id': PROMPT_ID,
                     'stop_reason': rec['stop_reason'], 'finish_reason': rec['finish_reason'],
                     'refusal_category': rec.get('refusal_category') or '',
                     'answer': parsed[0] if parsed else '',
                     'confidence': parsed[1] if parsed else '',
                     'p_present': ng.view_record_score(rec),
                     'input_tokens': rec['input_tokens'], 'output_tokens': rec['output_tokens'],
                     'usd': rec['usd'],
                     'text': (rec['text'] or '').replace('\r', ' ').replace('\n', ' ')})
    out = answers_path(mk, split)
    ng.write_csv(out, rows, ANSWER_FIELDS)
    print(f'{len(rows)} of {len(ng.view_list(split))} views -> {out}')


def load_answers(mk, split, data_dir=None):
    p = answers_path(mk, split, data_dir)
    if not p.exists():
        return None
    rows = nsz.read_csv(p)
    for r in rows:
        r['p_present'] = float(r['p_present']) if r['p_present'] not in ('', None) else None
    return rows


def gemini_answers(cfg, split):
    mk, pid = cfg.split('/')
    return ng.load_answers(mk, pid, split)


def cmd_choose(args):
    """Per model: tau at recall 0.67 on its own observed dev faces (#203's rule). Also the dev
    AUCs of every Claude model and both Gemini configurations on the faces all of them observe."""
    rows = ng._sample_rows()
    dev = [r for r in rows if r['split'] == 'dev']
    configs = {}
    for mk in MODEL_ORDER:
        a = load_answers(mk, 'dev')
        if a is None:
            print(f'(no dev answers for {mk})')
            continue
        ng.check_complete(a, 'dev', mk)
        configs[mk] = {fu: f['score'] for fu, f in ng.face_scores(a).items()}
    for cfg in ('neon/p1', 'flash/p1'):
        configs['gemini-' + cfg] = {fu: f['score'] for fu, f in
                                    ng.face_scores(gemini_answers(cfg, 'dev')).items()}
    _, table, n_common = ng.choose_config(dev, configs)
    taus = {}
    for c, sc in configs.items():
        obs = [r for r in dev if sc.get(r['face_uid']) is not None]
        taus[c] = nsz.threshold_for_recall([sc[r['face_uid']] for r in obs],
                                           [r['truth2'] == 'none' for r in obs],
                                           [r['weight'] for r in obs]) if obs else None
    out = {'taus': {mk: taus[mk] for mk in MODEL_ORDER if mk in taus},
           'gemini_taus_recomputed': {c: taus[c] for c in taus if c.startswith('gemini-')},
           'table': table, 'n_dev_faces': len(dev), 'n_dev_common_observed': n_common,
           'target_recall': nsz.TARGET_RECALL, 'prompt_sha256': PROMPT_SHA256,
           'effort': EFFORT,
           'config_sha256': {mk: config_sha(mk) for mk in MODEL_ORDER if mk in taus}}
    ng.write_json(DATA_DIR / 'dev_choice.json', out)
    print(json.dumps(ng._round(out), indent=1, sort_keys=True))


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length label lists (None when undefined)."""
    if not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties (None when undefined).

        >>> spearman([1, 2, 3, 4], [10, 20, 20, 40]) > 0.9
        True
    """
    if len(x) < 3:
        return None

    def avg_rank(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind='stable')
        ranks = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return ranks
    rx, ry = avg_rank(x), avg_rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def view_agreement(a_rows, b_rows):
    """Per-view agreement on the yes/no answer, over views both arms answer yes or no."""
    a = {r['view_id']: r['answer'] for r in a_rows if r['answer'] in ('yes', 'no')}
    b = {r['view_id']: r['answer'] for r in b_rows if r['answer'] in ('yes', 'no')}
    common = sorted(set(a) & set(b))
    la, lb = [a[v] for v in common], [b[v] for v in common]
    return {'n_views': len(common),
            'agree': sum(x == y for x, y in zip(la, lb)) / len(common) if common else None,
            'kappa': cohen_kappa(la, lb)}


def face_agreement(rows, ka, ta, kb, tb):
    """Face-level agreement of `absent` calls at each arm's own tau, plus rank correlation."""
    both = [r for r in rows if r.get(ka) is not None and r.get(kb) is not None]
    ca = [ng.absent(r[ka], ta) for r in both]
    cb = [ng.absent(r[kb], tb) for r in both]
    agree_rows = [r for r, x, y in zip(both, ca, cb) if x == y]
    y = [r['truth2'] == 'none' for r in agree_rows]
    pred = [ng.absent(r[ka], ta) for r in agree_rows]
    p, rc = nsz.precision_recall(pred, y, [r['weight'] for r in agree_rows]) if agree_rows \
        else (None, None)
    return {'n_faces': len(both),
            'agree': sum(x == y for x, y in zip(ca, cb)) / len(both) if both else None,
            'kappa': cohen_kappa(ca, cb),
            'spearman': spearman([r[ka] for r in both], [r[kb] for r in both]),
            'consensus_n': len(agree_rows),
            'consensus_precision_w': p, 'consensus_recall_w': rc}


def cmd_score(args):  # noqa: C901 (one linear report)
    choice = json.loads((DATA_DIR / 'dev_choice.json').read_text(encoding='utf-8'))
    gchoice = json.loads((ng.DATA_DIR / 'dev_choice.json').read_text(encoding='utf-8'))
    gtau = {'neon': gchoice['tau'], 'flash': gchoice['tau_second']}
    rows = ng._sample_rows()
    test = [r for r in rows if r['split'] == 'test']
    seg = {r['face_uid']: r for r in nsz.read_csv(ng.ZS_DIR / 'face_scores.csv')}
    answers = {}
    for mk in MODEL_ORDER:
        a = load_answers(mk, 'test')
        if a is None:
            continue
        ng.check_complete(a, 'test', mk)
        answers[mk] = a
    answers['neon'] = gemini_answers('neon/p1', 'test')
    answers['flash'] = gemini_answers('flash/p1', 'test')
    claude = [mk for mk in MODEL_ORDER if mk in answers]
    arms = claude + ['neon', 'flash']
    tau = {**{mk: choice['taus'][mk] for mk in claude}, **gtau}
    flt = lambda x: float(x) if x not in ('', None) else None  # noqa: E731
    for mk in arms:
        fs = ng.face_scores(answers[mk])
        for r in test:
            r[mk] = (fs.get(r['face_uid']) or {}).get('score')
            r[mk + '_swap'] = (fs.get(nsz.other_face(r['face_uid'])) or {}).get('score')
    for r in test:
        r['prior_score'] = flt(seg[r['face_uid']]['prior_score'])

    def arm_block(rr, k):
        obs = [r for r in rr if r[k] is not None]
        m = ng.gem_block(obs, k, tau[k])
        out = {'auc_w': m.get('auc'), 'disc_auc': m.get('disc_auc'),
               'precision_w': m.get('precision'), 'recall_w': m.get('recall'),
               'coverage': len(obs) / len(rr) if rr else None, 'n': len(obs)}
        out['swap_disc_auc'] = nsz._metric_block(obs, k + '_swap', None).get('disc_auc')
        pr = nsz._metric_block(obs, 'prior_score', None).get('auc')
        if out['auc_w'] is not None and pr is not None:
            out['auc_minus_prior'] = out['auc_w'] - pr
        return out

    def fn(rr):
        out = {}
        for k in arms:
            for kk, v in arm_block(rr, k).items():
                out[f'{k}_{kk}'] = v
        for c in claude:
            for g in ('neon', 'flash'):
                both = [r for r in rr if r[c] is not None and r[g] is not None]
                bc, bg = ng._auc_block(both, c), ng._auc_block(both, g)
                out[f'{c}_vs_{g}_n'] = len(both)
                if bc['auc_w'] is not None and bg['auc_w'] is not None:
                    out[f'{c}_vs_{g}_diff_auc_w'] = bc['auc_w'] - bg['auc_w']
                if bc['disc_auc'] is not None and bg['disc_auc'] is not None:
                    out[f'{c}_vs_{g}_diff_disc_auc'] = bc['disc_auc'] - bg['disc_auc']
        return out

    point = fn(test)
    reps = nsz.bootstrap(test, fn, args.n_boot)
    cis = {k: nsz.ci(reps, k) for k in point if isinstance(point[k], float)}

    verdicts, comparisons = {}, {}
    for c in claude:
        beats = cis.get(f'{c}_auc_minus_prior') is not None and cis[f'{c}_auc_minus_prior'][0] > 0
        v, cl = nsz.decide(point[f'{c}_precision_w'], point[f'{c}_disc_auc'],
                           point[f'{c}_swap_disc_auc'], beats, point[f'{c}_coverage'])
        verdicts[c] = {'verdict': v, 'clauses': cl}
        for g in ('neon', 'flash'):
            cd, ca = cis.get(f'{c}_vs_{g}_diff_disc_auc'), cis.get(f'{c}_vs_{g}_diff_auc_w')
            comparisons[f'{c}_vs_{g}'] = {
                'rule_203': ng.comparison_verdict(cd, ca),
                'non_inferior': bool(ca is not None and cd is not None
                                     and ca[0] > NONINF_AUC_MARGIN
                                     and cd[0] > NONINF_DISC_MARGIN)}

    agreement = {'view': {}, 'face': {}}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            if a not in claude and b not in claude:
                continue
            agreement['view'][f'{a}~{b}'] = view_agreement(answers[a], answers[b])
            agreement['face'][f'{a}~{b}'] = face_agreement(test, a, tau[a], b, tau[b])

    failures = {}
    for mk in claude:
        a = answers[mk]
        st = defaultdict(int)
        for r in a:
            st[r['stop_reason']] += 1
        failures[mk] = {'views': len(a), 'stop_reasons': dict(st),
                        'refusals': st.get('refusal', 0), 'max_tokens': st.get('max_tokens', 0),
                        'cannot_tell': sum(r['answer'] == 'cannot_tell' for r in a),
                        'unparsed_end_turn': sum(r['stop_reason'] == 'end_turn'
                                                 and r['answer'] == '' for r in a),
                        'unobserved_views': sum(r['p_present'] is None for r in a)}

    # On a clean checkout the working ledger is absent: use the committed copy (USD rounded).
    cost = cost_summary(read_ledger() or read_ledger(DATA_DIR / 'usage_ledger.jsonl'))
    teacher = recommend(claude, point, cis, comparisons, failures, cost)
    metrics = {'n_test': len(test), 'taus': tau, 'point': point, 'ci95': cis,
               'verdict_201_rule': verdicts, 'comparison_with_gemini': comparisons,
               'agreement': agreement, 'failures': failures, 'cost': cost,
               'teacher_rule': teacher, 'n_boot': args.n_boot, 'seed': nsz.SEED,
               'noninferior_margins': {'auc_w': NONINF_AUC_MARGIN, 'disc_auc': NONINF_DISC_MARGIN}}
    ng.write_json(DATA_DIR / 'metrics.json', metrics)
    keep = ['face_uid', 'stratum', 'weight', 'split', 'truth2', 'way_type'] + arms
    ng.write_csv(DATA_DIR / 'face_scores.csv', test, keep)
    print(json.dumps(ng._round({'point': point, 'verdicts': verdicts,
                                'comparisons': comparisons, 'teacher': teacher}),
                     indent=1, sort_keys=True))


# --- pre-registered teacher rule --------------------------------------------------------------

NONINF_AUC_MARGIN = -0.02       # Claude minus Neon, weighted AUC: CI lower bound must exceed this
NONINF_DISC_MARGIN = -0.05      # ... and discordant AUC
TEACHER_MIN = {'precision_w': 0.90, 'auc_w': 0.95, 'disc_auc': 0.80}
TEACHER_MAX_FAILURE = 0.02      # refusals + max_tokens + unparsed, share of test views


def cost_summary(rows=None):
    """Per model, from the ledger's call rows: batch USD per view on dev+test (the scale-up
    price), the pilot's synchronous USD per view, tokens, and totals."""
    rows = read_ledger() if rows is None else rows
    out = {}
    for mk in MODEL_ORDER:
        calls = [r for r in rows if r.get('kind') == 'call' and r.get('model_key') == mk]
        if not calls:
            continue
        bat = [r for r in calls if r['mode'] == 'batch']
        pil = [r for r in calls if r['mode'] == 'pilot']
        b_usd = sum(r['usd'] for r in bat)
        out[mk] = {'calls': len(calls), 'usd_total': sum(r['usd'] for r in calls),
                   'batch_calls': len(bat), 'batch_usd': b_usd,
                   'batch_usd_per_view': b_usd / len(bat) if bat else None,
                   'batch_usd_per_1000_views': 1000 * b_usd / len(bat) if bat else None,
                   'pilot_sync_usd_per_view': (sum(r['usd'] for r in pil) / len(pil)
                                               if pil else None),
                   'input_tokens_mean': float(np.mean([r['input_tokens'] for r in calls])),
                   'output_tokens_mean': float(np.mean([r['output_tokens'] for r in calls])),
                   'output_tokens_max': max(r['output_tokens'] for r in calls)}
    out['total_usd'] = spent(rows)
    return out


def recommend(claude, point, cis, comparisons, failures, cost):
    """The pre-registered rule: of the teacher-grade models, the cheapest per view that is
    non-inferior to Neon; else the teacher-grade model with the highest weighted AUC (labelled
    below Neon); else none."""
    grade = {}
    for c in claude:
        f = failures[c]
        fail = (f['refusals'] + f['max_tokens'] + f['unparsed_end_turn']) / f['views']
        ok = all(point.get(f'{c}_{k}') is not None and point[f'{c}_{k}'] >= v
                 for k, v in TEACHER_MIN.items()) and fail <= TEACHER_MAX_FAILURE
        grade[c] = {'teacher_grade': ok, 'failure_share': fail,
                    'non_inferior_to_neon': comparisons[f'{c}_vs_neon']['non_inferior']}
    per_view = {c: (cost.get(c) or {}).get('batch_usd_per_view') or float('inf') for c in claude}
    ni = [c for c in claude if grade[c]['teacher_grade'] and grade[c]['non_inferior_to_neon']]
    tg = [c for c in claude if grade[c]['teacher_grade']]
    if ni:
        pick, label = min(ni, key=lambda c: per_view[c]), 'non-inferior to Neon'
    elif tg:
        pick, label = max(tg, key=lambda c: point[f'{c}_auc_w']), 'teacher-grade, below Neon'
    else:
        pick, label = None, 'no Claude model is teacher-grade'
    return {'grades': grade, 'pick': pick, 'label': label}


def cmd_ledger(args):
    rows = read_ledger()
    out = DATA_DIR / 'usage_ledger.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='\n', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(ng._round(r), sort_keys=True) + '\n')
    print(f'{len(rows)} rows, ${spent(rows):.4f} -> {out}')


def cmd_verify_views(args):
    import nosidewalk_gemini_otherside as ngo
    ids = [v['view_id'] for s in ('dev', 'test') for v in ng.view_list(s)]
    problems = ngo.verify_views(ids, ng.VIEWS_DIR, ngo.load_manifest())
    print(f'{len(ids) - len(problems)} of {len(ids)} views match input_manifest.json.gz')
    if problems:
        print(problems[:10])
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('verify-views')
    p = sub.add_parser('pilot')
    p.add_argument('--model', choices=MODEL_ORDER, required=True)
    for name in ('batch', 'export'):
        p = sub.add_parser(name)
        p.add_argument('--model', choices=MODEL_ORDER, required=True)
        p.add_argument('--split', choices=('dev', 'test'), required=True)
        if name == 'batch':
            p.add_argument('--limit', type=int, default=0)
    sub.add_parser('choose')
    p = sub.add_parser('score')
    p.add_argument('--n-boot', type=int, default=nsz.N_BOOT)
    sub.add_parser('ledger')
    args = ap.parse_args(argv)
    {'verify-views': cmd_verify_views, 'pilot': cmd_pilot, 'batch': cmd_batch,
     'export': cmd_export, 'choose': cmd_choose, 'score': cmd_score,
     'ledger': cmd_ledger}[args.cmd](args)


if __name__ == '__main__':
    main()
