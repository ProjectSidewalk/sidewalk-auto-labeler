"""Gemini arm of the NoSidewalk zero-shot study: a VLM judges sidewalk presence per view.

docs/overnight/nosidewalk_gemini.md holds the pre-registration and the results; the
segmentation arm it is compared with is scripts/nosidewalk_zeroshot.py (#201,
docs/overnight/nosidewalk_zeroshot.md). A STUDY, not production.

Each call sends ONE of the exact lateral views the segmentation arm read (the JPEG bytes
unchanged) plus a frozen prompt, and asks for JSON
``{"sidewalk": "yes" | "no" | "cannot_tell", "confidence": 0-100}``. The view's
``p_present`` is confidence/100 for yes and 1 - confidence/100 for no; cannot_tell, a parse
failure or a finish reason other than STOP leaves the view unobserved, as an occluder does in
the segmentation arm. Faces pool their observed views exactly as #201 does (q75, at least 2
observed views; lower = absent).

Subcommands:

    # one leg (smoke, dev, test): calls Vertex AI, caches every raw response, appends ledger rows
    python scripts/nosidewalk_gemini.py run --model neon --prompt p1 --split dev --leg dev-neon-p1
    # rebuild a leg's committed answers CSV from the cache (run does this at the end)
    python scripts/nosidewalk_gemini.py export --model neon --prompt p1 --split dev
    # dev: pick the primary configuration and tau (writes dev_choice.json)
    python scripts/nosidewalk_gemini.py choose
    # test: Gemini's own verdict, the paired comparison with the segmentation arm, reported rows
    python scripts/nosidewalk_gemini.py score
    # the comparison figure, from the committed metrics.json (matplotlib; no network)
    python scripts/nosidewalk_gemini.py figures

`run` needs google-genai (not in requirements.txt; RampNet's venv has it) and Application
Default Credentials for the Vertex project. `choose` and `score` need only numpy and the
committed files in docs/overnight/data/nosidewalk_gemini/ and .../nosidewalk_zeroshot/.
"""
import argparse
import csv
import gzip
import hashlib
import io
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

import nosidewalk_zeroshot as nsz  # noqa: E402

ZS_DIR = nsz.DATA_DIR
DATA_DIR = REPO_ROOT / 'docs' / 'overnight' / 'data' / 'nosidewalk_gemini'
WORK_ROOT = Path(os.environ.get('NOSIDEWALK_WORK', 'D:/data/nosidewalk_zeroshot'))
VIEWS_DIR = WORK_ROOT / 'views' / 'gsv'
CACHE_DIR = WORK_ROOT / 'gemini_cache'
LEDGER_DIR = WORK_ROOT / 'gemini_ledger'   # one <leg>.jsonl per leg: processes never share a file

VERTEX_PROJECT = 'rampnet'
VERTEX_LOCATION = 'global'
EXPERIMENT_LABEL = 'nosidewalk-gemini'

MODELS = {'neon': 'gemini-4-neon', 'flash': 'gemini-3.8-flash'}

# USD per 1M tokens; thinking tokens bill as output. Token counts are the durable fact.
PRICING = {
    'gemini-4-neon': {
        'input_per_m': 3.00, 'output_per_m': 15.00, 'as_of': '2026-12-06',
        'source': 'aistudio.google.com/docs/pricing (Standard, paid tier); the Vertex AI '
                  'pricing page did not render a table when read the same day'},
    'gemini-3.8-flash': {
        'input_per_m': 0.75, 'output_per_m': 3.75, 'as_of': '2026-11-08',
        'source': 'RampNet scripts/model_comparison/pricing.py ($0.75/$3.75 through '
                  '2026-12-31); re-read on aistudio.google.com/docs/pricing 2026-12-06'},
}

# --- frozen request (pre-registered; any change changes CONFIG_SHA and the cache key) -------
P1 = ('This photo looks sideways from a vehicle on the road, toward one side of the street. '
      'Is there a sidewalk (a walkway for pedestrians running along this side of the street) '
      'in view?')
P2_EXTRA = ('Driveways do not count, and neither do the sidewalks of a crossing street. Paved '
            'or asphalt walkways count. Answer cannot_tell only when vehicles or objects block '
            'the roadside.')
OUTPUT_INSTRUCTION = ('Answer with JSON only: {"sidewalk": "yes" | "no" | "cannot_tell", '
                      '"confidence": 0-100}, where confidence is how sure you are of your '
                      'answer.')
PROMPTS = {
    'p1': P1 + '\n\n' + OUTPUT_INSTRUCTION,
    'p2': P1 + ' ' + P2_EXTRA + '\n\n' + OUTPUT_INSTRUCTION,
}
ANSWERS = ('yes', 'no', 'cannot_tell')
RESPONSE_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'sidewalk': {'type': 'STRING', 'enum': list(ANSWERS)},
        'confidence': {'type': 'INTEGER', 'minimum': 0, 'maximum': 100},
    },
    'required': ['sidewalk', 'confidence'],
    'property_ordering': ['sidewalk', 'confidence'],
}
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 16384         # bounds worst-case cost; set after the smoke (max thinking 5,462)
REQUEST_TIMEOUT_MS = 600_000      # a dropped connection must not stall a leg (RampNet 11-12)

# --- run guards -------------------------------------------------------------------------------
DEADLINE_UTC = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)   # 2026-12-07 06:00 PST
GLOBAL_BUDGET_USD = 250.0
CONCURRENCY = 4
MAX_FAILURE_FRAC = 0.02
STALL_SECONDS = 15 * 60
RATE_LIMIT_BACKOFF_S = (10, 20, 40, 80, 160, 300)
RATE_LIMIT_HALVE_AFTER = 3        # 429s within RATE_LIMIT_WINDOW_S halve the concurrency
RATE_LIMIT_WINDOW_S = 120
LEDGER_CHUNK = 50

# --- decision rule for the comparison (pre-registered in the doc) ------------------------------
BETTER_AUC_MARGIN = -0.02


def request_signature(model_id, prompt_id):
    """Everything that decides an answer; its sha is the cache key's config part."""
    return {'model': model_id, 'prompt_id': prompt_id, 'prompt': PROMPTS[prompt_id],
            'schema': RESPONSE_SCHEMA, 'temperature': TEMPERATURE,
            'max_output_tokens': MAX_OUTPUT_TOKENS, 'thinking': 'model default',
            'media': 'image/jpeg bytes as stored, then the prompt'}


def sha256_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def config_sha(model_id, prompt_id):
    return sha256_text(json.dumps(request_signature(model_id, prompt_id), sort_keys=True))


def prompt_sha(prompt_id):
    return sha256_text(PROMPTS[prompt_id])


# --- parsing and the score mapping -----------------------------------------------------------

def parse_answer(text):
    """(answer, confidence) from a response text, or None when it does not parse.

        >>> parse_answer('{"sidewalk": "no", "confidence": 85}')
        ('no', 85.0)
        >>> parse_answer('```json\\n{"sidewalk": "yes", "confidence": 101}\\n```') is None
        True
    """
    if not isinstance(text, str):
        return None
    t = text.strip()
    if t.startswith('```'):
        t = t.strip('`')
        if t.lower().startswith('json'):
            t = t[4:]
    try:
        obj = json.loads(t)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    ans, conf = obj.get('sidewalk'), obj.get('confidence')
    if ans not in ANSWERS:
        return None
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return None
    conf = float(conf)
    if not (0.0 <= conf <= 100.0) or conf != conf:
        return None
    return ans, conf


def p_present(answer, confidence):
    """Probability-like score that the view shows a sidewalk; None = unobserved."""
    if answer == 'yes':
        return confidence / 100.0
    if answer == 'no':
        return 1.0 - confidence / 100.0
    return None


def view_record_score(rec):
    """p_present for a cached call record, or None (unobserved). A finish reason other than
    STOP makes the view unobserved even when its text happens to parse."""
    if rec is None or rec.get('finish_reason') != 'STOP':
        return None
    parsed = parse_answer(rec.get('text'))
    if parsed is None:
        return None
    return p_present(*parsed)


def call_cost(model_id, prompt_tokens, candidates_tokens, thoughts_tokens):
    pr = PRICING[model_id]
    return ((prompt_tokens or 0) * pr['input_per_m']
            + ((candidates_tokens or 0) + (thoughts_tokens or 0)) * pr['output_per_m']) / 1e6


def worst_case_cost(model_id, prompt_tokens_estimate=2000):
    return call_cost(model_id, prompt_tokens_estimate, MAX_OUTPUT_TOKENS, 0)


# --- byte-stable artifacts -------------------------------------------------------------------

def _round(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    return v


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: _round(r.get(k)) for k in fields})


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        f.write(json.dumps(_round(obj), indent=1, sort_keys=True) + '\n')


def write_gzip_text(path, text):
    """gzip with mtime=0 and no file name, so equal text gives equal bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0) as g:
        g.write(text.encode('utf-8'))
    path.write_bytes(buf.getvalue())


# --- view lists -------------------------------------------------------------------------------

def load_sample(zs_dir=ZS_DIR):
    return {r['face_uid']: r for r in nsz.read_csv(Path(zs_dir) / 'face_sample.csv')}


def view_list(split, zs_dir=ZS_DIR):
    """GSV view rows for `split`: dev | test (views of sampled faces) | test-other (the
    other-side views on test streets, whose faces are not in the sample)."""
    sample = load_sample(zs_dir)
    views = nsz.read_csv(Path(zs_dir) / 'views_gsv.csv')
    if split in ('dev', 'test'):
        out = [v for v in views if v['face_uid'] in sample
               and sample[v['face_uid']]['split'] == split]
    elif split == 'test-other':
        test_edges = {r['street_edge_id'] for r in sample.values() if r['split'] == 'test'}
        out = [v for v in views if v['face_uid'] not in sample
               and v['street_edge_id'] in test_edges]
    else:
        raise ValueError(split)
    return sorted(out, key=lambda v: v['view_id'])


def shard(views, k, n):
    """Views k, k+n, k+2n, ... of the sorted list; the n shards partition it.

        >>> [v['view_id'] for v in shard([{'view_id': c} for c in 'abcde'], 1, 2)]
        ['b', 'd']
    """
    if not (0 <= k < n):
        raise ValueError(f'shard {k}/{n}')
    return sorted(views, key=lambda v: v['view_id'])[k::n]


def view_list_sha(view_ids):
    return sha256_text('\n'.join(sorted(view_ids)) + '\n')


def smoke_views(n=4, seed=nsz.SEED, zs_dir=ZS_DIR):
    """A seeded pick of dev views for the smoke test (dev only: no test view is touched)."""
    dev = view_list('dev', zs_dir)
    return sorted(random.Random(seed).sample(dev, n), key=lambda v: v['view_id'])


# --- the cache --------------------------------------------------------------------------------

def cache_path(cache_dir, model_id, prompt_id, view_id):
    return (Path(cache_dir) / model_id / f'{prompt_id}-{config_sha(model_id, prompt_id)[:12]}'
            / f'{view_id}.json')


def read_cache(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None


def write_cache(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        f.write(json.dumps(rec, sort_keys=True))
    os.replace(tmp, path)


# --- guards -----------------------------------------------------------------------------------

class BudgetRefused(RuntimeError):
    pass


class DeadlineRefused(RuntimeError):
    pass


class Guard:
    """Refuses a call after the deadline, or when spent + in-flight worst case + this call's
    worst case would exceed the budget. Thread-safe.

        >>> g = Guard(budget=1.0, deadline=datetime(2100, 1, 1, tzinfo=timezone.utc))
        >>> _ = g.reserve(0.6)
        >>> g.reserve(0.6)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        BudgetRefused: spent 0.0000 + in flight 0.6000 + worst case 0.6000 would exceed ...
    """

    def __init__(self, budget, deadline, now=None):
        self.budget = float(budget)
        self.deadline = deadline
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.spent = 0.0
        self.in_flight = 0.0
        self._lock = threading.Lock()

    def reserve(self, worst_case):
        with self._lock:
            if self.now() >= self.deadline:
                raise DeadlineRefused(f'no call may start after {self.deadline.isoformat()}')
            if self.spent + self.in_flight + worst_case > self.budget + 1e-12:
                raise BudgetRefused(
                    f'spent {self.spent:.4f} + in flight {self.in_flight:.4f} + worst case '
                    f'{worst_case:.4f} would exceed the budget {self.budget:.2f}')
            self.in_flight += worst_case
            return worst_case

    def settle(self, reserved, actual):
        with self._lock:
            self.in_flight -= reserved
            self.spent += actual


class Limiter:
    """A concurrency gate whose limit halves on sustained rate limiting (never below 1)."""

    def __init__(self, limit, now=time.monotonic):
        self.limit = int(limit)
        self.active = 0
        self.now = now
        self.recent_429 = []
        self.n_429 = 0
        self.halvings = []
        self._cv = threading.Condition()

    def acquire(self):
        with self._cv:
            while self.active >= self.limit:
                self._cv.wait()
            self.active += 1

    def release(self):
        with self._cv:
            self.active -= 1
            self._cv.notify_all()

    def on_rate_limit(self):
        with self._cv:
            t = self.now()
            self.n_429 += 1
            self.recent_429 = [x for x in self.recent_429 if t - x <= RATE_LIMIT_WINDOW_S] + [t]
            if len(self.recent_429) >= RATE_LIMIT_HALVE_AFTER and self.limit > 1:
                self.limit = max(1, self.limit // 2)
                self.halvings.append(self.limit)
                self.recent_429 = []


def is_rate_limit(exc):
    code = getattr(exc, 'code', None) or getattr(exc, 'status_code', None)
    return code == 429 or 'RESOURCE_EXHAUSTED' in str(exc) or str(exc).startswith('429')


# --- ledger -----------------------------------------------------------------------------------

_LEDGER_LOCK = threading.Lock()


def append_ledger(path, row):
    """Append one row. Serialized in-process: on Windows two threads appending to one file
    can overwrite each other's line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LEDGER_LOCK, open(path, 'a', newline='', encoding='utf-8') as f:
        f.write(json.dumps(_round(row), sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())


def read_ledger(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


# Per-leg files that belong to a later study sharing this ledger directory (PR 205's other-side
# legs). The spend cap still counts them; only `ledger`'s copy into this PR leaves them out.
OTHER_STUDY_LEGS = ('test-other-*.jsonl',)


def read_ledger_dir(ledger_dir, exclude=()):
    """Every leg's rows, files in name order, skipping files whose name matches `exclude`.

        >>> read_ledger_dir('no-such-dir')
        []
    """
    rows = []
    for p in sorted(Path(ledger_dir).glob('*.jsonl')):
        if any(p.match(pat) for pat in exclude):
            continue
        rows += read_ledger(p)
    return rows


def ledger_spent(rows):
    """Spend so far: the sum over `chunk` rows only (summary rows repeat their totals)."""
    return sum(r.get('est_cost_usd', 0.0) for r in rows if r.get('kind') == 'chunk')


# --- the Vertex client (lazy import; tests pass a fake with the same .generate) --------------

class VertexClient:
    def __init__(self, project=VERTEX_PROJECT, location=VERTEX_LOCATION):
        from google import genai
        from google.genai import types
        self.types = types
        # 429 is handled by run_leg's outer loop (counted, backed off, never a failure);
        # the SDK retries only transient server errors.
        http_options = types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(
                attempts=3, initial_delay=2.0, max_delay=30.0, exp_base=2.0, jitter=1.0,
                http_status_codes=[408, 500, 502, 503, 504]))
        self.client = genai.Client(vertexai=True, project=project, location=location,
                                   http_options=http_options)

    def generate(self, model_id, image_bytes, prompt, labels):
        t = self.types
        config = t.GenerateContentConfig(
            response_mime_type='application/json',
            response_schema=t.Schema(
                type='OBJECT',
                properties={
                    'sidewalk': t.Schema(type='STRING', enum=list(ANSWERS)),
                    'confidence': t.Schema(type='INTEGER', minimum=0, maximum=100)},
                required=['sidewalk', 'confidence'],
                property_ordering=['sidewalk', 'confidence']),
            temperature=TEMPERATURE, max_output_tokens=MAX_OUTPUT_TOKENS, labels=labels)
        resp = self.client.models.generate_content(
            model=model_id,
            contents=[t.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'), prompt],
            config=config)
        cands = resp.candidates or []
        fr = cands[0].finish_reason if cands else None
        um = resp.usage_metadata
        try:
            text = resp.text
        except Exception:  # noqa: BLE001 -- a blocked or empty answer has no text
            text = None
        return {'text': text,
                'finish_reason': (getattr(fr, 'name', None) or str(fr)) if fr else 'NO_CANDIDATE',
                'prompt_tokens': getattr(um, 'prompt_token_count', None) or 0,
                'candidates_tokens': getattr(um, 'candidates_token_count', None) or 0,
                'thoughts_tokens': getattr(um, 'thoughts_token_count', None) or 0,
                'model_version': getattr(resp, 'model_version', None)}


# --- one leg ----------------------------------------------------------------------------------

def leg_labels(leg, model_key, prompt_id):
    """Vertex request labels (lowercase, digits, - and _ only) so billing can attribute spend."""
    clean = lambda s: ''.join(c if c.isalnum() or c in '-_' else '-' for c in s.lower())[:63]  # noqa
    return {'experiment': EXPERIMENT_LABEL, 'leg': clean(leg), 'model': clean(model_key),
            'prompt': clean(prompt_id)}


def run_leg(views, model_key, prompt_id, client, *, leg, budget, cache_dir=CACHE_DIR,
            ledger_path=None, views_dir=VIEWS_DIR, deadline=DEADLINE_UTC,
            concurrency=CONCURRENCY, chunk=LEDGER_CHUNK, sleep=time.sleep, now=None,
            stall_seconds=STALL_SECONDS, log=print):
    """Run (or resume) one leg. Returns a summary dict; `status` is ok | failures | budget |
    deadline | stalled. Cached views make no client call. Ledger rows are appended every
    `chunk` billed calls and at the end, so a hard kill loses at most one chunk's row."""
    model_id = MODELS[model_key]
    prompt = PROMPTS[prompt_id]
    ledger_path = Path(ledger_path or LEDGER_DIR / f'{leg}.jsonl')
    csha = config_sha(model_id, prompt_id)
    vids = [v['view_id'] for v in views]
    meta = {'leg': leg, 'model': model_id, 'prompt_id': prompt_id,
            'prompt_sha256': prompt_sha(prompt_id), 'config_sha256': csha,
            'view_list_sha256': view_list_sha(vids), 'n_views': len(vids)}
    # The global cap counts every leg's ledger in this directory, read at leg start; two legs
    # running at once each see only what was spent before they started, so their --budget
    # values must sum under the remaining cap (the operator's job, recorded in the doc).
    prior = ledger_spent(read_ledger_dir(ledger_path.parent))
    leg_budget = min(float(budget), GLOBAL_BUDGET_USD - prior)
    guard = Guard(leg_budget, deadline, now=now)
    limiter = Limiter(concurrency)
    labels = leg_labels(leg, model_key, prompt_id)
    wc = worst_case_cost(model_id)
    lock = threading.Lock()
    state = {'billed': 0, 'cache_hits': 0, 'failures': 0, 'stop': None,
             'last_progress': time.monotonic(), 'pending': [], 'chunk_i': 0,
             'tot': defaultdict(float), 'errors': []}
    t_leg = time.monotonic()

    def flush(force=False):
        with lock:
            if not state['pending'] or (len(state['pending']) < chunk and not force):
                return
            n_take = len(state['pending']) if force else chunk
            rows = state['pending'][:n_take]
            state['pending'] = state['pending'][n_take:]
            state['chunk_i'] += 1
            ci = state['chunk_i']
        row = dict(meta, kind='chunk', chunk=ci, n_calls=len(rows),
                   prompt_tokens=sum(r['prompt_tokens'] for r in rows),
                   candidates_tokens=sum(r['candidates_tokens'] for r in rows),
                   thoughts_tokens=sum(r['thoughts_tokens'] for r in rows),
                   est_cost_usd=sum(r['cost'] for r in rows),
                   call_seconds=sum(r['elapsed_s'] for r in rows),
                   finish_reasons=dict(sorted(_count(r['finish_reason'] for r in rows).items())),
                   written_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                   pricing_as_of=PRICING[model_id]['as_of'])
        append_ledger(ledger_path, row)

    def one(v):
        vid = v['view_id']
        cp = cache_path(cache_dir, model_id, prompt_id, vid)
        if cp.exists():
            with lock:
                state['cache_hits'] += 1
                state['last_progress'] = time.monotonic()
            return
        image_bytes = (Path(views_dir) / f'{vid}.jpg').read_bytes()
        attempt = 0
        while True:
            if state['stop']:
                return
            try:
                reserved = guard.reserve(wc)
            except DeadlineRefused as e:
                state['stop'] = state['stop'] or ('deadline', str(e))
                return
            except BudgetRefused as e:
                state['stop'] = state['stop'] or ('budget', str(e))
                return
            limiter.acquire()
            t0 = time.monotonic()
            try:
                out = client.generate(model_id, image_bytes, prompt, labels)
            except Exception as e:  # noqa: BLE001
                limiter.release()
                guard.settle(reserved, 0.0)
                if is_rate_limit(e):
                    limiter.on_rate_limit()
                    delay = RATE_LIMIT_BACKOFF_S[min(attempt, len(RATE_LIMIT_BACKOFF_S) - 1)]
                    attempt += 1
                    sleep(delay * (0.75 + 0.5 * random.random()))
                    continue
                with lock:
                    state['failures'] += 1
                    state['errors'].append(f'{vid}: {type(e).__name__}: {str(e)[:200]}')
                return
            limiter.release()
            elapsed = time.monotonic() - t0
            cost = call_cost(model_id, out['prompt_tokens'], out['candidates_tokens'],
                             out['thoughts_tokens'])
            guard.settle(reserved, cost)
            rec = dict(out, view_id=vid, model=model_id, prompt_id=prompt_id,
                       config_sha256=csha, elapsed_s=round(elapsed, 3),
                       est_cost_usd=cost, leg=leg,
                       called_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
            write_cache(cp, rec)
            with lock:
                state['billed'] += 1
                state['last_progress'] = time.monotonic()
                state['pending'].append({'prompt_tokens': out['prompt_tokens'],
                                         'candidates_tokens': out['candidates_tokens'],
                                         'thoughts_tokens': out['thoughts_tokens'],
                                         'cost': cost, 'elapsed_s': elapsed,
                                         'finish_reason': out['finish_reason']})
                for k in ('prompt_tokens', 'candidates_tokens', 'thoughts_tokens'):
                    state['tot'][k] += out[k]
                state['tot']['cost'] += cost
                n = state['billed']
            flush()
            if n % 100 == 0:
                log(f'[{leg}] {n} billed, {state["cache_hits"]} cached, '
                    f'${state["tot"]["cost"]:.2f}, concurrency {limiter.limit}')
            return

    def watchdog():
        while not state.get('done'):
            time.sleep(5)
            if time.monotonic() - state['last_progress'] > stall_seconds:
                state['stop'] = state['stop'] or ('stalled', f'no progress in {stall_seconds} s')
                log(f'[{leg}] STALLED: no completed call in {stall_seconds} s; exiting')
                flush(force=True)
                append_ledger(ledger_path, dict(meta, kind='leg_summary', status='stalled',
                                                billed=state['billed']))
                os._exit(4)

    wd = threading.Thread(target=watchdog, daemon=True)
    wd.start()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(one, views))
    state['done'] = True
    flush(force=True)
    attempted = state['billed'] + state['failures']
    status = 'ok'
    if state['stop']:
        status = state['stop'][0]
    elif attempted and state['failures'] / attempted > MAX_FAILURE_FRAC:
        status = 'failures'
    summary = dict(meta, kind='leg_summary', status=status, billed=state['billed'],
                   cache_hits=state['cache_hits'], failures=state['failures'],
                   rate_limited=limiter.n_429, concurrency_halvings=limiter.halvings,
                   prompt_tokens=state['tot']['prompt_tokens'],
                   candidates_tokens=state['tot']['candidates_tokens'],
                   thoughts_tokens=state['tot']['thoughts_tokens'],
                   est_cost_usd=state['tot']['cost'], leg_budget_usd=leg_budget,
                   elapsed_s=time.monotonic() - t_leg,
                   stop_reason=state['stop'][1] if state['stop'] else None,
                   errors=state['errors'][:20],
                   written_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    append_ledger(ledger_path, summary)
    return summary


def _count(it):
    d = defaultdict(int)
    for x in it:
        d[x] += 1
    return d


# --- answers export ---------------------------------------------------------------------------

ANSWER_FIELDS = ['view_id', 'face_uid', 'pano_id', 'street_edge_id', 'street_side', 'model',
                 'prompt_id', 'finish_reason', 'answer', 'confidence', 'p_present',
                 'prompt_tokens', 'candidates_tokens', 'thoughts_tokens', 'text']


def answers_rows(views, model_key, prompt_id, cache_dir=CACHE_DIR):
    model_id = MODELS[model_key]
    rows = []
    for v in sorted(views, key=lambda v: v['view_id']):
        rec = read_cache(cache_path(cache_dir, model_id, prompt_id, v['view_id']))
        if rec is None:
            continue
        parsed = parse_answer(rec.get('text')) if rec.get('finish_reason') == 'STOP' else None
        rows.append({'view_id': v['view_id'], 'face_uid': v['face_uid'],
                     'pano_id': v['pano_id'], 'street_edge_id': v['street_edge_id'],
                     'street_side': v['street_side'], 'model': model_id,
                     'prompt_id': prompt_id, 'finish_reason': rec.get('finish_reason'),
                     'answer': parsed[0] if parsed else '',
                     'confidence': parsed[1] if parsed else '',
                     'p_present': view_record_score(rec),
                     'prompt_tokens': rec.get('prompt_tokens'),
                     'candidates_tokens': rec.get('candidates_tokens'),
                     'thoughts_tokens': rec.get('thoughts_tokens'),
                     'text': (rec.get('text') or '').replace('\r', ' ').replace('\n', ' ')})
    return rows


def answers_path(model_key, prompt_id, split, data_dir=None):
    return Path(data_dir or DATA_DIR) / f'answers_{model_key}_{prompt_id}_{split}.csv'


def load_answers(model_key, prompt_id, split, data_dir=None):
    p = answers_path(model_key, prompt_id, split, data_dir)
    if not p.exists():
        return None
    rows = nsz.read_csv(p)
    for r in rows:
        r['p_present'] = float(r['p_present']) if r['p_present'] not in ('', None) else None
    return rows


# --- face scores ------------------------------------------------------------------------------

SCORE_DECIMALS = 6   # a Gemini face score is compared with tau at this precision


def face_scores(answer_rows):
    """{face_uid: {score, n_views, n_observed}} pooled exactly as #201 (q75, >= 2 observed)."""
    per = defaultdict(list)
    for r in answer_rows:
        per[r['face_uid']].append(r['p_present'])
    return {fu: {'score': nsz.pool(vals), 'n_views': len(vals),
                 'n_observed': sum(v is not None for v in vals)} for fu, vals in per.items()}


def absent(score, tau):
    """`absent` at tau for a Gemini face score; ties count as absent, as pre-registered.

    Both sides are rounded to SCORE_DECIMALS (the precision tau and the answers CSV are stored
    at), so the side of tau a tied face falls on does not depend on the float path: a face whose
    views say `no` at 98 pools to 0.020000000000000018 straight from the model, 0.02 from the CSV.

        >>> absent(1 - 98 / 100, 0.02), absent(0.0200011, 0.02)
        (True, False)
    """
    return round(score, SCORE_DECIMALS) <= round(tau, SCORE_DECIMALS)


def check_complete(answer_rows, split, label, zs_dir=ZS_DIR):
    """Refuse to score a partial leg: the answers must cover the split's view list exactly,
    one row per view."""
    want = {v['view_id'] for v in view_list(split, zs_dir)}
    ids = [r['view_id'] for r in answer_rows]
    have = set(ids)
    if have != want or len(ids) != len(have):
        raise SystemExit(f'{label}: answers cover {len(have & want)} of {len(want)} {split} '
                         f'views ({len(have - want)} unexpected, {len(ids) - len(have)} '
                         f'duplicated); finish or export the leg first')


def comparison_label(verdict, exploratory):
    """The reported comparison: a BETTER from a P2 dev win is labelled exploratory.

        >>> comparison_label('BETTER', True)
        'BETTER (exploratory: P2 won dev)'
    """
    return 'BETTER (exploratory: P2 won dev)' if verdict == 'BETTER' and exploratory else verdict


def _auc_block(rows, key):
    rr = [r for r in rows if r.get(key) is not None]
    d = [r for r in rr if r['stratum'] == 'D']
    return {
        'n': len(rr),
        'auc_w': nsz.weighted_auc([r[key] for r in rr], [r['truth2'] == 'none' for r in rr],
                                  [r['weight'] for r in rr]) if rr else None,
        'disc_auc': nsz.weighted_auc([r[key] for r in d], [r['truth2'] == 'none' for r in d])
        if d else None,
        'n_disc': len(d)}


def choose_config(dev_rows, configs):
    """Pick the primary (model, prompt) on dev faces that EVERY configuration observes:
    highest population-weighted AUC, ties broken by discordant AUC, then by name.
    `configs` = {name: {face_uid: score or None}}. Coverage is reported beside each."""
    common = [r for r in dev_rows
              if all(configs[c].get(r['face_uid']) is not None for c in configs)]
    table = {}
    for c, sc in configs.items():
        rr = [dict(r, s=sc.get(r['face_uid'])) for r in common]
        own = [dict(r, s=sc.get(r['face_uid'])) for r in dev_rows]
        b = _auc_block(rr, 's')
        bo = _auc_block(own, 's')
        table[c] = {'common_auc_w': b['auc_w'], 'common_disc_auc': b['disc_auc'],
                    'own_auc_w': bo['auc_w'], 'own_disc_auc': bo['disc_auc'],
                    'coverage': sum(sc.get(r['face_uid']) is not None for r in dev_rows)
                    / len(dev_rows) if dev_rows else None}
    key = lambda c: (table[c]['common_auc_w'] if table[c]['common_auc_w'] is not None else -1,  # noqa
                     table[c]['common_disc_auc'] if table[c]['common_disc_auc'] is not None
                     else -1, c)
    best = max(table, key=key)
    return best, table, len(common)


def comparison_verdict(ci_disc_diff, ci_auc_diff):
    """The pre-registered comparison rule (Gemini minus segmentation, paired bootstrap).

        >>> comparison_verdict([0.01, 0.2], [-0.01, 0.05])
        'BETTER'
        >>> comparison_verdict([-0.2, -0.01], [0.0, 0.1])
        'WORSE'
        >>> comparison_verdict([-0.1, 0.1], [0.0, 0.1])
        'NOT SHOWN'
    """
    if ci_disc_diff is None:
        return 'NOT SHOWN'
    if ci_disc_diff[0] > 0 and ci_auc_diff is not None and ci_auc_diff[0] > BETTER_AUC_MARGIN:
        return 'BETTER'
    if ci_disc_diff[1] < 0:
        return 'WORSE'
    return 'NOT SHOWN'


# --- CLI --------------------------------------------------------------------------------------

def cmd_run(args):
    if args.smoke:
        views = smoke_views(args.smoke)
    else:
        views = view_list(args.split)
    if args.limit:
        views = views[:args.limit]
    if args.shard:
        k, n = (int(x) for x in args.shard.split('/'))
        views = shard(views, k, n)
    missing = [v['view_id'] for v in views if not (VIEWS_DIR / f'{v["view_id"]}.jpg').exists()]
    if missing:
        sys.exit(f'{len(missing)} views missing under {VIEWS_DIR}, e.g. {missing[:3]}')
    client = VertexClient()
    s = run_leg(views, args.model, args.prompt, client, leg=args.leg, budget=args.budget,
                concurrency=args.concurrency)
    print(json.dumps(_round(s), indent=1, sort_keys=True))
    if not args.smoke and not args.shard:     # shards: `export` once every shard is done
        rows = answers_rows(views, args.model, args.prompt)
        write_csv(answers_path(args.model, args.prompt, args.split), rows, ANSWER_FIELDS)
    if s['status'] != 'ok':
        sys.exit({'failures': 2, 'budget': 5, 'deadline': 6}.get(s['status'], 3))


def cmd_export(args):
    views = view_list(args.split)
    rows = answers_rows(views, args.model, args.prompt)
    write_csv(answers_path(args.model, args.prompt, args.split), rows, ANSWER_FIELDS)
    print(f'{len(rows)} of {len(views)} views -> {answers_path(args.model, args.prompt, args.split)}')


def cmd_ledger(args):
    """Copy the outside-repo ledger into the branch (LF, as is)."""
    rows = read_ledger_dir(LEDGER_DIR, exclude=OTHER_STUDY_LEGS)
    text = ''.join(json.dumps(_round(r), sort_keys=True) + '\n' for r in rows)
    out = DATA_DIR / 'usage_ledger.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        f.write(text)
    print(f'{len(rows)} rows, ${ledger_spent(rows):.2f} -> {out}')


def _sample_rows():
    rows = []
    for r in nsz.read_csv(ZS_DIR / 'face_sample.csv'):
        r['weight'] = float(r['weight'])
        r['street_edge_id'] = int(r['street_edge_id'])
        rows.append(r)
    return rows


CONFIGS = [('neon', 'p1'), ('neon', 'p2'), ('flash', 'p1'), ('flash', 'p2')]


def cmd_choose(args):
    rows = _sample_rows()
    dev = [r for r in rows if r['split'] == 'dev']
    configs = {}
    for mk, pid in CONFIGS:
        a = load_answers(mk, pid, 'dev')
        if a is None:
            sys.exit(f'missing {answers_path(mk, pid, "dev")}')
        check_complete(a, 'dev', f'{mk}/{pid}')
        configs[f'{mk}/{pid}'] = {fu: f['score'] for fu, f in face_scores(a).items()}
    best, table, n_common = choose_config(dev, configs)
    taus = {}
    for c, sc in configs.items():
        obs = [r for r in dev if sc.get(r['face_uid']) is not None]
        taus[c] = nsz.threshold_for_recall([sc[r['face_uid']] for r in obs],
                                           [r['truth2'] == 'none' for r in obs],
                                           [r['weight'] for r in obs]) if obs else None
    # the other model with its own dev-best prompt (reported leg)
    best_model = best.split('/')[0]
    other_model = 'flash' if best_model == 'neon' else 'neon'
    other_cands = {c: table[c] for c in table if c.startswith(other_model + '/')}
    second = max(other_cands, key=lambda c: (
        other_cands[c]['common_auc_w'] or -1, other_cands[c]['common_disc_auc'] or -1, c))
    out = {'primary': best, 'tau': taus[best], 'second': second, 'tau_second': taus[second],
           'n_dev_faces': len(dev), 'n_dev_common_observed': n_common, 'table': table,
           'taus': taus, 'target_recall': nsz.TARGET_RECALL,
           'config_sha256': {c: config_sha(MODELS[c.split('/')[0]], c.split('/')[1])
                             for c in configs},
           'prompt_sha256': {p: prompt_sha(p) for p in PROMPTS},
           'exploratory_if_better': best.endswith('/p2')}
    write_json(DATA_DIR / 'dev_choice.json', out)
    print(json.dumps(_round(out), indent=1, sort_keys=True))


def gem_block(rows, key, tau):
    """nsz._metric_block for a Gemini score: AUCs on the scores as pooled, precision and
    recall with `absent` decided by absent() (rounded at tau)."""
    m = nsz._metric_block(rows, key, None)
    rr = [r for r in rows if r.get(key) is not None]
    if rr and tau is not None:
        prec, rec = nsz.precision_recall([absent(r[key], tau) for r in rr],
                                         [r['truth2'] == 'none' for r in rr],
                                         [r['weight'] for r in rr])
        m.update(precision=prec, recall=rec)
    return m


def cmd_score(args):  # noqa: C901 (one linear report)
    choice = json.loads((DATA_DIR / 'dev_choice.json').read_text(encoding='utf-8'))
    zs_metrics = json.loads((ZS_DIR / 'metrics.json').read_text(encoding='utf-8'))
    seg_tau = zs_metrics['tau_dev']
    seg = {r['face_uid']: r for r in nsz.read_csv(ZS_DIR / 'face_scores.csv')}
    rows = _sample_rows()

    def gem_scores(cfg, split):
        mk, pid = cfg.split('/')
        a = load_answers(mk, pid, split)
        if a is None:
            return None
        check_complete(a, split, cfg)
        return face_scores(a)

    prim_cfg, sec_cfg = choice['primary'], choice['second']
    gem = gem_scores(prim_cfg, 'test')
    if gem is None:     # the primary leg is decisive; only the second leg may be missing
        sys.exit(f'missing {answers_path(*prim_cfg.split("/"), "test")}')
    gem2 = gem_scores(sec_cfg, 'test') or {}
    flt = lambda x: float(x) if x not in ('', None) else None  # noqa: E731
    for r in rows:
        uid = r['face_uid']
        s = seg[uid]
        r['seg'] = flt(s['score'])
        r['prior_score'] = flt(s['prior_score'])
        g = gem.get(uid) or {}
        r['gem'] = g.get('score')
        r['gem_n_views'] = g.get('n_views', 0)
        r['gem_n_observed'] = g.get('n_observed', 0)
        r['gem_swap'] = (gem.get(nsz.other_face(uid)) or {}).get('score')
        r['gem2'] = (gem2.get(uid) or {}).get('score')
    test = [r for r in rows if r['split'] == 'test']
    tau, tau2 = choice['tau'], choice['tau_second']

    def arm(rr, key, t, swap_key=None, prior=True, gemini=True):
        obs = [r for r in rr if r[key] is not None]
        m = gem_block(obs, key, t) if gemini else nsz._metric_block(obs, key, t)
        out = {'auc_w': m.get('auc'), 'disc_auc': m.get('disc_auc'),
               'precision_w': m.get('precision'), 'recall_w': m.get('recall'),
               'coverage': len(obs) / len(rr) if rr else None}
        if swap_key:
            out['swap_disc_auc'] = nsz._metric_block(obs, swap_key, None).get('disc_auc')
            if out['disc_auc'] is not None and out['swap_disc_auc'] is not None:
                out['disc_minus_swap'] = out['disc_auc'] - out['swap_disc_auc']
        if prior:
            pr = nsz._metric_block(obs, 'prior_score', None).get('auc')
            out['prior_auc_w'] = pr
            if out['auc_w'] is not None and pr is not None:
                out['auc_minus_prior'] = out['auc_w'] - pr
        return out

    def both_fn(rr):
        """One function, one resample: both arms, the paired differences, reported rows."""
        out = {}
        for k, v in arm(rr, 'gem', tau, 'gem_swap').items():
            out['gem_' + k] = v
        for k, v in arm(rr, 'seg', seg_tau, None, prior=False, gemini=False).items():
            out['seg_' + k] = v
        both = [r for r in rr if r['gem'] is not None and r['seg'] is not None]
        g = _auc_block(both, 'gem')
        s = _auc_block(both, 'seg')
        out['paired_n'] = len(both)
        out['paired_gem_auc_w'], out['paired_seg_auc_w'] = g['auc_w'], s['auc_w']
        out['paired_gem_disc_auc'], out['paired_seg_disc_auc'] = g['disc_auc'], s['disc_auc']
        if g['auc_w'] is not None and s['auc_w'] is not None:
            out['diff_auc_w'] = g['auc_w'] - s['auc_w']
        if g['disc_auc'] is not None and s['disc_auc'] is not None:
            out['diff_disc_auc'] = g['disc_auc'] - s['disc_auc']
        return out

    point = both_fn(test)
    reps = nsz.bootstrap(test, both_fn, args.n_boot)
    cis = {k: nsz.ci(reps, k) for k in point if isinstance(point[k], float)}
    gem_cov = point['gem_coverage']
    beats_prior = cis.get('gem_auc_minus_prior') is not None and cis['gem_auc_minus_prior'][0] > 0
    verdict, clauses = nsz.decide(point['gem_precision_w'], point['gem_disc_auc'],
                                  point['gem_swap_disc_auc'], beats_prior, gem_cov)
    comparison = comparison_verdict(cis.get('diff_disc_auc'), cis.get('diff_auc_w'))

    # reported rows (not decisive)
    both = [r for r in test if r['gem'] is not None and r['seg'] is not None]
    w = [r['weight'] for r in both]
    y = [r['truth2'] == 'none' for r in both]

    def pr(pred):
        p, rc = nsz.precision_recall(pred, y, w)
        return {'precision_w': p, 'recall_w': rc, 'n': len(both)}
    gem_abs = [absent(r['gem'], tau) for r in both]
    seg_abs = [r['seg'] <= seg_tau for r in both]
    reported = {
        'on_paired_faces': {
            'gemini_at_own_tau': pr(gem_abs), 'segmentation_at_own_tau': pr(seg_abs),
            'ensemble_both_absent': pr([a and b for a, b in zip(gem_abs, seg_abs)])},
        'gemini_ties': {
            'distinct_face_scores': len({r['gem'] for r in test if r['gem'] is not None}),
            'faces_at_tau': sum(1 for r in test if r['gem'] is not None
                                and round(r['gem'], SCORE_DECIMALS) == round(tau, SCORE_DECIMALS)),
            'faces_observed': sum(r['gem'] is not None for r in test)},
        'cross_errors': {},
    }
    seg_err = [r for r in both if (r['seg'] <= seg_tau) != (r['truth2'] == 'none')]
    gem_err = [r for r in both if absent(r['gem'], tau) != (r['truth2'] == 'none')]
    reported['cross_errors'] = {
        'segmentation_errors': len(seg_err),
        'gemini_right_on_them': sum(absent(r['gem'], tau) == (r['truth2'] == 'none')
                                    for r in seg_err),
        'gemini_errors': len(gem_err),
        'segmentation_right_on_them': sum((r['seg'] <= seg_tau) == (r['truth2'] == 'none')
                                          for r in gem_err),
        'seg_false_present': sum(r['truth2'] == 'none' for r in seg_err),
        'seg_false_present_gemini_absent': sum(r['truth2'] == 'none' and absent(r['gem'], tau)
                                               for r in seg_err),
        'seg_false_absent': sum(r['truth2'] == 'present' for r in seg_err),
        'seg_false_absent_gemini_present': sum(r['truth2'] == 'present'
                                               and not absent(r['gem'], tau)
                                               for r in seg_err)}
    second = None
    if gem2:
        second = arm(test, 'gem2', tau2, None)
        second['config'] = sec_cfg
        b2 = [r for r in test if r['gem2'] is not None and r['seg'] is not None]
        second['paired_n'] = len(b2)
        second['paired_auc_w'] = _auc_block(b2, 'gem2')['auc_w']
        second['paired_disc_auc'] = _auc_block(b2, 'gem2')['disc_auc']
        second['paired_seg_auc_w'] = _auc_block(b2, 'seg')['auc_w']
        second['paired_seg_disc_auc'] = _auc_block(b2, 'seg')['disc_auc']

    def slice_by(keyfn):
        g = defaultdict(list)
        for r in test:
            g[keyfn(r)].append(r)
        out = {}
        for k, rr in sorted(g.items()):
            obs = [r for r in rr if r['gem'] is not None]
            m = gem_block(obs, 'gem', tau) if obs else {}
            m['n_faces'] = len(rr)
            m['coverage'] = len(obs) / len(rr)
            out[k] = m
        return out
    metrics = {
        'pre_registered': {'primary': prim_cfg, 'tau': tau, 'second': sec_cfg,
                           'tau_second': tau2, 'segmentation_tau': seg_tau,
                           'n_boot': args.n_boot, 'seed': nsz.SEED,
                           'better_auc_margin': BETTER_AUC_MARGIN,
                           'exploratory_if_better': choice['exploratory_if_better']},
        'n_test': len(test), 'point': point, 'ci95': cis,
        'gemini_verdict': verdict, 'gemini_clauses': clauses, 'gemini_beats_prior': beats_prior,
        'comparison': comparison_label(comparison, choice['exploratory_if_better']),
        'reported': reported, 'second_model': second,
        'slices': {'way_type': slice_by(lambda r: r['way_type']),
                   'stratum': slice_by(lambda r: r['stratum'])},
    }
    write_json(DATA_DIR / 'metrics.json', metrics)
    keep = ['face_uid', 'stratum', 'weight', 'split', 'truth2', 'way_type', 'seg', 'gem',
            'gem_n_views', 'gem_n_observed', 'gem_swap', 'gem2']
    write_csv(DATA_DIR / 'face_scores.csv', rows, keep)
    print(json.dumps(_round({'gemini_verdict': verdict, 'comparison': metrics['comparison'],
                             'point': point, 'ci95': cis}), indent=1, sort_keys=True))


FIG_COLORS = {'segmentation': '#257de0', 'gemini': '#f47230'}   # validated categorical slots 1-2


def figure_rows(metrics):
    """The numbers the comparison figure draws, one row per (panel, metric, arm)."""
    p, c = metrics['point'], metrics['ci95']
    rows = []
    for metric, label in (('auc_w', 'weighted AUC'), ('disc_auc', 'discordant AUC')):
        for arm, key in (('segmentation', f'paired_seg_{metric}'),
                         ('gemini', f'paired_gem_{metric}')):
            lo, hi = c.get(key) or (None, None)
            rows.append({'panel': 'arms', 'metric': label, 'arm': arm, 'point': p.get(key),
                         'ci_lo': lo, 'ci_hi': hi, 'n_faces': p['paired_n']})
        key = f'diff_{metric}'
        lo, hi = c.get(key) or (None, None)
        rows.append({'panel': 'difference', 'metric': label, 'arm': 'gemini minus segmentation',
                     'point': p.get(key), 'ci_lo': lo, 'ci_hi': hi, 'n_faces': p['paired_n']})
    return rows


def cmd_figures(args):
    """Regenerate the comparison figure from the committed metrics.json (no network)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = json.loads((DATA_DIR / 'metrics.json').read_text(encoding='utf-8'))
    rows = figure_rows(metrics)
    fig_dir = DATA_DIR / 'figures'
    write_csv(fig_dir / 'auc_comparison.csv', rows,
              ['panel', 'metric', 'arm', 'point', 'ci_lo', 'ci_hi', 'n_faces'])
    plt.rcParams.update({'font.size': 10, 'svg.hashsalt': 'nosidewalk-gemini',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'width_ratios': [3, 2]})
    metrics_order = ['weighted AUC', 'discordant AUC']
    for i, m in enumerate(metrics_order):
        for j, arm in enumerate(('segmentation', 'gemini')):
            r = next(x for x in rows if x['panel'] == 'arms' and x['metric'] == m
                     and x['arm'] == arm)
            y = i + (0.18 if j == 0 else -0.18)
            a1.plot([r['ci_lo'], r['ci_hi']], [y, y], color=FIG_COLORS[arm], lw=2,
                    solid_capstyle='round')
            a1.plot([r['point']], [y], 'o', color=FIG_COLORS[arm], ms=8,
                    markeredgecolor='white', markeredgewidth=2)
            a1.annotate(f"{'segmentation' if arm == 'segmentation' else 'Gemini'} "
                        f"{r['point']:.3f}", (r['ci_hi'], y), xytext=(6, 0),
                        textcoords='offset points', va='center', color='#333333')
    a1.axvline(0.80, color='#9c9c9c', lw=1, ls='--')
    a1.annotate('0.80: PR 201 CONTINUE bar (discordant AUC)', (0.80, 1.5), xytext=(4, 0),
                textcoords='offset points', fontsize=8, color='#666666', va='center')
    a1.set_yticks(range(len(metrics_order)), metrics_order)
    a1.set_ylim(-0.6, 1.7)
    a1.invert_yaxis()
    a1.set_xlabel('AUC, SDOT-absent vs present (95% CI, cluster bootstrap)')
    a1.set_title(f"Both arms on the same {rows[0]['n_faces']} test faces", loc='left')
    for i, m in enumerate(metrics_order):
        r = next(x for x in rows if x['panel'] == 'difference' and x['metric'] == m)
        a2.plot([r['ci_lo'], r['ci_hi']], [i, i], color='#333333', lw=2,
                solid_capstyle='round')
        a2.plot([r['point']], [i], 'o', color='#333333', ms=8, markeredgecolor='white',
                markeredgewidth=2)
        a2.annotate(f"{r['point']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
                    (r['point'], i), xytext=(0, 10), textcoords='offset points',
                    ha='center', color='#333333', fontsize=9)
    a2.axvline(0, color='#9c9c9c', lw=1)
    a2.axvline(BETTER_AUC_MARGIN, color='#9c9c9c', lw=1, ls=':')
    a2.annotate('-0.02 margin (weighted AUC)', (BETTER_AUC_MARGIN, 1.45), xytext=(4, 0),
                textcoords='offset points', fontsize=8, color='#666666', ha='left')
    a2.set_yticks(range(len(metrics_order)), metrics_order)
    a2.set_ylim(-0.6, 1.6)
    a2.invert_yaxis()
    a2.set_xlabel('Gemini minus segmentation')
    a2.set_title(f"Paired difference: {metrics['comparison']}", loc='left')
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / 'auc_comparison.png', dpi=200, metadata={'Software': None})
    buf = io.StringIO()
    fig.savefig(buf, format='svg', metadata={'Date': None, 'Creator': None})
    with open(fig_dir / 'auc_comparison.svg', 'w', newline='', encoding='utf-8') as f:
        f.write(buf.getvalue())
    plt.close(fig)
    print(f'figures -> {fig_dir}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('run')
    s.add_argument('--model', choices=sorted(MODELS), required=True)
    s.add_argument('--prompt', choices=sorted(PROMPTS), required=True)
    s.add_argument('--split', choices=('dev', 'test', 'test-other'), default='dev')
    s.add_argument('--smoke', type=int, default=0, help='N seeded dev views (no CSV written)')
    s.add_argument('--limit', type=int, default=0)
    s.add_argument('--leg', required=True)
    s.add_argument('--budget', type=float, required=True, help='USD cap for this leg')
    s.add_argument('--concurrency', type=int, default=CONCURRENCY)
    s.add_argument('--shard', default='', help='k/n: run views k, k+n, ... of the sorted list')
    s = sub.add_parser('export')
    s.add_argument('--model', choices=sorted(MODELS), required=True)
    s.add_argument('--prompt', choices=sorted(PROMPTS), required=True)
    s.add_argument('--split', choices=('dev', 'test', 'test-other'), required=True)
    sub.add_parser('ledger')
    sub.add_parser('choose')
    s = sub.add_parser('score')
    s.add_argument('--n-boot', type=int, default=nsz.N_BOOT)
    sub.add_parser('figures')
    args = ap.parse_args(argv)
    {'run': cmd_run, 'export': cmd_export, 'ledger': cmd_ledger, 'choose': cmd_choose,
     'score': cmd_score, 'figures': cmd_figures}[args.cmd](args)


if __name__ == '__main__':
    main()
