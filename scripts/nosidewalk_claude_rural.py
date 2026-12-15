"""Does the Sonnet 5.5 NoSidewalk teacher (#220, PR 230) hold up off Seattle? Laurens, IA.

docs/nosidewalk-claude-rural.md holds the pre-registration and the results. A STUDY, not
production: Claude is a teacher, never part of the shipped pipeline (#220).

Everything that decides a score is reused, not reimplemented:

- the request (P1 byte for byte, structured output, effort low, max_tokens) is
  ``nosidewalk_claude.request_params('sonnet', ...)``; records, USD and the ledger row come from
  ``nosidewalk_claude.record_from_message`` / ``ledger_row``;
- the parser, ``p_present``, q75 face pooling and ``absent()`` are ``nosidewalk_gemini``'s;
- AUC, threshold, precision/recall and the stratified street bootstrap are
  ``nosidewalk_zeroshot``'s;
- views are rendered by ``nosidewalk_zeroshot.render_views`` with #209's frozen view table
  (``docs/data/nosidewalk_laurens/views_*.csv``: 1024 px, 90 deg FOV, pitch -30 deg, along the
  face's outward normal) and #209's image prep (BILINEAR to 4096x2048, JPEG quality 95).

Only imagery already on this machine is used: no download of any kind (pre-registration).

Score direction: ``p_present`` is the model's probability that a sidewalk is PRESENT. NoSidewalk
(absent) is the positive class, so a LOWER score means absent, AUC is P(score_absent <
score_present), and a face is called absent when its pooled score is <= tau.

Subcommands:

    python scripts/nosidewalk_claude_rural.py render --inventory <panos.json>   # views + manifest
    python scripts/nosidewalk_claude_rural.py batch          # Message Batches API (needs a key)
    python scripts/nosidewalk_claude_rural.py export         # answers CSV from the cache
    python scripts/nosidewalk_claude_rural.py score          # metrics.json, face_scores.csv
    python scripts/nosidewalk_claude_rural.py ledger         # copy the usage ledger in
"""
import argparse
import base64
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np  # noqa: E402

import nosidewalk_claude as nc  # noqa: E402
import nosidewalk_gemini as ng  # noqa: E402
import nosidewalk_zeroshot as nsz  # noqa: E402

MK = 'sonnet'                                   # the teacher PR 230's rule picked
SEATTLE_TAU = 0.28                              # PR 230 dev_choice.json taus.sonnet (frozen)
LAURENS_DIR = REPO_ROOT / 'docs' / 'data' / 'nosidewalk_laurens'
DATA_DIR = REPO_ROOT / 'docs' / 'overnight' / 'data' / 'nosidewalk_claude_rural'
WORK = ng.WORK_ROOT
VIEWS_DIR = WORK / 'views' / 'laurens_local'
CACHE_DIR = WORK / 'claude_cache_rural'
LEDGER_PATH = WORK / 'claude_ledger' / 'rural.jsonl'
BATCH_STATE = WORK / 'claude_batches' / 'rural-sonnet.json'

# --- pre-registered constants -----------------------------------------------------------------
CAP_USD = 10.0                                  # approved by Jon Froehlich for this check
ABORT_AT_USD = 9.0                              # no batch starts if spend could pass this
PLAN_MAX_USD = 8.0                              # projected spend ceiling for the sample
TARGET_SIZE = (4096, 2048)                      # #209's equirect size before rendering
GRAVEL_RELABEL = ('laurens:67:left', 'laurens:128:left')   # Jon, #220, 2026-12-12 decision 2
NI_MARGIN_AUC = -0.05                           # Laurens minus Seattle, CI lower bound must exceed
TEACHER_AUC = 0.95                              # PR 230's teacher-grade bars
TEACHER_PRECISION = 0.90
UNFIT_AUC_UPPER = 0.90                          # unfit when an AUC CI's upper bound is below this
TRANSFER_RECALL = 0.52                          # 0.67 target recall minus 0.15
MIN_DEV_EACH = 5                                # dev faces of each class needed to choose a tau
MIN_DISC_STREETS = 5                            # discordant test streets needed to report it

# Amendment A1 (2026-12-12): the full run on #209's own 3,006 views (exact bytes, copied from
# klone). The 326-view run above stays as the recorded pilot. Each run has its own view list,
# cache, answers file and batch state; both write the one ledger, tagged by run.
VIEWS_209 = WORK / 'views' / 'laurens_209'
FULL_CAP_USD = 8.0                              # approved by Jon Froehlich for A1
FULL_ABORT_AT_USD = 7.0                         # A1's own spend (run 'full' ledger rows)
FULL_EST_SAFETY = 1.25                          # x the pilot's measured batch USD per view
RUNS = {
    'pilot': {'views_csv': 'views.csv', 'cache': 'batch', 'answers': 'answers_sonnet_p1_laurens.csv',
              'state': 'rural-sonnet.json', 'tag': 'laurens', 'abort': ABORT_AT_USD},
    'full': {'views_csv': 'views_full.csv', 'cache': 'full209-batch',
             'answers': 'answers_sonnet_p1_laurens_full.csv', 'state': 'rural-sonnet-full.json',
             'tag': 'laurens209', 'abort': FULL_ABORT_AT_USD},
    # Amendment A2 (2026-12-12): Columbus, OH (scripts/nosidewalk_claude_columbus.py builds,
    # renders and scores it; this file only sends it, through the same batch path)
    'columbus': {'views_csv': 'columbus/views_columbus.csv', 'cache': 'columbus-batch',
                 'answers': 'columbus/answers_sonnet_p1_columbus.csv',
                 'state': 'rural-sonnet-columbus.json', 'tag': 'columbus',
                 'abort': 7.0},             # Jon: cap $8 on the claude20 credit, abort at $7
}
VIEWS_COLUMBUS = WORK / 'views' / 'columbus'
RUN = 'pilot'                                   # set by --run


def run_cfg():
    return RUNS[RUN]


def view_path(v):
    """The JPEG a view row points at: the pilot's re-render, or #209's own file."""
    if v.get('arm') == 'full209':
        return VIEWS_209 / 'views' / v['source'] / f"{v['view_id']}.jpg"
    if v.get('arm') == 'columbus':
        return VIEWS_COLUMBUS / 'views' / f"{v['view_id']}.jpg"
    return VIEWS_DIR / f"{v['view_id']}.jpg"


# --- render -----------------------------------------------------------------------------------

def view_table():
    rows = []
    for src in ('mly', 'gsv'):
        rows += nsz.read_csv(LAURENS_DIR / f'views_{src}.csv')
    return rows


def pick_copy(entries):
    """The local copy to render from: the largest native (wider than 4096 px, never a
    review-sheet .js) by width then path, else the review sheet's 2048 px copy (low-res arm),
    else None. Thumbnails narrower than 2048 px are never used."""
    nat = sorted((p for p, s in entries if s and s[0] > 4096 and not p.endswith('.js')),
                 key=lambda p: (-dict((q, s) for q, s in entries)[p][0], p))
    if nat:
        return nat[0], 'native'
    js = sorted(p for p, s in entries if p.endswith('.js'))
    return (js[0], 'lowres') if js else (None, None)


def load_image(path):
    from PIL import Image
    import io
    Image.MAX_IMAGE_PIXELS = None
    if path.endswith('.js'):            # review sheet: window.PANO[id] = "data:image/jpeg;base64,..."
        s = Path(path).read_text(encoding='utf-8')
        b = s.split('base64,', 1)[1].strip().rstrip(';').rstrip('"')
        return Image.open(io.BytesIO(base64.b64decode(b))).convert('RGB')
    return Image.open(path).convert('RGB')


def cmd_render(args):
    from PIL import Image
    inv = json.loads(Path(args.inventory).read_text(encoding='utf-8'))
    by_pano = defaultdict(list)
    for v in view_table():
        by_pano[v['pano_id']].append(v)
    VIEWS_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for pid in sorted(inv):
        path, arm = pick_copy(inv[pid])
        if path is None:
            continue
        img = load_image(path)
        src_size = list(img.size)
        if img.size != TARGET_SIZE:
            img = img.resize(TARGET_SIZE, Image.BILINEAR)
        specs = [(v['view_id'], float(v['view_heading_deg'])) for v in by_pano[pid]]
        for name, arr in nsz.render_views(np.asarray(img), specs).items():
            dst = VIEWS_DIR / f'{name}.jpg'
            Image.fromarray(arr).save(dst, quality=95)
            data = dst.read_bytes()
            out.append({'view_id': name, 'pano_id': pid, 'arm': arm, 'source_path': path,
                        'source_size': src_size, 'bytes': len(data),
                        'sha256': hashlib.sha256(data).hexdigest()})
    vt = {v['view_id']: v for v in view_table()}
    rows = [{**{k: vt[o['view_id']][k] for k in ('view_id', 'source', 'pano_id', 'street_edge_id',
                                                 'street_side', 'face_uid')},
             'arm': o['arm'], 'source_w': o['source_size'][0], 'bytes': o['bytes'],
             'sha256': o['sha256'], 'source_path': o['source_path']} for o in out]
    nsz.write_csv(DATA_DIR / 'views.csv', rows, list(rows[0]))
    print(f'{len(rows)} views from {len({r["pano_id"] for r in rows})} panos '
          f'{dict(Counter(r["arm"] for r in rows))} -> {DATA_DIR / "views.csv"}')


def load_views(arms=('native', 'lowres', 'full209', 'columbus')):
    return [v for v in nsz.read_csv(DATA_DIR / run_cfg()['views_csv']) if v['arm'] in arms]


def cmd_register_full(args):
    """A1: list #209's own views, each checked against #209's input manifest (sha256 and
    byte length). Refuses on any mismatch; views #209 never rendered are counted."""
    import gzip
    man = json.load(gzip.open(LAURENS_DIR / 'input_manifest.json.gz'))['files']
    mv = {k.rsplit('/', 1)[1][:-4]: v for k, v in man.items() if '/views/' in k}
    rows, missing, bad = [], [], []
    for v in view_table():
        row = {**{k: v[k] for k in ('view_id', 'source', 'pano_id', 'street_edge_id',
                                    'street_side', 'face_uid')}, 'arm': 'full209'}
        path = view_path(row)
        if not path.exists() or v['view_id'] not in mv:
            missing.append(v['view_id'])
            continue
        data = path.read_bytes()
        h = hashlib.sha256(data).hexdigest()
        if h != mv[v['view_id']]['sha256'] or len(data) != mv[v['view_id']]['bytes']:
            bad.append(v['view_id'])
            continue
        rows.append({**row, 'source_w': '', 'bytes': len(data), 'sha256': h,
                     'source_path': f"laurens_209/views/{v['source']}/{v['view_id']}.jpg"})
    if bad:
        sys.exit(f'{len(bad)} views differ from #209 input_manifest, e.g. {bad[:3]}')
    nsz.write_csv(DATA_DIR / RUNS['full']['views_csv'], rows, list(rows[0]))
    print(f'{len(rows)} views match #209 input_manifest; {len(missing)} in views_*.csv with no '
          f'file: {missing}')


def verify_views():
    bad = [v['view_id'] for v in load_views()
           if hashlib.sha256(view_path(v).read_bytes()).hexdigest() != v['sha256']]
    if bad:
        sys.exit(f'{len(bad)} views differ from views.csv, e.g. {bad[:3]}')


# --- calls ------------------------------------------------------------------------------------

def cache_path(view_id):
    return (CACHE_DIR / nc.MODELS[MK] / f"{run_cfg()['cache']}-{nc.config_sha(MK)[:12]}"
            / f'{view_id}.json')


def image_b64(v):
    return base64.standard_b64encode(view_path(v).read_bytes()).decode()


def spent(run=None):
    """USD from usage on this run's call rows (the pilot's rows carry split 'laurens')."""
    tag = RUNS[run or RUN]['tag']
    return nc.spent([r for r in nc.read_ledger(LEDGER_PATH) if r.get('split') == tag])


def estimate(n):
    """Pilot run: PR 230's chunk estimate, n x Sonnet's pilot mean synchronous USD x 0.5 x 2.
    Full run (A1) and Columbus (A2): n x this study's pilot-run batch USD per view x
    FULL_EST_SAFETY."""
    if RUN != 'pilot':
        rows = [r for r in nc.read_ledger(LEDGER_PATH)
                if r.get('kind') == 'call' and r.get('split') == RUNS['pilot']['tag']]
        return n * (sum(r['usd'] for r in rows) / len(rows)) * FULL_EST_SAFETY
    m = nc.pilot_mean_cost(MK, nc.read_ledger(nc.LEDGER_PATH))
    if m is None:
        sys.exit('PR 230 pilot ledger not found: cannot estimate')
    return n * m * nc.BATCH_DISCOUNT * nc.BATCH_SAFETY


def cmd_batch(args):
    nc.check_prompt()
    verify_views()
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = nc.make_client()
    cfg = run_cfg()
    state_path = BATCH_STATE.with_name(cfg['state'])
    state = nc.read_json(state_path) or {'batches': []}
    abort = cfg['abort']

    def collect(b):
        nc.wait_batch(client, b['id'])
        counts = Counter()
        for res in client.messages.batches.results(b['id']):
            counts[res.result.type] += 1
            if res.result.type != 'succeeded':
                nc.append_ledger({'kind': 'batch_error', 'batch_id': b['id'],
                                  'view_id': res.custom_id, 'type': res.result.type,
                                  'error': str(getattr(res.result, 'error', ''))[:500],
                                  'usd': 0.0}, LEDGER_PATH)
                continue
            path = cache_path(res.custom_id)
            if path.exists():
                continue
            rec = nc.record_from_message(res.result.message, view_id=res.custom_id,
                                         model_key=MK, mode='batch', batch_id=b['id'])
            nc.write_json_atomic(path, rec)
            nc.append_ledger(nc.ledger_row(rec, cfg['tag']), LEDGER_PATH)
        b['counts'], b['collected'] = dict(counts), True
        nc.write_json_atomic(state_path, state)
        print(f'  {b["id"]} collected: {dict(counts)}; spent ${spent():.4f}', flush=True)

    for b in state['batches']:
        if not b.get('collected'):
            collect(b)
    todo = [v for v in load_views() if not cache_path(v['view_id']).exists()]
    pending = 0.0
    for chunk in _chunks(todo):
        est = estimate(len(chunk))
        if spent() + pending + est > abort and pending:
            # collect what is in flight, so measured spend replaces the estimates
            for b in state['batches']:
                if not b.get('collected'):
                    collect(b)
            pending = 0.0
        now = spent()
        if now + pending + est > abort:
            print(f'STOP: spent ${now:.2f} + pending ${pending:.2f} + estimate ${est:.2f} '
                  f'> ${abort}')
            break
        reqs = [Request(custom_id=v['view_id'], params=MessageCreateParamsNonStreaming(
            **nc.request_params(MK, image_b64(v)))) for v in chunk]
        batch = client.messages.batches.create(requests=reqs)
        print(f'submitted {batch.id}: {len(chunk)} views (estimate ${est:.2f}, spent '
              f'${now:.2f})', flush=True)
        state['batches'].append({'id': batch.id, 'n': len(chunk), 'estimate_usd': est,
                                 'submitted_at': datetime.now(timezone.utc).isoformat(
                                     timespec='seconds')})
        nc.write_json_atomic(state_path, state)
        nc.append_ledger({'kind': 'batch_submitted', 'batch_id': batch.id, 'n': len(chunk),
                          'split': cfg['tag'], 'estimate_usd': est, 'usd': 0.0}, LEDGER_PATH)
        pending += est
    for b in state['batches']:
        if not b.get('collected'):
            collect(b)
    cmd_export(args)


def _chunks(views):
    """Consecutive chunks under nc.BATCH_MAX_BYTES of base64 image (PR 230's rule)."""
    chunks, cur, size = [], [], 0
    for v in views:
        b = 4 * ((view_path(v).stat().st_size + 2) // 3) + 2048
        if cur and size + b > nc.BATCH_MAX_BYTES:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(v)
        size += b
    if cur:
        chunks.append(cur)
    return chunks


def cmd_export(args):
    rows = []
    for v in load_views():
        rec = nc.read_json(cache_path(v['view_id']))
        if rec is None:
            continue
        parsed = ng.parse_answer(rec['text']) if rec['finish_reason'] == 'STOP' else None
        rows.append({**{k: v[k] for k in ('view_id', 'source', 'arm', 'face_uid', 'pano_id',
                                          'street_edge_id', 'street_side')},
                     'model': rec['model'], 'stop_reason': rec['stop_reason'],
                     'answer': parsed[0] if parsed else '',
                     'confidence': parsed[1] if parsed else '',
                     'p_present': ng.view_record_score(rec),
                     'input_tokens': rec['input_tokens'], 'output_tokens': rec['output_tokens'],
                     'usd': rec['usd'],
                     'text': (rec['text'] or '').replace('\r', ' ').replace('\n', ' ')})
    ng.write_csv(DATA_DIR / run_cfg()['answers'], rows, list(rows[0]))
    print(f'{len(rows)} of {len(load_views())} views exported')


# --- scoring ----------------------------------------------------------------------------------

def laurens_faces(truth_key='truth', relabel=True):
    """{face_uid: row} for study faces, with truth2 = 'none' (absent) / 'present' and
    stratum = 'D' for discordant (AP) streets, else the street pattern. Weight 1: the study
    population is every expert-complete street, so there is no sampling weight."""
    out = {}
    for r in nsz.read_csv(LAURENS_DIR / 'faces.csv'):
        if r['in_study'] != 'True':
            continue
        if truth_key == 'truth_partial':        # A1: partial absent faces vs present faces
            t = r['truth'] if (r['truth'] == 'present' or r['tier'] == 'partial') else 'excluded'
        else:
            t = r[truth_key]
        if relabel and r['face_uid'] in GRAVEL_RELABEL:
            # A1: a gravel gap is a partial side, so on the full run it joins the partial tier
            # and leaves the full one (the pilot's truth_full kept it, as first registered)
            t = 'excluded' if (RUN == 'full' and truth_key == 'truth_full') else 'absent'
        if t not in ('absent', 'present'):
            continue
        out[r['face_uid']] = {'face_uid': r['face_uid'], 'split': r['split'],
                              'street_edge_id': int(r['street_edge_id']),
                              'stratum': 'D' if r['pattern'] == 'AP' else r['pattern'],
                              'truth2': 'none' if t == 'absent' else 'present', 'weight': 1.0,
                              'tier': r['tier']}
    return out


def answers(arms=('native', 'full209'), sources=('mly', 'gsv')):
    rows = nsz.read_csv(DATA_DIR / run_cfg()['answers'])
    for r in rows:
        r['p_present'] = float(r['p_present']) if r['p_present'] not in ('', None) else None
    return [r for r in rows if r['arm'] in arms and r['source'] in sources]


def face_rows(ans, faces):
    fs = ng.face_scores(ans)
    out = []
    for fu, f in faces.items():
        s = (fs.get(fu) or {}).get('score')
        if s is not None:
            out.append({**f, 'score': s})
    return out


def view_rows(ans, faces):
    return [{**faces[r['face_uid']], 'score': r['p_present'], 'view_id': r['view_id']}
            for r in ans if r['face_uid'] in faces and r['p_present'] is not None]


def block(rows, tau, prefix):
    """AUC (unit weights for Laurens), discordant AUC, precision/recall at tau."""
    out = {f'{prefix}_n': len(rows),
           f'{prefix}_n_absent': sum(r['truth2'] == 'none' for r in rows)}
    if not rows:
        return out
    y = [r['truth2'] == 'none' for r in rows]
    s = [r['score'] for r in rows]
    w = [r['weight'] for r in rows]
    out[f'{prefix}_auc'] = nsz.weighted_auc(s, y, w)
    d = [r for r in rows if r['stratum'] == 'D']
    out[f'{prefix}_disc_auc'] = nsz.weighted_auc([r['score'] for r in d],
                                                 [r['truth2'] == 'none' for r in d]) if d else None
    if tau is not None:
        p, rc = nsz.precision_recall([ng.absent(x, tau) for x in s], y, w)
        out[f'{prefix}_precision'], out[f'{prefix}_recall'] = p, rc
    return out


def seattle_reps(n_boot):
    """Sonnet's Seattle test numbers from PR 230's committed files, with the same bootstrap:
    face level (population-weighted, q75) and view level (unweighted, each view against its
    face's SDOT truth)."""
    cdir = nc.DATA_DIR
    faces = []
    for r in nsz.read_csv(cdir / 'face_scores.csv'):
        if r['sonnet'] in ('', None):
            continue
        faces.append({'face_uid': r['face_uid'], 'stratum': r['stratum'],
                      'weight': float(r['weight']), 'truth2': r['truth2'],
                      'street_edge_id': int(r['face_uid'].split(':')[1]),
                      'score': float(r['sonnet'])})
    truth = {f['face_uid']: f for f in faces}
    views = [{**truth[a['face_uid']], 'score': float(a['p_present']), 'weight': 1.0}
             for a in nsz.read_csv(cdir / 'answers_sonnet_p1_test.csv')
             if a['face_uid'] in truth and a['p_present'] not in ('', None)]

    def fn_f(rr):
        return block(rr, SEATTLE_TAU, 'face')

    def fn_v(rr):
        return block(rr, SEATTLE_TAU, 'view')
    return (fn_f(faces), nsz.bootstrap(faces, fn_f, n_boot)), \
        (fn_v(views), nsz.bootstrap(views, fn_v, n_boot))


def diff_ci(reps_a, reps_b, key):
    """CI of a - b from two independent bootstraps (rep i of each, both seeded identically
    but over different rows, so the pairs are independent draws)."""
    d = [a[key] - b[key] for a, b in zip(reps_a, reps_b)
         if a.get(key) is not None and b.get(key) is not None]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) >= 10 else None


def choose_tau(dev_faces):
    obs = [r for r in dev_faces if r.get('score') is not None]
    na = sum(r['truth2'] == 'none' for r in obs)
    if na < MIN_DEV_EACH or len(obs) - na < MIN_DEV_EACH:
        return None, {'n_absent': na, 'n_present': len(obs) - na, 'reason': 'too few dev faces'}
    tau = nsz.threshold_for_recall([r['score'] for r in obs],
                                   [r['truth2'] == 'none' for r in obs],
                                   [r['weight'] for r in obs])
    return tau, {'n_absent': na, 'n_present': len(obs) - na}


def analyse(ans, faces, n_boot, seattle):
    """All registered numbers for one answer set and truth: dev tau, test face and view
    blocks with CIs, non-inferiority against Seattle, tau transfer, verdict."""
    fr = face_rows(ans, faces)
    dev = [r for r in fr if r['split'] == 'dev']
    test = [r for r in fr if r['split'] == 'test']
    vtest = [r for r in view_rows(ans, faces) if r['split'] == 'test']
    tau_dom, dev_info = choose_tau(dev)

    def fn_f(rr):
        out = block(rr, SEATTLE_TAU, 'face')
        if tau_dom is not None:
            out.update({k.replace('face_', 'face_dom_'): v
                        for k, v in block(rr, tau_dom, 'face').items()
                        if k in ('face_precision', 'face_recall')})
        return out

    def fn_v(rr):
        out = block(rr, SEATTLE_TAU, 'view')
        if tau_dom is not None:
            out.update({k.replace('view_', 'view_dom_'): v
                        for k, v in block(rr, tau_dom, 'view').items()
                        if k in ('view_precision', 'view_recall')})
        return out
    pf, rf = fn_f(test), nsz.bootstrap(test, fn_f, n_boot)
    pv, rv = fn_v(vtest), nsz.bootstrap(vtest, fn_v, n_boot)
    point = {**pf, **pv}
    ci = {**{k: nsz.ci(rf, k) for k in pf if isinstance(pf[k], float)},
          **{k: nsz.ci(rv, k) for k in pv if isinstance(pv[k], float)}}
    (sf_point, sf_reps), (sv_point, sv_reps) = seattle
    ni = {'face_auc_diff': pf.get('face_auc', np.nan) - sf_point['face_auc']
          if pf.get('face_auc') is not None else None,
          'face_auc_diff_ci': diff_ci(rf, sf_reps, 'face_auc'),
          'view_auc_diff': pv.get('view_auc', np.nan) - sv_point['view_auc']
          if pv.get('view_auc') is not None else None,
          'view_auc_diff_ci': diff_ci(rv, sv_reps, 'view_auc')}
    for k in ('face', 'view'):
        c = ni[f'{k}_auc_diff_ci']
        ni[f'{k}_non_inferior'] = None if c is None else bool(c[0] > NI_MARGIN_AUC)
    disc_streets = len({r['street_edge_id'] for r in test if r['stratum'] == 'D'})
    return {'tau_domain': tau_dom, 'dev': dev_info, 'n_test_faces': len(test),
            'n_test_views': len(vtest), 'n_disc_test_streets': disc_streets,
            'disc_reported': disc_streets >= MIN_DISC_STREETS,
            'point': point, 'ci95': ci, 'non_inferiority': ni,
            'tau_transfer': tau_transfer(point, tau_dom),
            'verdict': verdict(point, ci, ni, tau_dom)}


def tau_transfer(point, tau_dom):
    p, r = point.get('face_precision'), point.get('face_recall')
    ok = p is not None and r is not None and p >= TEACHER_PRECISION and r >= TRANSFER_RECALL
    pd, rd = point.get('face_dom_precision'), point.get('face_dom_recall')
    dom_ok = pd is not None and rd is not None and pd >= TEACHER_PRECISION \
        and rd >= TRANSFER_RECALL
    if ok:
        label = 'TRANSFERS'
    elif dom_ok:
        label = 'NEEDS PER-DOMAIN TAU'
    else:
        label = 'NEITHER TAU MEETS THE BARS'
    return {'label': label, 'seattle_tau': SEATTLE_TAU, 'domain_tau': tau_dom,
            'seattle_tau_ok': ok, 'domain_tau_ok': dom_ok}


def verdict(point, ci, ni, tau_dom):
    """FIT / UNFIT / INCONCLUSIVE as pre-registered (doc section 1, 'Decision rule')."""
    fa, va = ci.get('face_auc'), ci.get('view_auc')
    pkey = 'face_dom_precision' if tau_dom is not None else 'face_precision'
    pc = ci.get(pkey)
    if (fa and fa[1] < UNFIT_AUC_UPPER) or (va and va[1] < UNFIT_AUC_UPPER) \
            or (pc and pc[1] < TEACHER_PRECISION):
        return 'UNFIT'
    if point.get('face_auc') is not None and point['face_auc'] >= TEACHER_AUC \
            and point.get(pkey) is not None and point[pkey] >= TEACHER_PRECISION \
            and ni['face_non_inferior'] and ni['view_non_inferior']:
        return 'FIT'
    return 'INCONCLUSIVE'


def jon_sheet(sheet_dir):
    """Exploratory: Sonnet's per-view answers against Jon's review-sheet verdicts
    (2026-12-11, #221), on the cards whose view was rendered here (any arm). Jon's
    `none` or `partial` = absent side in view; `cant_tell` dropped."""
    d = Path(sheet_dir)
    sel = {r['card']: r for r in csv.DictReader(open(d / 'selection.csv', encoding='utf-8'))}
    ver = json.loads((d / 'verdicts_jonf_2026-12-11.json').read_text(encoding='utf-8'))
    ans = {r['view_id']: r for r in answers(('native', 'lowres', 'full209'))}
    rows = []
    for card, v in ver['verdicts'].items():
        a = ans.get(sel[card]['view_id'])
        if a is None or v == 'cant_tell' or a['p_present'] is None:
            continue
        rows.append({'card': int(card), 'view_id': a['view_id'], 'arm': a['arm'], 'jon': v,
                     'sonnet_answer': a['answer'], 'p_present': a['p_present']})
    y = [r['jon'] in ('none', 'partial') for r in rows]
    s = [r['p_present'] for r in rows]
    pred = [ng.absent(x, SEATTLE_TAU) for x in s]
    return {'n_cards': len(rows), 'n_jon_absent': sum(y),
            'auc': nsz.weighted_auc(s, y) if rows else None,
            'confusion_at_seattle_tau': dict(Counter(f'jon_{"absent" if a else "sidewalk"}'
                                                     f'|sonnet_{"absent" if b else "present"}'
                                                     for a, b in zip(y, pred))),
            'rows': rows}


def cmd_score(args):
    seattle = seattle_reps(args.n_boot)
    out = {'seattle_sonnet_test': {'face': seattle[0][0], 'view': seattle[1][0],
                                   'face_ci95': {k: nsz.ci(seattle[0][1], k) for k in seattle[0][0]
                                                 if isinstance(seattle[0][0][k], float)},
                                   'view_ci95': {k: nsz.ci(seattle[1][1], k) for k in seattle[1][0]
                                                 if isinstance(seattle[1][0][k], float)}},
           'analyses': {}, 'n_boot': args.n_boot, 'seed': nsz.SEED,
           'margins': {'ni_auc': NI_MARGIN_AUC, 'teacher_auc': TEACHER_AUC,
                       'teacher_precision': TEACHER_PRECISION,
                       'unfit_auc_upper': UNFIT_AUC_UPPER, 'transfer_recall': TRANSFER_RECALL}}
    if RUN == 'full':                   # A1: #209's own views; same primary, more sample
        full = ('full209',)
        plan = {
            'primary': (full, ('mly', 'gsv'), 'truth', True),
            'mly_only': (full, ('mly',), 'truth', True),
            'gsv_only': (full, ('gsv',), 'truth', True),
            'no_gravel_relabel': (full, ('mly', 'gsv'), 'truth', False),
            'truth_full': (full, ('mly', 'gsv'), 'truth_full', True),
            'truth_partial': (full, ('mly', 'gsv'), 'truth_partial', True),
        }
    else:
        plan = PILOT_PLAN
    for name, (arms, srcs, tk, rel) in plan.items():
        out['analyses'][name] = analyse(answers(arms, srcs), laurens_faces(tk, rel),
                                        args.n_boot, seattle)
    if RUN == 'full':
        out['mly_vs_gsv'] = mly_vs_gsv(laurens_faces(), args.n_boot)
        out['tier_descriptive'] = tier_descriptive(out['analyses']['primary']['tau_domain'])
    _finish_score(args, out)


PILOT_PLAN = {
        'primary': (('native',), ('mly', 'gsv'), 'truth', True),
        'mly_only': (('native',), ('mly',), 'truth', True),
        'gsv_only': (('native',), ('gsv',), 'truth', True),
        'with_lowres': (('native', 'lowres'), ('mly', 'gsv'), 'truth', True),
        'no_gravel_relabel': (('native',), ('mly', 'gsv'), 'truth', False),
        'truth_full': (('native',), ('mly', 'gsv'), 'truth_full', True),
}


def mly_vs_gsv(faces, n_boot):
    """A1: paired, test faces scored by both sources (each its own q75): Mapillary minus GSV
    AUC, faces and views."""
    fm = ng.face_scores(answers(sources=('mly',)))
    fg = ng.face_scores(answers(sources=('gsv',)))
    rows = [{**f, 'mly': fm[fu]['score'], 'gsv': fg[fu]['score']} for fu, f in faces.items()
            if f['split'] == 'test' and (fm.get(fu) or {}).get('score') is not None
            and (fg.get(fu) or {}).get('score') is not None]

    def fn(rr):
        y = [r['truth2'] == 'none' for r in rr]
        am = nsz.weighted_auc([r['mly'] for r in rr], y)
        ag = nsz.weighted_auc([r['gsv'] for r in rr], y)
        return {'auc_mly': am, 'auc_gsv': ag,
                'diff': None if am is None or ag is None else am - ag}
    reps = nsz.bootstrap(rows, fn, n_boot)
    pt = fn(rows)
    return {'n_faces': len(rows), 'n_absent': sum(r['truth2'] == 'none' for r in rows),
            'point': pt, 'ci95': {k: nsz.ci(reps, k) for k in pt}}


def tier_descriptive(tau_dom):
    """A1, descriptive: test face scores by tier (full absent, partial absent, present):
    median, share called absent at 0.28 and at the Laurens tau."""
    faces = {r['face_uid']: r for r in nsz.read_csv(LAURENS_DIR / 'faces.csv')}
    fs = ng.face_scores(answers())
    out = {}
    for fu, f in laurens_faces().items():
        if f['split'] != 'test' or (fs.get(fu) or {}).get('score') is None:
            continue
        tier = 'present' if f['truth2'] == 'present' else (faces[fu]['tier'] or 'relabelled')
        out.setdefault(tier, []).append(fs[fu]['score'])
    return {t: {'n': len(v), 'median': float(np.median(v)),
                'absent_at_0.28': sum(ng.absent(x, SEATTLE_TAU) for x in v) / len(v),
                'absent_at_laurens_tau': (sum(ng.absent(x, tau_dom) for x in v) / len(v)
                                          if tau_dom is not None else None)}
            for t, v in out.items()}


def _finish_score(args, out):
    sfx = '' if RUN == 'pilot' else f'_{RUN}'
    a = nsz.read_csv(DATA_DIR / run_cfg()['answers'])
    st = Counter(r['stop_reason'] for r in a)
    out['failures'] = {'views': len(a), 'stop_reasons': dict(st),
                       'cannot_tell': sum(r['answer'] == 'cannot_tell' for r in a),
                       'unparsed_end_turn': sum(r['stop_reason'] == 'end_turn'
                                                and r['answer'] == '' for r in a)}
    rows = [r for r in nc.read_ledger(LEDGER_PATH) if r.get('split') == run_cfg()['tag']]
    calls = [r for r in rows if r.get('kind') == 'call']
    out['cost'] = {'calls': len(calls), 'usd_total': nc.spent(rows),
                   'usd_per_1000_views': 1000 * nc.spent(rows) / len(calls) if calls else None}
    if args.sheet_dir:
        out['jon_review_sheet'] = jon_sheet(args.sheet_dir)
    ng.write_json(DATA_DIR / f'metrics{sfx}.json', out)
    faces = laurens_faces()
    fs = ng.face_scores(answers())
    rows = [{**f, 'score': (fs.get(fu) or {}).get('score'),
             'n_views': (fs.get(fu) or {}).get('n_views', 0)} for fu, f in faces.items()]
    nsz.write_csv(DATA_DIR / f'face_scores{sfx}.csv', rows,
                  ['face_uid', 'split', 'stratum', 'truth2', 'tier', 'n_views', 'score'])
    print(json.dumps(ng._round({k: {kk: v[kk] for kk in ('tau_domain', 'n_test_faces',
                                                          'n_test_views', 'tau_transfer',
                                                          'verdict', 'non_inferiority')}
                                for k, v in out['analyses'].items()}), indent=1))


def cmd_ledger(args):
    rows = nc.read_ledger(LEDGER_PATH)
    out = DATA_DIR / 'usage_ledger.jsonl'
    with open(out, 'w', newline='\n', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(ng._round(r), sort_keys=True) + '\n')
    print(f'{len(rows)} rows, ${nc.spent(rows):.4f} -> {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', choices=tuple(RUNS), default='pilot',
                    help="'pilot': the 326 re-rendered views; 'full': #209's own views (A1)")
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('register-full')
    p = sub.add_parser('render')
    p.add_argument('--inventory', required=True)
    sub.add_parser('batch')
    sub.add_parser('export')
    p = sub.add_parser('score')
    p.add_argument('--n-boot', type=int, default=nsz.N_BOOT)
    p.add_argument('--sheet-dir', default='', help="#221's docs/nosidewalk-phase0/review_sheet")
    sub.add_parser('ledger')
    args = ap.parse_args(argv)
    global RUN
    RUN = args.run
    {'register-full': cmd_register_full, 'render': cmd_render, 'batch': cmd_batch, 'export': cmd_export, 'score': cmd_score,
     'ledger': cmd_ledger}[args.cmd](args)


if __name__ == '__main__':
    main()
