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


def load_views(arms=('native', 'lowres')):
    return [v for v in nsz.read_csv(DATA_DIR / 'views.csv') if v['arm'] in arms]


def verify_views():
    bad = [v['view_id'] for v in load_views()
           if hashlib.sha256((VIEWS_DIR / f'{v["view_id"]}.jpg').read_bytes()).hexdigest()
           != v['sha256']]
    if bad:
        sys.exit(f'{len(bad)} views differ from views.csv, e.g. {bad[:3]}')


# --- calls ------------------------------------------------------------------------------------

def cache_path(view_id):
    return CACHE_DIR / nc.MODELS[MK] / f'batch-{nc.config_sha(MK)[:12]}' / f'{view_id}.json'


def image_b64(view_id):
    return base64.standard_b64encode((VIEWS_DIR / f'{view_id}.jpg').read_bytes()).decode()


def spent():
    return nc.spent(nc.read_ledger(LEDGER_PATH))


def estimate(n):
    """PR 230's chunk estimate: n x Sonnet's pilot mean synchronous USD x 0.5 x 2."""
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
    state = nc.read_json(BATCH_STATE) or {'batches': []}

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
            nc.append_ledger(nc.ledger_row(rec, 'laurens'), LEDGER_PATH)
        b['counts'], b['collected'] = dict(counts), True
        nc.write_json_atomic(BATCH_STATE, state)
        print(f'  {b["id"]} collected: {dict(counts)}; spent ${spent():.4f}', flush=True)

    for b in state['batches']:
        if not b.get('collected'):
            collect(b)
    todo = [v for v in load_views() if not cache_path(v['view_id']).exists()]
    pending = 0.0
    for chunk in _chunks(todo):
        est = estimate(len(chunk))
        now = spent()
        if now + pending + est > ABORT_AT_USD:
            print(f'STOP: spent ${now:.2f} + pending ${pending:.2f} + estimate ${est:.2f} '
                  f'> ${ABORT_AT_USD}')
            break
        reqs = [Request(custom_id=v['view_id'], params=MessageCreateParamsNonStreaming(
            **nc.request_params(MK, image_b64(v['view_id'])))) for v in chunk]
        batch = client.messages.batches.create(requests=reqs)
        print(f'submitted {batch.id}: {len(chunk)} views (estimate ${est:.2f}, spent '
              f'${now:.2f})', flush=True)
        state['batches'].append({'id': batch.id, 'n': len(chunk), 'estimate_usd': est,
                                 'submitted_at': datetime.now(timezone.utc).isoformat(
                                     timespec='seconds')})
        nc.write_json_atomic(BATCH_STATE, state)
        nc.append_ledger({'kind': 'batch_submitted', 'batch_id': batch.id, 'n': len(chunk),
                          'estimate_usd': est, 'usd': 0.0}, LEDGER_PATH)
        pending += est
    for b in state['batches']:
        if not b.get('collected'):
            collect(b)
    cmd_export(args)


def _chunks(views):
    """Consecutive chunks under nc.BATCH_MAX_BYTES of base64 image (PR 230's rule)."""
    chunks, cur, size = [], [], 0
    for v in views:
        b = 4 * (((VIEWS_DIR / f'{v["view_id"]}.jpg').stat().st_size + 2) // 3) + 2048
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
    ng.write_csv(DATA_DIR / 'answers_sonnet_p1_laurens.csv', rows, list(rows[0]))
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
        t = r[truth_key]
        if relabel and r['face_uid'] in GRAVEL_RELABEL:
            t = 'absent'
        if t not in ('absent', 'present'):
            continue
        out[r['face_uid']] = {'face_uid': r['face_uid'], 'split': r['split'],
                              'street_edge_id': int(r['street_edge_id']),
                              'stratum': 'D' if r['pattern'] == 'AP' else r['pattern'],
                              'truth2': 'none' if t == 'absent' else 'present', 'weight': 1.0,
                              'tier': r['tier']}
    return out


def answers(arms=('native',), sources=('mly', 'gsv')):
    rows = nsz.read_csv(DATA_DIR / 'answers_sonnet_p1_laurens.csv')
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
    ans = {r['view_id']: r for r in answers(('native', 'lowres'))}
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
    plan = {
        'primary': (('native',), ('mly', 'gsv'), 'truth', True),
        'mly_only': (('native',), ('mly',), 'truth', True),
        'gsv_only': (('native',), ('gsv',), 'truth', True),
        'with_lowres': (('native', 'lowres'), ('mly', 'gsv'), 'truth', True),
        'no_gravel_relabel': (('native',), ('mly', 'gsv'), 'truth', False),
        'truth_full': (('native',), ('mly', 'gsv'), 'truth_full', True),
    }
    for name, (arms, srcs, tk, rel) in plan.items():
        out['analyses'][name] = analyse(answers(arms, srcs), laurens_faces(tk, rel),
                                        args.n_boot, seattle)
    a = nsz.read_csv(DATA_DIR / 'answers_sonnet_p1_laurens.csv')
    st = Counter(r['stop_reason'] for r in a)
    out['failures'] = {'views': len(a), 'stop_reasons': dict(st),
                       'cannot_tell': sum(r['answer'] == 'cannot_tell' for r in a),
                       'unparsed_end_turn': sum(r['stop_reason'] == 'end_turn'
                                                and r['answer'] == '' for r in a)}
    rows = nc.read_ledger(LEDGER_PATH)
    calls = [r for r in rows if r.get('kind') == 'call']
    out['cost'] = {'calls': len(calls), 'usd_total': nc.spent(rows),
                   'usd_per_1000_views': 1000 * nc.spent(rows) / len(calls) if calls else None}
    if args.sheet_dir:
        out['jon_review_sheet'] = jon_sheet(args.sheet_dir)
    ng.write_json(DATA_DIR / 'metrics.json', out)
    faces = laurens_faces()
    fs = ng.face_scores(answers())
    rows = [{**f, 'score': (fs.get(fu) or {}).get('score'),
             'n_views': (fs.get(fu) or {}).get('n_views', 0)} for fu, f in faces.items()]
    nsz.write_csv(DATA_DIR / 'face_scores.csv', rows,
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
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('render')
    p.add_argument('--inventory', required=True)
    sub.add_parser('batch')
    sub.add_parser('export')
    p = sub.add_parser('score')
    p.add_argument('--n-boot', type=int, default=nsz.N_BOOT)
    p.add_argument('--sheet-dir', default='', help="#221's docs/nosidewalk-phase0/review_sheet")
    sub.add_parser('ledger')
    args = ap.parse_args(argv)
    {'render': cmd_render, 'batch': cmd_batch, 'export': cmd_export, 'score': cmd_score,
     'ledger': cmd_ledger}[args.cmd](args)


if __name__ == '__main__':
    main()
