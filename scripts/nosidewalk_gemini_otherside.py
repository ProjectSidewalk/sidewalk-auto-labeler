"""Other-side leg of the NoSidewalk Gemini arm: the all-faces side-swap and street-mean rows.

PR 203 (scripts/nosidewalk_gemini.py, docs/overnight/nosidewalk_gemini.md) ran Gemini on the
views of the sampled faces only, so its side-swap null covered the discordant (D) faces, whose
partners are sampled. This leg runs the frozen primary configuration (gemini-4-neon, P1) on the
1,635 GSV views of the unsampled faces on test streets (the A/P faces' partners) and reports,
beside the segmentation arm and inside one paired bootstrap:

- the all-faces side-swap AUC (population-weighted), each arm on its own observed faces, and
  both arms on the faces both observe with their difference;
- the street-mean discordant AUC (0.5 by construction: every test D street is one absent and
  one present face, both scored).

No verdict, threshold or BETTER/WORSE label; nothing in PR 203 is rescored. New files only.

    python scripts/nosidewalk_gemini_otherside.py verify-views          # 1,635 views vs #201's manifest
    python scripts/nosidewalk_gemini_otherside.py run --leg test-other-neon-p1-s0 --shard 0/2 \\
        --budget 18 --stop-after 2026-12-07T05:00:00-08:00
    python scripts/nosidewalk_gemini.py export --model neon --prompt p1 --split test-other
    python scripts/nosidewalk_gemini_otherside.py score                 # metrics_otherside.json, ...
    python scripts/nosidewalk_gemini_otherside.py ledger                # usage_ledger_otherside.jsonl
"""
import argparse
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nosidewalk_gemini as ng  # noqa: E402

nsz = ng.nsz
SPLIT = 'test-other'
MODEL, PROMPT = 'neon', 'p1'      # the frozen primary (dev_choice.json)
VIEW_LIST_SHA256 = '6e5637f7b9a6c30f195865a5432baf51a6d6685a9d5ce6798ed5f028302ae41b'
MANIFEST_PREFIX = '/gscratch/scrubbed/jfroehli/nosidewalk-zeroshot-2026-11/work/views/gsv/'
LEDGER_GLOB = 'test-other-*.jsonl'

# sha256 of PR 203's artifacts at e22e6c2; this leg must leave each one as it is.
PR203_SHA256 = {
    'metrics.json': '4d82c37e71edff4bc191cf506e85aed7056a75b3658fef21dba9f0355a0cc96b',
    'face_scores.csv': 'fbe3f2d5c7a263d7a13f2e1126d1db52fc504f11c310999142d96a750c0ab541',
    'dev_choice.json': '9084e1ca8b2c9033a3f2635037235d45b8be14546675b57b81df2163e13d97df',
    'usage_ledger.jsonl': '1fbe7affa5761120f15c8bb816810f59c1648fa33c75a699e641ed3e0324992a',
    'answers_neon_p1_test.csv': '877778da3822caddca53cc5ad17de71be33b1a92f993cfad61a2af996e2be4f6',
    'answers_flash_p1_test.csv': '5f2f529303d5540692710974151d56ee886a3dd843a23ad9f3e2d6bbce7ba3ed',
    'answers_neon_p1_dev.csv': '4d8e20d434cc41667d66503e14d610e22654f6e6c586086c47d8468d16b2c22c',
    'answers_neon_p2_dev.csv': '4375eb644d97460cc79b127f6a581feefd8541157e533ed103ad792a0a8fa00c',
    'answers_flash_p1_dev.csv': '4229a93e0f253fb222213364f072bd4fb4eb335114225da27f889fedecff57f6',
    'answers_flash_p2_dev.csv': '4aefb8162739b12d6583272bb864b1287469ece0faaf8e695fcf15aeccaa37d3',
}


def out_dir():
    """Where the new files go (resolved at call time so tests can redirect it)."""
    return ng.DATA_DIR


# --- --stop-after -------------------------------------------------------------------------------

def parse_stop_after(text, deadline=None):
    """An aware ISO time, clamped so it can only bring the pre-registered deadline forward.

        >>> parse_stop_after('2026-12-07T05:00:00-08:00').isoformat()
        '2026-12-07T13:00:00+00:00'
    """
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise ValueError(f'--stop-after needs a UTC offset: {text}')
    return min(t.astimezone(timezone.utc), deadline or ng.DEADLINE_UTC)


# --- verify-views -------------------------------------------------------------------------------

def load_manifest():
    with gzip.open(ng.ZS_DIR / 'input_manifest.json.gz', 'rt', encoding='utf-8') as f:
        return json.load(f)['files']


def verify_views(view_ids, views_dir, files):
    """[(view_id, problem)] for every view that is missing, unknown to the manifest, or whose
    byte length or sha256 differs from it; [] when all match."""
    problems = []
    for vid in view_ids:
        rec = files.get(MANIFEST_PREFIX + f'{vid}.jpg')
        p = Path(views_dir) / f'{vid}.jpg'
        if rec is None:
            problems.append((vid, 'not in the manifest'))
        elif not p.exists():
            problems.append((vid, 'missing'))
        else:
            b = p.read_bytes()
            if len(b) != rec['bytes']:
                problems.append((vid, f'{len(b)} bytes, manifest {rec["bytes"]}'))
            elif hashlib.sha256(b).hexdigest() != rec['sha256']:
                problems.append((vid, 'sha256 differs'))
    return problems


# --- scores -------------------------------------------------------------------------------------

def combined_face_scores(test_answers, other_answers):
    """Face scores of the sampled test faces plus their unsampled partners, pooled as PR 203
    pools (q75, at least 2 observed views). A face in both lists is a join error: refused."""
    a, b = ng.face_scores(test_answers), ng.face_scores(other_answers)
    both = sorted(set(a) & set(b))
    if both:
        raise ValueError(f'{len(both)} faces in both answer sets, e.g. {both[:3]}')
    return {**a, **b}


def _mean(a, b):
    return None if a is None or b is None else (a + b) / 2


def attach(rows, gem_all, seg):
    """Add each arm's own, swap and street-mean scores to the face rows (lower = absent).
    `seg` is #201's face_scores.csv by face_uid (its swap_score and street_mean_score)."""
    flt = lambda x: float(x) if x not in ('', None) else None  # noqa: E731
    out = []
    for r in rows:
        uid = r['face_uid']
        partner = nsz.other_face(uid)
        g = (gem_all.get(uid) or {}).get('score')
        gp = gem_all.get(partner) or {}
        s = seg[uid]
        out.append(dict(r, partner_uid=partner, gem=g, gem_swap=gp.get('score'),
                        gem_partner_n_views=gp.get('n_views', 0),
                        gem_partner_n_observed=gp.get('n_observed', 0),
                        gem_street_mean=_mean(g, gp.get('score')),
                        seg=flt(s['score']), seg_swap=flt(s['swap_score']),
                        seg_street_mean=flt(s['street_mean_score'])))
    return out


def metrics(rows):
    """One resample's numbers. Own sets: faces the arm observes (as #201 scores its swap row).
    Common set: face and partner observed by both arms; the difference is taken there only."""
    out = {}
    for a in ('gem', 'seg'):
        obs = [r for r in rows if r[a] is not None]
        sw = nsz._metric_block(obs, f'{a}_swap', None)
        sm = nsz._metric_block(obs, f'{a}_street_mean', None)
        out[f'{a}_swap_auc_w'] = sw.get('auc')
        out[f'{a}_swap_disc_auc'] = sw.get('disc_auc')
        out[f'{a}_swap_n'] = sw.get('n', 0)
        out[f'{a}_street_mean_disc_auc'] = sm.get('disc_auc')
        out[f'{a}_street_mean_n_disc'] = sm.get('n_disc', 0)
    common = [r for r in rows if None not in (r['gem'], r['gem_swap'], r['seg'], r['seg_swap'])]
    out['common_n'] = len(common)
    for a in ('gem', 'seg'):
        out[f'common_{a}_swap_auc_w'] = nsz._metric_block(common, f'{a}_swap', None).get('auc')
        out[f'common_{a}_auc_w'] = nsz._metric_block(common, a, None).get('auc')
    g, s = out['common_gem_swap_auc_w'], out['common_seg_swap_auc_w']
    out['diff_swap_auc_w'] = None if g is None or s is None else g - s
    return out


def face_rows(gem_all):
    """The 509 test faces in face_sample.csv order (the order PR 201 and PR 203 bootstrap in)."""
    seg = {r['face_uid']: r for r in nsz.read_csv(ng.ZS_DIR / 'face_scores.csv')}
    rows = [r for r in ng._sample_rows() if r['split'] == 'test']
    return attach(rows, gem_all, seg)


def run_bootstrap(rows, n_boot):
    point = metrics(rows)
    reps = nsz.bootstrap(rows, metrics, n_boot)
    cis = {k: nsz.ci(reps, k) for k in point if isinstance(point[k], float)}
    return point, cis


def load_zs_metrics():
    """PR 201's committed metrics.json (the gate's reference)."""
    return json.loads((ng.ZS_DIR / 'metrics.json').read_text(encoding='utf-8'))


def reproduces_201(point, cis, zs_metrics):
    """Mismatches (to 6 decimals) between the segmentation arm here and #201's metrics.json;
    [] means this bootstrap is #201's for the swap and street-mean rows."""
    bad = []
    for here, there in (('seg_swap_auc_w', 'swap_auc_w'), ('seg_swap_disc_auc', 'swap_disc_auc'),
                        ('seg_street_mean_disc_auc', 'street_mean_disc_auc')):
        a, b = point.get(here), zs_metrics['primary'].get(there)
        if a is None or b is None or round(a, 6) != round(b, 6):
            bad.append(f'{here} {a} vs #201 {b}')
        ca, cb = cis.get(here), zs_metrics['ci95'].get(there)
        if ca is None or cb is None or [round(x, 6) for x in ca] != [round(x, 6) for x in cb]:
            bad.append(f'{here} CI {ca} vs #201 {cb}')
    return bad


# --- CLI ----------------------------------------------------------------------------------------

def cmd_verify_views(args):
    views_dir = Path(args.views_dir) if args.views_dir else ng.VIEWS_DIR
    ids = [v['view_id'] for v in ng.view_list(SPLIT)]
    if ng.view_list_sha(ids) != VIEW_LIST_SHA256:
        sys.exit('the test-other view list is not the pre-registered one')
    problems = verify_views(ids, views_dir, load_manifest())
    print(f'{len(ids) - len(problems)} of {len(ids)} views match input_manifest.json.gz '
          f'under {views_dir}')
    for vid, why in problems[:20]:
        print(f'  {vid}: {why}')
    if problems:
        sys.exit(1)


def cmd_run(args):
    deadline = parse_stop_after(args.stop_after)
    views = ng.view_list(SPLIT)
    if args.limit:
        views = views[:args.limit]
    if args.shard:
        k, n = (int(x) for x in args.shard.split('/'))
        views = ng.shard(views, k, n)
    missing = [v['view_id'] for v in views
               if not (ng.VIEWS_DIR / f'{v["view_id"]}.jpg').exists()]
    if missing:
        sys.exit(f'{len(missing)} views missing under {ng.VIEWS_DIR}, e.g. {missing[:3]}')
    client = ng.VertexClient()
    s = ng.run_leg(views, MODEL, PROMPT, client, leg=args.leg, budget=args.budget,
                   concurrency=args.concurrency, deadline=deadline)
    print(json.dumps(ng._round(s), indent=1, sort_keys=True))
    if s['status'] != 'ok':
        sys.exit({'failures': 2, 'budget': 5, 'deadline': 6}.get(s['status'], 3))


def cmd_score(args):
    choice = json.loads((ng.DATA_DIR / 'dev_choice.json').read_text(encoding='utf-8'))
    if choice['primary'] != f'{MODEL}/{PROMPT}':
        sys.exit(f'dev_choice primary is {choice["primary"]}, not {MODEL}/{PROMPT}')
    test_ans = ng.load_answers(MODEL, PROMPT, 'test')
    other_ans = ng.load_answers(MODEL, PROMPT, SPLIT)
    if test_ans is None or other_ans is None:
        sys.exit('missing answers; export the test and test-other legs first')
    ng.check_complete(test_ans, 'test', f'{MODEL}/{PROMPT}')
    ng.check_complete(other_ans, SPLIT, f'{MODEL}/{PROMPT}')
    rows = face_rows(combined_face_scores(test_ans, other_ans))
    point, cis = run_bootstrap(rows, args.n_boot)
    bad = reproduces_201(point, cis, load_zs_metrics())
    if bad:      # pre-registered gate: no Gemini number without #201's bootstrap
        sys.exit('segmentation arm does not reproduce PR 201; nothing written:\n  '
                 + '\n  '.join(bad))
    ids = [r['view_id'] for r in other_ans]
    out = {
        'pre_registered': {'config': f'{MODEL}/{PROMPT}', 'n_boot': args.n_boot,
                           'seed': nsz.SEED, 'split': SPLIT, 'n_views': len(ids),
                           'view_list_sha256': ng.view_list_sha(ids),
                           'config_sha256': ng.config_sha(ng.MODELS[MODEL], PROMPT),
                           'gate': 'segmentation swap_auc_w, swap_disc_auc and '
                                   'street_mean_disc_auc reproduce PR 201 (point and CI, '
                                   '6 decimals)'},
        'n_test': len(rows), 'point': point, 'ci95': cis,
        'reproduces_pr_201': True,
        'partner_faces': {
            'scored': sum(1 for r in rows if r['stratum'] != 'D' and r['gem_swap'] is not None),
            'with_views': sum(1 for r in rows if r['stratum'] != 'D'
                              and r['gem_partner_n_views'] > 0),
            'ap_faces': sum(1 for r in rows if r['stratum'] != 'D')},
    }
    ng.write_json(out_dir() / 'metrics_otherside.json', out)
    keep = ['face_uid', 'stratum', 'weight', 'truth2', 'way_type', 'partner_uid',
            'gem', 'gem_swap', 'gem_street_mean', 'gem_partner_n_views',
            'gem_partner_n_observed', 'seg', 'seg_swap', 'seg_street_mean']
    ng.write_csv(out_dir() / 'face_scores_otherside.csv', rows, keep)
    print(json.dumps(ng._round({'point': point, 'ci95': cis}), indent=1, sort_keys=True))


def cmd_ledger(args):
    """This leg's ledger rows (LF, as written) -> usage_ledger_otherside.jsonl."""
    rows = []
    for p in sorted(ng.LEDGER_DIR.glob(LEDGER_GLOB)):
        rows += ng.read_ledger(p)
    out = out_dir() / 'usage_ledger_otherside.jsonl'
    with open(out, 'w', newline='', encoding='utf-8') as f:
        f.write(''.join(json.dumps(ng._round(r), sort_keys=True) + '\n' for r in rows))
    print(f'{len(rows)} rows, ${ng.ledger_spent(rows):.2f} -> {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('verify-views')
    s.add_argument('--views-dir', default='')
    s = sub.add_parser('run')
    s.add_argument('--leg', required=True)
    s.add_argument('--budget', type=float, required=True, help='USD cap for this process')
    s.add_argument('--stop-after', required=True,
                   help='aware ISO time; can only bring the pre-registered deadline forward')
    s.add_argument('--shard', default='', help='k/n: views k, k+n, ... of the sorted list')
    s.add_argument('--limit', type=int, default=0)
    s.add_argument('--concurrency', type=int, default=ng.CONCURRENCY)
    s = sub.add_parser('score')
    s.add_argument('--n-boot', type=int, default=nsz.N_BOOT)
    sub.add_parser('ledger')
    args = ap.parse_args(argv)
    {'verify-views': cmd_verify_views, 'run': cmd_run, 'score': cmd_score,
     'ledger': cmd_ledger}[args.cmd](args)


if __name__ == '__main__':
    main()
