"""Turn a finished run into a NoSidewalk results file (#220). PROPOSAL: dry run only, sends nothing.

    python scripts/emit_nosidewalk.py runs/juneau --results results.check.jsonl \\
        --panos <store> --checkpoint probe_feats1024.pt --backbone <dinov3-vitl16 dir> \\
        --out runs/juneau_nosidewalk
    python send_to_ps.py runs/juneau_nosidewalk/results.jsonl --dry-run

Reads the run's pano blocks (positions exactly as in ``--results``: use the file Project Sidewalk received)
and the run's OSM streets (position_check's cache, fetched if missing), scores two side views per panorama
on the GPU, and writes to ``--out``:

- ``results.jsonl``: one line per panorama that was looked at, in the multi-type record format, with its
  NoSidewalk labels (often none). ``send_to_ps.py`` refuses to send it (registry.DRY_RUN_ONLY).
- ``view_scores.csv``: every view's P(no sidewalk). Appended as it goes, so a killed run resumes; with it
  complete, ``--panos``, ``--checkpoint`` still name the model but no image is read.
- ``labels.csv``: one row per label (map position, street, side, stretch) for review. With ``--people-labels``, its last
  column names the person's label (``city:label_id``) that is near.
- ``manifest.json``, ``area.geojson``: as any run. Run scripts/position_check.py on it as usual.

Design and limits: docs/nosidewalk-labels.md. Placement logic: nosidewalk_labels.py.
"""
import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))           # first: scripts/position_check.py is a shim of the root module

import main as labeler                        # noqa: E402
import nosidewalk_ground                      # noqa: E402
import nosidewalk_labels as nl                # noqa: E402
import nosidewalk_people                      # noqa: E402
import position_check                         # noqa: E402
from detectors import DEFAULT_BORDER, registry  # noqa: E402
from detectors.checkpoints import provenance_for_checkpoint, sha256_hex  # noqa: E402
from detectors.nosidewalk import SEGMENTER_REVISION  # noqa: E402
from store_frame import is_wrong_frame        # noqa: E402

SCORE_FIELDS = ('pano_id', 'seg', 'side', 'p')
LABEL_FIELDS = ('pano_id', 'seg', 'side', 's', 's0', 's1', 'verdict', 'confidence', 'lat', 'lng', 'x', 'y',
                  'range_m', 'hold')


def same_source(manifest, source):
    """Whether an existing --out was made from these inputs: by hash, not by how the path was typed."""
    old = (manifest.get('nosidewalk') or {}).get('source') or {}
    return all(old.get(k) == v for k, v in source.items() if k != 'results')


def read_scores(path):
    """{(pano_id, street, side): p}. A last line with no newline is a torn write and is dropped."""
    if not path.exists():
        return {}
    whole = path.read_text(encoding='utf-8').rpartition('\n')[0]
    return {(r['pano_id'], r['seg'], int(r['side'])): float(r['p']) for r in csv.DictReader(whole.splitlines())}


def score_views(views, path, args, sizes=None):
    """Fill ``path`` with every view's score, skipping those already there. Returns the
    ids whose image is absent or unreadable. ``sizes``: {pano id: recorded (width, height)}, to warn about store
    files that are not the whole panorama (store_frame.py, #238). They are still scored, as the frozen labeler does."""
    import numpy as np
    from detect_from_store import jpg_path, store_layout
    done = read_scores(path)
    todo = {}
    for v in views:
        if (v['pano_id'], v['seg'], v['side']) not in done:
            todo.setdefault(v['pano_id'], []).append(v)
    if not todo:
        return set()
    if not args.panos or not args.backbone:
        raise SystemExit(f'{len(todo)} panoramas still need scoring: give --panos and --backbone')
    from PIL import Image
    from detectors.nosidewalk import NoSidewalkStudent, lateral_view
    layout, wrong = store_layout(args.panos, list(todo)), []
    model = NoSidewalkStudent(args.checkpoint, args.backbone)

    def render(pid):
        p = jpg_path(args.panos, layout, pid)
        if not p.is_file():
            return pid, None
        try:
            im = Image.open(p).convert('RGB')
            if is_wrong_frame(im.size, (sizes or {}).get(pid)):
                wrong.append(pid)
        except (OSError, SyntaxError) as e:         # damaged JPEG: say so and go on
            print(f'  unreadable image {p.name}: {e}', flush=True)
            return pid, None
        im = im.resize((4096, 2048), Image.BICUBIC) if im.width > 4096 else im     # the training width
        a = np.asarray(im).astype(np.float32)
        return pid, [lateral_view(a, v['yaw']) for v in todo[pid]]

    # Rewrite rather than append, so a torn last line cannot corrupt the next one.
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(SCORE_FIELDS)
        w.writerows((*k, p) for k, p in done.items())
    tmp.replace(path)
    missing, ids, t0 = set(), list(todo), time.time()
    with open(path, 'a', newline='\n', encoding='utf-8') as f, ThreadPoolExecutor(args.workers) as ex:
        w = csv.writer(f, lineterminator='\n')
        for i in range(0, len(ids), args.batch):
            got = list(ex.map(render, ids[i:i + args.batch]))
            missing |= {pid for pid, im in got if im is None}
            got = [(pid, im) for pid, im in got if im is not None]
            if got:
                ps = model.score([x for _, im in got for x in im])
                keys = [(v['pano_id'], v['seg'], v['side']) for pid, _ in got for v in todo[pid]]
                w.writerows((*k, round(float(p), 6)) for k, p in zip(keys, ps))
                f.flush()
            if i // args.batch % 50 == 0:
                print(f'  {i + len(got)}/{len(ids)} panoramas, {time.time() - t0:.0f} s', flush=True)
    if wrong:
        print(f'WARNING: {len(wrong)} store files are NOT the whole panorama, so their views look the wrong way and '
              f'their scores are wrong (#238): {", ".join(sorted(wrong)[:5])} ...')
    return missing


def settler(args, out, ids):
    """nosidewalk_ground.Settler over ``out/seg/<pano>_<street>_<side>.png``, segmenting a view the first time
    it is asked for. None without ``--segmenter``."""
    if not args.segmenter:
        return None
    if not args.panos:
        raise SystemExit('--segmenter needs --panos')
    if SEGMENTER_REVISION not in Path(args.segmenter).resolve().name:
        raise SystemExit(f'--segmenter must be the snapshot directory of revision {SEGMENTER_REVISION}')
    import numpy as np
    from PIL import Image
    from detect_from_store import jpg_path, store_layout
    from detectors.nosidewalk import VistasSegmenter, lateral_view
    net, cache, layout = VistasSegmenter(args.segmenter), out / 'seg', store_layout(args.panos, ids)
    cache.mkdir(exist_ok=True)

    def seg_of(v):
        png = cache / f"{v['pano_id']}_{v['seg']}_{v['side']}.png"
        if not png.exists():
            try:
                im = Image.open(jpg_path(args.panos, layout, v['pano_id'])).convert('RGB')
            except (OSError, SyntaxError):
                return None
            im = im.resize((4096, 2048), Image.BICUBIC) if im.width > 4096 else im
            tmp = png.with_suffix('.tmp')
            Image.fromarray(net(lateral_view(np.asarray(im).astype(np.float32), v['yaw']))).save(tmp, 'PNG')
            tmp.replace(png)
        return np.asarray(Image.open(png))
    return nosidewalk_ground.Settler(seg_of, net.names)


def emit(records, coords, tags, scores, params, settle=None, hold_unsure=False, people=None):
    """(hosted labels, unhosted points, scored views, profiles) from the run's records and view scores.
    ``hold_unsure`` adds nosidewalk_labels.unsure_reason to the holds, and ``people`` (nosidewalk_people.People) holds a
    label a person already placed; neither moves, adds or drops a label, or changes the reason of one already held."""
    ref = nl.gg.RefSegments(coords)
    views = []
    for v in nl.plan_views(records, ref, tags, params):
        p = scores.get((v['pano_id'], v['seg'], v['side']))
        if p is not None:
            views.append({**v, 'p': p})
    profs = nl.profiles(views, ref, params)
    points = nl.label_points(ref, profs, params, tags)
    hosted, lost = nl.assign_hosts(points, views, {r['pano']['panorama_id']: r['pano'] for r in records}, params, settle)
    hosted = [{**p, 'hold': nl.hold_reason(p, tags.get(p['seg'], {})) or (nl.unsure_reason(p) if hold_unsure else None)}
              for p in hosted]
    if people is not None:
        for p in hosted:
            p['person_label'] = nosidewalk_people.near_person(p, people)
            if p['person_label'] and not p['hold']:
                p['hold'] = nosidewalk_people.REASON
    return hosted, lost, views, profs


def result_lines(records, hosted, views, provenance, params, frame=nl.FRAME):
    """One multi-type record per panorama that was looked at, in the source file's order."""
    looked = {v['pano_id'] for v in views}
    by = {}
    for p in hosted:
        by.setdefault(p['pano_id'], []).append(p)
    marks = {registry.NO_SIDEWALK: {labeler.RECORD_DECODE_KEY: frame, labeler.RECORD_BORDER_KEY: DEFAULT_BORDER,
                                    labeler.STORAGE_FLOOR_KEY: params.tau}}
    for r in records:
        pid = r['pano']['panorama_id']
        if pid in looked:
            here = by.get(pid, [])
            line = labeler.build_output_line(
                {'detections': [(p['x'], p['y'], p['confidence'], registry.NO_SIDEWALK) for p in here],
                 'pano': r['pano'], 'type_markers': marks}, {registry.NO_SIDEWALK: provenance})
            for d, p in zip(line['detections'], here):
                if p.get('hold'):
                    d[registry.HOLD_KEY] = p['hold']
            yield line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir')
    ap.add_argument('--results', default='results.jsonl', help='file in run_dir whose positions PS holds')
    ap.add_argument('--out', required=True, help='new run directory')
    ap.add_argument('--checkpoint', required=True, help='the student heads (probe_feats1024.pt)')
    ap.add_argument('--panos', help='pano store: <id[:2]>/<id>.jpg or <id>.jpg')
    ap.add_argument('--backbone', help='local facebook/dinov3-vitl16-pretrain-lvd1689m directory')
    ap.add_argument('--segmenter', help='local Mask2Former-Vistas snapshot: move each dot onto visible ground '
                                        '(nosidewalk_ground.py); without it the pixel comes from the map alone')
    ap.add_argument('--hold-unsure', action='store_true',
                    help='also hold back labels under {min_confidence:g} confidence or on a stretch under '
                         '{min_stretch_m:g} m (off by default, not adopted)'.format(**nl.HOLD_UNSURE))
    ap.add_argument('--people-labels', metavar='CSV',
                    help="a saved raw-labels export of this city: also hold back labels within "
                         f"{nosidewalk_people.WITHIN_M:g} m of a person's NoSidewalk label on the same side of the same block "
                         "(off by default, not adopted). Never fetched: make it just before use")
    ap.add_argument('--people-city', metavar='CITY', help='the city of --people-labels, e.g. gainesville-fl; names its labels')
    ap.add_argument('--osm', help='OSM streets payload (default: the run dir\'s osm_streets.json)')
    ap.add_argument('--batch', type=int, default=8, help='panoramas per forward pass (two views each)')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    run, out = Path(args.run_dir), Path(args.out)
    if out.resolve() == run.resolve():
        raise SystemExit('--out must be a new directory, not the source run')
    if bool(args.people_labels) != bool(args.people_city):
        raise SystemExit('--people-labels and --people-city go together: a label_id means nothing without its city')
    params = nl.EmitParams(tau=registry.spec_for(registry.NO_SIDEWALK).operational_confidence)
    provenance = provenance_for_checkpoint(sha256_hex(Path(args.checkpoint).read_bytes()),
                                           label_type=registry.NO_SIDEWALK)
    src = run / args.results
    records = [json.loads(line) for line in open(src, encoding='utf-8') if line.strip()]
    area = json.loads((run / 'area.geojson').read_text(encoding='utf-8'))
    payload, osm_path, _ = position_check.load_or_fetch_streets(run, area, args.osm)
    coords, tags = nl.streets_from_osm(payload)
    people = None
    if args.people_labels:              # before any scoring, so a wrong file costs nothing
        try:
            theirs, read = nosidewalk_people.read_export(args.people_labels, args.people_city)
            people, off_street = nosidewalk_people.place(payload, theirs)
        except ValueError as e:
            raise SystemExit(f'--people-labels: {e}')
        if not people.at:
            raise SystemExit(f"--people-labels: none of {args.people_city}'s {read['counted']} counted NoSidewalk labels "
                             f'is on a street of this run: wrong city, or nothing to hold back')
    out.mkdir(parents=True, exist_ok=True)
    source = {'results': src.as_posix(), 'results_sha256': position_check.file_sha256(src),
              'osm_sha256': position_check.file_sha256(osm_path), 'checkpoint': provenance['model_revision']}
    mpath = out / 'manifest.json'
    if not mpath.exists() and (out / 'results.jsonl').exists():
        raise SystemExit(f'{out} already holds a results.jsonl this command did not make; use a new --out')
    if mpath.exists() and not same_source(json.loads(mpath.read_text(encoding='utf-8')), source):
        raise SystemExit(f'{out} was made from other inputs; use a new --out')
    if not mpath.exists() and (out / 'view_scores.csv').exists():
        print(f'NOTE: {out}/view_scores.csv was put there by hand; nothing says which model or pictures it is from')
    seen = Counter(r['pano']['panorama_id'] for r in records)
    if max(seen.values(), default=0) > 1:
        print(f'WARNING: {sum(n > 1 for n in seen.values())} panoramas are on more than one line of {src.name}: '
              f'each copy counts as another view, and send_to_ps.py refuses such a file')
    frame = nosidewalk_ground.FRAME if args.segmenter else nl.FRAME
    old = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    manifest = {'run_name': out.name, 'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                **{k: old[k] for k in ('source_geojson', 'area_hash', 'imagery_source', 'mapillary_position')
                   if k in old},
                **labeler._manifest_model_blocks({registry.NO_SIDEWALK: provenance}),
                'nosidewalk': {'status': 'PROPOSAL, dry run only', 'source': source, 'params': asdict(params)}}
    manifest['models'][registry.NO_SIDEWALK].update({labeler.RECORD_DECODE_KEY: frame,
                                                     labeler.STORAGE_FLOOR_KEY: params.tau})
    labeler.save_manifest(mpath, manifest)
    shutil.copyfile(run / 'area.geojson', out / 'area.geojson')

    plan = nl.plan_views(records, nl.gg.RefSegments(coords), tags, params)
    print(f'{len(records)} panoramas, {len(coords)} streets, {len(plan)} side views planned', flush=True)
    missing = score_views(plan, out / 'view_scores.csv', args,
                          {r['pano']['panorama_id']: (r['pano'].get('width'), r['pano'].get('height')) for r in records})
    if missing:
        print(f'WARNING: {len(missing)} panoramas have no readable image in the store; their sides go unseen')
    hosted, lost, views, profs = emit(records, coords, tags, read_scores(out / 'view_scores.csv'), params,
                                      settler(args, out, [v['pano_id'] for v in plan]), args.hold_unsure, people)
    if not views:
        raise SystemExit('no usable side view: nothing written (check --results, the streets and the store)')
    tmp = out / 'results.jsonl.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for n, line in enumerate(result_lines(records, hosted, views, provenance, params, frame), 1):
            f.write(json.dumps(line) + '\n')
    tmp.replace(out / 'results.jsonl')
    with open(out / 'labels.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, LABEL_FIELDS + (('ground', 'host_changed') if args.segmenter else ())
                           + (('person_label',) if people else ()), extrasaction='ignore')
        w.writeheader()
        w.writerows(hosted)
    verdicts = Counter(nl.stretches(p, params)['verdict'] for p in profs.values())
    manifest['nosidewalk'].update(views=len(views), panos=n, panos_without_image=len(missing), labels=len(hosted),
                                  held_back=dict(Counter(p['hold'] for p in hosted if p['hold'])),
                                  short_stretches=sum(nl.short_stretches(q, params) for q in profs.values()),
                                  points_without_host=len(lost), side_verdicts=dict(verdicts))
    if args.hold_unsure:
        manifest['nosidewalk']['hold_unsure'] = dict(nl.HOLD_UNSURE)
    if people:
        manifest['nosidewalk']['people_labels'] = {
            'city': args.people_city, 'sha256': position_check.file_sha256(args.people_labels),
            'within_m': nosidewalk_people.WITHIN_M, 'people': read['people'], 'counted': read['counted'],
            'without_a_place': read['no_place'], 'not_on_a_street_of_this_run': len(off_street)}
    if args.segmenter:
        manifest['nosidewalk'].update(segmenter_revision=SEGMENTER_REVISION, ground=dict(Counter(p['ground'] for p in hosted)),
                                      host_changed=sum(p['host_changed'] for p in hosted))
    labeler.save_manifest(mpath, manifest)
    print(json.dumps({k: v for k, v in manifest['nosidewalk'].items() if k not in ('source', 'params')}))
    print(f'-> {out / "results.jsonl"}. Check it: python send_to_ps.py {out / "results.jsonl"} --dry-run')


if __name__ == '__main__':
    main()
