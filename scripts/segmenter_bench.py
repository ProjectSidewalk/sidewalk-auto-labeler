"""Segmenter bench for the zero-shot NoSidewalk arm (issue 246, step R2a).

A STUDY, not production. Pre-registration and results: docs/segmenter-bench.md.

Question. Does a newer semantic segmenter than Mask2Former-Vistas (the #201 / #208 baseline)
separate sidewalk-present from sidewalk-absent block faces better, above all on the Laurens,
IA discordant streets (baseline AUC 0.58)? The views, the band sampling, the pooling, the
thresholds and the scoring are the baseline's own and are not touched: each arm's label maps
are written in **Mapillary Vistas id space**, so `nosidewalk_zeroshot.py bands` and both
`score` commands run on them unchanged.

Each arm keeps its native label maps; `remap` turns them into Vistas ids through a fixed,
pre-registered table (ARM_CLASS_MAP). Native classes mapped to None land on UNLABELED_ID, an
extra id that is observed ground and not walkway (and not an occluder).

    # klone GPU: native label maps (one arm per job; scripts/segmenter_bench_klone.sh)
    python scripts/segmenter_bench.py segment --arm eomt-dinov3-ade --in <views> --out <native>
    # klone CPU (seconds): native -> Vistas ids, one variant
    python scripts/segmenter_bench.py remap --arm eomt-dinov3-ade --in <native> --out <work>/labels
    # then, unchanged:  python scripts/nosidewalk_zeroshot.py bands --work <work>
    # Mac: one table across arms from the per-arm score outputs
    python scripts/segmenter_bench.py compare --root docs/data/segmenter_bench

torch + transformers only inside `segment`; everything else is numpy + Pillow.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
VISTAS_META = REPO_ROOT / 'docs' / 'overnight' / 'data' / 'nosidewalk_zeroshot' / 'bands_meta.json'

# --- native label lists (copied from each model's config.json at the revision below) ----------

CITYSCAPES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
              'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck',
              'bus', 'train', 'motorcycle', 'bicycle']

ADE20K = ['wall', 'building', 'sky', 'floor', 'tree', 'ceiling', 'road', 'bed ', 'windowpane',
          'grass', 'cabinet', 'sidewalk', 'person', 'earth', 'door', 'table', 'mountain',
          'plant', 'curtain', 'chair', 'car', 'water', 'painting', 'sofa', 'shelf', 'house',
          'sea', 'mirror', 'rug', 'field', 'armchair', 'seat', 'fence', 'desk', 'rock',
          'wardrobe', 'lamp', 'bathtub', 'railing', 'cushion', 'base', 'box', 'column',
          'signboard', 'chest of drawers', 'counter', 'sand', 'sink', 'skyscraper',
          'fireplace', 'refrigerator', 'grandstand', 'path', 'stairs', 'runway', 'case',
          'pool table', 'pillow', 'screen door', 'stairway', 'river', 'bridge', 'bookcase',
          'blind', 'coffee table', 'toilet', 'flower', 'book', 'hill', 'bench', 'countertop',
          'stove', 'palm', 'kitchen island', 'computer', 'swivel chair', 'boat', 'bar',
          'arcade machine', 'hovel', 'bus', 'towel', 'light', 'truck', 'tower', 'chandelier',
          'awning', 'streetlight', 'booth', 'television receiver', 'airplane', 'dirt track',
          'apparel', 'pole', 'land', 'bannister', 'escalator', 'ottoman', 'bottle', 'buffet',
          'poster', 'stage', 'van', 'ship', 'fountain', 'conveyer belt', 'canopy', 'washer',
          'plaything', 'swimming pool', 'stool', 'barrel', 'basket', 'waterfall', 'tent', 'bag',
          'minibike', 'cradle', 'oven', 'ball', 'food', 'step', 'tank', 'trade name',
          'microwave', 'pot', 'animal', 'bicycle', 'lake', 'dishwasher', 'screen', 'blanket',
          'sculpture', 'hood', 'sconce', 'vase', 'traffic light', 'tray', 'ashcan', 'fan',
          'pier', 'crt screen', 'plate', 'monitor', 'bulletin board', 'shower', 'radiator',
          'glass', 'clock', 'flag']

# --- pre-registered maps: native name -> Vistas name (None = UNLABELED: observed, not walkway) --

CITYSCAPES_MAP = {
    'road': 'Road', 'sidewalk': 'Sidewalk', 'building': 'Building', 'wall': 'Wall',
    'fence': 'Fence', 'pole': 'Pole', 'traffic light': 'Traffic Light',
    'traffic sign': 'Traffic Sign (Front)', 'vegetation': 'Vegetation', 'terrain': 'Terrain',
    'sky': 'Sky', 'person': 'Person', 'rider': 'Other Rider', 'car': 'Car', 'truck': 'Truck',
    'bus': 'Bus', 'train': 'On Rails', 'motorcycle': 'Motorcycle', 'bicycle': 'Bicycle'}

# ADE20K: only outdoor street classes get a Vistas name; indoor and unclear ones are None.
# `path` and `dirt track` are None in the primary map (an unpaved track is not what SDOT or the
# Laurens experts call a sidewalk); the `-paths` variant maps them to Sidewalk, reported only.
ADE_OUTDOOR = {
    'wall': 'Wall', 'building': 'Building', 'sky': 'Sky', 'tree': 'Vegetation', 'road': 'Road',
    'grass': 'Terrain', 'sidewalk': 'Sidewalk', 'person': 'Person', 'earth': 'Terrain',
    'mountain': 'Mountain', 'plant': 'Vegetation', 'car': 'Car', 'water': 'Water',
    'house': 'Building', 'sea': 'Water', 'field': 'Terrain', 'fence': 'Fence',
    'rock': 'Terrain', 'railing': 'Guard Rail', 'signboard': 'Billboard', 'sand': 'Sand',
    'skyscraper': 'Building', 'river': 'Water', 'bridge': 'Bridge', 'flower': 'Vegetation',
    'hill': 'Mountain', 'bench': 'Bench', 'palm': 'Vegetation', 'boat': 'Boat', 'hovel': 'Building',
    'bus': 'Bus', 'truck': 'Truck', 'tower': 'Building', 'streetlight': 'Street Light',
    'pole': 'Pole', 'land': 'Terrain', 'van': 'Car', 'ship': 'Boat', 'minibike': 'Motorcycle',
    'animal': 'Ground Animal', 'bicycle': 'Bicycle', 'lake': 'Water',
    'traffic light': 'Traffic Light', 'ashcan': 'Trash Can', 'flag': 'Banner',
    'poster': 'Billboard', 'awning': 'Building', 'canopy': 'Building'}
ADE_MAP = {name: ADE_OUTDOOR.get(name) for name in ADE20K}
ADE_PATHS_MAP = dict(ADE_MAP, **{'path': 'Sidewalk', 'dirt track': 'Sidewalk'})

# SAM 3 has no label set: it segments one text concept at a time. The arm prompts each view with
# a fixed list (one shared vision pass, one decoder pass per prompt), takes the semantic head's
# sigmoid score per pixel, and labels a pixel with the highest-scoring prompt if that score is at
# least SAM3_THRESHOLD (the processor's default), else 'none' (observed, not walkway).
SAM3_PROMPTS = ['sidewalk', 'road', 'car', 'truck', 'bus', 'person', 'bicycle', 'motorcycle',
                'grass', 'tree', 'building']
SAM3_LABELS = SAM3_PROMPTS + ['none']
SAM3_THRESHOLD = 0.5
SAM3_MAP = {'sidewalk': 'Sidewalk', 'road': 'Road', 'car': 'Car', 'truck': 'Truck', 'bus': 'Bus',
            'person': 'Person', 'bicycle': 'Bicycle', 'motorcycle': 'Motorcycle',
            'grass': 'Terrain', 'tree': 'Vegetation', 'building': 'Building', 'none': None}

ARMS = {
    'sam3': {'model': 'facebook/sam3', 'kind': 'sam3', 'labels': SAM3_LABELS},
    'eomt-dinov3-ade': {'model': 'tue-mps/eomt-dinov3-ade-semantic-large-512', 'kind': 'eomt',
                        'labels': ADE20K},
    'eomt-cityscapes': {'model': 'tue-mps/cityscapes_semantic_eomt_large_1024', 'kind': 'eomt',
                        'labels': CITYSCAPES},
    'oneformer-cityscapes': {'model': 'shi-labs/oneformer_cityscapes_swin_large',
                             'kind': 'oneformer', 'labels': CITYSCAPES},
}
ARM_CLASS_MAP = {
    'eomt-dinov3-ade': ADE_MAP,
    'eomt-dinov3-ade-paths': ADE_PATHS_MAP,   # reported variant, never the primary
    'eomt-cityscapes': CITYSCAPES_MAP,
    'oneformer-cityscapes': CITYSCAPES_MAP,
    'sam3': SAM3_MAP,
}


def map_arm(map_name):
    """The model arm a remap variant belongs to (`eomt-dinov3-ade-paths` -> `eomt-dinov3-ade`)."""
    return map_name[:-len('-paths')] if map_name.endswith('-paths') else map_name


def load_vistas(path=VISTAS_META):
    meta = json.loads(Path(path).read_text(encoding='utf-8'))
    return {int(k): v for k, v in meta['id2label'].items()}


def unlabeled_id(vistas):
    return max(vistas) + 1


def build_lut(native_labels, class_map, vistas):
    """uint8 lookup table native id -> Vistas id. Raises unless the map names every native
    class exactly once and every target is a Vistas class (or None)."""
    missing = [n for n in native_labels if n not in class_map]
    extra = [n for n in class_map if n not in native_labels]
    if missing or extra:
        raise ValueError(f'class map not total: missing {missing}, extra {extra}')
    by_name = {v: k for k, v in vistas.items()}
    bad = sorted({t for t in class_map.values() if t is not None and t not in by_name})
    if bad:
        raise ValueError(f'not Vistas classes: {bad}')
    unl = unlabeled_id(vistas)
    lut = np.full(256, unl, dtype=np.uint8)
    for i, name in enumerate(native_labels):
        t = class_map[name]
        lut[i] = unl if t is None else by_name[t]
    return lut


def vistas_id2label_with_unlabeled(vistas):
    out = dict(vistas)
    out[unlabeled_id(vistas)] = 'Unlabeled (bench)'
    return out


# --- segment (GPU) -------------------------------------------------------------------------------

def resolved_revision(model, model_id, requested):
    """The HF commit SHA actually loaded. Sam3Model leaves config._commit_hash unset, so fall
    back to the cached snapshot's directory name, which is the commit SHA."""
    sha = getattr(model.config, '_commit_hash', None)
    if sha:
        return sha
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_id, revision=requested, local_files_only=True)).name
    except Exception:
        return requested


def cmd_segment(args):
    import torch
    import transformers
    from PIL import Image
    spec = ARMS[args.arm]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if spec['kind'] == 'sam3':
        return segment_sam3(args, spec, device)
    if spec['kind'] == 'eomt':
        from transformers import AutoImageProcessor, AutoModelForUniversalSegmentation
        processor = AutoImageProcessor.from_pretrained(spec['model'], revision=args.revision)
        model = AutoModelForUniversalSegmentation.from_pretrained(
            spec['model'], revision=args.revision).to(device).eval()
    else:
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor
        processor = OneFormerProcessor.from_pretrained(spec['model'], revision=args.revision)
        model = OneFormerForUniversalSegmentation.from_pretrained(
            spec['model'], revision=args.revision).to(device).eval()
    native = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    if native != spec['labels']:
        raise SystemExit(f'{args.arm}: the model\'s labels differ from the pre-registered list')
    revision = resolved_revision(model, spec['model'], args.revision)
    files = sorted(p for p in Path(args.inp).rglob('*.jpg') if not p.name.startswith('._'))
    if args.limit:
        files = files[:args.limit]
    out = Path(args.out)
    todo = [p for p in files
            if not (out / p.relative_to(args.inp)).with_suffix('.png').exists()]
    print(f'segment {args.arm}: {len(files)} images, {len(todo)} to do, {device}, '
          f'revision {revision}', flush=True)
    t0 = time.time()
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b:b + args.batch_size]
        images = [Image.open(p).convert('RGB') for p in batch]
        sizes = [(im.height, im.width) for im in images]
        with torch.inference_mode():
            if spec['kind'] == 'eomt':
                inputs = processor(images=images, return_tensors='pt').to(device)
                outputs = model(**inputs)
                maps = processor.post_process_semantic_segmentation(outputs, target_sizes=sizes)
            else:
                inputs = processor(images=images, task_inputs=['semantic'] * len(images),
                                   return_tensors='pt').to(device)
                outputs = model(**inputs)
                maps = processor.post_process_semantic_segmentation(outputs, target_sizes=sizes)
        for path, m in zip(batch, maps):
            dst = (out / path.relative_to(args.inp)).with_suffix('.png')
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m.to(torch.uint8).cpu().numpy()).save(dst)
        done = b + len(batch)
        if done % (args.batch_size * 50) < args.batch_size or done == len(todo):
            print(f'  {done}/{len(todo)} ({done / max(1e-9, time.time() - t0):.2f} img/s)',
                  flush=True)
    elapsed = time.time() - t0
    outs = sorted(out.rglob('*.png'))
    manifest = {'arm': args.arm, 'model_id': spec['model'], 'model_revision': revision,
                'native_id2label': dict(enumerate(native)),
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'device': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
                'inference': 'processor defaults; post_process_semantic_segmentation at view size',
                'n_inputs': len(files), 'n_outputs': len(outs),
                'images_per_second': (len(todo) / elapsed) if todo and elapsed > 0 else None}
    (out / 'native_manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    print(f'segment: {len(outs)} native label maps -> {out}', flush=True)


def segment_sam3(args, spec, device):
    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    processor = Sam3Processor.from_pretrained(spec['model'], revision=args.revision)
    model = Sam3Model.from_pretrained(spec['model'], revision=args.revision).to(device).eval()
    revision = resolved_revision(model, spec['model'], args.revision)
    with torch.inference_mode():
        text = []
        for p in SAM3_PROMPTS:
            ti = processor(text=p, return_tensors='pt').to(device)
            # forward() reads text_embeds.pooler_output, so keep the output object, and the
            # prompt's attention mask, which forward() takes separately (transformers 5.15)
            te = model.get_text_features(input_ids=ti.input_ids, attention_mask=ti.attention_mask,
                                         return_dict=True)
            text.append((te, ti.attention_mask))
    files = sorted(p for p in Path(args.inp).rglob('*.jpg') if not p.name.startswith('._'))
    if args.limit:
        files = files[:args.limit]
    out = Path(args.out)
    todo = [p for p in files
            if not (out / p.relative_to(args.inp)).with_suffix('.png').exists()]
    print(f'segment sam3: {len(files)} images, {len(todo)} to do, {device}, revision {revision}, '
          f'{len(SAM3_PROMPTS)} prompts', flush=True)
    none_id = SAM3_LABELS.index('none')
    t0 = time.time()
    for n, path in enumerate(todo, 1):
        im = Image.open(path).convert('RGB')
        with torch.inference_mode():
            pv = processor(images=im, return_tensors='pt').pixel_values.to(device)
            vision = model.get_vision_features(pixel_values=pv)
            scores = []
            for te, am in text:
                o = model(vision_embeds=vision, text_embeds=te, attention_mask=am)
                scores.append(o.semantic_seg[0, 0].float().sigmoid())
            s = torch.stack(scores)[None]                                   # (1, P, h, w)
            s = F.interpolate(s, size=(im.height, im.width), mode='bilinear',
                              align_corners=False)[0]
            best, lab = s.max(0)
            lab[best < SAM3_THRESHOLD] = none_id
        dst = (out / path.relative_to(args.inp)).with_suffix('.png')
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lab.to(torch.uint8).cpu().numpy()).save(dst)
        if n % 200 == 0 or n == len(todo):
            print(f'  {n}/{len(todo)} ({n / max(1e-9, time.time() - t0):.2f} img/s)', flush=True)
    elapsed = time.time() - t0
    outs = sorted(out.rglob('*.png'))
    manifest = {'arm': args.arm, 'model_id': spec['model'], 'model_revision': revision,
                'native_id2label': dict(enumerate(SAM3_LABELS)), 'prompts': SAM3_PROMPTS,
                'threshold': SAM3_THRESHOLD,
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'device': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
                'inference': 'one vision pass; per prompt the semantic head sigmoid, bilinear to '
                             'view size; argmax over prompts, below threshold -> none',
                'n_inputs': len(files), 'n_outputs': len(outs),
                'images_per_second': (len(todo) / elapsed) if todo and elapsed > 0 else None}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'native_manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    print(f'segment: {len(outs)} native label maps -> {out}', flush=True)


# --- remap (CPU)---------------------------------------------------------------------------------

def cmd_remap(args):
    from PIL import Image
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))
    from footway_segmentation import sha256_file
    arm = map_arm(args.map)
    src, dst = Path(args.inp), Path(args.out)
    native_manifest = json.loads((src / 'native_manifest.json').read_text(encoding='utf-8'))
    if native_manifest['arm'] != arm:
        raise SystemExit(f'{src} holds arm {native_manifest["arm"]}, not {arm}')
    vistas = load_vistas()
    lut = build_lut(ARMS[arm]['labels'], ARM_CLASS_MAP[args.map], vistas)
    n = 0
    for png in sorted(src.rglob('*.png')):
        out = dst / png.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lut[np.asarray(Image.open(png))]).save(out)
        n += 1
    outs = sorted(dst.rglob('*.png'))
    manifest = {'model_id': f'{native_manifest["model_id"]} [remap {args.map}]',
                'model_revision': native_manifest['model_revision'],
                'device': native_manifest.get('device'),
                'id2label': {int(k): v for k, v in vistas_id2label_with_unlabeled(vistas).items()},
                'bench_map': args.map, 'bench_class_map': ARM_CLASS_MAP[args.map],
                'native_manifest': native_manifest, 'n_outputs': len(outs),
                'outputs_sha256': {str(p.relative_to(dst)).replace('\\', '/'): sha256_file(p)
                                   for p in outs}}
    (dst / 'segment_manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    print(f'remap {args.map}: {n} maps -> {dst}', flush=True)


# --- compare (Mac) -------------------------------------------------------------------------------

#: The pre-registered rule (docs/segmenter-bench.md, section 1).
RULE_LAURENS_DISC = 0.72
RULE_LAURENS_DISC_CI_LO = 0.50
RULE_NEAR_PRECISION_GAIN = 0.10
RULE_MAX_AUC_LOSS = 0.02
RULE_SWAP_MAX = 0.55


def arm_readings(root, arm):
    """The pre-registered readings of one arm from its two metrics.json files, or None if either
    is missing. Laurens thresholded numbers are NOT read: nosidewalk_laurens.py freezes the
    baseline's Seattle tau, which is not this arm's."""
    sea_p, lau_p = root / arm / 'seattle' / 'metrics.json', root / arm / 'laurens' / 'metrics.json'
    if not (sea_p.exists() and lau_p.exists()):
        return None
    sea = json.loads(sea_p.read_text(encoding='utf-8'))
    lau = json.loads(lau_p.read_text(encoding='utf-8'))
    pr, ci, var = sea['primary'], sea['ci95'], sea['variants']
    desc, pt = lau['descriptive'], lau['populations']['all']['point']
    return {
        'arm': arm,
        'sea_auc_w': pr['auc_w'], 'sea_auc_ci': ci['auc_w'],
        'sea_disc_auc': pr['disc_auc'], 'sea_disc_ci': ci['disc_auc'],
        'sea_precision_w': pr['precision_w'], 'sea_recall_w': pr['recall_w'],
        'sea_swap_disc_auc': pr['swap_disc_auc'],
        'sea_near_precision': var['gsv/q75/near/walk_share']['precision'],
        'sea_sidewalk_only_auc': var['gsv/q75/all/sidewalk_share']['auc'],
        'lau_gsv_auc': pt['truth|gsv|auc'], 'lau_mly_auc': pt['truth|mly|auc'],
        'lau_gsv_disc_auc': desc['discordant|gsv']['auc'],
        'lau_gsv_disc_ci': desc['discordant|gsv']['auc_ci95'],
        'lau_mly_disc_auc': desc['discordant|mly']['auc'],
    }


def decide(base, r):
    """(qualifies, reasons) under the pre-registered rule."""
    a = (r['lau_gsv_disc_auc'] >= RULE_LAURENS_DISC
         and r['lau_gsv_disc_ci'][0] > RULE_LAURENS_DISC_CI_LO)
    b = r['sea_near_precision'] >= base['sea_near_precision'] + RULE_NEAR_PRECISION_GAIN
    c = r['sea_auc_w'] >= base['sea_auc_w'] - RULE_MAX_AUC_LOSS
    swap = r['sea_swap_disc_auc'] <= RULE_SWAP_MAX
    return (a or b) and c and swap, {'laurens_disc': a, 'near_precision': b,
                                     'no_auc_loss': c, 'swap_collapses': swap}


def cmd_compare(args):
    """One markdown table across arms plus the rule's verdict; the baseline is `baseline`."""
    root = Path(args.root)
    arms = sorted(p.name for p in root.iterdir() if p.is_dir())
    rows = {a: arm_readings(root, a) for a in arms}
    missing = [a for a, r in rows.items() if r is None]
    base = rows.get('baseline')
    if base is None:
        raise SystemExit('no baseline readings')

    def f(x):
        return f'{x:.3f}'

    def fc(x, c):
        return f'{x:.3f} [{c[0]:.2f}, {c[1]:.2f}]'

    print('| arm | Sea AUC_w | Sea disc AUC | Sea P / R at dev tau | Sea near-band P | Sea swap disc '
          '| Sea sidewalk-only AUC | Lau GSV AUC | Lau GSV disc AUC | Lau Mly AUC | Lau Mly disc '
          '| replaces? |')
    print('|' + '---|' * 12)
    order = ['baseline'] + [a for a in arms if a != 'baseline' and rows[a]]
    for a in order:
        r = rows[a]
        if a == 'baseline':
            verdict = '—'
        elif a.endswith('-paths'):
            verdict = 'variant (not eligible)'
        else:
            ok, why = decide(base, r)
            verdict = ('**yes**' if ok else 'no') + ' (' + ', '.join(
                f'{k}={"y" if v else "n"}' for k, v in why.items()) + ')'
        print(f"| {a} | {fc(r['sea_auc_w'], r['sea_auc_ci'])} | {fc(r['sea_disc_auc'], r['sea_disc_ci'])} "
              f"| {f(r['sea_precision_w'])} / {f(r['sea_recall_w'])} | {f(r['sea_near_precision'])} "
              f"| {f(r['sea_swap_disc_auc'])} | {f(r['sea_sidewalk_only_auc'])} | {f(r['lau_gsv_auc'])} "
              f"| {fc(r['lau_gsv_disc_auc'], r['lau_gsv_disc_ci'])} | {f(r['lau_mly_auc'])} "
              f"| {f(r['lau_mly_disc_auc'])} | {verdict} |")
    if missing:
        print(f'\nnot yet scored: {", ".join(missing)}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('segment')
    s.add_argument('--arm', required=True, choices=sorted(ARMS))
    s.add_argument('--in', dest='inp', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--revision', default=None)
    s.add_argument('--batch-size', type=int, default=4)
    s.add_argument('--limit', type=int, default=0, help='smoke test: first N images only')
    s = sub.add_parser('remap')
    s.add_argument('--map', required=True, choices=sorted(ARM_CLASS_MAP))
    s.add_argument('--in', dest='inp', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('compare')
    s.add_argument('--root', default=str(REPO_ROOT / 'docs' / 'data' / 'segmenter_bench'))
    args = ap.parse_args(argv)
    {'segment': cmd_segment, 'remap': cmd_remap, 'compare': cmd_compare}[args.cmd](args)


if __name__ == '__main__':
    main()
