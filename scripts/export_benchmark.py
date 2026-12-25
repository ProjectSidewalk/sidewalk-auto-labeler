"""Build a validation benchmark bundle: sample panos from a run, fetch them native-res.

Reads a bundle's records.jsonl (source + pano id per validated pano) and downloads
each pano at NATIVE resolution — Mapillary `thumb_original` with no downscale, GSV at
max zoom — into <bundle>/panos/<id>.jpg. Resumable: existing files are skipped, so a
flaky run can just be re-run. records.jsonl + verdicts.json already hold the (image-free)
scoring data; these native panos are the imagery half of the HF benchmark (RampNet #21)
and the input the GT labeling tool renders (#26).

With `--bundle`, it also *creates* that records.jsonl: a spatially de-clustered sample of
a run's results.jsonl (`choose_panos`), each record tagged with its sampling stratum as
`benchmark_group` (top / random / empty) so RampNet's scorer can exclude the always-included
densest panos from unbiased estimates. This is the labeler's half of the repo split — it
owns "which panos, and their pixels"; RampNet owns ground truth and scoring.

After every run (including a fully-resumed one) it reconciles the archive against the
records it was built from — so "is this the same data we processed?" is always answerable
mechanically — and writes two files into the archive's manifest dir (the parent of a
`panos/` directory, else the output dir itself, so per-city manifests never collide):
  - index.csv   : panorama_id,filename,bytes,sha256 for every archived pano (durable
                  integrity manifest; built incrementally, unchanged panos aren't re-hashed)
  - decayed.txt : record ids the source says are gone since the run (if any)
The pano id IS the identity — same id means the same immutable source image — so the archive
matches the run exactly, minus any explicitly-listed decayed ids. Decay is expected and not
a failure; it exits non-zero on anything that means the archive isn't trustworthy yet — a
pano file with no matching record (contamination), or a pano missing because a fetch failed
rather than because the source dropped it (re-run to finish those).

    # new benchmark bundle from a finished run (samples, then fetches its panos):
    python scripts/export_benchmark.py runs/clovis/results.jsonl \
        --bundle D:/Git/RampNet/benchmark/clovis --sample 100 --empty-sample 25

    # stratified by rig x producer (RampNet #159/#263, the Lyon label audit): the random
    # and empty strata are split across the groups --group-map names, proportional to
    # each pool with a floor per group (--record-confidence 0.30 would also show the
    # 0.30 tier for review; the Lyon bundle keeps the 0.55 default)
    python scripts/export_benchmark.py runs/lyon/results.jsonl --bundle <dir> \
        --sample 175 --empty-sample 25 --top 5 --seed 159 \
        --group-key camera_model --group-key copyright --group-map group_map.json \
        --group-min 30 --empty-group-min 3

    # existing bundle (writes panos/ next to records.jsonl):
    python scripts/export_benchmark.py D:/Git/RampNet/benchmark/richmond

    # full archive of every processed pano (e.g. onto makelab2) — point it at a run's
    # results.jsonl and a per-city output dir (#17):
    python scripts/export_benchmark.py runs/richmond/results.jsonl --out /data/makelab2/richmond/panos

Needs MAPILLARY_ACCESS_TOKEN (from ./.env) for Mapillary panos.
"""
import argparse
import csv
import fnmatch
import hashlib
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
load_dotenv(REPO_ROOT / ".env")

from detectors import BENCHMARK_CONFIDENCE, DETECTION_STORAGE_FLOOR  # noqa: E402
from detectors import registry  # noqa: E402
from geo import haversine_m as _haversine_m, LatLngSpacingIndex as _SpatialIndex  # noqa: E402
from sources import mapillary  # noqa: E402
from sources import panoramax  # noqa: E402

WORKERS = 6

TOP_N_BY_COUNT = 5     # the densest panos are always included (group "top")

# Two validation panos closer than this almost certainly show the same physical
# curb ramps, so the sampler keeps selected panos at least this far apart: a
# reviewer never judges the same ramps twice, and precision/recall aren't inflated
# by correlated duplicates. Tunable per city/imagery via --min-spacing; deliberately
# well above the Mapillary thinning spacing (~5 m) since that's coverage, not sampling.
DEFAULT_MIN_SPACING_M = 30

# Stratified sampling by a record attribute (--group-key; RampNet #159/#263, the Lyon
# label audit). The random and empty strata are split across groups such as camera
# model x producer, proportional to each group's pool but never below these floors, so
# a small group still gets enough panos to say something about on its own.
DEFAULT_GROUP_MIN = 20
DEFAULT_EMPTY_GROUP_MIN = 3
GROUP_SEP = "|"


# --- Sampling: which panos become the benchmark ---------------------------------------

def _coords(record):
    """(lat, lng) for a record, or None if it carries no position."""
    p = record['pano']
    lat, lng = p.get('lat'), p.get('lng')
    return (lat, lng) if lat is not None and lng is not None else None


def _spread(candidates, k, index, min_spacing):
    """Greedily take up to k candidates (in the given order) that sit at least
    min_spacing metres from every already-accepted point in the shared `index`.

    Records without coordinates are accepted without constraint (graceful
    degradation — a coordinate-less run can't be de-clustered, but must still
    render). Returns (picked, rejected_for_spacing)."""
    picked, rejected = [], 0
    for rec in candidates:
        if len(picked) >= k:
            break
        c = _coords(rec)
        if c is None:
            picked.append(rec)
        elif min_spacing <= 0 or index.far_enough(*c):
            picked.append(rec)
            index.add(*c)
        else:
            rejected += 1
    return picked, rejected


def group_label(record, keys):
    """The raw group label of a record: its pano block's values for `keys`, joined by '|'.

    A missing or null value reads as the empty string, so a camera with no EXIF model
    still lands in a well-defined group.

    Example:
        >>> group_label({'pano': {'camera_model': 'Max', 'copyright': 'ecartip'}},
        ...             ['camera_model', 'copyright'])
        'Max|ecartip'
        >>> group_label({'pano': {'camera_model': None}}, ['camera_model', 'copyright'])
        '|'
    """
    p = record['pano']
    return GROUP_SEP.join('' if p.get(k) is None else str(p.get(k)) for k in keys)


def load_group_map(path):
    """Read a group map: a JSON list of ``[pattern, stratum]`` pairs, first match wins.

    Patterns are shell-style (``fnmatch``, case-sensitive) and match the raw label from
    :func:`group_label`, e.g. ``["Max|ecartip", "ecartip_gopro_max"]``,
    ``["Max|*", "other_gopro_max"]``, ``["*", "other_cameras"]``.
    """
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)
    if not isinstance(pairs, list) or not all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p)
            for p in pairs):
        raise ValueError(f"{path}: a group map is a JSON list of [pattern, stratum] pairs")
    return [tuple(p) for p in pairs]


def check_group_keys(records, keys):
    """Refuse a group key that no record's pano block carries.

    A mistyped key reads as '' on every record, so every pano would land in one stratum
    and the draw would silently be unstratified."""
    missing = [k for k in keys if not any(k in r['pano'] for r in records)]
    if missing:
        raise ValueError(f"group key(s) {missing} appear in no record's pano block")


def make_stratum_of(keys, group_map=None):
    """A ``record -> stratum name`` function for `keys` and an optional group map.

    Without a map the stratum is the raw label. With one, the first pattern that matches
    the raw label names the stratum; a label no pattern matches keeps its raw label, so
    nothing is silently pooled.
    """
    keys = list(keys)
    if not keys:
        raise ValueError("stratified sampling needs at least one group key")

    def stratum_of(record):
        label = group_label(record, keys)
        for pattern, name in group_map or ():
            if fnmatch.fnmatchcase(label, pattern):
                return name
        return label
    return stratum_of


def allocate(total, sizes, minimum):
    """Split `total` picks across groups, proportional to `sizes`, with a floor.

    Every group gets at least ``min(minimum, size)`` and never more than its size; what
    is left is shared in proportion to size by largest remainder, ties broken by name, so
    the result is deterministic and sums to ``min(total, sum(sizes))``. A `total` of 0 or
    less gives every group 0. Floors that alone exceed `total` raise ValueError naming
    the numbers: they would grow the sample past what was asked for.

    Example:
        >>> allocate(100, {'a': 900, 'b': 90, 'c': 10}, 20)
        {'a': 70, 'b': 20, 'c': 10}
        >>> allocate(0, {'a': 900, 'b': 90}, 20)
        {'a': 0, 'b': 0}
    """
    sizes = {g: n for g, n in sizes.items() if n > 0}
    if total <= 0:
        return {g: 0 for g in sorted(sizes)}
    floors = {g: min(minimum, n) for g, n in sizes.items()}
    if sum(floors.values()) > total:
        raise ValueError(
            f"the per-group floors need {sum(floors.values())} picks ({len(floors)} groups, "
            f"floor {minimum}) but the target is {total}: raise the target or lower the floor")
    if sum(floors.values()) == total:
        return dict(sorted(floors.items()))
    fixed, open_ = {}, set(sizes)
    while open_:
        budget = total - sum(fixed.values())
        weight = sum(sizes[g] for g in open_)
        quota = {g: budget * sizes[g] / weight for g in open_}
        pinned = {g: floors[g] for g in open_ if quota[g] < floors[g]}
        pinned.update({g: sizes[g] for g in open_ if quota[g] > sizes[g]})
        if pinned:
            fixed.update(pinned)
            open_ -= set(pinned)
            continue
        base = {g: math.floor(quota[g]) for g in open_}
        spare = budget - sum(base.values())
        for g in sorted(open_, key=lambda g: (-(quota[g] - base[g]), g))[:spare]:
            base[g] += 1
        fixed.update(base)
        break
    return dict(sorted(fixed.items()))


def _choose_grouped(with_det, without_det, rng, index, top, sample, empty_sample,
                    min_spacing, stratum_of, group_min, empty_group_min, report):
    """The random and empty strata, allocated across groups (see :func:`choose_panos`)."""
    top_ids = {r['pano']['panorama_id'] for r in top}
    rest = [r for r in with_det if r['pano']['panorama_id'] not in top_ids]
    rng.shuffle(rest)
    empties = list(without_det)
    rng.shuffle(empties)

    def by_group(recs):
        out = {}
        for r in recs:                       # keeps the shuffled order within a group
            out.setdefault(stratum_of(r), []).append(r)
        return out

    pools = {'random': by_group(rest), 'empty': by_group(empties)}
    targets = {'random': allocate(max(0, sample - len(top)),
                                  {g: len(v) for g, v in pools['random'].items()}, group_min),
               'empty': allocate(empty_sample,
                                 {g: len(v) for g, v in pools['empty'].items()},
                                 empty_group_min)}
    picked = {'random': [], 'empty': []}
    for kind in ('random', 'empty'):
        for g, want in targets[kind].items():
            got, rejected = _spread(pools[kind][g], want, index, min_spacing)
            picked[kind] += [(r, g) for r in got]
            if len(got) < want:              # no silent caps
                why = "spacing" if rejected else "pool"
                print(f"  stratum {g!r}: kept {len(got)}/{want} {kind} panos ({why}).")
    if report is not None:
        top_strata = [stratum_of(r) for r in top]
        report['strata'] = {g: {
            'pool_with_detections': len(pools['random'].get(g, ())),
            'pool_empty': len(pools['empty'].get(g, ())),
            'top': top_strata.count(g),
            'random_target': targets['random'].get(g, 0),
            'random': sum(1 for _, gg in picked['random'] if gg == g),
            'empty_target': targets['empty'].get(g, 0),
            'empty': sum(1 for _, gg in picked['empty'] if gg == g)}
            for g in sorted(set(pools['random']) | set(pools['empty']) | set(top_strata))}

    def tag(r, g):
        return {**r, 'benchmark_stratum': g}
    return ([(tag(r, stratum_of(r)), 'top') for r in top]
            + [(tag(r, g), 'random') for r, g in picked['random']]
            + [(tag(r, g), 'empty') for r, g in picked['empty']])


def choose_panos(records, sample, empty_sample, seed, min_spacing=DEFAULT_MIN_SPACING_M,
                 *, top_n=TOP_N_BY_COUNT, stratum_of=None, group_min=DEFAULT_GROUP_MIN,
                 empty_group_min=DEFAULT_EMPTY_GROUP_MIN, report=None):
    """Return [(record, group)] for a spatially de-clustered validation sample.

    Three strata, all held at least `min_spacing` metres apart — *across* strata as
    well as within — so a reviewer never judges the same physical ramps twice and
    the precision/recall estimate isn't inflated by correlated duplicates:
      - 'top':    the densest *distinct* intersections (up to `top_n`) — a
                  dense-scene stress test, excluded from unbiased scoring.
      - 'random': a spatially spread sample of panos with detections.
      - 'empty':  a spatially spread sample of zero-detection panos (for recall).

    Deterministic given `seed`. `min_spacing=0` disables spacing (the original pure
    random behaviour). Records without lat/lng are included unconstrained. The method
    is city-agnostic by design — it's meant to seed every city's ground-truth set.

    Stratified mode (``stratum_of``, a ``record -> name`` function such as
    :func:`make_stratum_of` builds): 'top' is drawn exactly as above, then the 'random'
    and 'empty' targets are split across strata with :func:`allocate` (proportional to
    each stratum's pool, at least ``group_min`` / ``empty_group_min`` each), and each
    stratum is spread in turn, in name order, against the same spacing index. Returned
    records are shallow copies carrying ``benchmark_stratum``; ``report``, if given, is
    filled with the per-stratum pools, targets and picks. Without ``stratum_of`` the
    draw is the unstratified one, unchanged.

    Example (stratified, the shape of the Lyon audit):
        stratum_of = make_stratum_of(['camera_model', 'copyright'], group_map)
        chosen = choose_panos(records, 150, 25, seed=159, top_n=10,
                              stratum_of=stratum_of, group_min=20)
    """
    rng = random.Random(seed)
    with_det = [r for r in records if r['detections']]
    without_det = [r for r in records if not r['detections']]
    index = _SpatialIndex(min_spacing)

    # top: densest first, but only one pano per distinct location.
    by_density = sorted(with_det, key=lambda r: len(r['detections']), reverse=True)
    top, _ = _spread(by_density, top_n, index, min_spacing)
    if stratum_of is not None:
        return _choose_grouped(with_det, without_det, rng, index, top, sample,
                               empty_sample, min_spacing, stratum_of, group_min,
                               empty_group_min, report)
    top_ids = {r['pano']['panorama_id'] for r in top}

    # random: spread across the remaining detection panos.
    rest = [r for r in with_det if r['pano']['panorama_id'] not in top_ids]
    rng.shuffle(rest)
    n_random = max(0, sample - len(top))
    random_sel, rej_r = _spread(rest, n_random, index, min_spacing)

    # empty: spread across the zero-detection panos.
    empties = list(without_det)
    rng.shuffle(empties)
    empty_sel, rej_e = _spread(empties, empty_sample, index, min_spacing)

    # No silent caps: if spacing (not scarcity) kept us short of a target, say so.
    if min_spacing > 0 and rej_r and len(random_sel) < n_random:
        print(f"  spatial sampling: kept {len(random_sel)}/{n_random} detection panos "
              f"at >= {min_spacing} m spacing (area too dense for more).")
    if min_spacing > 0 and rej_e and len(empty_sel) < empty_sample:
        print(f"  spatial sampling: kept {len(empty_sel)}/{empty_sample} empty panos "
              f"at >= {min_spacing} m spacing.")

    return ([(r, 'top') for r in top]
            + [(r, 'random') for r in random_sel]
            + [(r, 'empty') for r in empty_sel])


def _of_type(record, label_type):
    """`record` with only `label_type`'s detections (#168). A CurbRamp-only record comes back
    unchanged. One from a multi-type run becomes a true single-type record: label_type and
    label_types name the bundle's type, `models` holds only its entry, the line-level model_*
    are its provenance, and the line-level decode/border markers are its own (absent when
    argmax/exclude, as main.py writes them). Raises ValueError for a record whose run never
    checked for the type."""
    types = registry.record_types(record)
    if label_type not in types:
        raise ValueError(f"record {record['pano'].get('panorama_id')} ran {types}, not "
                         f"{label_type}")
    if registry.is_legacy_type_set(types):
        return record
    decode, border = registry.type_markers(record, label_type)
    out = {**record, 'detections': registry.detections_of_type(record, label_type),
           'label_type': label_type, 'label_types': [label_type],
           'models': {label_type: record['models'][label_type]},
           **registry.provenance_for(record, label_type)}
    out.pop('detection_decode', None)
    out.pop('detection_border', None)
    if decode != 'argmax':
        out['detection_decode'] = decode
    if border != 'exclude':
        out['detection_border'] = border
    return out


def write_bundle_records(results_path, bundle_dir, sample, empty_sample, seed, min_spacing,
                         *, top_n=TOP_N_BY_COUNT, group_keys=(), group_map=None,
                         group_min=DEFAULT_GROUP_MIN, empty_group_min=DEFAULT_EMPTY_GROUP_MIN,
                         record_confidence=None, label_type=registry.CURB_RAMP):
    """Sample `results_path` into `bundle_dir`/records.jsonl and return that path.

    `label_type` (#168) picks whose detections the bundle is about: only that type's are
    kept, the strata are drawn at its spec's benchmark tier, and `record_confidence`
    defaults to that tier. A record from a multi-type run is written with line-level
    `label_type` set to the bundle's type; a CurbRamp bundle of a CurbRamp-only run is
    byte-identical to before, and sample.json names the type only when it is not CurbRamp.

    Each record keeps its Stage-1 shape plus `benchmark_group` (the sampling stratum),
    so the bundle carries its own strata — RampNet's labeler/scorer doesn't have to
    recover them from a verdicts file that doesn't exist yet for a fresh city.

    With `group_keys` the draw is stratified (see :func:`choose_panos`): every record
    also carries `benchmark_stratum`, and sample.json records the keys, the map and the
    per-stratum pools, targets and picks. `record_confidence` below the benchmark
    threshold keeps the detections down to it in records.jsonl (for a review that also
    judges a lower tier, e.g. 0.30), while the strata stay defined at the benchmark
    threshold: "random" still means a detection at 0.55, "empty" none at 0.55.
    `top_n` sets the size of the 'top' stratum. Every one of these defaults to the
    unstratified behaviour, and sample.json only gains keys for a non-default setting.

    An existing records.jsonl is never re-sampled: once a reviewer has judged a bundle,
    silently changing which panos are in it would invalidate their verdicts. Delete the
    file to draw a new sample.
    """
    spec = registry.spec_for(label_type)
    bench = spec.benchmark_confidence
    if bench is None:
        raise ValueError(f"{label_type} has no benchmark tier: no bundle of it has been judged, so "
                         f"there is no threshold to draw one at")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    records_path = bundle_dir / "records.jsonl"
    if records_path.exists():
        n = sum(1 for line in open(records_path, encoding="utf-8") if line.strip())
        print(f"{records_path} already exists ({n} records) — keeping that sample "
              f"(sampling flags ignored; delete it to re-sample).")
        return records_path

    if record_confidence is None:
        record_confidence = bench
    if record_confidence > bench:
        raise ValueError(f"record_confidence {record_confidence} is above the benchmark "
                         f"threshold {bench}: 'random' panos could carry no "
                         f"detection")
    if record_confidence < spec.storage_floor:
        raise ValueError(f"record_confidence {record_confidence} is below the storage floor "
                         f"{spec.storage_floor}: results.jsonl holds no peaks that low")
    with open(results_path, encoding="utf-8") as f:
        records = [_of_type(json.loads(line), label_type) for line in f if line.strip()]
    # results.jsonl stores candidate peaks down to a storage floor below the operational
    # threshold (detectors/__init__.py); the benchmark contract — the sampling strata
    # ("with detections" vs "empty") and the records RampNet's GT tooling reads — is
    # defined over operational detections only. A lower record_confidence widens only
    # what records.jsonl shows the reviewer, never the strata.
    if group_keys:
        check_group_keys(records, group_keys)
    raw = {r['pano']['panorama_id']: r['detections'] for r in records} \
        if record_confidence < bench else {}
    records = [{**r, 'detections': [d for d in r['detections']
                                    if d['confidence'] >= bench]}
               for r in records]
    report = {}
    stratum_of = make_stratum_of(group_keys, group_map) if group_keys else None
    chosen = choose_panos(records, sample, empty_sample, seed, min_spacing, top_n=top_n,
                          stratum_of=stratum_of, group_min=group_min,
                          empty_group_min=empty_group_min, report=report)
    chosen.sort(key=lambda rg: rg[0]['pano']['panorama_id'])
    if raw:        # the lower tier, for the chosen records only
        chosen = [({**rec, 'detections': [d for d in raw[rec['pano']['panorama_id']]
                                          if d['confidence'] >= record_confidence]}, group)
                  for rec, group in chosen]

    with open(records_path, "w", encoding="utf-8", newline="\n") as f:  # LF on every platform
        for rec, group in chosen:
            f.write(json.dumps({**rec, "benchmark_group": group}) + "\n")

    groups = {g: sum(1 for _, gg in chosen if gg == g) for g in ("top", "random", "empty")}
    meta = {"source_records": str(results_path), "source_record_count": len(records),
            "sample": sample, "empty_sample": empty_sample, "seed": seed,
            "min_spacing_m": min_spacing, "min_confidence": bench,
            "selected": len(chosen), "groups": groups}
    if label_type != registry.CURB_RAMP:
        meta["label_type"] = label_type
    if top_n != TOP_N_BY_COUNT:
        meta["top_n"] = top_n
    if record_confidence != bench:
        meta["record_confidence"] = record_confidence
    if stratum_of is not None:
        meta["stratified"] = {"group_keys": list(group_keys),
                              "group_map": [list(p) for p in group_map or ()],
                              "group_min": group_min, "empty_group_min": empty_group_min,
                              "spread_order": "strata in name order, one shared spacing "
                                              "index: an earlier name claims contested "
                                              "ground first",
                              "strata": report["strata"]}
    (bundle_dir / "sample.json").write_text(json.dumps(meta, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")
    print(f"Sampled {len(chosen)} of {len(records)} panos -> {records_path} "
          f"(top {groups['top']} / random {groups['random']} / empty {groups['empty']})")
    for g, row in (report.get("strata") or {}).items():
        print(f"  {g}: top {row['top']} / random {row['random']} of {row['random_target']} "
              f"/ empty {row['empty']} of {row['empty_target']} "
              f"(pools {row['pool_with_detections']} / {row['pool_empty']})")
    return records_path


GONE = "gone"      # the source says this pano no longer exists — expected decay
ERROR = "error"    # transient/unknown — the archive is incomplete, not decayed


def fetch_native(pano_id, source, out_path):
    """Download one pano at native resolution to out_path. Returns None on success,
    else (kind, message) where kind is GONE or ERROR.

    Writes through a .part file: a fetch that dies partway must never leave bytes at
    out_path, because the resume check is "does the file exist?" and reconcile would
    then hash a truncated image into index.csv as verified.
    """
    part = out_path.with_suffix(out_path.suffix + ".part")
    try:
        if source == "mapillary":
            meta, gone = mapillary.fetch_image_metadata(pano_id)
            if gone:
                return GONE, "image no longer exists on Mapillary"
            if meta is None:
                return ERROR, "Graph API metadata unavailable"
            url = meta.get("thumb_original_url")
            if not url:
                return GONE, "metadata carries no thumb_original_url"
            resp = requests.get(url, timeout=180)
            resp.raise_for_status()
            part.write_bytes(resp.content)              # raw native bytes, no resize
        elif source == "panoramax":
            item, gone = panoramax.fetch_item(pano_id)
            if gone:
                return GONE, "picture no longer exists on Panoramax"
            if item is None:
                return ERROR, "STAC item unavailable"
            # The native archive is the HD original by definition, whatever asset the run
            # detected on (#161): never let it silently become the SD derivative.
            url = panoramax.image_url(item, asset="hd")
            if not url:
                return GONE, "item carries no hd asset"
            # Paced by the source's picture limiter (1/s, #161) like the run itself.
            resp = panoramax._get(url, "picture", timeout=180)
            resp.raise_for_status()
            part.write_bytes(resp.content)              # the original upload, no resize
        else:  # gsv
            from streetlevel import streetview  # lazy: Mapillary-only archives don't need it
            meta = streetview.find_panorama_by_id(pano_id)
            if meta is None:
                return GONE, "no such panorama"
            img = streetview.get_panorama(meta, zoom=len(meta.image_sizes) - 1)  # max zoom
            img.save(part, "JPEG", quality=95)
        if part.stat().st_size == 0:
            raise OSError("downloaded 0 bytes")
        part.replace(out_path)
        return None
    except Exception as e:
        return ERROR, str(e)
    finally:
        part.unlink(missing_ok=True)


def _sha256(path, _bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_dir(panos_dir):
    """Where index.csv / decayed.txt live for an archive whose images are in `panos_dir`.

    Beside a `panos/` directory (so a bundle's manifest sits at its root, next to
    records.jsonl), otherwise inside the output dir itself. The second case matters:
    `--out /archive/<city>` must not drop its manifest in `/archive/`, where the next
    city's run would overwrite it.
    """
    return panos_dir.parent if panos_dir.name == "panos" else panos_dir


def reconcile(records_path, panos_dir, expected, failures=None):
    """Prove the archive matches the records it was built from, and write a durable
    integrity record. Runs after every fetch (even a fully-resumed one), so the question
    "is this the same data we processed?" is always answerable mechanically.

    `expected` is the list of panorama_ids from the records (in file order; may repeat).
    `failures` maps pano_id -> (kind, message) for this pass's failed fetches, which is
    what separates a decayed pano (GONE — the source says it's gone) from one we simply
    failed to fetch (ERROR — re-run and it'll appear). Writes, into manifest_dir():
      - index.csv   : panorama_id,filename,bytes,sha256 for every archived pano
      - decayed.txt : record ids the source says are gone, if any
    index.csv is built incrementally — a pano already recorded with a matching size is not
    re-hashed on a resumed run, so only newly fetched panos pay the hashing cost.
    Returns (decayed_count, incomplete_count, extra_count); 0/0/0 is a clean 1:1 archive."""
    failures = failures or {}
    expected_ids = set(expected)
    if len(expected) != len(expected_ids):
        print(f"  note: records list {len(expected) - len(expected_ids)} duplicate pano id(s)")
    present = {p.stem: p for p in panos_dir.glob("*.jpg")}

    # A 0-byte file is not an archived pano; it only stops the resume from re-fetching.
    for pid in [pid for pid, p in present.items() if p.stat().st_size == 0]:
        present.pop(pid).unlink()
        print(f"  removed empty file {pid}.jpg — it will be re-fetched next run")
    present_ids = set(present)

    verified = expected_ids & present_ids          # archived and backed by a record
    missing = expected_ids - present_ids           # decayed, or not fetched yet
    extra = present_ids - expected_ids             # files with no matching record
    decayed = {pid for pid in missing if failures.get(pid, (None,))[0] == GONE}
    incomplete = missing - decayed                 # fetch failed / never attempted

    out_dir = manifest_dir(panos_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.csv"

    prior = {}
    if index_path.exists():
        with open(index_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                prior[row["panorama_id"]] = row

    rows = []
    for pid in tqdm(sorted(verified), desc="Hashing archive", unit="pano"):
        p = present[pid]
        size = p.stat().st_size
        cached = prior.get(pid)
        if cached and int(cached["bytes"]) == size and cached.get("sha256"):
            sha = cached["sha256"]                  # unchanged since last index — reuse
        else:
            sha = _sha256(p)
        rows.append((pid, p.name, size, sha))

    with open(index_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["panorama_id", "filename", "bytes", "sha256"])
        w.writerows(rows)

    decayed_path = out_dir / "decayed.txt"
    if decayed:
        decayed_path.write_text("".join(pid + "\n" for pid in sorted(decayed)), encoding="utf-8")
    elif decayed_path.exists():
        decayed_path.unlink()                       # a resume recovered them — clear stale list

    print(f"--- Reconcile: {records_path.name} vs {panos_dir} ---")
    print(f"  records (unique panos): {len(expected_ids)}")
    print(f"  archived + verified:    {len(rows)}  -> {index_path.name}")
    print(f"  missing (source gone):  {len(decayed)}" + (f"  -> {decayed_path.name}" if decayed else ""))
    if incomplete:
        print(f"  missing (fetch failed): {len(incomplete)}, e.g. {sorted(incomplete)[:3]}")
    if extra:
        print(f"  WARNING: {len(extra)} pano file(s) not in records, e.g. {sorted(extra)[:3]}")
    if extra:
        status = f"ANOMALY — {len(extra)} file(s) not backed by a record"
    elif incomplete:
        status = (f"INCOMPLETE — {len(incomplete)} pano(s) missing from a failed fetch, "
                  f"not from source decay; re-run to finish")
    elif decayed:
        status = (f"OK with decay — {len(decayed)} pano(s) gone from the source since the "
                  f"run (recorded in {decayed_path.name})")
    else:
        status = "OK — archive matches records 1:1"
    print(f"  STATUS: {status}")
    return len(decayed), len(incomplete), len(extra)


def main():
    ap = argparse.ArgumentParser(description="Fetch native-res panos for a benchmark bundle or full run.")
    ap.add_argument("source", help="A bundle dir (with records.jsonl) OR a records/results .jsonl file.")
    ap.add_argument("--out", type=Path,
                    help="Output dir for panos. Default: <bundle>/panos when SOURCE is a bundle dir; "
                         "required when SOURCE is a .jsonl file (e.g. a makelab2 path).")
    ap.add_argument("--bundle", type=Path,
                    help="Build a benchmark bundle here from SOURCE (a run's results.jsonl): "
                         "samples panos into <bundle>/records.jsonl, then fetches them into "
                         "<bundle>/panos. An existing records.jsonl is reused, never re-sampled.")
    ap.add_argument("--sample", type=int, default=100,
                    help="With --bundle: detection panos to sample (default: %(default)s).")
    ap.add_argument("--empty-sample", type=int, default=25,
                    help="With --bundle: zero-detection panos to sample (default: %(default)s).")
    ap.add_argument("--seed", type=int, default=0,
                    help="With --bundle: sampling seed (default: %(default)s).")
    ap.add_argument("--min-spacing", type=float, default=DEFAULT_MIN_SPACING_M,
                    help="With --bundle: min metres between sampled panos "
                         "(default: %(default)s; 0 disables).")
    ap.add_argument("--top", type=int, default=TOP_N_BY_COUNT,
                    help="With --bundle: size of the 'top' (densest) stratum "
                         "(default: %(default)s).")
    ap.add_argument("--group-key", action="append", default=[],
                    help="With --bundle: stratify the random and empty strata by this "
                         "field of the pano block (repeatable, e.g. --group-key camera_model "
                         "--group-key copyright). Default: no stratification.")
    ap.add_argument("--group-map", type=Path,
                    help="With --group-key: JSON list of [pattern, stratum] pairs that "
                         "names and merges raw groups ('Max|ecartip'); first match wins.")
    ap.add_argument("--group-min", type=int, default=DEFAULT_GROUP_MIN,
                    help="With --group-key: minimum random panos per stratum "
                         "(default: %(default)s).")
    ap.add_argument("--empty-group-min", type=int, default=DEFAULT_EMPTY_GROUP_MIN,
                    help="With --group-key: minimum empty panos per stratum "
                         "(default: %(default)s).")
    ap.add_argument("--record-confidence", type=float, default=None,
                    help="With --bundle: keep detections down to this confidence in "
                         "records.jsonl (strata stay defined at the benchmark threshold; "
                         f"default: the label type's benchmark tier, {BENCHMARK_CONFIDENCE} "
                         "for CurbRamp).")
    ap.add_argument("--label-type", default=registry.CURB_RAMP, choices=sorted(registry.SPECS),
                    help="With --bundle: which label type's detections to sample and keep "
                         "(#168; default: %(default)s); strata use that type's benchmark tier.")
    ap.add_argument("--records-only", action="store_true",
                    help="With --bundle: write records.jsonl and stop — no fetch, no "
                         "reconcile. For sourcing the pixels elsewhere (e.g. copying the "
                         "sampled ids out of an existing full-city archive); re-run without "
                         "it afterwards to fetch anything missing and verify.")
    args = ap.parse_args()

    src = Path(args.source)
    if args.bundle:
        if src.is_dir():
            sys.exit("--bundle takes a run's results.jsonl as SOURCE, not a directory")
        if args.group_map and not args.group_key:
            sys.exit("--group-map needs at least one --group-key")
        try:
            records_path = write_bundle_records(
                src, args.bundle, args.sample, args.empty_sample, args.seed, args.min_spacing,
                top_n=args.top, group_keys=args.group_key,
                group_map=load_group_map(args.group_map) if args.group_map else None,
                group_min=args.group_min, empty_group_min=args.empty_group_min,
                record_confidence=args.record_confidence, label_type=args.label_type)
        except ValueError as e:
            sys.exit(f"export_benchmark: {e}")
        panos_dir = args.out or (args.bundle / "panos")
        if args.records_only:
            return
    elif src.is_dir():
        records_path = src / "records.jsonl"
        panos_dir = args.out or (src / "panos")
    else:
        records_path = src
        if args.out is None:
            sys.exit("--out is required when SOURCE is a .jsonl file")
        panos_dir = args.out
    if not records_path.exists():
        sys.exit(f"No records file at {records_path}")
    panos_dir.mkdir(parents=True, exist_ok=True)

    # One listing of the (potentially 70k-file, potentially NFS) panos dir serves both the
    # resume check and the "already present" count; reconcile takes a fresh one afterwards.
    already = {p.stem for p in panos_dir.glob("*.jpg")}
    expected = []   # every panorama_id in the records — the set the archive must match
    todo = {}       # keyed by pano id: a duplicated record must not race itself
    with open(records_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)["pano"]
            pid, source = p["panorama_id"], p.get("source", "gsv")
            expected.append(pid)
            if pid not in already:
                todo[pid] = (pid, source, panos_dir / f"{pid}.jpg")
    todo = list(todo.values())

    label = args.bundle.name if args.bundle else src.name
    print(f"{label}: {len(todo)} panos to fetch -> {panos_dir} "
          f"({len(already)} already present)")

    failures = {}
    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {pool.submit(fetch_native, pid, source, out): pid for pid, source, out in todo}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Fetching {label}"):
                err = fut.result()
                if err:
                    failures[futs[fut]] = err
        print(f"Done: {len(todo) - len(failures)} fetched, {len(failures)} failed.")
        for pid, (kind, msg) in sorted(failures.items()):
            print(f"  {'GONE  ' if kind == GONE else 'FAILED'} {pid}: {msg}")

    # Always verify — reconcile the archive against the records and (re)write the integrity
    # index, even when nothing was fetched this pass (a resumed / already-complete run).
    # Decay is expected on Mapillary and only recorded (decayed.txt); a pano missing because
    # a fetch failed, or a file with no matching record, means the archive isn't trustworthy
    # yet and exits non-zero.
    _decayed, incomplete, extra = reconcile(records_path, panos_dir, expected, failures)
    if extra or incomplete:
        sys.exit(1)


if __name__ == "__main__":
    main()
