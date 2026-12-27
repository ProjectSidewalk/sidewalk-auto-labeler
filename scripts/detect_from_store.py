"""Run the detector over a list of pano ids whose pixels are in a local pano store.

Why this exists (issue #56): a city's deployed AI labels can outlive the imagery they were
computed on. For Vancouver, a year after submission about a third of the labeled panos no
longer resolve by id on GSV and two thirds are gone from coverage, so neither `main.py`
(a coverage scan) nor `scripts/reinfer.py` (a by-id re-fetch) can rebuild the run. Project
Sidewalk's own pano store still holds the native-resolution JPEGs, and the server's
`/backupImage/<id>/metadata` still describes every pano. This runner joins the two:

  * pano ids   : `--ids <file>` and/or `--labels <rawLabels geojson>` (the panos carrying
                 labels), plus `--sample-unlabeled N --seed S` store panos that carry none
                 (the benchmark's empty stratum). The selection is written once to
                 `<run-dir>/store_ids.txt` + `store_selection.json` (+ the sample alone in
                 `store_sampled_ids.txt`) and reused on resume, so a store that grows
                 between sessions cannot change the sample. The selection JSON and the
                 sampled ids are git-tracked; the full id list is not (the labeled part is
                 rebuilt from the label pull, whose sha256 the gate report records).
                 The selection binds the store (resolved path), its layout and the server:
                 a later call with any of them different is refused, --metadata-only too.
  * pano block : GET <server>/backupImage/<id>/metadata, sequential and spaced (a 429's
                 Retry-After is honoured), cached one JSON per id under
                 `<run-dir>/store_metadata/` so a resume never re-GETs. The block has every
                 key sources/gsv.build_pano_record writes; what the server cannot supply
                 (links, history, source, source_metadata, depth) is [] / null,
                 `source_detail` is "ps_store", and `camera_height_status` is `no_depth` --
                 heights come from the store's depth artifacts via
                 `scripts/harvest_depth.py --from-store`. `camera_pitch` / `camera_roll` are
                 the PS pano row's, which may not share streetlevel's convention; harmless
                 while GSV fusion is flat (apply_pose off), but do not mix them with a GSV
                 run's pitch/roll without checking.
  * pixels     : `<store>/<id[:2]>/<id>.jpg` (sharded) or `<store>/<id>.jpg` (flat),
                 detected from where the selected ids' JPEGs actually are, normalized by
                 panorama.normalize_image -- the same clamp + resize as the GSV download
                 path.

Detection, records and resume are main.py's own (`main._process`, `main.handle_result`,
`main.build_output_line`, `already_processed.txt`), so the output is an ordinary
`results.jsonl`. The manifest is bound to the model like any run (`main.bind_model`) and
carries a `pixels` block saying where the pixels and metadata came from. In the server-
metadata mode above it is `imagery_source: gsv`; records mode (below) inherits its source. main.py refuses a run dir whose manifest carries `pixels`, and this runner
refuses a run dir that main.py already wrote records into, so the two never append to one
file. send_to_ps.py refuses a store-built file carrying CurbRamp labels (it would re-insert
the city's live labels) unless --allow-store-file is given; one of other types only passes.

In the server-metadata mode the detector (CurbRamp only) always runs with the defaults, the
argmax decode (#111) and the `exclude` border rule (#130), and this runner has no flag for
either: that mode exists to reproduce the city's LIVE labels, and every live label was placed
by argmax and found under `exclude` (the seam band dropped). `keep` or `wrap` would add
seam-band peaks the live labels never had, so the store run would no longer be a
reproduction. Records mode runs each type under its spec's own frame (Crosswalk: argmax,
`keep`), as main.py does.

Every mode detects at fp32: there is no --precision flag, and a run directory bound to fp16 is
refused.

Deterministic skips are cached and logged with their reason in `store_skipped.jsonl`:
`jpg_missing` (no JPEG in the store), `metadata_404_null_field_or_no_file`, the metadata
endpoint's 404 -- which does NOT mean "no backup": the server answers 404 unless its file
is on disk AND the pano_data row has non-null width/height/lat/lng/camera_heading/
camera_pitch (PanoDataService.getLocalBackupImage), and since this runner only asks after
finding the JPEG, a 404 here is most often a null camera_pitch -- a non-random set, which
the provenance gate reports by count and share; `metadata_incomplete`; and
`jpg_unreadable`. The first two are poison-guarded like harvest_depth's NO_DEPTH: when
either exceeds SKIP_ALARM_RATE of a pass (minimum SKIP_ALARM_MIN) it is NOT cached -- an
unmounted or wrong --store, or a wrong --server, would otherwise skip the whole run
forever -- unless --accept-skip-rate says the rate was checked by hand. Network and HTTP
errors are left uncached and retried next run.

A store JPEG that is not the whole panorama (store_frame.py, #238) is refused as a failure:
nothing is detected on it and it is not cached, so its pano stays pending and a repaired file
is picked up. Those panos are listed in `store_wrong_frame.jsonl` (rewritten by every pass, the
metadata pass included) and counted as `wrong_frame` in the manifest's run entry.

    # 1. metadata only (no model, no GPU): fill the cache first, anywhere the store is
    python scripts/detect_from_store.py --run-dir runs/vancouver \\
        --store /projects/makeabilitylab/sidewalk_panos/Panoramas/vancouver-wa \\
        --labels runs/vancouver/provenance_gate/raw_labels.geojson --labels-user <ai uuid> \\
        --sample-unlabeled 300 --seed 56 \\
        --server https://sidewalk-vancouver.cs.washington.edu --metadata-only

    # 2. the detection run (same arguments, without --metadata-only)

RECORDS MODE (`--records <results.jsonl>`): a new label type on panos a city already holds.
The ids AND each pano block come from a results file PS has already received, copied
verbatim, so the new file describes every pano exactly as PS already holds it: its source
(Mapillary, Panoramax or GSV), its position (a reposition.py output's moved panos included)
and its credit line. No server is asked for metadata (--server is refused), and the run's
manifest takes `imagery_source` (and `mapillary_position`) from the manifest beside the
records file, and copies its `area.geojson`, so position_check.py can score the new file as
it scored the old one. "Already received" is checked, not assumed: the records file needs
send_to_ps.py's submission record beside it (`<file>.submission.json`) with the file's own
sha256 and at least one line sent (records_received), and the endpoints it names are kept
in the manifest's `pixels` block as `records_received_by` (recorded, not bound: it may grow).
send_to_ps.check_live_positions cannot catch the wrong file here, because it reads only the
new run directory's records. `--types` / `--crosswalk-checkpoint` work as in main.py; each type's
frame is its spec's. This mode exists for a second label type (#168): its file is store-built
(the manifest's `pixels` block), so send_to_ps.py still refuses it when it carries CurbRamp.

    python scripts/detect_from_store.py --run-dir runs/juneau_crosswalk \\
        --store <store>/juneau-ak --records runs/juneau/results.check.jsonl \\
        --types Crosswalk --crosswalk-checkpoint <path>/final_step_1000.pth

The records file is bound by resolved path as well as sha256, like the store: a resume from
another checkout of the same file is refused (use the checkout the run started in, or a new
--run-dir). `pixels.store` is wherever the pixels were read from, often a scratch copy; the
durable source is the PS pano store.

Memory: a 16384x8192 JPEG decodes to ~400 MB, and the convert('RGB') copy doubles that to
a peak of ~800 MB per worker before the resize, so --workers defaults to 8 (~6.4 GB), not
main.py's 50.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image

# A 16384x8192 store pano is 134 MP, past PIL's decompression-bomb warning (89 MP). These
# are the lab's own files, so the guard is lifted once for this process, here, rather than
# re-set inside every per-pano read.
Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import depth as depthlib  # noqa: E402
from detectors.batching import BATCH_SIZE_HELP, report_detector  # noqa: E402
from store_frame import is_wrong_frame  # noqa: E402

SOURCE_DETAIL = 'ps_store'
API_METADATA = '/backupImage/{pano_id}/metadata'
METADATA_DIR = 'store_metadata'
SKIP_LOG = 'store_skipped.jsonl'
WRONG_FRAME_LOG = 'store_wrong_frame.jsonl'
IDS_FILE = 'store_ids.txt'
SAMPLED_IDS_FILE = 'store_sampled_ids.txt'
SELECTION_FILE = 'store_selection.json'
DEFAULT_WORKERS = 8
LAYOUT_PROBE = 200      # selected ids probed to decide the store's layout

# Same politeness as scripts/coverage_check.py's metadata probe: one request at a time,
# spaced, retrying a 5xx / 429 / connection error after a backoff.
REQUEST_SPACING_S = 0.2
REQUEST_BACKOFF_S = (2.0, 8.0)
RETRY_AFTER_CAP_S = 60.0
REQUEST_TIMEOUT_S = 30

# Deterministic skip reasons (cached, never retried).
SKIP_NO_JPEG = 'jpg_missing'
# /backupImage/<id>/metadata's 404: the server has no file for the pano, OR its pano_data
# row has a null width/height/lat/lng/camera_heading/camera_pitch. Named for what it is,
# not "no backup" -- see the module docstring.
SKIP_METADATA_UNSERVED = 'metadata_404_null_field_or_no_file'
SKIP_METADATA_INCOMPLETE = 'metadata_incomplete'
SKIP_NOT_AN_IMAGE = 'jpg_unreadable'
# A store JPEG that is not the whole panorama (store_frame, #238): a failure, never cached, so a
# pano whose file is repaired (sidewalk-panorama-tools#274) is picked up by the next run. The
# panos refused for it are listed in WRONG_FRAME_LOG, because a re-run alone never clears them.
FAIL_WRONG_FRAME = 'jpg_wrong_frame'

# Poison guard (as harvest_depth.NO_DEPTH_ALARM_*): these two outcomes are what a wrong or
# unmounted --store, a stray layout, or a wrong --server produce for EVERY pano, so above
# this share of a pass they are not cached (and so retried next run) unless the operator
# passes --accept-skip-rate after checking by hand.
GUARDED_SKIPS = (SKIP_NO_JPEG, SKIP_METADATA_UNSERVED)
SKIP_ALARM_RATE = 0.05
SKIP_ALARM_MIN = 20

# The pano-block keys the server must supply; anything else may be null.
REQUIRED_METADATA = ('lat', 'lng', 'width', 'height', 'cameraHeading')

_request_lock = threading.Lock()
_last_request = [0.0]


# ------------------------------------------------------------------------------ the store

def store_layout(store, ids, probe=LAYOUT_PROBE):
    """'sharded' (`<id[:2]>/<id>.jpg`, pano-tools' layout) or 'flat' (`<id>.jpg`), decided
    from where the first `probe` of the selected `ids` actually have their JPEG -- not from
    what happens to sit at the store's root, where one stray JPEG would otherwise make every
    id of a sharded store read `jpg_missing`. Refuses a store where none of the probed ids
    has a JPEG in either layout (wrong path, or an unmounted share), and one where both
    layouts hold some of them."""
    store = Path(store)
    if not store.is_dir():
        raise SystemExit(f'--store {store}: not a directory')
    probed = list(dict.fromkeys(ids))[:probe]
    hits = {layout: sum(jpg_path(store, layout, pid).is_file() for pid in probed)
            for layout in ('sharded', 'flat')}
    if hits['sharded'] and hits['flat']:
        raise SystemExit(f'--store {store}: of {len(probed)} probed ids, {hits["sharded"]} have '
                         f'a sharded JPEG and {hits["flat"]} a flat one; refusing a mixed store.')
    if not hits['sharded'] and not hits['flat']:
        raise SystemExit(f'--store {store}: none of the first {len(probed)} selected ids has a '
                         f'JPEG there (<id[:2]>/<id>.jpg or <id>.jpg). Wrong path, or the share '
                         f'is not mounted?')
    return 'sharded' if hits['sharded'] else 'flat'


def jpg_path(store, layout, pano_id):
    store = Path(store)
    return store / pano_id[:2] / f'{pano_id}.jpg' if layout == 'sharded' else store / f'{pano_id}.jpg'


def _is_pano_jpg(name):
    """A pano JPEG, not a sidecar: pano-tools writes `<id>.w<width>.jpg` display copies
    beside the originals, and a GSV pano id never contains a dot."""
    return name.endswith('.jpg') and '.' not in name[:-4]


def store_ids(store, layout):
    """Every pano id with a JPEG in the store, sorted (so a seeded sample is reproducible).
    In a sharded store only two-character shard dirs count, and only JPEGs whose id starts
    with their dir's name -- anything else there is not where jpg_path would look for it."""
    store = Path(store)
    if layout == 'flat':
        dirs = [store]
    else:
        dirs = sorted(p for p in store.iterdir() if p.is_dir() and len(p.name) == 2)
    ids = []
    for d in dirs:
        with os.scandir(d) as it:
            ids.extend(e.name[:-4] for e in it if e.is_file() and _is_pano_jpg(e.name)
                       and (layout == 'flat' or e.name[:2] == d.name))
    return sorted(ids)


# -------------------------------------------------------------------------------- the ids

def read_id_file(path):
    """Pano ids, one per line; blank lines and `#` comments ignored."""
    ids = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            ids.append(line)
    return ids


def label_pano_ids(path, user=None):
    """Pano ids carrying labels in a /v3/api/rawLabels geojson, first-seen order. `user`
    restricts to one user_id (the AI account). Reads `pano_id` (v3) or `gsv_panorama_id`
    (older exports)."""
    with open(path, encoding='utf-8') as f:
        feats = json.load(f)['features']
    ids = []
    for ft in feats:
        q = ft.get('properties') or {}
        if user is not None and str(q.get('user_id')) != user:
            continue
        pid = q.get('pano_id') or q.get('gsv_panorama_id')
        if pid:
            ids.append(pid)
    return list(dict.fromkeys(ids))


def sample_unlabeled(all_store_ids, exclude, n, seed):
    """`n` store ids not in `exclude`, drawn with random.Random(seed) from the SORTED
    candidates, so the same store, list and seed always give the same sample."""
    pool = sorted(set(all_store_ids) - set(exclude))
    if n > len(pool):
        raise SystemExit(f'--sample-unlabeled {n}: only {len(pool)} unlabeled pano(s) in the store')
    return sorted(random.Random(seed).sample(pool, n))


def _sha256_lines(ids):
    return hashlib.sha256(''.join(f'{i}\n' for i in ids).encode('utf-8')).hexdigest()


def normalize_server(server):
    """The server as it is bound and recorded: no trailing slash."""
    return server.rstrip('/')


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_records(path):
    """(ids in file order, {pano_id: pano block}) from a results.jsonl, for --records.
    Refuses a pano that appears twice: the file must say one thing about each pano, since
    its block is what the new records will carry."""
    ids, blocks = [], {}
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                pano = json.loads(line)['pano']
                pid = pano['panorama_id']
            except (ValueError, KeyError, TypeError) as e:
                raise SystemExit(f'--records {path}: line {n} is not a results record with a '
                                 f'pano block and its panorama_id ({type(e).__name__}: {e}).')
            if pid in blocks:
                raise SystemExit(f'--records {path}: pano {pid} appears twice (line {n}); '
                                 f'records mode needs one block per pano.')
            ids.append(pid)
            blocks[pid] = pano
    if not ids:
        raise SystemExit(f'--records {path}: no records')
    return ids, blocks


def _line_count(value):
    """A record's `submitted_lines`: absent/null = 0, else an int; anything else raises
    ValueError (records_received turns it into a refusal)."""
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'submitted_lines {value!r} is not a line count')
    return value


def _lines_sent(entry):
    """Did this endpoint entry of a submission record send any line (single-type, or any
    type of a multi-type record)?"""
    if not isinstance(entry, dict):
        return False
    if _line_count(entry.get('submitted_lines')) > 0:
        return True
    types = entry.get('types')
    return isinstance(types, dict) and any(
        isinstance(t, dict) and _line_count(t.get('submitted_lines')) > 0 for t in types.values())


def records_received(path, sha256):
    """The endpoints that received the --records file, sorted, from send_to_ps.py's
    submission record beside it (`<file>.submission.json`). Refuses a file with no record,
    an unreadable one, one recording another version of the file (its sha256 differs) and
    one that sent no line anywhere.

    Records mode copies every pano block on the premise that PS already holds it, and
    send_to_ps.check_live_positions compares a new file only with the campaigns recorded in
    the NEW run's directory, so it cannot see that the blocks came from the wrong file.
    Pointed at runs/juneau/results.jsonl instead of results.check.jsonl (the reposition.py
    output that was sent), a run would copy the pre-reposition positions of the moved panos.
    The record is what says which file was sent. A partly sent file passes: this is about
    which file, and its unsent panos are then new to PS, not moved.

    Any endpoint in the record counts, a local development server included; nothing here
    knows which servers are real. The operator reads the returned list (the manifest's
    `pixels.records_received_by`, also printed on the run's `-> store` line) to see which PS
    received it."""
    from send_to_ps import submission_record_path
    rec_path = submission_record_path(str(path))
    if not rec_path.is_file():
        raise SystemExit(f'--records {path}: no submission record ({rec_path.name}) beside it, so '
                         f'nothing says PS received this file. Records mode copies its pano blocks '
                         f'as what PS holds; give the file a campaign sent (e.g. results.check.jsonl '
                         f'after reposition.py, not results.jsonl).')
    try:
        record = json.loads(rec_path.read_text(encoding='utf-8'))
    except ValueError as e:
        raise SystemExit(f'--records {path}: {rec_path.name} is not readable JSON ({e})')
    if not isinstance(record, dict) or record.get('sha256') != sha256:
        raise SystemExit(f'--records {path}: {rec_path.name} records sha256 '
                         f'{record.get("sha256") if isinstance(record, dict) else None!r}, but the '
                         f'file hashes to {sha256!r}; PS received another version of it.')
    endpoints = record.get('endpoints') if isinstance(record.get('endpoints'), dict) else {}
    try:
        sent = sorted(ep for ep, entry in endpoints.items() if _lines_sent(entry))
    except ValueError as e:
        raise SystemExit(f'--records {path}: {rec_path.name}: {e}.')
    if not sent:
        raise SystemExit(f'--records {path}: {rec_path.name} has no lines sent to any endpoint.')
    return sent


def records_source(path):
    """The source run's settings the new manifest inherits, from the manifest.json beside
    the records file: imagery_source (absent = gsv, as main.py reads it) and, for Mapillary,
    mapillary_position. Its area.geojson must be there too (position_check.py reads it)."""
    run = Path(path).resolve().parent
    manifest_path, area_path = run / 'manifest.json', run / 'area.geojson'
    for p in (manifest_path, area_path):
        if not p.is_file():
            raise SystemExit(f'--records {path}: no {p.name} beside it; records mode inherits the '
                             f'source run\'s imagery source and area from its run directory.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    out = {'imagery_source': manifest.get('imagery_source', 'gsv')}
    if 'mapillary_position' in manifest:
        out['mapillary_position'] = manifest['mapillary_position']
    return out, area_path


def select_ids(run_dir, store, layout, input_ids, n_unlabeled, seed, server, records=None):
    """The run's pano list: the input ids followed by the unlabeled sample. Written once
    (store_ids.txt + store_selection.json + store_sampled_ids.txt) and REUSED on every
    later call, so a resume processes exactly the list the run started with. A later call
    with different inputs, sample size, seed, store (compared resolved, so a trailing slash
    or a relative path is the same store), layout or server is refused rather than silently
    forking the run -- the server too, because the metadata cache and the cached 404 skips
    came from it, and a detection pass must not record another server in its manifest.

    In records mode (`records` = {'path', 'sha256'} of the --records file) `server` is None
    and the records file is bound instead, by resolved path and sha256: its pano blocks are
    what the run writes, so a file edited mid-run must not resume into the same results."""
    ids_path, sel_path = run_dir / IDS_FILE, run_dir / SELECTION_FILE
    store = str(Path(store).resolve())
    selection = {'input_ids_sha256': _sha256_lines(input_ids), 'n_input_ids': len(input_ids),
                 'sample_unlabeled': n_unlabeled, 'seed': seed}
    bound = {**selection, 'store': store, 'layout': layout,
             'server': None if server is None else normalize_server(server)}
    if records is not None:
        bound['records'] = records
    if sel_path.exists():
        recorded = json.loads(sel_path.read_text(encoding='utf-8'))
        for key, value in bound.items():
            if recorded.get(key) != value:
                raise SystemExit(
                    f'{run_dir} was started with a different pano selection ({key}: recorded '
                    f'{recorded.get(key)!r}, now {value!r}). Use a new --run-dir, or pass the '
                    f'arguments the run was started with.')
        ids = read_id_file(ids_path)
        if _sha256_lines(ids) != recorded['ids_sha256']:
            raise SystemExit(f'{ids_path} does not match the sha256 recorded in {sel_path.name}; '
                             f'it was edited after the run started.')
        return ids, recorded
    sample = []
    if n_unlabeled:
        sample = sample_unlabeled(store_ids(store, layout), input_ids, n_unlabeled, seed)
    ids = list(dict.fromkeys(list(input_ids) + sample))
    run_dir.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(''.join(f'{i}\n' for i in ids), encoding='utf-8', newline='\n')
    (run_dir / SAMPLED_IDS_FILE).write_text(''.join(f'{i}\n' for i in sample),
                                            encoding='utf-8', newline='\n')
    selection = {**bound, 'ids_sha256': _sha256_lines(ids), 'n_ids': len(ids),
                 'n_sampled_unlabeled': len(sample), 'sampled_ids_sha256': _sha256_lines(sample),
                 'selected_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    sel_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    return ids, selection


# ---------------------------------------------------------------------------- the server

def _retry_after_s(response, default):
    try:
        return min(max(float(response.headers.get('Retry-After')), 0.0), RETRY_AFTER_CAP_S)
    except (AttributeError, TypeError, ValueError):
        return default


def _get_spaced(url):
    """One GET, serialized across worker threads and spaced REQUEST_SPACING_S from the
    previous one. Returns the response, or None when no answer came back."""
    with _request_lock:
        wait = _last_request[0] + REQUEST_SPACING_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            return requests.get(url, timeout=REQUEST_TIMEOUT_S, allow_redirects=False)
        except requests.RequestException:
            return None
        finally:
            _last_request[0] = time.monotonic()


def fetch_metadata(server, pano_id, cache_dir):
    """('ok', dict) | ('skipped', reason) | ('failure', reason) for one pano's
    /backupImage/<id>/metadata, served from the cache when present.

    404 is deterministic, SKIP_METADATA_UNSERVED: the server has no file for the pano, or
    its pano_data row has a null width/height/lat/lng/camera_heading/camera_pitch
    (PanoDataService.getLocalBackupImage returns None for either) -- since the caller has
    already found the JPEG in the store, usually the latter. A 5xx, a 429 or a
    connection error is retried after REQUEST_BACKOFF_S (a 429 honours Retry-After) and
    then left as a retryable failure; any other status, a redirect, or a 200 that is not
    a JSON object is a retryable failure too -- a login page served with 200 must never
    become a cached pano block."""
    cache = Path(cache_dir) / f'{pano_id}.json'
    if cache.exists():
        return 'ok', json.loads(cache.read_text(encoding='utf-8'))
    url = server.rstrip('/') + API_METADATA.format(pano_id=pano_id)
    status = None
    for attempt in range(len(REQUEST_BACKOFF_S) + 1):
        response = _get_spaced(url)
        status = None if response is None else response.status_code
        if status == 200:
            try:
                body = response.json()
            except ValueError:
                return 'failure', f'metadata: 200 but not JSON from {url}'
            if not isinstance(body, dict):
                return 'failure', f'metadata: 200 but not a JSON object from {url}'
            if body.get('panoId') not in (None, pano_id):
                return 'failure', f'metadata: asked for {pano_id}, got {body.get("panoId")}'
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + '.part')
            tmp.write_text(json.dumps(body), encoding='utf-8')
            tmp.replace(cache)
            return 'ok', body
        if status == 404:
            return 'skipped', SKIP_METADATA_UNSERVED
        if status is not None and status < 500 and status != 429:
            return 'failure', f'metadata: HTTP {status} from {url}'
        if attempt < len(REQUEST_BACKOFF_S):
            backoff = REQUEST_BACKOFF_S[attempt]
            time.sleep(_retry_after_s(response, backoff) if status == 429 else backoff)
    return 'failure', f'metadata: {"no answer" if status is None else f"HTTP {status}"} from {url}'


def _capture_date(value):
    """'YYYY-MM' from the server's captureDate, else None."""
    if isinstance(value, str) and len(value) >= 7 and value[4] == '-' \
            and value[:4].isdigit() and value[5:7].isdigit():
        return value[:7]
    return None


def _float_or_none(value):
    return None if value is None else float(value)


def pano_record_from_ps(pano_id, meta):
    """The results.jsonl pano block for a pano described only by Project Sidewalk's
    /backupImage/<id>/metadata. Same keys as sources/gsv.build_pano_record, in the same
    order; the values PS does not hold are [] / None, and `source_detail` says where the
    block came from. Raises KeyError / TypeError / ValueError on unusable metadata.

    `camera_pitch` / `camera_roll` are the PS pano row's values. They may not share
    streetlevel's convention (sign, and the row may have been written by another client),
    so they are not interchangeable with a main.py GSV record's; harmless while GSV fusion
    ignores pose (apply_pose off, #27/#52), and to be checked before anything applies them.

    Example:
        >>> b = pano_record_from_ps('P', {'lat': 45.6, 'lng': -122.5, 'width': 16384,
        ...     'height': 8192, 'cameraHeading': 90.0, 'captureDate': '2023-05'})
        >>> b['capture_date'], b['source_detail'], b['camera_height_status']
        ('2023-05', 'ps_store', 'no_depth')
    """
    for key in REQUIRED_METADATA:
        if meta.get(key) is None:
            raise KeyError(key)
    return {
        'panorama_id': pano_id,
        'capture_date': _capture_date(meta.get('captureDate')),
        'width': int(meta['width']),
        'height': int(meta['height']),
        'tile_width': meta.get('tileWidth'),
        'tile_height': meta.get('tileHeight'),
        'lat': float(meta['lat']),
        'lng': float(meta['lng']),
        'camera_heading': float(meta['cameraHeading']),
        'camera_pitch': _float_or_none(meta.get('cameraPitch')),
        'camera_roll': _float_or_none(meta.get('cameraRoll')),
        # The provider's own credit string when the server has it -- what sources/gsv.py
        # stores from streetlevel's copyright_message.
        'copyright': meta.get('copyright'),
        'source': None,
        'history': [],
        'links': [],
        'camera_make': None,
        'camera_model': None,
        'camera_type': 'equirectangular',
        'source_detail': SOURCE_DETAIL,
        'uploader': None,
        'source_metadata': None,
        **depthlib.camera_height_fields(None),
    }


# ---------------------------------------------------------------------------- per pano

class WrongFrame(ValueError):
    """A store JPEG that is not the whole panorama (store_frame.is_wrong_frame)."""

    def __init__(self, native, recorded):
        super().__init__(f'{native} file for a pano recorded at {recorded}')
        self.failure = {'status': 'failure', 'reason': FAIL_WRONG_FRAME,
                        'native': list(native), 'recorded': list(recorded)}


def load_store_image(path, recorded):
    """(4096x2048 RGB PIL image, native (w, h)) for one store JPEG of a pano whose recorded
    size is `recorded`. Raises WrongFrame from the header, before the decode. PIL's
    decompression-bomb guard is lifted once, at import (see the module top)."""
    # panorama imports streetlevel, which hard-imports pyexiv2; on klone's Rocky 8 nodes its
    # libexiv2 needs a newer glibc. sources.gsv registers a stub for it first (this pipeline
    # never writes EXIF), so import that before panorama. Without it every pano failed on
    # klone (job 43303411), and the half-imported panorama then lacked normalize_image.
    import sources.gsv  # noqa: F401
    import panorama
    with Image.open(path) as im:
        native = im.size
        if is_wrong_frame(native, recorded):
            raise WrongFrame(native, recorded)
        image = im.convert('RGB')
    return panorama.normalize_image(image), native


def fetch_from_store(pano_id, store, layout, server, cache_dir):
    """main.py's source contract (`fetch_pano`), for a store pano: success with the pano
    block and image, or a deterministic 'skipped' / retryable 'failure' with a reason."""
    from PIL import UnidentifiedImageError
    path = jpg_path(store, layout, pano_id)
    if not path.is_file():
        return {'status': 'skipped', 'reason': SKIP_NO_JPEG}
    status, meta = fetch_metadata(server, pano_id, cache_dir)
    if status != 'ok':
        return {'status': status, 'reason': meta}
    try:
        pano = pano_record_from_ps(pano_id, meta)
    except (KeyError, TypeError, ValueError) as e:
        return {'status': 'skipped', 'reason': f'{SKIP_METADATA_INCOMPLETE}: {e}'}
    try:
        image, native = load_store_image(path, (pano['width'], pano['height']))
    except UnidentifiedImageError:
        return {'status': 'skipped', 'reason': SKIP_NOT_AN_IMAGE}
    except WrongFrame as e:
        return e.failure
    result = {'status': 'success', 'pano': pano, 'image': image}
    if native != (pano['width'], pano['height']):
        result['native_size_mismatch'] = True
    return result


def fetch_from_records(pano_id, store, layout, blocks):
    """fetch_from_store for records mode: the pixels from the store, the pano block a copy
    of the --records file's own (never rebuilt, so it says what PS already holds)."""
    from PIL import UnidentifiedImageError
    path = jpg_path(store, layout, pano_id)
    if not path.is_file():
        return {'status': 'skipped', 'reason': SKIP_NO_JPEG}
    pano = json.loads(json.dumps(blocks[pano_id]))
    try:
        image, native = load_store_image(path, (pano.get('width'), pano.get('height')))
    except UnidentifiedImageError:
        return {'status': 'skipped', 'reason': SKIP_NOT_AN_IMAGE}
    except WrongFrame as e:
        return e.failure
    result = {'status': 'success', 'pano': pano, 'image': image}
    if native != (pano.get('width'), pano.get('height')):
        result['native_size_mismatch'] = True
    return result


def log_skip(run_dir, pano_id, reason):
    with open(run_dir / SKIP_LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps({'pano_id': pano_id, 'reason': reason,
                            'at': datetime.now(timezone.utc).isoformat(timespec='seconds')}) + '\n')


def load_skips(run_dir):
    """{pano_id: reason} from store_skipped.jsonl (last reason wins)."""
    path = Path(run_dir) / SKIP_LOG
    skips = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                skips[row['pano_id']] = row['reason']
    return skips


def _wrong_frame_rows(run_dir):
    path = Path(run_dir) / WRONG_FRAME_LOG
    if not path.exists():
        return {}
    rows = map(json.loads, path.read_text(encoding='utf-8').splitlines())
    return {row['pano_id']: row for row in rows}


def load_wrong_frames(run_dir):
    """{pano_id: reason} from store_wrong_frame.jsonl: the panos whose store JPEG was not the
    whole panorama when a pass last looked. They are pending, not skipped."""
    return {pid: row['reason'] for pid, row in _wrong_frame_rows(run_dir).items()}


def update_wrong_frames(run_dir, found, whole=()):
    """Rewrite store_wrong_frame.jsonl after a pass: add `found` ({pano_id: a
    WrongFrame.failure}), drop the panos in `whole` (seen repaired) and every pano already
    processed or skipped, whichever pass did that (an earlier one may have been interrupted
    before it got here). Only `found` rows are `confirmed`: a pass also calls this with nothing
    found as it starts, so a row it does not reach, or finds another failure for, stays listed
    but unconfirmed, and provenance_gate.py counts that pano as pending. Rows have
    store_skipped.jsonl's `pano_id` and `reason`, plus both sizes."""
    import main
    path = Path(run_dir) / WRONG_FRAME_LOG
    gone = main.load_processed_ids(Path(run_dir) / 'already_processed.txt') | set(whole)
    rows = {pid: {**row, 'confirmed': False}
            for pid, row in _wrong_frame_rows(run_dir).items() if pid not in gone}
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    rows.update({pid: {'pano_id': pid, 'reason': f['reason'], 'native': f['native'],
                       'recorded': f['recorded'], 'at': now, 'confirmed': True} for pid, f in found.items()})
    if rows or path.exists():
        tmp = path.with_name(path.name + '.part')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows.values()), encoding='utf-8')
        tmp.replace(path)


def wrong_frame_note(n):
    return (f'{n} with a store JPEG that is not the whole panorama (see {WRONG_FRAME_LOG}): '
            f'pending until the store file is repaired, a re-run alone does not help')


# ---------------------------------------------------------------------------- manifest

# `pixels` keys recorded but not bound: refreshed on every pass and ignored when a resume
# compares pixels. `records_received_by` (records mode) is the endpoints the --records file's
# submission record says received it; it may grow (the source file sent to prod later), and
# manifests written before it existed lack it.
PIXELS_UNBOUND = ('records_received_by',)


def pixels_block(selection):
    if selection.get('records') is not None:
        # Records mode: the pano blocks came from the bound records file, not a server.
        return {'store': selection['store'], 'layout': selection['layout'],
                'pano_blocks': 'records', 'records': selection['records'],
                'ids_sha256': selection['ids_sha256'], 'n_ids': selection['n_ids']}
    return {'store': selection['store'], 'layout': selection['layout'],
            'server': selection['server'], 'metadata': API_METADATA,
            'ids_sha256': selection['ids_sha256'], 'n_ids': selection['n_ids'],
            'n_sampled_unlabeled': selection['n_sampled_unlabeled'],
            'seed': selection['seed'], 'source_detail': SOURCE_DETAIL}


def bind_manifest(run_dir, provenance, pixels, source=None):
    """Load or create runs/<name>/manifest.json for a store run and bind it: its imagery
    source, this code's storage floor, its label types and every type's model (main.py's
    binders) and one `pixels` block. An existing manifest from a scan (area hash, no runs,
    no results.jsonl) is adopted; one bound to another store, server or id list is refused,
    and so is a run dir that main.py has already written records into (runs or
    results.jsonl, but no `pixels`): appending store records to a scanned run would mix two
    pixel sources in one file.

    `source` is records mode's inherited settings (records_source: imagery_source, and
    mapillary_position for Mapillary). Without it this is a server-metadata run: GSV, and
    CurbRamp only, since it exists to reproduce a city's live CurbRamp labels."""
    import main
    from importlib.metadata import version as pkg_version
    from detectors import registry
    pmap = main.provenance_map(provenance)
    if source is None and not registry.is_legacy_type_set(pmap):
        raise SystemExit(f'a store run from server metadata detects CurbRamp only, not '
                         f'{", ".join(sorted(pmap))}; another type needs --records (issue #168).')
    source = source or {'imagery_source': 'gsv'}
    imagery_source = source['imagery_source']
    curb = registry.CURB_RAMP in pmap
    path = run_dir / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('imagery_source', 'gsv') != imagery_source:
            raise SystemExit(f"{run_dir.name} is a '{manifest.get('imagery_source', 'gsv')}' "
                             f"run; this store run writes '{imagery_source}' records. Use a new "
                             f"--run-dir.")
        if manifest.get('pixels') is None and (manifest.get('runs')
                                               or (run_dir / 'results.jsonl').exists()):
            raise SystemExit(f'{run_dir.name} already holds records written by main.py (no '
                             f'`pixels` block in its manifest); a store run must not append to '
                             f'them. Use a new --run-dir.')
        # The top-level floor is CurbRamp's (absent = a pre-floor 0.55 run; null = CurbRamp never
        # ran, and bind_label_types below refuses bringing it to such a run). Another type's
        # floor is bound in models[T] by bind_models.
        floor = manifest.get('detection_storage_floor', 0.55)
        if curb and floor is not None and floor != main.DETECTION_STORAGE_FLOOR:
            raise SystemExit(f'{run_dir.name} stores detections down to {floor}; this code '
                             f'stores down to {main.DETECTION_STORAGE_FLOOR}. Use a new --run-dir.')
        bound = manifest.get('pixels')
        if bound is not None:
            bound = {k: v for k, v in bound.items() if k not in PIXELS_UNBOUND}
        unbound = {k: v for k, v in pixels.items() if k not in PIXELS_UNBOUND}
        if bound is not None and bound != unbound:
            diff = sorted(k for k in set(bound) | set(unbound) if bound.get(k) != unbound.get(k))
            raise SystemExit(f'{run_dir.name} is bound to other pixels ({", ".join(diff)} '
                             f'differ). Use a new --run-dir.')
        # An fp16 run with no records yet passes the checks above, and would keep its key.
        if manifest.get(main.PRECISION_KEY, main.DEFAULT_PRECISION) != main.DEFAULT_PRECISION:
            raise SystemExit(f'{run_dir.name} is bound to {manifest[main.PRECISION_KEY]}; this '
                             f'script detects at {main.DEFAULT_PRECISION} only. Use a new --run-dir.')
        main.bind_label_types(manifest, pmap, run_dir, types_flag=source is not None)
        main.bind_model(manifest, pmap[main.primary_type(pmap)], run_dir.name)
        main.bind_models(manifest, pmap, run_dir.name)
        if not curb:
            for key in ('detection_storage_floor', 'detection_decode', 'detection_border'):
                if manifest.get(key) is not None:
                    manifest[key] = None
        manifest['pixels'] = pixels
        manifest.setdefault('runs', [])
    else:
        manifest = {
            'run_name': run_dir.name,
            'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'imagery_source': imagery_source,
            **main._manifest_model_blocks(pmap),
            'detection_storage_floor': main.DETECTION_STORAGE_FLOOR if curb else None,
            'max_peaks_per_pano': main.MAX_PEAKS_PER_PANO,
            'streetlevel_version': pkg_version('streetlevel'),
            'pixels': pixels,
            'runs': [],
        }
        if 'mapillary_position' in source:
            manifest['mapillary_position'] = source['mapillary_position']
    main.save_manifest(path, manifest)
    return manifest


# --------------------------------------------------------------------------------- runs

def skips_look_poisoned(n_reason, n_pass):
    """Is this pass's share of one guarded skip reason high enough to suspect a wrong or
    unmounted --store, or a wrong --server, rather than genuinely missing panos? See
    SKIP_ALARM_RATE; the minimum keeps a small --limit pass from tripping on a few."""
    return n_reason >= SKIP_ALARM_MIN and n_reason / max(n_pass, 1) > SKIP_ALARM_RATE


def commit_guarded_skips(run_dir, f_cache, deferred, n_pass, accept_rate=False):
    """Cache and log the pass's GUARDED_SKIPS (`deferred`: [(pano_id, reason)]) unless a
    reason looks poisoned (skips_look_poisoned) and the operator has not accepted the
    rate. Returns {reason: n refused}; a refused pano stays uncached and is retried."""
    by_reason = {}
    for pid, reason in deferred:
        by_reason.setdefault(reason, []).append(pid)
    refused = {}
    for reason, pids in sorted(by_reason.items()):
        if skips_look_poisoned(len(pids), n_pass) and not accept_rate:
            refused[reason] = len(pids)
            print(f'  REFUSING to cache {len(pids)} `{reason}` skip(s) ({100 * len(pids) / n_pass:.1f}% '
                  f'of this pass, threshold {100 * SKIP_ALARM_RATE:.0f}%). A rate this high is far '
                  f'more likely a wrong or unmounted --store, or a wrong --server, than panos that '
                  f'are really missing; caching it would skip them forever. Check, then re-run '
                  f'(add --accept-skip-rate if the rate is real).')
            continue
        for pid in pids:
            log_skip(run_dir, pid, reason)
            f_cache.write(f'{pid}\n')
        f_cache.flush()
    return refused


def prefetch_metadata(run_dir, ids, store, layout, server, accept_skip_rate=False):
    """--metadata-only: fill store_metadata/ without loading a model. Deterministic skips
    are cached exactly as the detection pass would cache them, under the same poison
    guard. Each pano's JPEG header is read too, so store_wrong_frame.jsonl is complete
    before any detection (corner_posdetect.py select reads it at this point)."""
    import main
    done = main.resume_ids(run_dir / 'already_processed.txt', run_dir / 'results.jsonl',
                           repair=False)
    cache_dir = run_dir / METADATA_DIR
    counts = {'cached': 0, 'fetched': 0, 'skipped': 0, 'failed': 0}
    deferred, n_pass = [], 0
    whole, wrong_frames = set(), {}
    update_wrong_frames(run_dir, {})

    def check_frame(pid, meta):
        try:
            recorded = (int(meta['width']), int(meta['height']))    # as pano_record_from_ps
            with Image.open(jpg_path(store, layout, pid)) as im:
                native = im.size
        except (OSError, KeyError, TypeError, ValueError):   # unusable: the detection pass says so
            return
        if is_wrong_frame(native, recorded):
            wrong_frames[pid] = WrongFrame(native, recorded).failure
        else:
            whole.add(pid)

    with open(run_dir / 'already_processed.txt', 'a', encoding='utf-8') as f_cache:
        for pid in ids:
            if pid in done:
                continue
            if (cache_dir / f'{pid}.json').exists():
                counts['cached'] += 1
                check_frame(pid, fetch_metadata(server, pid, cache_dir)[1])
                continue
            n_pass += 1
            if not jpg_path(store, layout, pid).is_file():
                status, reason = 'skipped', SKIP_NO_JPEG
            else:
                status, reason = fetch_metadata(server, pid, cache_dir)
            if status == 'ok':
                counts['fetched'] += 1
                check_frame(pid, reason)
            elif status == 'skipped':
                counts['skipped'] += 1
                if reason in GUARDED_SKIPS:
                    deferred.append((pid, reason))
                    continue
                log_skip(run_dir, pid, reason)
                f_cache.write(f'{pid}\n')
                f_cache.flush()
            else:
                counts['failed'] += 1
                print(f'  {pid}: {reason} (will retry)')
        refused = commit_guarded_skips(run_dir, f_cache, deferred, n_pass, accept_skip_rate)
    counts['skipped'] -= sum(refused.values())
    counts['failed'] += sum(refused.values())
    update_wrong_frames(run_dir, wrong_frames, whole)
    print(f'-> metadata: {counts}')
    if wrong_frames:
        print(f'-> {wrong_frame_note(len(wrong_frames))}.')
    return counts


def run(run_dir, ids, store, layout, server, selection, workers, limit, accept_skip_rate=False,
        batch_size=1, *, types=None, type_kwargs=None, blocks=None, source=None, received=None):
    """The detection pass. Loads the models, binds the manifest, and appends to
    results.jsonl through main.handle_result in id-list order. GUARDED_SKIPS are held back
    until the pass ends and cached only if their rate passes the poison guard.
    ``batch_size`` (issue #2) applies only when this call loads the models; detectors
    already set on main (main.detectors / main.curb_ramp_detector) are reused as they are,
    and left open. Ones this call loaded are closed on every exit path, and unset so a
    later call loads fresh ones.

    ``types`` (default CurbRamp) and ``type_kwargs`` are registry.load_detectors'. Records
    mode passes ``blocks`` ({pano_id: pano block}, read_records) and ``source``
    (records_source's settings) and ``received`` (records_received's endpoints, recorded in
    the manifest's `pixels`); the server is then unused."""
    import main
    from detectors import ModelProvenanceError, registry
    types = sorted(types or [registry.CURB_RAMP])
    preset = main._loaded_detectors()
    if preset:
        if sorted(preset) != types:
            raise SystemExit(f'detectors already loaded for {sorted(preset)}, not {types}')
        return _detect_pass(main, run_dir, ids, store, layout, server, selection, workers,
                            limit, accept_skip_rate, blocks, source, received)
    try:
        loaded = registry.load_detectors(types, type_kwargs=type_kwargs, batch_size=batch_size)
    except ModelProvenanceError as e:
        raise SystemExit(str(e))
    try:
        main.check_fixed_frames(loaded)
        main.detectors.update(loaded)
        main.curb_ramp_detector = loaded.get(registry.CURB_RAMP)
        return _detect_pass(main, run_dir, ids, store, layout, server, selection, workers,
                            limit, accept_skip_rate, blocks, source, received)
    finally:
        for t, d in loaded.items():
            d.close()
            main.detectors.pop(t, None)
        main.curb_ramp_detector = None


def _detect_pass(main, run_dir, ids, store, layout, server, selection, workers, limit,
                 accept_skip_rate, blocks=None, source=None, received=None):
    """run()'s body, with the detectors already loaded on main."""
    from concurrent.futures import ThreadPoolExecutor
    loaded = main._loaded_detectors()
    provenance = {t: d.provenance for t, d in loaded.items()}
    pixels = pixels_block(selection)
    if received is not None:
        pixels['records_received_by'] = list(received)
    manifest = bind_manifest(run_dir, provenance, pixels, source)
    started = datetime.now(timezone.utc).isoformat(timespec='seconds')

    done = main.resume_ids(run_dir / 'already_processed.txt', run_dir / 'results.jsonl')
    # Panos last seen with a wrong-frame file go last: never cached, they would otherwise fill
    # every --limit pass.
    update_wrong_frames(run_dir, {})
    listed = load_wrong_frames(run_dir)
    todo = sorted((pid for pid in ids if pid not in done), key=lambda pid: pid in listed)
    if limit is not None:
        todo = todo[:limit]
    print(f'-> {len(ids)} ids, {len(set(ids) & done)} already done or skipped, '
          f'{len(todo)} to process -> {run_dir / "results.jsonl"}')

    cache_dir = run_dir / METADATA_DIR
    counts = {'success': 0, 'skipped': 0, 'failed': 0}
    size_mismatch = 0
    deferred, wrong_frames = [], {}

    def work(pid):
        box = {}

        def thunk():
            if blocks is not None:
                fetched = fetch_from_records(pid, store, layout, blocks)
            else:
                fetched = fetch_from_store(pid, store, layout, server, cache_dir)
            box.update(fetched)
            return fetched
        result = main._process(pid, thunk)
        result['native_size_mismatch'] = box.get('native_size_mismatch', False)
        if box.get('reason') == FAIL_WRONG_FRAME:
            result['wrong_frame'] = box
        return result

    t_pass = time.perf_counter()
    with open(run_dir / 'already_processed.txt', 'a', encoding='utf-8') as f_cache, \
         open(run_dir / 'results.jsonl', 'a', encoding='utf-8') as f_out, \
         ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, pid) for pid in todo]
        try:
            from tqdm import tqdm
            it = tqdm(futures, desc='Detecting from store')
        except ImportError:
            it = futures
        for fut in it:
            result = fut.result()
            if 'wrong_frame' in result:
                wrong_frames[result['pano_id']] = result['wrong_frame']
            if result['status'] == 'skipped':
                reason = result.get('reason', 'unknown')
                if reason in GUARDED_SKIPS:
                    deferred.append((result['pano_id'], reason))
                    counts['skipped'] += 1
                    continue
                log_skip(run_dir, result['pano_id'], reason)
            outcome = main.handle_result(result, f_cache, f_out, provenance)
            counts[outcome] += 1
            size_mismatch += outcome == 'success' and result['native_size_mismatch']
        refused = commit_guarded_skips(run_dir, f_cache, deferred, len(todo), accept_skip_rate)
    wall = time.perf_counter() - t_pass
    counts['skipped'] -= sum(refused.values())
    counts['failed'] += sum(refused.values())

    update_wrong_frames(run_dir, wrong_frames)

    # record_run merges its `scan` dict into the entry; the store pass uses it for its own
    # counts, so the gate report can cite them from the manifest.
    main.record_run(run_dir / 'manifest.json', manifest, started, len(todo), counts['success'],
                    counts['skipped'], counts['failed'], phase='store', provenance=provenance,
                    scan={'native_size_mismatch': size_mismatch,
                          'wrong_frame': len(wrong_frames),
                          'guarded_skips_refused': refused})
    print(f"-> {counts['success']} written, {counts['skipped']} skipped (see {SKIP_LOG}), "
          f"{counts['failed'] - len(wrong_frames)} failed (re-run to retry)"
          + (f", {wrong_frame_note(len(wrong_frames))}." if wrong_frames else "."))
    for t, detector in sorted(loaded.items()):
        if len(loaded) > 1:
            print(f'-> {t}:')
        report_detector(detector, wall, counts['success'])
    if size_mismatch:
        where = 'records file\'s' if blocks is not None else 'server\'s'
        print(f'-> NOTE: {size_mismatch} store JPEG(s) differ in size from the {where} '
              f'width/height; their detections are still keyed by the {where} dimensions.')
    return counts


def main_cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run-dir', type=Path, required=True, help='runs/<name>')
    ap.add_argument('--store', type=Path, required=True,
                    help='pano store root: <id[:2]>/<id>.jpg or <id>.jpg (autodetected)')
    ap.add_argument('--server',
                    help='Project Sidewalk server serving /backupImage/<id>/metadata '
                         '(required unless --records)')
    ap.add_argument('--records', type=Path,
                    help='records mode: a results.jsonl PS already received (its '
                         '<file>.submission.json must record the same sha256); its pano ids and '
                         'pano blocks (copied verbatim) define the run. Excludes --server, --ids, '
                         '--labels, --labels-user, --sample-unlabeled, --seed and --metadata-only')
    ap.add_argument('--types', type=main_types_arg, default=None, metavar='TYPES',
                    help='comma list of label types (default CurbRamp); a type other than '
                         'CurbRamp needs --records')
    ap.add_argument('--crosswalk-checkpoint', default=os.environ.get('CROSSWALK_CHECKPOINT'),
                    metavar='PATH', help='the Crosswalk .pth (env CROSSWALK_CHECKPOINT); '
                                         'required when --types includes Crosswalk')
    ap.add_argument('--ids', type=Path, help='file of pano ids, one per line')
    ap.add_argument('--labels', type=Path, help='a /v3/api/rawLabels geojson; its pano ids')
    ap.add_argument('--labels-user', help='with --labels: only this user_id\'s labels')
    ap.add_argument('--sample-unlabeled', type=int, default=0, metavar='N',
                    help='also process N store panos that are not in the id list')
    # default None, read as 0 in server mode, so records mode can refuse an explicit --seed 0 too.
    ap.add_argument('--seed', type=int, default=None,
                    help='seed for --sample-unlabeled (default 0)')
    ap.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
    ap.add_argument('--batch-size', type=int, default=1, help=BATCH_SIZE_HELP)
    ap.add_argument('--limit', type=int, help='process at most this many new panos')
    ap.add_argument('--metadata-only', action='store_true',
                    help='only fetch and cache the server metadata; no model is loaded')
    ap.add_argument('--accept-skip-rate', action='store_true',
                    help=f'cache {" / ".join(GUARDED_SKIPS)} skips even above '
                         f'{SKIP_ALARM_RATE * 100:.0f}%% of a pass; only after checking by hand that '
                         f'the store, its mount and the server are right')
    args = ap.parse_args(argv)

    from detectors import registry
    types = args.types or [registry.CURB_RAMP]
    if args.batch_size < 1:
        ap.error('--batch-size must be >= 1')
    if args.sample_unlabeled < 0 or (args.limit is not None and args.limit < 0):
        ap.error('--sample-unlabeled and --limit must be >= 0')
    if registry.CURB_RAMP_DINOV3 in types:
        ap.error('CurbRampDINOv3 is for new towns, run by main.py; this script rebuilds or extends '
                 'what a server already received (docs/dinov3-curb-ramp.md)')
    type_kwargs = {}
    if registry.CROSSWALK in types:
        if not args.crosswalk_checkpoint:
            ap.error('--types includes Crosswalk: pass --crosswalk-checkpoint PATH (or set '
                     'CROSSWALK_CHECKPOINT)')
        if not Path(args.crosswalk_checkpoint).is_file():
            ap.error(f'--crosswalk-checkpoint {args.crosswalk_checkpoint}: no such file')
        type_kwargs[registry.CROSSWALK] = {'checkpoint': args.crosswalk_checkpoint}

    if args.records is not None:
        for flag, value in (('--server', args.server), ('--ids', args.ids),
                            ('--labels', args.labels), ('--labels-user', args.labels_user),
                            ('--sample-unlabeled', args.sample_unlabeled),
                            ('--seed', args.seed is not None),
                            ('--metadata-only', args.metadata_only)):
            if value:
                ap.error(f'{flag} does not apply with --records (its file supplies the ids and '
                         f'the pano blocks)')
        records_main(args, types, type_kwargs)
        return

    if not args.server:
        ap.error('give --server (or --records)')
    if types != [registry.CURB_RAMP]:
        ap.error(f'--types {",".join(types)}: a server-metadata store run detects CurbRamp only '
                 f'(it writes GSV pano blocks); another type needs --records')
    if not args.ids and not args.labels:
        ap.error('give --ids and/or --labels')
    if args.labels_user and not args.labels:
        ap.error('--labels-user needs --labels')
    input_ids = []
    if args.ids:
        input_ids += read_id_file(args.ids)
    if args.labels:
        input_ids += label_pano_ids(args.labels, args.labels_user)
    input_ids = list(dict.fromkeys(input_ids))
    if not input_ids:
        raise SystemExit('the id list is empty')

    layout = store_layout(args.store, input_ids)
    server = normalize_server(args.server)
    ids, selection = select_ids(args.run_dir, args.store, layout, input_ids,
                                args.sample_unlabeled, 0 if args.seed is None else args.seed,
                                server)
    print(f'-> store {args.store} ({layout}); {selection["n_ids"]} pano ids '
          f'({selection["n_sampled_unlabeled"]} sampled unlabeled, seed {selection["seed"]})')
    if args.metadata_only:
        prefetch_metadata(args.run_dir, ids, args.store, layout, server, args.accept_skip_rate)
        return
    run(args.run_dir, ids, args.store, layout, server, selection, args.workers, args.limit,
        args.accept_skip_rate, batch_size=args.batch_size)


def records_main(args, types, type_kwargs):
    """main_cli's records mode: bind the records file, copy its run's area.geojson, run."""
    import shutil
    ids, blocks = read_records(args.records)
    source, area_path = records_source(args.records)
    records = {'path': str(Path(args.records).resolve()), 'sha256': file_sha256(args.records)}
    received = records_received(args.records, records['sha256'])
    layout = store_layout(args.store, ids)
    run_ids, selection = select_ids(args.run_dir, args.store, layout, ids, 0, 0, None,
                                    records=records)
    area_copy = args.run_dir / 'area.geojson'
    if not area_copy.exists():
        shutil.copyfile(area_path, area_copy)
    elif area_copy.read_bytes() != area_path.read_bytes():
        raise SystemExit(f'{area_copy} differs from {area_path}, the records run\'s area.')
    print(f'-> store {args.store} ({layout}); {selection["n_ids"]} pano ids from {args.records} '
          f'({source["imagery_source"]}); types {",".join(types)}; received by '
          f'{", ".join(received)}')
    run(args.run_dir, run_ids, args.store, layout, None, selection, args.workers, args.limit,
        args.accept_skip_rate, batch_size=args.batch_size, types=types, type_kwargs=type_kwargs,
        blocks=blocks, source=source, received=received)


def main_types_arg(value):
    """argparse `type=` for --types (main.parse_types_arg, imported lazily)."""
    import main
    return main.parse_types_arg(value)


if __name__ == '__main__':
    main_cli()
