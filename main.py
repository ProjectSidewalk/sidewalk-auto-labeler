import argparse
import math
import hashlib
import json
import socket
import sys
import time
import traceback
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path

# Concurrency is plain OS threads (not gevent): streetlevel's sync imagery API runs its
# own asyncio event loop internally (asyncio.run + aiohttp), which needs one thread per
# concurrent call. Under gevent's monkey-patching all workers share one OS thread, so
# those event loops collide and every pano download stalls for minutes.

# streetlevel makes HTTP requests with no timeout; without this, one black-holed
# connection (e.g. Google throttling) hangs its worker thread forever.
socket.setdefaulttimeout(30)

# Progress/report messages use emoji; on Windows the console may be cp1252, where printing
# them raises UnicodeEncodeError and would abort the run.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(errors='replace')

import geojson
from dotenv import load_dotenv
from shapely.errors import GEOSException
from shapely.geometry import MultiPolygon, box, mapping, shape
from shapely.ops import unary_union
from shapely.prepared import prep
from tqdm import tqdm

import depth as depthlib
import position_check
from detectors import (BORDER_EXCLUDE, BORDERS, DECODE_ARGMAX, DECODES, DEFAULT_BORDER,
                       DEFAULT_DECODE, DEFAULT_PRECISION, DETECTION_STORAGE_FLOOR,
                       MAX_PEAKS_PER_PANO, PRECISION_FP32, PRECISION_KEY, PRECISIONS,
                       RECORD_BORDER_KEY, RECORD_DECODE_KEY, ModelProvenanceError,
                       PrecisionError)
from detectors.batching import BATCH_SIZE_HELP, report_detector
from detectors import registry
from sources import get_source, SOURCE_NAMES

# Local secrets (e.g. MAPILLARY_ACCESS_TOKEN) from ./.env; real env vars win.
load_dotenv()
# CurbRampDetector is imported lazily in main(): pulling in torch/transformers takes
# many seconds and --scan-only doesn't need them.

# --- Configuration ---
COVERAGE_API_CONCURRENCY = 100
PROCESSING_CONCURRENCY = 50

# Model provenance (model_id, model_training_date, api_version, model_repo, model_revision)
# is not declared here: CurbRampDetector resolves it from the snapshot it loaded (issue #39)
# and main() passes its `provenance` dict down to every writer. See detectors/__init__.py.

# The loaded detectors, {label_type: detector} (issue #168; detectors/registry.py). main()
# fills it from --types. `curb_ramp_detector` is kept as the CurbRamp entry because
# scripts/reinfer.py and scripts/detect_from_store.py set it directly; _process runs both.
detectors = {}
curb_ramp_detector = None

# The manifest / models[T] key holding the confidence detections are stored down to.
STORAGE_FLOOR_KEY = 'detection_storage_floor'


def _loaded_detectors():
    """{label_type: detector} for _process: main.detectors, with main.curb_ramp_detector as
    the CurbRamp entry when a script set it directly."""
    out = dict(detectors)
    if curb_ramp_detector is not None:
        out[registry.CURB_RAMP] = curb_ramp_detector
    return out


def provenance_map(provenance):
    """{label_type: provenance} from either a type map or one detector's provenance dict
    (every pre-#168 caller passes CurbRampDetector.provenance, which this reads as CurbRamp's).

        >>> provenance_map({'model_revision': 'abc'})
        {'CurbRamp': {'model_revision': 'abc'}}
    """
    if 'model_revision' in provenance or 'model_id' in provenance:
        return {registry.CURB_RAMP: provenance}
    for t in provenance:  # a misspelled type ('Curbramp') must not pass as a new type set
        registry.spec_for(t)
    return dict(provenance)


def primary_type(label_types):
    """The type whose provenance a record's and a manifest's top-level model_* keys carry:
    CurbRamp when it ran, else the first type (#168). Legacy readers see this one."""
    return registry.CURB_RAMP if registry.CURB_RAMP in label_types else sorted(label_types)[0]


def latlon_to_tile(lat_deg, lon_deg, zoom):
    """Converts latitude and longitude to Slippy Map tile coordinates."""
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile

# The area must be a polygonal region: the scan tests each pano's point for containment.
AREA_GEOMETRY_TYPES = ('Polygon', 'MultiPolygon')


def extract_geometry(geojson_data):
    """(geometry, input_type): the bare area geometry inside any GeoJSON wrapper.

    Tools like geojson.io export a `Feature` or `FeatureCollection`, while `shape()` and
    the run-dir area hash both want the geometry itself (issue #7). So:

    - a bare `Polygon`/`MultiPolygon` passes through untouched, which keeps its hash
      byte-identical to every existing run's `area_hash` (no run directory forks);
    - a `Feature` yields its `geometry`, and a `FeatureCollection` of exactly one
      feature yields that feature's geometry, so wrapping or unwrapping the same
      polygon hashes to the same run;
    - a `FeatureCollection` of several features yields their `unary_union` as a
      `MultiPolygon`, announced on stdout so nobody is surprised by the dissolve. Its
      coordinates are rounded to geojson's 6 decimals, so the stored area.geojson
      re-hashes to the same `area_hash` on resume. Features that cannot be dissolved
      (e.g. a self-intersecting ring) raise ValueError rather than a GEOS error.

    Anything else (a `GeometryCollection`, a non-polygonal geometry, an empty or
    geometry-less feature) raises ValueError naming what was found. `input_type` is the
    top-level GeoJSON type, recorded in the manifest so a run started from a wrapped
    file is explainable later.

    Example:
        >>> extract_geometry({"type": "Feature", "properties": {},
        ...                   "geometry": {"type": "Polygon", "coordinates": [...]}})
        ({"type": "Polygon", "coordinates": [...]}, "Feature")
    """
    input_type = geojson_data.get('type') if isinstance(geojson_data, dict) else None
    if input_type == 'Feature':
        geometry = _polygonal(geojson_data.get('geometry'), 'Feature')
    elif input_type == 'FeatureCollection':
        features = geojson_data.get('features') or []
        if not features:
            raise ValueError("GeoJSON FeatureCollection has no features; nothing to scan.")
        geometries = [_polygonal(f.get('geometry') if isinstance(f, dict) else None,
                                 f'FeatureCollection feature {i}')
                      for i, f in enumerate(features)]
        if len(geometries) == 1:
            geometry = geometries[0]
        else:
            try:
                union = unary_union([shape(g) for g in geometries])
            except (GEOSException, ValueError, TypeError) as e:
                # An invalid part (e.g. a self-intersecting ring) makes GEOS throw a
                # TopologyException; run_labeler turns ValueError into a clean exit.
                raise ValueError(
                    f"FeatureCollection features could not be dissolved into one area "
                    f"({e}). Check that each polygon is valid (no self-intersecting "
                    f"rings), e.g. with shapely's make_valid.") from e
            if union.geom_type == 'Polygon':
                union = MultiPolygon([union])
            # Round-trip through geojson.loads so the geometry is exactly what
            # geojson.load yields when area.geojson is read back: plain lists, and
            # coordinates rounded to geojson's 6 decimals. unary_union computes new
            # vertices at full float precision, so hashing its raw output would give a
            # hash that the stored area.geojson can never reproduce (a resume from
            # runs/<name>/area.geojson would be refused as a different area).
            geometry = geojson.loads(json.dumps(mapping(union)))
            print(f"-> GeoJSON FeatureCollection has {len(geometries)} features; "
                  f"dissolved into one MultiPolygon of {len(union.geoms)} part(s).")
    else:
        geometry = _polygonal(geojson_data, 'GeoJSON root')
    return geometry, input_type


def _polygonal(geometry, where):
    """`geometry` if it is a Polygon/MultiPolygon, else ValueError naming what it is."""
    found = geometry.get('type') if isinstance(geometry, dict) else None
    if found not in AREA_GEOMETRY_TYPES:
        raise ValueError(
            f"{where} is {found or 'empty'}, not a Polygon or MultiPolygon. The area must be a "
            f"polygonal geometry, optionally wrapped in a Feature or FeatureCollection.")
    return geometry


def get_geojson_hash(geometry):
    """Creates a stable SHA256 hash of the area geometry.

    Takes the geometry `extract_geometry` returns, never the raw file, so a Feature
    wrapper and the bare geometry it holds bind to the same run directory."""
    canonical_json = json.dumps(geometry, sort_keys=True, separators=(',', ':'))
    sha_hash = hashlib.sha256(canonical_json.encode('utf-8')).hexdigest()
    return sha_hash

def tile_lonlat_bounds(tile_x, tile_y, zoom):
    """(west, south, east, north) in degrees of one Slippy Map tile — the inverse of
    latlon_to_tile, so a point maps to the tile whose bounds contain it."""
    n = 2.0 ** zoom
    west = tile_x / n * 360.0 - 180.0
    east = (tile_x + 1) / n * 360.0 - 180.0
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * tile_y / n))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (tile_y + 1) / n))))
    return west, south, east, north


# A coverage tile does NOT return only the panos inside its own bounds. A live GSV
# probe (2026-09-24, 7x7 z17 tiles each around Paterson and Bend) found ~10% of pano hits
# lying outside the tile that returned them (median 4 m past the edge, p95 ~10 m, max
# 28.0 m) and 49 panos returned ONLY by a neighbouring tile (0.1-12 m past its edge).
# So a pano just inside the area can be reachable only through a tile that lies wholly
# outside it, and an exact tile/area intersection test would silently drop it. Every
# tile within this distance of the area is kept instead: 50 m is ~1.8x the largest
# out-of-tile hit observed and ~4x the largest neighbour-only one. It is applied to every
# source (on z14/z15 vector tiles, 1-2.4 km across, it costs almost nothing).
TILE_EDGE_BUFFER_M = 50.0
# Identifies the tile-set rule in the scan cache: a cache written under another rule or
# buffer covered a different set of tiles, so it must not stand in for this one.
TILE_PREFILTER = f'tile-within-{TILE_EDGE_BUFFER_M:g}m-of-area'

# Metres per degree of latitude is 110,574 at the equator and grows toward the poles, so
# dividing by the minimum over-pads (never under-pads) the north/south direction.
_MIN_M_PER_DEG_LAT = 110_574.0
_M_PER_DEG_LON_EQUATOR = 111_320.0


def tiles_intersecting(area_shape, zoom, buffer_m=TILE_EDGE_BUFFER_M):
    """(tiles, bbox_tile_count): the coverage tiles to scan for `area_shape`.

    Keeps every tile whose lon/lat box comes within `buffer_m` metres of the area (issue
    #4), out of the tiles of the area's bounding box grown by the same distance.
    `buffer_m` exists because a coverage tile can return panos lying up to ~28 m outside
    its own bounds, and some panos only through a neighbouring tile (see
    TILE_EDGE_BUFFER_M): a tile that merely touches the area is not enough. The same holds
    at the bounding box's edge, which is why the bbox is grown too; the plain bbox
    enumeration this replaced could already miss those neighbour-only panos there.

    The buffer is applied in degrees, per axis, sized so it is at least `buffer_m` metres
    everywhere in the area (the longitude pad is taken at the area's most poleward
    latitude). The per-pano in-polygon test in each source's fetch_panos_for_tile is
    unchanged. On a convex area it drops little; on a concave or multi-part one (PS region
    unions, an OSM relation) it drops the empty corners.

    Example:
        >>> tiles, bbox_count = tiles_intersecting(area_shape, 17)
        >>> print(f"{len(tiles)} of {bbox_count} bbox tiles are within 50 m of the area")
    """
    min_lon, min_lat, max_lon, max_lat = area_shape.bounds
    pad_lat = buffer_m / _MIN_M_PER_DEG_LAT
    poleward = min(max(abs(min_lat), abs(max_lat)) + pad_lat, 85.0)
    pad_lon = buffer_m / (_M_PER_DEG_LON_EQUATOR * math.cos(math.radians(poleward)))
    top_left_x, top_left_y = latlon_to_tile(max_lat + pad_lat, min_lon - pad_lon, zoom)
    bottom_right_x, bottom_right_y = latlon_to_tile(min_lat - pad_lat, max_lon + pad_lon, zoom)
    bbox_tiles = [(x, y) for x in range(top_left_x, bottom_right_x + 1)
                  for y in range(top_left_y, bottom_right_y + 1)]
    # A separate prepared object (rather than shapely.prepare in place) leaves area_shape
    # itself untouched for the scan's worker threads.
    prepared = prep(area_shape)
    tiles = []
    for x, y in bbox_tiles:
        west, south, east, north = tile_lonlat_bounds(x, y, zoom)
        if prepared.intersects(box(west - pad_lon, south - pad_lat,
                                   east + pad_lon, north + pad_lat)):
            tiles.append((x, y))
    return tiles, len(bbox_tiles)


# --- Scan cache (issue #4) --------------------------------------------------------------
# runs/<name>/scan.json holds the last coverage scan's pano list (before thinning, so
# --thin-spacing still applies on reuse). Reusing it is opt-in (--reuse-scan) because
# coverage churns: paterson measured ~0.3% new panos per 4 h, and gap fill (#32) exists
# because a scan goes stale. A resume that silently reused a week-old scan would miss
# the new panos without saying so; a fresh scan is the default, and the cache only
# spares the tile pass when the operator asks.
SCAN_CACHE_FILE = 'scan.json'
# v2 added `prefilter` and `source_instance` to the key (a v1 cache is refused).
SCAN_CACHE_VERSION = 2


def source_instance(source):
    """The endpoint a source enumerates, when it is configurable, else None.

    Only Panoramax's is (PANORAMAX_API_URL: the federation or one instance), and two roots
    see different coverage over the same area, so it is part of the scan cache key."""
    api_url = getattr(source, 'api_url', None)
    return api_url() if callable(api_url) else None


def write_scan_cache(path, area_hash, source_name, zoom, tile_count, failed_tiles, panos,
                     scanned_at, prefilter=TILE_PREFILTER, instance=None):
    """Writes the scan cache atomically. `panos` is {pano_id: tuple}, the scan's own
    per-source values (GSV: lat, lon; Mapillary/Panoramax add the thinning keys).
    `prefilter` names the tile-set rule and `instance` the source's endpoint (see
    source_instance); both are checked on load."""
    cache = {
        'version': SCAN_CACHE_VERSION,
        'area_hash': area_hash,
        'source': source_name,
        'source_instance': instance,
        'zoom': zoom,
        'prefilter': prefilter,
        'scanned_at': scanned_at,
        'tile_count': tile_count,
        'failed_tiles': failed_tiles,
        'pano_count': len(panos),
        'panos': [[pano_id, *values] for pano_id, values in panos.items()],
    }
    tmp = Path(path).with_suffix('.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(cache, f, separators=(',', ':'))
    os.replace(tmp, path)


def load_scan_cache(path, area_hash, source_name, zoom, prefilter=TILE_PREFILTER,
                    instance=None):
    """(panos, cache, None) when the cache at `path` may stand in for a fresh scan, else
    (None, None, reason). Refused when it is missing or unreadable, from another cache
    version, another geometry (area_hash), another imagery source, source endpoint
    (Panoramax's API root), tile zoom or tile prefilter rule, or when any tile failed
    during that scan — reusing an incomplete scan would make its holes
    permanent, since a fresh scan is what picks failed tiles back up."""
    try:
        with open(path) as f:
            cache = json.load(f)
    except FileNotFoundError:
        return None, None, 'no scan cache yet'
    except (OSError, ValueError) as e:
        return None, None, f'scan cache unreadable ({e})'
    checks = [('version', SCAN_CACHE_VERSION, 'cache format'),
              ('area_hash', area_hash, 'area geometry'),
              ('source', source_name, 'imagery source'),
              ('source_instance', instance, 'source endpoint (API root)'),
              ('zoom', zoom, 'tile zoom'),
              ('prefilter', prefilter, 'tile prefilter (rule or buffer)')]
    for key, expected, what in checks:
        if cache.get(key) != expected:
            return None, None, f'scan cache is for a different {what}'
    if cache.get('failed_tiles') != 0:
        return None, None, (f"scan cache had {cache.get('failed_tiles')} failed tiles "
                            f"(a fresh scan picks them up)")
    panos = {row[0]: tuple(row[1:]) for row in cache.get('panos', [])}
    return panos, cache, None


def scan_age_hours(scanned_at):
    """Hours since an ISO-8601 UTC timestamp, to one decimal."""
    then = datetime.fromisoformat(scanned_at)
    return round((datetime.now(timezone.utc) - then).total_seconds() / 3600, 1)


def load_processed_ids(cache_file_path):
    """Loads a set of already processed panorama IDs from the cache file."""
    if not os.path.exists(cache_file_path):
        return set()
    with open(cache_file_path, 'r') as f:
        return {line.strip() for line in f}

def recorded_pano_ids(results_path, repair=False):
    """The panorama ids of every readable line of results.jsonl (none if there is no file).

    With `repair`, a last line that a kill left without its newline is ended if it is whole
    and cut off if not, so that the next record starts a line of its own."""
    ids, torn_at, end = set(), None, 0
    if not os.path.exists(results_path):
        return ids
    with open(results_path, 'rb') as f:
        for raw in f:
            torn_at = None if raw.endswith(b'\n') else end
            end += len(raw)
            try:
                record = json.loads(raw)
                torn_at = None if torn_at is None else end    # whole: only the newline is missing
                ids.add(record['pano']['panorama_id'])
            except (ValueError, KeyError, TypeError):
                continue   # its pano is processed again
    if repair and torn_at is not None:
        print(f"-> The last line of {os.path.basename(results_path)} has no newline (a run was "
              f"killed): " + ("ended it." if torn_at == end else
                              f"cut its {end - torn_at} bytes; that pano is processed again."))
        with open(results_path, 'r+b') as f:
            f.truncate(torn_at)
            if torn_at == end:
                f.seek(end)
                f.write(b'\n')
    return ids

def resume_ids(cache_path, results_path, repair=True):
    """The panos a resumed run must not process again: the cache's, and those already in the
    results file, which the cache can miss (it is gitignored, and written after the record).
    `repair` as in recorded_pano_ids: True for a caller about to append to that file."""
    cached = load_processed_ids(cache_path)
    uncached = recorded_pano_ids(results_path, repair) - cached
    if uncached:
        print(f"-> {len(uncached)} pano(s) are in {os.path.basename(results_path)} but not in the "
              f"cache; they are not processed again.")
    return cached | uncached

def _process(pano_id, fetch):
    """
    Fetches one pano (via the given thunk), runs detection, and returns a result
    dict. Designed to be run concurrently in a thread pool.
    """
    try:
        fetched = fetch()
        if fetched['status'] != 'success':
            return {'status': fetched['status'], 'pano_id': pano_id, 'reason': fetched.get('reason', 'Unknown')}

        dets = _loaded_detectors()
        markers = None
        if registry.is_legacy_type_set(dets):
            # The detector returns the list of center points and confidence: [[x, y, confidence], ...] or an empty list [].
            primary = dets[registry.CURB_RAMP]
            detections = primary.detect(fetched['image'])
        else:
            # Several detectors (#168): run each on the same image and tag every detection
            # with its type, as (x, y, confidence, label_type); build_output_line writes it.
            detections = [(x, y, c, t) for t in sorted(dets)
                          for x, y, c in dets[t].detect(fetched['image'])]
            primary = dets[primary_type(dets)]
            markers = {t: {RECORD_DECODE_KEY: getattr(d, 'decode', DEFAULT_DECODE),
                           RECORD_BORDER_KEY: getattr(d, 'border', DEFAULT_BORDER),
                           STORAGE_FLOOR_KEY: getattr(d, 'storage_floor',
                                                      registry.spec_for(t).storage_floor)}
                       for t, d in dets.items()}

        result = {
            'status': 'success',
            'pano_id': pano_id,
            'pano': fetched['pano'],
            'detections': detections,
            # where the detector placed the peaks (#111); build_output_line marks non-argmax
            'decode': getattr(primary, 'decode', DEFAULT_DECODE),
            # whether it kept the seam-band peaks (#130); build_output_line marks `keep`
            'border': getattr(primary, 'border', DEFAULT_BORDER),
            # the precision every detector of the run ran at; build_output_line marks fp16
            'precision': getattr(primary, 'precision', DEFAULT_PRECISION),
        }
        if markers is not None:
            result['label_types'] = sorted(dets)
            result['type_markers'] = markers
        return result
    except Exception as e:
        return {'status': 'failure', 'pano_id': pano_id, 'reason': str(e)}

def process_pano(source, pano_id, lat, lon):
    return _process(pano_id, lambda: source.fetch_pano(pano_id, lat, lon))

def process_gap_pano(source, pano_id, area_shape):
    return _process(pano_id, lambda: source.fetch_pano_by_id(pano_id, area_shape))

def handle_result(result, f_cache, f_jsonl, provenance):
    """
    Writes one process result to the run's JSONL/cache files (both flushed
    line-by-line so the run stays resumable) and returns its outcome:
    'success', 'skipped', or 'failed'. `provenance` is the detector's resolved
    model block (see build_output_line).
    """
    if result['status'] == 'success':
        # ALWAYS write a line to the JSONL file for a successful process.
        # The 'detections' key will be an empty list [] if none were found.
        # Guarded so a single malformed pano cannot abort the whole run.
        try:
            json_line = json.dumps(build_output_line(result, provenance))
        except Exception as e:
            print(f"  ❌ Failed to build output for {result['pano_id']}. Reason: {e}. Will retry on next run.")
            return 'failed'
        f_jsonl.write(json_line + '\n')
        f_jsonl.flush()

        # Mark successfully processed pano in the cache.
        f_cache.write(f"{result['pano_id']}\n")
        f_cache.flush()
        return 'success'
    if result['status'] == 'skipped':
        # Deterministic skips (indoor pano, non-360 image, incomplete metadata,
        # gap-fill target outside the area): cache so they aren't refetched every run.
        # Logged, so a skip that should have been a retryable failure is diagnosable (#127).
        tqdm.write(f"  -> Skipped {result['pano_id']} (cached, never retried): "
                   f"{result.get('reason', 'Unknown')}")
        f_cache.write(f"{result['pano_id']}\n")
        f_cache.flush()
        return 'skipped'
    print(f"  ❌ Failed to process {result['pano_id']}. Reason: {result.get('reason', 'Unknown')}. Will retry on next run.")
    return 'failed'

def build_output_line(result, provenance):
    """
    Builds one JSONL record for a successfully processed panorama: the detections
    plus model provenance around the source-built 'pano' block.

    `provenance` is CurbRampDetector.provenance — resolved from the loaded snapshot,
    never a literal (issue #39) — or a {label_type: provenance} map of every detector that
    ran (#168; see provenance_map). A run whose types are exactly {CurbRamp} writes the
    pre-#168 line below with no new key, whichever form it is handed; any other set is
    written by _multitype_line. model_id / model_training_date / api_version are the
    three keys Project Sidewalk stores per label; model_repo and model_revision (the
    full 40-hex SHA) ride along for everything else and are ignored by the server.

    A record whose peaks were placed by a decode other than argmax (#111; ``result['decode']``)
    carries ``detection_decode``. Argmax records do not, so they are byte-identical to every
    line written before the key existed (detectors.record_decode reads absent as argmax).
    Likewise a record found under the `keep` border rule (#130; ``result['border']``) carries
    ``detection_border``, and an `exclude` record does not. A half-precision record, of any
    type set, carries ``detection_precision``; a 32-bit one does not.
    """
    pmap = provenance_map(provenance)
    line = (_curb_ramp_line if registry.is_legacy_type_set(pmap) else _multitype_line)(result, pmap)
    precision = result.get('precision', PRECISION_FP32)
    if precision != PRECISION_FP32:
        line[PRECISION_KEY] = precision
    return line

def _curb_ramp_line(result, pmap):
    """The pre-#168 record of a CurbRamp-only run (build_output_line)."""
    provenance = pmap[registry.CURB_RAMP]
    # A result from a multi-type _process must never be written as a CurbRamp-only line: that
    # would label another type's detections CurbRamp without a trace.
    if list(result.get('label_types', [registry.CURB_RAMP])) != [registry.CURB_RAMP] \
            or any(len(d) != 3 for d in result['detections']):
        raise ValueError(f"a CurbRamp-only line got a multi-type result "
                         f"({result.get('label_types')}, tagged detections)")
    line = {
        "detections": [
            {
                "x_normalized": x_normalized,
                "y_normalized": y_normalized,
                "confidence": confidence
            } for x_normalized, y_normalized, confidence in result['detections']
        ],
        "label_type": "CurbRamp",
        "model_id": provenance['model_id'],
        "model_training_date": provenance['model_training_date'],
        "api_version": provenance['api_version'],
        "model_repo": provenance['model_repo'],
        "model_revision": provenance['model_revision'],
        "pano": result['pano'],
    }
    decode = result.get('decode', DECODE_ARGMAX)
    if decode != DECODE_ARGMAX:
        line[RECORD_DECODE_KEY] = decode
    border = result.get('border', BORDER_EXCLUDE)
    if border != BORDER_EXCLUDE:
        line[RECORD_BORDER_KEY] = border
    return line

def _multitype_line(result, pmap):
    """The #168 record for a run of any type set other than {CurbRamp}.

    Every detection carries `label_type`; `label_types` (sorted) lists the detectors that
    RAN, so an empty line still says what it was checked for; line-level `label_type` is the
    type iff one ran (never derived from the detections); `models` holds each type's
    provenance, and the line-level model_* keys repeat primary_type's so a legacy reader sees
    one coherent model. The line-level detection_decode / detection_border markers describe
    the CurbRamp detector, under the same absent-means-default rule as a legacy line; every
    other type's decode, border and storage floor always ride inside its models[T] entry
    (Crosswalk: argmax, keep, 0.05), so a Crosswalk-only line says how it was found.
    """
    types = sorted(pmap)
    if sorted(result.get('label_types', types)) != types:
        raise ValueError(f"result ran {result.get('label_types')} but provenance covers {types}")
    detections = []
    for d in result['detections']:
        if len(d) != 4 or d[3] not in pmap:
            raise ValueError(f'detection {d!r} is not tagged with one of {types}')
        detections.append({"x_normalized": d[0], "y_normalized": d[1], "confidence": d[2],
                           "label_type": d[3]})
    markers = result.get('type_markers', {})
    models = {}
    for t in types:
        block = {k: pmap[t][k] for k in registry.PROVENANCE_KEYS}
        if t != registry.CURB_RAMP:
            block[RECORD_DECODE_KEY] = markers.get(t, {}).get(RECORD_DECODE_KEY, DEFAULT_DECODE)
            block[RECORD_BORDER_KEY] = markers.get(t, {}).get(RECORD_BORDER_KEY, DEFAULT_BORDER)
            block[STORAGE_FLOOR_KEY] = markers.get(t, {}).get(
                STORAGE_FLOOR_KEY, registry.spec_for(t).storage_floor)
        models[t] = block
    primary = pmap[primary_type(types)]
    line = {
        "detections": detections,
        "label_type": types[0] if len(types) == 1 else None,
        "label_types": types,
        "models": models,
        **{k: primary[k] for k in registry.PROVENANCE_KEYS},
        "pano": result['pano'],
    }
    if registry.CURB_RAMP in types:
        if result.get('decode', DECODE_ARGMAX) != DECODE_ARGMAX:
            line[RECORD_DECODE_KEY] = result['decode']
        if result.get('border', BORDER_EXCLUDE) != BORDER_EXCLUDE:
            line[RECORD_BORDER_KEY] = result['border']
    return line

def save_manifest(manifest_path, manifest):
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

LEGACY_PROVENANCE_KEYS = ('model_id', 'model_training_date', 'api_version')

def _manifest_model_blocks(provenance):
    """A new manifest's model keys (#168): primary_type's block at top level, `label_types`,
    and -- only for a run whose types are not {CurbRamp} -- a `models` map of every type's,
    where each non-CurbRamp entry also carries its fixed frame (registry.type_frame: decode,
    border, storage floor), bound on resume by bind_models."""
    pmap = provenance_map(provenance)
    out = dict(manifest_model_block(pmap[primary_type(pmap)]))
    out['label_types'] = sorted(pmap)
    if not registry.is_legacy_type_set(pmap):
        out['models'] = {t: {**manifest_model_block(p),
                             **({} if t == registry.CURB_RAMP else registry.type_frame(t))}
                         for t, p in sorted(pmap.items())}
    return out


def curb_ramp_ran(provenance):
    """Whether the run whose provenance this is ran the CurbRamp detector. The manifest's
    top-level detection_storage_floor / detection_decode / detection_border describe CurbRamp,
    so a run without it writes them as null ("does not apply"), never absent, which reads as a
    pre-key legacy run (floor 0.55, argmax, exclude). None (--scan-only) counts as True: no
    detector runs, and the manifest keeps the keys it always had."""
    return provenance is None or registry.CURB_RAMP in provenance_map(provenance)

def manifest_model_block(provenance):
    """The model block a manifest records (top level and per run entry): the detector's
    provenance, plus `unknown_revision_allowed: true` when it ran under
    --allow-unknown-model-revision — the only way a null training date can arise, and an
    override the manifest must show rather than leave to be inferred."""
    block = dict(provenance)
    if provenance.get('model_training_date') is None:
        block['unknown_revision_allowed'] = True
    return block

def bind_model(manifest, provenance, run_name):
    """
    Binds a run directory to one model revision, the way it is bound to one geometry:
    appending a different checkpoint's detections to one results.jsonl would mix two
    models' confidence semantics in a file whose records nobody could then tell apart
    downstream. Exits on a revision mismatch; returns True when the manifest changed
    (first binding) so the caller saves it.

    Manifests predating issue #39 have model_id/model_training_date but no
    model_revision. Those runs resume with a one-time note — every legacy record came
    from the paper weights — unless the recorded training date differs from the loaded
    model's, which would mean different weights. The legacy values are kept under
    `legacy_model_provenance`, since they describe the records already written.

    A run made under --allow-unknown-model-revision (`unknown_revision_allowed` in the
    manifest) is also refused once its SHA has gained a KNOWN_REVISIONS row: its existing
    records have a null training date that no resume can repair.
    """
    bound = manifest.get('model_revision')
    if bound is not None:
        if bound != provenance['model_revision']:
            sys.exit(
                f"❌ Run '{run_name}' was produced by {manifest.get('model_repo', '?')} revision "
                f"{bound[:12]}…, but the loaded model is revision "
                f"{provenance['model_revision'][:12]}….\n"
                f"   Appending would mix two models' detections in one results.jsonl.\n"
                f"   Use a new --name for this model (or load the revision the run was made with)."
            )
        if manifest.get('unknown_revision_allowed') and provenance['model_training_date'] is not None:
            # Same SHA, but it has since been added to KNOWN_REVISIONS. Resuming would append
            # dated lines after the null-date ones already written, and the manifest would
            # keep claiming the override; send_to_ps.py refuses the file either way, because
            # those earlier lines cannot be submitted. The only clean state is a fresh run.
            sys.exit(
                f"❌ Run '{run_name}' was made under --allow-unknown-model-revision: its "
                f"records from revision {bound[:12]}… carry no training date. That revision "
                f"is now in detectors.KNOWN_REVISIONS (trained "
                f"{provenance['model_training_date']}), so resuming would mix null-date and "
                f"dated records in one results.jsonl, and the null-date ones can never be "
                f"submitted.\n"
                f"   Start a fresh --name to re-run this area with the dated revision."
            )
        return False
    legacy = {k: manifest[k] for k in LEGACY_PROVENANCE_KEYS if k in manifest}
    if legacy:
        if legacy.get('model_training_date') != provenance['model_training_date']:
            sys.exit(
                f"❌ Run '{run_name}' predates model revisions (issue #39) and records training "
                f"date {legacy.get('model_training_date')!r}; the loaded model "
                f"({provenance['model_id']}) has {provenance['model_training_date']!r}.\n"
                f"   Those are different weights. Use a new --name for this model."
            )
        print(f"ℹ️  Run '{run_name}' predates model revisions (issue #39): its existing records say "
              f"model_id {legacy.get('model_id')!r} with no model_revision. Same training date, so "
              f"binding the run to {provenance['model_id']} from here on (recorded once in the "
              f"manifest; the old values are kept under legacy_model_provenance).")
        manifest['legacy_model_provenance'] = legacy
    manifest.update(manifest_model_block(provenance))
    return True

def bind_label_types(manifest, label_types, run_dir, types_flag=True):
    """
    Binds a run directory to one set of label types (issue #168), the way bind_decode binds
    the decode: a resume under another set would append panos checked for different things
    to one results.jsonl, and a pano's record_types is the only record of what it was
    checked for. Exits on a mismatch; returns True when the manifest changed.

    A manifest without `label_types` predates #168 or was made by --scan-only. If the run
    already holds records, they are CurbRamp records (the only type before #168), so it is
    bound to ['CurbRamp'] without rewriting the manifest. A run with no records yet is bound
    to this run's set.
    """
    label_types = sorted(label_types)
    bound = manifest.get('label_types')
    if bound is None:
        results = run_dir / 'results.jsonl'
        if results.exists() and results.stat().st_size > 0:
            bound = [registry.CURB_RAMP]
        else:
            manifest['label_types'] = label_types
            return True
    if sorted(bound) != label_types:
        sys.exit(
            f"❌ Run '{run_dir.name}' detects label types {', '.join(sorted(bound))}, not "
            f"{', '.join(label_types)}.\n"
            f"   Appending would mix panos checked for different types in one results.jsonl "
            f"(issue #168).\n"
            f"   Use a new --name for this type set (never a resume)"
            + (f", or pass --types {','.join(sorted(bound))}." if types_flag else ".")
        )
    return False

def bind_models(manifest, pmap, run_name):
    """
    Binds every type's model (issue #168) in the manifest's `models` map, beside the
    top-level model block bind_model keeps for primary_type, by running bind_model on each
    `models[T]` entry. Written only for a run whose type set is not {CurbRamp}, so a
    CurbRamp-only manifest is unchanged. Exits on any type's refusal; returns True when the
    manifest changed.
    """
    if registry.is_legacy_type_set(pmap):
        return False
    models = manifest.setdefault('models', {})
    changed = False
    for t, prov in sorted(pmap.items()):
        # bind_model on the type's own sub-block: the same revision, training-date and
        # unknown-revision refusals the top-level binding makes (#168 review).
        sub = models.setdefault(t, {})
        changed = bind_model(sub, prov, f'{run_name}/{t}') or changed  # refusals read "Run 'city/T'"
        if t != registry.CURB_RAMP:
            changed = bind_type_frame(sub, t, f'{run_name}/{t}') or changed
    return changed

def bind_type_frame(sub, label_type, run_name):
    """
    Binds a non-CurbRamp type's frame (registry.type_frame: decode, border and storage floor,
    fixed by its spec) in its manifest `models[T]` entry, the way bind_decode / bind_border /
    the storage-floor check bind CurbRamp's top-level keys. Exits when the entry records
    another value (the spec changed under a run with records); a key missing from the entry
    is written (an entry from before the frame was recorded: no real one exists, since no
    second detector ran before it). Returns True when the entry changed.
    """
    changed = False
    for key, value in registry.type_frame(label_type).items():
        if key not in sub:
            sub[key] = value
            changed = True
        elif sub[key] != value:
            sys.exit(
                f"❌ Run '{run_name}' stored {label_type} detections with {key} "
                f"{sub[key]!r}; this code's {label_type} spec uses {value!r}.\n"
                f"   Appending would mix two frames in one results.jsonl.\n"
                f"   Use a new --name for this area (or run the code version that matches)."
            )
    return changed

def bind_decode(manifest, decode, run_dir):
    """
    Binds a run directory to one peak decode (issue #111), the way it is bound to one model
    revision: argmax and gaussian place the same peaks up to half a coarse heatmap cell
    apart, so a resume or gap fill under the other decode would append a second frame to one
    results.jsonl. Exits on a mismatch; returns True when the manifest changed (first
    binding) so the caller saves it.

    A manifest without `detection_decode` predates #111 or was created by --scan-only.
    If the run already holds records, they were written by argmax (the only decode before
    #111), so it is bound to argmax and only an argmax resume passes -- without rewriting the
    manifest. A run with no records yet is bound to whatever decode this run uses.
    """
    bound = manifest.get('detection_decode')
    if bound is None:
        results = run_dir / 'results.jsonl'
        if results.exists() and results.stat().st_size > 0:
            bound = DECODE_ARGMAX
        else:
            manifest['detection_decode'] = decode
            return True
    if bound != decode:
        sys.exit(
            f"❌ Run '{run_dir.name}' was detected with the '{bound}' peak decode, not "
            f"'{decode}'.\n"
            f"   Appending would put two position frames in one results.jsonl (issue #111).\n"
            f"   Use a new --name for this decode, or pass --decode {bound}."
        )
    return False

def bind_border(manifest, border, run_dir):
    """
    Binds a run directory to one peak border rule (issue #130), the way bind_decode binds
    the decode: the rules (exclude / keep / wrap) differ in which seam-band peaks they
    store, so a resume or gap fill under another rule would put panos found two ways in one
    results.jsonl. Exits on
    a mismatch; returns True when the manifest changed (first binding) so the caller saves it.

    A manifest without `detection_border` predates #130 or was created by --scan-only. If
    the run already holds records, they were written under `exclude` (the only rule before
    #130), so it is bound to `exclude` and only an `exclude` resume passes -- without
    rewriting the manifest. A run with no records yet is bound to whatever rule this run uses.
    """
    bound = manifest.get('detection_border')
    if bound is None:
        results = run_dir / 'results.jsonl'
        if results.exists() and results.stat().st_size > 0:
            bound = BORDER_EXCLUDE
        else:
            manifest['detection_border'] = border
            return True
    if bound != border:
        sys.exit(
            f"❌ Run '{run_dir.name}' was detected with the '{bound}' peak border rule, not "
            f"'{border}'.\n"
            f"   Appending would mix panos with and without seam-band peaks in one "
            f"results.jsonl (issue #130).\n"
            f"   Use a new --name for this border rule, or pass --border {bound}."
        )
    return False

def bind_precision(manifest, precision, run_dir):
    """
    Binds a run directory to one precision, the way bind_decode binds the decode, for every
    detector of the run. Only fp16 is written, so a manifest without the key is an fp32 run
    once it holds records (every run before the flag); with none yet, it takes this run's.
    Exits on a mismatch; returns True when the manifest changed.
    """
    bound = manifest.get(PRECISION_KEY)
    if bound is None:
        results = run_dir / 'results.jsonl'
        if precision != PRECISION_FP32 and not (results.exists() and results.stat().st_size > 0):
            manifest[PRECISION_KEY] = precision
            return True
        bound = PRECISION_FP32
    if bound != precision:
        sys.exit(
            f"❌ Run '{run_dir.name}' was detected at {bound}, not {precision}.\n"
            f"   Appending would mix two precisions in one results.jsonl "
            f"(docs/half-precision.md).\n"
            f"   Use a new --name for this precision, or pass --precision {bound}."
        )
    return False

# Manifest key holding the thinning spacing a run directory is bound to (issue #126).
THIN_SPACING_KEY = 'thin_spacing_m'

# load_or_init_run_dir's "do not bind the thinning spacing" default. A sentinel, not None,
# because None is itself a bound value: "this source has no thinning hook" (GSV).
UNBOUND = object()

def resolve_thin_spacing(source, thin_spacing):
    """The grid spacing (m) this run thins at: None for a source with no thin_panos hook
    (GSV), 0 when --thin-spacing 0 disabled it, else the flag or the source's default.
    This is the value recorded in manifest.json and bound on resume (#126).

        >>> class S: THIN_CELL_METERS = 5
        >>> S.thin_panos = staticmethod(lambda p, m: p)
        >>> resolve_thin_spacing(S, None), resolve_thin_spacing(S, 10), resolve_thin_spacing(S, 0)
        (5, 10, 0)
        >>> resolve_thin_spacing(object(), 10) is None
        True
    """
    if not hasattr(source, 'thin_panos'):
        return None
    if thin_spacing is None:
        return source.THIN_CELL_METERS
    return thin_spacing

def _describe_spacing(spacing):
    """A thinning spacing as a person reads it in a refusal or note."""
    if spacing is None:
        return "no thinning (source has no hook)"
    if spacing == 0:
        return "0 (disabled)"
    return f"{spacing} m"

def bind_thin_spacing(manifest, spacing, run_dir):
    """
    Binds a run directory to one thinning spacing (#126), the way bind_decode binds the
    decode: a resume at another spacing appends a different population (a 5 m resume over a
    10 m run adds the in-between cells; a 10 m resume over a 5 m run leaves the dense panos
    in place), and nothing in results.jsonl can tell the two apart afterwards. Exits on a
    mismatch; returns True when the manifest changed so the caller saves it.

    `spacing` is resolve_thin_spacing's value: None (no thinning hook), 0 (disabled) or metres.
    A manifest without the key predates #126 or was made by --scan-only. Unlike the decode and
    border, the value that produced existing records is NOT known from the code (Bayonne ran at
    10 m, the Mapillary cities at the 5 m default, Richmond's first pass before thinning
    existed), so a run with records resumes ONCE with a note and is bound to THIS resume's
    spacing, recording `thin_spacing_bound_on_resume` (UTC) so the manifest shows the value was
    inferred, not recorded at the time -- the #39 pattern (bind_model). A run with no records is
    bound silently. So is a run whose source has no thinning hook (spacing None): the source
    binding already fixes the source, and a hookless source has never thinned, so there the
    legacy value IS known.
    """
    if THIN_SPACING_KEY in manifest:
        bound = manifest[THIN_SPACING_KEY]
        if bound != spacing:
            hint = (f"pass --thin-spacing {bound}" if bound is not None
                    else "run it with its own source")
            sys.exit(
                f"❌ Run '{run_dir.name}' was thinned at {_describe_spacing(bound)} "
                f"(manifest {THIN_SPACING_KEY}), not {_describe_spacing(spacing)}.\n"
                f"   Appending would mix two pano densities in one results.jsonl (issue #126).\n"
                f"   Use a new --name for this spacing, or {hint}."
            )
        return False
    results = run_dir / 'results.jsonl'
    n_records = 0
    if spacing is not None and results.exists() and results.stat().st_size > 0:
        with open(results, 'rb') as f:
            n_records = sum(1 for line in f if line.strip())
    if n_records:  # a whitespace-only file holds no records: bound silently, like an empty one
        print(f"ℹ️  Run '{run_dir.name}' predates thin-spacing binding (issue #126): its manifest "
              f"does not say what\n    spacing its {n_records} existing records were thinned at. "
              f"Binding it to this run's {_describe_spacing(spacing)} from here on;\n    the "
              f"binding is saved to manifest.json now ({THIN_SPACING_KEY} + "
              f"thin_spacing_bound_on_resume).\n    If the original run used another spacing, "
              f"stop: re-running at the correct spacing means first\n    removing those two "
              f"keys from manifest.json (or use a new --name instead).")
        manifest['thin_spacing_bound_on_resume'] = datetime.now(timezone.utc).isoformat(
            timespec='seconds')
    manifest[THIN_SPACING_KEY] = spacing
    return True

def load_or_init_run_dir(run_dir, geojson_path, geojson_data, area_hash, source_name,
                         position_field=None, input_geojson_type=None, provenance=None,
                         decode=None, border=None, thin_spacing=UNBOUND, precision=None):
    """
    Creates or validates the run directory (runs/<name>/), which holds all per-area
    state: results.jsonl, already_processed.txt, manifest.json, and a copy of the
    exact geometry used. A run directory is permanently bound to one geometry and one
    imagery source; reusing the name with a different geometry or source is refused
    so that a renamed/edited geojson or a --source change can't silently fork or
    corrupt the run's state. A Mapillary run is likewise bound to one position field
    (`position_field`, recorded as `mapillary_position`; manifests predating it are 'sfm'),
    and every run to one model revision once a detector has run in it (see bind_model),
    and to one peak decode (`decode`, see bind_decode), border rule (`border`, see
    bind_border), precision (`precision`, see bind_precision), and thinning spacing
    (`thin_spacing`, see bind_thin_spacing).
    `decode`, `border` and the top-level storage floor are the CurbRamp detector's; a run
    whose types exclude CurbRamp records them as null and binds each other type's frame in
    `models[T]` instead (curb_ramp_ran, bind_type_frame).
    `provenance`, `decode`, `border` and `precision` are None for --scan-only, which loads no model and
    so binds none; `thin_spacing` is UNBOUND (the default) for --scan-only and
    --gap-fill-only, since None is itself a bound value there ("no thinning hook").

    `geojson_data` is the extracted bare geometry (see extract_geometry), which is what
    area.geojson stores; `input_geojson_type` is the wrapper the file came in, recorded
    as the manifest's `input_geojson_type`.
    """
    if source_name == 'mapillary' and position_field is None:
        position_field = 'sfm'  # the source's default; never let None reach the manifest
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"

    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        if manifest.get('area_hash') != area_hash:
            sys.exit(
                f"❌ Run '{run_dir.name}' was created for a different area geometry\n"
                f"   (manifest hash {manifest.get('area_hash', '?')[:12]}…, this geojson {area_hash[:12]}…).\n"
                f"   Use a new --name for the new geometry, or restore the original geojson\n"
                f"   (an exact copy is kept at {run_dir / 'area.geojson'})."
            )
        # Manifests predating the --source flag are all GSV runs.
        if manifest.get('imagery_source', 'gsv') != source_name:
            sys.exit(
                f"❌ Run '{run_dir.name}' was created with imagery source "
                f"'{manifest.get('imagery_source', 'gsv')}', not '{source_name}'.\n"
                f"   Use a new --name for a different source."
            )
        # A run rebuilt from the Project Sidewalk pano store (scripts/detect_from_store.py,
        # issue #56) is a GSV run by manifest, but its pixels and pano blocks came from
        # somewhere else and its records carry no links: appending zoom-3 GSV panos to it
        # would mix two pixel sources in one results.jsonl, with nothing for gap fill to follow.
        if manifest.get('pixels') is not None:
            sys.exit(
                f"❌ Run '{run_dir.name}' was built from a local pano store "
                f"({manifest['pixels'].get('store', '?')}) by scripts/detect_from_store.py.\n"
                f"   main.py must not append to it; use a new --name, or detect_from_store.py."
            )
        if source_name == 'mapillary' and manifest.get('mapillary_position', 'sfm') != position_field:
            sys.exit(
                f"❌ Run '{run_dir.name}' positions panos from Mapillary's "
                f"'{manifest.get('mapillary_position', 'sfm')}' field, not '{position_field}'.\n"
                f"   Mixing position fields in one results.jsonl would shift only part of the run.\n"
                f"   Use a new --name, or scripts/reposition.py to convert the finished run."
            )
        # Manifests predating the storage floor stored only >= 0.55 peaks. The top-level floor
        # is CurbRamp's; null means CurbRamp never ran here (curb_ramp_ran), and a run that
        # brings CurbRamp to such a manifest is refused by bind_label_types below.
        run_floor = manifest.get(STORAGE_FLOOR_KEY, 0.55)
        if run_floor is not None and run_floor != DETECTION_STORAGE_FLOOR:
            sys.exit(
                f"❌ Run '{run_dir.name}' stores detections down to confidence {run_floor}; "
                f"this code stores down to {DETECTION_STORAGE_FLOOR}.\n"
                f"   Appending would mix confidence semantics in one results.jsonl.\n"
                f"   Use a new --name for this area (or run the code version that matches)."
            )
        changed = False
        if provenance is not None:  # the type set and every model bind wherever records are written (#168)
            pmap = provenance_map(provenance)
            changed = bind_label_types(manifest, pmap, run_dir)
            changed = bind_model(manifest, pmap[primary_type(pmap)], run_dir.name) or changed
            changed = bind_models(manifest, pmap, run_dir.name) or changed
        if not curb_ramp_ran(provenance):
            # Past bind_label_types, so the run either is already bound to this CurbRamp-less
            # set or holds no records yet (e.g. a --scan-only manifest, which wrote CurbRamp's
            # floor): the top-level CurbRamp keys do not apply. The type's own frame is bound
            # in models[T] (bind_models).
            for key in (STORAGE_FLOOR_KEY, 'detection_decode', 'detection_border'):
                if manifest.get(key) is not None:
                    manifest[key] = None
                    changed = True
        else:
            if decode is not None and bind_decode(manifest, decode, run_dir):
                changed = True
            if border is not None and bind_border(manifest, border, run_dir):
                changed = True
        if precision is not None and bind_precision(manifest, precision, run_dir):
            changed = True
        if thin_spacing is not UNBOUND and bind_thin_spacing(manifest, thin_spacing, run_dir):
            changed = True
        if changed:
            save_manifest(manifest_path, manifest)
        return manifest

    curb = curb_ramp_ran(provenance)
    manifest = {
        'run_name': run_dir.name,
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source_geojson': str(geojson_path),
        'area_hash': area_hash,
        'input_geojson_type': input_geojson_type,
        'imagery_source': source_name,
        **(_manifest_model_blocks(provenance) if provenance is not None else {}),
        # CurbRamp's floor, decode and border; null when CurbRamp does not run (curb_ramp_ran).
        STORAGE_FLOOR_KEY: DETECTION_STORAGE_FLOOR if curb else None,
        'max_peaks_per_pano': MAX_PEAKS_PER_PANO,
        **({'detection_decode': decode if curb else None} if decode is not None else {}),
        **({'detection_border': border if curb else None} if border is not None else {}),
        **({THIN_SPACING_KEY: thin_spacing} if thin_spacing is not UNBOUND else {}),
        'streetlevel_version': pkg_version('streetlevel'),
        'runs': [],
    }
    if source_name == 'mapillary':
        manifest['mapillary_position'] = position_field
    if precision is not None:
        bind_precision(manifest, precision, run_dir)
    with open(run_dir / "area.geojson", 'w') as f:
        geojson.dump(geojson_data, f)
    save_manifest(manifest_path, manifest)
    return manifest

def bind_source_settings(manifest, source, run_dir):
    """
    Binds a run directory to the settings a source declares in its optional
    manifest_bindings() hook (issue #161: Panoramax's `panoramax_asset`), the way bind_decode
    binds the decode: a resume under another value would mix two kinds of record in one
    results.jsonl. Exits on a mismatch; returns True when the manifest changed so the
    caller saves it.

    A key absent from the manifest predates the hook or was made by --scan-only. If the run
    already holds records they were made under the source's LEGACY_MANIFEST_BINDINGS value
    (Panoramax: hd, the only asset before #161), so only that value resumes -- without
    rewriting the manifest. A run with no records is bound to this run's value.
    """
    hook = getattr(source, 'manifest_bindings', None)
    if hook is None:
        return False
    legacy = getattr(source, 'LEGACY_MANIFEST_BINDINGS', {})
    flags = getattr(source, 'MANIFEST_BINDING_FLAGS', {})
    results = run_dir / 'results.jsonl'
    has_records = results.exists() and results.stat().st_size > 0
    changed = False
    for key, value in hook().items():
        bound = manifest.get(key)
        if bound is None:
            if has_records and key in legacy:
                bound = legacy[key]
            else:
                manifest[key] = value
                changed = True
                continue
        if bound != value:
            hint = (f"pass {flags[key]} {bound} for this run" if key in flags
                    else "pass the run's own setting")
            sys.exit(
                f"❌ Run '{run_dir.name}' was made with {key} '{bound}', not '{value}'.\n"
                f"   Appending would mix two kinds of record in one results.jsonl (issue #161).\n"
                f"   Use a new --name for this setting (never a resume), or {hint}."
            )
    return changed

def source_run_record(source):
    """The source's optional run_record() hook (issue #161), merged into the run entry."""
    hook = getattr(source, 'run_record', None)
    return hook() if hook is not None else {}

def record_run(manifest_path, manifest, started_at, found, success, skipped, failed, phase=None,
                scan=None, provenance=None, thinning=None):
    """
    Appends one entry to the manifest's run history. In a phase='gap_fill' entry,
    'panos_found_in_area' holds the dangling link targets attempted (their in-area
    status isn't known until fetched) — don't aggregate it across phases. Each entry
    carries the model block of the detector that ran it (`model`).

    `scan` (main pass only) is merged into the entry: `scan` is 'fresh' or 'reused'
    (--reuse-scan), with `scan_scanned_at` and `scan_age_hours`, so a run whose pano
    list came from an old scan says how old.

    `thinning` (main pass only, issue #126) is merged the same way: `thin_spacing_m`
    (resolve_thin_spacing's value; null for a source with no thinning hook) and
    `panos_before_thinning` (the in-area count before thinning, so equal to
    `panos_found_in_area` when nothing was thinned). Gap-fill entries carry neither.
    """
    entry = {
        'started_at': started_at,
        'finished_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'panos_found_in_area': found,
        'processed': success,
        'skipped': skipped,
        'failed': failed,
    }
    if phase:
        entry['phase'] = phase
    if scan:
        entry.update(scan)
    if thinning:
        entry.update(thinning)
    if provenance is not None:
        pmap = provenance_map(provenance)
        entry['model'] = manifest_model_block(pmap[primary_type(pmap)])
        if not registry.is_legacy_type_set(pmap):
            entry['models'] = {t: manifest_model_block(p) for t, p in sorted(pmap.items())}
    manifest['runs'].append(entry)
    save_manifest(manifest_path, manifest)

# A run where this share of GSV panos got no usable depth is an anomaly, not data: across
# all four harvested runs (170,932 panos) no payload was ever missing, so a sudden crop is
# far likelier to be Google moving the undocumented field than panos losing their depth.
# The minimum keeps a --limit smoke run from alarming on one miss (as harvest_depth.py).
DEPTH_ALARM_RATE = 0.05
DEPTH_ALARM_MIN = 20


def record_camera_heights(results_path, manifest_path, manifest):
    """Tally camera_height_status over the run (issue #40) into the manifest, and say so
    loudly if depth went missing across the board -- sources/gsv.py deliberately never
    fails a pano over depth, so this is the only place a layout change would show."""
    counts = Counter()
    with open(results_path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                counts[json.loads(line)['pano'].get('camera_height_status', 'pre_#40')] += 1
    manifest['camera_height'] = dict(sorted(counts.items()))
    save_manifest(manifest_path, manifest)
    fetched = sum(v for k, v in counts.items() if k != 'pre_#40')
    missing = counts[depthlib.NO_DEPTH] + counts[depthlib.UNPARSED]
    print(f"Camera height (depth):  {counts[depthlib.MEASURED]} measured of {fetched}")
    if missing >= DEPTH_ALARM_MIN and missing > DEPTH_ALARM_RATE * fetched:
        print(f"⚠ {missing} of {fetched} GSV panos got no usable depth payload. That has "
              f"never happened before; check `scripts/harvest_depth.py <run> "
              f"--check-convention` before trusting camera_height_* in this run.")


def run_position_check(run_dir, manifest_path, manifest):
    """
    Ends every run with the pano-position check (SidewalkWebpage#5361): every pano
    scored against OSM street centerlines, position_check.json + position_report.html
    written beside results.jsonl, and a summary recorded in the manifest. Non-fatal —
    the detections are already on disk, and send_to_ps.py refuses a Mapillary file
    whose check is missing, stale or flagged, so an Overpass outage here cannot let a
    drifted run through; it only defers the check to a manual run.
    """
    print("\n--- Position check (panos vs. OSM street centerlines) ---")
    checked_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
    try:
        # Idempotent: a resume that added nothing must not rewrite the two git-tracked
        # outputs with a new timestamp. The check is pinned to the file by its hash.
        results_path = run_dir / "results.jsonl"
        existing, _reason = position_check.load_check(results_path)
        # ...and to the verdict rule and its knobs: a check written under an older rule, or
        # with --threshold/--min-sequence moved, is re-run, not reused.
        if existing and existing.get('results_sha256') == position_check.file_sha256(results_path) \
                and not position_check.rule_mismatches(existing) \
                and position_check.report_path_for(results_path).exists():
            print(f"-> unchanged since the last check ({existing['checked_at']}): "
                  f"{len(existing['flagged_sequences'])} flagged; not re-run")
            result = existing
        else:
            result = position_check.run_check(run_dir)
    # SystemExit too: position_check is also a CLI, and fetch_streets raises SystemExit when
    # every Overpass mirror fails (a 504 ended a #148 test job as FAILED this way).
    except (Exception, SystemExit) as e:  # network, Overpass, a malformed line — never fail the run here
        print(f"⚠ Position check did not run ({e}). The detections are safe; run it by hand: "
              f"python scripts/position_check.py {run_dir.as_posix()} --report")
        manifest['position_check'] = {'checked_at': checked_at, 'error': str(e)}
        save_manifest(manifest_path, manifest)
        return None
    manifest['position_check'] = {
        'checked_at': result['checked_at'],
        'results_sha256': result['results_sha256'],
        'submitted_field': result.get('submitted_field'),
        'flagged': len(result['flagged_sequences']),
        'both_off': len(result['both_off_sequences']),
        'rule': result.get('rule'),
        'panos_not_near_a_street': result['panos_not_near_a_street'],
    }
    save_manifest(manifest_path, manifest)
    if result['flagged_sequences']:
        print(f"!! send_to_ps.py will refuse {run_dir.as_posix()}/results.jsonl until the flagged "
              f"sequences are repositioned and the output re-checked (see above).")
    return result

def dangling_link_targets(results_path, processed_ids):
    """
    Link-target pano ids that results.jsonl records reference but the run never
    processed — panos the run's own view graph points at that we don't have (mostly
    coverage churn between the tile scan and the per-pano pass; issue #32).
    processed_ids is the resume cache, which covers deterministic skips, so cached
    indoor/outside-the-area targets don't reappear. The records' own ids are
    subtracted too — a run pulled from a cluster has results.jsonl but no cache.
    """
    targets = set()
    have = set(processed_ids)
    with open(results_path, 'r') as f:
        for line in f:
            try:
                pano = json.loads(line)['pano']
            except (json.JSONDecodeError, KeyError):
                # A run killed mid-write can leave a truncated final line; its pano is
                # uncached (cache is written after the JSONL line), so it retries on
                # the next main pass — skipping it here loses nothing.
                print("  ⚠️ Gap fill: skipping a malformed results.jsonl line.")
                continue
            have.add(pano['panorama_id'])
            for link in pano.get('links') or []:
                target = link.get('target_gsv_panorama_id')
                if target:
                    targets.add(target)
    return targets - have

def require_provenance(provenance, scan_only):
    """Raise ValueError unless a run that writes records was handed the detector's
    provenance. build_output_line needs it for every line, and without this check a
    missing block surfaced only as one swallowed TypeError per pano, each logged as a
    retryable failure, so a whole run could "complete" having written nothing."""
    if provenance is None and not scan_only:
        raise ValueError("provenance is required unless scan_only: pass "
                         "CurbRampDetector.provenance (issue #39).")

def run_gap_fill(source, area_shape, run_dir, scan_only=False, limit=None, provenance=None):
    """
    Post-run link-graph closure (issue #32): fetches the panos that
    dangling_link_targets finds, keeping those whose own position falls inside the
    area, and appends them to results.jsonl/cache exactly like main-pass panos.
    Iterates until closed, since each new record introduces new links (round 2 is
    normally near-empty). Returns (candidates, success, skipped, failed) totals,
    or None if nothing ran. `provenance` is required unless scan_only.
    """
    require_provenance(provenance, scan_only)
    results_path = run_dir / "results.jsonl"
    cache_file = run_dir / "already_processed.txt"
    if not results_path.exists():
        print("-> Gap fill: no results.jsonl yet — nothing to close.")
        return None

    # Reload rather than track: the main pass appends to the cache file directly.
    processed_ids = load_processed_ids(cache_file)
    attempted = set()  # failures stay uncached (retryable next run) but must not loop now
    totals = [0, 0, 0, 0]  # candidates, success, skipped, failed
    while True:
        candidates = sorted(dangling_link_targets(results_path, processed_ids | attempted))
        if scan_only:
            print(f"-> Gap fill scan: {len(candidates)} dangling link targets to try "
                  f"(in-area count unknown until their metadata is fetched).")
            return None
        if limit is not None:
            candidates = candidates[:max(0, limit - totals[0])]
        if not candidates:
            break
        totals[0] += len(candidates)

        counts = {'success': 0, 'skipped': 0, 'failed': 0}
        with open(cache_file, 'a') as f_cache, \
             open(results_path, 'a') as f_jsonl, \
             ThreadPoolExecutor(max_workers=PROCESSING_CONCURRENCY) as pool:
            futures = [pool.submit(process_gap_pano, source, pid, area_shape) for pid in candidates]
            with tqdm(total=len(futures), desc="Gap-filling Link Targets") as pbar:
                for future in as_completed(futures):
                    counts[handle_result(future.result(), f_cache, f_jsonl, provenance)] += 1
                    pbar.update(1)

        attempted.update(candidates)
        totals[1] += counts['success']
        totals[2] += counts['skipped']
        totals[3] += counts['failed']
        print(f"-> Gap fill: {counts['success']} added, {counts['skipped']} skipped "
              f"(outside area, indoor, or unusable metadata), {counts['failed']} failed.")
    return tuple(totals)

def run_labeler(geojson_path, run_name, source, scan_only=False, limit=None, thin_spacing=None,
                gap_fill=True, gap_fill_only=False, position_field=None, check_positions=True,
                reuse_scan=False, provenance=None, decode=DEFAULT_DECODE,
                border=DEFAULT_BORDER, precision=DEFAULT_PRECISION):
    """
    Finds and processes all panoramas from the given imagery source within a GeoJSON
    area, writing all per-area state to runs/<run_name>/.

    With scan_only=True, stops after the coverage scan and prints a size/runtime
    estimate — use this to scope a city before committing to a multi-day run.

    After the main pass, sources with a link graph get a gap-fill phase closing it
    (issue #32); gap_fill_only skips straight to that phase on an existing run. Every
    run that processed anything ends with the position check (check_positions).

    Every completed tile pass is saved to runs/<run_name>/scan.json; reuse_scan=True
    loads it instead of rescanning when it matches this area, source and zoom and had
    no failed tiles (see SCAN_CACHE_FILE for why this is opt-in).
    `provenance` is the loaded detector's model block (None only for scan_only): it is
    written into every record and binds the run directory to one model revision. `decode`
    is the detector's peak decode (#111), `border` its border rule (#130) and `precision` what
    it ran at, all bound the same way.
    """
    require_provenance(provenance, scan_only)
    # Resolved before anything is scanned, so a spacing refusal costs no network (#126).
    spacing = resolve_thin_spacing(source, thin_spacing)
    print("--- Sidewalk Auto-Labeler ---")

    # 1. Load GeoJSON and set up the run directory
    print(f"-> Loading GeoJSON from {geojson_path}...")
    with open(geojson_path, 'r') as f:
        geojson_data = geojson.load(f)
    try:
        geojson_data, input_geojson_type = extract_geometry(geojson_data)
    except ValueError as e:
        sys.exit(f"❌ {geojson_path}: {e}")

    area_hash = get_geojson_hash(geojson_data)
    started_at = datetime.now(timezone.utc).isoformat(timespec='seconds')

    run_dir = Path("runs") / run_name
    manifest = load_or_init_run_dir(run_dir, geojson_path, geojson_data, area_hash, source.NAME,
                                    position_field=position_field,
                                    input_geojson_type=input_geojson_type,
                                    provenance=None if scan_only else provenance,
                                    decode=None if scan_only else decode,
                                    border=None if scan_only else border,
                                    precision=None if scan_only else precision,
                                    thin_spacing=UNBOUND if (scan_only or gap_fill_only)
                                    else spacing)
    manifest_path = run_dir / "manifest.json"
    if not scan_only and bind_source_settings(manifest, source, run_dir):   # #161
        save_manifest(manifest_path, manifest)
    output_jsonl_file = run_dir / "results.jsonl"
    cache_file = run_dir / "already_processed.txt"

    print(f"-> Run directory: {run_dir}")
    print(f"-> Imagery source: {source.NAME}")
    print(f"-> Area hash: {area_hash}")

    processed_ids = resume_ids(cache_file, output_jsonl_file, repair=not scan_only)
    print(f"-> Found {len(processed_ids)} already processed panoramas.")

    # 2. Find all panorama IDs in the area
    # geojson_data is the extracted bare geometry, which shapely reads directly.
    area_shape = shape(geojson_data)

    if gap_fill_only:
        if not hasattr(source, 'fetch_pano_by_id'):
            sys.exit(f"❌ --gap-fill-only: source '{source.NAME}' has no by-id fetch "
                     f"(its records carry no link graph, so there is nothing to close).")
        gf = run_gap_fill(source, area_shape, run_dir, scan_only=scan_only, limit=limit,
                          provenance=provenance)
        if gf is not None:
            record_run(manifest_path, manifest, started_at, gf[0], gf[1], gf[2], gf[3],
                       phase='gap_fill', provenance=provenance)
            print(f"\n--- Gap Fill Report ---\n"
                  f"Dangling link targets tried: {gf[0]}\n"
                  f"Added to the run:            {gf[1]}\n"
                  f"Skipped (outside/unusable):  {gf[2]}\n"
                  f"Failed (will retry):         {gf[3]}\n"
                  f"-----------------------")
        if check_positions and not scan_only and gf is not None:
            run_position_check(run_dir, manifest_path, manifest)
        return

    zoom = source.COVERAGE_TILE_ZOOM
    scan_cache_file = run_dir / SCAN_CACHE_FILE
    all_panos_in_area = None
    if reuse_scan:
        all_panos_in_area, cache, reason = load_scan_cache(
            scan_cache_file, area_hash, source.NAME, zoom, instance=source_instance(source))
        if all_panos_in_area is None:
            print(f"-> --reuse-scan: {reason}; scanning fresh.")
        else:
            age = scan_age_hours(cache['scanned_at'])
            print(f"-> --reuse-scan: reusing the scan from {cache['scanned_at']} "
                  f"({age} h old, {len(all_panos_in_area)} panos over {cache['tile_count']} "
                  f"tiles). Panos added to coverage since then are not in this run.")
            scan_record = {'scan': 'reused', 'scan_scanned_at': cache['scanned_at'],
                           'scan_age_hours': age}

    if all_panos_in_area is None:
        tiles_to_scan, bbox_tile_count = tiles_intersecting(area_shape, zoom)
        print(f"-> {len(tiles_to_scan)} of {bbox_tile_count} bbox tiles are within "
              f"{TILE_EDGE_BUFFER_M:g} m of the area.")
        print(f"-> Scanning {len(tiles_to_scan)} coverage tiles using {COVERAGE_API_CONCURRENCY} concurrent workers...")

        all_panos_in_area = {}
        scanned_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
        failed_tiles = 0
        with ThreadPoolExecutor(max_workers=COVERAGE_API_CONCURRENCY) as find_pool:
            futures = [find_pool.submit(source.fetch_panos_for_tile, x, y, area_shape) for x, y in tiles_to_scan]
            with tqdm(total=len(futures), desc="Finding Panoramas") as pbar:
                for future in as_completed(futures):
                    tile_panos = future.result()
                    if tile_panos is None:
                        failed_tiles += 1
                    else:
                        all_panos_in_area.update(tile_panos)
                    pbar.update(1)

        if failed_tiles:
            print(f"⚠ {failed_tiles} coverage tiles failed after retries — panos there are "
                  f"missing from this run. A re-run rescans all tiles and picks them up.")
        # Saved before thinning, so a later --reuse-scan can thin at any --thin-spacing.
        write_scan_cache(scan_cache_file, area_hash, source.NAME, zoom, len(tiles_to_scan),
                         failed_tiles, all_panos_in_area, scanned_at,
                         instance=source_instance(source))
        scan_record = {'scan': 'fresh', 'scan_scanned_at': scanned_at, 'scan_age_hours': 0.0}

    # Optional per-source spatial thinning (e.g. Mapillary's near-duplicate coverage).
    # `spacing` is None for a source with no hook and 0 when --thin-spacing 0 disabled it.
    found_before_thinning = len(all_panos_in_area)
    thinning_record = {'thin_spacing_m': spacing, 'panos_before_thinning': found_before_thinning}
    if spacing and all_panos_in_area:
        all_panos_in_area = source.thin_panos(all_panos_in_area, spacing)
        print(f"-> Spatial thinning: {found_before_thinning} → {len(all_panos_in_area)} panos "
              f"(best per ~{spacing} m grid cell).")

    # 3. Determine which panoramas to process
    panos_to_process_ids = sorted(list(set(all_panos_in_area.keys()) - processed_ids))
    if limit is not None and len(panos_to_process_ids) > limit:
        print(f"-> --limit {limit}: processing only the first {limit} of {len(panos_to_process_ids)} new panoramas.")
        panos_to_process_ids = panos_to_process_ids[:limit]

    print("\n--- Processing Summary ---")
    print(f"Total panoramas found in area: {len(all_panos_in_area)}")
    print(f"Already processed (skipped):   {len(processed_ids)}")
    print(f"New panoramas to process:      {len(panos_to_process_ids)}")
    print("--------------------------\n")

    if scan_only:
        # ~1.5 s/pano is the measured single-GPU steady state (RTX 3070, concurrency 10+);
        # downloads overlap but inference is serialized, so the GPU sets the rate.
        # A source that paces its downloads (Panoramax: 1 picture/s, #161) sets a floor.
        floor = getattr(source, 'min_seconds_per_pano', lambda: 0.0)()
        per_pano = max(1.5, floor)
        est_hours = len(panos_to_process_ids) * per_pano / 3600
        print(f"Scan only — no panoramas processed, nothing recorded in the manifest; "
              f"the scan is saved to {scan_cache_file} for a later --reuse-scan.")
        print(f"Estimated full-run time: ~{est_hours:.1f} h at {per_pano:g} s/pano "
              f"(single GPU; measure your machine's rate on a smoke run first).")
        if floor:
            print(f"Download floor alone: ~{len(panos_to_process_ids) * floor / 3600:.1f} h at "
                  f"{floor:g} s/pano (the source's pacing; the run can never beat it).")
        return

    # 4. Process new panoramas
    success_count, skip_count, fail_count = 0, 0, 0

    if not panos_to_process_ids:
        print("🎉 No new panoramas to process.")
        scan_record.update(source_run_record(source),   # #161
                           processing_concurrency=PROCESSING_CONCURRENCY)
        record_run(manifest_path, manifest, started_at, len(all_panos_in_area), 0, 0, 0,
                   scan=scan_record, provenance=provenance, thinning=thinning_record)
    else:
        processing_tasks = [
            (pid, all_panos_in_area[pid][0], all_panos_in_area[pid][1])
            for pid in panos_to_process_ids
        ]
        hint = getattr(source, 'queue_hint', None)   # batched metadata (#161)
        if hint is not None:
            hint(panos_to_process_ids)

        with open(cache_file, 'a') as f_cache, \
             open(output_jsonl_file, 'a') as f_jsonl, \
             ThreadPoolExecutor(max_workers=PROCESSING_CONCURRENCY) as process_pool:

            futures = [process_pool.submit(process_pano, source, *task) for task in processing_tasks]

            with tqdm(total=len(futures), desc="Processing New Panoramas") as pbar:
                for future in as_completed(futures):
                    outcome = handle_result(future.result(), f_cache, f_jsonl, provenance)
                    if outcome == 'success':
                        success_count += 1
                    elif outcome == 'skipped':
                        skip_count += 1
                    else:
                        fail_count += 1
                    pbar.update(1)

        scan_record.update(source_run_record(source),   # #161
                           processing_concurrency=PROCESSING_CONCURRENCY)
        record_run(manifest_path, manifest, started_at, len(all_panos_in_area), success_count, skip_count, fail_count,
                   scan=scan_record, provenance=provenance, thinning=thinning_record)

    # 5. Close the link graph (issue #32): fetch in-area panos the new records
    # reference but the scan never enumerated (mostly coverage churn). Done promptly,
    # inside the same run, so the filled panos match the run's imagery vintage.
    # A --limit budget is shared with the main pass so smoke runs stay small.
    gf = None
    if gap_fill and hasattr(source, 'fetch_pano_by_id'):
        gap_limit = None if limit is None else max(0, limit - len(panos_to_process_ids))
        if gap_limit == 0:
            print("-> Gap fill: skipped, --limit budget consumed by the main pass.")
        else:
            gap_started_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
            gf = run_gap_fill(source, area_shape, run_dir, limit=gap_limit, provenance=provenance)
            if gf is not None:
                record_run(manifest_path, manifest, gap_started_at, gf[0], gf[1], gf[2], gf[3],
                           phase='gap_fill', provenance=provenance)

    print("\n--- Final Report ---")
    print(f"Successfully processed: {success_count}")
    print(f"Skipped (cached):       {skip_count}")
    print(f"Failed to process:      {fail_count}")
    if gf is not None:
        print(f"Gap fill (link graph):  {gf[1]} added of {gf[0]} dangling targets "
              f"({gf[2]} skipped, {gf[3]} failed)")
    print(f"Results saved to: {output_jsonl_file}")
    print(f"Export benchmark bundle (imagery for RampNet GT/scoring): python scripts/export_benchmark.py {output_jsonl_file} --out <dir>")
    if source.NAME == 'gsv' and output_jsonl_file.exists():
        record_camera_heights(output_jsonl_file, manifest_path, manifest)
    print("----------------------")

    # 6. Position check — standard, not optional: this is how a drifted city announces
    # itself before anything is submitted (SidewalkWebpage#5361).
    if check_positions and output_jsonl_file.exists():
        run_position_check(run_dir, manifest_path, manifest)


def parse_types_arg(value):
    """argparse `type=` for --types: registry.parse_types, as a parser error listing SPECS."""
    try:
        return registry.parse_types(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None

def check_type_flags(parser, args):
    """Refuse (parser.error) the per-type flags that cannot apply to this --types set, before
    any network or model load: --decode / --border are CurbRamp's, so a non-default value
    without CurbRamp would be silently ignored; Crosswalk needs --crosswalk-checkpoint naming
    an existing file (not checked for --scan-only, which loads no model)."""
    if registry.CURB_RAMP not in args.types:
        for flag, value, default in (('--decode', args.decode, DEFAULT_DECODE),
                                     ('--border', args.border, DEFAULT_BORDER)):
            if value != default:
                parser.error(f"{flag} {value} applies to CurbRamp only, and --types "
                             f"{','.join(args.types)} does not include it; every other type's "
                             f"frame is fixed by its spec.")
    if registry.CROSSWALK in args.types and not args.scan_only:
        path = args.crosswalk_checkpoint
        if not path:
            parser.error("--types includes Crosswalk: pass --crosswalk-checkpoint PATH (or set "
                         "CROSSWALK_CHECKPOINT) to the crosswalk_s4 .pth")
        if not Path(path).is_file():
            parser.error(f"--crosswalk-checkpoint {path}: no such file")
    unmeasured = sorted(set(args.types) - set(registry.HALF_PRECISION_TYPES))
    if args.precision != DEFAULT_PRECISION and unmeasured:
        parser.error(f"--precision {args.precision} was not checked for {', '.join(unmeasured)} "
                     f"(docs/half-precision.md)")
    for t in args.types:
        allowed = registry.spec_for(t).sources
        if allowed is not None and args.source not in allowed:
            parser.error(f"--types {t} runs on {' and '.join(allowed)} imagery only, not "
                         f"--source {args.source} (docs/dinov3-curb-ramp.md)")
    if registry.CURB_RAMP_DINOV3 in args.types:
        if args.source == 'panoramax' and args.panoramax_asset != 'hd':
            parser.error("--types CurbRampDINOv3 needs --panoramax-asset hd: its cut-off was "
                         "chosen on full-resolution pictures")
        path = args.dinov3_checkpoint
        if not args.scan_only and not (path and Path(path).is_file()):
            parser.error(f"--types includes CurbRampDINOv3: pass --dinov3-checkpoint PATH (or set "
                         f"DINOV3_CHECKPOINT) to its .pth; got {path!r}, which is not a file")

def detector_type_kwargs(args):
    """registry.load_detectors' per-type constructor kwargs for the requested --types:
    CurbRamp gets the run's --decode / --border, the others their checkpoint path, and each
    a --precision other than the default."""
    out = {}
    if registry.CURB_RAMP in args.types:
        out[registry.CURB_RAMP] = {'decode': args.decode, 'border': args.border}
    if registry.CROSSWALK in args.types:
        out[registry.CROSSWALK] = {'checkpoint': args.crosswalk_checkpoint}
    if registry.CURB_RAMP_DINOV3 in args.types:
        out[registry.CURB_RAMP_DINOV3] = {'checkpoint': args.dinov3_checkpoint}
    if args.precision != DEFAULT_PRECISION:
        for kwargs in out.values():
            kwargs['precision'] = args.precision
    return out

def check_fixed_frames(loaded):
    """Exit unless every loaded non-CurbRamp detector finds peaks under its spec's frame
    (registry.type_frame), which is what the manifest binds in models[T]: the manifest and the
    records must not be able to disagree about how a type's peaks were found."""
    for t, d in sorted(loaded.items()):
        if t == registry.CURB_RAMP:
            continue
        got = {'detection_decode': d.decode, 'detection_border': d.border,
               STORAGE_FLOOR_KEY: d.storage_floor}
        if got != registry.type_frame(t):
            sys.exit(f"❌ The {t} detector finds peaks under {got}, but its spec says "
                     f"{registry.type_frame(t)}.")

def main():
    global PROCESSING_CONCURRENCY, COVERAGE_API_CONCURRENCY

    parser = argparse.ArgumentParser(
        description="Finds and processes all street-level panoramas within a GeoJSON area, saving results to a .jsonl file."
    )
    parser.add_argument(
        "geojson_file",
        help="Path to the GeoJSON file defining the area of interest."
    )
    parser.add_argument(
        "--name",
        help="Run name; all per-area state (results, cache, manifest) lives in runs/<name>/ "
             "(default: the geojson filename without extension)."
    )
    parser.add_argument(
        "--source", choices=SOURCE_NAMES, default="gsv",
        help="Imagery source to scan and fetch from (default: %(default)s). "
             "'mapillary' needs a client token in MAPILLARY_ACCESS_TOKEN; "
             "'panoramax' needs no credentials, and PANORAMAX_API_URL points it at a "
             "single instance instead of the federation catalog."
    )
    parser.add_argument(
        "--processing-concurrency", type=int, default=PROCESSING_CONCURRENCY,
        help="Concurrent workers downloading and detecting panos (default: %(default)s). "
             "Lower this if Google starts dropping connections."
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help=BATCH_SIZE_HELP[0].upper() + BATCH_SIZE_HELP[1:] + " main.py is usually "
             "download-bound, so batching is unlikely to help here (issue #2)."
    )
    parser.add_argument(
        "--coverage-concurrency", type=int, default=COVERAGE_API_CONCURRENCY,
        help="Concurrent workers scanning coverage tiles (default: %(default)s)."
    )
    parser.add_argument(
        "--thin-spacing", type=int, default=None, metavar="METERS",
        help="Spatial thinning grid size in meters for sources with near-duplicate "
             "coverage (default: the source's own, e.g. Mapillary 5 m); 0 disables "
             "thinning. No effect on sources without a thinning hook (GSV). "
             "Recorded in manifest.json (thin_spacing_m) and bound: a resume at another "
             "spacing is refused (issue #126). Use a new --name to re-thin an area."
    )
    parser.add_argument(
        "--mapillary-position", choices=("sfm", "raw"), default="sfm",
        help="Which Mapillary position becomes the pano lat/lng: 'sfm' (computed_geometry, "
             "default) or 'raw' (the GPS fix, geometry). SfM sequences can drift metres off "
             "the street as a block (SidewalkWebpage#5361); every run ends with a position "
             "check that measures this per sequence, and scripts/reposition.py switches a "
             "finished run's flagged sequences without re-detecting. Recorded in the "
             "manifest; a run is bound to one field. Ignored for other sources."
    )
    parser.add_argument(
        "--panoramax-asset", choices=("hd", "sd"), default="hd",
        help="Which Panoramax asset is downloaded and detected on (issue #161): 'hd' (the "
             "original upload; default) or 'sd' (the 2048-px-wide derivative). Records keep "
             "the sensor pixel frame either way; see docs/panoramax-asset-study.md. Bound in "
             "the manifest (panoramax_asset): a resume under the other asset is refused. "
             "Ignored for other sources."
    )
    parser.add_argument(
        "--limit", type=int,
        help="Process at most N new panoramas this run (for smoke tests and rate "
             "measurement); the rest stay uncached and process on a later run. The "
             "budget is shared with the gap-fill phase: whatever the main pass "
             "doesn't use goes to dangling link targets."
    )
    parser.add_argument(
        "--scan-only", action="store_true",
        help="Only scan coverage and report the pano count and a runtime estimate; "
             "skips model loading and processes nothing. With --gap-fill-only, "
             "reports the dangling link-target count instead."
    )
    parser.add_argument(
        "--no-position-check", action="store_true",
        help="Skip the end-of-run pano-position check against OSM street centerlines "
             "(SidewalkWebpage#5361) — e.g. on a host without internet egress. The check "
             "still has to run before submission: send_to_ps.py refuses a Mapillary file "
             "whose position_check.json is missing, stale or flagged."
    )
    parser.add_argument(
        "--reuse-scan", action="store_true",
        help="Reuse the pano list saved by this run's last coverage scan "
             "(runs/<name>/scan.json) instead of rescanning, when it matches this area, "
             "source and tile zoom and had no failed tiles. Off by default: coverage "
             "churns, so a reused scan misses panos added since it ran (the manifest "
             "records the scan's age). Pairs with --scan-only, which always saves the scan."
    )
    parser.add_argument(
        "--allow-unknown-model-revision", action="store_true",
        help="Run even though the loaded model's Hugging Face revision is not in "
             "detectors.KNOWN_REVISIONS (issue #39), or a local checkpoint's sha256 is not in "
             "detectors.checkpoints.KNOWN_CHECKPOINTS. model_training_date is then written as "
             "null and the manifest records the override; send_to_ps.py refuses such a file "
             "until the revision is added to the table. For trying a new checkpoint, never for "
             "a submission run."
    )
    parser.add_argument(
        "--decode", choices=DECODES, default=DEFAULT_DECODE,
        help="Where each heatmap peak is placed (issue #111): 'argmax' (default; every live "
             "label and published table) or 'gaussian' (RampNet#221's sub-cell rule, opt-in). "
             "The run directory is bound to its decode (manifest.json detection_decode) and "
             "non-argmax records carry it. A gaussian campaign in a city whose live labels are "
             "argmax is a frame change -- see docs/heatmap-grid.md before using it for one."
    )
    parser.add_argument(
        "--border", choices=BORDERS, default=DEFAULT_BORDER,
        help="Whether peaks within 10 heatmap px of the heatmap edge are kept (issue #130): "
             "'exclude' (default; every live label) drops them, which leaves a 5.6-degree "
             "blind band (coarse columns 0 and 127) at the 360-degree seam; 'keep' is RampNet's rule (opt-in). The run "
             "directory is bound to its rule (manifest.json detection_border) and 'keep' "
             "records carry it. 'wrap' keeps them and suppresses the weaker half of a "
             "seam-straddling pair (this repo's rule, opt-in; its records carry it too). "
             "A new city may use 'keep' from its first run; an existing "
             "city only under a new --name (docs/seam-band-130.md)."
    )
    parser.add_argument(
        "--precision", choices=PRECISIONS, default=DEFAULT_PRECISION,
        help="Forward-pass precision of every detector in the run: 'fp32' (default; every live "
             "label) or 'fp16' (opt-in, CUDA only: 1.5 to 2.5 times faster, nearly the same "
             "detections). The run directory is bound to it, fp16 records carry it, and "
             "send_to_ps.py refuses a city that mixes the two, so use fp16 for a new city only "
             "(docs/half-precision.md)."
    )
    parser.add_argument(
        "--types", type=parse_types_arg, default=[registry.CURB_RAMP], metavar="TYPES",
        help="Comma list of label types to detect (issue #168; default: CurbRamp). Known: "
             + ", ".join(sorted(registry.SPECS)) + ". The run directory is bound to its type "
             "set (manifest.json label_types); a CurbRamp-only run writes the pre-#168 record "
             "format unchanged. --decode and --border are CurbRamp's: every other type's "
             "frame is fixed by its spec (Crosswalk: argmax, keep, floor 0.05)."
    )
    parser.add_argument(
        "--crosswalk-checkpoint", default=os.environ.get("CROSSWALK_CHECKPOINT"), metavar="PATH",
        help="The Crosswalk detector's weights (RampNet#274 crosswalk_s4, a local .pth; env "
             "CROSSWALK_CHECKPOINT). Required when --types includes Crosswalk. Its sha256 must "
             "be in detectors.checkpoints.KNOWN_CHECKPOINTS, which supplies the provenance "
             "written into every record (--allow-unknown-model-revision overrides, with a null "
             "training date that send_to_ps.py refuses)."
    )
    parser.add_argument(
        "--dinov3-checkpoint", default=os.environ.get("DINOV3_CHECKPOINT"), metavar="PATH",
        help="The second curb-ramp model's weights (RampNet#107 DINOv3 seed 1, a local .pth; env "
             "DINOV3_CHECKPOINT). Required when --types includes CurbRampDINOv3, which is for NEW "
             "Mapillary and Panoramax towns and replaces CurbRamp in the run "
             "(docs/dinov3-curb-ramp.md). Any other file is refused, with no override."
    )
    gap_group = parser.add_mutually_exclusive_group()
    gap_group.add_argument(
        "--no-gap-fill", action="store_true",
        help="Skip the post-run link-graph closure phase (issue #32)."
    )
    gap_group.add_argument(
        "--gap-fill-only", action="store_true",
        help="Skip the coverage scan and main pass; only close the link graph of an "
             "existing run (fetch in-area panos its records reference but it never "
             "processed). For retrofits and smoke tests."
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.thin_spacing is not None and args.thin_spacing < 0:
        parser.error("--thin-spacing must be >= 0 (0 disables thinning)")
    check_type_flags(parser, args)
    PROCESSING_CONCURRENCY = args.processing_concurrency
    COVERAGE_API_CONCURRENCY = args.coverage_concurrency

    # Fail fast on source misconfiguration (e.g. missing Mapillary token) before the
    # slow model load below.
    source = get_source(args.source)
    source.prepare()
    position_field = None
    if args.source == "mapillary":
        position_field = args.mapillary_position
        source.POSITION_FIELD = position_field
    if args.source == "panoramax":
        source.IMAGE_ASSET = args.panoramax_asset
    # A source paced server-side caps the pool (#161); set here so gap fill inherits it.
    cap = getattr(source, 'MAX_PROCESSING_CONCURRENCY', None)
    if cap is not None and PROCESSING_CONCURRENCY > cap:
        print(f"-> Processing concurrency capped at {cap} for source '{args.source}' "
              f"(asked for {PROCESSING_CONCURRENCY}; its downloads are rate-limited).")
        PROCESSING_CONCURRENCY = cap

    # Initialize detectors (skipped for a scan: importing torch + loading the model takes a while).
    # Construction resolves the model's provenance and refuses an unknown revision (issue #39)
    # before anything is fetched or written.
    provenance = None
    if not args.scan_only:
        global curb_ramp_detector
        try:
            detectors.update(registry.load_detectors(
                args.types, type_kwargs=detector_type_kwargs(args),
                allow_unknown_revision=args.allow_unknown_model_revision,
                batch_size=args.batch_size))
        except (ModelProvenanceError, PrecisionError, registry.NoDetectorError) as e:
            sys.exit(f"❌ {e}")
        check_fixed_frames(detectors)
        curb_ramp_detector = detectors.get(registry.CURB_RAMP)
        provenance = {t: d.provenance for t, d in detectors.items()}
        for t, prov in sorted(provenance.items()):
            print(f"-> Model ({t}): {prov['model_repo']} revision {prov['model_revision']} "
                  f"(model_id {prov['model_id']}, trained {prov['model_training_date']})")
            if prov['model_training_date'] is None:
                print("⚠ --allow-unknown-model-revision: this revision is not in "
                      "detectors.KNOWN_REVISIONS (or detectors.checkpoints.KNOWN_CHECKPOINTS); "
                      "records carry a null training date and send_to_ps.py will refuse them.")

    t_run = time.perf_counter()
    try:
        run_labeler(args.geojson_file, args.name or Path(args.geojson_file).stem, source, args.scan_only,
                    args.limit, args.thin_spacing,
                    gap_fill=not args.no_gap_fill, gap_fill_only=args.gap_fill_only,
                    position_field=position_field, check_positions=not args.no_position_check,
                    reuse_scan=args.reuse_scan, provenance=provenance, decode=args.decode,
                    border=args.border, precision=args.precision)
    except FileNotFoundError:
        print(f"❌ Error: The file '{args.geojson_file}' was not found.")
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        traceback.print_exc()
    finally:  # also on a refusal's sys.exit and on Ctrl-C
        loaded = _loaded_detectors()
        for t, detector in sorted(loaded.items()):
            # Wall time here includes the coverage scan, so panos/s is the whole run's
            # rate, and `images` counts every forwarded image, failed batches included.
            if len(loaded) > 1:
                print(f"-> {t}:")
            report_detector(detector, time.perf_counter() - t_run, detector.stats()['images'])
            detector.close()

if __name__ == "__main__":
    main()
